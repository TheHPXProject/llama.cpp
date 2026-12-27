// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// The replay engine of the Tensix backend (GGML_TENSIX_ENGINE=replay): the
// card's DRAM is the backend's memory, and the operations it takes are
// replayed from command lists that tt-metal recorded on a host (step 12b.1 of
// the study: MUL_MAT for the matrix products of a Qwen3-4B layer, from the
// recordings of step 10a).
//
// What it needs, from the environment:
//   GGML_TENSIX_BUNDLE        the bundle of recordings (bundle.hpp)
//   GGML_TENSIX_CHIP          the library that opens the chip (chip.hpp), so
//                             far the ttsim one, which opens a simulated
//                             device with tt-metal in this process
//   GGML_TENSIX_CHIP_OPTIONS  its options, if any
//
// The memory. tt-metal's buffers in DRAM are interleaved: a buffer has the
// same address in every bank, and its pages go round robin over the banks.
// The engine lays out all of its memory that way, over the banks' range the
// bundle names (the range tt-metal's allocator would use, below the trace
// region with the recordings' command buffers, and less the recordings'
// binaries at the top of that range), and gives ggml a
// linear view of it: device address v, as ggml sees it, is the byte
// (v - first_address) of one interleaved buffer that spans the whole range,
// with pages of the DRAM alignment (64 B). Bank address = start of the range
// + (v - first_address) / banks. Tensors start at multiples of banks x 64 B
// (alignment()), so a tensor at v is also an interleaved buffer of its own at
// bank address (v - first_address) / banks, with any page size: that is the
// address its recording is patched with. Each tensor's extent in ggml's view
// is at least banks x its pages per bank (alloc_size()), so no tensor's pages
// reach into the next.
//
// The layouts (decision 1 of the plan; layout.hpp):
//   weights      the 2-D weights of the recorded shapes, in buffers other
//                than ggml-alloc's for computed tensors: bfloat8_b tiles of the K x N
//                matrix (TT-NN's in1: ggml's src0 transposed), converted
//                from F32, F16, BF16 or Q8_0 when they are set
//   activations  2-D F32 tensors of up to 32 rows whose rows are whole tiles,
//                in buffers not marked as weights: one row of bfloat16 tiles, the rows
//                beyond ne[1] zero (padded to 32, as recorded)
//   raw          everything else: ggml's bytes as they are (norm weights,
//                which the CPU reads back for the operations it runs)
// A tensor's layout follows from itself (type, shape, its buffer's usage),
// not from what was written there before, so the memory ggml's allocator
// reuses for other tensors needs no bookkeeping. A view reads and writes
// through the tensor it views (view_src), converting all of it; recordings
// only take tensors that are their own root or a view of all of one with the
// same shape.
//
// The operations: start() patches the recording's three tensor addresses
// where they changed, and queues the replay; finish() queues a marker and
// waits for it (one wait per split). The patches go through the command
// queue, in order with the replays, so the same recording serves k and v,
// gate and up, and all layers within one split.

#include "bundle.hpp"
#include "chip.hpp"
#include "layout.hpp"
#include "memory.hpp"

#include "command_list.hpp"    // tt_metal_replay

#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml.h"

#include <dlfcn.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace ggml_tensix {

    namespace {

        namespace replay = tt::tt_metal::replay;

        std::string env(char const* name)
        {
            char const* const v = std::getenv(name);
            return v != nullptr ? v : "";
        }

        // A recording, loaded for the device, and the addresses it was last
        // patched to (none before the first patch, so the first replay patches)
        struct loaded_recording
        {
            bundle::recording const* recording;
            replay::CommandList list;
            std::map<std::string, std::uint32_t> patched;
        };

        enum class kind
        {
            raw,
            weights,
            activations,
        };

        class replay_engine final : public engine
        {
        public:
            replay_engine()
            {
                load_bundle();
                open_chip();
                auto const& handover = chip_->handover();
                device_ = handover.device;
                workers_ = handover.workers;
                banks_ = device_.dram_banks.size();
                page_ = device_.dram_alignment;
                if (banks_ != bundle_.num_banks)
                    throw std::runtime_error("ggml-tensix: the bundle was recorded for " +
                        std::to_string(bundle_.num_banks) + " DRAM banks, the device has " +
                        std::to_string(banks_));

                // The recordings into DRAM, once. The tensors' range ends
                // below their regions: the command buffers are in the trace
                // region above the allocator's range, but the binaries are
                // ordinary DRAM buffers, which tt-metal's allocator places at
                // the top of its range.
                std::uint64_t lo = bundle_.dram.address;
                std::uint64_t hi = lo + bundle_.dram.size_per_bank;
                for (auto const& r : bundle_.recordings)
                {
                    for (auto const& region : r.reserved)
                    {
                        std::uint64_t const end = region.address + region.size_per_bank;
                        if (region.address >= hi || end <= lo)
                            continue;
                        if (region.address >= lo + (hi - lo) / 2)
                            hi = std::min(hi, region.address);
                        else
                            lo = std::max(lo, end);
                    }
                }
                range_ = {lo, hi - lo};
                for (auto const& r : bundle_.recordings)
                {
                    auto& l = recordings_.emplace_back(loaded_recording{&r,
                        replay::CommandList({reinterpret_cast<std::byte const*>(r.image.data()),
                                                r.image.size()},
                            device_),
                        {}});
                    l.list.write_to_device(chip_->memory());
                }
                cq_.emplace(chip_->memory(), handover.cq, handover.cq_state);

                total_ = range_.size_per_bank / page_ * page_ * banks_;
                free_.emplace(first_address, total_);
                GGML_LOG_INFO("ggml-tensix: replay engine, %zu recordings (%s), %zu DRAM banks, "
                              "%.1f GiB for tensors at 0x%llx a bank, the command queue at 0x%x\n",
                    recordings_.size(), bundle_.description.c_str(), banks_,
                    double(total_) / double(1ull << 30),
                    static_cast<unsigned long long>(range_.address), handover.cq.dram_base);
            }

            char const* name() const noexcept override
            {
                return "replay";
            }

            std::size_t memory_total() const noexcept override
            {
                return total_;
            }
            std::size_t memory_free() const noexcept override
            {
                std::lock_guard<std::mutex> l(mutex_);
                return total_ - used_;
            }

            // First fit over the free blocks of ggml's linear view
            device_address allocate(std::size_t size) override
            {
                std::lock_guard<std::mutex> l(mutex_);
                std::size_t const rounded = round_up(size, alignment());
                for (auto it = free_.begin(); it != free_.end(); ++it)
                {
                    if (it->second < rounded)
                        continue;
                    device_address const a = it->first;
                    std::size_t const rest = it->second - rounded;
                    free_.erase(it);
                    if (rest != 0)
                        free_.emplace(a + rounded, rest);
                    allocated_.emplace(a, rounded);
                    used_ += rounded;
                    return a;
                }
                return 0;
            }

            void deallocate(device_address address) noexcept override
            {
                std::lock_guard<std::mutex> l(mutex_);
                auto const it = allocated_.find(address);
                if (it == allocated_.end())
                    return;
                std::size_t size = it->second;
                used_ -= size;
                allocated_.erase(it);
                // merge with the free neighbours
                auto next = free_.lower_bound(address);
                if (next != free_.end() && next->first == address + size)
                {
                    size += next->second;
                    next = free_.erase(next);
                }
                if (next != free_.begin())
                {
                    auto const prev = std::prev(next);
                    if (prev->first + prev->second == address)
                    {
                        prev->second += size;
                        return;
                    }
                }
                free_.emplace(address, size);
            }

            // A tensor starts at a page of every bank
            std::size_t alignment() const noexcept override
            {
                return banks_ * page_;
            }

            // Bytes as they are: ggml's whole view is one interleaved buffer
            // with pages of the DRAM alignment
            void write(device_address to, void const* from, std::size_t size) override
            {
                transfer(range_.address, page_, to - first_address, size,
                    static_cast<std::uint8_t*>(const_cast<void*>(from)), true);
            }
            void read(void* to, device_address from, std::size_t size) const override
            {
                const_cast<replay_engine*>(this)->transfer(range_.address, page_,
                    from - first_address, size, static_cast<std::uint8_t*>(to), false);
            }
            void fill(device_address to, std::uint8_t value, std::size_t size) override
            {
                constexpr std::size_t chunk = std::size_t(16) << 20;
                std::vector<std::uint8_t> const bytes(std::min(size, chunk), value);
                for (std::size_t done = 0; done < size; done += chunk)
                    write(to + done, bytes.data(), std::min(chunk, size - done));
            }

            void write_tensor(ggml_tensor const* t, void const* from, std::size_t offset,
                std::size_t size) override
            {
                ggml_tensor const* const root = root_of(t);
                std::size_t const at = offset_in_root(t) + offset;
                switch (layout_of(root))
                {
                case kind::raw:
                    write(address_of(t->data) + offset, from, size);
                    return;
                case kind::weights:
                    // the conversion needs all of it; llama.cpp sets weights whole
                    if (at != 0 || size != ggml_nbytes(root))
                        throw std::runtime_error(std::string("ggml-tensix: a part of weight ") +
                            root->name + " was set; weights are converted whole");
                    write_weights(root, from);
                    return;
                case kind::activations:
                {
                    std::vector<float> values(ggml_nelements(root));
                    if (at != 0 || size != ggml_nbytes(root))
                        read_activations(root, values.data());    // the rest stays
                    std::memcpy(reinterpret_cast<std::uint8_t*>(values.data()) + at, from, size);
                    write_activations(root, values.data());
                    return;
                }
                }
            }

            void read_tensor(ggml_tensor const* t, void* to, std::size_t offset,
                std::size_t size) const override
            {
                ggml_tensor const* const root = root_of(t);
                std::size_t const at = offset_in_root(t) + offset;
                std::vector<std::uint8_t> bytes;
                switch (layout_of(root))
                {
                case kind::raw:
                    read(to, address_of(t->data) + offset, size);
                    return;
                case kind::weights:
                    // only when the CPU runs a product with these weights
                    // (more than 32 rows): the device's values, in ggml's type
                    bytes = read_weights(root);
                    break;
                case kind::activations:
                    bytes.resize(ggml_nbytes(root));
                    read_activations(root, reinterpret_cast<float*>(bytes.data()));
                    break;
                }
                std::memcpy(to, bytes.data() + at, size);
            }

            std::size_t alloc_size(ggml_tensor const* t) const override
            {
                // the buffer's usage isn't known yet: room for either layout
                std::size_t size = ggml_nbytes(t);
                if (is_weight_shape(t))
                    size = std::max(size, extent(tiles_of(t), layout::bfp8_tile_bytes));
                if (is_activation_shape(t))
                    size = std::max(size, extent(std::size_t(t->ne[0]) / layout::tile,
                                              layout::bf16_tile_bytes));
                return round_up(size, alignment());
            }

            // MUL_MAT with the weights of a recorded shape and up to the
            // recorded number of rows. The views come from the backend
            // (ggml-tensix.cpp), everything else runs on the CPU.
            bool supports(ggml_tensor const* node) const override
            {
                if (node->op != GGML_OP_MUL_MAT || node->src[2] != nullptr ||
                    node->src[3] != nullptr)
                    return false;
                ggml_tensor const* const a = node->src[0];
                ggml_tensor const* const b = node->src[1];
                loaded_recording const* const r = recording_for(a);
                if (r == nullptr || !is_weight_shape(a))
                    return false;
                ggml_tensor const* const root = root_of(a);
                if (root->buffer == nullptr || ggml_backend_buffer_get_size(root->buffer) == 0)
                {
                    // llama.cpp asking where to put its weights: a weight
                    // in no buffer or in an empty one, with a product of 512
                    // rows (llama-model-loader.cpp, weight_buft_supported()).
                    // Yes: products of up to 32 rows will run here, the
                    // others on the CPU.
                    return b->type == GGML_TYPE_F32 && b->ne[0] == a->ne[0] &&
                        node->type == GGML_TYPE_F32;
                }
                // a product with a computed tensor isn't in bfloat8_b
                if (layout_of(root) != kind::weights)
                    return false;
                return is_activation_shape(b) && b->ne[0] == a->ne[0] &&
                    b->ne[1] <= std::int64_t(r->recording->m) && node->type == GGML_TYPE_F32;
            }

            void start(ggml_tensor const* node) override
            {
                ggml_tensor const* const a = node->src[0];
                ggml_tensor const* const b = node->src[1];
                loaded_recording& r = *const_cast<loaded_recording*>(recording_for(a));
                expect(a, kind::weights);
                expect(b, kind::activations);
                expect(node, kind::activations);

                // patch what changed: the parameter's recorded words with
                // the tensor's bank address in front
                std::uint32_t const addresses[] = {
                    bank_address(b), bank_address(a), bank_address(node)};
                char const* const names[] = {"input", "weights", "output"};
                replay::ArgPatch patch;
                for (int i = 0; i != 3; ++i)
                {
                    auto const p = r.patched.find(names[i]);
                    if (p != r.patched.end() && p->second == addresses[i])
                        continue;
                    std::vector<std::uint32_t> words = parameter(r, names[i]).words;
                    words.front() = addresses[i];
                    patch.tensor_args.emplace(names[i], std::move(words));
                    r.patched[names[i]] = addresses[i];
                }
                if (written_)
                {    // what was written directly arrives before the commands
                    chip_->memory().fence();
                    written_ = false;
                }
                if (!patch.tensor_args.empty())
                    r.list.update_args(*cq_, patch);
                r.list.replay(*cq_, workers_);
                pending_ = true;
            }

            void finish() override
            {
                if (!pending_)
                    return;
                cq_->wait_for_marker(cq_->record_marker(device_, workers_));
                chip_->note_state(cq_->state(), workers_);
                pending_ = false;
            }

        private:
            static std::size_t round_up(std::size_t n, std::size_t to) noexcept
            {
                return (n + to - 1) / to * to;
            }

            void load_bundle()
            {
                std::string const path = env("GGML_TENSIX_BUNDLE");
                if (path.empty())
                    throw std::runtime_error("ggml-tensix: the replay engine needs "
                                             "GGML_TENSIX_BUNDLE, the file of its recordings");
                std::ifstream in(path, std::ios::binary);
                if (!in)
                    throw std::runtime_error("ggml-tensix: can't open " + path);
                bundle_ = bundle::load(in);
            }

            void open_chip()
            {
                std::string const path = env("GGML_TENSIX_CHIP");
                if (path.empty())
                    throw std::runtime_error("ggml-tensix: the replay engine needs "
                                             "GGML_TENSIX_CHIP, the library that opens the chip");
                // never closed: the chip lives until the process ends
                void* const lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
                if (lib == nullptr)
                    throw std::runtime_error(std::string("ggml-tensix: ") + dlerror());
                auto const open = reinterpret_cast<open_chip_function>(
                    dlsym(lib, "ggml_tensix_open_chip"));
                if (open == nullptr)
                    throw std::runtime_error("ggml-tensix: " + path +
                        " has no ggml_tensix_open_chip");
                char error[512] = {};
                chip_ = open(env("GGML_TENSIX_CHIP_OPTIONS").c_str(), error, sizeof(error));
                if (chip_ == nullptr)
                    throw std::runtime_error(std::string("ggml-tensix: can't open the chip: ") + error);
            }

            // The bytes [first, first + size) of an interleaved buffer whose
            // page 0 is in bank 0 at bank address base, with pages of
            // page_size: written from or read into host, one write or read
            // per bank, since a bank's pages of the buffer follow one another
            void transfer(std::uint64_t base, std::size_t page_size, std::uint64_t first,
                std::size_t size, std::uint8_t* host, bool write)
            {
                if (size == 0)
                    return;
                auto& memory = chip_->memory();
                std::uint64_t const end = first + size;
                std::uint64_t const first_page = first / page_size;
                for (std::size_t bank = 0; bank != banks_; ++bank)
                {
                    // the bank's first page in the range, and where it starts
                    std::uint64_t page = first_page + (bank + banks_ - first_page % banks_) % banks_;
                    if (page * page_size >= end)
                        continue;
                    std::uint64_t const start =
                        base + page / banks_ * page_size + (page == first_page ? first % page_size : 0);
                    // the host's pieces of this bank, in order
                    std::vector<std::uint8_t> run;
                    std::vector<std::pair<std::size_t, std::size_t>> pieces;    // host offset, length
                    for (; page * page_size < end; page += banks_)
                    {
                        std::uint64_t const from = std::max(first, page * page_size);
                        std::uint64_t const to = std::min(end, (page + 1) * page_size);
                        pieces.emplace_back(from - first, to - from);
                    }
                    std::size_t length = 0;
                    for (auto const& p : pieces)
                        length += p.second;
                    run.resize(length);
                    auto const& b = device_.dram_banks[bank];
                    std::uint64_t const address = std::uint64_t(std::int64_t(start) + b.offset);
                    if (!write)
                        memory.read(b.noc_x, b.noc_y, address, run.data(), length);
                    std::size_t done = 0;
                    for (auto const& p : pieces)
                    {
                        if (write)
                            std::memcpy(run.data() + done, host + p.first, p.second);
                        else
                            std::memcpy(host + p.first, run.data() + done, p.second);
                        done += p.second;
                    }
                    if (write)
                        memory.write(b.noc_x, b.noc_y, address, run.data(), length);
                }
                written_ = written_ || write;
            }

            // Where tensor t (its root) is, as an interleaved buffer of its own
            std::uint64_t bank_address_of_root(ggml_tensor const* root) const
            {
                return range_.address + (address_of(root->data) - first_address) / banks_;
            }
            std::uint32_t bank_address(ggml_tensor const* t) const
            {
                return static_cast<std::uint32_t>(bank_address_of_root(root_of(t)));
            }

            static ggml_tensor const* root_of(ggml_tensor const* t) noexcept
            {
                return t->view_src != nullptr ? t->view_src : t;
            }
            static std::size_t offset_in_root(ggml_tensor const* t) noexcept
            {
                return t->view_src != nullptr ? t->view_offs : 0;
            }

            // The bytes a tensor of `pages` pages takes in ggml's view: a
            // whole number of pages in every bank
            std::size_t extent(std::size_t pages, std::size_t page_size) const noexcept
            {
                return (pages + banks_ - 1) / banks_ * page_size * banks_;
            }

            loaded_recording const* recording_for(ggml_tensor const* weights) const
            {
                for (auto const& r : recordings_)
                {
                    if (r.recording->op == "MUL_MAT" && weights->ne[0] == r.recording->k &&
                        weights->ne[1] == r.recording->n)
                        return &r;
                }
                return nullptr;
            }

            static bundle::parameter const& parameter(loaded_recording const& r, char const* name)
            {
                for (auto const& p : r.recording->parameters)
                {
                    if (p.name == name)
                        return p;
                }
                throw std::runtime_error("ggml-tensix: recording " + r.recording->name +
                    " has no parameter " + name);
            }

            static bool is_2d(ggml_tensor const* t) noexcept
            {
                return t->ne[2] == 1 && t->ne[3] == 1 && ggml_is_contiguous(t);
            }

            bool is_weight_shape(ggml_tensor const* t) const
            {
                return is_2d(t) && recording_for(t) != nullptr &&
                    (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 ||
                        t->type == GGML_TYPE_BF16 || t->type == GGML_TYPE_Q8_0);
            }

            static bool is_activation_shape(ggml_tensor const* t) noexcept
            {
                return is_2d(t) && t->type == GGML_TYPE_F32 && t->ne[1] <= std::int64_t(layout::tile) &&
                    t->ne[0] % layout::tile == 0;
            }

            static std::size_t tiles_of(ggml_tensor const* t) noexcept
            {
                return std::size_t(t->ne[0]) * std::size_t(t->ne[1]) / layout::tile_values;
            }

            // Weight shapes (1024 rows or more) and activation shapes (32
            // rows at most) can't be mistaken for each other; what can is an
            // activation of one row and a vector of weights (a norm's), so
            // activations are only in buffers not marked as weights, and
            // weights only in buffers not marked as computed (ggml-alloc's)
            kind layout_of(ggml_tensor const* root) const
            {
                auto const usage = root->buffer != nullptr ?
                    ggml_backend_buffer_get_usage(root->buffer) :
                    GGML_BACKEND_BUFFER_USAGE_ANY;
                if (usage != GGML_BACKEND_BUFFER_USAGE_COMPUTE && is_weight_shape(root))
                    return kind::weights;
                if (usage != GGML_BACKEND_BUFFER_USAGE_WEIGHTS && is_activation_shape(root))
                    return kind::activations;
                return kind::raw;
            }

            // A recording's tensor must be in the layout it reads, and all of
            // it: its own root, or a view of the whole root with its shape
            void expect(ggml_tensor const* t, kind k) const
            {
                ggml_tensor const* const root = root_of(t);
                bool const whole = root == t ||
                    (t->view_offs == 0 && std::equal(t->ne, t->ne + GGML_MAX_DIMS, root->ne));
                if (!whole || layout_of(root) != k)
                    throw std::runtime_error(std::string("ggml-tensix: ") + t->name +
                        " isn't in the layout its recording reads");
            }

            // Weights: ggml's N rows of K values, any of the types, into the
            // bfloat8_b tiles of the K x N matrix; the tile rows packed in
            // parallel, since a model has gigabytes of them
            void write_weights(ggml_tensor const* t, void const* from)
            {
                std::size_t const k = t->ne[0], n = t->ne[1];
                std::vector<float> values;
                float const* rows = static_cast<float const*>(from);
                if (t->type != GGML_TYPE_F32)
                {
                    values.resize(k * n);
                    ggml_get_type_traits(t->type)->to_float(from, values.data(), std::int64_t(k * n));
                    rows = values.data();
                }
                std::vector<std::uint8_t> tiles(tiles_of(t) * layout::bfp8_tile_bytes);
                std::size_t const tile_rows = k / layout::tile;
                std::size_t const threads =
                    std::clamp<std::size_t>(std::thread::hardware_concurrency(), 1, 16);
                std::vector<std::thread> workers;
                for (std::size_t w = 0; w != threads; ++w)
                {
                    std::size_t const lo = tile_rows * w / threads, hi = tile_rows * (w + 1) / threads;
                    workers.emplace_back([&, lo, hi] {
                        // value (r, c) of the K x N matrix is ggml's row c,
                        // column r
                        layout::pack_bfp8((hi - lo) * layout::tile, n,
                            [&](std::size_t r, std::size_t c) {
                                return rows[c * k + lo * layout::tile + r];
                            },
                            tiles.data() + lo * (n / layout::tile) * layout::bfp8_tile_bytes);
                    });
                }
                for (auto& w : workers)
                    w.join();
                transfer(bank_address_of_root(t), layout::bfp8_tile_bytes, 0, tiles.size(),
                    tiles.data(), true);
            }

            // And back, in ggml's type: only for products that run on the CPU
            std::vector<std::uint8_t> read_weights(ggml_tensor const* t) const
            {
                std::size_t const k = t->ne[0], n = t->ne[1];
                std::vector<std::uint8_t> tiles(tiles_of(t) * layout::bfp8_tile_bytes);
                const_cast<replay_engine*>(this)->transfer(bank_address_of_root(t),
                    layout::bfp8_tile_bytes, 0, tiles.size(), tiles.data(), false);
                std::vector<float> const kn = layout::unpack_bfp8(k, n, tiles.data());
                std::vector<float> rows(k * n);
                for (std::size_t c = 0; c != n; ++c)
                {
                    for (std::size_t r = 0; r != k; ++r)
                        rows[c * k + r] = kn[r * n + c];
                }
                std::vector<std::uint8_t> bytes(ggml_nbytes(t));
                switch (t->type)
                {
                case GGML_TYPE_F32:
                    std::memcpy(bytes.data(), rows.data(), bytes.size());
                    break;
                case GGML_TYPE_F16:
                    ggml_fp32_to_fp16_row(rows.data(), reinterpret_cast<ggml_fp16_t*>(bytes.data()),
                        std::int64_t(k * n));
                    break;
                case GGML_TYPE_BF16:
                    ggml_fp32_to_bf16_row(rows.data(), reinterpret_cast<ggml_bf16_t*>(bytes.data()),
                        std::int64_t(k * n));
                    break;
                default:
                    ggml_quantize_chunk(t->type, rows.data(), bytes.data(), 0, std::int64_t(n),
                        std::int64_t(k), nullptr);
                    break;
                }
                return bytes;
            }

            // Activations: ne[1] rows of ne[0] floats as one row of bfloat16
            // tiles
            void write_activations(ggml_tensor const* t, float const* values)
            {
                std::size_t const cols = t->ne[0];
                std::vector<std::uint16_t> tiles(layout::tile * cols);
                layout::tilize_bf16(t->ne[1], cols, values, tiles.data());
                transfer(bank_address_of_root(t), layout::bf16_tile_bytes, 0, tiles.size() * 2,
                    reinterpret_cast<std::uint8_t*>(tiles.data()), true);
            }
            void read_activations(ggml_tensor const* t, float* values) const
            {
                std::size_t const cols = t->ne[0];
                std::vector<std::uint16_t> tiles(layout::tile * cols);
                const_cast<replay_engine*>(this)->transfer(bank_address_of_root(t),
                    layout::bf16_tile_bytes, 0, tiles.size() * 2,
                    reinterpret_cast<std::uint8_t*>(tiles.data()), false);
                layout::untilize_bf16(t->ne[1], cols, tiles.data(), values);
            }

            bundle::contents bundle_;
            chip* chip_ = nullptr;
            replay::DeviceSettings device_;
            replay::WorkerState workers_;
            std::optional<replay::CommandQueue> cq_;
            std::vector<loaded_recording> recordings_;
            std::size_t banks_ = 0;
            std::size_t page_ = 64;
            bundle::region range_;
            bool written_ = false;    // direct writes since the last fence
            bool pending_ = false;    // replays since the last wait

            mutable std::mutex mutex_;
            std::size_t total_ = 0;
            std::size_t used_ = 0;
            std::map<device_address, std::size_t> free_;
            std::map<device_address, std::size_t> allocated_;
        };
    }    // namespace

    std::unique_ptr<engine> make_replay_engine()
    {
        return std::make_unique<replay_engine>();
    }
}    // namespace ggml_tensix
