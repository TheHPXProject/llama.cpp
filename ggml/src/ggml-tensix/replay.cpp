// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// The replay engine of the Tensix backend (GGML_TENSIX_ENGINE=replay): the
// card's DRAM is the backend's memory, and the operations it takes are
// replayed from command lists that tt-metal recorded on a host. Step 12b.1 of
// the study brought the matrix products (the recordings of step 10a), step
// 12b.2 every other operation of a Qwen3 decoding layer (10c's norms, rope,
// SwiGLU, add and KV write, 10d's decode attention), so that a decoding step
// is one split on the backend.
//
// What it needs, from the environment:
//   GGML_TENSIX_BUNDLE        the bundle of recordings (bundle.hpp)
//   GGML_TENSIX_CHIP          the library that opens the chip (chip.hpp), the
//                             ttsim one, which opens a simulated device with
//                             tt-metal in this process, or on a node of the
//                             card the library ggml-tensix-node
//   GGML_TENSIX_CHIP_OPTIONS  its options, if any
//   GGML_TENSIX_TIME_ARGMAX   1 to time ARGMAX apart from the rest of a step
//
// The memory. tt-metal's buffers in DRAM are interleaved: a buffer has the
// same address in every bank, and its pages go round robin over the banks.
// The engine lays out all of its memory that way, over the banks' range the
// bundle names (the range tt-metal's allocator would use, below the trace
// region with the recordings' command buffers, and less the recordings'
// binaries at the top of that range), and gives ggml a linear view of it:
// device address v, as ggml sees it, is the byte (v - first_address) of one
// interleaved buffer that spans the whole range, with pages of the DRAM
// alignment (64 B). Bank address = start of the range + (v - first_address) /
// banks. Tensors start at multiples of banks x 64 B (alignment()), so a
// tensor at v is also an interleaved buffer of its own at bank address
// (v - first_address) / banks, with any page size: that is the address its
// recording is patched with. Each tensor's extent in ggml's view is at least
// banks x its pages per bank (alloc_size()), so no tensor's pages reach into
// the next.
//
// The layouts (decision 1 of the plan; layout.hpp), decided from the tensor
// itself (type, shape, its buffer's usage), not from what was written there
// before, so that the memory ggml's allocator reuses needs no bookkeeping:
//   weights      the 2-D weights of the recorded product shapes, in buffers
//                other than ggml-alloc's for computed tensors: bfloat8_b
//                tiles of the K x N matrix (TT-NN's in1: ggml's src0
//                transposed), converted from F32, F16, BF16 or Q8_0
//   activations  F32 tensors of up to 32 tokens, one row of bfloat16 tiles,
//                a token per row. The rows beyond the last token are zero,
//                or what attention left there for an earlier, longer batch:
//                no operation mixes rows, and nothing reads those. A
//                token's values are a row: ne[0] values of a 2-D tensor
//                [width, tokens], or all heads of a tensor per head
//                [head size, heads, tokens] (ne[0] is the head size, so
//                [128, 32, 1] is one token of 32 heads, not 32 rows: q after
//                its product and reshape). So the reshapes of a layer, q/k/v
//                into heads and the attention's output back, are views of
//                the same tiles. A norm's weight vector is a one-token
//                activation: the layout the norm recordings read it in.
//   KV cache     F16 tensors [kv heads * head size, cells, streams]
//                (llama.cpp's K and V of a layer, cells up to the recorded
//                capacity; with a cache that isn't unified each sequence has
//                a stream of its own), in buffers neither of weights nor of
//                computed tensors: for each stream the tiles sdpa_decode
//                reads, [1, kv heads, capacity, head size] in bfloat16,
//                written by the KV-write recording (SET_ROWS). Every stream
//                takes the room of the recorded capacity and starts in bank
//                0, so a recording takes it as a cache of its own.
//   raw          everything else: ggml's bytes as they are (positions, the
//                mask, the KV indices: read on the host by the engine)
// A view reads and writes through the tensor it views (view_src), converting
// all of it (of an activation, only the rows that are read, and of a cache
// only the rows of tiles with the cells). A recording takes a view where it
// starts at a page of bank 0 of its root: a view of all of an activation or
// cache, of a cache from one of its streams on, or of whole columns of an
// activation whose first tile is a multiple of the bank count (a head of q,
// for example).
//
// The operations, each one or more replays (start()), patched where their
// tensors' addresses or runtime parameters changed:
//   MUL_MAT          a product of the recorded shapes, up to 32 rows: a
//                    layer's seven, and the output layer's if the bundle
//                    has it
//   RMS_NORM + MUL   one replay of the norm with its weight fused; the two
//                    nodes of ggml's graph are taken together (start(graph)).
//                    A norm or a MUL whose partner the scheduler put
//                    elsewhere runs on the host
//   ROPE             NEOX rope, every row at its own position: the cos and
//                    sin of each row's position are data the engine writes
//                    when the positions change (once per step). In place
//                    (ggml-alloc's choice) through a scratch buffer and a copy
//   ADD, GLU         the residual adds and SwiGLU (silu(gate) * up)
//   GET_ROWS         of one row with one index (the last layer's output row
//                    when decoding): a copy. A token's id by its index, for
//                    llama.cpp's samplers, runs on the host
//   SET_ROWS         K or V rows into the cache: a replay per row, the row
//                    and the cell in runtime parameters, or one replay for
//                    several rows of any conversations, if the bundle has a
//                    recording for them (which rows go into which cells is
//                    data, written once per step), or one for 32 rows that
//                    fill a tile row of cells; other forms (more than 32
//                    rows, an input in another layout) run on the host, since
//                    the cache can only be written here
//   FLASH_ATTN_EXT   attention over the cache. One replay for all tokens of
//                    a step, if the bundle has a recording for that, or for
//                    32 of one conversation that start at a multiple of 32.
//                    Otherwise q transposed to heads as rows, for all tokens
//                    at once, sdpa_decode for one token after the other, each
//                    up to its position in a cur_pos tensor (data written once
//                    per step, the last cell the mask shows), and the outputs
//                    transposed back. With a mask that isn't of this form
//                    (several sequences in one stream of the cache) it runs
//                    on the host
//   PAD, ARGMAX      llama.cpp's greedy sampler, if the bundle has them: a
//                    row of zeros after the logits, and the token of the
//                    first row. The tokens of several rows are found by one
//                    replay (start(graph)), or on the host if the bundle has
//                    no recording for them.
//
// Sequences. Writing a replay into the queue takes the host longer than most
// operations take the card, and a token of Qwen3-4B has more than 800. So a
// bundle may have the operations of a whole layer in one command list
// (bundle::sequence). Replays are planned first (replay_with()) and sent as
// soon as it is clear whether they are such a sequence (send_planned()): the
// same recordings in the same order. Then the list is replayed instead, with
// the addresses and values that they would have had. Each layer has a copy of
// the list of its own (loaded_sequence), so that from one token to the next
// only the cells of its cache change, or nothing if they are in a table
// (step_part). A bundle may have one list for all steps, or one for a step with
// one token and one with several. Whatever isn't a sequence, as in another
// model, is replayed one by one.
//
// The patches go through the command queue, in order with the replays, so the
// same recording serves k and v, gate and up, and all layers within one
// split; finish() queues a marker and waits for it: once per split, and once
// more where the tokens of several rows are found. Rope's rows, cur_pos and the
// tables of a step's parts are data, written directly when a step's positions
// or cells change: before that the engine waits as well if something was sent
// that may still read the old ones.

#include "locks.hpp"    // these two first, see there
#include "zones.hpp"
#include "program_zones.hpp"

#include "bundle.hpp"
#include "card_wait.hpp"
#include "chip.hpp"
#include "journal.hpp"    // tt_metal_replay
#include "layout.hpp"
#include "memory.hpp"
#include "times.hpp"
#include "weights.hpp"

#include "command_list.hpp"    // tt_metal_replay

#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "ggml-impl.h"
#include "ggml.h"

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ggml_tensix {

    namespace {

        namespace replay = tt::tt_metal::replay;

        std::string env(char const* name)
        {
            char const* const v = std::getenv(name);
            return v != nullptr ? v : "";
        }

        struct loaded_recording;

        // A replay of a recording with its tensors at these bank addresses and
        // these values of its runtime parameters
        struct planned_replay
        {
            loaded_recording* recording = nullptr;
            std::vector<std::pair<char const*, std::uint32_t>> tensors;
            std::vector<std::pair<std::string, std::uint32_t>> runtime;
        };

        // A command list in the device's memory, and the replays it stands for
        // with what it was last patched to (none before the first patch, so the
        // first replay patches all)
        struct loaded_list
        {
            replay::CommandList list;
            std::vector<planned_replay> patched;
        };

        struct loaded_recording
        {
            bundle::recording const* recording;
            loaded_list list;
        };

        // A sequence and its copies: the first one for the first time that a
        // split has it, and so on. Made when they are needed, and kept.
        struct loaded_sequence
        {
            bundle::sequence const* sequence;
            std::vector<loaded_recording const*> operations;
            std::deque<loaded_list> copies;
            std::size_t used = 0;    // in this split
            bool no_room = false;    // for another copy
        };

        enum class kind
        {
            raw,
            weights,
            activations,
            cache,
        };

        // An activation's tokens (rows of tiles) and values per token
        struct rows_and_columns
        {
            std::size_t rows = 0, cols = 0;
        };

        constexpr std::size_t max_rows = layout::tile;

        class replay_engine final : public engine
        {
        public:
            using engine::start;

            replay_engine()
            {
                load_bundle();
                // If the queue is one that another program left, everything that
                // program had queued has run when this returns. Nothing may be
                // written into the chip's memory before
                open_chip();
                auto const& handover = chip_->handover();
                device_ = handover.device;
                workers_ = handover.workers;
                cq_ = &chip_->queue();
                program_zones_.emplace(chip_->memory(), handover.program_times);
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
                for_each_reserved([&](bundle::region const& region) {
                    std::uint64_t const end = region.address + region.size_per_bank;
                    if (region.address >= hi || end <= lo)
                        return;
                    if (region.address >= lo + (hi - lo) / 2)
                        hi = std::min(hi, region.address);
                    else
                        lo = std::max(lo, end);
                });
                range_ = {lo, hi - lo};
                check_clear_of_queue(handover);
                for (auto const& r : bundle_.recordings)
                {
                    auto& l = recordings_.emplace_back(
                        loaded_recording{&r, {replay::CommandList(image_of(r.image), device_), {}}});
                    l.list.list.write_to_device(chip_->memory());
                    l.list.list.release_host_copies();
                    // the geometry of the layer the recordings were made for
                    if (r.op == "RMS_NORM" && r.shape.size() == 4 && r.shape[1] > 1)
                        head_size_ = r.shape[3];
                    if (r.op == "SET_ROWS" && r.shape.size() == 4)
                    {
                        kv_heads_ = r.shape[1];
                        capacity_ = r.shape[2];
                        head_size_ = r.shape[3];
                    }
                }

                for (auto const& s : bundle_.sequences)
                {
                    auto& l = sequences_.emplace_back(loaded_sequence{&s, {}, {}});
                    for (std::uint32_t const i : s.operations)
                        l.operations.push_back(&recordings_[i]);
                }

                total_ = range_.size_per_bank / page_ * page_ * banks_;
                free_.emplace(first_address, total_);
                allocate_own_buffers();
                GGML_LOG_INFO("ggml-tensix: replay engine, %zu recordings, %zu sequences (%s), %zu DRAM banks, "
                              "%.1f GiB for tensors at 0x%llx a bank, the command queue at 0x%x\n",
                    recordings_.size(), sequences_.size(), bundle_.description.c_str(), banks_,
                    double(total_) / double(1ull << 30),
                    static_cast<unsigned long long>(range_.address), handover.cq.dram_base);
            }

            ~replay_engine() override
            {
                if (cpu_ != nullptr)
                    ggml_backend_free(cpu_);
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
                std::lock_guard<mutex> l(mutex_);
                return total_ - used_;
            }

            // First fit over the free blocks of ggml's linear view
            device_address allocate(std::size_t size) override
            {
                std::lock_guard<mutex> l(mutex_);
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
                std::lock_guard<mutex> l(mutex_);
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

            // A part of an activation is read, changed and written whole,
            // which is small enough. Weights are always set whole (llama.cpp
            // sets them once). Of a cache only the tiles with the cells that
            // are written: llama.cpp restores a sequence's cells this way,
            // and the cache may have those of many other sequences.
            void write_tensor(ggml_tensor const* t, void const* from, std::size_t offset,
                std::size_t size) override
            {
                ggml_tensor const* const root = root_of(t);
                std::size_t const at = offset_in_root(t) + offset;
                kind const k = layout_of(root);
                if (k == kind::raw)
                {
                    write(address_of(t->data) + offset, from, size);
                    return;
                }
                bool const whole = at == 0 && size == ggml_nbytes(root);
                if (k == kind::weights)
                {
                    if (!whole)
                        throw std::runtime_error(std::string("ggml-tensix: a part of weight ") +
                            root->name + " was set; weights are converted whole");
                    write_weights(root, from);
                    return;
                }
                if (k == kind::cache)
                {
                    cache_part const part = cache_part_of(root, at, size);
                    std::vector<ggml_fp16_t> values((part.last - part.first) * kv_heads_ * head_size_);
                    auto* const bytes = reinterpret_cast<std::uint8_t*>(values.data());
                    // The rest of the first and of the last row of tiles
                    // stays. Those between are replaced whole: reading them,
                    // too, would take most of the time
                    std::size_t const row = layout::tile * kv_heads_ * head_size_;    // values
                    bool const rest_before = part.skipped != 0;
                    bool const rest_after = (part.skipped + size) % (row * sizeof(ggml_fp16_t)) != 0;
                    if (rest_before)
                        read_cache(root, {part.first, part.first + layout::tile, 0}, values.data());
                    // unless it is the first row, too, and was read already
                    if (rest_after && (!rest_before || values.size() != row))
                        read_cache(
                            root, {part.last - layout::tile, part.last, 0}, values.data() + values.size() - row);
                    std::memcpy(bytes + part.skipped, from, size);
                    write_cache(root, part, values.data());
                    return;
                }
                std::vector<float> values(ggml_nelements(root));
                if (!whole)
                    read_activations(root, 0, activation_shape(root)->rows, values.data());    // the rest stays
                std::memcpy(reinterpret_cast<std::uint8_t*>(values.data()) + at, from, size);
                write_activations(root, values.data());
            }

            // The device's tiles are in the order of the interface already
            std::size_t cache_row_size(ggml_tensor const* t) const override
            {
                return t->view_src == nullptr && layout_of(t) == kind::cache ?
                    layout::tile * kv_heads_ * head_size_ * sizeof(std::uint16_t) :
                    0;
            }
            void read_cache_tiles(ggml_tensor const* t, std::size_t stream, std::size_t first, std::size_t cells,
                void* to) const override
            {
                check_cache_rows(t, stream, first, cells);
                const_cast<replay_engine*>(this)->transfer_cache(
                    t, stream, first, cells, static_cast<std::uint16_t*>(to), false);
            }
            void write_cache_tiles(ggml_tensor const* t, std::size_t stream, std::size_t first, std::size_t cells,
                void const* from) override
            {
                check_cache_rows(t, stream, first, cells);
                transfer_cache(
                    t, stream, first, cells, static_cast<std::uint16_t*>(const_cast<void*>(from)), true);
            }

            // As write_weights and write_activations (a vector) leave them
            tiles_size weight_tiles_size(ggml_tensor const* t) const override
            {
                if (t->view_src != nullptr)
                    return {};
                kind const k = layout_of(t);
                if (k == kind::weights)
                    return {tiles_of(t) * layout::bfp8_tile_bytes, layout::bfp8_tile_bytes};
                if (k == kind::activations && ggml_n_dims(t) == 1)
                {
                    std::size_t const tiles = activation_shape(t)->cols / layout::tile;
                    return {tiles * layout::bf16_tile_bytes, layout::bf16_tile_bytes};
                }
                return {};
            }
            bool weight_place(ggml_tensor const* t, ggml_backend_tensix_place& place) const override
            {
                auto const& banks = device_.dram_banks;
                tiles_size const tiles = weight_tiles_size(t);
                if (tiles.all == 0 ||
                    std::ranges::any_of(banks, [&](auto const& b) { return b.offset != banks.front().offset; }))
                    return false;
                // as transfer()
                auto const address = [&](std::uint64_t a) {
                    return std::uint64_t(std::int64_t(a) + banks.front().offset);
                };
                place = {};
                place.first_page = address(bank_address_of_root(t));
                place.page_size = tiles.page;
                place.n_pages = tiles.all / tiles.page;
                place.free_begin = address(range_.address);
                place.free_end = address(range_.address + total_ / banks_);
                place.n_banks = std::uint32_t(banks_);
                return true;
            }
            void read_weight_tiles(ggml_tensor const* t, std::size_t offset, std::size_t size, void* to) const override
            {
                const_cast<replay_engine*>(this)->transfer_weight(
                    t, offset, size, static_cast<std::uint8_t*>(to), false);
            }
            void write_weight_tiles(
                ggml_tensor const* t, std::size_t offset, std::size_t size, void const* from) override
            {
                transfer_weight(t, offset, size, static_cast<std::uint8_t*>(const_cast<void*>(from)), true);
            }

            void read_note(void* to) const override
            {
                auto const& cq = chip_->handover().cq;
                chip_->memory().read(cq.dram_noc_x, cq.dram_noc_y, note_address(), to, GGML_BACKEND_TENSIX_NOTE_SIZE);
            }
            void write_note(void const* from) override
            {
                auto const& cq = chip_->handover().cq;
                std::uint64_t const address = note_address();
                // What the note tells of has to be there before it, and it
                // before what is written next
                chip_->memory().fence();
                chip_->memory().write(cq.dram_noc_x, cq.dram_noc_y, address, from, GGML_BACKEND_TENSIX_NOTE_SIZE);
                chip_->memory().fence();
            }

            void read_tensor(ggml_tensor const* t, void* to, std::size_t offset,
                std::size_t size) const override
            {
                ggml_tensor const* const root = root_of(t);
                std::size_t const at = offset_in_root(t) + offset;
                kind const k = layout_of(root);
                if (k == kind::raw)
                {
                    read(to, address_of(t->data) + offset, size);
                    return;
                }
                if (k == kind::activations)
                {
                    // only the rows asked for: a view of one token's logits
                    // is much smaller than the tensor
                    std::size_t const cols = activation_shape(root)->cols, row_bytes = cols * sizeof(float);
                    std::size_t const first = at / row_bytes, last = (at + size + row_bytes - 1) / row_bytes;
                    std::vector<float> values((last - first) * cols);
                    read_activations(root, first, last, values.data());
                    auto const* const bytes = reinterpret_cast<std::uint8_t const*>(values.data());
                    std::memcpy(to, bytes + (at - first * row_bytes), size);
                    return;
                }
                if (k == kind::cache)
                {
                    cache_part const part = cache_part_of(root, at, size);
                    std::vector<ggml_fp16_t> values((part.last - part.first) * kv_heads_ * head_size_);
                    read_cache(root, part, values.data());
                    std::memcpy(to, reinterpret_cast<std::uint8_t const*>(values.data()) + part.skipped, size);
                    return;
                }
                // weights, only when the CPU runs a product with them (more
                // than 32 rows): the device's values, in ggml's type
                auto const bytes = read_weights(root);
                std::memcpy(to, bytes.data() + at, size);
            }

            std::size_t alloc_size(ggml_tensor const* t) const override
            {
                // the buffer's usage isn't known yet: room for every layout
                // the shape may have
                std::size_t size = ggml_nbytes(t);
                if (is_weight_shape(t))
                    size = std::max(size, extent(tiles_of(t), layout::bfp8_tile_bytes));
                if (auto const a = geometry(t))
                    size = std::max(size, extent(a->cols / layout::tile, layout::bf16_tile_bytes));
                if (is_cache_shape(t))
                    size = std::max(size, extent(std::size_t(t->ne[2]) * cache_tiles(), layout::bf16_tile_bytes));
                return round_up(size, alignment());
            }

            // The operations of a Qwen3 decoding layer in the recorded
            // shapes; everything else runs on the CPU. The views come from the
            // backend (ggml-tensix.cpp).
            bool supports(ggml_tensor const* node) const override
            {
                switch (node->op)
                {
                case GGML_OP_MUL_MAT:
                    return supports_product(node);
                case GGML_OP_RMS_NORM:
                    return norm_recording(node->src[0], op_float(node, 0)) != nullptr &&
                        address_for(node->src[0], kind::activations).has_value();
                case GGML_OP_MUL:
                    return supports_norm_weight(node);
                case GGML_OP_ROPE:
                    return supports_rope(node);
                case GGML_OP_ADD:
                    return elementwise_recording("ADD", node) != nullptr;
                case GGML_OP_GLU:
                    return ggml_get_glu_op(node) == GGML_GLU_OP_SWIGLU &&
                        ggml_get_op_params_i32(node, 1) == 0 && elementwise_recording("GLU", node) != nullptr;
                case GGML_OP_GET_ROWS:
                    return supports_copy_row(node) || supports_candidate(node);
                case GGML_OP_PAD:
                    return supports_pad(node);
                case GGML_OP_ARGMAX:
                    return supports_argmax(node);
                case GGML_OP_SET_ROWS:
                    // always: the cache it writes is the engine's (recorded
                    // where it can be, on the host otherwise). src[0] is the
                    // rows, src[1] the indices, src[2] the destination
                    // (ggml_set_rows())
                    return node->src[0]->type == GGML_TYPE_F32 &&
                        (node->src[1]->type == GGML_TYPE_I64 || node->src[1]->type == GGML_TYPE_I32) &&
                        (node->type == GGML_TYPE_F16 || node->type == GGML_TYPE_F32 ||
                            node->type == GGML_TYPE_BF16);
                case GGML_OP_FLASH_ATTN_EXT:
                    return supports_attention(node);
                default:
                    return false;
                }
            }

            // RMS_NORM and the MUL by its weight are one replay. An ARGMAX may
            // find the tokens of later ones, too, which then only take theirs
            int start(ggml_cgraph const* graph, int i) override
            {
                ggml_tensor const* const node = graph->nodes[i];
                if (node->op == GGML_OP_ARGMAX)
                {
                    run_argmax(graph, i);
                    return 1;
                }
                if (node->op != GGML_OP_RMS_NORM)
                {
                    start(node);
                    return 1;
                }
                ggml_tensor const* const mul = i + 1 < graph->n_nodes ? graph->nodes[i + 1] : nullptr;
                if (mul == nullptr || !ggml_can_fuse(graph, i, {GGML_OP_RMS_NORM, GGML_OP_MUL}) ||
                    mul->src[0] != node || !supports_norm_weight(mul))
                {
                    // the norm is recorded with its weight only; a norm
                    // whose MUL the scheduler put elsewhere (a split's
                    // border, the weight on the CPU) runs on the host
                    run_on_host(node);
                    return 1;
                }
                run_norm(node, mul);
                return 2;
            }

            void start(ggml_tensor const* node) override
            {
                switch (node->op)
                {
                case GGML_OP_MUL_MAT:
                    return run_product(node);
                case GGML_OP_ROPE:
                    return run_rope(node);
                case GGML_OP_MUL:
                    // a norm's MUL without its norm (that one ran elsewhere)
                    return run_on_host(node);
                case GGML_OP_ADD:
                    return run_elementwise("ADD", node, {"in0", "in1", "out"});
                case GGML_OP_GLU:
                    return run_elementwise("GLU", node, {"in0", "in1", "out"});
                case GGML_OP_GET_ROWS:
                    if (supports_copy_row(node))
                        return run_copy_row(node);
                    return run_on_host(node);
                case GGML_OP_PAD:
                    return run_pad(node);
                case GGML_OP_SET_ROWS:
                    if (kv_write_recorded(node))
                        return run_kv_write(node);
                    return run_on_host(node);
                case GGML_OP_FLASH_ATTN_EXT:
                    return run_attention(node);
                default:
                    throw std::runtime_error(std::string("ggml-tensix: ") + node->name + " (" +
                        ggml_op_desc(node) + ") can't run on its own here");
                }
            }

            void finish() override
            {
                // the per-step data is checked again in the next split
                positions_checked_ = nullptr;
                mask_checked_ = nullptr;
                try
                {
                    send_planned(true);
                }
                catch (...)
                {
                    planned_.clear();    // not in the next split
                    throw;
                }
                note_sent();
                for (auto& s : sequences_)
                    s.used = 0;
                wait_for_queue();
            }

        private:
            // For what was sent; what is only planned stays so
            void wait_for_queue()
            {
                if (broken_)
                    throw std::runtime_error(broken_message);
                if (!pending_)
                    return;
                zone const z("wait for the card");
                doing const wait(work::waiting);
                stopwatch const watch;
                std::uint32_t looks = 0;    // of HPX's scheduling loop
                use_queue([&] {
                    std::uint32_t const marker = cq_->record_marker(device_, workers_);
                    while (program_zones_->active() && !cq_->marker_reached(marker))
                    {
                        if (!program_zones_->show_some())
                            chip_->memory().yield();
                    }
#if defined(GGML_TENSIX_HPX)
                    if (calls_for_look_ != 0 && card_wait::possible())
                    {
                        looks = card_wait::until(*chip_, marker, calls_for_look_);
                        return;
                    }
#endif
                    cq_->wait_for_marker(marker);
                });
                program_zones_->all_done();
                chip_->note_state(cq_->state(), workers_);
                pending_ = false;
                if (log_times())
                    GGML_LOG_DEBUG("ggml-tensix: engine waited %.3f ms, %u looks\n", watch.ms(), looks);
            }

#if defined(GGML_TENSIX_HPX)
            // GGML_TENSIX_WAIT=poll or poll:N, see ggml-tensix.h. 0 without it.
            // Read before the chip is opened: an error later would leave it
            // with commands that nobody waits for
            static std::uint32_t calls_for_look()
            {
                std::string const wait = env("GGML_TENSIX_WAIT");
                if (wait.empty())
                    return 0;
                if (wait == "poll")
                    return card_wait::default_calls;
                std::uint32_t calls = 0;
                char const* const end = wait.data() + wait.size();
                if (wait.starts_with("poll:") && std::from_chars(wait.data() + 5, end, calls).ptr == end && calls != 0)
                    return calls;
                throw std::runtime_error("GGML_TENSIX_WAIT has to be poll or poll:N");
            }
#endif

            static constexpr char const* broken_message =
                "ggml-tensix: writing to the command queue failed before, it can't be used any more";

            // Everything that writes to the queue goes through here. After a
            // failure, what the queue holds may be incomplete: anything put
            // behind it could make the chip read garbage and hang. So the queue
            // is left alone for good, and the chip's provider, which isn't told
            // of a new state, doesn't give it back to the host. That goes for
            // failures before anything was written as well, such as an argument
            // the list doesn't have: they can't be told apart here.
            template <typename F>
            void use_queue(F&& f)
            {
                try
                {
                    chip_->note_replaying();
                    f();
                }
                catch (...)
                {
                    broken_ = true;
                    throw;
                }
            }

            static std::size_t round_up(std::size_t n, std::size_t to) noexcept
            {
                return (n + to - 1) / to * to;
            }

            static float op_float(ggml_tensor const* t, int i) noexcept
            {
                return ggml_get_op_params_f32(t, i);
            }

            // The bundle says where the recordings and the tensors go. One made
            // with other settings of tt-metal than the device was opened with
            // (without TT_METAL_DRAM_BACKED_CQ, say) could put them over the
            // command queue. All queues up to ours are checked, and before the
            // first write.
            void check_clear_of_queue(replay::Handover const& handover) const
            {
                auto const& cq = handover.cq;
                std::int64_t const begin = cq.dram_base;
                std::int64_t const end = begin + (std::int64_t(cq.cq_id) + 1) * cq.cq_size;
                for (auto const& bank : device_.dram_banks)
                {
                    if (bank.noc_x != cq.dram_noc_x || bank.noc_y != cq.dram_noc_y)
                        continue;
                    auto const check = [&](bundle::region const& region) {
                        std::int64_t const first = std::int64_t(region.address) + bank.offset;
                        if (first < end && first + std::int64_t(region.size_per_bank) > begin)
                            throw std::runtime_error("ggml-tensix: the bundle uses the memory of the device's "
                                                     "command queue: it was recorded with other settings");
                    };
                    check(bundle_.dram);
                    for_each_reserved(check);
                }
            }

            // The memory that the bundle's recordings need where they were
            // made. The commands of a sequence don't, see bundle::sequence.
            template <typename F>
            void for_each_reserved(F&& f) const
            {
                for (auto const& r : bundle_.recordings)
                    std::ranges::for_each(r.reserved, f);
                for (auto const& s : bundle_.sequences)
                    std::ranges::for_each(s.binaries, f);
            }

            static ttsl::Span<std::byte const> image_of(std::string const& image)
            {
                return {reinterpret_cast<std::byte const*>(image.data()), image.size()};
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
                    dlsym(lib, open_chip_name));
                if (open == nullptr)
                    throw std::runtime_error("ggml-tensix: " + path +
                        " has no " + open_chip_name +
                        ": not a chip library, or one of another version of ggml-tensix");
                char error[512] = {};
                chip_ = open(bundle_.recorded_on, env("GGML_TENSIX_CHIP_OPTIONS").c_str(), error,
                    sizeof(error));
                if (chip_ == nullptr)
                    throw std::runtime_error(std::string("ggml-tensix: can't open the chip: ") + error);
            }

            // The engine's own tensors: the cos and sin rows of rope, the
            // positions attention reads (a page of bank 0 per token), the tables
            // of a step's parts (step_part), the transposed q and output of
            // attention (every token's heads as rows of tiles), the rows that
            // PAD copies, and the tokens that ARGMAX finds in several rows.
            // Zero to begin with, so that the rows nothing has written are zero.
            void allocate_own_buffers()
            {
                auto own = [&](std::size_t bytes) {
                    std::size_t const size = round_up(std::max<std::size_t>(bytes, 1), alignment());
                    device_address const a = allocate(size);
                    if (a == 0)
                        throw std::runtime_error("ggml-tensix: no memory for the engine's own buffers");
                    fill(a, 0, size);
                    return a;
                };
                std::size_t const rope_tiles = head_size_ / layout::tile;    // 32 rows
                cos_ = own(extent(rope_tiles, layout::bf16_tile_bytes));
                sin_ = own(extent(rope_tiles, layout::bf16_tile_bytes));
                cur_pos_ = own(max_rows * page_ * banks_);
                write_parts_.at = own(parts_bytes());
                attention_parts_.at = own(parts_bytes());
                std::size_t const heads_tiles = layout::tile * head_size_ / layout::tile;    // [1, 32, 32, head]
                attention_q_ = own(extent(heads_tiles, layout::bf16_tile_bytes));
                attention_out_ = own(extent(heads_tiles, layout::bf16_tile_bytes));
                rope_scratch_ = own(extent(heads_tiles, layout::bf16_tile_bytes));
                rows_in_use_ = own(extent(1, layout::bf16_tile_bytes));
                tokens_ = own(extent(1, layout::tile * sizeof(std::int32_t)));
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
                // What was written has to arrive before the commands of a later
                // replay. That fence has to be here: it waits for the writes of
                // its own core only, and an HPX thread may be on another one
                // when it replays
                if (write)
                    memory.fence();
            }

            // Where a tensor (its root) or one of the engine's own is, as an
            // interleaved buffer of its own
            std::uint64_t bank_address_of(device_address a) const
            {
                return range_.address + (a - first_address) / banks_;
            }
            std::uint64_t bank_address_of_root(ggml_tensor const* root) const
            {
                return bank_address_of(address_of(root->data));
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

            ///////////////////////////////////////////////////////////////////
            // Shapes and layouts

            static bool is_2d(ggml_tensor const* t) noexcept
            {
                return t->ne[2] == 1 && t->ne[3] == 1 && ggml_is_contiguous(t);
            }

            static std::size_t tiles_of(ggml_tensor const* t) noexcept
            {
                return std::size_t(t->ne[0]) * std::size_t(t->ne[1]) / layout::tile_values;
            }

            loaded_recording const* product_recording(ggml_tensor const* weights) const
            {
                for (auto const& r : recordings_)
                {
                    if (r.recording->op == "MUL_MAT" && weights->ne[0] == r.recording->k &&
                        weights->ne[1] == r.recording->n)
                        return &r;
                }
                return nullptr;
            }

            bool is_weight_shape(ggml_tensor const* t) const
            {
                return is_2d(t) && product_recording(t) != nullptr &&
                    (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 ||
                        t->type == GGML_TYPE_BF16 || t->type == GGML_TYPE_Q8_0);
            }

            // An F32 tensor's tokens and values per token if it can be an
            // activation, from its shape alone (views included): per head
            // [head size, heads, tokens] when ne[0] is the head size
            // (attention's output has the streams as another dimension, each
            // with the same number of tokens), else [width, tokens]
            std::optional<rows_and_columns> geometry(ggml_tensor const* t) const
            {
                if (t->type != GGML_TYPE_F32)
                    return std::nullopt;
                rows_and_columns a;
                if (head_size_ != 0 && t->ne[0] == std::int64_t(head_size_))
                    a = {std::size_t(t->ne[2] * t->ne[3]), std::size_t(t->ne[0] * t->ne[1])};
                else if (t->ne[2] == 1 && t->ne[3] == 1)
                    a = {std::size_t(t->ne[1]), std::size_t(t->ne[0])};
                else
                    return std::nullopt;
                if (a.rows == 0 || a.rows > max_rows || a.cols % layout::tile != 0)
                    return std::nullopt;
                return a;
            }

            std::optional<rows_and_columns> activation_shape(ggml_tensor const* t) const
            {
                return ggml_is_contiguous(t) ? geometry(t) : std::nullopt;
            }

            // llama.cpp's K or V of a layer, up to the recorded capacity of
            // cells for each stream. The streams after the first have to
            // start in bank 0, too.
            bool is_cache_shape(ggml_tensor const* t) const
            {
                return capacity_ != 0 && t->type == GGML_TYPE_F16 && ggml_is_contiguous(t) &&
                    t->ne[0] == std::int64_t(kv_heads_ * head_size_) && t->ne[1] % layout::tile == 0 &&
                    t->ne[1] <= std::int64_t(capacity_) && t->ne[3] == 1 &&
                    (t->ne[2] == 1 || cache_tiles() % banks_ == 0);
            }

            // Of one stream
            std::size_t cache_tiles() const noexcept
            {
                return kv_heads_ * capacity_ / layout::tile * head_size_ / layout::tile;
            }

            // How far a stream's tiles are after those of the one before it,
            // in every bank
            std::size_t stream_bank_bytes() const noexcept
            {
                return cache_tiles() / banks_ * layout::bf16_tile_bytes;
            }

            // Weight shapes (1024 rows or more) and activation shapes (32
            // rows at most) can't be mistaken for each other. An activation
            // of one token and a vector of weights (a norm's) have the same
            // layout, so a vector may be in a buffer of weights; activations
            // of more tokens only in other buffers, and weights only in
            // buffers not marked as computed (ggml-alloc's).
            kind layout_of(ggml_tensor const* root) const
            {
                auto const usage = root->buffer != nullptr ?
                    ggml_backend_buffer_get_usage(root->buffer) :
                    GGML_BACKEND_BUFFER_USAGE_ANY;
                if (usage != GGML_BACKEND_BUFFER_USAGE_COMPUTE && is_weight_shape(root))
                    return kind::weights;
                if (usage == GGML_BACKEND_BUFFER_USAGE_ANY && is_cache_shape(root))
                    return kind::cache;
                if (auto const a = activation_shape(root);
                    a && (usage != GGML_BACKEND_BUFFER_USAGE_WEIGHTS || ggml_n_dims(root) == 1))
                    return kind::activations;
                return kind::raw;
            }

            // The bank address a recording reads tensor t at, as an
            // interleaved buffer of tiles, if t is in layout k and starts at a
            // page of bank 0: its root's address, or for a view of whole
            // columns of an activation (with the root's strides) the root's
            // moved by the tiles before it, or for a view of a cache that
            // starts with a stream the root's moved by the streams before it
            std::optional<std::uint32_t> address_for(ggml_tensor const* t, kind k) const
            {
                ggml_tensor const* const root = root_of(t);
                if (layout_of(root) != k)
                    return std::nullopt;
                std::size_t const offset = offset_in_root(t);
                std::size_t page = 0;
                if (offset != 0 && k == kind::cache)
                {
                    if (offset % root->nb[2] != 0)
                        return std::nullopt;
                    page = offset / root->nb[2] * cache_tiles();
                }
                else if (offset != 0)
                {
                    auto const a = activation_shape(root);
                    std::size_t const value = offset / sizeof(float);
                    if (k != kind::activations || offset % (sizeof(float) * layout::tile) != 0 ||
                        value >= a->cols || !std::equal(t->nb + 1, t->nb + GGML_MAX_DIMS, root->nb + 1))
                        return std::nullopt;
                    page = value / layout::tile;
                    if (page % banks_ != 0)
                        return std::nullopt;
                }
                std::size_t const page_size =
                    k == kind::weights ? layout::bfp8_tile_bytes : layout::bf16_tile_bytes;
                return static_cast<std::uint32_t>(bank_address_of_root(root) + page / banks_ * page_size);
            }

            // The same, where a recording needs it: fails loudly
            std::uint32_t address_of_tensor(ggml_tensor const* t, kind k) const
            {
                auto const a = address_for(t, k);
                if (!a)
                    throw std::runtime_error(std::string("ggml-tensix: ") + t->name +
                        " isn't in the layout its recording reads");
                return *a;
            }

            std::uint32_t address_of_own(device_address a) const
            {
                return static_cast<std::uint32_t>(bank_address_of(a));
            }

            ///////////////////////////////////////////////////////////////////
            // Conversions on the host

            // Weights: ggml's N rows of K values, any of the types, into the
            // bfloat8_b tiles of the K x N matrix. A block of tile columns
            // (ggml's rows) at a time, see weights_block
            void write_weights(ggml_tensor const* t, void const* from)
            {
                std::size_t const k = t->ne[0], n = t->ne[1];
                std::size_t const tile_rows = k / layout::tile, tile_columns = n / layout::tile;
                std::vector<std::uint8_t> tiles;
                for (std::size_t first = 0; first < n; first += weights_block)
                {
                    std::size_t const columns = std::min(weights_block, n - first);
                    // the block's tiles in one of the matrix's tile rows
                    std::size_t const row_bytes = columns / layout::tile * layout::bfp8_tile_bytes;
                    tiles.resize(tile_rows * row_bytes);
                    convert_weights(t->type,
                        static_cast<std::uint8_t const*>(from) + first * ggml_row_size(t->type, std::int64_t(k)), k,
                        columns, tiles.data());
                    if (columns == n)
                    {
                        transfer(bank_address_of_root(t), layout::bfp8_tile_bytes, 0, tiles.size(), tiles.data(), true);
                        return;
                    }
                    for (std::size_t r = 0; r != tile_rows; ++r)
                    {
                        std::size_t const page = r * tile_columns + first / layout::tile;
                        transfer(bank_address_of_root(t), layout::bfp8_tile_bytes, page * layout::bfp8_tile_bytes,
                            row_bytes, tiles.data() + r * row_bytes, true);
                    }
                }
            }

            // A weight's tiles as they are, whole pages
            void transfer_weight(
                ggml_tensor const* t, std::size_t offset, std::size_t size, std::uint8_t* host, bool write)
            {
                tiles_size const tiles = weight_tiles_size(t);
                if (tiles.all == 0)
                    throw std::runtime_error(std::string(t->name) + " is no weight in tiles");
                if (offset % tiles.page != 0 || size % tiles.page != 0 || offset > tiles.all ||
                    size > tiles.all - offset)
                {
                    throw std::runtime_error(std::to_string(size) + " bytes from " + std::to_string(offset) +
                        " on aren't whole tiles of " + t->name + ", which has " + std::to_string(tiles.all) +
                        " bytes in tiles of " + std::to_string(tiles.page));
                }
                transfer(bank_address_of_root(t), tiles.page, offset, size, host, write);
            }

            // And back, in ggml's type, in the same blocks: only for products
            // that run on the CPU
            std::vector<std::uint8_t> read_weights(ggml_tensor const* t) const
            {
                std::size_t const k = t->ne[0], n = t->ne[1];
                std::size_t const tile_rows = k / layout::tile, tile_columns = n / layout::tile;
                std::vector<std::uint8_t> bytes(ggml_nbytes(t));
                std::vector<std::uint8_t> tiles;
                std::vector<float> rows;
                for (std::size_t first = 0; first < n; first += weights_block)
                {
                    std::size_t const columns = std::min(weights_block, n - first);
                    std::size_t const row_bytes = columns / layout::tile * layout::bfp8_tile_bytes;
                    tiles.resize(tile_rows * row_bytes);
                    for (std::size_t r = 0; r != tile_rows; ++r)
                    {
                        std::size_t const page = r * tile_columns + first / layout::tile;
                        const_cast<replay_engine*>(this)->transfer(bank_address_of_root(t), layout::bfp8_tile_bytes,
                            page * layout::bfp8_tile_bytes, row_bytes, tiles.data() + r * row_bytes, false);
                    }
                    std::vector<float> const kn = layout::unpack_bfp8(k, columns, tiles.data());
                    rows.resize(k * columns);
                    for (std::size_t c = 0; c != columns; ++c)
                    {
                        for (std::size_t r = 0; r != k; ++r)
                            rows[c * k + r] = kn[r * columns + c];
                    }
                    std::uint8_t* const to = bytes.data() + first * ggml_row_size(t->type, std::int64_t(k));
                    std::int64_t const values = std::int64_t(k * columns);
                    switch (t->type)
                    {
                    case GGML_TYPE_F32:
                        std::memcpy(to, rows.data(), rows.size() * sizeof(float));
                        break;
                    case GGML_TYPE_F16:
                        ggml_fp32_to_fp16_row(rows.data(), reinterpret_cast<ggml_fp16_t*>(to), values);
                        break;
                    case GGML_TYPE_BF16:
                        ggml_fp32_to_bf16_row(rows.data(), reinterpret_cast<ggml_bf16_t*>(to), values);
                        break;
                    default:
                        ggml_quantize_chunk(
                            t->type, rows.data(), to, 0, std::int64_t(columns), std::int64_t(k), nullptr);
                        break;
                    }
                }
                return bytes;
            }

            // Activations: a token per row of one row of bfloat16 tiles
            void write_activations(ggml_tensor const* t, float const* values)
            {
                auto const a = *activation_shape(t);
                std::vector<std::uint16_t> tiles(layout::tile * a.cols);
                layout::tilize_bf16(a.rows, a.cols, values, tiles.data());
                transfer(bank_address_of_root(t), layout::bf16_tile_bytes, 0, tiles.size() * 2,
                    reinterpret_cast<std::uint8_t*>(tiles.data()), true);
            }
            // The tokens' rows [first, last), and only those: the output
            // layer's 4748 tiles have 9.7 MB, a token's logits in them 0.3 MB.
            // A tile is four faces of 16 x 16 values, the upper two hold its
            // rows 0 to 15.
            void read_activations(ggml_tensor const* t, std::size_t first, std::size_t last, float* values) const
            {
                auto const a = *activation_shape(t);
                constexpr std::size_t side = layout::tile / 2;    // of a face
                constexpr std::size_t face_values = side * side;
                std::uint16_t face[face_values];
                auto& memory = chip_->memory();
                std::uint64_t const base = bank_address_of_root(t);
                for (std::size_t bank = 0; bank != banks_; ++bank)
                {
                    auto const& b = device_.dram_banks[bank];
                    for (std::size_t page = bank; page < a.cols / layout::tile; page += banks_)
                    {
                        std::uint64_t const from =
                            std::uint64_t(std::int64_t(base + page / banks_ * layout::bf16_tile_bytes) + b.offset);
                        for (std::size_t f = 0; f != 4; ++f)
                        {
                            std::size_t const above = f / 2 * side;    // the tile's rows above this face
                            std::size_t const lo = std::max(first, above), hi = std::min(last, above + side);
                            if (lo >= hi)
                                continue;
                            memory.read(b.noc_x, b.noc_y,
                                from + f * sizeof(face) + (lo - above) * side * sizeof(std::uint16_t), face,
                                (hi - lo) * side * sizeof(std::uint16_t));
                            for (std::size_t r = 0; r != hi - lo; ++r)
                            {
                                float* const to =
                                    values + (lo - first + r) * a.cols + page * layout::tile + f % 2 * side;
                                for (std::size_t c = 0; c != side; ++c)
                                    to[c] = layout::from_bf16(face[r * side + c]);
                            }
                        }
                    }
                }
            }

            // The cells [first, last) of a cache, counted over all streams as
            // llama.cpp's KV indices are: those of whole rows of tiles, as
            // many as it takes for some bytes of the tensor, which start
            // `skipped` bytes after the first cell's. A stream has a whole
            // number of rows of tiles (is_cache_shape()).
            struct cache_part
            {
                std::size_t first, last, skipped;
            };
            cache_part cache_part_of(ggml_tensor const* root, std::size_t at, std::size_t size) const
            {
                std::size_t const bytes = root->nb[1] * layout::tile;    // of a row of tiles
                std::size_t const first = at / bytes, last = (at + size + bytes - 1) / bytes;
                return {first * layout::tile, last * layout::tile, at - first * bytes};
            }

            // The KV cache: llama.cpp's [heads * head size, cells, streams] in
            // F16 and the device's tiles of each stream and head. Calls f for
            // each stream that the part has cells of, with the stream, its
            // first cell in the part, how many there are, and where the first
            // one's values are among the part's.
            template <typename F>
            void for_each_stream(ggml_tensor const* t, cache_part const& part, F&& f) const
            {
                std::size_t const cells = t->ne[1];
                for (std::size_t from = part.first; from < part.last;)
                {
                    std::size_t const stream = from / cells;
                    std::size_t const to = std::min(part.last, (stream + 1) * cells);
                    f(stream, from - stream * cells, to - from, (from - part.first) * kv_heads_ * head_size_);
                    from = to;
                }
            }

            // The tiles of `cells` cells of a stream, from cell `first` on, a
            // head at a time: written from or read into the host's, which are
            // one head after the other, too
            void transfer_cache(ggml_tensor const* t, std::size_t stream, std::size_t first, std::size_t cells,
                std::uint16_t* tiles, bool write)
            {
                std::size_t const head_bytes = capacity_ * head_size_ * sizeof(std::uint16_t);
                std::size_t const values = cells * head_size_;    // of a head
                for (std::size_t h = 0; h != kv_heads_; ++h)
                {
                    transfer(bank_address_of_root(t) + stream * stream_bank_bytes(), layout::bf16_tile_bytes,
                        h * head_bytes + first * head_size_ * sizeof(std::uint16_t), values * sizeof(std::uint16_t),
                        reinterpret_cast<std::uint8_t*>(tiles + h * values), write);
                }
            }
            // Throws unless these are whole rows of tiles inside the cache
            void check_cache_rows(
                ggml_tensor const* t, std::size_t stream, std::size_t first, std::size_t cells) const
            {
                if (cache_row_size(t) == 0)
                    throw std::runtime_error(std::string(t->name) + " is no KV cache in tiles");
                std::size_t const all = t->ne[1];
                if (first % layout::tile != 0 || cells % layout::tile != 0)
                    throw std::runtime_error("cells that aren't whole rows of tiles");
                if (stream >= std::size_t(t->ne[2]) || first > all || cells > all - first)
                    throw std::runtime_error("cells outside of the KV cache");
            }
            void write_cache(ggml_tensor const* t, cache_part const& part, ggml_fp16_t const* values)
            {
                for_each_stream(t, part, [&](std::size_t stream, std::size_t first, std::size_t cells, std::size_t at) {
                    std::size_t const per_head = cells * head_size_;
                    std::vector<std::uint16_t> tiles(kv_heads_ * per_head);
                    for (std::size_t cell = 0; cell != cells; ++cell)
                    {
                        for (std::size_t c = 0; c != kv_heads_ * head_size_; ++c)
                        {
                            std::size_t const h = c / head_size_, d = c % head_size_;
                            tiles[h * per_head + layout::tiled_index(cell, d, head_size_)] =
                                layout::to_bf16(ggml_fp16_to_fp32(values[at + cell * kv_heads_ * head_size_ + c]));
                        }
                    }
                    transfer_cache(t, stream, first, cells, tiles.data(), true);
                });
            }
            void read_cache(ggml_tensor const* t, cache_part const& part, ggml_fp16_t* values) const
            {
                for_each_stream(t, part, [&](std::size_t stream, std::size_t first, std::size_t cells, std::size_t at) {
                    std::size_t const per_head = cells * head_size_;
                    std::vector<std::uint16_t> tiles(kv_heads_ * per_head);
                    const_cast<replay_engine*>(this)->transfer_cache(t, stream, first, cells, tiles.data(), false);
                    for (std::size_t cell = 0; cell != cells; ++cell)
                    {
                        for (std::size_t c = 0; c != kv_heads_ * head_size_; ++c)
                        {
                            std::size_t const h = c / head_size_, d = c % head_size_;
                            values[at + cell * kv_heads_ * head_size_ + c] = ggml_fp32_to_fp16(
                                layout::from_bf16(tiles[h * per_head + layout::tiled_index(cell, d, head_size_)]));
                        }
                    }
                });
            }

            // A small raw tensor's values on the host (positions, indices,
            // the mask): read from the card, where the host wrote them before
            // the split, so no replay of this split has touched them
            template <typename T>
            std::vector<T> read_values(ggml_tensor const* t, std::size_t n) const
            {
                std::vector<T> v(n);
                zone const z("read values");
                doing const reading(work::reading);
                stopwatch const watch;
                read(v.data(), address_of(t->data), n * sizeof(T));
                if (log_times())
                    GGML_LOG_DEBUG("ggml-tensix: engine read %zu bytes in %.3f ms (%s)\n", n * sizeof(T), watch.ms(),
                        t->name);
                return v;
            }

            ///////////////////////////////////////////////////////////////////
            // Recordings and replays

            loaded_recording* find_recording(char const* op, std::vector<std::uint32_t> const& shape) const
            {
                for (auto const& r : recordings_)
                {
                    if (r.recording->op == op && r.recording->shape == shape)
                        return const_cast<loaded_recording*>(&r);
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

            // Replays r with its tensor parameters at the given bank addresses
            // and its runtime parameters at the given values: now, or together
            // with the next ones if they may become a sequence
            void replay_with(loaded_recording& r,
                std::initializer_list<std::pair<char const*, std::uint32_t>> tensors,
                std::vector<std::pair<std::string, std::uint32_t>> const& runtime = {})
            {
                planned_.push_back({&r, tensors, runtime});
                send_planned(false);
            }

            // Whether the planned replays are the first ones of s, or all of
            // it. Each has to give all of its parameters: what isn't given
            // keeps the value it was recorded with, which is another one in the
            // sequence.
            bool may_become(loaded_sequence const& s) const
            {
                std::size_t const n = std::min(planned_.size(), s.operations.size());
                return std::equal(planned_.begin(), planned_.begin() + std::ptrdiff_t(n), s.operations.begin(),
                    [](planned_replay const& p, loaded_recording const* r) {
                        return p.recording == r && p.tensors.size() == r->recording->parameters.size() &&
                            p.runtime.size() == r->recording->runtime.size();
                    });
            }

            // Sends the planned replays, in order: the longest sequence that
            // they begin with, or the first one alone. Keeps them as long as
            // they may still become a sequence, unless all have to go.
            void send_planned(bool all)
            {
                while (!planned_.empty())
                {
                    loaded_sequence* found = nullptr;
                    for (auto& s : sequences_)
                    {
                        if (!may_become(s))
                            continue;
                        if (planned_.size() < s.operations.size())
                        {
                            if (!all)
                                return;
                        }
                        else if (found == nullptr || found->operations.size() < s.operations.size())
                        {
                            found = &s;
                        }
                    }
                    loaded_list* const copy = found != nullptr ? next_copy(*found) : nullptr;
                    std::size_t const n = copy != nullptr ? found->operations.size() : 1;
                    // taken out first: after a failure they aren't sent again
                    std::vector<planned_replay> replays(std::make_move_iterator(planned_.begin()),
                        std::make_move_iterator(planned_.begin() + std::ptrdiff_t(n)));
                    planned_.erase(planned_.begin(), planned_.begin() + std::ptrdiff_t(n));
                    loaded_list& list = copy != nullptr ? *copy : replays.front().recording->list;
                    ++(copy != nullptr ? sequences_sent_ : singles_sent_);
                    send(list, std::move(replays), copy != nullptr);
                }
            }

            // The copy of s for the next time that this split has it; none if
            // there is no memory for another one
            loaded_list* next_copy(loaded_sequence& s)
            {
                if (s.used == s.copies.size() && !s.no_room)
                {
                    zone const z("load a sequence");
                    device_address const at = allocate(std::size_t(s.sequence->commands.size_per_bank) * banks_);
                    if (at == 0)
                    {
                        s.no_room = true;
                        GGML_LOG_WARN("ggml-tensix: no memory for copy %zu of sequence %s, its operations are "
                                      "replayed one by one\n",
                            s.copies.size() + 1, s.sequence->name.c_str());
                    }
                    else
                    {
                        replay::CommandList list(image_of(s.sequence->image), device_, {0, 0}, bank_address_of(at));
                        // the first one brings the kernels for all
                        list.write_to_device(chip_->memory(), s.copies.empty());
                        list.release_host_copies();
                        // only now: one that failed halfway must not be replayed
                        s.copies.push_back(loaded_list{std::move(list), {}});
                    }
                }
                return s.used == s.copies.size() ? nullptr : &s.copies[s.used++];
            }

            // Replays l for these replays, patching what changed since the last
            // time: a tensor parameter's recorded words with the tensor's bank
            // address in front
            void send(loaded_list& l, std::vector<planned_replay> replays, bool sequence)
            {
                replay::ArgPatch patch;
                for (std::size_t i = 0; i != replays.size(); ++i)
                {
                    auto const& [recording, tensors, runtime] = replays[i];
                    planned_replay const* const before = i < l.patched.size() ? &l.patched[i] : nullptr;
                    auto const name_of = [&](std::string const& name) {
                        return sequence ? bundle::parameter_name(i, name) : name;
                    };
                    for (std::size_t p = 0; p != tensors.size(); ++p)
                    {
                        if (before != nullptr && p < before->tensors.size() && before->tensors[p] == tensors[p])
                            continue;
                        auto const& [name, address] = tensors[p];
                        std::vector<std::uint32_t> words = parameter(*recording, name).words;
                        words.front() = address;
                        patch.tensor_args.emplace(name_of(name), std::move(words));
                    }
                    for (std::size_t p = 0; p != runtime.size(); ++p)
                    {
                        if (before == nullptr || p >= before->runtime.size() || before->runtime[p] != runtime[p])
                            patch.runtime_args.emplace(name_of(runtime[p].first), runtime[p].second);
                    }
                }
                if (broken_)
                    throw std::runtime_error(broken_message);
                pending_ = true;    // from here on, so that a failure halfway counts
                doing const sending(work::sending);
                if (!patch.tensor_args.empty() || !patch.runtime_args.empty())
                {
                    zone const z("write arguments");
                    use_queue([&] { l.list.update_args(*cq_, patch); });
                }
                // what the device holds is remembered once the patch is queued,
                // so a failure can't leave a value it doesn't have
                l.patched = std::move(replays);
                {
                    zone const z(sequence ? "write commands of a sequence" : "write commands");
                    use_queue([&] { l.list.replay(*cq_, workers_); });
                }
                if (program_zones_->active())
                {
                    std::vector<char const*> names;
                    for (planned_replay const& p : l.patched)
                        names.push_back(p.recording->recording->name.c_str());
                    program_zones_->sent(names, l.list.num_programs());
                }
                all_times().add_replay(sequence);
            }

            // Says it once for each kind of step that none of the sequences
            // was in it, although it has enough operations for one
            void note_sent()
            {
                std::size_t const singles = std::exchange(singles_sent_, 0);
                std::size_t const sequences = std::exchange(sequences_sent_, 0);
                if (singles + sequences == 0)
                    return;
                if (log_times())
                    GGML_LOG_DEBUG("ggml-tensix: engine replayed %zu sequences and %zu single operations\n",
                        sequences, singles);
                bool const could = std::ranges::any_of(
                    sequences_, [&](loaded_sequence const& s) { return s.operations.size() <= singles; });
                if (sequences == 0 && could && without_sequence_.insert(singles).second)
                    GGML_LOG_INFO("ggml-tensix: no sequence of the bundle is in this step, its %zu operations are "
                                  "replayed one by one\n",
                        singles);
            }

            // Data a replay reads (rope's rows, attention's position) is
            // written directly; what is still queued may read the old values.
            // What is only planned stays so, if it doesn't read this data.
            void before_rewriting_data(device_address own, std::size_t size)
            {
                std::uint32_t const first = address_of_own(own);
                std::uint32_t const last = first + std::uint32_t(round_up(size, alignment()) / banks_);
                bool const read = std::ranges::any_of(planned_, [&](planned_replay const& p) {
                    return std::ranges::any_of(
                        p.tensors, [&](auto const& t) { return t.second >= first && t.second < last; });
                });
                if (read)
                    send_planned(true);
                wait_for_queue();
            }

            ///////////////////////////////////////////////////////////////////
            // MUL_MAT

            // The weights of a recorded shape and up to the recorded number of
            // rows; and yes to llama.cpp asking where to put its weights
            bool supports_product(ggml_tensor const* node) const
            {
                if (node->src[2] != nullptr || node->src[3] != nullptr)
                    return false;
                ggml_tensor const* const a = node->src[0];
                ggml_tensor const* const b = node->src[1];
                loaded_recording const* const r = product_recording(a);
                if (r == nullptr || !is_weight_shape(a))
                    return false;
                ggml_tensor const* const root = root_of(a);
                // a part of a weight can't: the tiles are those of the whole
                if (offset_in_root(a) != 0 || !ggml_are_same_shape(a, root) || !ggml_are_same_stride(a, root))
                    return false;
                if (is_probe(root))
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
                if (layout_of(root) != kind::weights || node->type != GGML_TYPE_F32)
                    return false;
                auto const x = activation_shape(b);
                return x && b->ne[0] == a->ne[0] && x->cols == std::size_t(a->ne[0]) &&
                    b->ne[1] <= std::int64_t(r->recording->m) &&
                    address_for(b, kind::activations).has_value() && geometry(node).has_value();
            }

            static bool is_probe(ggml_tensor const* root)
            {
                return root->buffer == nullptr || ggml_backend_buffer_get_size(root->buffer) == 0;
            }

            void run_product(ggml_tensor const* node)
            {
                ggml_tensor const* const a = node->src[0];
                loaded_recording& r = *const_cast<loaded_recording*>(product_recording(a));
                replay_with(r, {{"input", address_of_tensor(node->src[1], kind::activations)},
                                   {"weights", address_of_tensor(a, kind::weights)},
                                   {"output", address_of_tensor(node, kind::activations)}});
            }

            ///////////////////////////////////////////////////////////////////
            // RMS_NORM + MUL

            // The norm over ne[0] of x: of a whole token's row, or of each
            // head; with the recorded epsilon
            loaded_recording* norm_recording(ggml_tensor const* x, float eps) const
            {
                auto const a = activation_shape(x);
                if (!a)
                    return nullptr;
                std::uint32_t const width = std::uint32_t(x->ne[0]);
                loaded_recording* const r =
                    find_recording("RMS_NORM", {1, std::uint32_t(a->cols / width), 32, width});
                if (r == nullptr || float(r->recording->attribute_or("eps", -1)) != eps)
                    return nullptr;
                return r;
            }

            // The MUL by a norm's weight (src1, a vector of ne[0]) after an
            // RMS norm, which is replayed with it; and yes to llama.cpp asking
            // where to put the weight
            bool supports_norm_weight(ggml_tensor const* node) const
            {
                ggml_tensor const* const x = node->src[0];
                ggml_tensor const* const w = node->src[1];
                if (w->type != GGML_TYPE_F32 || ggml_n_dims(w) != 1 || w->ne[0] != x->ne[0] ||
                    node->type != GGML_TYPE_F32)
                    return false;
                if (is_probe(root_of(w)))
                {
                    // the probe multiplies a tensor of the weight's shape
                    for (auto const& r : recordings_)
                    {
                        if (r.recording->op == "RMS_NORM" && r.recording->shape.back() == w->ne[0])
                            return true;
                    }
                    return false;
                }
                if (!ggml_are_same_shape(node, x) || !address_for(w, kind::activations) ||
                    !activation_shape(node))
                    return false;
                if (x->op == GGML_OP_RMS_NORM && norm_recording(x->src[0], op_float(x, 0)) != nullptr)
                    return true;    // replayed with its norm (start(graph, i))
                // a norm that ran elsewhere (another split: x is then the
                // scheduler's copy of its output) or can't be fused: the MUL
                // runs on the host (start(node))
                return activation_shape(x).has_value();
            }

            void run_norm(ggml_tensor const* norm, ggml_tensor const* mul)
            {
                loaded_recording& r = *norm_recording(norm->src[0], op_float(norm, 0));
                replay_with(r, {{"input", address_of_tensor(norm->src[0], kind::activations)},
                                   {"weight", address_of_tensor(mul->src[1], kind::activations)},
                                   {"output", address_of_tensor(mul, kind::activations)}});
            }

            ///////////////////////////////////////////////////////////////////
            // ROPE

            // NEOX rope of all head_size values of each head, positions as
            // I32, no YaRN, no frequency factors: Qwen3's
            bool supports_rope(ggml_tensor const* node) const
            {
                ggml_tensor const* const x = node->src[0];
                ggml_tensor const* const pos = node->src[1];
                auto const a = activation_shape(x);
                int const n_dims = ggml_get_op_params_i32(node, 1);
                int const mode = ggml_get_op_params_i32(node, 2);
                return a && head_size_ != 0 && x->ne[0] == std::int64_t(head_size_) && x->ne[3] == 1 &&
                    n_dims == int(head_size_) && mode == GGML_ROPE_TYPE_NEOX && node->src[2] == nullptr &&
                    pos->type == GGML_TYPE_I32 && pos->ne[0] == x->ne[2] && layout_of(root_of(pos)) == kind::raw &&
                    op_float(node, 6) == 1.0f && op_float(node, 7) == 0.0f && op_float(node, 8) == 1.0f &&
                    node->type == GGML_TYPE_F32 &&
                    find_recording("ROPE", {1, std::uint32_t(x->ne[1]), 32, std::uint32_t(head_size_)}) != nullptr &&
                    find_recording("CPY", {1, 1, 32, std::uint32_t(a->cols)}) != nullptr &&
                    address_for(x, kind::activations).has_value() && activation_shape(node).has_value();
            }

            // The cos and sin of each row's position, [32 rows, head_size] in
            // bfloat16 tiles (10c's "rows" form of rope), written when the
            // positions change: once per step, for all layers. Rows past the
            // tokens are zero, so what rope makes of those rows is, too.
            void write_rope_rows(ggml_tensor const* pos, std::size_t tokens, float freq_base)
            {
                if (positions_checked_ == pos && freq_base == rope_freq_base_)
                    return;
                std::vector<std::int32_t> const p = read_values<std::int32_t>(pos, tokens);
                if (p != rope_positions_ || freq_base != rope_freq_base_)
                {
                    // rope reads both, so one tells for the other
                    before_rewriting_data(cos_, extent(head_size_ / layout::tile, layout::bf16_tile_bytes));
                    zone const z("write positions");
                    std::size_t const half = head_size_ / 2;
                    std::vector<float> cos(layout::tile * head_size_, 0.0f), sin(cos.size(), 0.0f);
                    for (std::size_t r = 0; r != tokens; ++r)
                    {
                        for (std::size_t c = 0; c != head_size_; ++c)
                        {
                            // NEOX: column c and c + half rotate by the angle of c mod half
                            double const angle =
                                double(p[r]) * std::pow(double(freq_base), -2.0 * double(c % half) / double(head_size_));
                            cos[r * head_size_ + c] = float(std::cos(angle));
                            sin[r * head_size_ + c] = float(std::sin(angle));
                        }
                    }
                    std::vector<std::uint16_t> tiles(layout::tile * head_size_);
                    rope_positions_.clear();    // unknown if a transfer throws
                    for (auto [values, at] : {std::pair{&cos, cos_}, std::pair{&sin, sin_}})
                    {
                        layout::tilize_bf16(layout::tile, head_size_, values->data(), tiles.data());
                        transfer(bank_address_of(at), layout::bf16_tile_bytes, 0, tiles.size() * 2,
                            reinterpret_cast<std::uint8_t*>(tiles.data()), true);
                    }
                    rope_positions_ = p;
                    rope_freq_base_ = freq_base;
                }
                positions_checked_ = pos;
            }

            void run_rope(ggml_tensor const* node)
            {
                ggml_tensor const* const x = node->src[0];
                write_rope_rows(node->src[1], std::size_t(x->ne[2]), op_float(node, 5));
                loaded_recording& r =
                    *find_recording("ROPE", {1, std::uint32_t(x->ne[1]), 32, std::uint32_t(head_size_)});
                std::uint32_t const input = address_of_tensor(x, kind::activations);
                std::uint32_t const output = address_of_tensor(node, kind::activations);
                if (input != output)
                {
                    replay_with(r, {{"input", input}, {"cos", address_of_own(cos_)}, {"sin", address_of_own(sin_)},
                                       {"output", output}});
                    return;
                }
                // ggml-alloc computes a rope in place when it can, but
                // TT-NN's rotary_embedding reads the other half of a head's
                // row after it may have written the first: into a buffer of
                // the engine's (as large as q), then copied back. Replays run
                // in order.
                std::uint32_t const tmp = address_of_own(rope_scratch_);
                replay_with(r, {{"input", input}, {"cos", address_of_own(cos_)}, {"sin", address_of_own(sin_)},
                                   {"output", tmp}});
                replay_with(*find_recording("CPY", {1, 1, 32, std::uint32_t(activation_shape(node)->cols)}),
                    {{"in0", tmp}, {"out", output}});
            }

            ///////////////////////////////////////////////////////////////////
            // ADD, GLU, GET_ROWS

            // Two activations of one shape (no broadcasting) and an output of
            // it, of a recorded width
            loaded_recording* elementwise_recording(char const* op, ggml_tensor const* node) const
            {
                ggml_tensor const* const a = node->src[0];
                ggml_tensor const* const b = node->src[1];
                if (b == nullptr || !ggml_are_same_shape(a, b) || !ggml_are_same_shape(a, node))
                    return nullptr;
                auto const s = activation_shape(node);
                if (!s || !address_for(a, kind::activations) || !address_for(b, kind::activations) ||
                    !address_for(node, kind::activations))
                    return nullptr;
                return find_recording(op, {1, 1, 32, std::uint32_t(s->cols)});
            }

            void run_elementwise(char const* op, ggml_tensor const* node, std::array<char const*, 3> names)
            {
                loaded_recording& r = *elementwise_recording(op, node);
                replay_with(r, {{names[0], address_of_tensor(node->src[0], kind::activations)},
                                   {names[1], address_of_tensor(node->src[1], kind::activations)},
                                   {names[2], address_of_tensor(node, kind::activations)}});
            }

            // One row of an activation of one row: the row itself (the last
            // layer's output row when decoding, ids = [0]); more rows go to
            // the CPU
            bool supports_copy_row(ggml_tensor const* node) const
            {
                ggml_tensor const* const a = node->src[0];
                ggml_tensor const* const ids = node->src[1];
                auto const s = activation_shape(a);
                return s && s->rows == 1 && ggml_nelements(ids) == 1 && ids->type == GGML_TYPE_I32 &&
                    ggml_are_same_shape(a, node) && address_for(a, kind::activations) &&
                    address_for(node, kind::activations) &&
                    find_recording("CPY", {1, 1, 32, std::uint32_t(s->cols)}) != nullptr;
            }

            void run_copy_row(ggml_tensor const* node)
            {
                auto const s = *activation_shape(node);
                loaded_recording& r = *find_recording("CPY", {1, 1, 32, std::uint32_t(s.cols)});
                replay_with(r, {{"in0", address_of_tensor(node->src[0], kind::activations)},
                                   {"out", address_of_tensor(node, kind::activations)}});
            }

            ///////////////////////////////////////////////////////////////////
            // llama.cpp's greedy sampler in the graph: PAD adds a row of
            // zeros to the logits, ARGMAX takes the token of a row

            // Rows of zeros after an activation's own, up to 32 in all
            bool supports_pad(ggml_tensor const* node) const
            {
                ggml_tensor const* const a = node->src[0];
                // zeros before and after in each dimension, and whether
                // around the edges instead (ggml_pad_ext())
                for (int i = 0; i != 9; ++i)
                {
                    if (i != 3 && ggml_get_op_params_i32(node, i) != 0)
                        return false;
                }
                // per head, a row is something else
                return a->ne[2] == 1 && a->ne[0] != std::int64_t(head_size_) &&
                    address_for(a, kind::activations) && address_for(node, kind::activations) &&
                    activation_shape(a) && activation_shape(node) &&
                    find_recording("PAD", {1, 1, 32, std::uint32_t(a->ne[0])}) != nullptr;
            }

            // The recording multiplies each row by a value of its own: one for
            // the rows there are, zero for the others, in which an earlier
            // batch may have left something
            void run_pad(ggml_tensor const* node)
            {
                std::size_t const rows = std::size_t(node->src[0]->ne[1]);
                if (rows != rows_in_use_value_)
                {
                    before_rewriting_data(rows_in_use_, layout::bf16_tile_bytes);
                    zone const z("write rows in use");
                    std::vector<float> values(layout::tile * layout::tile, 0.0f);
                    for (std::size_t i = 0; i != rows; ++i)
                        values[i * layout::tile] = 1.0f;    // the first column is read
                    std::vector<std::uint16_t> tile(values.size());
                    layout::tilize_bf16(layout::tile, layout::tile, values.data(), tile.data());
                    rows_in_use_value_ = 0;    // unknown if the transfer throws
                    transfer(bank_address_of(rows_in_use_), layout::bf16_tile_bytes, 0, tile.size() * 2,
                        reinterpret_cast<std::uint8_t*>(tile.data()), true);
                    rows_in_use_value_ = rows;
                }
                replay_with(*find_recording("PAD", {1, 1, 32, std::uint32_t(node->ne[0])}),
                    {{"input", address_of_tensor(node->src[0], kind::activations)},
                        {"rows", address_of_own(rows_in_use_)},
                        {"output", address_of_tensor(node, kind::activations)}});
            }

            // Whether the bundle has the sampler's operations. An older one
            // hasn't: then the sampler stays on the CPU.
            bool has_argmax() const
            {
                return std::any_of(recordings_.begin(), recordings_.end(),
                    [](loaded_recording const& r) { return r.recording->op == "ARGMAX"; });
            }

            // One row of an activation, of any width: llama.cpp asks with a
            // number of values of its own whether it can put its sampler here.
            // What isn't recorded is read, see run_argmax(). Not a row of
            // logits that are on the CPU (32 rows or more, with PAD's too many
            // for a tile): copied here it would be rounded to bfloat16, which
            // may change the token. There ggml takes the last of equal values.
            bool supports_argmax(ggml_tensor const* node) const
            {
                ggml_tensor const* const a = node->src[0];
                return has_argmax() && a->type == GGML_TYPE_F32 && ggml_is_contiguous(a) && ggml_nrows(a) == 1 &&
                    layout_of(root_of(a)) == kind::activations && node->type == GGML_TYPE_I32;
            }

            // The row of the logits whose token an ARGMAX takes. None if it
            // isn't a whole row of the first 32, which the recordings read.
            std::optional<std::size_t> row_of_argmax(ggml_tensor const* node) const
            {
                ggml_tensor const* const a = node->src[0];
                ggml_tensor const* const logits = root_of(a);
                auto const s = activation_shape(logits);
                std::size_t const bytes = logits->nb[1];
                if (!s || s->cols != std::size_t(a->ne[0]) || logits->ne[0] != a->ne[0] ||
                    offset_in_root(a) % bytes != 0 || offset_in_root(a) / bytes >= layout::tile)
                    return std::nullopt;
                return offset_in_root(a) / bytes;
            }

            // Replays an ARGMAX. With GGML_TENSIX_TIME_ARGMAX=1 it waits for
            // the card before and after that, so that the time it takes there
            // is seen apart from the output layer's. That makes a step longer.
            void choose_tokens(loaded_recording& r, std::uint32_t input, std::uint32_t output)
            {
                static bool const timed = env("GGML_TENSIX_TIME_ARGMAX") == "1";
                if (timed)
                    finish();
                zone const z(timed ? "choose tokens, timed" : "choose tokens");
                stopwatch const watch;
                replay_with(r, {{"input", input}, {"output", output}});
                if (!timed)
                    return;
                finish();
                if (log_times())
                    GGML_LOG_DEBUG("ggml-tensix: engine chose tokens in %.3f ms\n", watch.ms());
            }

            // The tokens of the first `rows` rows of the logits into picked_,
            // with the recording for the next power of two. Without one
            // picked_ is empty. Waits for the queue: a step's tokens are the
            // last it computes.
            void pick_tokens(ggml_tensor const* logits, std::size_t rows)
            {
                picked_from_ = logits;
                picked_.clear();
                std::uint32_t recorded = 1;
                while (recorded < rows)
                    recorded *= 2;
                loaded_recording* const r =
                    find_recording("ARGMAX", {1, 1, recorded, std::uint32_t(logits->ne[0])});
                if (r == nullptr)
                    return;
                // its output is one page, in bank 0, with an index for each row
                choose_tokens(*r, address_of_tensor(logits, kind::activations), address_of_own(tokens_));
                finish();
                zone const z("read tokens");
                doing const reading(work::reading);
                stopwatch const watch;
                picked_.resize(rows);
                std::size_t const bytes = rows * sizeof(std::int32_t);
                transfer(bank_address_of(tokens_), layout::tile * sizeof(std::int32_t), 0, bytes,
                    reinterpret_cast<std::uint8_t*>(picked_.data()), false);
                if (log_times())
                    GGML_LOG_DEBUG("ggml-tensix: engine read %zu bytes in %.3f ms (tokens of %s)\n", bytes,
                        watch.ms(), logits->name);
            }

            // llama.cpp's graph has an ARGMAX for each token that a step
            // returns, all on rows of the same logits. The first one finds the
            // tokens of all rows that it and the later ones ask for, and these
            // take theirs from there: as long as nothing in between writes to
            // the logits (a sampler may), and never from an earlier graph,
            // whose logits may have been in the same tensor. If only the first
            // row is asked for, or without a recording, each is done on its
            // own.
            void run_argmax(ggml_cgraph const* graph, int i)
            {
                ggml_tensor const* const node = graph->nodes[i];
                ggml_tensor const* const logits = root_of(node->src[0]);
                auto const row = row_of_argmax(node);
                if (!row)
                    return run_argmax(node);
                // Calls f with the row of each ARGMAX of these logits, from
                // node i on in steps of `step`, up to a node that writes to
                // them. Leaves out what the backend doesn't compute, as the
                // samplers of sequences without a token in this step.
                auto const for_each_row = [&](int step, auto&& f) {
                    for (int j = i + step; j >= 0 && j < graph->n_nodes; j += step)
                    {
                        ggml_tensor const* const other = graph->nodes[j];
                        if ((other->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_op_is_empty(other->op) ||
                            ggml_is_empty(other))
                            continue;
                        if (root_of(other) == logits)
                            return;
                        if (other->op != GGML_OP_ARGMAX || root_of(other->src[0]) != logits)
                            continue;
                        if (auto const r = row_of_argmax(other))
                            f(*r);
                    }
                };
                bool first = true;
                for_each_row(-1, [&](std::size_t) { first = false; });
                if (first || picked_from_ != logits)
                {
                    std::size_t last = *row;
                    for_each_row(1, [&](std::size_t r) { last = std::max(last, r); });
                    picked_.clear();
                    picked_from_ = nullptr;
                    if (last != 0)
                        pick_tokens(logits, last + 1);
                }
                if (*row >= picked_.size())
                    return run_argmax(node);
                finish();    // the result's memory may still be read
                write_tensor(node, &picked_[*row], 0, sizeof(std::int32_t));
            }

            // The first of equal values, as llama.cpp's greedy sampler takes it
            // on the CPU, and as the recording does. ggml's ARGMAX on the CPU
            // takes the last one, so run_on_host() is not used. With a NaN
            // among the values the two ways here may differ.
            void run_argmax(ggml_tensor const* node)
            {
                ggml_tensor const* const a = node->src[0];
                loaded_recording* const r = find_recording("ARGMAX", {1, 1, 1, std::uint32_t(a->ne[0])});
                // the recording reads the whole first row of its tensor
                if (r != nullptr && offset_in_root(a) == 0 &&
                    activation_shape(root_of(a))->cols == std::size_t(a->ne[0]))
                {
                    std::uint32_t const input = address_of_tensor(a, kind::activations);
                    // one 32-bit word at the start of its buffer, in bank 0
                    auto const output = static_cast<std::uint32_t>(bank_address_of(address_of(node->data)));
                    choose_tokens(*r, input, output);
                    return;
                }
                finish();
                std::vector<float> values(std::size_t(a->ne[0]));
                {
                    zone const z("read logits");
                    doing const reading(work::reading);
                    stopwatch const watch;
                    read_tensor(a, values.data(), 0, values.size() * sizeof(float));
                    if (log_times())
                        GGML_LOG_DEBUG("ggml-tensix: engine read %zu bytes in %.3f ms (%s)\n",
                            values.size() * sizeof(float), watch.ms(), a->name);
                }
                std::int32_t const index =
                    std::int32_t(std::max_element(values.begin(), values.end()) - values.begin());
                write_tensor(node, &index, 0, sizeof(index));
            }

            // The sampler's last operation if another one before it has chosen
            // candidates: the token's id by its index. llama.cpp asks for it
            // with any sampler; it runs on the host.
            bool supports_candidate(ggml_tensor const* node) const
            {
                ggml_tensor const* const ids = node->src[0];
                return has_argmax() && ids->type == GGML_TYPE_I32 && ids->ne[0] == 1 && ggml_n_dims(ids) <= 2 &&
                    node->src[1]->type == GGML_TYPE_I32 && ggml_nelements(node->src[1]) == 1;
            }

            ///////////////////////////////////////////////////////////////////
            // SET_ROWS into the KV cache

            loaded_recording* kv_recording() const
            {
                return find_recording("SET_ROWS",
                    {1, std::uint32_t(kv_heads_), std::uint32_t(capacity_), std::uint32_t(head_size_)});
            }

            // Copies all tiles of the input, so 32 rows at a time. Older
            // bundles don't have it.
            loaded_recording* kv_block_recording() const
            {
                return find_recording("SET_ROWS_BLOCK",
                    {1, std::uint32_t(kv_heads_), std::uint32_t(capacity_), std::uint32_t(head_size_)});
            }

            // Up to 32 rows of any conversations, see step_part. Older bundles
            // don't have it.
            loaded_recording* kv_parts_recording() const
            {
                return find_recording("SET_ROWS_PARTS",
                    {1, std::uint32_t(kv_heads_), std::uint32_t(capacity_), std::uint32_t(head_size_)});
            }

            // Tokens of a step that follow each other in a stream of the cache.
            // The recordings for all tokens of a step read a table of them: the
            // number of parts, then these four numbers for each.
            struct step_part
            {
                std::int32_t stream = 0, first_cell = 0, first_row = 0, rows = 0;

                bool operator==(step_part const&) const = default;
            };

            // The parts of the tokens whose cells these are, counted over all
            // streams. A part also ends before each multiple of chunk.
            static std::vector<step_part> parts_of(std::vector<std::int64_t> const& cells, std::int64_t stream_cells,
                std::int32_t chunk = std::numeric_limits<std::int32_t>::max())
            {
                std::vector<step_part> parts;
                for (std::size_t row = 0; row != cells.size(); ++row)
                {
                    std::int32_t const stream = std::int32_t(cells[row] / stream_cells);
                    std::int32_t const cell = std::int32_t(cells[row] % stream_cells);
                    if (!parts.empty() && parts.back().stream == stream && cell % chunk != 0 &&
                        parts.back().first_cell + parts.back().rows == cell)
                        ++parts.back().rows;
                    else
                        parts.push_back({stream, cell, std::int32_t(row), 1});
                }
                return parts;
            }

            // A table of parts in the engine's own memory
            struct parts_table
            {
                device_address at = 0;
                std::vector<step_part> written;    // what it holds; none: not known
            };

            // The room for the table with the most parts, a page of bank 0
            std::size_t parts_bytes() const noexcept
            {
                return round_up(sizeof(std::int32_t) + max_rows * sizeof(step_part), page_) * banks_;
            }

            // Writes a table when it changes: once per step, as all layers of a
            // step have the same. The cache's writes and attention have a table
            // each. The two differ if attention's parts are split (parts_of()'s
            // chunk), or if a token goes into a free cell before others that
            // it sees: with one table for both, each layer would write it
            // twice then, and wait each time.
            std::uint32_t write_parts(parts_table& table, std::vector<step_part> parts)
            {
                static_assert(sizeof(step_part) == 4 * sizeof(std::int32_t));
                if (parts != table.written)
                {
                    before_rewriting_data(table.at, parts_bytes());
                    zone const z("write the step's parts");
                    std::vector<std::uint8_t> page(parts_bytes() / banks_, 0);
                    std::int32_t const count = std::int32_t(parts.size());
                    std::memcpy(page.data(), &count, sizeof(count));
                    std::memcpy(page.data() + sizeof(count), parts.data(), parts.size() * sizeof(step_part));
                    table.written.clear();    // unknown if the transfer throws
                    transfer(bank_address_of(table.at), page.size(), 0, page.size(), page.data(), true);
                    table.written = std::move(parts);
                }
                return address_of_own(table.at);
            }

            // Whether the cells are a tile row of one stream, in order. The
            // block isn't used for fewer than 32 rows: it would write the
            // cells after them, which may be another sequence's.
            static bool fills_tile_row(std::vector<std::int64_t> const& cells, std::int64_t stream_cells)
            {
                return cells.size() == layout::tile && cells.front() % stream_cells % std::int64_t(layout::tile) == 0 &&
                    std::ranges::adjacent_find(cells, [](std::int64_t a, std::int64_t b) { return b != a + 1; }) ==
                    cells.end();
            }

            // Rows of an activation (kv heads * head size wide, up to 32) into
            // a cache, an index per row
            bool kv_write_recorded(ggml_tensor const* node) const
            {
                ggml_tensor const* const src = node->src[0];
                auto const s = activation_shape(src);
                return kv_recording() != nullptr && s && s->cols == kv_heads_ * head_size_ &&
                    node->src[1]->ne[0] == std::int64_t(s->rows) && layout_of(root_of(node->src[1])) == kind::raw &&
                    address_for(src, kind::activations) && address_for(node, kind::cache) &&
                    offset_in_root(node) == 0 && node->type == GGML_TYPE_F16;
            }

            // One replay for all rows if there is a recording for that, or one
            // for a tile row of cells, otherwise a replay per row: the row of
            // the input and the cell of its stream in runtime parameters (the
            // cache's tile row per core, the row in the tile, the input's
            // row), the stream by its address. llama.cpp counts the cells over
            // all streams.
            void run_kv_write(ggml_tensor const* node)
            {
                ggml_tensor const* const src = node->src[0];
                ggml_tensor const* const idx = node->src[1];
                std::size_t const rows = activation_shape(src)->rows;
                std::vector<std::int64_t> cells(rows);
                if (idx->type == GGML_TYPE_I64)
                    cells = read_values<std::int64_t>(idx, rows);
                else
                {
                    auto const v = read_values<std::int32_t>(idx, rows);
                    std::copy(v.begin(), v.end(), cells.begin());
                }
                std::uint32_t const input = address_of_tensor(src, kind::activations);
                std::uint32_t const cache = address_of_tensor(node, kind::cache);
                std::int64_t const stream_cells = root_of(node)->ne[1], streams = root_of(node)->ne[2];
                if (std::ranges::any_of(
                        cells, [&](std::int64_t cell) { return cell < 0 || cell >= stream_cells * streams; }))
                    throw std::runtime_error("ggml-tensix: a KV index past the cache");
                if (loaded_recording* const all = kv_parts_recording())
                {
                    std::uint32_t const table = write_parts(write_parts_, parts_of(cells, stream_cells));
                    return replay_with(*all, {{"input", input}, {"cache", cache}, {"cells", table}});
                }
                loaded_recording* const block =
                    fills_tile_row(cells, stream_cells) ? kv_block_recording() : nullptr;
                loaded_recording& r = block != nullptr ? *block : *kv_recording();
                std::vector<std::pair<std::string, std::uint32_t>> runtime;
                for (std::size_t row = 0; row != (block != nullptr ? 1 : rows); ++row)
                {
                    std::uint64_t const cell = std::uint64_t(cells[row] % stream_cells);
                    std::uint32_t const stream = std::uint32_t(cells[row] / stream_cells);
                    runtime.clear();
                    for (auto const& p : r.recording->runtime)
                        runtime.emplace_back(p.name, p.value(cell, row));
                    replay_with(r,
                        {{"input", input}, {"cache", cache + stream * std::uint32_t(stream_bank_bytes())}}, runtime);
                }
            }

            ///////////////////////////////////////////////////////////////////
            // FLASH_ATTN_EXT

            // A token's heads as rows, in tiles
            std::size_t head_tiles() const noexcept
            {
                return head_size_ / layout::tile;
            }

            // Attention of up to 32 tokens in all: q per head ([head size,
            // tokens, heads, streams], the permuted view of an activation), K
            // and V the views of as many streams of two caches, one after the
            // other, an F16 mask with a row per token, the recorded scale; no
            // ALiBi, soft-capping, sinks, row lists or biases
            bool supports_attention(ggml_tensor const* node) const
            {
                ggml_tensor const* const q = node->src[0];
                ggml_tensor const* const k = node->src[1];
                ggml_tensor const* const v = node->src[2];
                ggml_tensor const* const mask = node->src[3];
                for (int i = 4; i != GGML_MAX_SRC; ++i)
                {
                    if (node->src[i] != nullptr)
                        return false;
                }
                loaded_recording const* const r = find_recording("FLASH_ATTN_EXT",
                    {1, std::uint32_t(kv_heads_), std::uint32_t(capacity_), std::uint32_t(head_size_)});
                loaded_recording const* const t =
                    find_recording("TRANSPOSE", {1, 32, 32, std::uint32_t(head_size_)});
                // each stream has as many tokens as the others
                std::int64_t const streams = q->ne[3], tokens = q->ne[1] * streams;
                if (r == nullptr || t == nullptr || mask == nullptr || mask->type != GGML_TYPE_F16 ||
                    !ggml_is_contiguous(mask) || mask->ne[2] != 1 || mask->ne[3] != streams ||
                    (streams == 1 ? mask->ne[1] < tokens : mask->ne[1] != q->ne[1]))
                    return false;
                // The scheduler asks before the mask has a buffer. Without
                // one, a mask of 1024 cells and 32 tokens looks like a cache,
                // which has the same shape. With a buffer this is asked again.
                if (root_of(mask)->buffer != nullptr && layout_of(root_of(mask)) != kind::raw)
                    return false;
                // token by token, the tiles of those after the first have to
                // start in bank 0, too (run_attention())
                if (tokens > 1 && attention_parts_recording() == nullptr && head_tiles() % banks_ != 0)
                    return false;
                auto const qa = activation_shape(root_of(q));
                bool const q_heads = q->ne[0] == std::int64_t(head_size_) && q->ne[2] == 32 && qa &&
                    qa->rows == std::size_t(tokens) && qa->cols == 32 * head_size_ && offset_in_root(q) == 0 &&
                    q->nb[2] == q->nb[0] * std::size_t(head_size_) &&    // heads one after the other
                    q->nb[1] == q->nb[2] * 32 &&                         // tokens one after the other
                    (streams == 1 || q->nb[3] == q->nb[1] * std::size_t(q->ne[1]));    // and streams
                auto const cache_view = [&](ggml_tensor const* c) {
                    // [head, cells, kv heads, streams] over a cache of rows
                    // of kv heads * head: llama.cpp's get_k/get_v, permuted.
                    // Not more cells than a stream has: the next stream's
                    // aren't behind them on the device.
                    std::size_t const value = ggml_type_size(GGML_TYPE_F16);
                    ggml_tensor const* const root = root_of(c);
                    return c->type == GGML_TYPE_F16 && c->ne[0] == std::int64_t(head_size_) &&
                        c->ne[2] == std::int64_t(kv_heads_) && c->ne[3] == streams && c->ne[1] <= root->ne[1] &&
                        c->nb[0] == value && c->nb[1] == value * kv_heads_ * head_size_ &&
                        c->nb[2] == value * head_size_ &&
                        layout_of(root) == kind::cache && offset_in_root(c) % root->nb[2] == 0 &&
                        (streams == 1 || c->nb[3] == root->nb[2]) && mask->ne[0] == c->ne[1];
                };
                float const scale = op_float(node, 0);
                // op parameters: scale, ALiBi bias, soft-cap, precision,
                // a limit of cells (0: the mask's)
                return q_heads && cache_view(k) && cache_view(v) && op_float(node, 1) == 0.0f &&
                    op_float(node, 2) == 0.0f && ggml_get_op_params_i32(node, 4) == 0 &&
                    std::abs(scale - float(r->recording->attribute_or("scale", 0))) <= 1e-6f * scale &&
                    node->type == GGML_TYPE_F32 && address_for(node, kind::activations).has_value();
            }

            // The last cell each token sees: its row of the mask is 0 for the
            // cells 0 to L - 1 and -inf for the rest, which is what
            // sdpa_decode's causal attention up to position L - 1 computes.
            // False if a row isn't like that: the recordings can't take this
            // mask.
            bool read_positions(ggml_tensor const* mask, std::size_t tokens)
            {
                if (mask_checked_ == mask && positions_.size() == tokens)
                    return true;
                std::size_t const n_kv = std::size_t(mask->ne[0]);
                auto const values = read_values<ggml_fp16_t>(mask, n_kv * tokens);
                std::vector<std::int32_t> positions(tokens);
                for (std::size_t t = 0; t != tokens; ++t)
                {
                    ggml_fp16_t const* const row = values.data() + t * n_kv;
                    std::size_t visible = 0;
                    while (visible != n_kv && ggml_fp16_to_fp32(row[visible]) == 0.0f)
                        ++visible;
                    if (visible == 0 || visible > capacity_)
                        return false;
                    for (std::size_t c = visible; c != n_kv; ++c)
                    {
                        if (ggml_fp16_to_fp32(row[c]) != -INFINITY)
                            return false;
                    }
                    positions[t] = std::int32_t(visible - 1);
                }
                positions_ = std::move(positions);
                mask_checked_ = mask;    // not before: finish() forgets it
                return true;
            }

            // Into the cur_pos tensors when they change: once per step
            void write_cur_pos()
            {
                if (positions_ == cur_pos_values_)
                    return;
                before_rewriting_data(cur_pos_, max_rows * page_ * banks_);
                zone const z("write positions");
                // a page for each token, all in bank 0, one after the other:
                // written as one page
                std::vector<std::uint8_t> pages(positions_.size() * page_, 0);
                for (std::size_t t = 0; t != positions_.size(); ++t)
                    std::memcpy(pages.data() + t * page_, &positions_[t], sizeof(positions_[t]));
                cur_pos_values_.clear();    // unknown if the transfer throws
                transfer(bank_address_of(cur_pos_), pages.size(), 0, pages.size(), pages.data(), true);
                cur_pos_values_ = positions_;
            }

            loaded_recording* attention_block_recording() const
            {
                return find_recording("FLASH_ATTN_EXT_BLOCK",
                    {1, std::uint32_t(kv_heads_), std::uint32_t(capacity_), std::uint32_t(head_size_)});
            }

            // Up to 32 tokens of any conversations, see step_part
            loaded_recording* attention_parts_recording() const
            {
                return find_recording("FLASH_ATTN_EXT_PARTS",
                    {1, std::uint32_t(kv_heads_), std::uint32_t(capacity_), std::uint32_t(head_size_)});
            }

            // Whether the last cells that the tokens see are a tile row of
            // cells, in order. The caller checks that they are of a single
            // stream, as the recording takes one cache.
            bool sees_tile_row() const
            {
                return positions_.size() == layout::tile &&
                    positions_.front() % std::int32_t(layout::tile) == 0 &&
                    std::ranges::adjacent_find(positions_,
                        [](std::int32_t a, std::int32_t b) { return b != a + 1; }) == positions_.end();
            }

            // The recorded transpose ([1, 32 heads, 32 rows, head] with
            // dimensions 1 and 2 swapped) makes each token's row of heads a
            // tile row of heads as rows, which is q as sdpa_decode reads it.
            // Its tiles are a whole number of pages in every bank, so token
            // t's q is a buffer of its own that starts in bank 0, t times
            // that far into the transposed one, and its output likewise. The
            // attention is replayed for one token after the other, then the
            // same transpose brings all outputs back into rows. The cache
            // already has the cells of all tokens of the batch: each token
            // sees those up to its position, in its own stream. The tokens
            // are in the order of their streams.
            //
            // The recording for any tokens is used for a single one as well,
            // so that a reply doesn't depend on what else is in its steps. The
            // exception is a step with a mask that the recordings can't take:
            // that runs on the host for all of its tokens, which gives other
            // last bits. This recording and the one for a tile row take the
            // activations as they are: their tiles are those of
            // [1, 32 heads, 32 rows, head]. The one for a tile row reads the
            // position of the first token.
            void run_attention(ggml_tensor const* node)
            {
                std::size_t const per_stream = std::size_t(node->src[0]->ne[1]);
                std::size_t const tokens = per_stream * std::size_t(node->src[0]->ne[3]);
                if (!read_positions(node->src[3], tokens))
                    return run_on_host(node);
                std::uint32_t const k = address_of_tensor(node->src[1], kind::cache);
                std::uint32_t const v = address_of_tensor(node->src[2], kind::cache);
                if (loaded_recording* const all = attention_parts_recording())
                {
                    // Counted from the cache's first stream, not from the
                    // view's, as run_kv_write() does
                    ggml_tensor const* const root = root_of(node->src[1]);
                    std::size_t const first = offset_in_root(node->src[1]) / root->nb[2];
                    std::vector<std::int64_t> cells(tokens);
                    for (std::size_t t = 0; t != tokens; ++t)
                        cells[t] = std::int64_t(first + t / per_stream) * root->ne[1] + positions_[t];
                    // All tokens of a part go through as many chunks of the
                    // cache as its last one. One more, although hidden, can
                    // change the last bits, so tokens that need another number
                    // are another part. Then a token's result is the same
                    // whatever else is in the step.
                    std::int32_t const chunk = std::int32_t(all->recording->attribute_or("chunk", 0));
                    if (chunk <= 0)
                        throw std::runtime_error("ggml-tensix: FLASH_ATTN_EXT_PARTS without its chunk");
                    std::uint32_t const table = write_parts(attention_parts_, parts_of(cells, root->ne[1], chunk));
                    std::uint32_t const before = std::uint32_t(first * stream_bank_bytes());
                    return replay_with(*all,
                        {{"q", address_of_tensor(node->src[0], kind::activations)}, {"k", k - before},
                            {"v", v - before}, {"cells", table},
                            {"out", address_of_tensor(node, kind::activations)}});
                }
                write_cur_pos();
                if (loaded_recording* const block = attention_block_recording();
                    block != nullptr && per_stream == tokens && sees_tile_row())
                {
                    return replay_with(*block,
                        {{"q", address_of_tensor(node->src[0], kind::activations)}, {"k", k}, {"v", v},
                            {"cur_pos", address_of_own(cur_pos_)},
                            {"out", address_of_tensor(node, kind::activations)}});
                }
                loaded_recording& transpose = *find_recording("TRANSPOSE", {1, 32, 32, std::uint32_t(head_size_)});
                loaded_recording& attention = *find_recording("FLASH_ATTN_EXT",
                    {1, std::uint32_t(kv_heads_), std::uint32_t(capacity_), std::uint32_t(head_size_)});
                std::uint32_t const q_heads = address_of_own(attention_q_);
                std::uint32_t const out_heads = address_of_own(attention_out_);
                std::uint32_t const token_bytes = std::uint32_t(head_tiles() / banks_ * layout::bf16_tile_bytes);
                replay_with(transpose, {{"input", address_of_tensor(node->src[0], kind::activations)},
                                           {"output", q_heads}});
                for (std::uint32_t t = 0; t != tokens; ++t)
                {
                    std::uint32_t const stream = std::uint32_t(t / per_stream * stream_bank_bytes());
                    replay_with(attention, {{"q", q_heads + t * token_bytes}, {"k", k + stream}, {"v", v + stream},
                                               {"cur_pos", address_of_own(cur_pos_) + t * std::uint32_t(page_)},
                                               {"out", out_heads + t * token_bytes}});
                }
                replay_with(transpose, {{"input", out_heads},
                                           {"output", address_of_tensor(node, kind::activations)}});
            }

            ///////////////////////////////////////////////////////////////////
            // On the host

            // An operation the engine has to take but has no recording for
            // (SET_ROWS into its cache with more than 32 rows, or from an
            // input in another layout, attention with a mask of another
            // form): ggml's CPU backend on host copies of its tensors,
            // converted from and back to their layouts. All of each tensor: a
            // SET_ROWS here converts the cells of every stream. Waits for the
            // queue first.
            void run_on_host(ggml_tensor const* node)
            {
                finish();
                zone const z("on the host");
                doing const host_work(work::on_host);
                if (on_host_.insert(ggml_op_desc(node)).second)
                    GGML_LOG_INFO("ggml-tensix: %s (%s) runs on the host, which is slow: the bundle has no recording "
                                  "that fits\n",
                        ggml_op_desc(node), node->name);
                if (log_times())
                    GGML_LOG_DEBUG("ggml-tensix: %s on the host (%s)\n", ggml_op_desc(node), node->name);
                if (cpu_ == nullptr)
                {
                    cpu_ = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
                    if (cpu_ == nullptr)
                        throw std::runtime_error("ggml-tensix: no CPU backend for " + std::string(node->name));
                }
                ggml_init_params const params = {
                    (GGML_MAX_SRC + 1) * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true};
                ggml_context* const ctx = ggml_init(params);
                std::vector<std::vector<std::uint8_t>> bytes;
                bytes.reserve(GGML_MAX_SRC + 1);
                // a host tensor like t (type, shape, strides) on a copy of its
                // bytes, as ggml sees them from its first byte on
                auto const host = [&](ggml_tensor const* t) {
                    auto& b = bytes.emplace_back(ggml_nbytes(t));
                    read_tensor(t, b.data(), 0, b.size());
                    ggml_tensor* const c = ggml_new_tensor(ctx, t->type, GGML_MAX_DIMS, t->ne);
                    std::memcpy(c->nb, t->nb, sizeof(c->nb));
                    c->data = b.data();
                    return c;
                };
                try
                {
                    ggml_tensor* const dst = host(node);    // what it doesn't write stays
                    dst->op = node->op;
                    std::memcpy(dst->op_params, node->op_params, sizeof(dst->op_params));
                    for (int i = 0; i != GGML_MAX_SRC; ++i)
                    {
                        if (node->src[i] == nullptr)
                            continue;
                        // SET_ROWS's src[2] is the tensor it writes, dst
                        // itself, which the CPU doesn't read: not converted
                        // twice
                        if (node->op == GGML_OP_SET_ROWS && i == 2)
                            continue;
                        dst->src[i] = host(node->src[i]);
                    }
                    ggml_cgraph* const graph = ggml_new_graph(ctx);
                    ggml_build_forward_expand(graph, dst);
                    if (ggml_backend_graph_compute(cpu_, graph) != GGML_STATUS_SUCCESS)
                        throw std::runtime_error("ggml-tensix: the CPU backend failed " + std::string(node->name));
                    write_tensor(node, dst->data, 0, ggml_nbytes(node));
                }
                catch (...)
                {
                    ggml_free(ctx);
                    throw;
                }
                ggml_free(ctx);
            }

            // Behind the records of the queue's journal
            std::uint64_t note_address() const
            {
                static_assert(replay::Journal::note_size_B == GGML_BACKEND_TENSIX_NOTE_SIZE);
                auto const& cq = chip_->handover().cq;
                if (cq.journal_addr == 0)
                    throw std::runtime_error("the host's program has left no room for a note");
                return std::uint64_t(cq.journal_addr) + replay::Journal::note_offset_B;
            }

            bundle::contents bundle_;
#if defined(GGML_TENSIX_HPX)
            std::uint32_t const calls_for_look_ = calls_for_look();
#endif
            chip* chip_ = nullptr;
            replay::DeviceSettings device_;
            replay::WorkerState workers_;
            replay::CommandQueue* cq_ = nullptr;    // the chip's
            std::optional<program_zones<device_timeline>> program_zones_;
            std::vector<loaded_recording> recordings_;
            std::vector<loaded_sequence> sequences_;
            std::deque<planned_replay> planned_;    // not sent yet
            // since the last finish()
            std::size_t sequences_sent_ = 0, singles_sent_ = 0;
            // note_sent(): the numbers of operations it was said for
            std::set<std::size_t> without_sequence_;
            std::size_t banks_ = 0;
            std::size_t page_ = 64;
            bundle::region range_;
            bool pending_ = false;    // commands queued since the last wait
            bool broken_ = false;    // see use_queue()

            // the layer the recordings are for: head size, and the KV cache's
            // heads and capacity (0 if the bundle has no such recordings)
            std::size_t head_size_ = 0, kv_heads_ = 0, capacity_ = 0;

            // the engine's own tensors (allocate_own_buffers()) and what they
            // hold
            device_address cos_ = 0, sin_ = 0, cur_pos_ = 0, attention_q_ = 0, attention_out_ = 0, rope_scratch_ = 0;
            device_address rows_in_use_ = 0, tokens_ = 0;
            std::vector<std::int32_t> rope_positions_;
            float rope_freq_base_ = 0;
            std::vector<std::int32_t> positions_;         // the last cell each token of the step sees
            std::vector<std::int32_t> cur_pos_values_;    // those in cur_pos_
            parts_table write_parts_, attention_parts_;
            std::size_t rows_in_use_value_ = 0;
            // pick_tokens(): the tokens of the first rows, and of which logits
            std::vector<std::int32_t> picked_;
            ggml_tensor const* picked_from_ = nullptr;
            // the positions and mask checked in this split
            ggml_tensor const* positions_checked_ = nullptr;
            ggml_tensor const* mask_checked_ = nullptr;

            ggml_backend_t cpu_ = nullptr;    // for run_on_host()
            std::set<std::string> on_host_;    // the kinds of operations it has told of

            mutable mutex mutex_;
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
