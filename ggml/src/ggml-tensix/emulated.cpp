// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// The emulated engine of the Tensix backend: the card's memory is host
// memory, and each operation runs on ggml's own CPU backend. It exists to test
// the backend's plumbing (buffers, device addresses, views, the order of
// operations, which operations a step needs) with test-backend-ops and real
// models without a card, and as the reference the replay engine is compared
// with. Speed doesn't matter here.
//
// Which operations it takes is an explicit list (supports()): the operations
// of the models we target (Qwen3), with the types the replay engine is to get
// recordings for. That the CPU backend could do more doesn't matter: the list
// says what the card has to do.
//
// An operation runs by copying its inputs out of the emulated memory into
// host tensors with the same shapes and strides, running a graph of that one
// operation on the CPU backend, and copying the result back. The CPU backend
// is found through ggml's registry, not linked, so this works when backends
// are loaded dynamically too.

#include "memory.hpp"

#include "ggml.h"
#include "ggml-backend.h"

#include <array>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace ggml_tensix {

    namespace {

        // As much as the replay engine will have: the four DRAM channels
        // (16 GB) that tt-metal may use next to the nodes' memory.
        constexpr std::size_t emulated_total = std::size_t(16) << 30;

        // The tiles of the Tensix cores are 32 x 32; the replay engine's
        // buffers will be aligned to DRAM pages. 64 bytes are enough to
        // catch code that assumes host alignment.
        constexpr std::size_t emulated_alignment = 64;

        bool is_float(ggml_type t) noexcept
        {
            return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16;
        }

        // The rows of t are contiguous (ne[0] elements one after the other)
        bool rows_contiguous(ggml_tensor const* t) noexcept
        {
            return t->nb[0] == ggml_type_size(t->type);
        }

        class emulated_engine final : public engine
        {
        public:
            emulated_engine()
              : cpu_(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr))
            {
                if (cpu_ == nullptr)
                    throw std::runtime_error(
                        "ggml-tensix: the emulated engine needs ggml's CPU backend");
            }
            ~emulated_engine() override
            {
                ggml_backend_free(cpu_);
            }

            char const* name() const noexcept override
            {
                return "emulated";
            }

            std::size_t memory_total() const noexcept override
            {
                return emulated_total;
            }
            std::size_t memory_free() const noexcept override
            {
                std::lock_guard<std::mutex> l(mutex_);
                return emulated_total - used_;
            }

            device_address allocate(std::size_t size) override
            {
                std::lock_guard<std::mutex> l(mutex_);
                if (size > emulated_total - used_)
                    return 0;

                // Addresses aren't reused: 64 bits are plenty, and a stale
                // pointer into a freed buffer then fails loudly in host().
                device_address const a = next_;
                std::size_t const rounded = (size + emulated_alignment - 1) /
                    emulated_alignment * emulated_alignment;
                next_ += rounded + emulated_alignment;    // a gap between
                blocks_.emplace(a, std::vector<std::uint8_t>(rounded));
                used_ += rounded;
                return a;
            }

            void deallocate(device_address address) noexcept override
            {
                std::lock_guard<std::mutex> l(mutex_);
                auto const it = blocks_.find(address);
                if (it != blocks_.end())
                {
                    used_ -= it->second.size();
                    blocks_.erase(it);
                }
            }

            std::size_t alignment() const noexcept override
            {
                return emulated_alignment;
            }

            void write(device_address to, void const* from,
                std::size_t size) override
            {
                std::memcpy(host(to, size), from, size);
            }
            void read(void* to, device_address from,
                std::size_t size) const override
            {
                std::memcpy(to, host(from, size), size);
            }
            void fill(device_address to, std::uint8_t value,
                std::size_t size) override
            {
                std::memset(host(to, size), value, size);
            }

            // The operations of a Qwen3 step, for float types only (the
            // weights as F32/F16/BF16; quantized types come with the block
            // formats of the Tensix cores later).
            bool supports(ggml_tensor const* node) const override
            {
                ggml_tensor const* const a = node->src[0];
                ggml_tensor const* const b = node->src[1];
                switch (node->op)
                {
                case GGML_OP_MUL_MAT:
                    // no scales (ggml_mul_mat_ext's src[2], src[3], for FP8
                    // and the like); rows contiguous: the recordings read
                    // tiles of whole rows
                    return node->src[2] == nullptr && node->src[3] == nullptr &&
                        is_float(a->type) && b->type == GGML_TYPE_F32 &&
                        node->type == GGML_TYPE_F32 && rows_contiguous(a) &&
                        rows_contiguous(b);

                // element-wise, with ggml's broadcasting of the second input
                case GGML_OP_ADD:
                case GGML_OP_MUL:
                    return a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 &&
                        node->type == GGML_TYPE_F32;

                case GGML_OP_SCALE:
                case GGML_OP_RMS_NORM:
                    return a->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32;

                // Qwen3's rope (NEOX), positions as I32
                case GGML_OP_ROPE:
                    return a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_I32 &&
                        node->type == GGML_TYPE_F32 && node->src[2] == nullptr;

                // attention's softmax, with an optional F32 or F16 mask, no
                // sinks
                case GGML_OP_SOFT_MAX:
                    return a->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                        (b == nullptr || b->type == GGML_TYPE_F32 ||
                            b->type == GGML_TYPE_F16) &&
                        node->src[2] == nullptr;

                // the gated feed-forward
                case GGML_OP_GLU:
                    return ggml_get_glu_op(node) == GGML_GLU_OP_SWIGLU &&
                        a->type == GGML_TYPE_F32 &&
                        (b == nullptr || b->type == GGML_TYPE_F32) &&
                        node->type == GGML_TYPE_F32;

                // copies, also between F32 and F16 (the KV cache)
                case GGML_OP_CPY:
                case GGML_OP_DUP:
                case GGML_OP_CONT:
                    return is_float(a->type) && is_float(node->type);

                // the token embedding, and the KV cache's rows
                case GGML_OP_GET_ROWS:
                    return is_float(a->type) &&
                        (b->type == GGML_TYPE_I32 || b->type == GGML_TYPE_I64) &&
                        node->type == GGML_TYPE_F32;
                case GGML_OP_SET_ROWS:
                    return a->type == GGML_TYPE_F32 &&
                        (b->type == GGML_TYPE_I32 || b->type == GGML_TYPE_I64) &&
                        is_float(node->type);

                // fused attention over the KV cache: Q F32, K and V float
                // (F16 in llama.cpp's cache), an optional mask; without
                // ALiBi, soft-capping, sinks, row lists or biases, none of
                // which Qwen3 uses
                case GGML_OP_FLASH_ATTN_EXT:
                {
                    for (int i = 4; i != GGML_MAX_SRC; ++i)
                    {
                        if (node->src[i] != nullptr)
                            return false;
                    }
                    float params[3];    // scale, max_bias, logit_softcap
                    std::memcpy(params, node->op_params, sizeof(params));
                    ggml_tensor const* const v = node->src[2];
                    ggml_tensor const* const mask = node->src[3];
                    return a->type == GGML_TYPE_F32 && is_float(b->type) &&
                        is_float(v->type) &&
                        (mask == nullptr || mask->type == GGML_TYPE_F16 ||
                            mask->type == GGML_TYPE_F32) &&
                        node->type == GGML_TYPE_F32 && params[1] == 0.0f &&
                        params[2] == 0.0f;
                }

                default:
                    return false;
                }
            }

            void start(ggml_tensor const* node) override
            {
                run_on_cpu(node);
            }

            void finish() override {}    // everything ran in start()

        private:
            // The host memory behind [a, a + size), which has to lie within
            // one block.
            std::uint8_t* host(device_address a, std::size_t size) const
            {
                std::lock_guard<std::mutex> l(mutex_);
                auto it = blocks_.upper_bound(a);
                if (it == blocks_.begin())
                    throw std::out_of_range("ggml-tensix: bad device address");
                --it;
                std::size_t const offset = a - it->first;
                if (offset + size > it->second.size())
                    throw std::out_of_range(
                        "ggml-tensix: access beyond a buffer");
                return const_cast<std::uint8_t*>(it->second.data()) + offset;
            }

            // A host tensor like t (type, shape, strides), its bytes copied
            // out of the emulated memory into storage. A view keeps its
            // strides: the copy covers ggml_nbytes from its first byte.
            ggml_tensor* copy_out(ggml_context* ctx, ggml_tensor const* t,
                std::vector<std::uint8_t>& storage) const
            {
                ggml_tensor* const c = ggml_new_tensor(ctx, t->type, GGML_MAX_DIMS, t->ne);
                std::memcpy(c->nb, t->nb, sizeof(c->nb));
                std::memcpy(c->name, t->name, sizeof(c->name));
                std::size_t const n = ggml_nbytes(t);
                storage.resize(n);
                if (n != 0)
                    std::memcpy(storage.data(), host(address_of(t->data), n), n);
                c->data = storage.data();
                return c;
            }

            void run_on_cpu(ggml_tensor const* node)
            {
                // a context only for the tensor headers and the graph
                ggml_init_params const params = {
                    /* .mem_size   = */ (GGML_MAX_SRC + 1) * ggml_tensor_overhead() +
                        ggml_graph_overhead(),
                    /* .mem_buffer = */ nullptr,
                    /* .no_alloc   = */ true,
                };
                ggml_context* const ctx = ggml_init(params);
                if (ctx == nullptr)
                    throw std::runtime_error("ggml-tensix: ggml_init failed");

                std::array<std::vector<std::uint8_t>, GGML_MAX_SRC + 1> storage;
                try
                {
                    // the inputs, then the output: its old content too, as
                    // an operation may write only part of it (SET_ROWS into
                    // the KV cache)
                    std::array<ggml_tensor*, GGML_MAX_SRC> srcs = {};
                    for (int i = 0; i != GGML_MAX_SRC; ++i)
                    {
                        if (node->src[i] != nullptr)
                            srcs[i] = copy_out(ctx, node->src[i], storage[i]);
                    }
                    ggml_tensor* const dst =
                        copy_out(ctx, node, storage[GGML_MAX_SRC]);
                    dst->op = node->op;
                    std::memcpy(dst->op_params, node->op_params, sizeof(dst->op_params));
                    dst->flags = node->flags;
                    for (int i = 0; i != GGML_MAX_SRC; ++i)
                        dst->src[i] = srcs[i];

                    ggml_cgraph* const graph = ggml_new_graph(ctx);
                    ggml_build_forward_expand(graph, dst);
                    if (ggml_backend_graph_compute(cpu_, graph) != GGML_STATUS_SUCCESS)
                        throw std::runtime_error(
                            "ggml-tensix: the CPU backend failed an operation");

                    // the result back into the emulated memory
                    std::size_t const n = ggml_nbytes(node);
                    if (n != 0)
                        std::memcpy(host(address_of(node->data), n),
                            storage[GGML_MAX_SRC].data(), n);
                }
                catch (...)
                {
                    ggml_free(ctx);
                    throw;
                }
                ggml_free(ctx);
            }

            ggml_backend_t cpu_;

            mutable std::mutex mutex_;
            std::map<device_address, std::vector<std::uint8_t>> blocks_;
            device_address next_ = first_address;
            std::size_t used_ = 0;
        };
    }    // namespace

    std::unique_ptr<engine> make_emulated_engine()
    {
        return std::make_unique<emulated_engine>();
    }
}    // namespace ggml_tensix
