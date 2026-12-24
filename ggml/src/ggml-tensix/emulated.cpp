// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// The emulated engine of the Tensix backend: the card's memory is host
// memory, the operations are computed on the CPU, one after the other, in the
// simplest way that is obviously right. It exists to test the backend's
// plumbing (buffers, device addresses, views, the order of operations) with
// test-backend-ops without a card, and as the reference the replay engine is
// compared with. Speed doesn't matter here.

#include "memory.hpp"

#include "ggml.h"

#include <cstring>
#include <iterator>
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

        float to_float(ggml_type type, void const* p)
        {
            switch (type)
            {
            case GGML_TYPE_F32:
                return *static_cast<float const*>(p);
            case GGML_TYPE_F16:
                return ggml_fp16_to_fp32(*static_cast<ggml_fp16_t const*>(p));
            case GGML_TYPE_BF16:
                return ggml_bf16_to_fp32(*static_cast<ggml_bf16_t const*>(p));
            default:
                throw std::logic_error("ggml-tensix: unsupported type");
            }
        }

        class emulated_engine final : public engine
        {
        public:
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
                // pointer into a freed buffer then fails loudly in find().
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

            // The matrix product of ggml: dst = src0^T x src1 per 2-d slice,
            // src0 (the weights) broadcast over the slices of src1. Rows of
            // both inputs contiguous (nb[0] = element size); any other
            // strides. src0 F32, F16 or BF16, src1 and dst F32: the types
            // the replay engine's first recordings will take. No scales.
            bool supports(ggml_tensor const* node) const override
            {
                // ggml_mul_mat_ext's scales of a and b (src[2], src[3]) are
                // for types that need them (FP8 and the like); not taken yet
                if (node->op != GGML_OP_MUL_MAT || node->src[2] != nullptr ||
                    node->src[3] != nullptr)
                    return false;
                ggml_tensor const* const a = node->src[0];
                ggml_tensor const* const b = node->src[1];
                bool const type_a = a->type == GGML_TYPE_F32 ||
                    a->type == GGML_TYPE_F16 || a->type == GGML_TYPE_BF16;
                return type_a && b->type == GGML_TYPE_F32 &&
                    node->type == GGML_TYPE_F32 &&
                    a->nb[0] == ggml_type_size(a->type) &&
                    b->nb[0] == ggml_type_size(b->type) &&
                    b->ne[2] % a->ne[2] == 0 && b->ne[3] % a->ne[3] == 0;
            }

            void start(ggml_tensor const* node) override
            {
                switch (node->op)
                {
                case GGML_OP_MUL_MAT:
                    mul_mat(node);
                    break;
                default:
                    throw std::logic_error(
                        "ggml-tensix: emulated engine got an unsupported op");
                }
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

            void mul_mat(ggml_tensor const* dst)
            {
                ggml_tensor const* const a = dst->src[0];
                ggml_tensor const* const b = dst->src[1];
                std::int64_t const k = a->ne[0];    // the dot products' length
                GGML_ASSERT(b->ne[0] == k);
                GGML_ASSERT(dst->ne[0] == a->ne[1] && dst->ne[1] == b->ne[1]);

                // Each tensor whole as host memory: views can start anywhere
                // in their buffer, so ask for their extent from data on.
                auto const* const pa = host(address_of(a->data), ggml_nbytes(a));
                auto const* const pb = host(address_of(b->data), ggml_nbytes(b));
                auto* const pd = host(address_of(dst->data), ggml_nbytes(dst));

                // ggml's broadcasting: a slice of a serves several of b
                std::int64_t const r2 = b->ne[2] / a->ne[2];
                std::int64_t const r3 = b->ne[3] / a->ne[3];

                std::size_t const ea = ggml_type_size(a->type);
                for (std::int64_t i3 = 0; i3 != dst->ne[3]; ++i3)
                {
                    for (std::int64_t i2 = 0; i2 != dst->ne[2]; ++i2)
                    {
                        auto const* const sa = pa + (i3 / r3) * a->nb[3] +
                            (i2 / r2) * a->nb[2];
                        auto const* const sb = pb + i3 * b->nb[3] + i2 * b->nb[2];
                        auto* const sd = pd + i3 * dst->nb[3] + i2 * dst->nb[2];
                        for (std::int64_t i1 = 0; i1 != dst->ne[1]; ++i1)
                        {
                            auto const* const row_b =
                                reinterpret_cast<float const*>(sb + i1 * b->nb[1]);
                            for (std::int64_t i0 = 0; i0 != dst->ne[0]; ++i0)
                            {
                                auto const* const row_a = sa + i0 * a->nb[1];
                                // double sums: this is the reference
                                double sum = 0;
                                for (std::int64_t j = 0; j != k; ++j)
                                    sum += double(to_float(a->type, row_a + j * ea)) *
                                        row_b[j];
                                *reinterpret_cast<float*>(
                                    sd + i1 * dst->nb[1] + i0 * dst->nb[0]) =
                                    static_cast<float>(sum);
                            }
                        }
                    }
                }
            }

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
