// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// What the Tensix backend needs from whatever runs its operations: the
// card's memory and the operations themselves. Two engines:
//
//   emulated  host memory behind this interface, the operations computed on
//             the CPU (emulated.cpp): checks the backend's plumbing with
//             test-backend-ops anywhere, and is the reference for the other
//   replay    the card's DRAM; the operations replayed as command lists that
//             tt-metal recorded on a host (replay.cpp, built with
//             GGML_TENSIX_REPLAY). In ttsim with tt-metal in the same process,
//             on the card from an L2CPU through HPX's async_tensix
//             (chip.hpp)
//
// Device addresses are plain 64-bit numbers in the card's memory. ggml keeps
// a tensor's place as a pointer (tensor->data), so the backend hands out
// these numbers as pointers that are never dereferenced on the CPU, as the
// GPU backends do with their device pointers.

#pragma once

#include "ggml.h"
#include "ggml-impl.h"    // ggml_cgraph
#include "ggml-tensix.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace ggml_tensix {

    using device_address = std::uint64_t;

    // The first address handed out: never 0, so that no tensor's data looks
    // like a null pointer to ggml.
    inline constexpr device_address first_address = 0x10000000;

    // ggml's tensor pointers and device addresses are the same numbers
    inline device_address address_of(void const* p) noexcept
    {
        return static_cast<device_address>(reinterpret_cast<std::uintptr_t>(p));
    }
    inline void* pointer_to(device_address a) noexcept
    {
        return reinterpret_cast<void*>(static_cast<std::uintptr_t>(a));
    }

    class engine
    {
    public:
        virtual ~engine() = default;

        virtual char const* name() const noexcept = 0;

        // The card's memory that the backend may use, in bytes
        virtual std::size_t memory_total() const noexcept = 0;
        virtual std::size_t memory_free() const noexcept = 0;

        // Memory for one ggml buffer; 0 if there isn't enough. Aligned to
        // alignment().
        virtual device_address allocate(std::size_t size) = 0;
        virtual void deallocate(device_address address) noexcept = 0;
        virtual std::size_t alignment() const noexcept = 0;

        // Copies between the node's memory and the card's. On the card a
        // write is cheap (stores through a window don't wait), a read costs
        // a round trip per word: the backend reads only results, rarely.
        virtual void write(
            device_address to, void const* from, std::size_t size) = 0;
        virtual void read(
            void* to, device_address from, std::size_t size) const = 0;
        virtual void fill(
            device_address to, std::uint8_t value, std::size_t size) = 0;

        // The same for the bytes [offset, offset + size) of tensor t as ggml
        // sees them (its type, row-major). An engine that keeps some tensors
        // in a layout of its own (the replay engine: tiles, bfloat16 and
        // bfloat8_b) converts here, knowing the tensor; by default the bytes
        // are copied as they are, at t's address.
        virtual void write_tensor(ggml_tensor const* t, void const* from,
            std::size_t offset, std::size_t size)
        {
            write(address_of(t->data) + offset, from, size);
        }
        virtual void read_tensor(ggml_tensor const* t, void* to,
            std::size_t offset, std::size_t size) const
        {
            read(to, address_of(t->data) + offset, size);
        }

        // The tiles of a KV cache as they are, see ggml-tensix.h: the bytes of
        // a row of tiles of all heads (0: this engine has no tiles for t), and
        // copies of the rows of tiles with cells [first, first + cells)
        virtual std::size_t cache_row_size(ggml_tensor const*) const
        {
            return 0;
        }
        virtual void read_cache_tiles(ggml_tensor const*, std::size_t, std::size_t, std::size_t, void*) const
        {
            throw std::runtime_error("this engine keeps no tiles");
        }
        virtual void write_cache_tiles(ggml_tensor const*, std::size_t, std::size_t, std::size_t, void const*)
        {
            throw std::runtime_error("this engine keeps no tiles");
        }

        // The tiles of a weight as they are, see ggml-tensix.h: their size and
        // that of a page (0: this engine has no tiles for t), and copies of the
        // bytes [offset, offset + size), whole pages
        struct tiles_size
        {
            std::size_t all = 0;
            std::size_t page = 0;
        };
        virtual tiles_size weight_tiles_size(ggml_tensor const*) const
        {
            return {};
        }
        // Whether it has any, and where they are, see ggml-tensix.h
        virtual bool weight_place(ggml_tensor const*, ggml_backend_tensix_place&) const
        {
            return false;
        }
        virtual void read_weight_tiles(ggml_tensor const*, std::size_t, std::size_t, void*) const
        {
            throw std::runtime_error("this engine keeps no tiles");
        }
        virtual void write_weight_tiles(ggml_tensor const*, std::size_t, std::size_t, void const*)
        {
            throw std::runtime_error("this engine keeps no tiles");
        }

        // The note for whoever takes the device's queue over, see
        // ggml-tensix.h: GGML_BACKEND_TENSIX_NOTE_SIZE bytes
        virtual void read_note(void*) const
        {
            throw std::runtime_error("this engine has no room for a note");
        }
        virtual void write_note(void const*)
        {
            throw std::runtime_error("this engine has no room for a note");
        }

        // The bytes tensor t takes in the card's memory: more than ggml's
        // when the engine's layout needs more (padding to whole tiles)
        virtual std::size_t alloc_size(ggml_tensor const* t) const
        {
            return ggml_nbytes(t);
        }

        // Whether this engine can run the operation of node (its op, types
        // and shapes), and starts it. Operations run in the order they were
        // started; finish() waits for all of them. A start may return before
        // the operation has run.
        virtual bool supports(ggml_tensor const* node) const = 0;
        virtual void start(ggml_tensor const* node) = 0;
        virtual void finish() = 0;

        // Starts graph->nodes[i] and returns how many nodes from i on that
        // took: more than one when the engine runs several as one operation
        // (the replay engine: RMS_NORM and the MUL by its weight). By default
        // the node alone.
        virtual int start(ggml_cgraph const* graph, int i)
        {
            start(graph->nodes[i]);
            return 1;
        }
    };

    // The engine named by the environment variable GGML_TENSIX_ENGINE
    // ("emulated" if it isn't set); nullptr with a message in error if it
    // isn't known or can't start.
    std::unique_ptr<engine> make_engine(std::string& error);

    // Whether GGML_TENSIX_ENGINE names a known engine, without starting it
    bool engine_known();

    std::unique_ptr<engine> make_emulated_engine();
#ifdef GGML_TENSIX_REPLAY
    std::unique_ptr<engine> make_replay_engine();
#endif
}    // namespace ggml_tensix
