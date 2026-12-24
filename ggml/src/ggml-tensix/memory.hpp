// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// What the Tensix backend needs from whatever runs its operations: the
// card's memory and the operations themselves. Two engines are planned:
//
//   emulated  host memory behind this interface, the operations computed on
//             the CPU (emulated.cpp): checks the backend's plumbing with
//             test-backend-ops anywhere, and is the reference for the other
//   replay    the card's DRAM, reached from an L2CPU of the card; the
//             operations replayed as command lists that tt-metal recorded on
//             the host (HPX's async_tensix, replay.hpp); not written yet
//
// Device addresses are plain 64-bit numbers in the card's memory. ggml keeps
// a tensor's place as a pointer (tensor->data), so the backend hands out
// these numbers as pointers that are never dereferenced on the CPU, as the
// GPU backends do with their device pointers.

#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <memory>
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

        // Whether this engine can run the operation of node (its op, types
        // and shapes), and starts it. Operations run in the order they were
        // started; finish() waits for all of them. A start may return before
        // the operation has run.
        virtual bool supports(ggml_tensor const* node) const = 0;
        virtual void start(ggml_tensor const* node) = 0;
        virtual void finish() = 0;
    };

    // The engine named by the environment variable GGML_TENSIX_ENGINE
    // ("emulated" if it isn't set); nullptr with a message in error if it
    // isn't known or can't start.
    std::unique_ptr<engine> make_engine(std::string& error);

    // Whether GGML_TENSIX_ENGINE names a known engine, without starting it
    bool engine_known();

    std::unique_ptr<engine> make_emulated_engine();
}    // namespace ggml_tensix
