// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// Zones for Tracy, which shows on a timeline what each thread does, next to
// what HPX tells it (its tasks, when they wait, and its messages). Only with
// GGML_HPX and an HPX built with HPX_WITH_TRACY=ON, and only while Tracy is
// connected. Otherwise everything here is empty.
//
// GGML_TENSIX_TIMES (times.hpp) needs none of this and gives sums. Not both in
// one run: its lines in the log take time, which the zones then have in them.

#pragma once

// HPX's headers have to come before all others, see locks.hpp
#if defined(GGML_TENSIX_HPX)
#include <hpx/config.hpp>
#if defined(HPX_HAVE_TRACY)
#include <hpx/modules/tracing.hpp>
#define HPX_GGML_TENSIX_ZONES
#endif
#endif

#include <cstdint>
#include <optional>

namespace ggml_tensix {

#if defined(HPX_GGML_TENSIX_ZONES)
    // From here to the end of the scope. The name has to be there as long as
    // the program: a literal, or one of ggml's names of operations
    using zone = hpx::tracing::mark_event;
#else
    struct zone
    {
        explicit constexpr zone(char const*) noexcept {}
        ~zone() {}    // so that one that is only there for its scope is no unused variable
    };
#endif

    // The zone in which the command queue waits until the card's prefetcher has
    // taken an entry, which tt_metal_replay does somewhere within writing
    // commands. It is seen from how the queue uses the chip's memory: it reads
    // how far the prefetcher is, and calls yield() if there is no space yet.
    // The next thing it writes ends the wait, or an error. Other calls of
    // yield() are no such wait: those that wait for a marker come after reading
    // another address (the engine has a zone for them, finish()), and those that
    // take over a queue come after a fence.
    class queue_space_wait
    {
    public:
#if defined(HPX_GGML_TENSIX_ZONES)
        // where the queue reads how far the prefetcher is
        void set_place(std::uint32_t x, std::uint32_t y, std::uint64_t address)
        {
            place_ = {x, y, address};
        }
        void reads(std::uint32_t x, std::uint32_t y, std::uint64_t address)
        {
            asked_ = place{x, y, address} == place_;
        }
        void yields()
        {
            if (asked_ && !waiting_)
                waiting_.emplace("wait for space in the queue");
        }
        // also a fence, and an error: the zone must not outlive those around it
        void writes()
        {
            waiting_.reset();
            asked_ = false;
        }

    private:
        struct place
        {
            std::uint32_t x = 0, y = 0;
            std::uint64_t address = 0;

            friend bool operator==(place const&, place const&) = default;
        };

        place place_;
        bool asked_ = false;    // whether the last read was at place_
        std::optional<zone> waiting_;
#else
        void set_place(std::uint32_t, std::uint32_t, std::uint64_t) {}
        void reads(std::uint32_t, std::uint32_t, std::uint64_t) {}
        void yields() {}
        void writes() {}
#endif
    };
}    // namespace ggml_tensix
