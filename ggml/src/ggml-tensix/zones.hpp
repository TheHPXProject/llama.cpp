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
// HPX's device_timeline came later than its zones
#if __has_include(<hpx/tracing/backends/empty_device_timeline.hpp>)
#define HPX_GGML_TENSIX_PROGRAM_ZONES
#endif
#endif
#endif

#include <cstddef>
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

    // The timeline of the programs on the Tensix cores, see program_zones.hpp
#if defined(HPX_GGML_TENSIX_PROGRAM_ZONES)
    using device_timeline = hpx::tracing::device_timeline;
#else
    struct device_timeline
    {
        explicit constexpr device_timeline(char const*) noexcept {}
        static constexpr bool is_recording() noexcept
        {
            return false;
        }
        void zone(char const*, std::uint64_t, std::uint64_t) noexcept {}
    };
#endif

    // A zone to the end of the scope if there is a name, none if it is null
    class optional_zone
    {
    public:
#if defined(HPX_GGML_TENSIX_ZONES)
        explicit optional_zone(char const* name)
        {
            if (name != nullptr)
                zone_.emplace(name);
        }

    private:
        std::optional<zone> zone_;
#else
        explicit constexpr optional_zone(char const*) noexcept {}
        ~optional_zone() {}    // as that of zone
#endif
    };

    // The parts of a write to the command queue as zones of their own: the
    // commands, the copy of the write pointer, reading how far the prefetcher
    // is, the record in the journal, the fences, and the entry that announces
    // the commands. Each is one access to the card's memory. What is left of
    // the zone around them (write arguments, write commands, or wait for the
    // card for a marker) is building the commands, making the record with its
    // checksum, and the time of these zones themselves.
    //
    // A write takes 10 to 20 us on a node of the card, and a zone about 2 us.
    // Zones in every write would mostly show themselves, so only one write in
    // 61 has them. That is a prime number, as arguments and commands often
    // alternate: with an even one, all of these writes could be of one kind.
    //
    // The functions return the name of the part, or null if it gets no zone.
    class queue_write_parts
    {
    public:
#if defined(HPX_GGML_TENSIX_ZONES)
        // Where the prefetcher is, where the queue reads how far it is, and
        // the journal's place in the bank of the queue
        void set_places(std::uint32_t x, std::uint32_t y, std::uint64_t read_pointer, std::uint64_t journal,
            std::uint64_t journal_size)
        {
            x_ = x;
            y_ = y;
            read_pointer_ = read_pointer;
            journal_ = journal;
            journal_size_ = journal_size;
        }
        char const* write(std::uint32_t x, std::uint32_t y, std::uint64_t address, std::size_t size)
        {
            bool const shown = count_ == 0;
            if (x == x_ && y == y_)
            {
                // the last part of each write
                count_ = (count_ + 1) % 61;
                read_ = false;
                return shown ? "queue: entry" : nullptr;
            }
            if (!shown)
                return nullptr;
            if (journal_size_ != 0 && address >= journal_ && address - journal_ < journal_size_)
                return "queue: journal";
            return size == 4 ? "queue: write pointer" : "queue: commands";
        }
        // Only the first one of a write: while the queue is full it reads again
        // and again. Reads of other places aren't a part of a write, such as
        // those of a marker.
        char const* read(std::uint32_t x, std::uint32_t y, std::uint64_t address)
        {
            if (count_ != 0 || read_ || x != x_ || y != y_ || address != read_pointer_)
                return nullptr;
            read_ = true;
            return "queue: read";
        }
        char const* fence() const noexcept
        {
            return count_ == 0 ? "queue: fence" : nullptr;
        }

    private:
        std::uint32_t x_ = 0, y_ = 0;
        std::uint64_t read_pointer_ = 0;
        std::uint64_t journal_ = 0, journal_size_ = 0;
        unsigned count_ = 1;    // not the first write: taking over a queue comes before it
        bool read_ = false;
#else
        void set_places(std::uint32_t, std::uint32_t, std::uint64_t, std::uint64_t, std::uint64_t) {}
        static constexpr char const* write(std::uint32_t, std::uint32_t, std::uint64_t, std::size_t) noexcept
        {
            return nullptr;
        }
        static constexpr char const* read(std::uint32_t, std::uint32_t, std::uint64_t) noexcept
        {
            return nullptr;
        }
        static constexpr char const* fence() noexcept
        {
            return nullptr;
        }
#endif
    };
}    // namespace ggml_tensix
