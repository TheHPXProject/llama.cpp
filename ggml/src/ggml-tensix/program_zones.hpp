// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// The programs on the Tensix cores as zones on a timeline of their own in
// Tracy, next to those of this program's threads. Only while Tracy records,
// and only if whoever opened the device has its dispatcher note when programs
// run (tt-metal's hold_card --program-times). The engine reads these records
// from the device while it waits for it anyway, a few at a time. Neither the
// device nor the engine ever waits for them.
//
// The records have no names. What runs is known from what the engine sent:
// for each replay the dispatcher gets a command that resets the workers and
// then one for each program, and a record says the number of its command.
// Whenever everything sent has run, both have to have the same number of
// commands. If not, programs are only called "program" up to there.
//
// The last program of a step gets its record with the first command after it,
// so its zone comes with the next step.

#pragma once

#include "zones.hpp"    // first, see there

#include "device_memory.hpp"    // tt_metal_replay
#include "program_times.hpp"
#include "tt_metal/impl/dispatch/kernels/cq_commands.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <vector>

namespace ggml_tensix {

    // Converts times of the device's clock, in cycles, into nanoseconds of this
    // program's std::chrono::steady_clock. How fast the device counts isn't
    // known, and it changes, for instance when the device becomes idle. So both
    // clocks are read together again and again, and a time is converted between
    // the two points around it.
    class device_clock
    {
    public:
        // The device had the time cycles at some moment between begin and end.
        // Remembers it if the last point is older than enough, in ns
        void add(std::uint64_t const cycles, std::uint64_t const begin, std::uint64_t const end,
            std::uint64_t const enough = 5 * ms)
        {
            point const now{cycles, begin + (end - begin) / 2};
            std::uint64_t const length = end - begin;
            if (!points_.empty() && (cycles < points_.back().cycles || now.ns < points_.back().ns))
                points_.clear();
            if (!points_.empty())
            {
                // A read that took long says little about the moment, so this
                // waits for a short one, but not for too long
                shortest_ = std::min(shortest_, length);
                std::uint64_t const age = now.ns - points_.back().ns;
                if (cycles == points_.back().cycles || age < enough || (length > 2 * shortest_ && age < 3 * enough))
                    return;
            }
            points_.push_back(now);
            shortest_ = length;
            if (points_.size() > most)
                points_.pop_front();
        }

        // Whether there is a point after this time already
        bool covers(std::uint64_t const cycles) const noexcept
        {
            return points_.size() > 1 && cycles <= points_.back().cycles;
        }

        // Only for a time that is covered
        std::uint64_t operator()(std::uint64_t const cycles) const
        {
            // the first of all if the time is older than that
            auto const after = std::lower_bound(points_.begin() + 1, points_.end() - 1, cycles,
                [](point const& p, std::uint64_t const c) { return p.cycles < c; });
            point const& a = *(after - 1);
            double const speed = double(after->ns - a.ns) / double(after->cycles - a.cycles);
            return a.ns + std::uint64_t(std::int64_t(double(std::int64_t(cycles - a.cycles)) * speed));
        }

        static constexpr std::uint64_t ms = 1000000;

    private:
        static constexpr std::size_t most = 256;    // more than a second

        struct point
        {
            std::uint64_t cycles;
            std::uint64_t ns;
        };

        std::deque<point> points_;
        std::uint64_t shortest_ = 0;    // read since the last point, in ns
    };

    // Timeline: hpx::tracing::device_timeline, or that of a test
    template <typename Timeline>
    class program_zones
    {
    public:
        // Does nothing if place has no address. memory must outlive this object
        program_zones(tt::tt_metal::replay::DeviceMemory& memory, tt::tt_metal::replay::ProgramTimesPlace const& place)
        {
            if (place.address != 0)
                reader_.emplace(memory, place);
        }

        // Whether programs are shown, from the next one that is sent on
        bool active() const noexcept
        {
            return active_;
        }

        // A replay of this many programs was put into the queue. names: of its
        // operations, in their order. Only the pointers are kept
        void sent(std::vector<char const*> const& names, std::size_t const programs)
        {
            if (!active_)
                return;
            sent_.push_back(nullptr);    // resets the workers
            if (names.size() == programs)
                sent_.insert(sent_.end(), names.begin(), names.end());
            else    // one operation of several programs, or nobody knows which is which
                sent_.insert(sent_.end(), programs, names.size() == 1 ? names.front() : unknown);
            look();    // the device may have been idle, at another speed
        }

        // Shows some programs that have run, for whoever waits for the device,
        // between two looks at whether it is done. Returns whether there were
        // any. The latest ones have to wait for the next point of the clock
        bool show_some()
        {
            if (!active_)
                return false;
            look();
            if (read_.empty())
                read_some();
            return show_covered();
        }

        // Everything that was sent has run
        void all_done()
        {
            if (!reader_)
                return;
            if (!Timeline::is_recording())
            {
                active_ = false;
                sent_.clear();
                read_.clear();
                return;
            }
            if (!active_)
            {
                if (!timeline_)
                    timeline_.emplace("Tensix cores");
                active_ = true;
                started_program_ = false;
                look(soon);
                reader_->skip_to_end();
                first_ = commands();
                return;
            }

            // The records can be a little behind the workers. The number of
            // commands is only right once all of them were read: a record says
            // how many were dropped before it
            for (int tries = 0; tries != 20; ++tries)
            {
                look();
                while (read_some())
                    ;
                if (commands() >= first_ + sent_.size())
                    break;
            }
            look(soon);    // the device is idle from here on

            // Too few are fine: the last records were dropped, or are late. The
            // next one says how many. If a whole ring of them is missing, no
            // record seems to come anymore: don't collect names forever
            std::uint64_t const sent = first_ + sent_.size();
            if (commands() > sent || sent - commands() > tt::tt_metal::replay::ProgramTimesReader::capacity)
            {
                ++misaligned_;
                sent_.clear();
                first_ = commands();
            }

            // Nobody has called show_some() if the device was faster. Otherwise
            // names and records would pile up
            show_covered();
        }

        // How often the numbers of commands weren't the same
        std::size_t misaligned() const noexcept
        {
            return misaligned_;
        }

    private:
        static constexpr char const* unknown = "program";
        static constexpr std::uint64_t soon = device_clock::ms / 5;

        struct record
        {
            tt::tt_metal::replay::ProgramTime time;
            std::uint64_t command;    // that ended it
        };

        // Remembers the time if the last one is older than enough
        void look(std::uint64_t const enough = 5 * device_clock::ms)
        {
            std::uint64_t const begin = now();
            std::optional<std::uint64_t> const cycles = reader_->look();
            std::uint64_t const end = now();
            if (cycles)
                clock_.add(*cycles, begin, end, enough);
        }

        // Returns whether there were any records
        bool read_some()
        {
            std::array<tt::tt_metal::replay::ProgramTime, 16> times;
            std::size_t const n = reader_->read({times.data(), times.size()});
            if (n == 0)
                return false;
            std::uint64_t const first = reader_->command() - n - times[n - 1].dropped;
            for (std::size_t i = 0; i != n; ++i)
                read_.push_back({times[i], first + i + times[i].dropped});
            return true;
        }

        // Shows what was read, up to the latest point of the clock
        bool show_covered()
        {
            bool any = false;
            for (; !read_.empty() && clock_.covers(std::max(read_.front().time.start, read_.front().time.end)); any = true)
            {
                show(read_.front().command, read_.front().time);
                read_.pop_front();
            }
            return any;
        }

        // The number of the dispatcher's next command
        std::uint64_t commands() const
        {
            return reader_->command() + reader_->available();
        }

        // The record that ended with this command. It shows the program that the
        // command before it has started
        void show(std::uint64_t const command, tt::tt_metal::replay::ProgramTime const& time)
        {
            while (first_ + 1 < command && !sent_.empty())
                forget_first();
            char const* name = unknown;
            if (first_ + 1 == command && !sent_.empty())
            {
                name = sent_.front();
                forget_first();
            }

            bool const program = started_program_ && name != nullptr && time.end > time.start;
            started_program_ = time.command == std::uint32_t(CQ_DISPATCH_CMD_SEND_GO_SIGNAL);
            if (!program)
                return;
            // A point of the clock is only right to about a microsecond, but
            // zones mustn't overlap
            std::uint64_t const begin = std::max(clock_(time.start), last_end_);
            last_end_ = std::max(clock_(time.end), begin);
            timeline_->zone(name, begin, last_end_);
        }

        void forget_first()
        {
            sent_.pop_front();
            ++first_;
        }

        static std::uint64_t now()
        {
            auto const t = std::chrono::steady_clock::now().time_since_epoch();
            return std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(t).count());
        }

        std::optional<tt::tt_metal::replay::ProgramTimesReader> reader_;
        std::optional<Timeline> timeline_;
        device_clock clock_;
        std::deque<record> read_;    // and not shown yet
        // the names of the commands that were sent and not shown yet, null for
        // those that reset the workers, and the number of the first one
        std::deque<char const*> sent_;
        std::uint64_t first_ = 0;
        std::uint64_t last_end_ = 0;    // of the last zone
        std::size_t misaligned_ = 0;
        bool active_ = false;
        bool started_program_ = false;    // whether the last command read did
    };
}    // namespace ggml_tensix
