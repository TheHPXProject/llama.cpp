// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// Where the time goes, with GGML_TENSIX_TIMES=1: one line in the debug log
// for each graph and each copy of a tensor, and within the graphs for each
// wait of the engine for the card and each value it reads there, written when
// what it tells of has ended. And one for each operation that ggml's CPU
// backend runs for the engine, before it does. test-tensix-replay reads them.
//
// And the sums of all that, which are always there: ggml_backend_tensix_times
// in ggml-tensix.h.

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace ggml_tensix {

    inline bool log_times()
    {
        static bool const enabled = [] {
            char const* const value = std::getenv("GGML_TENSIX_TIMES");
            return value != nullptr && std::strcmp(value, "1") == 0;
        }();
        return enabled;
    }

    class stopwatch
    {
    public:
        // since it was made
        double ms() const
        {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin_).count();
        }

    private:
        std::chrono::steady_clock::time_point begin_ = std::chrono::steady_clock::now();
    };

    // What the backend does at a moment. See ggml_backend_tensix_times
    enum class work : std::uint8_t
    {
        none,    // the program is outside of the backend
        preparing,
        sending,
        waiting,
        reading,
        on_host,
        copying,
        count
    };

    // The time of each kind of work, and how often it began. Each moment
    // belongs to one kind only, so the times add up.
    //
    // The backend's calls don't overlap, except for copies of tiles (add_copy()),
    // so there is one current kind. They may come from different threads, and
    // others read the sums meanwhile, so all of it is atomic.
    class work_times
    {
    public:
        // Returns what was done before
        work change_to(work next) noexcept
        {
            std::int64_t const now = clock_ns();
            std::int64_t const begin = begin_.exchange(now, std::memory_order_relaxed);
            work const before = current_.exchange(next, std::memory_order_relaxed);
            ns_[std::size_t(before)].fetch_add(now - begin, std::memory_order_relaxed);
            return before;
        }

        void count(work w) noexcept
        {
            counts_[std::size_t(w)].fetch_add(1, std::memory_order_relaxed);
        }

        // A copy of tiles, which another thread may have made meanwhile: on top
        // of the current kind
        void add_copy(std::int64_t ns) noexcept
        {
            ns_[std::size_t(work::copying)].fetch_add(ns, std::memory_order_relaxed);
            count(work::copying);
        }

        // A recording was replayed: a list of several operations, or a single one
        void add_replay(bool list) noexcept
        {
            (list ? lists_ : singles_).fetch_add(1, std::memory_order_relaxed);
        }
        std::int64_t lists() const noexcept
        {
            return lists_.load(std::memory_order_relaxed);
        }
        std::int64_t singles() const noexcept
        {
            return singles_.load(std::memory_order_relaxed);
        }

        // Of what has ended
        std::int64_t ns(work w) const noexcept
        {
            return ns_[std::size_t(w)].load(std::memory_order_relaxed);
        }

        std::int64_t times_begun(work w) const noexcept
        {
            return counts_[std::size_t(w)].load(std::memory_order_relaxed);
        }

    private:
        static std::int64_t clock_ns() noexcept
        {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count();
        }

        using sums = std::array<std::atomic<std::int64_t>, std::size_t(work::count)>;
        sums ns_{};
        sums counts_{};
        std::atomic<std::int64_t> lists_{0};
        std::atomic<std::int64_t> singles_{0};
        std::atomic<std::int64_t> begin_{clock_ns()};
        std::atomic<work> current_{work::none};
    };

    inline work_times& all_times()
    {
        static work_times times;
        return times;
    }

    // The backend does this until the end of the scope, but for what scopes
    // within it do
    class doing
    {
    public:
        explicit doing(work w) noexcept
          : before_(all_times().change_to(w))
        {
            all_times().count(w);
        }
        ~doing()
        {
            all_times().change_to(before_);
        }
        doing(doing const&) = delete;
        doing& operator=(doing const&) = delete;

    private:
        work before_;
    };
}    // namespace ggml_tensix
