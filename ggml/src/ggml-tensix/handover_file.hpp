// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// A command queue that the host's tt-metal handed over as a file
// (tt_metal_replay's save_handover()), and the file it gets back with where
// the queue was left (tt-metal's replay::take_back()). For the chip providers
// (chip.hpp) that don't open the device themselves.
//
// Whoever goes on from a wrong place in the queue can hang the chip, so
// everything here refuses when in doubt. What the host has to do:
// * remove an old file of the second name before it writes the first one, and
//   give the first one its name only when it is complete;
// * give each handover to one program: a copy on another node could be used
//   there as well, and two writers hang the chip;
// * wait until the program has ended, not only for the second file: until then
//   it has the card's memory open, and other threads of it may still read
//   there;
// * check_given_back() (tt_metal_replay) on what it gets back, before it takes
//   the queue back;
// * if there is no file then, or check_given_back() refuses it, leave the queue
//   alone. That includes closing the device: tt-metal's teardown puts
//   commands into the queue, from where it was before the handover. The
//   host's process has to end without it (_exit()), and the next one opens the
//   device again. Opening resets the cores without waiting for their
//   transfers, so let the chip finish what was queued first.
//
// If a program ends without giving the queue back, another one on the same
// node can go on with it (take_over), as long as the host leaves the device as
// it is: the queue's journal (tt_metal_replay's journal.hpp) says where the
// first one was.

#pragma once

#include "locks.hpp"    // these two first, see there
#include "zones.hpp"

#include "command_queue.hpp"    // tt_metal_replay
#include "device_memory.hpp"
#include "handover.hpp"
#include "journal.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

#include <unistd.h>

namespace ggml_tensix {

    // This start of this machine: another one, or this one started again, has
    // another number
    inline tt::tt_metal::replay::QueueOwner this_boot()
    {
        std::string const path = "/proc/sys/kernel/random/boot_id";
        std::ifstream file(path);
        tt::tt_metal::replay::QueueOwner owner;
        std::size_t digits = 0;
        // a UUID, 32 hexadecimal digits with dashes between them
        for (char c; file.get(c) && c != '\n';)
        {
            if (c == '-')
                continue;
            std::size_t const value = std::string("0123456789abcdef").find(c);
            if (value == std::string::npos || digits == 32)
                throw std::runtime_error(path + " is no UUID");
            owner.boot_id[digits / 8] = owner.boot_id[digits / 8] << 4 | std::uint32_t(value);
            ++digits;
        }
        if (digits != 32)
            throw std::runtime_error("can't read " + path);
        return owner;
    }

    inline constexpr std::chrono::milliseconds take_over_time_limit{60000};

    // Starts the queue of a handover, where the runtime left it, or with
    // take_over where an earlier program on this node did, which must have
    // ended. Then everything that one had queued has run when this returns, and
    // the handover gets the state that the queue has now. If this throws,
    // nobody may use the queue any more. memory must outlive the queue.
    // time_limit: for what the earlier program has queued to run. That can be a
    // whole step, which takes seconds at most on a card; if it takes longer
    // than this, the chip hangs. The simulator needs more.
    inline std::unique_ptr<tt::tt_metal::replay::CommandQueue> start_queue(
        tt::tt_metal::replay::DeviceMemory& memory, tt::tt_metal::replay::Handover& handover, bool const take_over,
        std::chrono::milliseconds const time_limit = take_over_time_limit)
    {
        namespace replay = tt::tt_metal::replay;
        // before anything is written, and the first before the queue is read
        replay::check_banks(handover);
        if (!take_over)
        {
            replay::check_queue(memory, handover);
            // the host's program may be older, and have no place for notes
            if (handover.cq.journal_addr == 0)
                return std::make_unique<replay::CommandQueue>(memory, handover.cq, handover.cq_state);
            // Another copy of a handover that somebody has used already, even
            // if that one queued nothing: the host may be about to close it
            if (!replay::is_unused(memory, handover))
                throw std::runtime_error("an earlier program has used this queue: take it over (take-over=yes), or "
                                         "have the host hand it over again");
            replay::JournalRecord first;
            first.state = handover.cq_state;
            first.workers = handover.workers;
            return std::make_unique<replay::CommandQueue>(memory, handover.cq, first, this_boot());
        }

        auto const taken =
            replay::take_over(memory, handover, this_boot(), static_cast<std::uint32_t>(time_limit.count()));
        auto queue = std::make_unique<replay::CommandQueue>(memory, handover.cq, taken.record, this_boot());
        std::uint32_t const marker = queue->record_marker(handover.device, taken.record.workers);
        auto const start = std::chrono::steady_clock::now();
        while (!queue->marker_reached(marker))
        {
            if (std::chrono::steady_clock::now() - start > time_limit)
                throw std::runtime_error("the chip doesn't finish what the earlier program has queued: leave it "
                                         "alone, it may hang");
            memory.yield();
        }
        handover.cq_state = queue->state();
        handover.workers = taken.record.workers;
        return queue;
    }

    // The chip's memory for one thread at a time. One may copy tiles of the KV
    // cache while another replays, and at exit the queue is given back while
    // another thread may still be copying a tensor. The queue's commands go
    // first: a step has many small writes, and would otherwise wait for a piece
    // of the copy each time. All others take turns in the order in which they
    // came, also the queue when it only looks how far the chip is: it does that
    // all the time while it waits. try_turn() is for those that mustn't wait.
    class one_at_a_time final : public tt::tt_metal::replay::DeviceMemory
    {
    public:
        // time_limit: for how long nobody may get a turn
        explicit one_at_a_time(tt::tt_metal::replay::DeviceMemory& memory,
            std::chrono::milliseconds const time_limit = std::chrono::seconds(10))
          : memory_(memory)
          , for_queue_(*this)
          , time_limit_(time_limit)
        {
        }

        void write(std::uint32_t x, std::uint32_t y, std::uint64_t address, void const* src, std::size_t size) override
        {
            write(x, y, address, src, size, false);
        }
        void read(std::uint32_t x, std::uint32_t y, std::uint64_t address, void* dst, std::size_t size) override
        {
            read_pieces(x, y, address, dst, size);
        }
        void fence() override
        {
            fence(false);
        }
        void yield() override
        {
            memory_.yield();
        }

        // The same memory for the command queue, which still has to write its
        // last notes after stop_writes()
        tt::tt_metal::replay::DeviceMemory& for_queue(tt::tt_metal::replay::CommandQueueSettings const& queue)
        {
            for_queue_.set_place_of_queue(queue);
            return for_queue_;
        }

        // Calls f, which may use the queue's memory, if it's possible at once.
        // Otherwise returns false and keeps a place in line, in front of all
        // others, so the caller has to come back soon. (It has no place if
        // another thread was just looking at the line.) Nothing here suspends
        // an HPX thread, and Tracy gets no zones. One thread at a time, and
        // nobody else may use the queue's memory meanwhile.
        // Throws, and gives up the place, if nothing has moved on for the time
        // limit since the first of the calls that returned false.
        template <typename F>
        bool try_turn(F&& f)
        {
            if (!trying_.take(true))
            {
                std::uint64_t const turns = turns_.load(std::memory_order_relaxed);
                auto const now = std::chrono::steady_clock::now();
                if (!stalled_since_ || turns != turns_then_)
                {
                    stalled_since_ = now;
                    turns_then_ = turns;
                }
                else if (now - *stalled_since_ > time_limit_)
                {
                    stalled_since_.reset();
                    trying_.give_up();
                    throw std::runtime_error(stalled);
                }
                return false;
            }
            turn const t(*this);
            stalled_since_.reset();
            queue_memory::without_turns const own(for_queue_);
            f();
            return true;
        }

        // From now on nothing is written any more but by the queue, also not by
        // a thread that is in the middle of a tensor: the process is ending,
        // and the memory may be another one's. Waits for the piece that thread
        // is writing. Throws if that takes too long; no other piece follows
        // then either.
        void stop_writes()
        {
            // before waiting, for that case
            stopped_.store(true, std::memory_order_relaxed);
            turn const t(*this, true);
        }

    private:
        class queue_memory final : public tt::tt_metal::replay::DeviceMemory
        {
        public:
            explicit queue_memory(one_at_a_time& all)
              : all_(all)
            {
            }
            void write(
                std::uint32_t x, std::uint32_t y, std::uint64_t address, void const* src, std::size_t size) override
            {
                space_.writes();
                optional_zone const part(parts_.write(x, y, address, size));
                all_.write(x, y, address, src, size, true);
            }
            void read(std::uint32_t x, std::uint32_t y, std::uint64_t address, void* dst, std::size_t size) override
            {
                if (has_turn_)
                {
                    all_.memory_.read(x, y, address, dst, size);
                    return;
                }
                space_.reads(x, y, address);
                end_wait_on_error([&] {
                    optional_zone const part(parts_.read(x, y, address));
                    all_.read_pieces(x, y, address, dst, size);
                });
            }
            void fence() override
            {
                space_.writes();
                optional_zone const part(parts_.fence());
                all_.fence(true);
            }
            void yield() override
            {
                space_.yields();
                end_wait_on_error([&] { all_.yield(); });
            }
            void set_place_of_queue(tt::tt_metal::replay::CommandQueueSettings const& queue)
            {
                space_.set_place(queue.prefetcher_noc_x, queue.prefetcher_noc_y, queue.prefetch_q_rd_addr);
                parts_.set_places(queue.prefetcher_noc_x, queue.prefetcher_noc_y, queue.prefetch_q_rd_addr,
                    queue.journal_addr, queue.journal_addr == 0 ? 0 : tt::tt_metal::replay::Journal::size_B);
            }

            // While this exists, the caller has the turn for what it reads
            class without_turns
            {
            public:
                explicit without_turns(queue_memory& queue) noexcept
                  : queue_(queue)
                {
                    queue_.has_turn_ = true;
                }
                ~without_turns()
                {
                    queue_.has_turn_ = false;
                }
                without_turns(without_turns const&) = delete;
                without_turns& operator=(without_turns const&) = delete;

            private:
                queue_memory& queue_;
            };

        private:
            // nothing in the catch block suspends
            template <typename F>
            void end_wait_on_error(F&& f)
            {
                try
                {
                    f();
                }
                catch (...)
                {
                    space_.writes();
                    throw;
                }
            }

            one_at_a_time& all_;
            bool has_turn_ = false;

            // for Tracy
            queue_space_wait space_;
            queue_write_parts parts_;
        };

        void write(std::uint32_t x, std::uint32_t y, std::uint64_t address, void const* src, std::size_t size,
            bool const of_queue)
        {
            in_pieces(size, of_queue, [&](std::size_t const at, std::size_t const n) {
                // the turns order the pieces, so this needs no order of its own
                if (of_queue || !stopped_.load(std::memory_order_relaxed))
                {
                    memory_.write(x, y, address + at, static_cast<char const*>(src) + at, n);
                    // Before the next thread points the window somewhere else:
                    // it can't wait for this core's writes
                    memory_.fence();
                }
            });
        }
        void fence(bool const of_queue)
        {
            turn const t(*this, of_queue);
            memory_.fence();
        }
        void read_pieces(std::uint32_t x, std::uint32_t y, std::uint64_t address, void* dst, std::size_t size)
        {
            in_pieces(size, false, [&](std::size_t const at, std::size_t const n) {
                memory_.read(x, y, address + at, static_cast<char*>(dst) + at, n);
            });
        }

        // Giving the queue back must not have to wait for all of a tensor: a
        // node reads about 12 MB/s
        template <typename F>
        void in_pieces(std::size_t const size, bool const first, F&& f)
        {
            constexpr std::size_t most = std::size_t(1) << 20;
            for (std::size_t at = 0; at < size; at += most)
            {
                turn const t(*this, first);
                f(at, std::min(most, size - at));
            }
        }

        // A place in one of the lines, given up if an exception ends the wait
        class in_line
        {
        public:
            in_line(one_at_a_time& all, std::deque<std::uint64_t>& line)
              : all_(all)
              , line_(line)
            {
            }
            ~in_line()
            {
                give_up();
            }
            in_line(in_line const&) = delete;
            in_line& operator=(in_line const&) = delete;

            void give_up() noexcept
            {
                // not without a limit, for the reason given in turn
                for (int i = 0; place_ != 0 && i != 1000000; ++i)
                {
                    std::unique_lock<mutex> const l(all_.mutex_, std::try_to_lock);
                    if (l.owns_lock())
                    {
                        std::erase(line_, place_);
                        place_ = 0;
                    }
                }
            }

            // Gets in line with the first call that gets the lock
            bool take(bool const first)
            {
                std::unique_lock<mutex> const l(all_.mutex_, std::try_to_lock);
                if (!l.owns_lock())
                    return false;
                if (place_ == 0)
                {
                    line_.push_back(all_.last_place_ + 1);
                    place_ = ++all_.last_place_;
                }
                // At the end of the process a thread in front may never run
                // again, and nothing but the queue writes any more
                bool const ending = all_.stopped_.load(std::memory_order_relaxed);
                if (all_.taken_ ||
                    (!ending && (line_.front() != place_ || (!first && !all_.first_line_.empty()))))
                    return false;

                std::erase(line_, place_);    // it may not be the first one
                place_ = 0;
                all_.taken_ = true;
                all_.turns_.fetch_add(1, std::memory_order_relaxed);
                return true;
            }

        private:
            one_at_a_time& all_;
            std::deque<std::uint64_t>& line_;
            std::uint64_t place_ = 0;
        };

        // While this exists, no other thread uses the chip. With first, before
        // all that wait without it.
        class turn
        {
        public:
            // Not without a limit: exit() may have been called by a signal
            // handler that interrupted the thread whose turn it is. Others
            // getting their turns is no reason to give up.
            turn(one_at_a_time& all, bool const first)
              : all_(all)
            {
                in_line me(all, first ? all.first_line_ : all.line_);
                auto start = std::chrono::steady_clock::now();
                std::uint64_t turns = all_.turns_.load(std::memory_order_relaxed);
                while (!me.take(first))
                {
                    auto const now = std::chrono::steady_clock::now();
                    if (std::uint64_t const t = all_.turns_.load(std::memory_order_relaxed); t != turns)
                    {
                        turns = t;
                        start = now;
                    }
                    else if (now - start > all_.time_limit_)
                    {
                        throw std::runtime_error(stalled);
                    }
                    all_.memory_.yield();
                }
            }
            // for a caller that has taken it
            explicit turn(one_at_a_time& all) noexcept
              : all_(all)
            {
            }
            ~turn()
            {
                std::lock_guard<mutex> const l(all_.mutex_);
                all_.taken_ = false;
                all_.turns_.fetch_add(1, std::memory_order_relaxed);
            }
            turn(turn const&) = delete;
            turn& operator=(turn const&) = delete;

        private:
            one_at_a_time& all_;
        };

        tt::tt_metal::replay::DeviceMemory& memory_;
        queue_memory for_queue_;
        std::chrono::milliseconds time_limit_;

        // who waits, in this order; the lock is only for these
        mutex mutex_;
        std::deque<std::uint64_t> first_line_, line_;
        std::uint64_t last_place_ = 0;
        bool taken_ = false;
        std::atomic<std::uint64_t> turns_{0};    // how many have begun and ended

        std::atomic<bool> stopped_{false};

        static constexpr char const* stalled = "another thread uses the chip's memory";

        // of try_turn(): its place, and since when it gets no turn while
        // turns_ stays the same
        in_line trying_{*this, first_line_};
        std::optional<std::chrono::steady_clock::time_point> stalled_since_;
        std::uint64_t turns_then_ = 0;
    };

    class handover_file
    {
    public:
        // Takes the handover from the file in; save() writes to the file out.
        // The file in can be used only once: the queue moves on with the first
        // replay, and the file doesn't say so. Another program that started
        // from it would write over commands the chip is still reading. So it
        // gets another name before it is read, and of two programs one gets it.
        // With take_over it has that name already: the program that took it has
        // ended without giving the queue back. Up to the caller: that it has
        // ended, that no other program takes the queue over (start() reads the
        // chip's memory before it writes there, which can be the test for both),
        // and that the host has not opened the device again since.
        handover_file(std::string in, std::string out, bool take_over = false)
          : in_(std::move(in))
          , out_(std::move(out))
          , take_over_(take_over)
          , process_(::getpid())
        {
            if (in_.empty() || out_.empty())
                throw std::runtime_error("the options handover=FILE and handover-out=FILE are needed");
            if (in_ == out_)
                throw std::runtime_error("handover and handover-out must be different files");

            std::string const used = in_ + ".used";
            if (take_over_)
            {
                // then the other file is of an earlier opening of the device
                if (std::filesystem::exists(in_))
                    throw std::runtime_error("nobody has taken the handover " + in_ + " yet: use that one");
                if (std::filesystem::exists(out_))
                    throw std::runtime_error("the queue was given back already, with " + out_);
                current_ = tt::tt_metal::replay::read_handover(used);
                return;
            }
            std::error_code error;
            std::filesystem::rename(in_, used, error);
            if (error)
                throw std::runtime_error("can't take the handover " + in_ + ": " + error.message() +
                    " (each can be used once, the host has to hand the queue over again)");
            // from here on, a file of this name is this run's
            std::filesystem::remove(out_);
            current_ = tt::tt_metal::replay::read_handover(used);
        }

        // Starts the queue. Before anything else of this chip is used. memory
        // must outlive this object. time_limit: see start_queue()
        void start(tt::tt_metal::replay::DeviceMemory& memory,
            std::chrono::milliseconds const time_limit = take_over_time_limit)
        {
            {
                std::lock_guard<mutex> lock(mutex_);
                known_ = false;
            }
            memory_ = std::make_unique<one_at_a_time>(memory);
            queue_ = start_queue(memory_->for_queue(current_.cq), current_, take_over_, time_limit);
            std::lock_guard<mutex> lock(mutex_);
            known_ = true;
        }

        // What start() has made
        tt::tt_metal::replay::DeviceMemory& memory() noexcept
        {
            return *memory_;
        }
        tt::tt_metal::replay::CommandQueue& queue() noexcept
        {
            return *queue_;
        }

        // See chip::look_for_marker()
        std::optional<bool> look_for_marker(std::uint32_t const marker)
        {
            std::optional<bool> reached;
            memory_->try_turn([&] { reached = queue_->marker_reached(marker); });
            return reached;
        }

        // As handed over, and once note_state() was called with its state.
        // For the thread that replays.
        tt::tt_metal::replay::Handover const& handover() const noexcept
        {
            return current_;
        }

        // Commands are about to be put into the queue: where it is isn't known
        // until the next note_state(). Throws if the queue isn't ours to write
        // to: it was given back already (at exit, other threads may still be
        // computing), or this is a forked child, which has the parent's
        // mappings and a copy of where its queue is.
        void note_replaying()
        {
            if (::getpid() != process_)
                throw std::runtime_error("this process didn't open the chip");
            std::lock_guard<mutex> lock(mutex_);
            if (closed_)
                throw std::runtime_error("the command queue was given back, this process is ending");
            known_ = false;
        }

        // Where the queue and the workers are now. Call it only when all
        // replays have been waited for.
        void note_state(tt::tt_metal::replay::CommandQueueState const& queue,
            tt::tt_metal::replay::WorkerState const& workers)
        {
            std::lock_guard<mutex> lock(mutex_);
            current_.cq_state = queue;
            current_.workers = workers;
            known_ = true;
        }

        // Gives the queue back: writes the handover with the state noted last.
        // Nothing can be replayed afterwards. The file appears under its name
        // only once it is complete. Throws, and writes none, if there are
        // commands nobody waited for, or if another thread is stuck in an
        // access to the chip's memory.
        void save()
        {
            // a forked child must not give back its parent's queue
            if (::getpid() != process_)
                throw std::runtime_error("this process didn't open the chip");

            // exit() may have been called by a signal handler that interrupted
            // the holder of the lock: don't wait for it
            std::unique_lock<mutex> lock(mutex_, std::try_to_lock);
            if (!lock.owns_lock())
                throw std::runtime_error("the queue is in use");
            if (closed_)
                return;
            closed_ = true;
            if (!known_)
                throw std::runtime_error("a replay wasn't waited for or failed, so nobody knows where the queue is");

            std::string const part = out_ + ".part";
            {
                std::ofstream file(part, std::ios::binary | std::ios::trunc);
                tt::tt_metal::replay::save_handover(current_, file);
                file.close();
                if (!file)
                    throw std::runtime_error("can't write " + part);
            }
            // No tensor any more. If that fails, because another thread is stuck
            // in an access, the queue isn't given back, and the next program can
            // still take it over
            if (memory_)
                memory_->stop_writes();
            // Before the host can go on with the queue: from here on nobody can
            // take it over. Not earlier: without the file, that is all that is
            // left
            if (queue_)
                queue_->close_journal();
            std::filesystem::rename(part, out_);
        }

        // For exit handlers, which mustn't throw
        void save_at_exit() noexcept
        {
            try
            {
                save();
            }
            catch (std::exception const& e)
            {
                std::fprintf(stderr,
                    "ggml-tensix: the command queue isn't given back, the host must not use or close the device, but open it anew: %s\n",
                    e.what());
            }
        }

    private:
        std::string in_, out_;
        bool take_over_;
        ::pid_t process_;
        std::unique_ptr<one_at_a_time> memory_;    // before the queue that uses it
        std::unique_ptr<tt::tt_metal::replay::CommandQueue> queue_;
        mutex mutex_;    // for what follows
        tt::tt_metal::replay::Handover current_;    // with the state noted last
        bool known_ = true;    // whether that is where the queue is
        bool closed_ = false;    // given back, or tried to
    };

    // The value of key in a provider's options, "key=value,key=value,...";
    // empty if it isn't there
    inline std::string option(std::string const& options, std::string const& key)
    {
        std::size_t begin = 0;
        while (begin < options.size())
        {
            std::size_t end = options.find(',', begin);
            if (end == std::string::npos)
                end = options.size();
            if (options.compare(begin, key.size() + 1, key + "=") == 0)
                return options.substr(begin + key.size() + 1, end - begin - key.size() - 1);
            begin = end + 1;
        }
        return {};
    }
}    // namespace ggml_tensix
