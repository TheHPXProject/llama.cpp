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
//   other threads of it may still write tensors into the card's memory;
// * check_queue() on what it gets back, before it takes the queue back;
// * if there is no file then, or check_queue() refuses it, leave the queue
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

#include "locks.hpp"    // first, see there

#include "command_queue.hpp"    // tt_metal_replay
#include "device_memory.hpp"
#include "handover.hpp"
#include "journal.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <unistd.h>

namespace ggml_tensix {

    // Where the queue is in the memory of its DRAM bank: [first, second)
    inline std::pair<std::uint64_t, std::uint64_t> queue_region(
        tt::tt_metal::replay::CommandQueueSettings const& cq) noexcept
    {
        std::uint64_t const begin = cq.dram_base + std::uint64_t(cq.cq_id) * cq.cq_size;
        return {begin, begin + cq.cq_size};
    }

    // Throws if the queue on the chip isn't where the handover says: then it
    // is an old one, of another opening of the device or of another run.
    // tt-metal and the replayer both keep a copy of the write pointer next to
    // the queue. Only reads.
    inline void check_queue(tt::tt_metal::replay::DeviceMemory& memory,
        tt::tt_metal::replay::Handover const& handover)
    {
        auto const& cq = handover.cq;
        std::uint32_t on_chip = 0;
        memory.read(cq.dram_noc_x, cq.dram_noc_y, queue_region(cq).first + cq.issue_q_wr_addr,
            &on_chip, sizeof(on_chip));
        if (on_chip != handover.cq_state.issue_fifo_wr_ptr)
            throw std::runtime_error("the command queue's write pointer is " + std::to_string(on_chip) +
                ", the handover says " + std::to_string(handover.cq_state.issue_fifo_wr_ptr) +
                ": it is an old one, the host has to hand the queue over again");
    }

    inline tt::tt_metal::replay::Handover read_handover(std::string const& path)
    {
        std::ifstream file(path, std::ios::binary);
        if (!file)
            throw std::runtime_error("can't open the handover " + path);
        std::vector<char> const bytes{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
        return tt::tt_metal::replay::load_handover(
            {reinterpret_cast<std::byte const*>(bytes.data()), bytes.size()});
    }

    // Throws unless every bank of the handover, and the queue's, is one of the
    // DRAM channels 0 to 3: the others are the memory of the nodes' Linux. On a
    // chip with all of its DRAM, translated coordinates (UMD's
    // blackhole_coordinate_manager.cpp) put channels 0 to 3 at x = 17, and 4 to
    // 7 at x = 18, from y = 12 on with 3 ports each.
    // This doesn't hold for a chip with a harvested channel: if that is one of
    // 0 to 3, channels 4 to 7 are at x = 17. The handover doesn't tell, so
    // don't use this check for such a chip.
    inline void check_banks(tt::tt_metal::replay::Handover const& handover)
    {
        constexpr std::uint32_t free_x = 17, first_y = 12, ports = 3, channels = 4;
        auto const channel_of = [](std::uint32_t const x, std::uint32_t const y) {
            if (x != free_x || y < first_y || y >= first_y + channels * ports)
                throw std::runtime_error("the handover names the DRAM core (" + std::to_string(x) + ", " +
                    std::to_string(y) + "), which isn't one of channels 0 to 3: the others belong to the nodes' "
                    "Linux, the host has to open the device with TT_METAL_RESERVED_DRAM_CHANNELS=4,5,6,7");
            return (y - first_y) / ports;
        };

        auto const& banks = handover.device.dram_banks;
        if (banks.empty())
            throw std::runtime_error("the handover names no DRAM banks");
        std::array<bool, channels> seen{};
        for (auto const& bank : banks)
        {
            if (std::exchange(seen[channel_of(bank.noc_x, bank.noc_y)], true))
                throw std::runtime_error("the handover names a DRAM channel twice");
        }
        channel_of(handover.cq.dram_noc_x, handover.cq.dram_noc_y);
    }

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
        check_banks(handover);
        if (!take_over)
        {
            check_queue(memory, handover);
            // the host's program may be older, and have no place for notes
            if (handover.cq.journal_addr == 0)
                return std::make_unique<replay::CommandQueue>(memory, handover.cq, handover.cq_state);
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

    // The chip's memory for one thread at a time. The engine's calls don't
    // overlap, but at exit the queue is given back while another thread may
    // still be copying a tensor.
    class one_at_a_time final : public tt::tt_metal::replay::DeviceMemory
    {
    public:
        explicit one_at_a_time(tt::tt_metal::replay::DeviceMemory& memory)
          : memory_(memory)
        {
        }

        void write(std::uint32_t x, std::uint32_t y, std::uint64_t address, void const* src, std::size_t size) override
        {
            in_pieces(size, [&](std::size_t const at, std::size_t const n) {
                memory_.write(x, y, address + at, static_cast<char const*>(src) + at, n);
            });
        }
        void read(std::uint32_t x, std::uint32_t y, std::uint64_t address, void* dst, std::size_t size) override
        {
            in_pieces(size, [&](std::size_t const at, std::size_t const n) {
                memory_.read(x, y, address + at, static_cast<char*>(dst) + at, n);
            });
        }
        void fence() override
        {
            auto const l = lock();
            memory_.fence();
        }
        void yield() override
        {
            memory_.yield();
        }

    private:
        // Giving the queue back must not have to wait for all of a tensor: a
        // node reads about 12 MB/s
        template <typename F>
        void in_pieces(std::size_t const size, F&& f)
        {
            constexpr std::size_t most = std::size_t(1) << 20;
            for (std::size_t at = 0; at < size; at += most)
            {
                auto const l = lock();
                f(at, std::min(most, size - at));
            }
        }

        // Not without a limit: exit() may have been called by a signal handler
        // that interrupted the holder
        std::unique_lock<mutex> lock()
        {
            std::unique_lock<mutex> l(mutex_, std::try_to_lock);
            for (auto const start = std::chrono::steady_clock::now(); !l.owns_lock(); (void) l.try_lock())
            {
                if (std::chrono::steady_clock::now() - start > std::chrono::seconds(10))
                    throw std::runtime_error("another thread uses the chip's memory");
                memory_.yield();
            }
            return l;
        }

        tt::tt_metal::replay::DeviceMemory& memory_;
        mutex mutex_;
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
                current_ = read_handover(used);
                return;
            }
            std::error_code error;
            std::filesystem::rename(in_, used, error);
            if (error)
                throw std::runtime_error("can't take the handover " + in_ + ": " + error.message() +
                    " (each can be used once, the host has to hand the queue over again)");
            // from here on, a file of this name is this run's
            std::filesystem::remove(out_);
            current_ = read_handover(used);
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
            queue_ = start_queue(*memory_, current_, take_over_, time_limit);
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
        // only once it is complete. Throws, and writes none, if there are commands nobody waited for.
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
