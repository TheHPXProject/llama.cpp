// Copyright (c) 2027 TheHPXProject
//
// SPDX-License-Identifier: MIT

// Waiting for the card from HPX's scheduling loop (ggml-tensix's card_wait.hpp).
// Needs no chip. The argument is the number of HPX's threads.

#include "card_wait.hpp"    // first, see there

#include <hpx/hpx_start.hpp>
#include <hpx/modules/async_local.hpp>
#include <hpx/modules/futures.hpp>
#include <hpx/modules/runtime_local.hpp>
#include <hpx/modules/threading.hpp>

#include "command_queue.hpp"    // tt_metal_replay
#include "handover_file.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

    namespace replay = tt::tt_metal::replay;
    using namespace std::chrono_literals;
    using steady = std::chrono::steady_clock;

    int failed = 0;

    void check(char const* name, bool ok)
    {
        std::printf("%s: %s\n", name, ok ? "ok" : "FAILED");
        failed += ok ? 0 : 1;
    }

    // All of the chip's memory reads as the last marker reached
    class marker_memory final : public replay::DeviceMemory
    {
    public:
        std::atomic<std::uint32_t> marker{0};
        std::atomic<std::uint64_t> reads{0}, pieces{0};
        // the last marker read, and the pieces written before its first read
        std::atomic<std::uint32_t> last_seen{0};
        std::atomic<std::uint64_t> pieces_when_seen{0};
        std::atomic<bool> broken{false};
        std::atomic<int> users{0}, overlaps{0};

        void write(std::uint32_t, std::uint32_t, std::uint64_t, void const*, std::size_t) override
        {
            user const u(*this);
            std::this_thread::sleep_for(200us);
            ++pieces;
        }
        void read(std::uint32_t, std::uint32_t, std::uint64_t, void* dst, std::size_t size) override
        {
            user const u(*this);
            ++reads;
            if (broken)
                throw std::runtime_error("the chip can't be read");
            std::uint32_t const now = marker.load();
            if (last_seen.exchange(now) != now)
                pieces_when_seen = pieces.load();
            std::memcpy(dst, &now, std::min(size, sizeof(now)));
        }
        void fence() override {}
        void yield() override
        {
            hpx::execution_base::this_thread::yield("marker_memory");
        }

    private:
        struct user
        {
            explicit user(marker_memory& m)
              : m_(m)
            {
                m_.overlaps += m_.users++ != 0 ? 1 : 0;
            }
            ~user()
            {
                --m_.users;
            }
            marker_memory& m_;
        };
    };

    replay::CommandQueueSettings settings()
    {
        replay::CommandQueueSettings cq;
        cq.cq_size = 64 * 1024;
        cq.cq_start = 4096;
        cq.dram_base = 1024 * 1024;
        cq.issue_alignment = 64;
        cq.issue_q_wr_addr = 64;
        cq.marker_addr = 128;
        cq.fetch_queue.entry_size_B = 4;
        return cq;
    }

    replay::CommandQueueState first_state()
    {
        replay::CommandQueueState state;
        state.issue_fifo_wr_ptr = (1024 * 1024 + 4096) >> 4;
        return state;
    }

    class fake_chip final : public ggml_tensix::chip
    {
    public:
        marker_memory words;

        replay::DeviceMemory& memory() override
        {
            return turns_;
        }
        replay::Handover const& handover() const override
        {
            throw std::logic_error("not used");
        }
        replay::CommandQueue& queue() override
        {
            return queue_;
        }
        std::optional<bool> look_for_marker(std::uint32_t const marker) override
        {
            std::optional<bool> reached;
            turns_.try_turn([&] { reached = queue_.marker_reached(marker); });
            return reached;
        }
        void note_replaying() override {}
        void note_state(replay::CommandQueueState const&, replay::WorkerState const&) override {}

    private:
        ggml_tensix::one_at_a_time turns_{words};
        replay::CommandQueue queue_{turns_.for_queue(settings()), settings(), first_state()};
    };

    bool throws(fake_chip& card, std::uint32_t const marker)
    {
        try
        {
            ggml_tensix::card_wait::until(card, marker);
        }
        catch (std::exception const& e)
        {
            std::printf("  refused: %s\n", e.what());
            return true;
        }
        return false;
    }

    void run()
    {
        using ggml_tensix::card_wait;
        fake_chip card;
        auto& words = card.words;

        check("an HPX thread can wait like this", card_wait::possible());

        words.marker = 1;
        card_wait::until(card, 1);
        check("one look if the card is done already", words.reads == 1);

        // only this task ends the wait: even the only worker has time for it
        words.reads = 0;
        std::atomic<std::uint64_t> yields{0};
        hpx::future<void> other = hpx::async([&] {
            for (auto const start = steady::now(); steady::now() - start < 20ms; ++yields)
                hpx::this_thread::yield();
            words.marker = 2;
        });
        card_wait::until(card, 2);
        check("other tasks run while one waits", other.wait_for(0ms) == hpx::future_status::ready || yields > 0);
        other.get();
        std::printf("  %llu looks in 20 ms\n", static_cast<unsigned long long>(words.reads.load()));
        check("it looks again and again", words.reads > 2);

        // an error ends the wait, and doesn't spoil the next one
        other = hpx::async([&] {
            hpx::this_thread::sleep_for(5ms);
            words.broken = true;
        });
        check("an error ends the wait", throws(card, 3));
        other.get();
        words.broken = false;
        words.marker = 3;
        check("the next wait works", !throws(card, 3));

        // one waits only for one marker
        words.reads = 0;
        other = hpx::async([&] { card_wait::until(card, 4); });
        while (words.reads < 3)    // until it is open for certain
            hpx::this_thread::yield();
        check("a second wait is refused", throws(card, 5));
        words.marker = 4;
        other.get();

        // many short waits, some of them over before they begin
        std::atomic<std::uint32_t> wanted{4};
        std::thread device([&] {
            while (words.marker != 3004)
            {
                if (words.marker != wanted)
                    ++words.marker;
                std::this_thread::yield();
            }
        });
        for (std::uint32_t i = 5; i != 3005; ++i)
        {
            wanted = i;
            card_wait::until(card, i);
            if (static_cast<std::int32_t>(words.marker - i) < 0)
                check("a wait ends only when the marker is reached", false);
        }
        device.join();
        check("3000 waits in a row", true);

        // A copy of a tensor, of 200 us for each piece, doesn't keep the wait
        // from looking, and goes on meanwhile
        std::atomic<bool> copying{true};
        std::vector<char> tiles(20 << 20);
        hpx::future<void> copy = hpx::async([&] {
            while (copying)
            {
                card.memory().write(0, 0, 0, tiles.data(), tiles.size());
                hpx::this_thread::yield();    // for the others if there is only one worker
            }
        });
        while (words.pieces < 10)
            hpx::this_thread::yield();
        std::uint64_t most = 0, until_it_runs = 0, least = ~std::uint64_t(0);
        for (std::uint32_t i = 3005; i != 3055; ++i)
        {
            std::uint64_t at = 0;
            std::uint64_t const begin = words.pieces;
            other = hpx::async([&] {
                while (words.pieces < begin + 5)
                    hpx::this_thread::yield();
                at = words.pieces;
                words.marker = i;
            });
            card_wait::until(card, i, 10);
            std::uint64_t const end = words.pieces;
            other.get();
            std::uint64_t const seen = words.pieces_when_seen;
            most = std::max(most, seen - std::min(seen, at));
            until_it_runs = std::max(until_it_runs, end - seen);
            least = std::min(least, end - begin);
        }
        copying = false;
        copy.get();
        std::printf("  at most %llu pieces until the marker is seen, and %llu until the thread runs\n",
            static_cast<unsigned long long>(most), static_cast<unsigned long long>(until_it_runs));
        // the only worker looks once in 10 rounds, in each of which it copies
        // the whole tensor
        check("a wait doesn't wait for all of a copy", most <= (hpx::get_os_thread_count() == 1 ? 240 : 8));
        check("a copy goes on while another thread waits", least >= 5);
        check("the two never use the chip at once", words.overlaps == 0);

        // All places for functions are free again. With none left a wait can't
        // begin, and leaves nothing behind
        using hpx::threads::policies::detail::polling_function;
        using hpx::threads::policies::detail::polling_status;
        auto* const scheduler = hpx::this_thread::get_pool()->get_scheduler();
        polling_function const nothing = {[](void*) { return polling_status::idle; }, nullptr, nullptr};
        std::vector<polling_function> functions(hpx::threads::policies::scheduler_base::max_polling_functions, nothing);
        bool registered = true;
        try
        {
            for (auto const& f : functions)
                scheduler->add_polling_function(&f);
        }
        catch (std::exception const&)
        {
            registered = false;
        }
        check("nothing stays registered", registered);
        check("a wait that can't begin is an error", throws(card, 4000));
        for (auto const& f : functions)
            scheduler->remove_polling_function(&f);
        words.marker = 4000;
        check("and the next one works", !throws(card, 4000));
        // no worker calls them any more when they go
        hpx::this_thread::sleep_for(20ms);
    }
}    // namespace

int main(int argc, char** argv)
{
    std::setvbuf(stdout, nullptr, _IOLBF, BUFSIZ);
    hpx::init_params params;
    params.cfg = {std::string("hpx.os_threads=") + (argc > 1 ? argv[1] : "4"), "hpx.ignore_batch_env!=1",
        // idle workers stay awake, see card_wait.hpp
        "hpx.max_idle_backoff_time=0"};
    static char program[] = "test-tensix-wait";
    static char* args[] = {program, nullptr};
    if (ggml_tensix::card_wait::possible() || !hpx::start(nullptr, 1, args, params))
        return 1;
    try
    {
        hpx::run_as_hpx_thread(&run);
    }
    catch (std::exception const& e)
    {
        std::printf("FAILED: %s\n", e.what());
        ++failed;
    }
    hpx::post([] { hpx::finalize(); });
    hpx::stop();
    return failed == 0 ? 0 : 1;
}
