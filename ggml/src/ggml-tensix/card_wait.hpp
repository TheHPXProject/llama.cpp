// Copyright (c) 2027 TheHPXProject
//
// SPDX-License-Identifier: MIT

// Waiting for the card without using a core. The HPX thread that waits is
// suspended, and HPX's scheduling loop looks whether the card is done. Workers
// without work call the function below again and again, so it has to do almost
// nothing: it looks at the card only in one of several calls, each time with
// one read of 4 bytes, and it never waits for anything.
//
// While a wait is open, at least one worker has to stay awake: HPX puts idle
// ones to sleep, for longer each time. Until HPX does that by itself, this is
// used only with GGML_TENSIX_WAIT=poll.

#pragma once

#include "locks.hpp"    // first, see there

#if defined(GGML_TENSIX_HPX)

#include <hpx/modules/futures.hpp>
#include <hpx/modules/threading.hpp>
#include <hpx/modules/threading_base.hpp>

#include "chip.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>

namespace ggml_tensix {

    // One wait at a time: a card has one command queue, and one thread uses it
    class card_wait
    {
    public:
        // Whether the calling thread can be suspended. Programs without HPX's
        // runtime wait in another way
        static bool possible() noexcept
        {
            return hpx::threads::get_self_ptr() != nullptr;
        }

        // Returns once all has run that was queued before the marker, and how
        // often the scheduling loop has looked. Throws if the card's memory
        // can't be read any more.
        // calls: of all workers' scheduling loops together for one look.
        // Fewer make busy workers look sooner, more cost idle ones less.
        static std::uint32_t until(
            chip& card, std::uint32_t const marker, std::uint32_t const calls = default_calls)
        {
            card_wait& wait = the_wait();
            if (wait.used_.exchange(true, std::memory_order_acquire))
                throw std::logic_error("ggml-tensix: two threads wait for the card");
            end_of_use const end(wait);

            // The card may be done already. This also makes the chip's memory
            // ready for this address, which might have to suspend
            if (card.queue().marker_reached(marker))
                return 0;

            hpx::future<void> done = wait.start(card, marker, calls);
            polling const registered;
            done.get();
            return wait.looks_;
        }

        static constexpr std::uint32_t default_calls = 100;

    private:
        card_wait() = default;

        // Never destroyed: workers may still call poll() at the program's exit
        static card_wait& the_wait()
        {
            static card_wait* const wait = new card_wait;
            return *wait;
        }

        struct end_of_use
        {
            explicit end_of_use(card_wait& wait) noexcept
              : wait_(wait)
            {
            }
            ~end_of_use()
            {
                wait_.close();
                wait_.used_.store(false, std::memory_order_release);
            }
            end_of_use(end_of_use const&) = delete;
            end_of_use& operator=(end_of_use const&) = delete;

            card_wait& wait_;
        };

        // Where the scheduling loop learns about poll(), for as long as the
        // wait is open. Only the workers of this thread's pool look.
        class polling
        {
        public:
            polling()
              : scheduler_(hpx::this_thread::get_pool()->get_scheduler())
            {
                scheduler_->add_polling_function(&function);
            }
            ~polling()
            {
                scheduler_->remove_polling_function(&function);
            }
            polling(polling const&) = delete;
            polling& operator=(polling const&) = delete;

        private:
            static hpx::threads::policies::detail::polling_status look(void*) noexcept
            {
                the_wait().poll();
                // not busy: that would keep all workers awake
                return hpx::threads::policies::detail::polling_status::idle;
            }
            static std::size_t open_waits(void*) noexcept
            {
                return the_wait().open_.load(std::memory_order_relaxed) ? 1 : 0;
            }
            static constexpr hpx::threads::policies::detail::polling_function function{&look, &open_waits, nullptr};

            hpx::threads::policies::scheduler_base* scheduler_;
        };

        hpx::future<void> start(chip& card, std::uint32_t const marker, std::uint32_t const calls)
        {
            // A worker that is late may still be in poll() for the last wait
            while (looking_.exchange(true, std::memory_order_acquire))
                hpx::this_thread::yield();
            card_ = &card;
            marker_ = marker;
            calls_for_look_.store(calls, std::memory_order_relaxed);
            done_ = hpx::promise<void>();
            hpx::future<void> done = done_.get_future();
            looks_ = 0;
            calls_.store(0, std::memory_order_relaxed);
            open_.store(true, std::memory_order_relaxed);
            looking_.store(false, std::memory_order_release);
            return done;
        }

        // Only does something if an exception has ended the wait, and not poll().
        // Doesn't suspend, as it may run while that exception is handled
        void close() noexcept
        {
            while (looking_.exchange(true, std::memory_order_acquire))
                std::this_thread::yield();
            if (open_.load(std::memory_order_relaxed))
            {
                open_.store(false, std::memory_order_relaxed);
                try
                {
                    // It may be in line for the chip's memory, where all others
                    // would wait for it: one look takes it out
                    while (!card_->look_for_marker(marker_))
                        std::this_thread::yield();
                }
                catch (...)
                {
                    // the memory can't be read, but it's out of the line
                }
            }
            looking_.store(false, std::memory_order_release);
        }

        // Called by all workers at once, not on HPX threads
        void poll() noexcept
        {
            if (!open_.load(std::memory_order_relaxed))
                return;
            // Two workers may count the same call, which does no harm
            std::uint32_t const calls = calls_.load(std::memory_order_relaxed) + 1;
            calls_.store(calls, std::memory_order_relaxed);
            if (calls < calls_for_look_.load(std::memory_order_relaxed) ||
                looking_.exchange(true, std::memory_order_acquire))
                return;
            if (!open_.load(std::memory_order_relaxed))
            {
                looking_.store(false, std::memory_order_release);
                return;
            }

            bool reached = false;
            std::exception_ptr error;
            try
            {
                ++looks_;
                // If another thread uses the card's memory, this is the next
                // one in line: look again with the next call
                std::optional<bool> const look = card_->look_for_marker(marker_);
                reached = look.value_or(false);
                if (look)
                    calls_.store(0, std::memory_order_relaxed);
            }
            catch (...)
            {
                error = std::current_exception();
            }

            if (!reached && !error)
            {
                looking_.store(false, std::memory_order_release);
                return;
            }

            // Of this object, nothing may be used after looking_ is cleared:
            // the next wait may start as soon as the thread runs again
            open_.store(false, std::memory_order_relaxed);
            hpx::promise<void> done = std::move(done_);
            looking_.store(false, std::memory_order_release);
            if (error)
                done.set_exception(std::move(error));
            else
                done.set_value();
        }

        // what idle workers use all the time
        std::atomic<std::uint32_t> calls_{0};
        std::atomic<std::uint32_t> calls_for_look_{default_calls};
        std::atomic<bool> open_{false};
        std::atomic<bool> looking_{false};    // for what follows

        std::uint32_t marker_ = 0;
        std::uint32_t looks_ = 0;
        chip* card_ = nullptr;
        hpx::promise<void> done_;

        std::atomic<bool> used_{false};
    };
}    // namespace ggml_tensix

#endif
