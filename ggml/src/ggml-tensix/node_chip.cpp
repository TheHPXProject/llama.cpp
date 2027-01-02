// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// The chip of the replay engine on a node of the card (chip.hpp): a program
// on the card's X280 cores reaches the chip's memory through their windows
// into its network (chip_memory of HPX's module async_tensix), and replays
// through a command queue that tt-metal on the host handed over as a file.
// There is no tt-metal on the node.
//
// A library of its own, loaded by the engine from GGML_TENSIX_CHIP, so that
// the backend itself doesn't need HPX.
//
// GGML_TENSIX_CHIP_OPTIONS=handover=FILE,handover-out=FILE[,take-over=yes]
//   handover      the file the host wrote (tt_metal_replay's save_handover()).
//                 It is renamed to FILE.used: each can be used only once
//   handover-out  the file for the host, written when this program exits: it
//                 takes the queue back with it (tt-metal's take_back(); see
//                 handover_file.hpp for what it has to do). There is none
//                 if the handover was refused (it is used up then as well),
//                 if a replay failed, if another thread is stuck in an access
//                 to the chip's memory at exit, or if the program ended
//                 without its exit handlers (a crash, a signal, _exit())
//   take-over     go on with the queue of an earlier program that ended in this
//                 way, on the same node: from FILE.used, and the notes that
//                 program kept next to the queue (tt_metal_replay's
//                 journal.hpp). Refused while that program is alive: it has
//                 the windows that this one needs, until Linux has ended it.
//                 Their locks are files in /run: programs in containers have to
//                 share the node's. The host must not have opened the device
//                 again since: this can't be seen from here for certain
//
// The host has to open the device with its command queues in DRAM
// (TT_METAL_DRAM_BACKED_CQ=1), and with TheHPXProject's tt-metal kept off the
// memory of the nodes' Linux (TT_METAL_RESERVED_DRAM_CHANNELS=4,5,6,7).

#include <hpx/config.hpp>
#include <hpx/async_tensix/chip_memory.hpp>

#include "chip.hpp"
#include "handover_file.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>

namespace {

    namespace replay = tt::tt_metal::replay;

    class node_chip final : public ggml_tensix::chip
    {
    public:
        explicit node_chip(std::string const& options)
          : file_(ggml_tensix::option(options, "handover"),
                ggml_tensix::option(options, "handover-out"),
                take_over(options))
        {
            // The first access to the chip. It takes the first window, which
            // every program here uses first, and throws if another has it
            file_.start(memory_);
        }

        replay::DeviceMemory& memory() override
        {
            return file_.memory();
        }
        replay::Handover const& handover() const override
        {
            return file_.handover();
        }
        replay::CommandQueue& queue() override
        {
            return file_.queue();
        }
        std::optional<bool> look_for_marker(std::uint32_t const marker) override
        {
            return file_.look_for_marker(marker);
        }
        void note_replaying() override
        {
            file_.note_replaying();
        }
        void note_state(replay::CommandQueueState const& queue, replay::WorkerState const& workers) override
        {
            file_.note_state(queue, workers);
        }

        void close() noexcept
        {
            file_.save_at_exit();
        }

    private:
        // The first access to a window has to wait for what the dead program's
        // cores were still writing, or that arrives after the takeover has
        // looked at the queue. An older chip_memory doesn't
        static bool take_over(std::string const& options)
        {
            bool const wanted = ggml_tensix::option(options, "take-over") == "yes";
#if !__has_include(<hpx/async_tensix/detail/fence_each_core.hpp>)
            if (wanted)
                throw std::runtime_error("take-over needs a newer hpx-blackhole-modules, whose chip_memory waits for "
                                         "the writes of a killed program");
#endif
            return wanted;
        }

        // first: throws if this isn't a node of a card, before the handover
        // is touched
        hpx::tensix::experimental::chip_memory memory_;
        ggml_tensix::handover_file file_;
    };

    // never deleted, see open_chip_function
    node_chip* the_chip = nullptr;
}    // namespace

extern "C" ggml_tensix::chip* ggml_tensix_open_chip_5(
    ggml_tensix::bundle::target recorded_on, char const* options, char* error, std::size_t error_size)
{
    try
    {
        // the windows of a node lead to a real chip only. Before the handover
        // is touched
        ggml_tensix::check_target(recorded_on, ggml_tensix::bundle::target::card);
        if (the_chip == nullptr)
        {
            // the handler first: without it the queue would never go back
            if (std::atexit([] {
                    if (the_chip != nullptr)
                        the_chip->close();
                }) != 0)
                throw std::runtime_error("can't register an exit handler");
            the_chip = new node_chip(options != nullptr ? options : "");
        }
        return the_chip;
    }
    catch (std::exception const& e)
    {
        std::snprintf(error, error_size, "%s", e.what());
        return nullptr;
    }
    catch (...)
    {
        std::snprintf(error, error_size, "unknown error");
        return nullptr;
    }
}
