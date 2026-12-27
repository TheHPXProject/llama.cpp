// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// How the replay engine reaches the chip: the chip's memory (reads and writes
// on its network, tt_metal_replay's DeviceMemory) and a command queue handed
// over by whoever opened the device (tt_metal_replay's Handover). Nothing
// else of the chip is needed: the engine writes the recordings and tensors
// itself and replays through tt_metal_replay's CommandQueue.
//
// Two ways to get there, each its own provider of this interface:
//
//   ttsim     tt-metal opens the device (a simulated one, in ttsim) in this
//             process, hands its command queue over, and its cluster is the
//             memory. A shared library built in tt-metal's tree (the study's
//             results/step-12b1/tools/ttsim_chip.cpp), loaded with dlopen()
//             from GGML_TENSIX_CHIP, so that the backend itself never links
//             tt-metal.
//   node      on a card's node, HPX's async_tensix: the windows into the chip
//             as memory, the handover from the host's file (node_chip.cpp,
//             the library ggml-tensix-node, built with GGML_TENSIX_NODE).
//
// A provider library exports ggml_tensix_open_chip (open_chip_function).

#pragma once

#include "command_queue.hpp"    // tt_metal_replay
#include "device_memory.hpp"
#include "handover.hpp"

#include <cstddef>

namespace ggml_tensix {

    class chip
    {
    public:
        virtual ~chip() = default;

        // The chip's memory, valid while this object lives
        virtual tt::tt_metal::replay::DeviceMemory& memory() = 0;

        // The command queue handed over: the device's settings, the queue's
        // and where the runtime left it
        virtual tt::tt_metal::replay::Handover const& handover() const = 0;

        // The engine is about to put commands into the queue, called before
        // each time: the state noted
        // last isn't the queue's any more, until the next note_state(). If the
        // process ends in between, or a replay failed (then there is no next
        // note_state()), the provider must not give the queue back. Throws if
        // the queue isn't this process's to write to (any more); the engine
        // must not touch it then.
        virtual void note_replaying() = 0;

        // Where the replayer has left the queue and the workers, after its
        // last wait. The provider gives the queue back with it when it closes
        // the device (tt-metal's take_back()), which it may have to do at
        // exit, before the engine is destroyed.
        virtual void note_state(tt::tt_metal::replay::CommandQueueState const& queue,
            tt::tt_metal::replay::WorkerState const& workers) = 0;
    };

    // The function a provider library exports under the name
    // "ggml_tensix_open_chip". options are the provider's own (from
    // GGML_TENSIX_CHIP_OPTIONS, may be empty). Returns nullptr and a message
    // in error (error_size bytes) if the chip can't be opened. The object
    // lives until the process ends; the caller never deletes it, since the
    // provider may have to close it in an exit handler of its own.
    using open_chip_function = chip* (*) (char const* options, char* error, std::size_t error_size);
}    // namespace ggml_tensix

// What a provider defines; the engine doesn't link it, it looks for the name
extern "C" __attribute__((visibility("default"))) ggml_tensix::chip* ggml_tensix_open_chip(
    char const* options, char* error, std::size_t error_size);
