// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// How the replay engine reaches the chip: the chip's memory (reads and writes
// on its network, tt_metal_replay's DeviceMemory) and a command queue handed
// over by whoever opened the device (tt_metal_replay's Handover and
// CommandQueue). Nothing else of the chip is needed: the engine writes the
// recordings and tensors itself and replays through the queue.
//
// Two ways to get there, each its own provider of this interface:
//
//   host      tt-metal opens the device (a card, or a simulated one in
//             ttsim) in this process, hands its command queue over, and its
//             cluster is the memory. A shared library built in tt-metal's
//             tree, loaded with dlopen() from GGML_TENSIX_CHIP, so that the
//             backend itself never links tt-metal.
//   node      on a card's node, HPX's async_tensix: the windows into the chip
//             as memory, the handover from the host's file (node_chip.cpp,
//             the library ggml-tensix-node, built with GGML_TENSIX_NODE).
//
// A provider library exports ggml_tensix_open_chip_5 (open_chip_function).

#pragma once

#include "bundle.hpp"
#include "command_queue.hpp"    // tt_metal_replay
#include "device_memory.hpp"
#include "handover.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

namespace ggml_tensix {

    class chip
    {
    public:
        virtual ~chip() = default;

        // The chip's memory, valid while this object lives
        virtual tt::tt_metal::replay::DeviceMemory& memory() = 0;

        // The command queue handed over: the device's settings, the queue's
        // and where it was left, by the runtime or by an earlier program
        virtual tt::tt_metal::replay::Handover const& handover() const = 0;

        // The queue itself, there. Everything has run that was queued before
        // the chip was opened. Valid while this object lives
        virtual tt::tt_metal::replay::CommandQueue& queue() = 0;

        // Whether the queue has reached a marker, for a caller that must not
        // wait, such as HPX's scheduling loop. No value if another thread uses
        // the chip's memory: then this is the next one in line, and has to be
        // called again soon, as others wait for it. One thread at a time, while
        // nobody else uses the queue.
        virtual std::optional<bool> look_for_marker(std::uint32_t marker) = 0;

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

    // For providers: throws if recordings made on recorded_on can't be
    // replayed on their chip. The kernels in them are built for one of the
    // two.
    inline void check_target(bundle::target recorded_on, bundle::target chip)
    {
        if (recorded_on != chip)
            throw std::runtime_error(std::string("the bundle was recorded ") +
                bundle::name_of(recorded_on) + ", and can't be replayed " + bundle::name_of(chip));
    }

    // The function a provider library exports under the name
    // open_chip_name. The library is built and copied separately from the
    // engine: the number in the name goes up with every change of this
    // function, of class chip or of the types that they pass, so that the two
    // never disagree about them.
    // recorded_on is what the recordings to be replayed were made on: the
    // provider calls check_target() before it opens anything. options are the
    // provider's own (from GGML_TENSIX_CHIP_OPTIONS, may be empty). Returns
    // nullptr and a message in error (error_size bytes) if the chip can't be
    // opened. The object lives until the process ends; the caller never
    // deletes it, since the provider may have to close it in an exit handler
    // of its own.
    using open_chip_function = chip* (*) (bundle::target recorded_on, char const* options, char* error,
        std::size_t error_size);
    inline constexpr char open_chip_name[] = "ggml_tensix_open_chip_5";
}    // namespace ggml_tensix

// What a provider defines; the engine doesn't link it, it looks for the name
extern "C" __attribute__((visibility("default"))) ggml_tensix::chip* ggml_tensix_open_chip_5(
    ggml_tensix::bundle::target recorded_on, char const* options, char* error, std::size_t error_size);
