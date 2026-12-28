// Greedy sampling on the device that computes the logits.
//
// llama.cpp can put a sampler into its graph (llama_set_sampler). For a greedy
// request the device then hands over one token instead of the logits of the
// whole vocabulary, whose transfer can take longer than sampling them.
//
// llama.cpp adds a row to the logits before it samples (GGML_OP_PAD). A device
// that has the operations of the sampler, but not this one, gives the same
// tokens without the gain: the logits then go through the host.

#pragma once

#include "llama-cpp.h"
#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <vector>

// The sequences of a context whose tokens the device picks. Has to be used
// like the context itself, that is, only while no batch is being decoded, and
// has to be destroyed before it.
class device_samplers {
public:
    explicit device_samplers(llama_context * ctx) : ctx_(ctx) {}
    ~device_samplers();

    device_samplers(const device_samplers &)             = delete;
    device_samplers & operator=(const device_samplers &) = delete;

    // Lets the device pick the tokens of the sequence from the next batch on.
    // False if it can't: the output layer is on the CPU, where nothing would be
    // gained, or the device doesn't have the operations. Throws
    // std::invalid_argument if the context allows more than one output for
    // each sequence (llama_context_params::n_outputs_max_per_seq), as
    // llama.cpp would then add a sampler for each of them to every graph.
    // llama.cpp plans its graphs again after a sequence was added or removed.
    bool add(int32_t seq_id);

    // The logits of the sequence can be read again after the next batch.
    void remove(int32_t seq_id);

    bool has(int32_t seq_id) const;

private:
    llama_context *                ctx_;
    std::vector<llama_sampler_ptr> samplers_;       // by sequence, or null
    bool                           unsupported_ = false;
};
