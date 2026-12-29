#include "device_sampler.h"

#include "ggml-backend.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

// What the last sampler of a chain was asked when llama.cpp set up the chain
struct token_only {
    uint32_t outputs   = 0;
    bool     on_device = false;
};

// Is called only if the samplers before this one can run on the device
bool token_only_backend_init(llama_sampler * sampler,
                             ggml_backend_buffer_type_t buffer_type,
                             uint32_t outputs) {
    auto & self = *static_cast<token_only *>(sampler->ctx);
    ggml_backend_dev_t const device = ggml_backend_buft_get_device(buffer_type);

    self.outputs   = outputs;
    self.on_device = device != nullptr &&
        ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_CPU;
    return self.on_device;
}

// llama.cpp copies everything that the samplers leave from the device, also
// logits that no sampler has changed: leaves nothing but the token.
void token_only_backend_apply(llama_sampler *, ggml_context *, ggml_cgraph *,
                              llama_sampler_data * data) {
    data->logits     = nullptr;
    data->probs      = nullptr;
    data->candidates = nullptr;
}

llama_sampler * init_token_only(token_only & state) {
    static llama_sampler_i iface = [] {
        llama_sampler_i i = {};
        i.name          = [](const llama_sampler *) { return "token-only"; };
        i.apply         = [](llama_sampler *, llama_token_data_array *) {};
        i.backend_init  = token_only_backend_init;
        i.backend_apply = token_only_backend_apply;
        return i;
    }();
    return llama_sampler_init(&iface, &state);
}

}  // namespace

device_samplers::~device_samplers() {
    for (std::size_t s = 0; s != samplers_.size(); ++s) {
        remove(static_cast<int32_t>(s));
    }
}

bool device_samplers::has(int32_t seq_id) const {
    const auto s = static_cast<std::size_t>(seq_id);
    return s < samplers_.size() && samplers_[s] != nullptr;
}

bool device_samplers::add(int32_t seq_id) {
    if (has(seq_id))  return true;
    if (unsupported_) return false;

    llama_sampler_ptr chain(
        llama_sampler_chain_init(llama_sampler_chain_default_params()));
    token_only state;
    llama_sampler_chain_add(chain.get(), llama_sampler_init_greedy());
    llama_sampler * const last = init_token_only(state);
    llama_sampler_chain_add(chain.get(), last);

    // llama.cpp also accepts a chain that can't run on the device, and then
    // samples on the CPU: `state` has what it found
    const bool set = llama_set_sampler(ctx_, seq_id, chain.get());
    last->ctx = nullptr;    // only the setup needs the state
    if (!set || !state.on_device || state.outputs != outputs_) {
        llama_set_sampler(ctx_, seq_id, nullptr);
        if (set && state.on_device) {
            throw std::invalid_argument(
                "sampling on the device needs a context with "
                "n_outputs_max_per_seq = " + std::to_string(outputs_));
        }
        unsupported_ = true;
        return false;
    }

    const auto s = static_cast<std::size_t>(seq_id);
    samplers_.resize(std::max(samplers_.size(), s + 1));
    samplers_[s] = std::move(chain);
    return true;
}

void device_samplers::remove(int32_t seq_id) {
    if (!has(seq_id)) return;
    llama_set_sampler(ctx_, seq_id, nullptr);
    samplers_[static_cast<std::size_t>(seq_id)].reset();
}
