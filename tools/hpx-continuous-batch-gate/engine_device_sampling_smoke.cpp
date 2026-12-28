// engine_device_sampling_smoke.cpp: greedy sampling on the device
// (engine_options::lib.sample_on_device).
//
// Runs the same requests with the engine picking the tokens and with the
// device picking them: greedy ones, one with a grammar and one that samples
// with a seed, on fewer sequences than requests, so that the sequences change
// between the kinds. A second step of a session follows. All of it once with a
// stream of the KV cache for each sequence and once with a unified cache, and
// with so few tokens in a ubatch that the prompts are split. The tokens have to
// be the same, and only those of the greedy requests may come from the device.
// The output layer of a model without a device is on the CPU: then the engine
// picks all tokens.

#include "common.h"
#include "ggml-backend.h"
#include "llama-cpp.h"
#include "llama.h"

#include "engine.h"
#include "hpx_runtime.h"
#include "trace.h"
#include "types.h"

#include <hpx/hpx.hpp>

#include <cstdint>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int32_t n_sequences    = 3;
constexpr int32_t batch_capacity = 256;

// llama.cpp's compute threads, and HPX's: with GGML_HPX the first run on the
// second and wait for each other
constexpr int32_t n_threads = 4;

// the request whose session gets a second step
constexpr size_t session_request = 6;

struct smoke_args {
    std::string model_path;
    std::string rpc;
    bool        on_device = false;
};

struct run_result {
    std::vector<std::vector<llama_token>> tokens;    // of each request
    int64_t device_sampled = 0;
    int64_t greedy_sampled = 0;    // by the engine or the device
};

bool parse_args(int argc, char ** argv, smoke_args & out) {
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) {
            out.model_path = argv[++i];
        } else if (a == "--rpc" && i + 1 < argc) {
            out.rpc = argv[++i];
        } else if (a == "--on-device") {
            out.on_device = true;
        } else {
            return false;
        }
    }
    return !out.model_path.empty();
}

void add_rpc_devices(const std::string & endpoint) {
    ggml_backend_reg_t const rpc = ggml_backend_reg_by_name("RPC");
    using add_server_t = ggml_backend_reg_t (*)(const char *);
    const auto add_server = rpc == nullptr ? nullptr :
        reinterpret_cast<add_server_t>(ggml_backend_reg_get_proc_address(
            rpc, "ggml_backend_rpc_add_server"));
    if (add_server == nullptr) {
        throw std::runtime_error("llama.cpp was built without GGML_RPC");
    }
    ggml_backend_register(add_server(endpoint.c_str()));
}

llama_context_ptr make_context(llama_model * model, uint32_t outputs_per_seq,
                               bool kv_unified) {
    llama_context_params params = llama_context_default_params();
    params.n_ctx                 = 2048;
    params.n_batch               = batch_capacity;
    params.n_ubatch              = 8;
    params.kv_unified            = kv_unified;
    params.n_seq_max             = n_sequences;
    params.n_outputs_max_per_seq = outputs_per_seq;
    params.n_threads             = n_threads;
    params.n_threads_batch       = n_threads;
    llama_context_ptr ctx(llama_init_from_model(model, params));
    if (!ctx) throw std::runtime_error("context create failed");
    return ctx;
}

engine_options make_options(llama_context * ctx, bool sample_on_device) {
    const llama_vocab * const vocab =
        llama_model_get_vocab(llama_get_model(ctx));
    engine_options opts;
    opts.lib.ctx                = ctx;
    opts.lib.vocab              = vocab;
    opts.lib.n_vocab            = llama_vocab_n_tokens(vocab);
    opts.lib.batch_capacity     = batch_capacity;
    opts.lib.n_seq_max          = n_sequences;
    opts.lib.initial_idle_slots = n_sequences;
    opts.lib.keep_alive         = true;
    opts.lib.sample_on_device   = sample_on_device;
    return opts;
}

std::vector<submit_request> make_requests(llama_context * ctx) {
    const std::vector<std::string> prompts = {
        "Once upon a time", "The capital of France is",
        "Write a word:",    "One, two, three,",
        "A short poem:",    "The largest planet is",
        "Water boils at",
    };
    std::vector<submit_request> requests(prompts.size());
    for (size_t i = 0; i < prompts.size(); i++) {
        submit_request & r = requests[i];
        r.request_id    = static_cast<int32_t>(i);
        r.prompt_tokens = common_tokenize(ctx, prompts[i],
            /*add_special=*/true, /*parse_special=*/true);
        r.decode_budget = 8 + static_cast<int32_t>(i);
    }
    requests[2].sampling.grammar = "root ::= [a-z]+";
    requests[4].sampling.mode    = sampling_mode::stochastic;
    requests[4].sampling.seed    = 42;
    requests[session_request].session_id = "session";
    return requests;
}

bool is_greedy(const submit_request & r) {
    return r.sampling.mode == sampling_mode::greedy &&
        r.sampling.grammar.empty();
}

void check(bool ok, const char * what) {
    if (!ok) throw std::runtime_error(what);
}

run_result run(llama_model * model, bool sample_on_device, bool kv_unified) {
    const llama_context_ptr ctx = make_context(model, 1, kv_unified);
    engine eng(make_options(ctx.get(), sample_on_device));

    run_result out;
    const auto collect = [&out](submit_handle & h, bool greedy,
                                int32_t budget) {
        request_result r = h.result.get();
        if (r.status != request_status::completed) {
            throw std::runtime_error("a request didn't complete");
        }
        if (greedy) {
            // a request that ends before its budget also sampled the token
            // that ends it
            out.greedy_sampled += r.n_decoded + (r.n_decoded < budget ? 1 : 0);
        }
        out.tokens.push_back(std::move(r.generated_tokens));
    };

    // All requests before the run, so that both runs decode the same batches
    std::vector<submit_request> requests = make_requests(ctx.get());
    submit_request              second   = requests[session_request];
    std::vector<bool>           greedy;
    std::vector<int32_t>        budgets;
    std::vector<submit_handle>  handles;
    for (submit_request & r : requests) {
        greedy.push_back(is_greedy(r));
        budgets.push_back(r.decode_budget);
        handles.push_back(eng.submit_request(std::move(r)));
    }
    hpx::future<void> running = hpx::async([&] { eng.run(); });
    std::exception_ptr failed;
    try {
        for (size_t i = 0; i < handles.size(); i++) {
            collect(handles[i], greedy[i], budgets[i]);
        }

        // the second step continues the reply of the first
        const std::vector<llama_token> & reply = out.tokens[session_request];
        const std::vector<llama_token>   more  = common_tokenize(
            ctx.get(), " And", /*add_special=*/false, /*parse_special=*/true);
        second.request_id = static_cast<int32_t>(handles.size());
        second.prompt_tokens.insert(
            second.prompt_tokens.end(), reply.begin(), reply.end());
        second.prompt_tokens.insert(
            second.prompt_tokens.end(), more.begin(), more.end());
        const int32_t budget = second.decode_budget;
        submit_handle h      = eng.submit_request(std::move(second));
        collect(h, true, budget);
    } catch (...) {
        failed = std::current_exception();
    }
    eng.request_shutdown();
    running.get();
    if (!eng.result().error.empty()) {
        throw std::runtime_error(eng.result().error);
    }
    if (failed) std::rethrow_exception(failed);
    check(eng.result().session_reuse_admitted_count == 1,
          "the second step didn't use the session's cache");
    out.device_sampled = eng.result().device_sampled_tokens;
    return out;
}

// A context with more outputs for each sequence is refused, if there is a
// device to sample on
bool refuses_more_outputs(llama_model * model) {
    const llama_context_ptr ctx = make_context(model, 2, false);
    try {
        engine eng(make_options(ctx.get(), true));
    } catch (const std::invalid_argument &) {
        return true;
    }
    return false;
}

void smoke(const smoke_args & args) {
    if (!args.rpc.empty()) add_rpc_devices(args.rpc);

    const llama_model_ptr model(llama_model_load_from_file(
        args.model_path.c_str(), llama_model_default_params()));
    if (!model) throw std::runtime_error("model load failed");

    for (const bool kv_unified : {false, true}) {
        const run_result engine_run = run(model.get(), false, kv_unified);
        const run_result device_run = run(model.get(), true, kv_unified);
        fprintf(stdout,
                "kv_unified=%d requests=%zu greedy_tokens=%lld "
                "device_sampled=%lld\n",
                kv_unified ? 1 : 0, device_run.tokens.size(),
                static_cast<long long>(device_run.greedy_sampled),
                static_cast<long long>(device_run.device_sampled));

        check(engine_run.tokens == device_run.tokens, "the tokens differ");
        check(engine_run.device_sampled == 0,
              "tokens from the device without sample_on_device");
        check(device_run.device_sampled ==
                  (args.on_device ? device_run.greedy_sampled : 0),
              "not the expected number of tokens from the device");
    }
    check(refuses_more_outputs(model.get()) == args.on_device,
          "a context with two outputs per sequence: not as expected");
}

}  // namespace

int main(int argc, char ** argv) {
    smoke_args args;
    if (!parse_args(argc, argv, args)) {
        fprintf(stderr,
            "usage: %s --model <path> [--rpc HOST:PORT] [--on-device]\n",
            argv[0]);
        return 2;
    }

    trace::init();
    hpx_runtime::runtime_config config;
    config.ignore_batch_env = true;    // the server may run on the same node
    if (!hpx_runtime::start_once(n_threads, config)) {
        fprintf(stdout, "HPX_ENGINE_DEVICE_SAMPLING_SMOKE: FAIL: "
                        "hpx runtime start failed\n");
        return 1;
    }
    common_init();
    llama_backend_init();

    int rc = 0;
    try {
        smoke(args);
        fprintf(stdout, "HPX_ENGINE_DEVICE_SAMPLING_SMOKE: PASS\n");
    } catch (const std::exception & e) {
        fprintf(stdout, "HPX_ENGINE_DEVICE_SAMPLING_SMOKE: FAIL: %s\n",
                e.what());
        rc = 1;
    }
    fflush(stdout);
    llama_backend_free();
    hpx_runtime::stop();
    return rc;
}
