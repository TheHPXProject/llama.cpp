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
//
// Both also run with guesses (engine_options::lib.max_guessed_tokens), some of
// which have to be right, and have to give the same tokens again. The guesses
// change the size of the batches, and with it the rounding of the logits: a
// request may go on with another token where that decides between two.
// With fillers for requests with fewer guesses than others
// (engine_options::lib.pad_guesses) the tokens have to be the same, too, and
// llama.cpp has to compute the batches in fewer passes.
// Requests with a grammar, a seed, a session or a prompt in several batches
// also run alone, to see that each of them got right guesses.

#include "common.h"
#include "ggml-backend.h"
#include "llama-cpp.h"
#include "llama.h"

#include "engine.h"
#include "hpx_runtime.h"
#include "trace.h"
#include "types.h"

#include <hpx/hpx.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int32_t n_sequences    = 3;
constexpr int32_t batch_capacity = 256;
constexpr int32_t max_guessed    = 7;

// Few tokens in a pass, so that prompts are split, or enough for all sequences
// with all guesses
constexpr uint32_t small_ubatch = 8;
constexpr uint32_t large_ubatch = n_sequences * (1 + max_guessed);

// llama.cpp's compute threads, and HPX's: with GGML_HPX the first run on the
// second and wait for each other
constexpr int32_t n_threads = 4;

// the request whose session gets a second step
constexpr size_t session_request = 6;

// a text whose next tokens can be guessed
constexpr const char * counting =
    "one two three four five six seven one two three four five six seven "
    "one two three four five six seven one two";

struct smoke_args {
    std::string model_path;
    std::string rpc;
    bool        on_device = false;
};

struct run_result {
    std::vector<std::vector<llama_token>> prompts;    // of each request
    std::vector<std::vector<llama_token>> tokens;
    std::vector<sampling_config>          sampling;
    int64_t device_sampled = 0;
    int64_t greedy_sampled = 0;    // by the engine or the device
    int64_t guessed        = 0;
    int64_t guessed_right  = 0;
    int64_t fillers        = 0;
    int32_t decode_calls   = 0;
};

// ggml's callback for each tensor before it is computed: counts the graphs,
// each of which has one tensor of this name
bool count_passes(ggml_tensor * t, bool ask, void * passes) {
    if (ask && std::strcmp(t->name, "result_norm") == 0) {
        ++*static_cast<int32_t *>(passes);
    }
    return !ask;    // no need to see the results
}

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
                               bool kv_unified,
                               uint32_t n_ubatch = small_ubatch,
                               int32_t * passes = nullptr) {
    llama_context_params params = llama_context_default_params();
    params.n_ctx                 = 2048;
    params.n_batch               = batch_capacity;
    params.n_ubatch              = n_ubatch;
    params.kv_unified            = kv_unified;
    params.n_seq_max             = n_sequences;
    params.n_outputs_max_per_seq = outputs_per_seq;
    params.n_threads             = n_threads;
    params.n_threads_batch       = n_threads;
    if (passes != nullptr) {
        params.cb_eval           = count_passes;
        params.cb_eval_user_data = passes;
    }
    llama_context_ptr ctx(llama_init_from_model(model, params));
    if (!ctx) throw std::runtime_error("context create failed");
    return ctx;
}

engine_options make_options(llama_context * ctx, bool sample_on_device,
                            int32_t guesses) {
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
    opts.lib.max_guessed_tokens = guesses;
    return opts;
}

std::vector<submit_request> make_requests(llama_context * ctx) {
    const std::vector<std::string> prompts = {
        "Once upon a time", "The capital of France is",
        "Write a word:",    "One, two, three,",
        "A short poem:",    "The largest planet is",
        "Water boils at",
        counting,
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
    requests.back().decode_budget = 40;
    return requests;
}

bool is_greedy(const sampling_config & s) {
    return s.mode == sampling_mode::greedy && s.grammar.empty();
}

void check(bool ok, const char * what) {
    if (!ok) throw std::runtime_error(what);
}

run_result run(llama_model * model, bool sample_on_device, bool kv_unified,
               int32_t guesses, uint32_t n_ubatch = small_ubatch,
               bool pad_guesses = false, int32_t * passes = nullptr) {
    const llama_context_ptr ctx = make_context(
        model, static_cast<uint32_t>(1 + guesses), kv_unified, n_ubatch,
        passes);
    engine_options opts = make_options(ctx.get(), sample_on_device, guesses);
    opts.lib.pad_guesses = pad_guesses;
    engine eng(std::move(opts));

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

    // All requests before the run, so that the runs with the same guesses
    // decode the same batches
    std::vector<submit_request> requests = make_requests(ctx.get());
    submit_request              second   = requests[session_request];
    std::vector<int32_t>        budgets;
    std::vector<submit_handle>  handles;
    for (submit_request & r : requests) {
        out.prompts.push_back(r.prompt_tokens);
        out.sampling.push_back(r.sampling);
        budgets.push_back(r.decode_budget);
        handles.push_back(eng.submit_request(std::move(r)));
    }
    hpx::future<void> running = hpx::async([&] { eng.run(); });
    std::exception_ptr failed;
    try {
        for (size_t i = 0; i < handles.size(); i++) {
            collect(handles[i], is_greedy(out.sampling[i]), budgets[i]);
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
        out.prompts.push_back(second.prompt_tokens);
        out.sampling.push_back(second.sampling);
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
    out.guessed        = eng.result().guessed_tokens;
    out.guessed_right  = eng.result().guessed_right_tokens;
    out.fillers        = eng.result().guess_fillers;
    out.decode_calls   = eng.result().decode_calls;
    return out;
}

// Whether slightly different logits after the text can lead to either token
bool almost_equal(llama_model * model, std::vector<llama_token> text,
                  const sampling_config & sampling, llama_token a,
                  llama_token b) {
    if (!sampling.grammar.empty()) return false;

    const llama_context_ptr ctx = make_context(model, 1, false);
    if (llama_decode(ctx.get(), llama_batch_get_one(
            text.data(), static_cast<int32_t>(text.size()))) != 0) {
        throw std::runtime_error("decode failed");
    }
    const float * const logits  = llama_get_logits_ith(ctx.get(), -1);
    const int32_t       n_vocab =
        llama_vocab_n_tokens(llama_model_get_vocab(model));
    const float         best    = *std::max_element(logits, logits + n_vocab);

    if (sampling.mode == sampling_mode::greedy) {
        const float below = best - std::min(logits[a], logits[b]);
        fprintf(stdout, "  tokens %d %d, logits up to %.4f below the best\n",
                a, b, below);
        return below < 0.2f;    // the best is about 10
    }

    // The seed gives a number from 0 to 1, and the token is the one where the
    // sum of the probabilities, in the order of the tokens, reaches it: with
    // slightly different ones that is a token close by.
    const auto weight = [best](double sum, float logit) {
        return sum + std::exp(static_cast<double>(logit - best));
    };
    const double all     = std::accumulate(logits, logits + n_vocab, 0., weight);
    const double between = std::accumulate(
        logits + std::min(a, b) + 1, logits + std::max(a, b), 0., weight);
    fprintf(stdout, "  tokens %d %d, probabilities %.4f %.4f, between them %.4f\n",
            a, b, weight(0., logits[a]) / all, weight(0., logits[b]) / all,
            between / all);
    return between / all < 0.02;
}

// Whether a run with guesses gave the tokens of the one without
bool same_tokens(llama_model * model, const run_result & plain,
                 const run_result & guessed) {
    for (size_t i = 0; i < plain.tokens.size(); i++) {
        const std::vector<llama_token> & a = plain.tokens[i];
        const std::vector<llama_token> & b = guessed.tokens[i];
        const auto [x, y] = std::mismatch(a.begin(), a.end(), b.begin(), b.end());
        if (x == a.end() && y == b.end()) continue;

        fprintf(stdout, "request %zu differs from token %zu on\n", i,
                static_cast<size_t>(x - a.begin()));
        if (x == a.end() || y == b.end()) return false;

        std::vector<llama_token> text = plain.prompts[i];
        text.insert(text.end(), a.begin(), x);
        if (plain.prompts[i] != guessed.prompts[i] ||
            !almost_equal(model, std::move(text), plain.sampling[i], *x, *y)) {
            return false;
        }
    }
    return true;
}

// Runs one request, and, if it has a session, a second step that goes on with
// its reply
run_result run_single(llama_model * model, submit_request request,
                         int32_t prefill_rows, int32_t guesses) {
    const llama_context_ptr ctx = make_context(
        model, static_cast<uint32_t>(1 + guesses), false);
    engine_options opts = make_options(ctx.get(), false, guesses);
    opts.lib.prefill_budget_rows = prefill_rows;
    engine eng(std::move(opts));

    request.prompt_tokens = common_tokenize(ctx.get(), counting,
        /*add_special=*/true, /*parse_special=*/true);
    request.decode_budget = 24;
    submit_request second = request;

    run_result out;
    const auto ask = [&](submit_request r) {
        out.prompts.push_back(r.prompt_tokens);
        out.sampling.push_back(r.sampling);
        out.tokens.push_back(eng.submit_request(std::move(r))
                                 .result.get().generated_tokens);
    };
    hpx::future<void> running = hpx::async([&] { eng.run(); });
    ask(std::move(request));
    if (!second.session_id.empty()) {
        second.request_id = 1;
        second.prompt_tokens.insert(second.prompt_tokens.end(),
            out.tokens[0].begin(), out.tokens[0].end());
        ask(std::move(second));
    }
    eng.request_shutdown();
    running.get();
    if (!eng.result().error.empty()) {
        throw std::runtime_error(eng.result().error);
    }
    out.guessed       = eng.result().guessed_tokens;
    out.guessed_right = eng.result().guessed_right_tokens;
    return out;
}

void check_single_requests(llama_model * model) {
    submit_request grammar, seed, session;
    grammar.sampling.grammar = "root ::= [a-z ]+";
    seed.sampling.mode       = sampling_mode::stochastic;
    seed.sampling.seed       = 42;
    session.session_id       = "session";

    struct single_case {
        const char *   name;
        submit_request request;
        int32_t        prefill_rows;
    };
    int64_t wrong = 0;
    for (const single_case & c : std::vector<single_case>{
             {"grammar", grammar, 0}, {"seed", seed, 0},
             {"session", session, 0}, {"prompt in parts", {}, 5}}) {
        const run_result plain =
            run_single(model, c.request, c.prefill_rows, 0);
        const run_result r =
            run_single(model, c.request, c.prefill_rows, max_guessed);
        fprintf(stdout, "%s: tokens=%zu guessed=%lld guessed_right=%lld\n",
                c.name, r.tokens[0].size(), static_cast<long long>(r.guessed),
                static_cast<long long>(r.guessed_right));
        check(!r.tokens[0].empty() && same_tokens(model, plain, r),
              "a request alone: the tokens differ");
        check(r.guessed_right > 0, "a request alone: no right guesses");
        wrong += r.guessed - r.guessed_right;
    }
    check(wrong > 0, "no wrong guesses");
}

// Fillers for requests with fewer guesses than others: the same tokens in
// fewer passes. None with a unified cache.
void check_fillers(llama_model * model, bool on_device) {
    int32_t plain_passes  = 0;
    int32_t padded_passes = 0;
    const run_result plain = run(model, on_device, false, max_guessed,
                                 large_ubatch, false, &plain_passes);
    const run_result padded = run(model, on_device, false, max_guessed,
                                  large_ubatch, true, &padded_passes);
    fprintf(stdout, "fillers, on_device=%d: %lld, guessed=%lld "
                    "guessed_right=%lld decode_calls=%d passes=%d (without: "
                    "guessed=%lld guessed_right=%lld decode_calls=%d "
                    "passes=%d)\n",
            on_device ? 1 : 0, static_cast<long long>(padded.fillers),
            static_cast<long long>(padded.guessed),
            static_cast<long long>(padded.guessed_right), padded.decode_calls,
            padded_passes, static_cast<long long>(plain.guessed),
            static_cast<long long>(plain.guessed_right), plain.decode_calls,
            plain_passes);
    check(plain.fillers == 0, "fillers without pad_guesses");
    check(padded.fillers > 0, "no fillers");
    check(same_tokens(model, plain, padded), "the tokens differ with fillers");
    if (padded.tokens == plain.tokens) {
        check(padded_passes < plain_passes, "the fillers saved no passes");
    } else {
        fprintf(stdout, "passes not compared: a request went on with another "
                        "token, and so with other steps\n");
    }

    check(run(model, on_device, true, max_guessed, large_ubatch, true)
                  .fillers == 0,
          "fillers with a unified cache");
}

// A context with more outputs for each sequence is refused, if there is a
// device to sample on
bool refuses_more_outputs(llama_model * model) {
    const llama_context_ptr ctx = make_context(model, 2, false);
    try {
        engine eng(make_options(ctx.get(), true, 0));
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
        const run_result plain = run(model.get(), false, kv_unified, 0);
        check(plain.device_sampled == 0,
              "tokens from the device without sample_on_device");
        check(plain.guessed == 0, "guesses without max_guessed_tokens");

        for (const bool on_device : {false, true}) {
            for (const int32_t guesses : {0, max_guessed}) {
                if (!on_device && guesses == 0) continue;    // `plain`
                const run_result r =
                    run(model.get(), on_device, kv_unified, guesses);
                fprintf(stdout,
                        "kv_unified=%d on_device=%d max_guessed=%d requests=%zu "
                        "greedy_tokens=%lld device_sampled=%lld guessed=%lld "
                        "guessed_right=%lld decode_calls=%d (%d without)\n",
                        kv_unified ? 1 : 0, on_device ? 1 : 0, guesses,
                        r.tokens.size(),
                        static_cast<long long>(r.greedy_sampled),
                        static_cast<long long>(r.device_sampled),
                        static_cast<long long>(r.guessed),
                        static_cast<long long>(r.guessed_right),
                        r.decode_calls, plain.decode_calls);

                check(guesses == 0 ? r.tokens == plain.tokens
                                   : same_tokens(model.get(), plain, r),
                      "the tokens differ");
                check(r.device_sampled ==
                          (args.on_device && on_device ? r.greedy_sampled : 0),
                      "not the expected number of tokens from the device");
                check(guesses == 0
                          ? r.guessed == 0
                          : r.guessed_right > 0 &&
                                r.decode_calls < plain.decode_calls,
                      "the guesses saved no steps");
            }
        }
    }
    for (const bool on_device : {false, true}) {
        check_fillers(model.get(), on_device);
    }
    check_single_requests(model.get());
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
