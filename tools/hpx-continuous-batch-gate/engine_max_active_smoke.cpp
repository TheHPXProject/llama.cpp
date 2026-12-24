// engine_max_active_smoke.cpp: guard for lib.max_active, more sequences
// than decode together.
//
// Shape (single engine, n_seq_max=3, initial_idle_slots=3, max_active=1,
// keep_alive, greedy, prompt "Hello, my name is" budget 8):
//   rA (sA), rB (sB), rC (sC) submitted at once: they run one after the
//   other (each admitted only after the previous one ended), each on its
//   own sequence, and stay resident.
//   rA2 (sA, rA's prompt and reply): an exact continuation of sA's kept KV,
//   although sB and sC ran after it.
//
//   rD (sD, budget 64, evicts a resident session) cancelled after its
//   first token while rE (sE) waits for max_active: rE is admitted into
//   rD's freed slot in a following iteration.
//
// Asserts: rA, rB, rC completed with the same hash; their admissions don't
// overlap; rA2 admitted by session_reuse; rD cancelled, rE completed with
// rA's hash after rD ended; one eviction (rD's); one session reuse;
// teardown clears the resident KV (residual_kv_ok).

#include "common.h"
#include "llama.h"

#include "engine.h"
#include "hpx_runtime.h"
#include "trace.h"
#include "types.h"

#include <hpx/hpx.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace {

struct smoke_args { std::string model_path; };

void print_usage(const char * argv0) {
    fprintf(stderr,
        "usage: %s --model <path>\n"
        "  max_active guard for the llama-hpx-engine library.\n",
        argv0);
}

bool parse_args(int argc, char ** argv, smoke_args & out) {
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--model") {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: --model requires a value\n");
                return false;
            }
            out.model_path = argv[++i];
        } else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return false;
        } else {
            fprintf(stderr, "error: unknown arg '%s'\n", a.c_str());
            return false;
        }
    }
    if (out.model_path.empty()) {
        fprintf(stderr, "error: --model is required\n");
        return false;
    }
    return true;
}

void emit_fail(const std::string & reason) {
    fprintf(stdout, "HPX_MAX_ACTIVE_SMOKE: FAIL: %s\n", reason.c_str());
    fflush(stdout);
}

submit_request build(int32_t rid, const std::vector<llama_token> & prompt,
                     const std::string & session_id) {
    submit_request req;
    req.request_id    = rid;
    req.prompt_tokens = prompt;
    req.decode_budget = 8;
    req.want_stream   = false;
    req.session_id    = session_id;
    return req;
}

}  // namespace

int main(int argc, char ** argv) {
    smoke_args args;
    if (!parse_args(argc, argv, args)) return 2;

    trace::init();
    if (!hpx_runtime::start_once(/*os_threads=*/1)) {
        emit_fail("hpx runtime start failed");
        return 1;
    }
    common_init();
    llama_backend_init();

    llama_model *   model = nullptr;
    llama_context * ctx   = nullptr;
    auto cleanup_and_stop = [&](int rc) -> int {
        if (ctx)   llama_free(ctx);
        if (model) llama_model_free(model);
        llama_backend_free();
        hpx_runtime::stop();
        return rc;
    };
    auto fail_and_cleanup = [&](const std::string & reason) -> int {
        emit_fail(reason);
        return cleanup_and_stop(1);
    };

    llama_model_params model_params = llama_model_default_params();
    model = llama_model_load_from_file(args.model_path.c_str(), model_params);
    if (model == nullptr) return fail_and_cleanup("model load failed");

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx           = 3072;
    ctx_params.n_batch         = 64;
    ctx_params.n_seq_max       = 3;
    ctx_params.n_threads       = 2;
    ctx_params.n_threads_batch = 2;
    ctx = llama_init_from_model(model, ctx_params);
    if (ctx == nullptr) return fail_and_cleanup("context create failed");

    const llama_vocab * vocab   = llama_model_get_vocab(model);
    const int32_t       n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> p0 = common_tokenize(
        ctx, "Hello, my name is", /*add_special=*/true,
        /*parse_special=*/true);
    if (p0.empty()) return fail_and_cleanup("tokenization produced 0 tokens");

    const int32_t batch_capacity = 64;

    std::vector<waiting_request> empty_waiting;
    engine_options opts;
    opts.lib.ctx                  = ctx;
    opts.lib.vocab                = vocab;
    opts.lib.n_vocab              = n_vocab;
    opts.lib.batch_capacity       = batch_capacity;
    opts.lib.n_seq_max            = 3;
    opts.lib.initial_idle_slots   = 3;
    opts.lib.max_active           = 1;
    opts.lib.keep_alive           = true;
    opts.preload.prompt_tokens    = nullptr;
    opts.preload.budgets          = {};
    opts.preload.waiting_queue    = &empty_waiting;
    opts.preload.reuse_completed  = false;
    opts.preload.stream_all       = false;
    opts.gate_test.cancel_after     = -1;
    opts.gate_test.max_decode_iters = 0;

    try {
        engine eng(std::move(opts));
        hpx::future<void> engine_fut = hpx::async([&] { eng.run(); });

        // Three sessions at once: with max_active == 1 they run one after
        // the other, each on its own sequence, and all three stay resident.
        submit_handle hA = eng.submit_request(build(1, p0, "sA"));
        submit_handle hB = eng.submit_request(build(2, p0, "sB"));
        submit_handle hC = eng.submit_request(build(3, p0, "sC"));
        request_result rA = hA.result.get();
        request_result rB = hB.result.get();
        request_result rC = hC.result.get();

        // sA's next step continues its kept KV exactly, although sB and sC
        // ran after it.
        std::vector<llama_token> p1 = p0;
        p1.insert(p1.end(), rA.generated_tokens.begin(),
                  rA.generated_tokens.end());
        submit_handle hA2 = eng.submit_request(build(4, p1, "sA"));
        request_result rA2 = hA2.result.get();

        // The last active request cancelled while another waits: rD
        // (sD) evicts a resident session and decodes, rE (sE) waits for
        // max_active. rD's slot, freed by the cancellation, must go to
        // rE in the next iteration, not leave rE waiting.
        submit_request reqD = build(5, p0, "sD");
        reqD.decode_budget = 64;
        reqD.want_stream   = true;
        submit_handle hD = eng.submit_request(std::move(reqD));
        submit_handle hE = eng.submit_request(build(6, p0, "sE"));
        if (!hD.stream.has_value()) {
            eng.request_shutdown();
            engine_fut.get();
            return fail_and_cleanup("rD has no stream");
        }
        if (hD.stream->get().get().kind != stream_event_kind::token) {
            eng.request_shutdown();
            engine_fut.get();
            return fail_and_cleanup("rD's stream closed before a token");
        }
        eng.cancel_request(5);
        request_result rD = hD.result.get();
        if (hE.result.wait_for(std::chrono::seconds(120))
            != hpx::future_status::ready) {
            // the engine parked with rE waiting; shutdown drains it
            eng.request_shutdown();
            engine_fut.get();
            return fail_and_cleanup(
                "rE not admitted after the last active request was "
                "cancelled");
        }
        request_result rE = hE.result.get();

        eng.request_shutdown();
        engine_fut.get();

        std::vector<const request_result *> rs = {&rA, &rB, &rC};
        const char * lbl[3] = {"rA_sA", "rB_sB", "rC_sC"};
        for (int i = 0; i < 3; i++) {
            if (rs[i]->status != request_status::completed) {
                return fail_and_cleanup(
                    std::string(lbl[i]) + " status != completed");
            }
            // the same prompt and greedy sampling: the same tokens
            if (rs[i]->hash != rA.hash) {
                return fail_and_cleanup(
                    std::string(lbl[i]) + " hash differs from rA");
            }
        }
        // one at a time: each admitted only after the one before it ended
        std::sort(rs.begin(), rs.end(),
            [](const request_result * a, const request_result * b) {
                return a->admitted_at_iter < b->admitted_at_iter;
            });
        for (size_t i = 1; i < rs.size(); i++) {
            if (rs[i]->admitted_at_iter <= rs[i - 1]->done_iter) {
                char buf[200];
                std::snprintf(buf, sizeof(buf),
                    "request %d admitted at iter %d before request %d "
                    "ended at iter %d (max_active=1)",
                    rs[i]->request_id, rs[i]->admitted_at_iter,
                    rs[i - 1]->request_id, rs[i - 1]->done_iter);
                return fail_and_cleanup(buf);
            }
        }
        if (rA2.status != request_status::completed)
            return fail_and_cleanup("rA2_sA status != completed");
        if (rA2.admission_src != admission_source::session_reuse)
            return fail_and_cleanup(
                std::string("rA2_sA admitted by ")
                + admission_source_name(rA2.admission_src)
                + " (expected session_reuse)");

        if (rD.status != request_status::cancelled)
            return fail_and_cleanup("rD_sD status != cancelled");
        if (rE.status != request_status::completed)
            return fail_and_cleanup("rE_sE status != completed");
        if (rE.hash != rA.hash)
            return fail_and_cleanup("rE_sE hash differs from rA");
        if (rE.admitted_at_iter <= rD.done_iter)
            return fail_and_cleanup("rE admitted before rD ended");

        const engine_result & er = eng.result();
        if (er.decode_failures != 0)
            return fail_and_cleanup("decode_failures != 0");
        // one: rD's; rA, rB, rC and rA2 found their own sequences, rE
        // rD's freed one
        if (er.resident_slots_evicted_count != 1) {
            char buf[160];
            std::snprintf(buf, sizeof(buf),
                "resident_slots_evicted_count=%d (expected 1)",
                er.resident_slots_evicted_count);
            return fail_and_cleanup(buf);
        }
        if (er.session_reuse_admitted_count != 1) {
            char buf[160];
            std::snprintf(buf, sizeof(buf),
                "session_reuse_admitted_count=%d (expected 1)",
                er.session_reuse_admitted_count);
            return fail_and_cleanup(buf);
        }
        if (!er.residual_kv_ok) {
            return fail_and_cleanup(
                std::string("residual_kv_ok != true: ")
                + er.residual_kv_error);
        }

        fprintf(stdout,
            "admitted/done iters: %d/%d %d/%d %d/%d; rA2 %s; "
            "rD cancelled %d/%d, rE %s %d/%d\n",
            rs[0]->admitted_at_iter, rs[0]->done_iter,
            rs[1]->admitted_at_iter, rs[1]->done_iter,
            rs[2]->admitted_at_iter, rs[2]->done_iter,
            admission_source_name(rA2.admission_src),
            rD.admitted_at_iter, rD.done_iter,
            admission_source_name(rE.admission_src),
            rE.admitted_at_iter, rE.done_iter);
        fprintf(stdout, "HPX_MAX_ACTIVE_SMOKE: ALL_COMPLETED\n");
        fflush(stdout);
        return cleanup_and_stop(0);
    } catch (const std::exception & e) {
        return fail_and_cleanup(std::string("exception: ") + e.what());
    } catch (...) {
        return fail_and_cleanup("unknown exception");
    }
}
