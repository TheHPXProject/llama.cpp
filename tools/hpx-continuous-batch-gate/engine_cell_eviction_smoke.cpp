// engine_cell_eviction_smoke.cpp: eviction under the cell pressure of a
// unified KV cache, and the evicted session sent to the part sink first.
//
// One engine, a unified cache of P cells (n_ctx 512) shared by 4 sequences,
// a part_sink that keeps the parts (and refuses session sA's first one),
// and an evict_sink. Prompts of L = 2P/5 and L2 = 3P/5 tokens, budget 8:
//   1. sA, sB: both resident (about 2L cells). sC needs L + 8 more cells:
//      the engine evicts sA, the least recently used. The store lacks sA
//      (its part was refused), so the engine sends sA from 0 before the
//      eviction, and evict_sink gets sA only once that part is there.
//   2. A request of P tokens needs more cells than the cache has: refused.
//   3. sD and sE, L2 + 8 cells each, at once: sD evicts sB and sC, sE
//      waits until sD has finished, then evicts sD. Without the cell
//      accounting both would be admitted and llama_decode would fail.
// Asserts the counters (4 cell evictions, 1 part sent for an eviction,
// 1 refused request), the order of the evictions, the evicted part of sA
// (from 0, the session's tokens), and no KV left after teardown.

#include "common.h"
#include "llama.h"

#include "engine.h"
#include "hpx_runtime.h"
#include "session_parts.h"
#include "trace.h"
#include "types.h"

#include <hpx/hpx.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

void emit_fail(const std::string & reason) {
    std::fprintf(stdout, "HPX_CELL_EVICTION_SMOKE: FAIL: %s\n", reason.c_str());
    std::fflush(stdout);
}

submit_request build(int32_t rid, const std::vector<llama_token> & prompt,
                     const std::string & session) {
    submit_request req;
    req.request_id    = rid;
    req.prompt_tokens = prompt;
    req.decode_budget = 8;
    req.want_stream   = false;
    req.session_id    = session;
    return req;
}

}  // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (std::string(argv[i]) == "--model") model_path = argv[i + 1];
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "usage: %s --model <path>\n", argv[0]);
        return 2;
    }

    trace::init();
    if (!hpx_runtime::start_once(/*os_threads=*/2)) {
        emit_fail("hpx runtime start failed");
        return 1;
    }
    common_init();
    llama_backend_init();

    llama_model *   model = nullptr;
    llama_context * ctx   = nullptr;
    auto cleanup = [&](int rc) {
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
        llama_backend_free();
        hpx_runtime::stop();
        return rc;
    };
    auto fail = [&](const std::string & reason) {
        emit_fail(reason);
        return cleanup(1);
    };

    model = llama_model_load_from_file(model_path.c_str(), llama_model_default_params());
    if (model == nullptr) return fail("model load failed");
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 512;
    cp.n_batch         = 512;
    cp.n_seq_max       = 4;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    cp.kv_unified      = true;
    ctx = llama_init_from_model(model, cp);
    if (ctx == nullptr) return fail("context create failed");
    if (llama_n_ctx_seq(ctx) != llama_n_ctx(ctx)) return fail("the KV cache is not unified");
    const auto          pool  = static_cast<size_t>(llama_n_ctx(ctx));
    const llama_vocab * vocab = llama_model_get_vocab(model);

    // a prompt of exactly n tokens, different for each session
    auto prompt = [&](const std::string & topic, size_t n) {
        std::string text;
        std::vector<llama_token> t;
        while (t.size() < n) {
            text += " The " + topic + " is long and the " + topic + " is thin.";
            t = common_tokenize(vocab, text, /*add_special=*/true, /*parse_special=*/false);
        }
        t.resize(n);
        return t;
    };
    const size_t L  = pool * 2 / 5;
    const size_t L2 = pool * 3 / 5;

    std::mutex                lock;
    std::vector<session_part> parts;       // the parts the sink kept
    std::vector<std::string>  evicted;     // the sessions evict_sink got
    std::vector<bool>         evicted_ok;  // whether the store had them then
    bool                      refused_a = false;

    std::vector<waiting_request> empty;
    engine_options opts;
    opts.lib.ctx                    = ctx;
    opts.lib.vocab                  = vocab;
    opts.lib.n_vocab                = llama_vocab_n_tokens(vocab);
    opts.lib.batch_capacity         = 512;
    opts.lib.n_seq_max              = 4;
    opts.lib.initial_idle_slots     = 4;
    opts.lib.keep_alive             = true;
    opts.preload.waiting_queue      = &empty;
    opts.gate_test.cancel_after     = -1;
    opts.gate_test.max_decode_iters = 0;
    opts.lib.part_sink = [&](session_part part) {
        std::lock_guard<std::mutex> l(lock);
        if (part.header.session_id == "sA" && !refused_a) {
            refused_a = true;
            return hpx::make_exceptional_future<void>(
                std::runtime_error("the store refuses sA's first part"));
        }
        parts.push_back(std::move(part));
        return hpx::make_ready_future();
    };
    // the store has the whole session: a part from 0, and the parts after
    // it continue without a gap up to the session's last token
    auto store_has_from_0 = [&](const std::string & session) {
        uint32_t end = 0;
        for (const session_part & p : parts) {
            if (p.header.session_id == session && p.header.from <= end)
                end = std::max(end, p.header.to);
        }
        return end > 0;
    };
    opts.lib.evict_sink = [&](std::string session) {
        std::lock_guard<std::mutex> l(lock);
        evicted_ok.push_back(store_has_from_0(session));
        evicted.push_back(std::move(session));
    };

    try {
        engine e(std::move(opts));
        hpx::future<void> run = hpx::async([&] { e.run(); });
        auto ask = [&](int32_t rid, const std::vector<llama_token> & p, const std::string & s) {
            request_result r = e.submit_request(build(rid, p, s)).result.get();
            if (r.status != request_status::completed)
                throw std::runtime_error("request " + std::to_string(rid) + " did not complete");
            return r;
        };

        // 1. sA and sB resident, sC evicts sA
        const std::vector<llama_token> pa = prompt("rod", L);
        const request_result ra = ask(1, pa, "sA");
        ask(2, prompt("plate", L), "sB");
        ask(3, prompt("beam", L), "sC");

        // 2. more cells than the cache has
        bool refused = false;
        try {
            e.submit_request(build(4, prompt("wire", pool), "sR")).result.get();
        } catch (const std::exception &) {
            refused = true;
        }
        if (!refused) return fail("a request larger than the cache was not refused");

        // 3. sD and sE don't fit together
        auto fd = e.submit_request(build(5, prompt("shell", L2), "sD")).result;
        auto fe = e.submit_request(build(6, prompt("tube", L2), "sE")).result;
        const request_status sd = fd.get().status;
        const request_status se = fe.get().status;
        if (sd != request_status::completed || se != request_status::completed)
            return fail("sD or sE did not complete");

        e.request_shutdown();
        run.get();

        const engine_result & er = e.result();
        std::lock_guard<std::mutex> l(lock);
        std::string order;
        for (const std::string & s : evicted) order += s + " ";
        if (er.cell_evictions_count != 4 || evicted.size() != 4 ||
            order != "sA sB sC sD ")
            return fail("evictions: " + std::to_string(er.cell_evictions_count) + " counted, [" +
                        order + "] reported, expected 4 [sA sB sC sD]");
        if (std::find(evicted_ok.begin(), evicted_ok.end(), false) != evicted_ok.end())
            return fail("a session was reported evicted before the store had it");
        if (er.eviction_parts_count != 1)
            return fail(std::to_string(er.eviction_parts_count) +
                        " parts sent for evictions, expected 1 (sA)");
        if (er.requests_refused_cells_count != 1) return fail("the refusal was not counted");

        // sA's part: sent at its eviction, from 0, with the session's tokens
        const auto it = std::find_if(parts.begin(), parts.end(), [](const session_part & p) {
            return p.header.session_id == "sA";
        });
        if (it == parts.end() || it->header.from != 0 || it->header.to < L)
            return fail("the store has no part of sA from 0");
        std::vector<llama_token> expected = pa;
        expected.insert(expected.end(), ra.generated_tokens.begin(), ra.generated_tokens.end());
        expected.resize(it->header.to);
        if (session_part_tokens(*it) != expected) return fail("sA's part has other tokens");
        if (!er.residual_kv_ok) return fail("residual KV after teardown");

        std::fprintf(stdout,
                     "pool=%zu L=%zu L2=%zu cell_evictions=%d [%s] eviction_parts=%d refused=%d "
                     "sA part [%u,%u)\n",
                     pool, L, L2, er.cell_evictions_count, order.c_str(), er.eviction_parts_count,
                     er.requests_refused_cells_count, it->header.from, it->header.to);
        std::fprintf(stdout, "HPX_CELL_EVICTION_SMOKE: ALL_COMPLETED\n");
        std::fflush(stdout);
        return cleanup(0);
    } catch (const std::exception & ex) {
        return fail(std::string("exception: ") + ex.what());
    }
}
