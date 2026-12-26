// engine_cell_eviction_smoke.cpp: eviction under the cell pressure of a
// unified KV cache, and the evicted session sent to the part sink first.
//
// One engine, a unified cache of P cells (n_ctx 512) shared by 4 sequences,
// a part_sink that keeps the parts (and refuses session sA's first one),
// and an evict_sink. Prompts of L = 2P/5 and L2 = 3P/5 + 16 tokens, budget
// 8; L + L2 > P even if no generated token stays in the cache:
//   1. sA, sB: both resident (about 2L cells). sC needs L + 8 more cells:
//      the engine evicts sA, the least recently used. The store lacks sA
//      (its part was refused), so the engine sends sA from 0 before the
//      eviction, and evict_sink gets sA only once that part is there.
//   2. A request of P tokens needs more cells than the cache has: refused.
//   3. sD and sE, L2 + 8 cells each, at once: sD evicts sB and sC, sE
//      waits until sD has finished, then evicts sD. Without the cell
//      accounting both would be admitted and llama_decode would fail.
//   4. sA imported again from its parts in the store: sE holds L2 + 8
//      cells, so the import has to evict sE (to the store) before it can
//      write sA's cells.
//   5. A damaged snapshot of 3P/5 tokens: the import evicts sA for room,
//      llama.cpp rejects the snapshot, and sA is back in place, neither
//      reported nor changed.
//   6. sA and sF resident, the damaged snapshot again, and the second
//      save_resident fails (gate_test.fail_resident_save; the saves of
//      sE in 4 and of sA in 5 and 6 come first): the import fails after
//      evicting sA, and sA and sF are both in place, unchanged.
// Asserts the counters (5 cell evictions, those undone in 5 and 6 taken back, 1 part sent for an eviction,
// 1 refused request), the evicted sessions (each report runs on its own
// task, so their order isn't fixed), that the store held each evicted
// session up to its last token when it was reported, the part of sA (from
// 0, the session's tokens), and no KV left after teardown.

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
#include <iterator>
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <optional>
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
    // The engine and its run task, stopped and joined on every exit,
    // before the context goes.
    std::optional<engine> e;
    hpx::future<void>     run;
    auto stop_engine = [&]() {
        if (run.valid()) {
            e->request_shutdown();
            try {
                run.get();
            } catch (...) {
                // the failure is reported already
            }
        }
        e.reset();
    };
    auto fail = [&](const std::string & reason) {
        emit_fail(reason);
        stop_engine();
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
    const size_t L2 = pool * 3 / 5 + 16;

    std::mutex                lock;
    std::vector<session_part> parts;       // the parts the sink kept
    std::vector<std::string>  evicted;      // the sessions evict_sink got
    std::map<std::string, uint32_t> evicted_end;  // the store's end then
    bool                      all_stored = true;  // evict_sink's `stored`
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
    opts.gate_test.fail_resident_save = 3;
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
    // where the store's parts of a session from 0 end, without a gap
    auto store_end = [&](const std::string & session) {
        uint32_t end = 0;
        for (const session_part & p : parts) {
            if (p.header.session_id == session && p.header.from <= end)
                end = std::max(end, p.header.to);
        }
        return end;
    };
    opts.lib.evict_sink = [&](std::string session, bool stored) {
        std::lock_guard<std::mutex> l(lock);
        all_stored = all_stored && stored;
        evicted_end[session] = store_end(session);
        evicted.push_back(std::move(session));
    };

    try {
        e.emplace(std::move(opts));
        run = hpx::async([&] { e->run(); });
        // the end of each session's cache after its request
        std::map<std::string, uint32_t> session_end;
        auto ended = [&](const std::string & s, const request_result & r) {
            if (r.status != request_status::completed)
                throw std::runtime_error("the request of " + s + " did not complete");
            session_end[s] = static_cast<uint32_t>(r.pos_max_at_clear + 1);
            return r;
        };
        auto ask = [&](int32_t rid, const std::vector<llama_token> & p, const std::string & s) {
            return ended(s, e->submit_request(build(rid, p, s)).result.get());
        };

        // 1. sA and sB resident, sC evicts sA
        const std::vector<llama_token> pa = prompt("rod", L);
        const request_result ra = ask(1, pa, "sA");
        ask(2, prompt("plate", L), "sB");
        ask(3, prompt("beam", L), "sC");

        // 2. more cells than the cache has
        bool refused = false;
        try {
            e->submit_request(build(4, prompt("wire", pool), "sR")).result.get();
        } catch (const std::exception &) {
            refused = true;
        }
        if (!refused) return fail("a request larger than the cache was not refused");

        // 3. sD and sE don't fit together
        auto fd = e->submit_request(build(5, prompt("shell", L2), "sD")).result;
        auto fe = e->submit_request(build(6, prompt("tube", L2), "sE")).result;
        ended("sD", fd.get());
        ended("sE", fe.get());

        // 4. an import into a full cache evicts first
        std::vector<session_part> sa_parts;
        {
            std::lock_guard<std::mutex> l(lock);
            std::copy_if(parts.begin(), parts.end(), std::back_inserter(sa_parts),
                         [](const session_part & p) { return p.header.session_id == "sA"; });
        }
        e->import_parts("sA", std::move(sa_parts)).get();
        const uint32_t sa_end = session_end["sA"];
        const session_part sa_before = e->export_range("sA", 0, sa_end).get();

        // 5. a failed import puts back what it evicted
        session_snapshot bad;
        bad.session_id = "sX";
        bad.tokens     = prompt("rope", pool * 3 / 5);
        bad.kv.assign(64, 0xff);
        bool rejected = false;
        try {
            e->import_session(std::move(bad)).get();
        } catch (const std::exception &) {
            rejected = true;
        }
        if (!rejected) return fail("a damaged snapshot was imported");
        const session_part sa_after = e->export_range("sA", 0, sa_end).get();
        if (session_part_tokens(sa_after) != session_part_tokens(sa_before) ||
            sa_after.payload != sa_before.payload)
            return fail("sA was not put back as it was after the failed import");

        // 6. a failure while making room puts back what was evicted so far
        ask(7, prompt("cord", L), "sF");
        const uint32_t sf_end = session_end["sF"];
        const session_part sf_before = e->export_range("sF", 0, sf_end).get();
        session_snapshot bad2;
        bad2.session_id = "sY";
        bad2.tokens     = prompt("rope", pool * 3 / 5);
        bad2.kv.assign(64, 0xff);
        bool failed_save = false;
        try {
            e->import_session(std::move(bad2)).get();
        } catch (const std::exception & ex) {
            failed_save = std::string(ex.what()).find("save_resident") != std::string::npos;
        }
        if (!failed_save) return fail("the import did not fail in save_resident");
        const session_part sa_6 = e->export_range("sA", 0, sa_end).get();
        const session_part sf_6 = e->export_range("sF", 0, sf_end).get();
        if (sa_6.payload != sa_before.payload || sf_6.payload != sf_before.payload)
            return fail("sA or sF was not put back after the failure while making room");

        e->request_shutdown();
        run.get();

        const engine_result & er = e->result();
        std::lock_guard<std::mutex> l(lock);
        std::vector<std::string> sorted = evicted;
        std::sort(sorted.begin(), sorted.end());
        std::string names;
        for (const std::string & s : sorted) names += s + " ";
        if (er.cell_evictions_count != 5 || names != "sA sB sC sD sE ")
            return fail("evictions: " + std::to_string(er.cell_evictions_count) + " counted, [" +
                        names + "] reported, expected 5 [sA sB sC sD sE]");
        if (!all_stored) return fail("an eviction was reported as not stored");
        for (const auto & [s, end] : evicted_end) {
            if (end != session_end[s])
                return fail(s + " was reported evicted when the store held it up to " +
                            std::to_string(end) + ", not up to its end " +
                            std::to_string(session_end[s]));
        }
        if (er.eviction_parts_count != 1)
            return fail(std::to_string(er.eviction_parts_count) +
                        " parts sent for evictions, expected 1 (sA)");
        if (er.session_parts_imported_count < 1) return fail("sA's import was not counted");
        if (er.requests_refused_cells_count != 1) return fail("the refusal was not counted");

        // sA's part: sent at its eviction, from 0, with the session's tokens
        const auto it = std::find_if(parts.begin(), parts.end(), [](const session_part & p) {
            return p.header.session_id == "sA";
        });
        if (it == parts.end() || it->header.from != 0 ||
            it->header.to != static_cast<uint32_t>(ra.pos_max_at_clear + 1))
            return fail("the store has no part of sA from 0 to its end");
        std::vector<llama_token> expected = pa;
        expected.insert(expected.end(), ra.generated_tokens.begin(), ra.generated_tokens.end());
        if (expected.size() < it->header.to)
            return fail("sA's part is longer than its tokens");
        expected.resize(it->header.to);
        if (session_part_tokens(*it) != expected) return fail("sA's part has other tokens");
        if (!er.residual_kv_ok) return fail("residual KV after teardown");

        std::fprintf(stdout,
                     "pool=%zu L=%zu L2=%zu cell_evictions=%d [%s] eviction_parts=%d refused=%d "
                     "sA part [%u,%u)\n",
                     pool, L, L2, er.cell_evictions_count, names.c_str(), er.eviction_parts_count,
                     er.requests_refused_cells_count, it->header.from, it->header.to);
        std::fprintf(stdout, "HPX_CELL_EVICTION_SMOKE: ALL_COMPLETED\n");
        std::fflush(stdout);
        e.reset();
        return cleanup(0);
    } catch (const std::exception & ex) {
        return fail(std::string("exception: ") + ex.what());
    }
}
