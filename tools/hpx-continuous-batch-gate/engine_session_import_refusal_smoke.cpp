// engine_session_import_refusal_smoke.cpp: what a refused or late session
// operation leaves behind.
//
// Engine A (2048 cells) holds a session "big" longer than engine B's whole
// KV cache. B has one slot, used by the resident session "victim".
//   1. B refuses big's parts and big's snapshot: they don't fit into its
//      cache, and the victim isn't touched. Then it refuses the snapshot of
//      a third session "mid", which fits but names one token more than it has
//      cells. That shows only once llama.cpp has loaded it over the victim's
//      cells, so the victim has to be put back. After all of them it must
//      be resident, with its tokens and values, and no eviction counted.
// Engine C (one slot) imports big's first part [0, k), then a request of
// another session evicts it, then C imports a snapshot of [0, k) again.
//   2. big's second part [k, n) must be refused: it continued the evicted
//      residency, not the one the snapshot made.
// After B has stopped:
//   3. an export fails at once instead of waiting for an engine that is
//      gone.
//
// --tiles 1 and --tiles f16 are those of engine_session_parts_after_step_smoke:
// a device that keeps the KV cache in tiles, emulated Tensix cores or recorded
// Tensix programs. A session that an import evicts is then kept and put back as
// tiles, which the engine has to count in its result.

#include "common.h"
#include "llama.h"

#include "engine.h"
#include "hpx_runtime.h"
#include "session_parts.h"
#include "trace.h"
#include "types.h"

#include <hpx/hpx.hpp>

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

const char * const SHARED =
    "You are a careful, concise assistant. Always answer truthfully and "
    "briefly. Do not speculate beyond the provided context. ";
const char * const DIFFERENT =
    "Write a short story about a fox and a river. Use plain words, and give "
    "each of the animals a name. ";

void emit_fail(const std::string & reason) {
    std::fprintf(stdout, "HPX_SESSION_IMPORT_REFUSAL_SMOKE: FAIL: %s\n",
                 reason.c_str());
    std::fflush(stdout);
}

submit_request build(int32_t rid, const std::vector<llama_token> & prompt,
                     std::string session) {
    submit_request req;
    req.request_id    = rid;
    req.prompt_tokens = prompt;
    req.decode_budget = 4;
    req.want_stream   = false;
    req.session_id    = std::move(session);
    return req;
}

engine_options options(llama_context * ctx, const llama_vocab * vocab,
                       std::vector<waiting_request> * waiting,
                       int32_t slots) {
    engine_options opts;
    opts.lib.ctx                    = ctx;
    opts.lib.vocab                  = vocab;
    opts.lib.n_vocab                = llama_vocab_n_tokens(vocab);
    opts.lib.batch_capacity         = static_cast<int32_t>(llama_n_batch(ctx));
    opts.lib.n_seq_max              = slots;
    opts.lib.initial_idle_slots     = slots;
    opts.lib.keep_alive             = true;
    opts.preload.waiting_queue      = waiting;
    opts.gate_test.cancel_after     = -1;
    opts.gate_test.max_decode_iters = 0;
    return opts;
}

// true if the future holds an exception
template <typename F>
bool refused(F && f) {
    try {
        f.get();
        return false;
    } catch (const std::exception & e) {
        std::fprintf(stdout, "refused: %s\n", e.what());
        return true;
    }
}

}  // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    std::string tiles = "0";
    for (int i = 1; i + 1 < argc; i += 2) {
        if (std::string(argv[i]) == "--model") model_path = argv[i + 1];
        if (std::string(argv[i]) == "--tiles") tiles = argv[i + 1];
    }
    if (model_path.empty() || (tiles != "0" && tiles != "1" && tiles != "f16")) {
        std::fprintf(stderr, "usage: %s --model <path> [--tiles 0|1|f16]\n", argv[0]);
        return 2;
    }
    const bool with_tiles = tiles != "0";

    trace::init();
    if (!hpx_runtime::start_once(/*os_threads=*/2)) {
        emit_fail("hpx runtime start failed");
        return 1;
    }
    common_init();
    llama_backend_init();

    llama_model *   model = nullptr;
    llama_context * ctx_a = nullptr;
    llama_context * ctx_b = nullptr;
    llama_context * ctx_c = nullptr;
    auto cleanup = [&](int rc) {
        if (ctx_c) llama_free(ctx_c);
        if (ctx_b) llama_free(ctx_b);
        if (ctx_a) llama_free(ctx_a);
        if (model) llama_model_free(model);
        llama_backend_free();
        hpx_runtime::stop();
        return rc;
    };
    auto fail = [&](const std::string & reason) {
        emit_fail(reason);
        return cleanup(1);
    };

    model = llama_model_load_from_file(model_path.c_str(),
                                       llama_model_default_params());
    if (model == nullptr) return fail("model load failed");
    auto context = [&](uint32_t n_ctx) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = n_ctx;
        cp.n_batch         = 512;
        cp.n_seq_max       = 1;
        cp.n_threads       = 2;
        cp.n_threads_batch = 2;
        if (with_tiles) {
            cp.type_k          = tiles == "f16" ? GGML_TYPE_F16 : GGML_TYPE_BF16;
            cp.type_v          = cp.type_k;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;  // V isn't transposed
        }
        if (tiles == "f16") cp.n_ubatch = 32;  // what the programs take
        return llama_init_from_model(model, cp);
    };
    ctx_a = context(2048);
    ctx_b = context(256);
    ctx_c = context(2048);
    if (ctx_a == nullptr || ctx_b == nullptr || ctx_c == nullptr)
        return fail("context create failed");
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const uint32_t n_ctx_b = llama_n_ctx(ctx_b);

    auto tokens = [&](const std::string & text) {
        return common_tokenize(vocab, text, /*add_special=*/true,
                               /*parse_special=*/false);
    };
    std::string long_text;
    while (tokens(long_text).size() < n_ctx_b + 64) long_text += SHARED;
    const std::vector<llama_token> p_big    = tokens(long_text + "The topic is alpha.");
    // More than one row of tiles
    const std::vector<llama_token> p_victim =
        tokens(std::string(SHARED) + SHARED + "The topic is beta.");
    // Longer than the victim and with another text from the start on, so that
    // it writes other values into all of the victim's cells
    std::string mid_text = DIFFERENT;
    while (tokens(mid_text).size() < p_victim.size() + 32) mid_text += DIFFERENT;
    const std::vector<llama_token> p_mid    = tokens(mid_text);
    const std::vector<llama_token> p_other  = tokens(std::string(SHARED) + "The topic is gamma.");

    std::vector<waiting_request> empty_a, empty_b, empty_c;
    try {
        engine a(options(ctx_a, vocab, &empty_a, 1));
        engine b(options(ctx_b, vocab, &empty_b, 1));
        engine c(options(ctx_c, vocab, &empty_c, 1));
        for (const engine * e : {&a, &b, &c}) {
            if (!e->kv_layout() || (e->kv_layout()->tile != 0) != with_tiles)
                return fail(with_tiles ? "the KV cache isn't in tiles" : "the KV cache isn't in rows");
        }
        hpx::future<void> run_a = hpx::async([&] { a.run(); });
        hpx::future<void> run_b = hpx::async([&] { b.run(); });
        hpx::future<void> run_c = hpx::async([&] { c.run(); });

        auto ask = [](engine & e, int32_t rid, const std::vector<llama_token> & p,
                      const char * session) {
            request_result r = e.submit_request(build(rid, p, session)).result.get();
            if (r.status != request_status::completed)
                throw std::runtime_error("request " + std::to_string(rid) +
                                         " did not complete");
            return r;
        };

        // A: big, its parts and snapshot
        ask(a, 1, p_big, "big");
        const auto n = static_cast<uint32_t>(p_big.size());
        const uint32_t k = n / 2;
        session_part     whole  = a.export_range("big", 0, n).get();
        session_part     first  = a.export_range("big", 0, k).get();
        session_part     second = a.export_range("big", k, n).get();
        session_snapshot snap   = a.export_session("big").get();
        ask(a, 4, p_mid, "mid");  // evicts big
        session_snapshot wrong  = a.export_session("mid").get();
        wrong.tokens.push_back(wrong.tokens.back());
        if (wrong.tokens.size() > n_ctx_b || p_victim.size() <= session_tile)
            return fail("mid or the victim has the wrong length for this test");

        // 1. B refuses big and mid; the victim survives all refusals
        ask(b, 2, p_victim, "victim");
        session_part victim_before = b.export_range("victim", 0, p_victim.size()).get();
        if (!refused(b.import_parts("big", {whole})))
            return fail("B accepted parts longer than its KV cache");
        if (!refused(b.import_session(snap)))
            return fail("B accepted a snapshot longer than its KV cache");
        if (!refused(b.import_session(wrong)))
            return fail("B accepted a snapshot with a token more than cells");
        session_part victim_after = b.export_range("victim", 0, p_victim.size()).get();
        if (session_part_tokens(victim_after) != session_part_tokens(victim_before) ||
            victim_after.payload != victim_before.payload)
            return fail("the victim's state changed across the refused imports");

        // 2. a part for an evicted residency does not continue a new one
        c.import_parts("big", {first}).get();
        session_snapshot snap_k = c.export_session("big").get();
        ask(c, 3, p_other, "other");  // evicts big
        c.import_session(std::move(snap_k)).get();  // evicts other
        if (!refused(c.import_part("big", second)))
            return fail("a part continued a residency its import did not make");

        a.request_shutdown();
        b.request_shutdown();
        c.request_shutdown();
        run_a.get();
        run_b.get();
        run_c.get();

        // 3. an export after the engine stopped fails at once
        if (!refused(b.export_range("victim", 0, p_victim.size())))
            return fail("an export after the engine stopped did not fail");

        if (b.result().resident_slots_evicted_count != 0)
            return fail("B's refused imports counted " +
                        std::to_string(b.result().resident_slots_evicted_count) +
                        " evictions");
        // B kept the victim for mid's import, C "other" for snap_k's
        if (b.result().resident_saves_as_tiles_count != (with_tiles ? 1 : 0) ||
            c.result().resident_saves_as_tiles_count != (with_tiles ? 1 : 0))
            return fail("evicted sessions weren't saved in the cache's own layout");
        if (c.result().resident_slots_evicted_count != 2)
            return fail("C evicted " +
                        std::to_string(c.result().resident_slots_evicted_count) +
                        " sessions, not big and other");
        if (!a.result().residual_kv_ok || !b.result().residual_kv_ok ||
            !c.result().residual_kv_ok)
            return fail("residual KV after teardown");
        std::fprintf(stdout, "big n=%u k=%u, mid n=%zu, victim n=%zu, B n_ctx=%u\n", n, k,
                     p_mid.size(), p_victim.size(), n_ctx_b);
        std::fprintf(stdout, "HPX_SESSION_IMPORT_REFUSAL_SMOKE: ALL_COMPLETED\n");
        std::fflush(stdout);
        return cleanup(0);
    } catch (const std::exception & e) {
        return fail(std::string("exception: ") + e.what());
    }
}
