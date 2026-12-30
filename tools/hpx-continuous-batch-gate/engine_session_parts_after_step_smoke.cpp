// engine_session_parts_after_step_smoke.cpp: the parts the engine exports
// after each step of a session (engine_options::lib.part_sink).
//
// Engine A has a part_sink that collects the parts. Requests of session
// "sA", greedy:
//   r1: a prompt                                    -> part [0, n1)
//   r2: r1's prompt and reply, and more             -> part [n1, n2)
//       (exact reuse: the part starts where the previous one ended)
// Engine B imports A's two parts, then A and B get the same request r3,
// which continues the session: both must give the same tokens. Then A gets
// r4, which shares only a prefix with the session (trimmed reuse):
//   r4                                              -> part [matched, n4)
// whose prefix hash is the hash of the session's tokens before `matched`.
// Asserts the part boundaries, that the parts' tokens are the session's,
// the counters, and that nothing is lost on the way to the sink.
//
// --unified-a 1 and --unified-b 1 give A or B a unified KV cache (one
// stream that both sequences share) instead of a stream for each sequence,
// so that parts can be checked between all four combinations.
//
// --tiles 1 needs a device that keeps the KV cache in tiles, and asks for a
// cache of bfloat16, which the tiles have: the parts must then have tiles, and
// a part with rows must be refused. Emulated Tensix cores offer tiles with
// GGML_TENSIX_CACHE_HEADS set to the model's number of K/V heads.
//
// --tiles f16 is the same for recorded Tensix programs
// (GGML_TENSIX_ENGINE=replay): they keep a cache in tiles that llama.cpp sees
// as F16, and take up to 32 tokens at a time. The test uses 512 cells for each
// sequence, so the programs have to be recorded for at least as many.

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
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

const char * const SHARED =
    "You are a careful, concise assistant. Always answer truthfully and "
    "briefly. Do not speculate beyond the provided context. You are a "
    "careful, concise assistant. Always answer truthfully and briefly.";

void emit_fail(const std::string & reason) {
    std::fprintf(stdout, "HPX_SESSION_PARTS_AFTER_STEP_SMOKE: FAIL: %s\n",
                 reason.c_str());
    std::fflush(stdout);
}

submit_request build(int32_t rid, const std::vector<llama_token> & prompt) {
    submit_request req;
    req.request_id    = rid;
    req.prompt_tokens = prompt;
    req.decode_budget = 8;
    req.want_stream   = false;
    req.session_id    = "sA";
    return req;
}

engine_options options(llama_context * ctx, const llama_vocab * vocab,
                       std::vector<waiting_request> * waiting) {
    engine_options opts;
    opts.lib.ctx                    = ctx;
    opts.lib.vocab                  = vocab;
    opts.lib.n_vocab                = llama_vocab_n_tokens(vocab);
    opts.lib.batch_capacity         = 512;
    opts.lib.n_seq_max              = 2;
    opts.lib.initial_idle_slots     = 2;
    opts.lib.keep_alive             = true;
    opts.preload.waiting_queue      = waiting;
    opts.gate_test.cancel_after     = -1;
    opts.gate_test.max_decode_iters = 0;
    return opts;
}

// Whether a context's KV cache is unified: the state of a sequence, also of
// an empty one, starts with the cache's stream count, which is 1 for a
// unified cache and n_seq_max for one with a stream for each sequence.
// llama.cpp may choose the mode itself (a unified cache for models that need
// one), so the smoke checks the mode it got instead of the one it asked for.
bool kv_unified(llama_context * ctx) {
    std::vector<uint8_t> bytes(llama_state_seq_get_size(ctx, 0));
    if (bytes.empty() ||
        llama_state_seq_get_data(ctx, bytes.data(), bytes.size(), 0) != bytes.size()) {
        throw std::runtime_error("llama_state_seq_get_data failed");
    }
    const session_seq_state st = session_seq_state_parse(
        bytes.data(), bytes.size(),
        static_cast<uint32_t>(llama_model_n_head_kv(llama_get_model(ctx))));
    return st.n_stream == 1;
}

std::vector<llama_token> concat(std::vector<llama_token> a,
                                const std::vector<llama_token> & b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

// Whether parts with tiles have the values of the session's state, which
// llama.cpp gives as rows of the cache's type, bfloat16 or F16. Both are
// compared as F16.
bool same_values(const session_part & with_tiles, const session_snapshot & snapshot, uint32_t n_head_kv) {
    const session_seq_state st = session_seq_state_parse(snapshot.kv.data(), snapshot.kv.size(), n_head_kv);
    const session_part_header & h = with_tiles.header;
    const session_part rows = session_part_from_state(st, snapshot.tokens, h.session_id, h.model_id, h.from, h.to);
    const session_part f16 =
        session_parts_with_layout({&with_tiles}, session_layout_with_rows(h.layout)).front();
    const size_t ids = 4 * size_t(h.to - h.from);
    if (rows.payload.size() != f16.payload.size() ||
        !std::equal(rows.payload.begin(), rows.payload.begin() + ids, f16.payload.begin())) {
        return false;
    }
    bool any = false;  // not all of them zero
    const bool rows_are_f16 = rows.header.layout.k_type == GGML_TYPE_F16;  // V has the same type
    for (size_t at = ids; at < rows.payload.size(); at += sizeof(ggml_fp16_t)) {
        ggml_fp16_t r;
        ggml_fp16_t f;
        std::memcpy(&f, f16.payload.data() + at, sizeof(f));
        if (rows_are_f16) {
            std::memcpy(&r, rows.payload.data() + at, sizeof(r));
        } else {
            ggml_bf16_t b;
            std::memcpy(&b, rows.payload.data() + at, sizeof(b));
            r = ggml_fp32_to_fp16(ggml_bf16_to_fp32(b));
        }
        if (r != f) return false;
        any = any || f != 0;
    }
    return any;
}

}  // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    bool        unified_a = false;
    bool        unified_b = false;
    bool        tiles     = false;
    bool        tiles_f16 = false;
    // every option has a value; a cache mode is 0 or 1
    bool usage_error = false;
    for (int i = 1; i < argc; i += 2) {
        const std::string arg   = argv[i];
        const std::string value = i + 1 < argc ? argv[i + 1] : "";
        if (arg == "--model" && !value.empty()) {
            model_path = value;
        } else if ((arg == "--unified-a" || arg == "--unified-b") &&
                   (value == "0" || value == "1")) {
            (arg == "--unified-a" ? unified_a : unified_b) = value == "1";
        } else if (arg == "--tiles" && (value == "0" || value == "1" || value == "f16")) {
            tiles     = value != "0";
            tiles_f16 = value == "f16";
        } else {
            usage_error = true;
        }
    }
    if (usage_error || model_path.empty()) {
        std::fprintf(stderr, "usage: %s --model <path> [--unified-a 0|1] [--unified-b 0|1] [--tiles 0|1|f16]\n",
                     argv[0]);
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
    llama_context * ctx_a = nullptr;
    llama_context * ctx_b = nullptr;
    auto cleanup = [&](int rc) {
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
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 2048;
    cp.n_batch         = 512;
    cp.n_seq_max       = 2;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    if (tiles) {
        cp.type_k          = tiles_f16 ? GGML_TYPE_F16 : GGML_TYPE_BF16;
        cp.type_v          = cp.type_k;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;  // V isn't transposed
    }
    if (tiles_f16) {
        cp.n_ctx    = 1024;  // 512 for each of the two sequences
        cp.n_ubatch = 32;
    }
    cp.kv_unified      = unified_a;
    ctx_a = llama_init_from_model(model, cp);
    cp.kv_unified      = unified_b;
    ctx_b = llama_init_from_model(model, cp);
    if (ctx_a == nullptr || ctx_b == nullptr) return fail("context create failed");
    try {
        if (kv_unified(ctx_a) != unified_a || kv_unified(ctx_b) != unified_b)
            return fail("llama.cpp chose another KV cache mode than the one asked for");
    } catch (const std::exception & e) {
        return fail(std::string("exception: ") + e.what());
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    auto tokens = [&](const std::string & text, bool bos) {
        return common_tokenize(vocab, text, bos, /*parse_special=*/false);
    };
    const std::vector<llama_token> p1 =
        tokens(std::string(SHARED) + " The topic is alpha.", true);

    hpx::spinlock                lock;
    std::vector<session_part> parts;
    std::vector<waiting_request> empty_a, empty_b;
    engine_options opts_a = options(ctx_a, vocab, &empty_a);
    opts_a.lib.part_sink = [&](session_part part) {
        std::lock_guard<hpx::spinlock> l(lock);
        parts.push_back(std::move(part));
        return hpx::make_ready_future();
    };

    try {
        engine a(std::move(opts_a));
        engine b(options(ctx_b, vocab, &empty_b));
        const uint32_t wanted_tile = tiles ? session_tile : 0;
        for (const engine * e : {&a, &b}) {
            if (!e->kv_layout() || e->kv_layout()->tile != wanted_tile)
                return fail(tiles ? "the KV cache isn't in tiles" : "the KV cache isn't in rows");
        }
        hpx::future<void> run_a = hpx::async([&] { a.run(); });
        hpx::future<void> run_b = hpx::async([&] { b.run(); });
        // A failure from here on is an exception, so that both engines have
        // stopped before their contexts are freed
        struct stop_engine {
            engine &            e;
            hpx::future<void> & run;
            ~stop_engine() {
                if (!run.valid()) return;  // the end of the test has stopped it
                e.request_shutdown();
                run.wait();
            }
        };
        const stop_engine stop_a{a, run_a};
        const stop_engine stop_b{b, run_b};

        auto ask = [](engine & e, int32_t rid, const std::vector<llama_token> & p) {
            request_result r = e.submit_request(build(rid, p)).result.get();
            if (r.status != request_status::completed)
                throw std::runtime_error("request " + std::to_string(rid) +
                                         " did not complete");
            return r;
        };
        // parts are sent on other HPX tasks; wait until n have arrived
        auto wait_parts = [&](size_t n) {
            for (int i = 0; i != 20000; ++i) {
                {
                    std::lock_guard<hpx::spinlock> l(lock);
                    if (parts.size() >= n) return true;
                }
                hpx::execution_base::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            return false;
        };

        const request_result r1 = ask(a, 1, p1);
        const std::vector<llama_token> p2 = concat(
            concat(p1, r1.generated_tokens), tokens(" Tell me more.", false));
        const request_result r2 = ask(a, 2, p2);
        if (!wait_parts(2)) throw std::runtime_error("the parts of r1 and r2 did not arrive");

        std::vector<session_part> first_two;
        {
            std::lock_guard<hpx::spinlock> l(lock);
            first_two = parts;
        }
        const session_part_header & h1 = first_two[0].header;
        const session_part_header & h2 = first_two[1].header;
        if (h1.from != 0 || h2.from != h1.to || h2.to <= h2.from)
            throw std::runtime_error("parts of r1 and r2 are not [0, n1) and [n1, n2): [" +
                        std::to_string(h1.from) + ", " + std::to_string(h1.to) + ") [" +
                        std::to_string(h2.from) + ", " + std::to_string(h2.to) + ")");
        const std::vector<llama_token> session2 =
            concat(session_part_tokens(first_two[0]), session_part_tokens(first_two[1]));
        std::vector<llama_token> expected2 = concat(p2, r2.generated_tokens);
        expected2.resize(std::min<size_t>(expected2.size(), h2.to));
        if (session2 != expected2)
            throw std::runtime_error("the parts' tokens are not the session's");

        for (const session_part & p : first_two) {
            if (p.header.layout != *a.kv_layout())
                throw std::runtime_error("a part has another layout than the engine");
        }
        if (tiles) {
            const session_kv_layout rows = session_layout_with_rows(*a.kv_layout());
            bool refused = false;
            try {
                b.import_parts("sA", session_parts_with_layout({&first_two[0], &first_two[1]}, rows)).get();
            } catch (const std::exception &) {
                refused = true;
            }
            if (!refused) throw std::runtime_error("an engine with tiles took parts with rows");

            const session_snapshot snapshot = a.export_session("sA").get();
            for (const session_part & p : first_two) {
                if (!same_values(p, snapshot, a.kv_layout()->n_head_kv))
                    throw std::runtime_error("the tiles of a part have other values than the session's rows");
            }
        }

        // B continues from the imported parts as A does from its own KV
        if (tiles) {
            // one by one: the second is appended to a session that ends inside
            // a row of tiles
            if (h2.from % session_tile == 0) throw std::runtime_error("r2's part begins with a row of tiles");
            b.begin_import("sA", h1).get();
            for (const session_part & p : first_two) b.import_part("sA", session_part_copy(p)).get();
        } else {
            b.import_parts("sA", first_two).get();
        }
        const std::vector<llama_token> p3 = concat(
            concat(p2, r2.generated_tokens), tokens(" And then?", false));
        const request_result r3a = ask(a, 3, p3);
        const request_result r3b = ask(b, 3, p3);
        if (r3a.hash != r3b.hash || r3a.n_decoded != r3b.n_decoded)
            throw std::runtime_error("r3 differs between the engine that kept the session "
                        "and the one that imported its parts");
        if (!wait_parts(3)) throw std::runtime_error("the part of r3 did not arrive");

        // trimmed reuse: shares only SHARED with the session
        const std::vector<llama_token> p4 =
            tokens(std::string(SHARED) + " The topic is beta, not alpha.", true);
        ask(a, 4, p4);
        if (!wait_parts(4)) throw std::runtime_error("the part of r4 did not arrive");

        a.request_shutdown();
        b.request_shutdown();
        run_a.get();
        run_b.get();

        const engine_result & ea = a.result();
        const session_part_header & h3 = parts[2].header;
        const session_part_header & h4 = parts[3].header;
        if (h3.from != h2.to)
            throw std::runtime_error("r3's part does not start where r2's ended");
        if (ea.lcp_reuse_admitted_count != 1)
            throw std::runtime_error("r4 was not a trimmed reuse");
        const auto matched = static_cast<uint32_t>(ea.lcp_reuse_matched_tokens);
        if (h4.from != matched)
            throw std::runtime_error("r4's part starts at " + std::to_string(h4.from) +
                        ", not at the matched " + std::to_string(matched));
        if (h4.prefix_hash != session_tokens_hash(p4.data(), matched))
            throw std::runtime_error("r4's part has the wrong prefix hash");
        if (parts.size() != 4 || ea.session_parts_sent_count != 4 ||
            ea.session_parts_send_failed_count != 0)
            throw std::runtime_error("parts sent " + std::to_string(ea.session_parts_sent_count) +
                        ", failed " + std::to_string(ea.session_parts_send_failed_count) +
                        ", received " + std::to_string(parts.size()));
        if (b.result().session_parts_sent_count != 0)
            throw std::runtime_error("the engine without a part_sink sent parts");
        if (!ea.residual_kv_ok || !b.result().residual_kv_ok)
            throw std::runtime_error("residual KV after teardown");

        std::fprintf(stdout,
            "parts [%u,%u) [%u,%u) [%u,%u) [%u,%u) matched=%u engine_us=%lld,%lld,%lld,%lld\n"
            "r3 hash=0x%016llx in both engines (unified A=%d B=%d)\n",
            h1.from, h1.to, h2.from, h2.to, h3.from, h3.to, h4.from, h4.to, matched,
            static_cast<long long>(parts[0].engine_us), static_cast<long long>(parts[1].engine_us),
            static_cast<long long>(parts[2].engine_us), static_cast<long long>(parts[3].engine_us),
            static_cast<unsigned long long>(r3a.hash), unified_a ? 1 : 0, unified_b ? 1 : 0);
        std::fprintf(stdout, "HPX_SESSION_PARTS_AFTER_STEP_SMOKE: ALL_COMPLETED\n");
        std::fflush(stdout);
        return cleanup(0);
    } catch (const std::exception & e) {
        return fail(std::string("exception: ") + e.what());
    }
}
