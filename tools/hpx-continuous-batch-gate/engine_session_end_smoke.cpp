// engine_session_end_smoke.cpp: end_session, the engine forgetting a
// finished session.
//
// One engine with a part_sink, which sends each part slowly, and an
// evict_sink. Requests, greedy:
//   sA r1: a prompt                    -> part [0, n1), sA stays resident
//   end_session("sA")                  -> ready once that part is sent;
//                                         sA's cells are freed
//   sA r2: r1's prompt, reply and more -> a new session: part [0, n2)
//   sB r3: streamed; end_session("sB") once its first token arrived
//                                      -> r3 isn't kept: no part for it
//   sB r4: r3's prompt, reply and more -> a new session: part [0, n4)
//   end_session("nobody")              -> nothing to do, no error
// Asserts the parts, the counters, that nothing was evicted or reported
// to evict_sink, and that no KV is left after teardown.

#include "common.h"
#include "llama.h"

#include "engine.h"
#include "hpx_runtime.h"
#include "session_parts.h"
#include "trace.h"
#include "types.h"

#include <hpx/hpx.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

const char * const SHARED =
    "You are a careful, concise assistant. Always answer truthfully and "
    "briefly. Do not speculate beyond the provided context. You are a "
    "careful, concise assistant. Always answer truthfully and briefly.";

void emit_fail(const std::string & reason) {
    std::fprintf(stdout, "HPX_SESSION_END_SMOKE: FAIL: %s\n", reason.c_str());
    std::fflush(stdout);
}

submit_request build(int32_t rid, const std::vector<llama_token> & prompt,
                     const char * session, int32_t budget, bool stream) {
    submit_request req;
    req.request_id    = rid;
    req.prompt_tokens = prompt;
    req.decode_budget = budget;
    req.want_stream   = stream;
    req.session_id    = session;
    return req;
}

std::vector<llama_token> concat(std::vector<llama_token> a,
                                const std::vector<llama_token> & b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

}  // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    if (argc == 3 && std::string(argv[1]) == "--model") model_path = argv[2];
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

    model = llama_model_load_from_file(model_path.c_str(),
                                       llama_model_default_params());
    if (model == nullptr) return fail("model load failed");
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 2048;
    cp.n_batch         = 512;
    cp.n_seq_max       = 2;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    ctx = llama_init_from_model(model, cp);
    if (ctx == nullptr) return fail("context create failed");
    const llama_vocab * vocab = llama_model_get_vocab(model);

    auto tokens = [&](const std::string & text, bool bos) {
        return common_tokenize(vocab, text, bos, /*parse_special=*/false);
    };

    // the parts of each session, and how many of them were sent
    std::mutex                                        lock;
    std::map<std::string, std::vector<session_part>> parts;
    std::atomic<int>                                  sent{0};
    std::atomic<int>                                  evictions{0};

    std::vector<waiting_request> empty;
    engine_options opts;
    opts.lib.ctx                    = ctx;
    opts.lib.vocab                  = vocab;
    opts.lib.n_vocab                = llama_vocab_n_tokens(vocab);
    opts.lib.batch_capacity         = 512;
    opts.lib.n_seq_max              = 2;
    opts.lib.initial_idle_slots     = 2;
    opts.lib.keep_alive             = true;
    opts.preload.waiting_queue      = &empty;
    opts.gate_test.cancel_after     = -1;
    opts.gate_test.max_decode_iters = 0;
    opts.lib.part_sink = [&](session_part part) {
        {
            std::lock_guard<std::mutex> l(lock);
            parts[part.header.session_id].push_back(std::move(part));
        }
        // sent slowly, so that end_session has to wait for it
        return hpx::async([&sent] {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            sent.fetch_add(1);
        });
    };
    opts.lib.evict_sink = [&](std::string, bool) { evictions.fetch_add(1); };

    auto count = [&](const std::string & session) {
        std::lock_guard<std::mutex> l(lock);
        return parts[session].size();
    };

    try {
        engine e(std::move(opts));
        hpx::future<void> run = hpx::async([&] { e.run(); });

        auto ask = [&](int32_t rid, const std::vector<llama_token> & p,
                       const char * session) {
            request_result r =
                e.submit_request(build(rid, p, session, 8, false)).result.get();
            if (r.status != request_status::completed)
                throw std::runtime_error("request " + std::to_string(rid) +
                                         " did not complete");
            return r;
        };

        const std::vector<llama_token> p1 =
            tokens(std::string(SHARED) + " The topic is alpha.", true);
        const request_result r1 = ask(1, p1, "sA");
        e.end_session("sA").get();
        if (count("sA") != 1 || sent.load() != 1)
            return fail("end_session(sA) was done before the part of r1 was "
                        "sent: parts " + std::to_string(count("sA")) +
                        ", sent " + std::to_string(sent.load()));

        const std::vector<llama_token> p2 = concat(
            concat(p1, r1.generated_tokens), tokens(" Tell me more.", false));
        ask(2, p2, "sA");
        e.end_session("sA").get();
        if (count("sA") != 2)
            return fail("r2 sent " + std::to_string(count("sA") - 1) + " parts, not 1");

        // sB ends while its request still runs
        const std::vector<llama_token> p3 =
            tokens(std::string(SHARED) + " The topic is beta.", true);
        submit_handle h = e.submit_request(build(3, p3, "sB", 64, true));
        if (!h.stream.has_value()) return fail("r3 has no stream");
        bool ended_while_running = false;
        for (;;) {
            const token_stream_event ev = h.stream->get(hpx::launch::sync);
            if (ev.kind != stream_event_kind::token) break;
            if (!ended_while_running) {
                e.end_session("sB").get();
                ended_while_running = true;
            }
        }
        const request_result r3 = h.result.get();
        if (r3.status != request_status::completed)
            return fail("r3 did not complete");
        if (!ended_while_running) return fail("r3 streamed no token");
        if (r3.n_decoded < 2)
            return fail("r3 ended before end_session could reach it");
        if (count("sB") != 0)
            return fail("r3 was kept after its session ended: " +
                        std::to_string(count("sB")) + " parts");

        const std::vector<llama_token> p4 = concat(
            concat(p3, r3.generated_tokens), tokens(" And then?", false));
        ask(4, p4, "sB");

        e.end_session("nobody").get();

        e.request_shutdown();
        run.get();

        const engine_result & er = e.result();
        std::lock_guard<std::mutex> l(lock);
        const std::vector<session_part> & a = parts["sA"];
        const std::vector<session_part> & b = parts["sB"];
        if (b.size() != 1)
            return fail("sB has " + std::to_string(b.size()) + " parts, not 1");
        if (a[0].header.from != 0 || a[1].header.from != 0 ||
            b[0].header.from != 0)
            return fail("a part after end_session does not start at 0: " +
                        std::to_string(a[1].header.from) + ", " +
                        std::to_string(b[0].header.from));
        if (a[1].header.to < p2.size() || b[0].header.to < p4.size())
            return fail("a part after end_session does not hold its prompt");
        if (er.sessions_ended_count != 3)
            return fail("sessions_ended_count " +
                        std::to_string(er.sessions_ended_count) + ", not 3");
        if (er.session_reuse_admitted_count != 0 ||
            er.lcp_reuse_admitted_count != 0)
            return fail("a request reused the KV of an ended session");
        if (evictions.load() != 0 || er.cell_evictions_count != 0 ||
            er.resident_slots_evicted_count != 0 ||
            er.last_evicted_resident_lru != 0)
            return fail("end_session evicted");
        if (er.session_parts_sent_count != 3 ||
            er.session_parts_send_failed_count != 0)
            return fail("parts sent " + std::to_string(er.session_parts_sent_count) +
                        ", failed " + std::to_string(er.session_parts_send_failed_count));
        if (!er.residual_kv_ok) return fail("residual KV after teardown");

        std::fprintf(stdout,
            "sA parts [%u,%u) [%u,%u), sB part [%u,%u), r3 decoded %d, "
            "sessions ended %d\n",
            a[0].header.from, a[0].header.to, a[1].header.from, a[1].header.to,
            b[0].header.from, b[0].header.to, r3.n_decoded,
            er.sessions_ended_count);
        std::fprintf(stdout, "HPX_SESSION_END_SMOKE: ALL_COMPLETED\n");
        std::fflush(stdout);
        return cleanup(0);
    } catch (const std::exception & ex) {
        return fail(std::string("exception: ") + ex.what());
    }
}
