// engine_session_end_smoke.cpp: end_session, the engine forgetting a
// finished session.
//
// One engine with a part_sink, which sends each part slowly, and an
// evict_sink. The engine parks at the end of its first iteration (the gate
// release barrier), with sB r3 running; while it is parked, in this order:
//   sC r5 submitted, end_session("sC"), sC r6 submitted,
//   end_session("sB") twice
// and then it goes on:
//   sB r3: ended while it runs          -> not kept: no part for it
//   sC r5: submitted before its end     -> runs without a session: no part
//   sC r6: submitted after the end      -> a new session: part [0, n6)
// Then, greedy:
//   sA r1: a prompt                     -> part [0, n1), sA stays resident
//   end_session("sA")                   -> ready once that part is sent;
//                                          sA's cells are freed
//   sA r2: r1's prompt, reply and more  -> a new session: part [0, n2)
//   end_session("nobody")               -> nothing to do, no error
// Asserts the parts, the counters (the second end of sB isn't counted),
// that nothing was evicted or reported to evict_sink, and that no KV is
// left after teardown.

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
#include <optional>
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

template <typename Fut>
bool poll_ready(Fut & f, std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!f.is_ready()) {
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return true;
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
    // the engine parks at the end of its first iteration
    opts.gate_test.release_iter_set = {1};
    opts.gate_test.max_decode_iters = 1;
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
        e.emplace(std::move(opts));
        external_release_handle rel = e->register_external_release_iter(1);
        run = hpx::async([&] { e->run(); });

        auto ask = [&](int32_t rid, const std::vector<llama_token> & p,
                       const char * session) {
            request_result r =
                e->submit_request(build(rid, p, session, 8, false)).result.get();
            if (r.status != request_status::completed)
                throw std::runtime_error("request " + std::to_string(rid) +
                                         " did not complete");
            return r;
        };
        constexpr auto timeout = std::chrono::milliseconds(60000);

        // sB r3 runs when the engine parks; the calls below reach it in
        // this order while it is parked
        const std::vector<llama_token> p3 =
            tokens(std::string(SHARED) + " The topic is beta.", true);
        const std::vector<llama_token> p5 =
            tokens(std::string(SHARED) + " The topic is gamma.", true);
        submit_handle h3 = e->submit_request(build(3, p3, "sB", 64, false));
        if (!poll_ready(rel.release_future, timeout)) {
            rel.ack_promise.set_value();
            return fail("the engine did not park at the end of iteration 1");
        }
        rel.release_future.get();
        submit_handle h5 = e->submit_request(build(5, p5, "sC", 8, false));
        hpx::future<void> end_c = e->end_session("sC");
        submit_handle h6 = e->submit_request(build(6, p5, "sC", 8, false));
        hpx::future<void> end_b1 = e->end_session("sB");
        hpx::future<void> end_b2 = e->end_session("sB");
        rel.ack_promise.set_value();
        end_c.get();
        end_b1.get();
        end_b2.get();
        const request_result r3 = h3.result.get();
        const request_result r5 = h5.result.get();
        const request_result r6 = h6.result.get();
        if (r3.status != request_status::completed ||
            r5.status != request_status::completed ||
            r6.status != request_status::completed)
            return fail("r3, r5 or r6 did not complete");
        if (r3.n_decoded != 64)
            return fail("r3 decoded " + std::to_string(r3.n_decoded) + ", not 64");
        // r6's part is sent on another task; wait for it, so that sA's
        // count below starts from it (the parts of all sessions are
        // checked once the engine has stopped)
        for (int i = 0; i != 20000 && sent.load() == 0; ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (sent.load() != 1)
            return fail("parts sent after r6: " + std::to_string(sent.load()) +
                        ", not 1");

        const std::vector<llama_token> p1 =
            tokens(std::string(SHARED) + " The topic is alpha.", true);
        const request_result r1 = ask(1, p1, "sA");
        e->end_session("sA").get();
        if (count("sA") != 1 || sent.load() != 2)
            return fail("end_session(sA) was done before the part of r1 was "
                        "sent: parts " + std::to_string(count("sA")) +
                        ", sent " + std::to_string(sent.load()));

        const std::vector<llama_token> p2 = concat(
            concat(p1, r1.generated_tokens), tokens(" Tell me more.", false));
        ask(2, p2, "sA");
        e->end_session("sA").get();
        if (count("sA") != 2)
            return fail("r2 sent " + std::to_string(count("sA") - 1) + " parts, not 1");

        e->end_session("nobody").get();

        e->request_shutdown();
        hpx::future<void> stopped = std::move(run);
        stopped.get();

        const engine_result & er = e->result();
        std::lock_guard<std::mutex> l(lock);
        const std::vector<session_part> & a = parts["sA"];
        const std::vector<session_part> & c = parts["sC"];
        if (!parts["sB"].empty())
            return fail("r3 was kept after its session ended: " +
                        std::to_string(parts["sB"].size()) + " parts");
        if (c.size() != 1)
            return fail("sC has " + std::to_string(c.size()) +
                        " parts, not 1 (r6 only)");
        if (a[0].header.from != 0 || a[1].header.from != 0 ||
            c[0].header.from != 0)
            return fail("a part after end_session does not start at 0: " +
                        std::to_string(a[1].header.from) + ", " +
                        std::to_string(c[0].header.from));
        if (a[1].header.to < p2.size() || c[0].header.to < p5.size())
            return fail("a part after end_session does not hold its prompt");
        // sC (r5 waiting), sB (r3 running) and sA twice; not the second sB
        if (er.sessions_ended_count != 4)
            return fail("sessions_ended_count " +
                        std::to_string(er.sessions_ended_count) + ", not 4");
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
            "sA parts [%u,%u) [%u,%u), sC part [%u,%u), r3 decoded %d, "
            "sessions ended %d\n",
            a[0].header.from, a[0].header.to, a[1].header.from, a[1].header.to,
            c[0].header.from, c[0].header.to, r3.n_decoded,
            er.sessions_ended_count);
        std::fprintf(stdout, "HPX_SESSION_END_SMOKE: ALL_COMPLETED\n");
        std::fflush(stdout);
        stop_engine();
        return cleanup(0);
    } catch (const std::exception & ex) {
        return fail(std::string("exception: ") + ex.what());
    }
}
