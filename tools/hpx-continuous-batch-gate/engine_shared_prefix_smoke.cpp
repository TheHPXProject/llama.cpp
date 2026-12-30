// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// Requests of different sessions whose prompts begin with the same text, with
// library_options::max_shared_prefixes. Each case has to give the same tokens
// as an engine without the option, and has to compute the shared beginning only
// as often as expected.
//
// A copied beginning cuts the prompt into two batches, which changes the logits
// slightly. So the model must not be too small: Qwen3-4B Q8_0 gives the same
// tokens, TinyLlama 1.1B Q4_K_M gives others for other cuts, also without the
// option.

#include "common.h"
#include "engine.h"
#include "hpx_runtime.h"
#include "llama.h"
#include "trace.h"
#include "types.h"

#include <hpx/hpx.hpp>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using tokens = std::vector<llama_token>;

constexpr int32_t n_sequences = 4;

const std::string shared_text =
    "You answer questions about the weather in one short sentence. You have a table with the temperature of "
    "each city for every day of the last year, and one with the rain. Never guess a value: if a city isn't in "
    "the table, say so. Temperatures are in degrees Celsius, rain is in millimetres. A day begins and ends at midnight. If a "
    "question names no day, take the last one in the table. ";

const std::string first_kind = shared_text +
    "The cities are Berlin, Paris, Rome, Madrid, Vienna, Oslo, Lisbon, Dublin, Athens and Warsaw. Always name "
    "the city and the day in the answer, and use whole numbers. A question may be about two cities, then "
    "compare them and say which one was warmer. If two values are the same, say that they are the same. If the "
    "question is about something else, say that you only know about the weather. ";

const std::string second_kind = shared_text +
    "The cities are Tokyo, Osaka, Seoul, Manila, Hanoi, Jakarta, Bangkok, Taipei, Singapore and Delhi. Answer "
    "with a table that has one row for each city and one column for each day, and nothing else in the answer. "
    "A question may be about the rain, then use the other table. Sort the rows by the names of the cities. If a "
    "value is missing, leave its place in the table empty. ";

struct smoke {
    llama_context * ctx     = nullptr;
    int32_t         next_id = 1;

    // The iterations of the next engine after which it stops, and goes on when
    // the promise is set
    std::vector<int32_t>                 stop_after;
    std::vector<external_release_handle> stops;

    tokens prompt(const std::string & kind, const std::string & question) const {
        return common_tokenize(ctx, kind + question, true, true);
    }

    struct submit_request request(const tokens & prompt) {
        struct submit_request r;
        r.request_id    = next_id;
        r.prompt_tokens = prompt;
        r.decode_budget = 8;
        r.session_id    = "session " + std::to_string(next_id++);
        return r;
    }

    // Runs `use` with an engine and returns the engine's results
    engine_result run(int32_t max_shared_prefixes, int32_t prefill_rows, const std::function<void(engine &)> & use,
                      std::function<hpx::future<void>(session_part)> part_sink = {}) {
        const std::vector<waiting_request> none;
        engine_options opts;
        opts.lib.ctx                 = ctx;
        opts.lib.vocab               = llama_model_get_vocab(llama_get_model(ctx));
        opts.lib.n_vocab             = llama_vocab_n_tokens(opts.lib.vocab);
        opts.lib.batch_capacity      = static_cast<int32_t>(llama_n_batch(ctx));
        opts.lib.n_seq_max           = n_sequences;
        opts.lib.initial_idle_slots  = n_sequences;
        opts.lib.keep_alive          = true;
        opts.lib.prefill_budget_rows = prefill_rows;
        opts.lib.max_shared_prefixes = max_shared_prefixes;
        opts.lib.part_sink           = std::move(part_sink);
        opts.preload.waiting_queue   = &none;
        if (!stop_after.empty()) {
            opts.gate_test.release_iter_set.insert(stop_after.begin(), stop_after.end());
            opts.gate_test.max_decode_iters = stop_after.back();
        }

        engine eng(std::move(opts));
        stops.clear();
        for (const int32_t i : stop_after) stops.push_back(eng.register_external_release_iter(i));
        stop_after.clear();
        hpx::future<void> running = hpx::async([&] { eng.run(); });
        // the engine has to end before it is destroyed, also if a check fails
        std::exception_ptr failed;
        try {
            use(eng);
        } catch (...) {
            failed = std::current_exception();
            stops.clear();  // or the engine would wait there forever
        }
        eng.request_shutdown();
        running.get();
        if (failed) std::rethrow_exception(failed);

        const engine_result & r = eng.result();
        if (!r.error.empty() || r.decode_failures != 0) throw std::runtime_error("the engine failed: " + r.error);
        if (!r.residual_kv_ok) throw std::runtime_error("cells are left: " + r.residual_kv_error);
        return r;
    }

    // One after the other, or all at once. Without `end`, the sessions stay in
    // their sequences.
    std::vector<uint64_t> ask(engine & eng, const std::vector<tokens> & prompts, bool at_once, bool end) {
        std::vector<submit_handle> handles;
        std::vector<uint64_t>      hashes;
        std::vector<std::string>   sessions;
        const auto finish = [&](size_t i) {
            const request_result r = handles[i].result.get();
            if (r.status != request_status::completed) throw std::runtime_error("a request didn't complete");
            hashes.push_back(r.hash);
            if (end) eng.end_session(sessions[i]).get();
        };
        for (const tokens & p : prompts) {
            struct submit_request r = request(p);
            sessions.push_back(r.session_id);
            handles.push_back(eng.submit_request(std::move(r)));
            if (!at_once) finish(handles.size() - 1);
        }
        if (at_once) {
            for (size_t i = 0; i < handles.size(); i++) finish(i);
        }
        return hashes;
    }
};

void check(bool ok, const std::string & what) {
    if (!ok) throw std::runtime_error(what);
}

void check_counts(const engine_result & r, int32_t kept, int32_t admitted, const std::string & what) {
    fprintf(stdout, "%s: %d kept, %d requests with %lld tokens of them\n", what.c_str(), r.shared_prefixes_kept_count,
            r.shared_prefix_admitted_count, static_cast<long long>(r.shared_prefix_tokens));
    check(r.shared_prefixes_kept_count == kept,
          what + ": " + std::to_string(kept) + " shared beginnings should have been kept");
    check(r.shared_prefix_admitted_count == admitted,
          what + ": " + std::to_string(admitted) + " requests should have started with one");
}

void run_cases(smoke & s) {
    const std::vector<tokens> first = {
        s.prompt(first_kind, "How warm was it in Rome on the 3rd of May?"),
        s.prompt(first_kind, "Was it warmer in Oslo or in Dublin on the 1st of June?"),
        s.prompt(first_kind, "What was the temperature in Vienna yesterday?"),
        s.prompt(first_kind, "How warm was it in Athens and in Lisbon a week ago?"),
    };
    const std::vector<tokens> second = {
        s.prompt(second_kind, "How much rain was there in Seoul on the 3rd of May?"),
        s.prompt(second_kind, "How warm was it in Hanoi and in Delhi yesterday?"),
        s.prompt(second_kind, "Was there rain in Osaka?"),
    };
    const size_t shared = common_prefix_length(first[0], first[1]);
    const size_t other  = common_prefix_length(first[0], second[0]);
    check(other >= shared_prefixes::min_tokens && shared >= other + shared_prefixes::min_tokens,
          "the texts of this test have too few tokens in common");

    std::vector<uint64_t> alone, alone_second;
    engine_result r = s.run(0, 0, [&](engine & eng) {
        alone        = s.ask(eng, first, false, true);
        alone_second = s.ask(eng, second, false, true);
    });
    check_counts(r, 0, 0, "without the option");

    // The sessions end at once, so only the tokens of the first request are
    // left: the second one computes the beginning again and keeps it.
    r = s.run(2, 0, [&](engine & eng) {
        check(s.ask(eng, first, false, true) == alone, "one after the other: other tokens");
    });
    check_counts(r, 1, 2, "one after the other");
    check(r.shared_prefix_tokens >= static_cast<int64_t>(2 * (shared - shared % session_tile)),
          "one after the other: too few tokens shared");

    // The first session is still in its sequence: the second request gets the
    // beginning from there.
    r = s.run(2, 0, [&](engine & eng) {
        check(s.ask(eng, first, false, false) == alone, "sessions that stay: other tokens");
    });
    check_counts(r, 1, 3, "sessions that stay");

    // One computes the beginning, also in small pieces, and the others wait.
    // They can arrive one by one, but never before the first.
    for (const int32_t rows : { 0, 32 }) {
        r = s.run(2, rows, [&](engine & eng) {
            check(s.ask(eng, first, true, true) == alone, "at once: other tokens");
        });
        check_counts(r, 1, 3, rows == 0 ? "at once" : "at once, in small pieces");
    }

    // The second kind begins as the first one does, but only a part is the same
    r = s.run(2, 0, [&](engine & eng) {
        check(s.ask(eng, first, false, true) == alone, "two kinds: other tokens for the first");
        check(s.ask(eng, second, false, true) == alone_second, "two kinds: other tokens for the second");
    });
    check_counts(r, 2, 5, "two kinds");

    // Only one is kept, so the kinds take it from each other
    r = s.run(1, 0, [&](engine & eng) {
        for (int i = 0; i < 2; i++) {
            check(s.ask(eng, first, false, true) == alone, "a limit of one: other tokens for the first");
            check(s.ask(eng, second, false, true) == alone_second, "a limit of one: other tokens for the second");
        }
    });
    check(r.shared_prefixes_kept_count >= 2 && r.shared_prefix_admitted_count >= 4, "a limit of one: not used");

    // The request that computes the beginning is cancelled while others wait
    // for it: one of them computes it instead. The others arrive after its
    // first 16 tokens, and the cancel an iteration later.
    s.stop_after = { 1, 2 };
    r = s.run(2, 16, [&](engine & eng) {
        submit_handle cancelled = eng.submit_request(s.request(first[0]));
        s.stops[0].release_future.get();
        std::vector<submit_handle> others;
        for (size_t i = 1; i < first.size(); i++) others.push_back(eng.submit_request(s.request(first[i])));
        s.stops[0].ack_promise.set_value();
        s.stops[1].release_future.get();
        eng.cancel_request(cancelled.token);
        s.stops[1].ack_promise.set_value();
        const request_result c = cancelled.result.get();
        check(c.status == request_status::cancelled && c.n_decoded == 0, "after a cancel: it came too late");
        for (size_t i = 0; i < others.size(); i++) {
            const request_result o = others[i].result.get();
            check(o.status == request_status::completed && o.hash == alone[i + 1], "after a cancel: other tokens");
        }
    });
    check_counts(r, 1, 2, "after a cancel");

    // The engine fails while a request waits for the beginning: that one gets
    // the error, too
    s.stop_after = { 1, 2 };
    bool failed  = false;
    try {
        s.run(2, 16, [&](engine & eng) {
            submit_handle computing = eng.submit_request(s.request(first[0]));
            s.stops[0].release_future.get();
            submit_handle waiting = eng.submit_request(s.request(first[1]));
            s.stops[0].ack_promise.set_value();
            s.stops[1].release_future.get();
            s.stops[1].ack_promise.set_exception(std::make_exception_ptr(std::runtime_error("stopped by the test")));
            for (submit_handle * h : { &computing, &waiting }) {
                std::string error;
                // also if it never comes: ending this function ends the engine
                check(h->result.wait_for(std::chrono::seconds(60)) == hpx::future_status::ready,
                      "a failed engine: a request got nothing");
                try {
                    h->result.get();
                } catch (const std::exception & e) {
                    error = e.what();
                }
                check(error.find("stopped by the test") != std::string::npos, "a failed engine: no error, but: " + error);
            }
        });
    } catch (const std::exception & e) {
        // from the check of the engine's result
        failed = std::string(e.what()).find("the engine failed") == 0;
        if (!failed) throw;
    }
    check(failed, "a failed engine: it has no error");
    fprintf(stdout, "a failed engine: the waiting request got the error\n");

    // The same prompt in different sessions
    r = s.run(2, 0, [&](engine & eng) {
        check(s.ask(eng, { first[0], first[0], first[0] }, false, true) == std::vector<uint64_t>(3, alone[0]),
              "the same prompt: other tokens");
    });
    check_counts(r, 1, 1, "the same prompt");

    // A conversation that grows, without a session: its history isn't kept
    r = s.run(2, 0, [&](engine & eng) {
        tokens history = first[0];
        for (int i = 0; i < 3; i++) {
            struct submit_request turn = s.request(history);
            turn.session_id.clear();
            check(eng.submit_request(std::move(turn)).result.get().status == request_status::completed,
                  "a growing conversation: a request didn't complete");
            history.insert(history.end(), second[0].begin(), second[0].begin() + 80);
        }
    });
    check_counts(r, 0, 0, "a growing conversation");

    // A session begins anew with the prompt of a kind that is kept. A store
    // has other tokens of the session at these positions, so the engine has to
    // send them again.
    std::vector<std::pair<uint32_t, uint32_t>> sent;
    hpx::spinlock                              sent_lock;
    r = s.run(2, 0, [&](engine & eng) {
        const auto ask_same = [&](const tokens & p) {
            struct submit_request turn = s.request(p);
            turn.session_id = "the same";
            return eng.submit_request(std::move(turn)).result.get().hash;
        };
        ask_same(tokens(second[0].rbegin(), second[0].rend()));
        s.ask(eng, { first[0], first[1] }, false, true);
        check(ask_same(first[2]) == alone[2], "a session that begins anew: other tokens");
    }, [&](session_part part) {
        if (part.header.session_id == "the same") {
            std::lock_guard<hpx::spinlock> l(sent_lock);
            sent.emplace_back(part.header.from, part.header.to);
        }
        return hpx::make_ready_future();
    });
    check_counts(r, 1, 1, "a session that begins anew");
    check(sent.size() == 2 && sent[1].first == 0 && sent[1].second >= first[2].size(),
          "a session that begins anew: its parts don't begin at 0");
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc != 3 || std::string(argv[1]) != "--model") {
        fprintf(stderr, "usage: %s --model <path>\n", argv[0]);
        return 2;
    }

    trace::init();
    if (!hpx_runtime::start_once(/*os_threads=*/4)) return 1;
    common_init();
    llama_backend_init();

    int             rc    = 1;
    smoke           s;
    llama_model *   model = llama_model_load_from_file(argv[2], llama_model_default_params());
    if (model != nullptr) {
        llama_context_params params = llama_context_default_params();
        params.n_ctx                = 4096;
        params.n_batch              = 1024;
        params.n_seq_max            = n_sequences;
        params.n_threads            = 4;
        params.n_threads_batch      = 4;
        s.ctx                       = llama_init_from_model(model, params);
    }
    if (s.ctx == nullptr) {
        fprintf(stdout, "HPX_SHARED_PREFIX_SMOKE: FAIL: the model can't be loaded\n");
    } else {
        try {
            run_cases(s);
            fprintf(stdout, "HPX_SHARED_PREFIX_SMOKE: ALL_COMPLETED\n");
            rc = 0;
        } catch (const std::exception & e) {
            fprintf(stdout, "HPX_SHARED_PREFIX_SMOKE: FAIL: %s\n", e.what());
        }
    }
    fflush(stdout);
    if (s.ctx != nullptr) llama_free(s.ctx);
    if (model != nullptr) llama_model_free(model);
    llama_backend_free();
    hpx_runtime::stop();
    return rc;
}
