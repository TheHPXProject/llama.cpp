// engine_import_beside_steps_smoke.cpp: sessions imported into a KV cache in
// tiles while the engine goes on with other requests.
//
// Engine A computes the sessions s0 to s3 and keeps what its part_sink gets.
// Engine B has two sequences, the same sinks, and a hook that holds imports
// before they write:
//   1. s0's import is held. Meanwhile B computes a request of s1 and refuses
//      damaged parts. Another import of s0, a request that continues it, and
//      an export wait. Then the import goes on: the second one is refused, and
//      the request gives A's tokens without computing s0 again.
//   2. s2's import evicts a session without reading it back: the evict_sink
//      gets it, and the store has all of it.
//   3. Two held imports take both slots. A third one and a request wait for
//      them, and all four get done.
//   4. A write that fails: the import fails, and the slot is free again.
//   5. end_session during a held import: the import and an export that waits
//      for it fail, and the next import of the session works.
//   6. An import while another request computes many tokens: these are the
//      same as without it, and so is the imported session's reply.
//   7. An evicted session is computed again instead of imported: B sends only
//      what is new. Another time the session's tokens differ in the middle: B
//      sends it from there, and the session with these parts can be imported.
//   8. A session has two slots, as its new prompt has little in common with
//      the old one. What B sends fits what the store has, also after the old
//      slot was evicted.
//   9. An import evicts a session whose last part is still being sent: the
//      import and another request don't wait for that. The eviction is reported
//      after the part, and says whether the store has the whole session.
//  10. s0's part is read, and the task that does it is held. Meanwhile B
//      computes a request of s1, and evicts s1 for s2, although s0 is older.
//      A request and an export of s0 wait. The part is the one A sent. Another
//      time s0 ends meanwhile: its slot is free only after that, and a new
//      session with its name computes what it did before. Then both slots are
//      read: a request and an import wait for them. A part that can't be read
//      is sent with the next one.
//  11. The engine is stopped during a held import: it waits for the import and
//      for a request of that session. The same while a part is read.
//
// Needs a device that keeps the KV cache in tiles: see
// engine_session_parts_after_step_smoke.cpp for --tiles 1 and --tiles f16.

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
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using tokens_t = std::vector<llama_token>;

void emit_fail(const std::string & reason) {
    std::fprintf(stdout, "HPX_IMPORT_BESIDE_STEPS_SMOKE: FAIL: %s\n", reason.c_str());
    std::fflush(stdout);
}

void check(bool ok, const std::string & what) {
    if (!ok) throw std::runtime_error(what);
}

submit_request build(int32_t rid, const tokens_t & prompt, const std::string & session, int32_t budget) {
    submit_request req;
    req.request_id    = rid;
    req.prompt_tokens = prompt;
    req.decode_budget = budget;
    req.want_stream   = false;
    req.session_id    = session;
    return req;
}

tokens_t concat(tokens_t a, const tokens_t & b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

// What an engine has sent: the parts of each session, and the evictions
struct store {
    hpx::spinlock                                     lock;
    std::map<std::string, std::vector<session_part>> parts;
    std::vector<std::pair<std::string, bool>>         evicted;
    hpx::shared_future<void>                          sending;  // parts take until then, and fail with it
    int32_t                                           lost = 0;
    int32_t                                           started = 0;  // parts that were given to the sink

    // copies of a session's parts
    std::vector<session_part> of(const std::string & session) {
        std::lock_guard<hpx::spinlock> l(lock);
        std::vector<session_part>      copies;
        for (const session_part & p : parts[session]) copies.push_back(session_part_copy(p));
        return copies;
    }
    size_t evictions() {
        std::lock_guard<hpx::spinlock> l(lock);
        return evicted.size();
    }
};

// What the next imports have to wait for before they write
struct gates {
    hpx::spinlock                        lock;
    std::deque<hpx::shared_future<void>> next;

    void wait() {
        hpx::shared_future<void> gate;
        {
            std::lock_guard<hpx::spinlock> l(lock);
            if (next.empty()) return;
            gate = next.front();
            next.pop_front();
        }
        gate.get();
    }
    // whether all of them were taken
    bool taken() {
        std::lock_guard<hpx::spinlock> l(lock);
        return next.empty();
    }
    void add(hpx::shared_future<void> gate) {
        std::lock_guard<hpx::spinlock> l(lock);
        next.push_back(std::move(gate));
    }
};

engine_options options(llama_context * ctx, const llama_vocab * vocab, std::vector<waiting_request> * waiting,
                       store & to, gates & gate, gates & reads) {
    engine_options opts;
    opts.lib.ctx                    = ctx;
    opts.lib.vocab                  = vocab;
    opts.lib.n_vocab                = llama_vocab_n_tokens(vocab);
    opts.lib.batch_capacity         = 512;
    opts.lib.n_seq_max              = 2;
    opts.lib.initial_idle_slots     = 2;
    opts.lib.keep_alive             = true;
    opts.lib.part_sink              = [&to](session_part part) {
        hpx::shared_future<void> sending;
        {
            std::lock_guard<hpx::spinlock> l(to.lock);
            sending = to.sending;
            ++to.started;
        }
        if (sending.valid()) sending.wait();
        std::lock_guard<hpx::spinlock> l(to.lock);
        if (sending.valid() && sending.has_exception()) {
            ++to.lost;
            return hpx::make_exceptional_future<void>(std::runtime_error("the part got lost"));
        }
        std::vector<session_part> &    parts = to.parts[part.header.session_id];
        // the part replaces what the session had from its beginning on
        const uint32_t from = part.header.from;
        tokens_t       had;
        for (const session_part & p : parts) had = concat(had, session_part_tokens(p));
        if (from > had.size() || session_tokens_hash(had.data(), from) != part.header.prefix_hash) {
            ++to.lost;
            return hpx::make_exceptional_future<void>(std::runtime_error("the part doesn't fit"));
        }
        while (!parts.empty() && parts.back().header.from >= from) parts.pop_back();
        if (!parts.empty() && parts.back().header.to > from) parts.back() = session_part_head(parts.back(), from);
        parts.push_back(std::move(part));
        return hpx::make_ready_future();
    };
    opts.lib.evict_sink = [&to](std::string session, bool stored) {
        std::lock_guard<hpx::spinlock> l(to.lock);
        to.evicted.emplace_back(std::move(session), stored);
    };
    opts.preload.waiting_queue         = waiting;
    opts.gate_test.cancel_after        = -1;
    opts.gate_test.max_decode_iters    = 0;
    opts.gate_test.before_import_write = [&gate] { gate.wait(); };
    opts.gate_test.before_part_read    = [&reads] { reads.wait(); };
    return opts;
}

// The message of the exception that f holds
std::string error_of(hpx::future<void> f) {
    try {
        f.get();
    } catch (const std::exception & e) {
        return e.what();
    }
    return {};
}

bool wait_until(const std::function<bool()> & done) {
    for (int i = 0; i != 60000; ++i) {
        if (done()) return true;
        hpx::execution_base::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return false;
}

struct test {
    engine &                        a;
    engine &                        b;
    store &                         stored;
    store &                         sent;
    gates &                         gate;
    gates &                         reads;
    const std::vector<tokens_t> &   prompts;
    const tokens_t &                more;
    std::vector<tokens_t>           next;    // what continues each session
    std::vector<tokens_t>           reply;   // and A's reply to it
    std::vector<session_part>       first[4];
    int32_t                         rid      = 1;
    int32_t                         not_read = 0;

    static std::string name(size_t s) { return "s" + std::to_string(s); }

    hpx::future<request_result> start(engine & e, const tokens_t & prompt, const std::string & session,
                                      int32_t budget = 8) {
        return std::move(e.submit_request(build(rid++, prompt, session, budget)).result);
    }
    tokens_t ask(engine & e, const tokens_t & prompt, const std::string & session, int32_t budget = 8) {
        request_result r = start(e, prompt, session, budget).get();
        check(r.status == request_status::completed, "a request of " + session + " did not complete");
        return r.generated_tokens;
    }
    std::vector<session_part> copies_of(size_t s) const {
        std::vector<session_part> copies;
        for (const session_part & p : first[s]) copies.push_back(session_part_copy(p));
        return copies;
    }
    // The parts of a session for an import into B, whose store has them then
    std::vector<session_part> parts(size_t s) {
        std::lock_guard<hpx::spinlock> l(sent.lock);
        sent.parts[name(s)] = copies_of(s);
        return copies_of(s);
    }
    // B forgets the session, and so does its store
    void end_in_b(const std::string & session) {
        b.end_session(session).get();
        std::lock_guard<hpx::spinlock> l(sent.lock);
        sent.parts.erase(session);
    }
    void continues(size_t s) {
        check(ask(b, next[s], name(s)) == reply[s], name(s) + " goes on differently after its import");
    }

    void prepare() {
        for (size_t s = 0; s != prompts.size(); ++s) {
            const tokens_t said = ask(a, prompts[s], name(s));
            check(wait_until([&] { return !stored.of(name(s)).empty(); }), "a part of A did not arrive");
            first[s] = stored.of(name(s));
            next.push_back(concat(concat(prompts[s], said), more));
            reply.push_back(ask(a, next[s], name(s)));
        }
    }

    void steps_go_on() {
        hpx::promise<void> go;
        gate.add(go.get_future().share());
        hpx::future<void> held = b.import_parts("s0", parts(0));
        check(!ask(b, prompts[1], "s1").empty(), "no reply during an import");
        check(!held.is_ready(), "the import didn't wait");
        hpx::future<void>           second   = b.import_parts("s0", parts(0));
        hpx::future<session_part>   exported = b.export_range("s0", 0, first[0].back().header.to);
        hpx::future<request_result> request  = start(b, next[0], "s0");
        std::vector<session_part> damaged = parts(2);
        damaged.back().payload.back() ^= 1;
        check(!error_of(b.import_parts("s2", std::move(damaged))).empty(), "a damaged part was taken");
        check(!second.is_ready() && !exported.is_ready() && !request.is_ready(),
              "an operation or a request didn't wait for the session's import");
        go.set_value();
        held.get();
        check(error_of(std::move(second)).find("already exists") != std::string::npos,
              "a second import of the session was not refused");
        check(exported.get().header.to == first[0].back().header.to, "the export is not the session's");
        check(request.get().generated_tokens == reply[0], "s0 goes on differently after its import");
    }

    void evicts_to_store() {
        ask(b, prompts[1], "s1");  // both slots are in use
        const size_t before = sent.evictions();
        const session_import_times t = b.import_parts("s2", parts(2)).get();
        check(t.checked_us > 0 && t.engine_us > 0 && t.written_us > 0 && t.waited_us >= 0 && t.taken_over_us >= 0,
              "the import's times are missing");
        std::fprintf(stdout, "import in us: waited %lld, checked %lld, engine %lld, written %lld, taken over %lld\n",
                     static_cast<long long>(t.waited_us), static_cast<long long>(t.checked_us),
                     static_cast<long long>(t.engine_us), static_cast<long long>(t.written_us),
                     static_cast<long long>(t.taken_over_us));
        continues(2);
        check(wait_until([&] { return sent.evictions() > before; }), "no eviction was reported");
        std::lock_guard<hpx::spinlock> l(sent.lock);
        check(sent.evicted.back().second, "the store lacks a part of the evicted session");
    }

    void all_slots_taken() {
        hpx::promise<void>             go;
        const hpx::shared_future<void> going = go.get_future().share();
        for (const char * s : {"s0", "s1", "s2", "s3"}) end_in_b(s);
        gate.add(going);
        gate.add(going);
        hpx::future<void>           one     = b.import_parts("s0", parts(0));
        hpx::future<void>           two     = b.import_parts("s1", parts(1));
        hpx::future<void>           three   = b.import_parts("s2", parts(2));
        hpx::future<request_result> request = start(b, prompts[3], "s3");
        hpx::execution_base::this_thread::sleep_for(std::chrono::milliseconds(200));
        check(!one.is_ready() && !two.is_ready() && !three.is_ready() && !request.is_ready(),
              "an import or a request didn't wait for a slot");
        go.set_value();
        one.get();
        two.get();
        three.get();
        check(request.get().status == request_status::completed, "the request that waited did not complete");
    }

    void write_fails() {
        gate.add(hpx::make_exceptional_future<void>(std::runtime_error("no writing today")).share());
        for (const char * s : {"s0", "s1", "s2", "s3"}) end_in_b(s);
        check(error_of(b.import_parts("s0", parts(0))).find("no writing today") != std::string::npos,
              "the import doesn't report that writing failed");
        b.import_parts("s0", parts(0)).get();
        b.import_parts("s1", parts(1)).get();
        continues(0);
        continues(1);
    }

    void session_ends() {
        hpx::promise<void> go;
        for (const char * s : {"s0", "s1"}) end_in_b(s);
        gate.add(go.get_future().share());
        hpx::future<void> held = b.import_parts("s0", parts(0));
        check(wait_until([&] { return gate.taken(); }), "the import didn't get to writing");
        hpx::future<session_part> exported = b.export_range("s0", 0, 32);
        b.end_session("s0").get();
        check(!error_of(hpx::future<void>(std::move(exported))).empty(), "an export of an ended session did not fail");
        hpx::future<void> again = b.import_parts("s0", parts(0));
        again.get();
        go.set_value();
        check(!error_of(std::move(held)).empty(), "the import of an ended session did not fail");
        continues(0);
    }

    void same_tokens() {
        const tokens_t alone = ask(a, prompts[3], "long", 48);
        for (size_t s : {0, 1, 2}) {
            for (const char * ended : {"s0", "s1", "s2", "long"}) end_in_b(ended);
            hpx::future<request_result> request = start(b, prompts[3], "long", 48);
            b.import_parts(name(s), parts(s)).get();
            continues(s);
            check(request.get().generated_tokens == alone, "an import changes another request's tokens");
        }
    }

    // Asks B for the next reply of a session that was evicted, and returns the
    // part B sends then
    session_part_header computes_again(const tokens_t & prompt) {
        ask(b, prompts[1], "s1");
        ask(b, prompts[2], "s2");  // now neither slot has s0
        const auto last = [&] { return sent.of("s0").back().header; };
        const uint64_t before = last().header_checksum;
        ask(b, prompt, "s0");
        check(wait_until([&] { return last().header_checksum != before; }), "no part after computing again");
        return last();
    }

    void sends_what_is_new() {
        for (const char * s : {"s0", "s1", "s2", "long"}) end_in_b(s);
        ask(b, prompts[0], "s0");
        check(wait_until([&] { return !sent.of("s0").empty() && sent.of("s0").back().header.from == 0; }),
              "no part of the first step");
        const uint32_t end = sent.of("s0").back().header.to;
        check(computes_again(next[0]).from == end, "B sent again what the store had");

        tokens_t       changed = next[0];
        const uint32_t middle  = end / 2;
        changed[middle] = changed[middle] == changed[middle + 1] ? changed[middle + 2] : changed[middle + 1];
        const session_part_header h = computes_again(changed);
        check(h.from == middle, "a session that changed at " + std::to_string(middle) + " was sent from " +
                                    std::to_string(h.from));
        check(h.prefix_hash == session_tokens_hash(changed.data(), middle), "the part has the wrong prefix hash");

        // what the store has now is the session
        const std::vector<session_part> parts = sent.of("s0");
        tokens_t                        all;
        for (const session_part & p : parts) all = concat(all, session_part_tokens(p));
        const tokens_t                  continued = concat(all, more);
        for (const char * s : {"s0", "s1", "s2"}) end_in_b(s);
        {
            std::lock_guard<hpx::spinlock> l(sent.lock);
            for (const session_part & p : parts) sent.parts["s0"].push_back(session_part_copy(p));
        }
        b.import_parts("s0", sent.of("s0")).get();
        check(ask(b, continued, "s0") == ask(a, continued, "changed"), "the parts are not the session's");
    }

    void two_slots() {
        for (const char * s : {"s0", "s1", "s2", "s3"}) end_in_b(s);
        tokens_t other = prompts[0];
        other[5] = other[5] == other[6] ? other[7] : other[6];
        const auto sent_to = [&](const tokens_t & prompt) {
            check(wait_until([&] {
                tokens_t all;
                for (const session_part & p : sent.of("s0")) all = concat(all, session_part_tokens(p));
                return all.size() >= prompt.size() && std::equal(prompt.begin(), prompt.end(), all.begin());
            }), "the store doesn't have what was computed last");
        };
        ask(b, prompts[0], "s0");
        sent_to(prompts[0]);
        ask(b, other, "s0");  // in the other slot
        sent_to(other);
        ask(b, prompts[1], "s1");  // evicts the older one
        ask(b, prompts[2], "s2");  // and this the newer one
        ask(b, next[0], "s0");
        sent_to(next[0]);
    }

    // Whether the part arrives in the end or gets lost
    void evicts_while_sending(bool arrives) {
        for (const char * s : {"s0", "s1", "s2", "s3"}) end_in_b(s);
        hpx::promise<void> done;
        const auto sending = [&](hpx::shared_future<void> f) {
            std::lock_guard<hpx::spinlock> l(sent.lock);
            sent.sending = std::move(f);
        };
        const size_t before  = sent.evictions();
        const auto   started = [&] {
            std::lock_guard<hpx::spinlock> l(sent.lock);
            return sent.started;
        };
        sending(done.get_future().share());
        const int32_t parts_before = started();
        ask(b, prompts[0], "s0");
        // it isn't read any more
        check(wait_until([&] { return started() > parts_before; }), "no part after the step");
        ask(b, prompts[1], "s1");  // now s0 is the older one
        hpx::future<void> import = b.import_parts("s2", parts(2));
        const bool imported = wait_until([&] { return import.is_ready(); });
        const bool early    = sent.evictions() != before;
        if (arrives) {
            done.set_value();
        } else {
            done.set_exception(std::make_exception_ptr(std::runtime_error("no network")));
        }
        check(imported, "an import waits for the evicted session's part");
        import.get();
        check(!early, "an eviction was reported before its part was sent");
        check(wait_until([&] { return sent.evictions() > before; }), "no eviction was reported");
        sending({});
        {
            std::lock_guard<hpx::spinlock> l(sent.lock);
            check(sent.evicted.back() == std::make_pair(std::string("s0"), arrives),
                  arrives ? "the store lacks a part of the evicted session" : "a lost part was not reported");
        }
        continues(2);
    }

    void steps_go_on_while_reading() {
        for (const char * s : {"s0", "s1", "s2", "s3"}) end_in_b(s);
        hpx::promise<void> go;
        reads.add(go.get_future().share());
        const size_t before = sent.evictions();
        ask(b, prompts[0], "s0");
        check(wait_until([&] { return reads.taken(); }), "no part is read beside the steps");
        ask(b, prompts[1], "s1");
        ask(b, prompts[2], "s2");
        check(wait_until([&] { return sent.evictions() > before; }), "no eviction was reported");
        hpx::future<request_result> request  = start(b, next[0], "s0");
        hpx::future<session_part>   exported = b.export_range("s0", 0, first[0].back().header.to);
        ask(b, next[2], "s2");
        check(!request.is_ready() && !exported.is_ready(), "a request or an operation didn't wait for the reading");
        {
            std::lock_guard<hpx::spinlock> l(sent.lock);
            check(sent.evicted.back().first == "s1", "the session that is read was evicted");
        }
        check(sent.of("s0").empty(), "the part was not held");
        go.set_value();
        check(exported.get().payload == first[0].front().payload, "the export is not the session's");
        check(request.get().generated_tokens == reply[0], "s0 goes on differently after it was read");
        check(wait_until([&] { return !sent.of("s0").empty(); }), "the part did not arrive");
        check(sent.of("s0").front().payload == first[0].front().payload, "the part is not the one of A");
    }

    void session_ends_while_reading() {
        for (const char * s : {"s0", "s1", "s2", "s3"}) end_in_b(s);
        hpx::promise<void> go;
        reads.add(go.get_future().share());
        ask(b, prompts[0], "s0");
        check(wait_until([&] { return reads.taken(); }), "no part is read beside the steps");
        hpx::future<void> ended = b.end_session("s0");
        ask(b, prompts[1], "s1");
        ask(b, next[0], "s0");  // in the slot of s1, the only other one
        check(!ended.is_ready(), "the end didn't wait for the session's part");
        go.set_value();
        ended.get();
        // both slots can be used again
        ask(b, prompts[2], "s2");
        ask(b, prompts[3], "s3");
    }

    void all_slots_are_read() {
        for (const char * s : {"s0", "s1", "s2", "s3"}) end_in_b(s);
        hpx::promise<void>             go;
        const hpx::shared_future<void> going = go.get_future().share();
        reads.add(going);
        reads.add(going);
        ask(b, prompts[0], "s0");
        ask(b, prompts[1], "s1");
        hpx::future<void>           import  = b.import_parts("s2", parts(2));
        hpx::future<request_result> request = start(b, prompts[3], "s3");
        hpx::execution_base::this_thread::sleep_for(std::chrono::milliseconds(200));
        check(!import.is_ready() && !request.is_ready(), "a slot that is read was given away");
        go.set_value();
        import.get();
        check(request.get().status == request_status::completed, "the request that waited did not complete");
        continues(2);
    }

    void reading_fails() {
        for (const char * s : {"s0", "s1", "s2", "s3"}) end_in_b(s);
        reads.add(hpx::make_exceptional_future<void>(std::runtime_error("no reading today")).share());
        ask(b, prompts[0], "s0");
        ++not_read;
        check(wait_until([&] { return reads.taken(); }), "no part is read beside the steps");
        check(ask(b, next[0], "s0") == reply[0], "s0 goes on differently after it could not be read");
        check(wait_until([&] { return !sent.of("s0").empty(); }), "the next part did not arrive");
        check(sent.of("s0").front().header.from == 0, "the next part lacks the one that could not be read");
    }

    // The next request comes before the send of the part before is done
    void reading_fails_while_sending() {
        for (const char * s : {"s0", "s1", "s2", "s3"}) end_in_b(s);
        hpx::promise<void> done;
        const auto sending = [&](hpx::shared_future<void> f) {
            std::lock_guard<hpx::spinlock> l(sent.lock);
            sent.sending = std::move(f);
        };
        const auto started = [&] {
            std::lock_guard<hpx::spinlock> l(sent.lock);
            return sent.started;
        };
        sending(done.get_future().share());
        const int32_t parts_before = started();
        ask(b, prompts[0], "s0");
        check(wait_until([&] { return started() > parts_before; }), "no part after the step");
        reads.add(hpx::make_exceptional_future<void>(std::runtime_error("no reading today")).share());
        ask(b, next[0], "s0");
        ++not_read;
        const tokens_t all = concat(next[0], reply[0]);
        ask(b, all, "s0");
        done.set_value();
        sending({});
        const auto complete = [&] {
            const std::vector<session_part> parts = sent.of("s0");
            return parts.size() == 1 && parts[0].header.from == 0 && parts[0].header.to >= all.size();
        };
        check(wait_until(complete), "the next part doesn't start at 0");
    }

    // B has stopped when this returns
    void stops(hpx::future<void> & run) {
        hpx::promise<void> go;
        end_in_b("s0");
        gate.add(go.get_future().share());
        hpx::future<void>           held    = b.import_parts("s0", parts(0));
        hpx::future<request_result> request = start(b, next[0], "s0");
        check(wait_until([&] { return gate.taken(); }), "the import didn't get to writing");
        hpx::promise<void> read;
        end_in_b("s1");
        reads.add(read.get_future().share());
        ask(b, prompts[1], "s1");
        check(wait_until([&] { return reads.taken(); }), "no part is read beside the steps");
        b.request_shutdown();
        hpx::execution_base::this_thread::sleep_for(std::chrono::milliseconds(100));
        check(!run.is_ready(), "the engine didn't wait for the import");
        go.set_value();
        hpx::execution_base::this_thread::sleep_for(std::chrono::milliseconds(100));
        check(!run.is_ready(), "the engine didn't wait for the part that is read");
        read.set_value();
        run.get();
        held.get();
        check(request.get().generated_tokens == reply[0], "the request that waited goes on differently");
    }
};

}  // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    std::string tiles = "1";
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string arg = argv[i];
        if (arg == "--model") model_path = argv[i + 1];
        if (arg == "--tiles") tiles = argv[i + 1];
    }
    if (model_path.empty() || (tiles != "1" && tiles != "f16")) {
        std::fprintf(stderr, "usage: %s --model <path> [--tiles 1|f16]\n", argv[0]);
        return 2;
    }

    trace::init();
    if (!hpx_runtime::start_once(/*os_threads=*/4)) {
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

    model = llama_model_load_from_file(model_path.c_str(), llama_model_default_params());
    if (model == nullptr) return fail("model load failed");
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 1024;  // 512 for each of the two sequences
    cp.n_batch         = 512;
    cp.n_seq_max       = 2;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    cp.type_k          = tiles == "f16" ? GGML_TYPE_F16 : GGML_TYPE_BF16;
    cp.type_v          = cp.type_k;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;  // V isn't transposed
    if (tiles == "f16") cp.n_ubatch = 32;                // what the programs take
    ctx_a = llama_init_from_model(model, cp);
    ctx_b = llama_init_from_model(model, cp);
    if (ctx_a == nullptr || ctx_b == nullptr) return fail("context create failed");
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::vector<tokens_t> prompts;
    for (const char * topic : {"river", "fox", "mountain", "ship"}) {
        prompts.push_back(common_tokenize(vocab,
            std::string("The ") + topic + " is old, and many stories are told about the " + topic +
                ". Some of them are true. This is one of those, and it begins early in the morning, when the " +
                topic + " was still covered by fog and nobody was awake.",
            /*add_special=*/true, /*parse_special=*/false));
    }
    const tokens_t more = common_tokenize(vocab, " And then?", /*add_special=*/false, /*parse_special=*/false);

    std::vector<waiting_request> empty_a, empty_b;
    store stored, sent;
    gates none, gate, reads;
    try {
        engine a(options(ctx_a, vocab, &empty_a, stored, none, none));
        engine b(options(ctx_b, vocab, &empty_b, sent, gate, reads));
        check(b.kv_layout() && b.kv_layout()->tile != 0, "the KV cache isn't in tiles");

        hpx::future<void> run_a = hpx::async([&] { a.run(); });
        hpx::future<void> run_b = hpx::async([&] { b.run(); });
        // also after an exception, before the contexts are freed
        struct stop_engine {
            engine &            e;
            hpx::future<void> & run;
            ~stop_engine() {
                if (!run.valid()) return;
                e.request_shutdown();
                run.wait();
            }
        };
        const stop_engine stop_a{a, run_a};
        const stop_engine stop_b{b, run_b};

        test t{a, b, stored, sent, gate, reads, prompts, more, {}, {}, {}, 1, 0};
        const auto run = [](const char * what, const std::function<void()> & f) {
            f();
            std::fprintf(stdout, "%s: ok\n", what);
            std::fflush(stdout);
        };
        run("sessions of A", [&] { t.prepare(); });
        run("steps go on during an import", [&] { t.steps_go_on(); });
        run("an eviction goes to the store only", [&] { t.evicts_to_store(); });
        run("imports and requests wait for slots", [&] { t.all_slots_taken(); });
        run("a write that fails", [&] { t.write_fails(); });
        run("a session that ends", [&] { t.session_ends(); });
        run("the same tokens", [&] { t.same_tokens(); });
        run("only what is new is sent", [&] { t.sends_what_is_new(); });
        run("a session with two slots", [&] { t.two_slots(); });
        run("an eviction while a part is sent", [&] { t.evicts_while_sending(true); });
        run("an eviction while a part gets lost", [&] { t.evicts_while_sending(false); });
        run("steps go on while a part is read", [&] { t.steps_go_on_while_reading(); });
        run("a session that ends while it is read", [&] { t.session_ends_while_reading(); });
        run("all slots are read", [&] { t.all_slots_are_read(); });
        run("a part that can't be read", [&] { t.reading_fails(); });
        run("a part that can't be read while one is sent", [&] { t.reading_fails_while_sending(); });
        run("an engine that stops", [&] { t.stops(run_b); });

        const engine_result & r = b.result();
        check(r.resident_saves_as_tiles_count == 0, "an evicted session was read back");
        check(r.session_imports_beside_steps_count == 16,
              "imports beside the steps: " + std::to_string(r.session_imports_beside_steps_count));
        check(r.session_reuse_admitted_count >= 7,
              "sessions reused: " + std::to_string(r.session_reuse_admitted_count));
        check(sent.lost > 0 && r.session_parts_send_failed_count == sent.lost + t.not_read, "parts were lost");
        check(r.residual_kv_ok, "residual KV after teardown");
    } catch (const std::exception & e) {
        return fail(e.what());
    }
    std::fprintf(stdout, "HPX_IMPORT_BESIDE_STEPS_SMOKE: ALL_COMPLETED\n");
    std::fflush(stdout);
    return cleanup(0);
}
