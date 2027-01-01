// HPX continuous-batch engine class for the gate binary.
//
// Ownership boundary: exactly one HPX task per engine instance may
// touch llama.cpp mutable execution state (`llama_context`,
// `llama_batch`, `llama_decode`, `llama_memory_seq_*`,
// `llama_get_logits_ith`). The engine task is the one spawned via
// `hpx::async([&eng]{ eng.run(); })` in main; no other HPX task may
// call any engine method that mutates llama.cpp state.
//
// Public surface used by main + submitter, classified per M4a buckets
// (see engine_options below for the bucket definitions):
//   LIBRARY     — stable runtime API: `engine(engine_options)`, `run()`,
//                 `submit_request()`, `cancel_request()`,
//                 `request_shutdown()`, `result()`, `n_seqs()`.
//   GATE_COMPAT — temporary public compatibility methods used by the
//                 existing gate/preload harness; intended to move
//                 behind an adapter later: `take_futures()`,
//                 `take_admitted_futures()`,
//                 `take_admitted_stream_handoffs()`,
//                 `take_stream_receivers()`.
//   GATE_TEST   — deterministic gate/scripted-test hooks:
//                 `submit(arrival_msg)`,
//                 `register_external_release_iter(K)`.
// PRELOAD applies to ctor-time fields only (see engine_options).
//
// All private members (queues, the per-seq state vector, the
// admitted-handoff vector, the HPX inbox channel + staged deques,
// the release/ack barrier slots, the streaming receivers vector,
// the per-engine result struct, etc.) are declared here because
// they must be visible to compile any TU that constructs an
// `engine`; their definitions and the bodies of every method live
// in `engine.cpp`.

#pragma once

#include "device_sampler.h"
#include "kv_cache_access.h"
#include "session_parts.h"
#include "shared_prefixes.h"
#include "token_guesser.h"
#include "types.h"

#include "llama.h"

#include <hpx/hpx.hpp>
#include <hpx/lcos_local/channel.hpp>

#include <chrono>
#include <cstdint>
#include <deque>
#include <atomic>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// ---- engine_options ----------------------------------------------------
//
// Construction-time options for the engine, organized into three nested
// sub-structs that reify the M4a classification (LIBRARY / PRELOAD /
// GATE_TEST). The GATE_COMPAT bucket continues to apply to *methods*
// only — see the file-top public-surface comment.
//
//   lib       (library_options)   — stable runtime API surface a
//                                   submit_request consumer needs.
//   preload   (preload_options)   — ctor-time seeding for the gate /
//                                   preload harness (initial actives,
//                                   waiting queue, prompt borrows,
//                                   reuse + stream_all latches).
//                                   Meaningful only when the consumer
//                                   seeds work at construction time
//                                   (gate --n-active / --n-waiting /
//                                   prompt-file) or opts into preload-
//                                   only behavior (reuse_completed,
//                                   stream_all). Normal library users
//                                   go through
//                                   submit_request(want_stream=true)
//                                   instead.
//   gate_test (gate_test_options) — deterministic gate/test-only
//                                   plumbing (scripted cancel,
//                                   scripted release/ack barrier at
//                                   iter K, bounded max_decode_iters).
//                                   Not part of the library surface.
//
// Pointer fields (`lib.ctx`, `lib.vocab`, `preload.prompt_tokens`,
// `preload.waiting_queue`, `preload.per_active_prompt_tokens`) are
// *borrowed* — the engine stores either the pointer directly or a
// const-reference bound to `*ptr`, so the caller must keep the pointee
// alive for the engine's lifetime. Engine construction throws
// `std::invalid_argument` if any *required* pointer is null.
//   `lib.ctx`, `lib.vocab`         — always required (non-null).
//   `preload.waiting_queue` (M4b)  — optional. Null is treated as an
//                                    empty preloaded waiting queue.
//   `preload.prompt_tokens` (M4c)  — optional iff `preload.budgets` is
//                                    empty. Required (non-null) when
//                                    `preload.budgets` is non-empty,
//                                    because preloaded active requests
//                                    must be seeded with a shared
//                                    prompt.
//
// Value fields (`preload.budgets`, `gate_test.cancel_plan`,
// `gate_test.release_iter_set`) are copied into engine-owned storage
// during construction.
// The error of an import of a session that is already resident or active
// in the engine: the engine keeps its own cache of the session.
struct session_exists_error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct engine_options {
    // M4e: library bucket. Stable runtime API surface a submit_request
    // consumer needs. Required pointers (ctx, vocab) are validated in
    // the engine ctor and reported as
    // "engine_options::lib.ctx must be non-null" etc.
    struct library_options {
        llama_context *     ctx                = nullptr;
        const llama_vocab * vocab              = nullptr;
        int32_t             n_vocab            = 0;
        int32_t             batch_capacity     = 0;
        int32_t             n_seq_max          = 0;
        // M2f: count of additional seq slots reserved at engine startup
        // as an idle pool. Slots have ids
        // [budgets.size(), budgets.size() + initial_idle_slots) and
        // start done=true / decode_budget=0 / request_id=-1. They are
        // consumed by the admission step from `free_idle_` after
        // cancel-freed and completion-freed sources, allowing
        // submit_request to be admitted without any prior active
        // completion or cancellation. Default 0 preserves existing
        // behavior byte-for-byte. The engine ctor requires
        // `lib.n_seq_max >=
        //    preload.budgets.size() + lib.initial_idle_slots`.
        int32_t             initial_idle_slots = 0;
        // The most sequences that decode at the same time; 0 (default):
        // all of them. With session_id requests the other sequences hold
        // the KV of finished requests of their sessions, so that more
        // sessions keep their KV than requests decode together: set
        // n_seq_max to the requests that decode together plus the sessions
        // to keep, and max_active to the former. Admission (session reuse,
        // freed and idle slots, eviction) stops while max_active sequences
        // are active.
        int32_t             max_active         = 0;
        // M3a: long-running keep-alive mode. With keep_alive=false
        // (default) the decode loop exits as soon as no active seq,
        // waiting queue empty, and inbox empty — byte-identical to M2.
        // With keep_alive=true the engine remains in run() and
        // idle-waits on an HPX condition variable when there is no work
        // to do; it exits only when `engine::request_shutdown()` has
        // been called AND all work is drained. No new behavior unless
        // the caller opts in.
        bool                keep_alive         = false;
        // N2.7: placement-selected cooperativity yield in
        // pump_inbox_nonblocking(). Default true matches the legacy
        // behavior for every default-pool spawn site (gate without
        // --engine-pool, all existing engine smokes, hpx-server): the
        // yield is the foreign-thread → engine cooperativity point
        // that lets producer/cancel tasks make progress under
        // os_threads=1. When the caller spawns this engine on the
        // named HPX `engine` pool via hpx_runtime::async_on_engine
        // (i.e. start_once was called with enable_engine_pool=true),
        // set this to false: N2.6b/N2.6c proved that
        // hpx::this_thread::yield() on a single-PU named pool causes
        // a scheduler-livelock that prevents channel observation
        // from foreign-thread producers. The decision is made at the
        // spawn site (Layer 2 placement); the engine itself does not
        // query runtime placement state.
        bool                cooperative_yield_on_pump = true;
        // N3.1 (Exp 13): opt into control-plane responsiveness
        // timestamp collection on `request_result.t_admitted_us`,
        // `t_first_publish_us`, `t_complete_us`, and
        // `t_cancel_observed_us`. Default false matches every
        // existing call site (smokes, gate, hpx-server, M8 configs)
        // byte-for-byte: with the option off, no `steady_clock::now()`
        // calls are added on any hot engine path, and all four
        // request_result fields stay -1.
        // Set this true ONLY from the dedicated responsiveness
        // benchmark binary so existing gates do not pay extra clock
        // reads.
        bool                enable_responsiveness_timing = false;
        // Whether the device that computes the logits also picks the
        // tokens of greedy requests without a grammar, so that their
        // logits stay there (see device_sampler.h). Applies to requests
        // from submit_request and the waiting queue, not to the preloaded
        // ones. The context has to be created with n_outputs_max_per_seq =
        // 1 + max_guessed_tokens; the constructor throws
        // std::invalid_argument otherwise. If the output layer is on the
        // CPU, or the device can't do it, the engine picks the tokens
        // itself, as with false (default). Among tokens of
        // equal logits a device may take another one than the engine, which
        // takes the first. The first request in a sequence that doesn't
        // sample as the one before it there makes llama.cpp plan its graphs
        // again. llama.cpp also keeps more memory on the host then: two
        // floats and a token for each token of the vocabulary, for each
        // token that a batch asks for.
        bool                sample_on_device   = false;
        // How many tokens of a request the engine may guess in each step
        // (see token_guesser.h), 0 (default) for none. The model checks the
        // guesses in the same step as the token before them: it takes longer
        // with more tokens, but each right guess saves a step. The request
        // gets the tokens it would get without guesses, except that llama.cpp
        // may compute slightly different logits in batches of another size.
        // Applies to requests from submit_request and the waiting queue, not
        // to the preloaded ones. A request is also given guesses from the
        // replies to others, so its speed can tell something about those.
        // If the context sets n_outputs_max, it has to be at least
        // n_seq_max * (1 + max_guessed_tokens): llama.cpp ends the program
        // for a batch with more outputs, and the engine can't ask for it.
        // The constructor throws std::invalid_argument for a model whose
        // cache can't drop the last tokens (recurrent and hybrid ones). A
        // model with a sliding window needs a context with swa_full = true:
        // otherwise wrong guesses can push tokens out of the window that are
        // needed again once the guesses are dropped.
        int32_t             max_guessed_tokens = 0;
        // Whether requests with fewer guesses than others in the same step
        // get fillers, so that those with sequence ids next to each other have
        // equally many, if the batch has room for them. llama.cpp computes a batch in passes with as many
        // tokens of each sequence: without fillers, requests with 1, 4 and 2
        // tokens take three passes. A filler is a guess that nothing speaks
        // for. It is checked and dropped as the others, so what is said above
        // about the tokens and the outputs holds with fillers, too. Worth it on
        // a device that takes nearly as long for a few tokens as for many;
        // false (default) otherwise, as each filler is computed. Only steps
        // that take fewer passes with fillers get them, and none if the KV
        // cache is unified, as sequences with different numbers of tokens
        // share a pass then.
        bool                pad_guesses        = false;
        // Slice C: per-seq chunked-prefill row budget for the live-
        // admission build path (engine.cpp iter_build_batch). Default 0
        // means unbounded — the whole prompt is placed in the admission
        // iter, preserving current observable behavior (same smokes, same
        // b8 anchor, same streaming/cancel behavior, same diagnostics).
        // A value B > 0 caps each iter at B prompt rows for a given seq,
        // so a long prompt is prefilled across multiple iters; the seq
        // is not sampled until its prefill completes. Consulted ONLY in
        // the live-admission Path A; the preloaded whole-prompt path is
        // unchanged and ignores this. No server CLI/env surface in this
        // slice — set directly via engine_options. Values <= 0 are
        // treated as unbounded. See
        // docs/hpx/prefill_budget_policy_design.md §4.
        int32_t             prefill_budget_rows = 0;
        // How many beginnings that the prompts of different sessions have in
        // common the engine keeps, 0 (default) for none: for instance the
        // instructions and tools of each kind of agent. A request that gets
        // a sequence without anything of its own session then starts with a
        // copy of the longest kept beginning that fits its prompt, and only
        // the rest is computed. The engine finds them by comparing the
        // prompts (shared_prefixes.h): the first two requests with a common
        // beginning compute it, except that a request waits while another
        // one is just computing it, and so do those behind it in the queue.
        // Each takes as much memory on the host as its cells in the KV cache,
        // some 86 MB for 580 tokens of a 4B model, and can be as long as a
        // prompt. A session's own history doesn't count as a beginning.
        // Requests without a session_id that repeat their history can still
        // fill the places with it, if the template ends a prompt with tokens
        // that the next one doesn't have there, and so can requests of one
        // conversation with different session_ids: give all requests of a
        // conversation the same one.
        // end_session doesn't drop them: they and the tokens of the last
        // prompts stay until others take their place.
        // If more are needed, the one that wasn't used for the longest time
        // is dropped. The logits can differ slightly from those of a prompt
        // that was computed as a whole, as with other batches. Ignored if the
        // KV cache isn't a single plain one (kv_cache_access.h).
        int32_t             max_shared_prefixes = 0;
        // Where the parts of the sessions go. If set, the engine exports
        // what each request with a session_id added to its session's KV,
        // when the request completes: a part of the session's positions
        // [from, to), as export_range gives it, where `to` is the end of
        // the session's KV and `from` is where its tokens begin to differ
        // from those that were sent before. The part replaces what
        // part_sink had of the session from there on. Nothing is sent if
        // no token differs. This also holds for a session that was evicted
        // and is computed again, and the imported parts count as sent
        // after an import. So the engine keeps the tokens of each session
        // until end_session. part_sink has to refuse a part whose
        // prefix_hash isn't that of the tokens it has up to `from`, for
        // example because it dropped the session, or because another
        // engine went on with it. If the KV cache is in tiles and
        // keep_alive is set, another HPX task copies the part out of the
        // cache while the requests of other sessions go on. Until that is
        // done, the session isn't evicted, and its own requests and
        // operations wait, except for end_session. Otherwise the copy runs
        // on the engine task. The part is built on another HPX task and
        // handed to part_sink there. The parts of one session go to
        // part_sink in order: the next one only after the future returned
        // for the previous one is ready. If that future holds an
        // exception, the session's next part starts at 0. run() returns
        // after every part has gone to part_sink and its future is ready.
        // Empty (default): nothing is exported.
        std::function<hpx::future<void>(session_part)> part_sink;

        // Called with the session id of a resident session the engine has
        // evicted to make room for a request or an import: no sequence was
        // free, or the cells of a unified KV cache were taken. With a
        // part_sink, the engine first sends the part of the session that
        // part_sink hasn't accepted yet, and calls evict_sink once that
        // part's future is ready. `stored` says whether part_sink has
        // accepted all parts of the session; false without a part_sink, or
        // if a part or its export failed. The engine doesn't know whether
        // the parts were dropped again since.
        // Called on another HPX task, never on the engine task; run()
        // returns after every call has returned. Empty (default):
        // evictions aren't reported.
        std::function<void(std::string session_id, bool stored)> evict_sink;

        // Called after each step with what it did, for instance to count
        // the tokens while the requests are still running. Called on the
        // engine task, so that the next step waits for it: it has to be
        // short, and must not throw. A request that ends with the step can
        // have its result before. Applies to the steps for requests from
        // submit_request and the waiting queue, not to the first prompts of
        // the preloaded ones. Empty (default): nothing is reported, and the
        // clock isn't read for it.
        std::function<void(const step_report &)> step_sink;
    } lib;

    // M4e: preload bucket. Ctor-time seeding for the gate / preload
    // harness. submit_request-only consumers can leave these defaults
    // in place (null prompt_tokens, empty budgets, null waiting_queue,
    // null per_active_prompt_tokens, reuse_completed=false,
    // stream_all=false).
    struct preload_options {
        // M4c: optional iff `budgets` is empty. Null is allowed for
        // submit_request-only engines; the ctor rejects null whenever
        // `budgets` is non-empty (preloaded actives require a shared
        // prompt).
        const std::vector<llama_token> *      prompt_tokens = nullptr;
        std::vector<int32_t>                  budgets;
        // M4b: optional. Null is treated as an empty preloaded waiting
        // queue (no preloaded waiting requests). Normal library users
        // that only use submit_request() can leave this as nullptr.
        const std::vector<waiting_request> *  waiting_queue = nullptr;
        // M1d: optional per-active-seq prompt vectors. When non-null
        // and sized >= budgets.size(), the engine ctor seeds each
        // initial seq's prompt_tokens from the matching entry instead
        // of from the shared prompt_tokens borrow. When null (default),
        // the M1b shared-prompt seeding path is used and behavior
        // matches M1c byte-for-byte. Borrowed pointer — main must keep
        // the pointee alive for the engine's lifetime.
        const std::vector<std::vector<llama_token>> *
                                              per_active_prompt_tokens = nullptr;
        bool                                  reuse_completed = false;
        bool                                  stream_all      = false;
    } preload;

    // M4e: gate_test bucket. Deterministic gate/test-only plumbing
    // (scripted cancel, scripted release/ack barrier at iter K,
    // bounded max_decode_iters for the smoke shape). Not part of the
    // library surface; library consumers should leave these defaults
    // in place.
    struct gate_test_options {
        std::vector<int32_t> cancel_plan;
        int32_t              cancel_after     = -1;
        std::set<int32_t>    release_iter_set;
        int32_t              max_decode_iters = 0;
        // The save_resident call (counted from 0) that throws, to test
        // the rollback of an import; -1: none.
        int32_t              fail_resident_save = -1;
        // Called on the task that writes an import into the KV cache
        // beside the engine's steps, before it writes; may suspend, or
        // throw to let the import fail.
        std::function<void()> before_import_write;
        // The same for the task that reads a part for part_sink beside the
        // engine's steps, before it reads
        std::function<void()> before_part_read;
    } gate_test;
};

class engine {
public:
    // M4a: LIBRARY — stable engine construction.
    explicit engine(engine_options opts);

    // M4a: GATE_COMPAT — preloaded-actives future drain; future adapter target.
    // Pull the futures *before* scheduling run(). Called from main.
    // Returns the n_active "original" futures only; admitted-request
    // futures are created inside the engine task and collected via
    // take_admitted_futures() AFTER engine_fut.get().
    std::vector<hpx::future<request_result>> take_futures();

    // M4a: GATE_COMPAT — admitted-request future drain; future adapter target.
    // Live Admission Slice 3: drain the admitted-request futures the
    // engine produced. MUST be called from main only AFTER
    // engine_fut.get() returns — by that point every admitted promise
    // is already fulfilled, so each future is ready and the follow-on
    // hpx::wait_all in main is a no-op. The mutex matches the engine-
    // side push site; in practice both sides are sequenced by
    // engine_fut.get(), so contention is impossible.
    std::vector<hpx::future<request_result>> take_admitted_futures();

    // M4a: GATE_COMPAT — bulk admitted-stream handoff drain; future adapter target.
    // Streaming Slice 3: symmetric drain of the per-admission stream
    // handoff bundles. Called by main once per repeat, strictly AFTER
    // engine_fut.get() returns — by that point every admitted promise
    // is fulfilled and every receiver's channel has been closed by
    // close_stream(). The lock matches the engine-side push site and
    // is the same admitted_futures_mtx_ used for futures handoff; no
    // new lock is introduced. Returns an empty vector when --stream-all
    // is off or when no completion-freed admission fired.
    std::vector<admitted_stream_handoff> take_admitted_stream_handoffs();

    // M4a: GATE_COMPAT — preloaded per-seq stream-receiver drain; future adapter target.
    // Streaming Slice 8: pull the per-seq stream receivers collected at
    // engine construction time. Returns one receive_channel handle per
    // bound active seq (in seq_id order) when --stream-all is on; empty
    // when streaming is off. Main calls this once per repeat BEFORE
    // scheduling run(), the same way take_futures() works.
    std::vector<token_stream_receiver> take_stream_receivers();

    // M4a: GATE_TEST — scripted-arrival inbox push (engine-internal arrival_msg).
    // Live Admission Slice 6: async external arrival inbox push.
    // Called from the external submitter HPX task — never from the
    // engine task. Per Correction 1, this method is intentionally
    // read-only on engine_result: N1: it publishes a `submission`
    // inbox_msg onto the HPX inbox channel and emits a trace event.
    // Counters are bumped by the engine when it drains. Hard rule:
    // this body must not call any llama_* API. The grep gate in
    // main asserts that.
    void submit(arrival_msg msg);

    // M4a: LIBRARY — stable public submit API.
    // M2b: public submit API. Converts the public submit_request into
    // the engine-internal arrival_msg (with src=external and a fresh
    // engine-owned hpx::promise) and routes through the existing
    // submit(arrival_msg) inbox path. Returns a move-only handle
    // carrying the per-request HPX future. When req.want_stream is
    // true, the handle's `stream` member carries the receiver half of
    // a per-request HPX local channel; the engine moves the channel
    // object through the inbox into external_stream_channels_ and
    // then into the bound slot at admit_one (M2g). Safe to call from
    // any HPX task. Hard rule: this body must not call any llama_* API.
    // `struct submit_request` is an elaborated type specifier; it
    // disambiguates the parameter type from the enclosing member
    // function name (both spell `submit_request`).
    submit_handle submit_request(struct submit_request req);

    // M4a: LIBRARY — stable shutdown signal for keep-alive engines.
    // N1: publishes a `shutdown` inbox_msg onto the HPX inbox channel.
    // The engine task observes it during its next pump (inner-loop
    // predicate via inbox_has_pending, or outer-loop tail pump). Same
    // iteration-boundary semantics as before. Idempotent: multiple
    // shutdown messages are folded into the engine-task-only
    // staged_shutdown_ latch by stage_one(). Safe to call from any
    // HPX or foreign thread. Does not touch any llama_* state. When
    // `engine_options::lib.keep_alive` was false the method is
    // harmless (the engine exits naturally on work drain); when
    // keep_alive was true, the engine drains any active work at
    // iteration boundaries and then exits the decode loop cleanly.
    // Never interrupts a llama_decode in progress.
    void request_shutdown();

    // M4a: LIBRARY — stable public cancellation.
    // M3b/M3c: public cancellation. N1: publishes a `cancel_rid`
    // inbox_msg onto the HPX inbox channel. The engine task pumps
    // it into staged_cancel_rids_ at the next predicate-pump site;
    // drain_cancel_inbox() promotes the rid into
    // cancelled_request_ids_ at iteration boundaries and at the
    // outer-loop tail, then matches the rid against
    // (a) arrivals not yet drained from inbox_ — M3b queued path:
    //     drain_external_inbox short-circuits the queue push and
    //     fulfill_queued_cancelled resolves the promise + stream
    //     with status=cancelled, n_decoded=0, kv_cleared=false,
    //     admitted_at_iter=-1;
    // (b) waiting requests not yet admitted from
    //     waiting_queue_consumable_ — M3b queued path: same
    //     fulfill_queued_cancelled, but the rid is pulled from the
    //     queue inside apply_queued_cancellations;
    // (c) live non-done active seqs — M3c active path:
    //     apply_queued_cancellations sets
    //     seq.cancel_requested.store(true, release) under the
    //     engine task, and the existing iter-boundary
    //     cancel_should_observe → cancel_and_fulfill pipeline
    //     clears KV, closes the stream with reason=cancelled,
    //     pushes the slot onto free_due_to_cancel_, and fulfills
    //     the promise with status=cancelled. No interruption
    //     inside llama_decode — observation is iter-boundary only.
    // Cancel-before-submit is supported: rids that match no
    // current request are held in cancelled_request_ids_ until a
    // matching arrival drains. Idempotent (duplicate calls bump
    // cancel_request_duplicates), non-blocking, callable from any
    // HPX task. Hard rule: no llama_* call sites; no KV mutation;
    // promise/stream fulfillment happens strictly on the engine
    // task.
    void cancel_request(int32_t request_id);

    // M5a: LIBRARY — epoch-aware cancellation. Matches both
    // `tok.request_id` AND `tok.epoch` against the engine's
    // engine-task-owned `live_epoch_by_rid_` map. Behavior versus the
    // legacy rid-only overload:
    //   (a) rid currently live with matching epoch — routes to the
    //       existing M3 queued/active cancel pipeline, byte-identical
    //       to the legacy overload for the same request.
    //   (b) rid currently live with NON-matching epoch — stale token
    //       for an older incarnation. Bumps
    //       `engine_result::cancel_stale_epoch` and does NOT cancel
    //       the live request. Caller's stale handle observes whatever
    //       outcome the live request reaches naturally.
    //   (c) rid not currently live (already finalized, never
    //       submitted) — bumps `cancel_unknown_request_id`, identical
    //       to the legacy overload's behavior in the same case.
    // Idempotent: pushing a `(rid, epoch)` already present in the
    // engine-task-owned `cancelled_tokens_` set bumps
    // `cancel_request_duplicates`. Token-aware duplicate detection is
    // keyed by `(rid, epoch)` and is independent of the legacy
    // rid-only set — calling the legacy `cancel_request(rid)` does
    // NOT inhibit a subsequent token-aware cancel with the same rid,
    // and vice versa. Non-blocking, callable from any HPX task. Hard
    // rule: no llama_* call sites; no KV mutation; promise/stream
    // fulfillment happens strictly on the engine task at the existing
    // iter boundaries.
    void cancel_request(const cancel_token & tok);

    // M4a: GATE_TEST — scripted release/ack barrier at iter K.
    // Live Admission Slice 6: pre-run registration of a release+ack
    // barrier at decode iter K. Must be called once per watched K
    // BEFORE the engine task is scheduled (so the engine sees a
    // ready ack_future to .get() on at end of iter K). Returns the
    // matching release_future (for the submitter to await) and the
    // ack_promise (for the submitter to set_value() after pushing all
    // K-arrivals). The ack_promise is move-only and ownership transfers
    // out of the engine here.
    external_release_handle register_external_release_iter(int32_t K);

    // Copy a resident session's tokens and KV state out of the engine.
    // The session stays resident. The future holds an exception if the
    // session is not resident (unknown, evicted, or currently
    // decoding). Safe to call from any HPX or foreign thread; the
    // engine task does the copy between iterations.
    // This and the other session calls below fail at once once run() has
    // returned; those still queued then fail as run() returns.
    hpx::future<session_snapshot> export_session(std::string session_id);

    // Make a session resident from a snapshot taken by export_session.
    // The next request with the same session_id whose prompt extends
    // the snapshot's tokens prefills only the rest. Uses an idle slot,
    // or evicts the least recently used resident session, as admission
    // does. The future holds an exception, and the engine keeps
    // running, if the session already exists here, no slot is
    // available, or llama.cpp rejects the state. Requires slots created
    // through initial_idle_slots.
    hpx::future<void> import_session(session_snapshot snapshot);

    // The layout of this engine's KV cache, which the parts it exports have
    // and those it imports must have; none if it can't make parts. It doesn't
    // change, and any thread may ask. A store that has a session with another
    // layout can convert it (session_parts_with_layout).
    std::optional<session_kv_layout> kv_layout() const;

    // Session ranges (session_parts.h has the part format). Like the
    // calls above, these are safe from any thread and run on the engine
    // task between iterations.
    //
    // export_range: one part holding the session's tokens and KV state
    // for positions [from, to), every layer, K and V. The session stays
    // resident. The future holds an exception for an empty range, `to`
    // past the session's tokens, a session that is not resident here,
    // or a model the format does not support. export_range(id, 0, n)
    // holds the whole session. The engine task only copies the cells of
    // [from, to) out of the KV cache, so decoding waits for the size of
    // the range, not of the session; the part is built and checksummed
    // on another HPX task, in the caller's pool.
    hpx::future<session_part> export_range(std::string session_id,
                                           uint32_t from, uint32_t to);

    // begin_import: start rebuilding `session_id` from parts. `header`
    // is the header of its first part (or any of its parts); its model
    // id and KV layout must match this engine's. The session must not
    // exist here. Calling it again for a session that is no longer here
    // starts over.
    hpx::future<void> begin_import(std::string session_id,
                                   session_part_header header);

    // import_part: add the next part. The first part starts at 0 and
    // each one starts where the previous one ended. After every
    // accepted part the session is resident with all tokens imported so
    // far, so a request that extends them prefills only the rest.
    //
    // A part is refused, and the session here stays exactly as it was,
    // if: no import was begun for session_id; the part is for another
    // session; its model id or KV layout differs; it does not start
    // where the session ends (a gap or an overlap) or does not continue
    // the session's tokens; its size or a checksum is wrong; its format
    // version is unknown; the session changed here since the last part
    // (a request used it, or it was evicted); or a unified KV cache has
    // no room for it even after evicting inactive sessions. A session
    // that is already resident or active here gives a
    // session_exists_error. One exception: if
    // llama.cpp itself rejects a part that passed these checks and then
    // also the session's previous state, the session is evicted and the
    // error says so. Requires slots created through initial_idle_slots.
    hpx::future<void> import_part(std::string session_id, session_part part);

    // import_parts: begin_import with parts[0]'s header, then every part
    // in order, as one call. All parts are checked before any is loaded,
    // and they are loaded in one step.
    //
    // If the KV cache is in tiles with a stream for each sequence, and
    // keep_alive, part_sink, and evict_sink are set, the requests of other
    // sessions go on meanwhile: the engine only sets a slot aside, other
    // HPX tasks check the parts and write them, and then the session
    // becomes resident between two steps. The session evicted for it, if
    // any, is only in the store then, also if the import fails. An import
    // that finds all slots set aside for others waits for one of them.
    // Requests and operations of the session that are submitted meanwhile
    // wait until the import is done, except for end_session: it lets the
    // import and the operations fail. request_shutdown waits for running
    // imports, too. If run() ends because of an error, they fail.
    hpx::future<session_import_times> import_parts(
        std::string session_id, std::vector<session_part> parts);

    // end_session: the session is finished, and the engine forgets it. A
    // resident session's cells are freed at once, without sending its
    // tail to part_sink or evict_sink; no more parts of it are sent, and
    // an import begun for it is dropped. A request of the session that is
    // still running, or that was submitted before this call and hasn't
    // started yet, isn't kept resident when it ends. The future becomes
    // ready once the parts of the session already on their way have been
    // sent, so that whoever keeps them can drop them after it. A session
    // that isn't here is not an error. A request with the same session_id
    // submitted after this call starts a new session. The engine can't
    // tell two sessions with the same id apart: the caller doesn't end a
    // session again once it may have started a new one with that id.
    hpx::future<void> end_session(std::string session_id);

    // M4a: LIBRARY — stable engine entry point.
    // Sole entry point that touches llama_context / llama_batch /
    // llama_decode / llama_memory_seq_* / llama_get_logits_ith.
    // Designed to run inside exactly one HPX task per engine instance.
    void run();

    // M4a: LIBRARY — stable result / sizing accessors.
    const engine_result & result() const noexcept { return result_; }
    int32_t n_seqs() const noexcept {
        return static_cast<int32_t>(seqs_.size());
    }

private:
    bool clear_and_check(seq_state & seq, int32_t iter,
                         llama_memory_t mem);

    void publish_token(seq_state & seq, int32_t token_id);

    // Appends guesses for the sequences of the batch that get a token from it,
    // as far as there is room.
    void add_guesses(llama_batch & batch,
                     const std::vector<int32_t> & active_idx);

    // Adds fillers to the guesses of the sequences, which aren't in the batch
    // yet, where that saves a pass (lib.pad_guesses).
    void pad_guesses(const llama_batch & batch,
                     const std::vector<int32_t> & active_idx);

    // The next token of the sequence, from the given row of the batch. False
    // with result_.error set if there is none.
    bool pick_token(seq_state & seq, int32_t i_batch, llama_token & token);

    // Moves the sequence on by its first `right` guesses, and removes the
    // others from the cache. False with result_.error set if that fails.
    bool settle_guesses(seq_state & seq, std::size_t right, llama_memory_t mem);

    void close_stream(seq_state & seq, stream_close_reason reason);

    bool fulfill_promise(seq_state &     seq,
                         request_status  status,
                         int64_t         ttc_us);

    bool finalize_and_fulfill(seq_state & seq, int32_t iter,
                              llama_memory_t mem);

    bool cancel_should_observe(const seq_state & seq) const noexcept;

    bool cancel_and_fulfill(seq_state & seq, int32_t iter,
                            llama_memory_t mem);

    void drain_external_inbox(int32_t iter);

    // waiter_idx selects which entry of waiting_queue_consumable_ to bind
    // (0 == FIFO front, the unchanged free-queue-drain behavior).
    // prefill_start seeds prefill_cursor/pos_next so a reused resident
    // prefix [0, prefill_start) is kept and only the suffix is prefilled
    // (0 for a normal full prefill). skip_empty_kv_check bypasses the
    // empty-KV precondition for the resident-reuse path (the slot
    // intentionally still holds its prefix KV). B1 Slice 3.
    bool admit_one(int32_t              reuse_seq,
                   admission_source     src,
                   const char *         src_label,
                   int32_t              iter,
                   llama_memory_t       mem,
                   size_t               waiter_idx          = 0,
                   int32_t              prefill_start       = 0,
                   bool                 skip_empty_kv_check = false);

    // Whether the waiter at the front of the queue should wait, as an active
    // request is computing a beginning that both prompts have. If a sequence
    // has it already, it is kept in shared_prefixes_ first.
    bool wait_for_shared_prefix();

    // admit_one for a sequence without anything of the waiter's session: the
    // waiter at the front of the queue starts with a kept beginning if one
    // fits its prompt.
    bool admit_fresh(int32_t          reuse_seq,
                     admission_source src,
                     const char *     src_label,
                     int32_t          iter,
                     llama_memory_t   mem);

    // Keeps the first n tokens of a sequence for others. An error is only
    // traced: the prompts are computed as a whole then.
    void keep_shared_prefix(const seq_state &                seq,
                            const std::vector<llama_token> & tokens,
                            size_t                           n);

    // After a decode: keeps the beginnings that admit_fresh has asked for
    // (seq_state::share_prefix) and that are computed now
    void keep_computed_prefixes();

    // B1 Slice 3: linear scan for a resident slot whose session matches
    // `session_id`. Returns the seq_id (== slot index) of the most-recent
    // (max resident_lru) match, or -1 if none. No cross-session matching.
    int32_t find_resident_slot(const std::string & session_id) const;

    // B+1: same-session longest-common-prefix candidate. Scans resident
    // slots with the SAME resident_session_id, returns the seq_id with the
    // largest token-level LCP against `prompt` (tie-break: most-recent
    // resident_lru, then lowest seq_id), and writes that LCP length into
    // `matched_out`. Returns -1 (matched_out=0) if no same-session resident
    // has any common prefix. No cross-session matching.
    int32_t find_best_lcp_resident_slot(
        const std::string &              session_id,
        const std::vector<llama_token> & prompt,
        size_t &                         matched_out) const;

    // B1 Slice 4: linear scan for the inactive resident slot with the
    // SMALLEST resident_lru (the oldest). Returns its seq_id (== slot
    // index), or -1 if none. Only resident, completed (done) slots are
    // eligible — an active slot is never evictable.
    int32_t find_evictable_resident_slot() const;

    // B1 Slice 4: reclaim a resident slot: clear its KV
    // (llama_memory_seq_rm over the whole sequence), reset its residency
    // metadata, and push it onto free_idle_ for normal admission. Engine
    // task only; caller guarantees the slot is resident && inactive.
    void evict_resident_slot(int32_t seq_id, llama_memory_t mem);

    // A unified KV cache (one stream that all sequences share) has
    // cell_pool_ cells; 0 with a stream for each sequence, where a
    // sequence's cells don't depend on the others. Set at construction.
    uint32_t cell_pool_ = 0;

    // The cells a slot holds or has reserved in a unified cache: an active
    // slot its prompt and its whole decode budget, so that it never runs
    // out of cells while it decodes; an inactive resident slot the cells
    // of its KV; a free slot none.
    uint32_t cells_held(const seq_state & seq) const;

    // Makes room in a unified cache for the waiter at waiter_idx in the
    // queue, which is to be bound to slot `seq_id` (-1: a free slot): its
    // prompt and its decode budget have to fit beside what the other
    // slots hold. Evicts inactive resident slots, least recently used
    // first and never seq_id, until they fit (evict_to_store). False if
    // they don't fit even then: the waiter has to wait until active
    // slots finish. Always true with a stream for each sequence.
    bool make_room(size_t waiter_idx, int32_t seq_id, llama_memory_t mem);

    // The report of an eviction to evict_sink_, once `sent` is ready.
    struct eviction_report {
        std::string                        session_id;
        hpx::shared_future<void>           sent;
        std::shared_ptr<std::atomic<bool>> stored;
    };
    // What an import evicted: the evicted sessions, to put back if the
    // import fails, and their reports, made only once it succeeded.
    struct evicted_resident;
    struct import_evictions;

    // As make_room, for `need` cells of slot `seq_id` (-1: a free slot)
    // in all, those it holds already included. `why` names the cause in
    // the trace. False at once, without evicting, if `need` doesn't fit
    // beside the active slots even with every inactive resident session
    // gone. With `held` (an import), each victim is kept there instead
    // of being reported.
    bool make_room_for(uint64_t need, int32_t seq_id, llama_memory_t mem,
                       const char * why, import_evictions * held = nullptr);

    // Evicts an inactive resident slot (evict_resident_slot) after it has
    // sent the part of its session that part_sink_ hasn't accepted yet;
    // reports the eviction to evict_sink_ once that part is sent. Engine
    // task only.
    void evict_to_store(int32_t seq_id, llama_memory_t mem,
                        std::vector<eviction_report> * held = nullptr);
    void report_eviction(eviction_report r);
    std::function<void(std::string, bool)> evict_sink_;
    // what the current step has done so far, for step_sink_
    std::function<void(const step_report &)> step_sink_;
    step_report step_;
    // gate_test.fail_resident_save, and the save_resident calls so far
    int32_t fail_resident_save_ = -1;
    int32_t resident_saves_     = 0;
    // the eviction reports still running, waited for in wait_for_parts
    std::vector<hpx::shared_future<void>> eviction_reports_;

    // Whether another sequence may become active: always without
    // lib.max_active, otherwise while fewer than max_active_ sequences
    // are active (not done).
    bool may_admit() const;

    // M3b + M5a: staged-cancel → cancelled_request_ids_ /
    // cancelled_tokens_ transfer. Engine task only. N1: swaps
    // staged_cancel_rids_ and staged_cancel_tokens_ (already pumped
    // off the HPX inbox channel by inbox_has_pending() or the
    // outer-loop pump) into local deques, then folds every rid /
    // token into the engine-task-only sets (unordered_set / set:
    // duplicates collapse, bumping cancel_request_duplicates if
    // already present). Bumps cancel_request_calls once per drained
    // entry. No channel pump inside this function — pump happens
    // only at predicate sites, so cancels arriving on the channel
    // during this drain stay buffered until the next pump and are
    // observed only at the next cancel phase. No llama call sites;
    // no promise fulfillment here — see apply_queued_cancellations()
    // and the drain_external_inbox() arrival-side guard.
    void drain_cancel_inbox();

    // M3b/M3c: walk cancelled_request_ids_ and resolve each rid
    // against (1) waiting_queue_consumable_ — match removes the
    // entry, pulls promise + optional stream channel from
    // external_promises_ / external_stream_channels_, calls
    // fulfill_queued_cancelled, and erases rid from the set
    // (M3b queued path); (2) live non-done active seqs — sets
    // seq.cancel_requested.store(true, release) under the engine
    // task, bumps cancel_active_observed, emits trace, and erases
    // rid (M3c active path; the existing iter-boundary
    // cancel_should_observe → cancel_and_fulfill pipeline performs
    // the KV clear, stream close with reason=cancelled, and
    // promise fulfillment); (3) no match — leaves rid in the set
    // so a later arrival can still be resolved as queued
    // cancellation (cancel-before-submit). Engine task only. No
    // llama call sites; no KV mutation.
    void apply_queued_cancellations();

    // M3b: build a request_result with status=cancelled / n_decoded=0,
    // close the optional stream with reason=cancelled, and fulfill
    // the moved-in promise exactly once. Engine task only. Used by
    // both the drain-time arrival guard and apply_queued_cancellations
    // for the post-drain queue case. No llama call sites; no KV
    // mutation; no seq_state involved. Returns true on successful
    // set_value, false if set_value throws (the caller then stamps
    // result_.error per the existing fail-closed pattern).
    bool fulfill_queued_cancelled(
        int32_t                             request_id,
        int32_t                             decode_budget,
        hpx::promise<request_result>        promise,
        std::optional<token_stream_channel> channel,
        const char *                        from_label);

    // N5b: shutdown-aborted queued-request resolver. Engine task only.
    // Modeled on fulfill_queued_cancelled but resolves with status=
    // failed_reserved (shutdown-aborted queued work, NOT user
    // cancellation) and closes any queued stream with reason=error. No
    // KV touch, no llama API. Returns true on successful set_value,
    // false if set_value throws (caller stamps result_.error).
    bool fulfill_queued_shutdown_aborted(
        int32_t                             request_id,
        int32_t                             decode_budget,
        hpx::promise<request_result>        promise,
        std::optional<token_stream_channel> channel,
        const char *                        from_label);

    // N5b: drain ALL queued-but-unadmittable requests on shutdown.
    // Engine task only. For each entry in waiting_queue_consumable_,
    // moves its promise out of external_promises_ and any stream channel
    // out of external_stream_channels_, erases its live_epoch_by_rid_
    // entry, and resolves it via fulfill_queued_shutdown_aborted. Leaves
    // waiting_queue_consumable_ empty so the outer-tail shutdown break
    // can no longer be suppressed by a stranded queued request.
    void drain_waiting_queue_for_shutdown();

    // M2f: engine-task-only. N1: pumps the HPX inbox channel
    // non-blocking into the staged_* deques, then reports whether
    // any staged arrival is now visible. Non-const because the pump
    // mutates pending_msg_ and staged_arrivals_. Must NOT be called
    // from foreign/server threads — staged_* deques are unguarded
    // and accessed exclusively by run().
    bool inbox_has_pending();

    // N3.0: per-iter phase helpers extracted from run_body()'s
    // inner-while body. Engine task only. Call order each iter:
    //   P1  pump_inbox_nonblocking
    //   P2  drain_cancel_inbox
    //   P3  drain_external_inbox(iter)
    //   P4  apply_queued_cancellations
    //   P5  admission_eligible_count snapshot   (inline in run_body)
    //   P6  iter_observe_cancellations
    //   P7  iter_run_admissions
    //   P8  admission metrics + !any_active break (inline in run_body)
    //   P9  iter_build_batch
    //   P10 iter_run_decode
    //   P11 iter_sample_and_finalize
    //   P12 iter_fire_release_ack_barrier
    // Bodies are verbatim moves of the prior inline blocks. Helpers
    // return false / ok=false on bail; the orchestrator performs the
    // shared llama_batch_free + update_iterations + finalize_wall_ms
    // cleanup at each call site (matches the legacy bail pattern).
    struct iter_admission_result {
        int32_t admitted = 0;
        bool    ok       = true;
    };

    bool iter_observe_cancellations(int32_t iter, llama_memory_t mem);

    iter_admission_result iter_run_admissions(
        int32_t iter, llama_memory_t mem,
        size_t admission_eligible_count);

    int32_t iter_build_batch(int32_t iter, llama_batch & batch,
                             std::vector<int32_t> & active_idx);

    bool iter_run_decode(llama_batch & batch,
                         const std::vector<int32_t> & active_idx);

    bool iter_sample_and_finalize(
        int32_t iter,
        const std::vector<int32_t> & active_idx,
        llama_memory_t mem);

    bool iter_fire_release_ack_barrier(int32_t iter);

    void run_body();

    void finalize_wall_ms();

    // N1: HPX inbox protocol — engine-internal types and helpers.
    // inbox_msg is a tagged-union over the four producer kinds. It
    // is move-only (because arrival_msg is move-only) and travels
    // through hpx::lcos::local::channel<inbox_msg>. The type is a
    // private nested member so the wire format never leaks into
    // public engine headers.
    enum class inbox_msg_kind : uint8_t {
        submission   = 0,
        cancel_rid   = 1,
        cancel_token = 2,
        shutdown     = 3,
        session_op   = 4,
        import_done  = 5,
        read_done    = 6,
    };
    // One session export or import call.
    // What the engine task hands over for export_range: the state of the
    // cells [from, to) and what the part's header needs.
    struct range_state {
        std::string              session_id;
        std::vector<llama_token> tokens;  // the whole session's
        session_bytes            bytes;   // llama_state_seq_get_data_range
        session_part             tiles;   // instead of bytes, if the cache has tiles
        uint32_t                 from      = 0;
        uint32_t                 to        = 0;
        uint32_t                 n_head_kv = 0;
        uint64_t                 model_id  = 0;
        int64_t                  engine_us = 0;
        int32_t                  seq_id    = -1;
    };
    static session_part build_part(range_state r);
    enum class session_op_kind : uint8_t {
        export_session = 0,
        import_session = 1,
        export_range   = 2,
        begin_import   = 3,
        import_parts   = 4,
        end_session    = 5,
        import_beside  = 6,  // import_parts beside the engine's steps
    };
    // Parts of a session from its first token on that passed all checks but
    // those that need the engine, and their tokens
    struct checked_parts {
        std::vector<session_part> parts;
        std::vector<llama_token>  tokens;
        int64_t                   checked_us = 0;
    };
    static checked_parts check_all_parts(const std::string &       session_id,
                                         std::vector<session_part> parts);
    // Throws unless the parts are the next ones, from `end` on, of the session
    // whose tokens up to there have the hash, in the model and the layout of
    // the header that begin_import accepted. Returns where they end.
    static uint32_t check_parts(const std::string &               session_id,
                                const session_part_header &       header,
                                const std::vector<session_part> & parts,
                                uint32_t end, uint64_t hash);
    struct session_op_msg {
        // Declared here, defaulted in engine.cpp: clang does not see the
        // member initializers of a nested class before the enclosing
        // class is complete, so the implicit constructor would make
        // std::optional<session_op_msg>::emplace() unusable.
        session_op_msg();

        // export_session: session_id only; import_session: full state.
        session_snapshot               snapshot;
        std::string                    session_id;  // range calls
        session_part_header            header;      // begin_import
        std::vector<session_part>      parts;       // import_parts
        hpx::promise<session_snapshot> exported;        // export_session
        hpx::promise<range_state>      range_exported;  // export_range
        hpx::promise<void>             done;            // all other kinds
        hpx::promise<session_import_times> imported;    // import_parts()
        hpx::future<checked_parts>     checked;         // import_beside
        // end_session: how many arrivals were staged before it
        size_t                         arrivals_before = 0;
        int64_t                        asked_us = 0;    // import_parts()
        uint32_t                       from = 0;    // export_range
        uint32_t                       to   = 0;    // and import_beside
        uint32_t                       n_parts = 0;    // import_beside
        session_op_kind                kind = session_op_kind::export_session;
        bool                           begin = false;  // import_parts: begin first
    };
    // An import from parts in progress: what begin_import accepted and
    // how many tokens are in place.
    struct pending_import {
        session_part_header header;
        uint32_t            end = 0;
    };
    // An import that other tasks write into the KV cache while the engine
    // goes on: written becomes ready after the engine was sent an
    // import_result with the same id.
    struct running_import {
        session_part_header  header;
        session_import_times times;
        hpx::promise<session_import_times> done;
        hpx::future<void>    written;
        uint32_t            n_parts = 0;
        uint32_t            end     = 0;
        int32_t             seq_id  = -1;  // the slot set aside
        bool                ended   = false;  // by end_session
    };
    struct import_result {
        import_result();  // for the reason given in session_op_msg

        uint64_t                 id         = 0;
        int64_t                  checked_us = 0;
        int64_t                  written_us = 0;
        int64_t                  ready_us   = 0;  // when it was written
        std::vector<llama_token> tokens;
        std::exception_ptr       error;
    };
    // The session that op is for
    static const std::string & session_of(const session_op_msg & op);
    // Whether an import of the session runs, or its cells are being read, or
    // an operation of it waits
    bool is_copying(const std::string & session_id) const;
    // Whether op can run only once a running import or read is done: one of
    // its own session, or any if op needs a slot and all are taken
    bool must_wait(const session_op_msg & op) const;
    // Takes the requests whose sessions are being copied out of the queue
    std::deque<waiting_request> take_requests_of_copies();
    // A session whose cells another task reads while the engine goes on. Its
    // slot keeps them until the engine was sent a read_done with the seq_id.
    struct running_read {
        std::string session_id;
        int32_t     seq_id = -1;
        bool        ended  = false;  // by end_session: then the slot is free
    };
    bool is_read(int32_t seq_id) const;
    // The slots that were read can be used again. True if there were any.
    bool finish_reads();
    void start_import(session_op_msg & op, llama_memory_t mem);
    // Makes the sessions of the imports that were written resident. True if
    // there were any: a request that waits for a slot may get one now.
    bool finish_imports(llama_memory_t mem);
    void finish_import(running_import & import, import_result & result,
                       llama_memory_t mem);
    // At the end of run(): waits for what is still being written, and fails
    // all imports that aren't done
    void stop_imports();
    // A resident session an import evicted, kept until the import is in
    // place.
    struct evicted_resident {
        // Its cells: one part if the cache gives them as tiles, which are
        // copied as they are, otherwise llama.cpp's state in kv, for which
        // a device with tiles has to convert all of them
        std::vector<session_part>     tiles;
        session_bytes                 kv;
        std::string                   session_id;
        std::vector<llama_token>      tokens;
        uint64_t                      lru     = 0;
        std::optional<pending_import> import;
        int32_t                       seq_id  = -1;
        llama_pos                     pos_max = -1;
        // whether it was evicted for cells
        bool                          for_cells  = false;
    };
    struct import_evictions {
        std::vector<evicted_resident> saved;
        std::vector<eviction_report>  reports;
    };
    evicted_resident save_resident(int32_t seq_id);
    std::optional<evicted_resident> evict_for_import(
        llama_memory_t mem, const char * what, const std::string & session_id,
        import_evictions & held);
    void restore_evicted(std::optional<evicted_resident> & victim,
                         llama_memory_t mem);
    // After a failed import: the sessions it evicted back in place, their
    // reports dropped. After a successful one: the reports made.
    void restore_import_evictions(import_evictions & held, llama_memory_t mem);
    void report_import_evictions(import_evictions & held);
    struct inbox_msg {
        std::optional<arrival_msg> arrival;        // valid iff k == submission
        ::cancel_token             token   = {};   // valid iff k == cancel_token
        std::optional<session_op_msg> session;     // valid iff k == session_op
        std::optional<import_result>  imported;    // valid iff k == import_done
        // the request if k == cancel_rid, the slot if k == read_done
        int32_t                    rid     = -1;
        inbox_msg_kind             k       = inbox_msg_kind::shutdown;
    };

    // pump_inbox_nonblocking: pull every channel message that is
    // currently ready into the staged_* deques. Engine-task-only.
    // Maintains the invariant that pending_msg_ is a valid future
    // for the next-not-yet-arrived message at function exit.
    void pump_inbox_nonblocking();

    // wait_inbox_blocking: park the engine HPX task on the channel
    // until at least one new message arrives, stage it, then drain
    // any follow-up ready messages. Engine-task-only. Replaces the
    // old condition_variable_any wait.
    void wait_inbox_blocking();

    // stage_one: route a single inbox_msg into the appropriate
    // staged_* deque (or set the staged_shutdown_ latch). Engine-
    // task-only.
    void stage_one(inbox_msg m);

    // Run every staged export/import, in arrival order. Called between
    // iterations, before admission, so an import is visible to a request
    // submitted after it. Engine-task-only. True if an import or a read
    // beside the steps is done; these come first.
    bool apply_session_ops(llama_memory_t mem);
    void fail_session_op(session_op_msg & op, std::exception_ptr err);
    session_snapshot export_resident(const std::string & session_id);
    void import_resident(session_snapshot snapshot, llama_memory_t mem);
    // The checks of export_range, and a range_state without the cells
    range_state range_of_resident(const std::string & session_id,
                                  uint32_t from, uint32_t to,
                                  llama_memory_t mem);
    range_state export_range_resident(const std::string & session_id,
                                      uint32_t from, uint32_t to,
                                      llama_memory_t mem);
    void begin_import_resident(const std::string &         session_id,
                               const session_part_header & header);
    // Throws unless an import with this header can begin here
    void check_import(const std::string &         session_id,
                      const session_part_header & header);
    // the part of end_session on the engine task: what has to be sent of
    // the session before the call is done
    hpx::shared_future<void> end_resident(const std::string & session_id,
                                          size_t              arrivals_before,
                                          llama_memory_t      mem);
    void import_parts_resident(const std::string &       session_id,
                               std::vector<session_part> parts,
                               bool                      begin,
                               llama_memory_t            mem);
    // Helpers for the range calls; engine-task-only.
    bool session_exists_here(const std::string & session_id) const;
    void refuse_while_decoding(const std::string & session_id,
                               const char * what) const;
    session_bytes        seq_state_bytes(int32_t seq_id);
    session_seq_state    parse_own_state(const session_bytes & bytes);
    std::string          layout_mismatch(const session_kv_layout & layout) const;
    uint64_t             model_id();

private:
    llama_context *                  ctx_;
    const llama_vocab *              vocab_;
    int32_t                          n_vocab_;
    // M4c: held as a pointer (was a reference). May be null when
    // budgets_ is empty (submit_request-only engines); guaranteed
    // non-null whenever budgets_ is non-empty by the ctor guard.
    const std::vector<llama_token> * prompt_tokens_;
    std::vector<int32_t>             budgets_;
    int32_t                          batch_capacity_;
    std::vector<hpx::promise<request_result>> promises_;
    std::vector<seq_state>           seqs_;
    // lib.sample_on_device; empty: the engine picks all tokens
    std::optional<device_samplers>   device_samplers_;
    // lib.max_guessed_tokens
    int32_t                          max_guessed_tokens_;
    // lib.pad_guesses, if the KV cache has a stream for each sequence
    bool                             pad_guesses_ = false;
    token_guesser                    guesser_;
    // Live Admission Slice 3: cancel-freed-slot reuse queue. cancel_and_fulfill
    // appends to this after its KV clear succeeds. At the top of each decode
    // iter, the admission loop pops up to the snapshot count captured BEFORE
    // this iter's cancel-observation pass — that one-iter delay is what
    // produces admitted_at_iter == cancel_after + 1 for the smoke shape.
    std::deque<int32_t>              free_due_to_cancel_;
    // Live Admission Slice 2: capacity of the underlying llama_context
    // (== args.n_seqs). Used by the residual-KV-empty sweep so it
    // covers the not-yet-bound slots [n_active, n_seq_max).
    int32_t                          n_seq_max_      = 0;
    // lib.max_active; 0: no limit
    int32_t                          max_active_     = 0;
    // B1 Slice 2: engine-monotonic recency counter stamped onto
    // seq_state::resident_lru when a successful session_id completion is
    // kept resident. Starts at 1 (0 is the inert "never resident"
    // default). Only finalize_and_fulfill reads/advances it; no eviction
    // consumer exists yet.
    uint64_t                         resident_lru_next_ = 1;
    // Live Admission Slice 3: read-only handle to the construction-time
    // waiting queue. run_body() seeds waiting_queue_consumable_ from it
    // at each repeat. Engine consumes from the working copy only; the
    // const-ref handle is never mutated.
    const std::vector<waiting_request> * waiting_queue_ = nullptr;
    std::deque<waiting_request>      waiting_queue_consumable_;
    // Live Admission Slice 5: completion-freed-slot reuse queue. The
    // completion path (finalize_and_fulfill) pushes here AFTER its KV
    // clear succeeds, gated by --reuse-completed AND non-empty
    // waiting_queue_consumable_ (demand-gate). Admission consumes here
    // AFTER draining free_due_to_cancel_ so cancel-freed remains the
    // primary source when both are present.
    bool                             reuse_completed_ = false;
    std::deque<int32_t>              free_due_to_completion_;
    // M2f: initial-idle slot reuse queue. Populated in the ctor (and
    // re-seeded in run_body's per-repeat reset) with the seq_ids of
    // every idle slot allocated via engine_options::lib.initial_idle_slots.
    // Drained by the admission step AFTER free_due_to_cancel_ and
    // free_due_to_completion_, with no demand gate — idle slots have no
    // prior occupant to demand-pair against. Empty when
    // initial_idle_slots == 0, so existing gate runs are inert.
    std::deque<int32_t>              free_idle_;
    // Live Admission Slice 3: per-admission promise/future pairs created
    // inside the engine task. Main drains this after engine_fut.get()
    // returns; by that point every entry's promise is fulfilled, so a
    // follow-on wait_all is a no-op (design §11.3). The mutex is
    // defensive — the engine task is single-threaded and main reads
    // strictly after engine_fut.get() — but it makes the ordering
    // invariant explicit.
    std::vector<hpx::future<request_result>> admitted_futures_;
    // Streaming Slice 3: parallel per-admission stream handoff vector,
    // guarded by the SAME admitted_futures_mtx_ critical section that
    // already serializes admitted-future handoff. As of M4d that
    // primitive is hpx::spinlock; this is gate-local synchronization
    // around result handoff only, never around llama.cpp execution
    // state. Populated by admit_one when stream_all_ is on and
    // src == admission_source::completion_freed; drained by main via
    // take_admitted_stream_handoffs() strictly after engine_fut.get().
    std::vector<admitted_stream_handoff>     admitted_stream_handoffs_;
    // M4d: was std::mutex; swapped to hpx::spinlock to keep the
    // result-handoff synchronization HPX-native. Guards the same
    // gate-local result-handoff vectors as before; no behavior
    // change beyond the primitive type.
    hpx::spinlock                    admitted_futures_mtx_;
    // N1: HPX-native async inbox. Replaces the M3a/M3b/M5a
    // spinlock+cv+deque triad with a single move-only-capable HPX
    // local channel. Producers (submit, submit_request,
    // cancel_request rid/token, request_shutdown) publish typed
    // inbox_msg values into inbox_chan_; the engine task pumps the
    // channel into the engine-task-only staged_* deques at every
    // predicate-evaluation site (inbox_has_pending() and the outer-
    // loop tail). drain_external_inbox / drain_cancel_inbox swap
    // from staged_* into local deques without pumping, so cancels
    // arriving on the channel mid-arrival-drain stay buffered until
    // the next predicate pump — preserving the existing
    // iteration-boundary cancel-then-arrival phase order.
    //
    // pending_msg_ is the next-message future used by
    // pump_inbox_nonblocking / wait_inbox_blocking. Engine-task-
    // only; not accessed outside run().
    //
    // submit_publish_mtx_ is held briefly around the next_epoch_
    // bump AND the channel publish inside engine::submit_request().
    // This preserves M5a's "drain order matches epoch order"
    // invariant for concurrent same-rid submissions without
    // changing live_epoch_by_rid_ semantics. Other producers
    // (cancel rid/token, request_shutdown, engine::submit) do not
    // bump next_epoch_ and do not acquire this lock.
    hpx::lcos::local::channel<inbox_msg>            inbox_chan_;
    hpx::future<inbox_msg>                          pending_msg_;
    std::deque<arrival_msg>                         staged_arrivals_;
    std::deque<int32_t>                             staged_cancel_rids_;
    std::deque<cancel_token>                        staged_cancel_tokens_;
    bool                                            staged_shutdown_ = false;
    std::deque<session_op_msg>                      staged_session_ops_;
    // Session ranges, engine-task-only. model_id_ is computed on first use.
    std::unordered_map<std::string, pending_import> pending_imports_;
    // Imports beside the steps, engine-task-only: those being written by id,
    // the results that have arrived, and the operations that wait for them
    std::map<uint64_t, running_import>              running_imports_;
    std::deque<import_result>                       staged_import_results_;
    std::deque<session_op_msg>                      waiting_session_ops_;
    // the same for the slots whose cells are being read
    std::vector<running_read>                       running_reads_;
    std::vector<int32_t>                            staged_reads_done_;
    uint64_t                                        next_import_ = 0;
    std::function<void()>                           before_import_write_;
    std::function<void()>                           before_part_read_;

    // Set when run() ends; session operations sent later fail at once.
    // session_ops_mtx_ makes sending one and setting stopped_ exclusive,
    // so that one sent before is in the inbox for the final drain.
    std::atomic<bool> stopped_{false};
    hpx::spinlock     session_ops_mtx_;
    // Send a session operation to the engine task, or fail it if the
    // engine has stopped.
    void post_session_op(inbox_msg im);
    // Parts after each step (lib.part_sink), engine-task-only except for
    // the counters and the `failed` flags, which the sending tasks set.
    struct session_export {
        // Where these tokens of the session begin to differ from what
        // part_sink_ has
        uint32_t next_from(const std::vector<llama_token> & tokens);
        // part_sink_ has these tokens of the session, an import came from it
        void imported(const std::vector<llama_token> & tokens);

        // the tokens of the parts sent or imported last
        std::vector<llama_token>           sent;
        hpx::shared_future<void>           last;     // the previous send
        // Whether part_sink_ has all of the session up to the end of that
        // part, valid once last is ready. Each send has its own.
        std::shared_ptr<std::atomic<bool>> stored =
            std::make_shared<std::atomic<bool>>(true);
        // Whether the next part has to start at 0
        std::shared_ptr<std::atomic<bool>> failed =
            std::make_shared<std::atomic<bool>>(false);
    };
    std::function<hpx::future<void>(session_part)>  part_sink_;
    std::unordered_map<std::string, session_export> session_exports_;
    std::atomic<int32_t>                            parts_sent_{0};
    std::atomic<int32_t>                            parts_failed_{0};
    // Export what the completed request of `seq` added to its resident
    // session, and send it to part_sink_. Engine-task-only.
    void export_after_step(const seq_state & seq, llama_memory_t mem);
    // On the task that sends the part: copies the cells of r, and tells the
    // engine when that is done. False if it failed.
    bool read_beside_steps(range_state & r, size_t stream,
                           std::atomic<bool> & failed);
    // On a task of its own: builds the part and gives it to part_sink_ once
    // prev is ready. Without r there was nothing to read: the part is lost.
    void send_part(std::optional<range_state> r,
                   const hpx::shared_future<void> & prev,
                   const std::atomic<bool> & prev_stored,
                   std::atomic<bool> & stored, std::atomic<bool> & failed);
    // Wait until every part has been sent; at the end of run().
    void wait_for_parts();
    // Empty, with the reason in kv_cache_problem_, for a cache that parts
    // can't be made of. Set by the constructor.
    std::optional<kv_cache_access>                  kv_cache_;
    std::string                                     kv_cache_problem_;
    // Empty without library_options::max_shared_prefixes
    std::optional<shared_prefixes>                  shared_prefixes_;
    std::optional<uint64_t>                         model_id_;
    hpx::spinlock                                   submit_publish_mtx_;
    // M3a: keep-alive latch, copied once from engine_options::
    // lib.keep_alive at construction. With keep_alive_=false the decode
    // loop exits as soon as no active seq, waiting queue empty, and
    // inbox empty — byte-identical to M2. With keep_alive_=true the
    // loop does not exit on natural work drain and the engine
    // HPX-suspends on the inbox channel via wait_inbox_blocking()
    // until new work arrives or shutdown is requested.
    bool                                            keep_alive_         = false;
    // N2.7: copied once from engine_options::lib.cooperative_yield_on_pump
    // at construction. Default true matches legacy behavior for every
    // default-pool spawn site. The gate sets this to false when
    // --engine-pool is on so the engine task running on the named
    // single-PU engine pool skips the yield in pump_inbox_nonblocking
    // (N2.6c-proved scheduler livelock).
    bool                                            cooperative_yield_on_pump_ = true;
    // N3.1 (Exp 13): copied once from
    // engine_options::lib.enable_responsiveness_timing at construction.
    // Gates the four responsiveness timestamp writes
    // (t_admitted_us / t_first_publish_us / t_complete_us /
    // t_cancel_observed_us). False on every existing caller (smokes,
    // gate, hpx-server, M8 configs); set true only by the dedicated
    // responsiveness benchmark binary.
    bool                                            enable_responsiveness_timing_ = false;
    // Slice C: copied once from engine_options::lib.prefill_budget_rows
    // at construction. 0 (and any <= 0) means unbounded whole-prompt
    // prefill — current behavior. A value B > 0 caps the live-admission
    // prefill build (iter_build_batch) at B prompt rows per iter for a
    // seq, so prefill spans multiple iters and the seq is held out of
    // sampling until prefill_complete. Engine-task-only; read only on
    // the Path A build site.
    int32_t                                         prefill_budget_rows_ = 0;
    // M3b: queued-before-admission cancellation set, engine-task-
    // only. Populated by drain_cancel_inbox() from
    // staged_cancel_rids_; consumed by apply_queued_cancellations
    // and the drain_external_inbox() arrival-side guard. Cleared in
    // run_body's per-repeat reset.
    std::unordered_set<int32_t>                                  cancelled_request_ids_;
    // M5a: epoch-aware cancellation set, engine-task-only. Populated
    // by drain_cancel_inbox() from staged_cancel_tokens_. Cleared in
    // run_body's per-repeat reset.
    std::set<std::pair<int32_t, uint64_t>>                       cancelled_tokens_;
    // M5a: engine-task-owned "currently live" map keyed by rid. An
    // entry exists iff the rid has an arrival that has been drained
    // from the inbox and not yet finalized (queued in
    // waiting_queue_consumable_ OR admitted to a seq AND not yet
    // completed/cancelled). The value is the engine-issued epoch of
    // the live submission. Inserted in `drain_external_inbox` when
    // `arrival_msg::epoch != 0` (engine-issued tokens only — the
    // gate's `engine::submit(arrival_msg)` direct path leaves epoch
    // at 0 and never touches this map). Erased GUARDED at finalize /
    // cancel / queued-cancel fulfill sites: an entry is removed only
    // if `live_epoch_by_rid_[rid] == seq.epoch` (or the equivalent
    // pre-admission epoch). The guard prevents a late completion of
    // an older same-rid incarnation from wiping the live entry of a
    // newer submission. Engine task only; no locking.
    std::unordered_map<int32_t, uint64_t>                        live_epoch_by_rid_;
    // M5a: monotonic engine-issued epoch source. N1: bumped under
    // `submit_publish_mtx_` inside `engine::submit_request`. The
    // same critical section also publishes the matching `submission`
    // inbox_msg onto `inbox_chan_`, so two concurrent
    // submit_request callers produce a totally ordered
    // (epoch, channel-position) pair. This preserves the M5a
    // assumption that drain order matches epoch order, keeping
    // `live_epoch_by_rid_` semantically correct without any
    // tracking changes. Starts at 1; the value 0 is the "unset"
    // sentinel reserved for default-constructed `cancel_token` and
    // for arrival_msg / seq_state / waiting_request paths that
    // never went through `submit_request`. Monotonic for the
    // lifetime of the engine (not reset across `--repeat`
    // iterations) so tokens issued on one repeat cannot collide
    // with submissions on the next.
    uint64_t                                                     next_epoch_ = 1;
    std::unordered_map<int32_t, hpx::promise<request_result>>    external_promises_;
    // M2g: engine-task-only stash of per-request stream channels
    // submitted via `submit_request(want_stream=true)`. Populated in
    // `drain_external_inbox` (moves the channel out of `arrival_msg`)
    // and consumed in `admit_one`'s external branch (moves the channel
    // into the bound `seq_state`). No mutex — every reader/writer
    // lives on the single engine task. Defensively cleared in
    // `run_body`'s per-repeat reset; the `run()` cleanup tail closes
    // any leftover channels with reason=error so the caller's receiver
    // cannot hang if the engine bails before admission.
    std::unordered_map<int32_t, token_stream_channel>            external_stream_channels_;
    std::vector<hpx::promise<void>>                              iter_release_promises_;
    std::vector<hpx::future<void>>                               submitter_ack_futures_;
    std::set<int32_t>                                            iter_release_set_;
    int32_t                                                      max_decode_iters_ = 0;
    // Streaming Slice 8: --stream-all latch, receiver vector populated
    // at ctor time and drained by main via take_stream_receivers().
    bool                                                         stream_all_ = false;
    std::vector<token_stream_receiver>                           stream_receivers_;
    engine_result                    result_;
    std::chrono::steady_clock::time_point t_start_{};
};
