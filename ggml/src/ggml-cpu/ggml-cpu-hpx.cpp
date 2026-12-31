// Runs the threads of a graph as HPX threads, for GGML_HPX (see ggml-cpu.c)

#include "ggml-cpu-hpx.h"

#include <hpx/execution.hpp>
#include <hpx/runtime_local/detail/runtime_local_fwd.hpp>
#include <hpx/modules/threading_base.hpp>
#include <hpx/runtime_local/run_as_hpx_thread.hpp>
#include <hpx/thread.hpp>

#include <thread>
#include <vector>

// The threads run on the pool of the calling HPX thread. They meet at barriers,
// so each one is an HPX thread of its own: there can be more of them than cores,
// as the barriers yield. A caller outside HPX gets an HPX thread first. Without
// a running HPX runtime, for instance in llama.cpp's own tools, they are OS
// threads.
void ggml_hpx_parallel(int n_threads, void (*f)(void *, int), void * data) {
    if (hpx::get_runtime_ptr() == nullptr) {
        std::vector<std::thread> threads;
        threads.reserve(n_threads - 1);
        for (int ith = 1; ith < n_threads; ++ith) {
            threads.emplace_back(f, data, ith);
        }
        f(data, 0);
        for (auto & t : threads) {
            t.join();
        }
        return;
    }

    auto const run = [&]() {
        namespace ex = hpx::execution::experimental;

        // If the graph has a thread for each worker thread, they are bound to
        // these. If they weren't, idle workers would steal some of them, two
        // would end up on the same worker thread, and all others would wait for
        // these at the next barrier.
        //
        // This has a price: work with a normal priority runs on these worker
        // threads only once the graph is done, as a thread that waits at a
        // barrier only yields. So the threads of a smaller graph have the
        // priority of the caller, and can be stolen: small graphs start on
        // largely the same worker threads.
        bool const all_workers =
            n_threads >= static_cast<int>(hpx::this_thread::get_pool()->get_os_thread_count());
        auto const parallel = ex::with_priority(hpx::execution::parallel_executor(),
            all_workers ? hpx::threads::thread_priority::bound : hpx::this_thread::get_priority());

        // Hierarchical spawning creates a thread for each index. Otherwise, one
        // thread would run several of them, one after the other. The name of the
        // threads, for profilers, has to come last: without thread descriptions
        // in HPX, the named executor is a wrapper that ignores
        // to_hierarchical_spawning.
        auto const exec = ex::with_annotation(
            hpx::execution::to_hierarchical_spawning(parallel), "ggml: compute on the CPU");
        hpx::parallel::execution::bulk_sync_execute(exec, [f, data](int ith) { f(data, ith); }, n_threads);
    };

    if (hpx::threads::get_self_ptr() != nullptr) {
        run();
    } else {
        hpx::run_as_hpx_thread(run);
    }
}

void ggml_hpx_yield(void) {
    if (hpx::threads::get_self_ptr() != nullptr) {
        hpx::this_thread::yield();
    } else {
        std::this_thread::yield();
    }
}
