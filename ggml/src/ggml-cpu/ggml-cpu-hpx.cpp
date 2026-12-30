// Runs the threads of a graph as HPX threads, for GGML_HPX (see ggml-cpu.c)

#include "ggml-cpu-hpx.h"

#include <hpx/algorithm.hpp>
#include <hpx/execution.hpp>
#include <hpx/runtime_local/detail/runtime_local_fwd.hpp>
#include <hpx/modules/threading_base.hpp>
#include <hpx/runtime_local/run_as_hpx_thread.hpp>
#include <hpx/thread.hpp>

#include <thread>
#include <vector>

// The threads run on the pool of the calling HPX thread, all at the same time,
// as they meet at barriers: each one is a chunk of its own. A caller outside
// HPX gets an HPX thread first. Without a running HPX runtime, for instance in
// llama.cpp's own tools, they are OS threads.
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
        hpx::execution::experimental::num_cores const cores(n_threads);
        hpx::execution::experimental::static_chunk_size const one(1);
        // the name of the loop's tasks, for profilers
        auto const policy = hpx::execution::experimental::with_annotation(
            hpx::execution::par.with(cores, one), "ggml: compute on the CPU");
        hpx::experimental::for_loop(policy, 0, n_threads,
            [&](int ith) { f(data, ith); });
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
