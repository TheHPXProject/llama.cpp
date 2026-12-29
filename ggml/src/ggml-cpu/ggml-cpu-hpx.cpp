// Runs the threads of a graph as HPX threads, for GGML_HPX (see ggml-cpu.c)

#include "ggml-cpu-hpx.h"

#include <hpx/algorithm.hpp>
#include <hpx/execution.hpp>
#include <hpx/runtime_local/detail/runtime_local_fwd.hpp>
#include <hpx/modules/threading_base.hpp>
#include <hpx/runtime_local/run_as_hpx_thread.hpp>
#include <hpx/thread.hpp>

#include <algorithm>
#include <thread>
#include <vector>

// The threads run on the pool of the calling HPX thread, all at the same time,
// as they meet at barriers: each one is a chunk of its own. A caller outside
// HPX gets an HPX thread first. Without a running HPX runtime, for instance in
// llama.cpp's own tools, they are OS threads.
// Not more than the pool has worker threads: two on the same one would take
// turns at every barrier, which takes many times as long as one thread alone.
void ggml_hpx_parallel(int n_threads, void (*start)(void *, int), void (*f)(void *, int), void * data) {
    if (hpx::get_runtime_ptr() == nullptr) {
        start(data, n_threads);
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
        int const workers = static_cast<int>(hpx::this_thread::get_pool()->get_os_thread_count());
        n_threads         = std::min(n_threads, workers);
        start(data, n_threads);
        if (n_threads == 1) {
            f(data, 0);
            return;
        }

        hpx::execution::experimental::num_cores const cores(n_threads);
        hpx::execution::experimental::static_chunk_size const one(1);
        hpx::experimental::for_loop(hpx::execution::par.with(cores, one), 0, n_threads,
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
