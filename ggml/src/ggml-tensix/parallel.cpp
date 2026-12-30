// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

#if defined(GGML_TENSIX_HPX)
// before all others: on Windows, HPX's headers have to include winsock2.h
// before windows.h
#include <hpx/algorithm.hpp>
#include <hpx/execution.hpp>
#include <hpx/modules/threading_base.hpp>
#include <hpx/runtime_local/detail/runtime_local_fwd.hpp>
#include <hpx/runtime_local/run_as_hpx_thread.hpp>
#endif

#include "parallel.hpp"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <thread>
#include <vector>

namespace ggml_tensix {

    namespace {

        // Without HPX's runtime, for instance in llama.cpp's own tools
        void parallel_for_os_threads(std::size_t n, std::function<void(std::size_t)> const& f)
        {
            // started for each loop, so not too many. 0 cores: not known
            std::size_t const cores = std::clamp(std::thread::hardware_concurrency(), 1u, 16u);
            std::size_t const threads = std::min(cores, n);
            auto const part = [&](std::size_t t) {
                for (std::size_t i = n * t / threads; i != n * (t + 1) / threads; ++i)
                    f(i);
            };
            std::vector<std::thread> others;
            for (std::size_t t = 1; t < threads; ++t)
                others.emplace_back(part, t);
            if (n != 0)
                part(0);
            for (auto& o : others)
                o.join();
        }
    }    // namespace

    void parallel_for(std::size_t n, std::function<void(std::size_t)> const& f)
    {
#if defined(GGML_TENSIX_HPX)
        if (hpx::get_runtime_ptr() != nullptr)
        {
            auto const run = [&] {
                // the name of the loop's tasks, for profilers
                auto const policy =
                    hpx::execution::experimental::with_annotation(hpx::execution::par, "tensix: convert values");
                hpx::experimental::for_loop(policy, std::size_t(0), n, [&](std::size_t i) { f(i); });
            };
            // an algorithm of HPX has to be called from one of its threads
            if (hpx::threads::get_self_ptr() != nullptr)
                run();
            else
                hpx::run_as_hpx_thread(run);
            return;
        }
#endif
        parallel_for_os_threads(n, f);
    }
}    // namespace ggml_tensix
