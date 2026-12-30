// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// A loop on all cores, for work of the host such as converting the weights

#pragma once

#include <cstddef>
#include <functional>

namespace ggml_tensix {

    // Calls f(i) for each i in [0, n), in any order and several at a time, and
    // returns when all have returned. f mustn't throw.
    //
    // With GGML_HPX and a running HPX runtime the calls run on its worker
    // threads. Threads of our own would be wrong there: HPX binds each worker
    // to a core, and a thread started from one inherits that, so all of them
    // would share this core.
    void parallel_for(std::size_t n, std::function<void(std::size_t)> const& f);
}    // namespace ggml_tensix
