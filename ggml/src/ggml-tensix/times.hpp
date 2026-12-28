// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// Where the time goes, with GGML_TENSIX_TIMES=1: one line in the debug log
// for each graph and each copy of a tensor, and within the graphs for each
// wait of the engine for the card and each value it reads there, written when
// what it tells of has ended. And one for each operation that ggml's CPU
// backend runs for the engine, before it does. test-tensix-replay reads them.

#pragma once

#include <chrono>
#include <cstdlib>
#include <cstring>

namespace ggml_tensix {

    inline bool log_times()
    {
        static bool const enabled = [] {
            char const* const value = std::getenv("GGML_TENSIX_TIMES");
            return value != nullptr && std::strcmp(value, "1") == 0;
        }();
        return enabled;
    }

    class stopwatch
    {
    public:
        // since it was made
        double ms() const
        {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin_).count();
        }

    private:
        std::chrono::steady_clock::time_point begin_ = std::chrono::steady_clock::now();
    };
}    // namespace ggml_tensix
