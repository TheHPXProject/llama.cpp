// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// The locks of the backend. An HPX thread that waits for a std::mutex, or for
// another one in std::call_once, stops its worker thread, and HPX can't run
// anything else on that core. With GGML_HPX they are HPX's, which let other HPX
// threads run meanwhile. Those work without a running runtime, too, for
// instance in llama.cpp's own tools and at the program's exit.

#pragma once

// HPX's headers have to come before all others: on Windows they include
// winsock2.h, which has to be before windows.h
#if defined(GGML_TENSIX_HPX)
#include <hpx/modules/synchronization.hpp>
#endif

#include <mutex>    // std::lock_guard and std::unique_lock, for both

namespace ggml_tensix {

#if defined(GGML_TENSIX_HPX)
    using mutex = hpx::spinlock;
    using hpx::call_once;
    using hpx::once_flag;
#else
    using mutex = std::mutex;
    using std::call_once;
    using std::once_flag;
#endif
}    // namespace ggml_tensix
