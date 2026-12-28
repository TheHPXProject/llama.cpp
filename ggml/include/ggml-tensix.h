// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// The Tensix cores of a Tenstorrent Blackhole card as a ggml backend.
//
// The backend is driven from a Linux node of the card itself (an L2CPU), not
// from a host: its tensors live in the card's memory, and the operations run
// on the Tensix cores by replaying command lists that tt-metal recorded at
// build time (see the design note in the hpx-tenstorrent-p150a study,
// chapter 21, design/llama-backend.md).
//
// Where the card isn't there, the backend can emulate it: its memory is then
// host memory behind the same interface, and the operations are computed on
// the CPU. That checks everything but the kernels themselves, with
// test-backend-ops, anywhere. Chosen with the environment variable
// GGML_TENSIX_ENGINE: "emulated" (the default) or, built with
// GGML_TENSIX_REPLAY, "replay", which replays the recordings in the card's
// memory: a decoding step's whole layers of Qwen3-4B.
//
// GGML_TENSIX_TIMES=1 writes to the debug log how long each graph and each
// copy of a tensor took, and within the graphs each wait for the card and
// each value read from it.

#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_tensix_init(void);

GGML_BACKEND_API bool ggml_backend_is_tensix(ggml_backend_t backend);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_tensix_reg(void);

#ifdef  __cplusplus
}
#endif
