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
//
// GGML_TENSIX_CACHE_HEADS=N lets the emulated engine offer the tiles of a KV
// cache (see below) if it is bfloat16, for a model with N K/V heads.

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

// The tiles of a KV cache as the device keeps them, without converting them to
// ggml's rows and back. `cache` is the whole tensor of the K or the V cache,
// [heads * head size, cells, streams]. Only whole rows of tiles are copied:
// `first` and `cells` are multiples of 32. The data are bfloat16, one head
// after the other, for each the rows of tiles in the order of the cells; a
// tile has four faces of 16 x 16 values, each row by row, and a cell is a row
// of the tile.
//
// Found by ggml_backend_reg_get_proc_address under the names without _t.

// The bytes of a row of tiles (32 cells) of all heads, 0 if the device doesn't
// keep this tensor in tiles (then the other two fail)
typedef size_t (*ggml_backend_tensix_cache_row_size_t)(const struct ggml_tensor * cache);

// Copy cells [first, first + cells) of a stream; false, with a message in the
// log, if that isn't possible
typedef bool (*ggml_backend_tensix_get_cache_tiles_t)(
    const struct ggml_tensor * cache, size_t stream, size_t first, size_t cells, void * data);
typedef bool (*ggml_backend_tensix_set_cache_tiles_t)(
    const struct ggml_tensor * cache, size_t stream, size_t first, size_t cells, const void * data);

#ifdef  __cplusplus
}
#endif
