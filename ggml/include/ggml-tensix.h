// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// The Tensix cores of a Tenstorrent Blackhole card as a ggml backend.
//
// The backend is driven from a Linux node of the card itself (an L2CPU), not
// from a host: its tensors live in the card's memory, and the operations run
// on the Tensix cores by replaying command lists that tt-metal recorded at
// build time.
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
// GGML_TENSIX_WAIT=poll: on HPX threads, the replay engine waits for the card
// without using a core. HPX's scheduling loop looks at the card instead, so
// HPX has to keep one of its idle workers awake. poll:N: once in N rounds of
// the loop (default 100).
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
// tile has four faces of 16 x 16 values, each row by row (top left, top right,
// bottom left, bottom right), and a cell is a row of the tile.
//
// Cells that no graph uses meanwhile can be copied on another thread while the
// device computes. What was written is there for the graphs computed after the
// call.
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

// The weights as the device keeps them, without converting them from ggml's
// types: for weights that were converted before. Bytes are counted in the
// tensor's pages, one after the other. A page is a tile of 32 x 32 values, in
// four faces of 16 x 16 as above:
//   - of a matrix in bfloat8_b (1088 bytes), as ne[0] / 32 rows of ne[1] / 32
//     tiles, row by row. The matrix is transposed: a value's index in ne[0] is
//     its row in the tile, the one in ne[1] its column. First 64 bytes of
//     exponents, one for each row of 16 values of a face, face by face: the
//     largest (biased, as in a float) of the row. Then 1024 bytes in the same
//     order: the sign bit and 7 bits m, for the value m * 2^(exponent - 133).
//     The leading one of a float's mantissa is part of m. The value's bits
//     below 2^(exponent - 150) are cut off, then it is rounded to nearest, ties
//     to even, but m is at most 127. Denormals count as 0, and a value with
//     m = 0 has no sign.
//   - of a vector in bfloat16 (2048 bytes), as one row of ne[0] / 32 tiles. The
//     values are in the tile's first row (the first rows of its upper two
//     faces), the others are 0. Rounded to nearest, ties to even; denormals
//     become 0 with their sign.
// The values have to be finite, which isn't checked.
// Whether the tiles belong to this tensor and device is up to the caller; the
// functions only check the range.
//
// These calls, others that access the device's memory and graphs mustn't
// overlap: a caller with several threads copies from one of them at a time.

// The size of the tiles of all of a tensor, 0 if the device doesn't keep it in
// such tiles (then the other two fail), also for a view and for a tensor
// that isn't allocated yet. If page_size isn't NULL, it gets the size of a tile.
typedef size_t (*ggml_backend_tensix_weight_tiles_size_t)(const struct ggml_tensor * weight, size_t * page_size);

// Copy the bytes [offset, offset + size), which have to be whole pages; false,
// with a message in the log, if that isn't possible
typedef bool (*ggml_backend_tensix_get_weight_tiles_t)(
    const struct ggml_tensor * weight, size_t offset, size_t size, void * data);
typedef bool (*ggml_backend_tensix_set_weight_tiles_t)(
    const struct ggml_tensor * weight, size_t offset, size_t size, const void * data);

// Where the tiles of a weight are in the device's DRAM, for another program that
// writes them there itself, such as the one on the host that has opened the
// device. Known as soon as the tensor is allocated. Nobody may use the weight
// until that program is done. The addresses are the same in every bank, and
// those that a write over the chip's network has to use.
struct ggml_backend_tensix_place {
    // Page i is in bank i % n_banks, and the pages of a bank follow one another.
    // The banks are in the order of the handover of the device.
    uint64_t first_page;    // the address of a bank's first page of this weight
    uint64_t page_size;
    uint64_t n_pages;
    // All buffers are in this range of each bank: [free_begin, free_end). The KV
    // cache and the backend's own data are there, too.
    uint64_t free_begin;
    uint64_t free_end;
    uint32_t n_banks;
};

// False if the device doesn't keep the tensor in such tiles, or if the addresses
// differ between its banks
typedef bool (*ggml_backend_tensix_weight_place_t)(
    const struct ggml_tensor * weight, struct ggml_backend_tensix_place * place);

// The tensors in the same buffer as this one, without views, in the order in
// which they were allocated. llama.cpp asks for the data of a model's tensors in
// the same order. Writes the first n of them into tensors, and returns how many
// there are. They are valid for as long as their ggml_context. 0 if the tensor
// isn't on the device, or is in a buffer of a graph.
typedef size_t (*ggml_backend_tensix_tensors_of_buffer_t)(
    const struct ggml_tensor * tensor, const struct ggml_tensor ** tensors, size_t n);

// A note of the program that uses the device for the one that takes its command
// queue over if it dies, for instance about the weights it has loaded. The
// device keeps it next to the queue until the queue is given back to the host.
// Handing the queue over clears it: all zeros mean that there is none. What is
// in it is up to the caller, who needs a checksum, as a program can die while it
// writes it. Everything written before to the device's memory is there when the
// note is, and the note is there before anything written later. So clear it
// before you overwrite what it tells of.
//
// Also not to be called while others use the device, see above. Found by
// ggml_backend_reg_get_proc_address under the names without _t.
#define GGML_BACKEND_TENSIX_NOTE_SIZE 512

// Copy all of the note; false, with a message in the log, if the device has no
// room for one
typedef bool (*ggml_backend_tensix_get_note_t)(ggml_backend_dev_t device, void * data);
typedef bool (*ggml_backend_tensix_set_note_t)(ggml_backend_dev_t device, const void * data);

// Where the device's time goes, as sums since the program began. Each moment is
// in one of the times only, except that copies of tiles may be made while the
// device does something else. Times are in nanoseconds, and of what has ended.
struct ggml_backend_tensix_times {
    // Within the graphs, which are the splits that ggml's scheduler gives to the
    // device:
    int64_t preparing_ns; // finding out what to replay. The card may compute
                          // meanwhile, also during the next one
    int64_t sending_ns;   // writing commands and their arguments to the card's
                          // queue, and waiting for space in it
    int64_t waiting_ns;   // until the card has computed what was sent
    int64_t reading_ns;   // positions, masks and results from the card's memory
    int64_t on_host_ns;   // operations of the device that the CPU computes, as
                          // there is no recording for them. All of them with the
                          // emulated engine
    // Outside of the graphs:
    int64_t copying_ns;   // tensors that ggml or the program reads or writes,
                          // the weights as well

    int64_t graphs;
    int64_t lists;        // replayed: recordings of several operations
    int64_t singles;      // replayed: recordings of one operation
    int64_t on_host;      // operations that the CPU has computed, see on_host_ns
    int64_t copies;       // tensors, or parts of them
};

// False if this isn't the device of this backend. Can be called at any time, also
// while others use the device. The numbers are read one after the other: the last
// ones may be of a slightly later moment. Found by
// ggml_backend_reg_get_proc_address under the name without _t.
//
// Operations that the device declines aren't in here: ggml's scheduler gives
// them to another backend.
typedef bool (*ggml_backend_tensix_get_times_t)(ggml_backend_dev_t device, struct ggml_backend_tensix_times * times);

#ifdef  __cplusplus
}
#endif
