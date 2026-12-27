// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// How the replay engine lays tensors out in the card's DRAM, and the host-side
// conversions into and out of that layout. Header only and without tt-metal:
// the engine and its tests convert on the host, as the node will.
//
// The recordings (step 10a of the study) work on TT-NN's layout:
//
//   tiles      a matrix of R x C values (R and C multiples of 32) is stored
//              as (R/32) x (C/32) tiles of 32 x 32, row of tiles after row of
//              tiles. A tile is four faces of 16 x 16 (top left, top right,
//              bottom left, bottom right), each face row-major.
//   bfloat16   a tile is 1024 bf16 values, 2048 bytes.
//   bfloat8_b  a tile is 64 bytes of exponents, one for each row of 16
//              values of a face (face rows in face order), then 1024 bytes of
//              codes in the same order: sign bit and 7 bits of mantissa,
//              shifted down to the shared exponent; 1088 bytes.
//   pages      a tile is one page of an interleaved DRAM buffer: page i lies
//              in bank i % banks at the buffer's address + (i / banks) *
//              page size.
//   KV cache   the layout sdpa_decode reads (step 10d of the study): a
//              [1, kv heads, capacity, head size] tensor of bfloat16 tiles,
//              head after head, each head's rows (the cache's cells) as tile
//              rows. llama.cpp's [kv heads * head size, cells] tensor maps
//              onto it value by value (cache_index()).
//
// The conversion to bfloat8_b is tt-llama.cpp's (ggml/src/ggml-metalium/
// policy-storage.hpp, ggml_metalium_block_float_code() and its neighbours,
// MIT License, Copyright (c) 2023-2026 The ggml authors), shortened to the
// one format used here; its rounding is tt-metal's own packer's, round to
// nearest even, so that the host holds the values the device computes with.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ggml_tensix::layout {

    inline constexpr std::size_t tile = 32;
    inline constexpr std::size_t tile_values = tile * tile;
    inline constexpr std::size_t bf16_tile_bytes = tile_values * 2;
    inline constexpr std::size_t bfp8_tile_bytes = 64 + tile_values;

    // Where value (r, c) of a tile (both 0 to 31) is in the tile's order
    inline constexpr std::size_t index_in_tile(std::size_t r, std::size_t c) noexcept
    {
        return (r / 16 * 2 + c / 16) * 256 + r % 16 * 16 + c % 16;
    }

    inline std::uint32_t bits_of(float v) noexcept
    {
        std::uint32_t b;
        std::memcpy(&b, &v, sizeof(b));
        return b;
    }
    inline float float_of(std::uint32_t b) noexcept
    {
        float v;
        std::memcpy(&v, &b, sizeof(v));
        return v;
    }

    // bfloat16, rounded to nearest even; denormals become zero, NaN and
    // infinity pass (tt-llama.cpp's ggml_metalium_round_to_bfloat16)
    inline std::uint16_t to_bf16(float v) noexcept
    {
        std::uint32_t b = bits_of(v);
        std::uint32_t const exp = (b >> 23) & 0xffu;
        if (exp == 0)
            return static_cast<std::uint16_t>((b >> 16) & 0x8000u);
        if (exp != 0xffu)
            b += 0x7fffu + ((b >> 16) & 1u);
        return static_cast<std::uint16_t>(b >> 16);
    }
    inline float from_bf16(std::uint16_t h) noexcept
    {
        return float_of(std::uint32_t(h) << 16);
    }

    // bfloat8_b: the code of v under the shared exponent of its face row,
    // and the value a code stands for
    inline std::uint8_t bfp8_code(float v, std::uint32_t shared_exp) noexcept
    {
        std::uint32_t const b = bits_of(v);
        std::uint32_t const exp = (b >> 23) & 0xffu;
        std::uint32_t const gap = std::max(shared_exp, exp) - exp;
        constexpr std::uint32_t shift = 24 - 7, tie = 1u << (shift - 1);
        std::uint32_t m = (1u << 23) | (b & 0x7fffffu);
        m = gap < 24 ? m >> gap : 0u;
        std::uint32_t const rest = m & ((1u << shift) - 1);
        m >>= shift;
        m += std::uint32_t(rest > tie) | (std::uint32_t(rest == tie) & m & 1u);
        m = std::min(m, 127u);    // a round-up past the field saturates
        return exp == 0 || m == 0 ? 0 : static_cast<std::uint8_t>(((b >> 31) << 7) | m);
    }
    inline float bfp8_value(std::uint8_t code, std::uint32_t shared_exp) noexcept
    {
        std::uint32_t const m = code & 0x7fu;
        if (m == 0)
            return 0.0f;
        float const magnitude = std::ldexp(float(m), int(shared_exp) - 127 - 6);
        return (code & 0x80u) != 0 ? -magnitude : magnitude;
    }

    // The tiles of an R x C row-major matrix as bfloat8_b; R, C multiples of
    // 32. value(r, c) gives the matrix's values, so that the caller can pack a
    // transposed or dequantized matrix without another copy.
    template <typename Value>
    void pack_bfp8(std::size_t rows, std::size_t cols, Value&& value, std::uint8_t* out)
    {
        std::size_t const tiles_wide = cols / tile;
        float group[16];
        for (std::size_t tr = 0; tr != rows / tile; ++tr)
        {
            for (std::size_t tc = 0; tc != tiles_wide; ++tc)
            {
                std::uint8_t* const t = out + (tr * tiles_wide + tc) * bfp8_tile_bytes;
                for (std::size_t n = 0; n != 64; ++n)    // the face rows
                {
                    std::size_t const r = tr * tile + n / 32 * 16 + n % 16;
                    std::size_t const c0 = tc * tile + n / 16 % 2 * 16;
                    std::uint32_t shared_exp = 0;
                    for (std::size_t j = 0; j != 16; ++j)
                    {
                        group[j] = value(r, c0 + j);
                        shared_exp = std::max(shared_exp, (bits_of(group[j]) >> 23) & 0xffu);
                    }
                    t[n] = static_cast<std::uint8_t>(shared_exp);
                    for (std::size_t j = 0; j != 16; ++j)
                        t[64 + n * 16 + j] = bfp8_code(group[j], shared_exp);
                }
            }
        }
    }

    // The values of bfloat8_b tiles, row-major R x C: what the device holds
    std::vector<float> inline unpack_bfp8(std::size_t rows, std::size_t cols, std::uint8_t const* in)
    {
        std::vector<float> values(rows * cols);
        std::size_t const tiles_wide = cols / tile;
        for (std::size_t tr = 0; tr != rows / tile; ++tr)
        {
            for (std::size_t tc = 0; tc != tiles_wide; ++tc)
            {
                std::uint8_t const* const t = in + (tr * tiles_wide + tc) * bfp8_tile_bytes;
                for (std::size_t n = 0; n != 64; ++n)
                {
                    std::size_t const r = tr * tile + n / 32 * 16 + n % 16;
                    std::size_t const c0 = tc * tile + n / 16 % 2 * 16;
                    for (std::size_t j = 0; j != 16; ++j)
                        values[r * cols + c0 + j] = bfp8_value(t[64 + n * 16 + j], t[n]);
                }
            }
        }
        return values;
    }

    // An activation: `rows` rows of `cols` floats (rows <= 32, cols a multiple
    // of 32) as one row of bfloat16 tiles, the rows below `rows` zero
    inline void tilize_bf16(std::size_t rows, std::size_t cols, float const* in, std::uint16_t* out)
    {
        std::fill(out, out + tile * cols, std::uint16_t(0));
        for (std::size_t r = 0; r != rows; ++r)
        {
            for (std::size_t c = 0; c != cols; ++c)
                out[c / tile * tile_values + index_in_tile(r, c % tile)] = to_bf16(in[r * cols + c]);
        }
    }

    // Where value (row, col) of a matrix of bfloat16 tiles `cols` wide is, in
    // values from the first tile
    inline constexpr std::size_t tiled_index(std::size_t row, std::size_t col, std::size_t cols) noexcept
    {
        return (row / tile * (cols / tile) + col / tile) * tile_values + index_in_tile(row % tile, col % tile);
    }

    // Where value (h * head_size + d, cell) of llama.cpp's KV cache tensor is
    // in the cache's tiles: head h's matrix of `capacity` rows, row `cell`,
    // column d
    inline constexpr std::size_t cache_index(std::size_t h, std::size_t d, std::size_t cell, std::size_t capacity,
        std::size_t head_size) noexcept
    {
        return h * capacity * head_size + tiled_index(cell, d, head_size);
    }

    // And back: the first `rows` rows of a row of bfloat16 tiles as floats
    inline void untilize_bf16(std::size_t rows, std::size_t cols, std::uint16_t const* in, float* out)
    {
        for (std::size_t r = 0; r != rows; ++r)
        {
            for (std::size_t c = 0; c != cols; ++c)
                out[r * cols + c] = from_bf16(in[c / tile * tile_values + index_in_tile(r, c % tile)]);
        }
    }
}    // namespace ggml_tensix::layout
