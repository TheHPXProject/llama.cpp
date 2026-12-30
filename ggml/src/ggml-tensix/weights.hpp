// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// Converting a model's weights to the card's layout (layout.hpp), and the file
// that keeps them converted. The conversion takes minutes on a node of the
// card. Weights don't change, so a host can do it once for each model
// (tools/tensix-weights).
//
// The file, integers little-endian:
//
//   offset  bytes
//        0      8  "TTWEIGHT"
//        8      4  format version, 1
//       12      4  banks: DRAM banks that the pages go round, 1 to 8
//       16      8  model: model_hash() of the GGUF file
//       24      8  data_offset: where the data starts, a multiple of 4096
//       32      8  data_size: the size of the model's buffer on the card
//       40      4  number of tensors
//       44      4  0
//       48      -  for each tensor:
//                      4  length of the name, then the name
//                      4  its type in the GGUF file (ggml_type)
//                      4  its form on the card (weights_form)
//                  2 x 8  ne[0], ne[1]
//                      8  offset in the data
//                      8  size, in bytes
//                      8  checksum() of these bytes
//        -      8  checksum() of everything before it
//
// A tensor's offset is its place in llama.cpp's buffer of weights on the card,
// if all layers are there. Its bytes are its pages in order, page i for bank
// i % banks. The size of a page depends on the form (page_size_of), so each
// tensor has to be written on its own. What is between the tensors means
// nothing.
//
// Made for Qwen3, whose matrices are all products that the engine records. The
// engine decides by the recordings it has which weights are on the card, and
// how much room each one gets. So whoever puts the data there has to compare
// each tensor's name, type, shape, offset and size with the buffer's first, and
// convert the weights itself if one differs.

#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ggml_tensix {

    // ggml's rows of a weight matrix that are converted at a time: the tiles of
    // Qwen3-4B's output layer take 0.4 GB, and a node of the card has 4 GB of
    // memory
    inline constexpr std::size_t weights_block = 512 * 32;

    // The bfloat8_b tiles of `columns` rows of ggml's, each of k values of the
    // given type: a K x columns matrix (ggml's transposed), row of tiles after
    // row of tiles. k and columns are multiples of 32. Uses all cores.
    void convert_weights(ggml_type type, void const* rows, std::size_t k, std::size_t columns,
        std::uint8_t* tiles);

    enum class weights_form : std::uint32_t
    {
        raw = 0,           // ggml's bytes as they are
        bfp8_tiles = 1,    // a matrix, see convert_weights()
        bf16_row = 2,      // a vector: a row of bfloat16 tiles with one row of values
    };

    struct converted_tensor
    {
        std::string name;
        ggml_type type = GGML_TYPE_F32;
        weights_form form = weights_form::raw;
        std::uint64_t ne[2] = {0, 0};
        std::uint64_t offset = 0;
        std::uint64_t size = 0;
        std::uint64_t checksum = 0;
    };

    struct weights_header
    {
        std::uint32_t banks = 0;
        std::uint64_t model = 0;
        std::uint64_t data_offset = 0;
        std::uint64_t data_size = 0;
        std::vector<converted_tensor> tensors;
    };

    // The size of the pages a form is stored in
    std::uint64_t page_size_of(weights_form form);

    // The form a tensor gets, and its size in it
    weights_form form_of(ggml_type type, std::uint64_t const (&ne)[2]);
    std::uint64_t size_of(weights_form form, ggml_type type, std::uint64_t const (&ne)[2]);

    // Fills in each tensor's form, size and offset, and the header's two
    // offsets, from the names, types and shapes. The tensors have to be in the
    // order in which llama.cpp makes them. Throws std::runtime_error if they
    // take more than 1 TiB, or if the number of banks isn't 1 to 8.
    void place_tensors(weights_header& header);

    // A tensor's bytes in the file, from ggml's
    std::vector<std::uint8_t> converted(converted_tensor const& tensor, void const* bytes);

    std::vector<std::uint8_t> to_bytes(weights_header const& header);

    // Throws std::runtime_error if the bytes aren't the beginning of such a
    // file, or if the header is damaged or doesn't fit together. `bytes` may
    // be longer than the header.
    weights_header header_from_bytes(std::uint8_t const* bytes, std::size_t size);

    // FNV-1a 64 that takes 8 bytes at a time, as a little-endian integer, with
    // h ^= h >> 32 after each of these steps. The last size % 8 bytes are taken
    // one by one, as in FNV-1a.
    std::uint64_t checksum(void const* data, std::size_t size);

    // Which model a GGUF file has: checksum() of what is before its data (the
    // metadata and the list of tensors), and the file's size. Two files that
    // differ only in the values of the weights have the same.
    std::uint64_t model_hash(void const* before_data, std::size_t size, std::uint64_t file_size);
}    // namespace ggml_tensix
