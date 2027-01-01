// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// The layout of an engine's KV cache, and its tiles if the device keeps it in
// tiles (the Tensix cores): those go into session parts, and from parts into
// the cache, as they are. Otherwise parts are made from llama.cpp's sequence
// states (see session_parts.h).

#pragma once

#include "llama.h"
#include "session_parts.h"

#include <cstddef>
#include <vector>

class kv_cache_access {
public:
    // Throws std::runtime_error if parts can't be made for the model, or if
    // the cache isn't a single plain one with the same K and V rows in every
    // layer.
    explicit kv_cache_access(llama_context * ctx);

    // Doesn't change, so any thread may ask for it
    const session_kv_layout & layout() const { return layout_; }
    bool has_tiles() const { return layout_.tile != 0; }

    // The cells of a sequence; any thread may ask, as well
    uint32_t cells() const { return static_cast<uint32_t>(layers_.front().k->ne[1]); }

    // The other functions are for the thread that uses the context, except
    // read_tiles() and write().

    // Whether read() can give this sequence's tiles: the cache has tiles, and
    // the sequence's positions are in the cells with the same numbers
    bool has_tiles_of(llama_seq_id seq_id) const;

    // These are for a cache with tiles, and throw std::runtime_error.

    // The tiles of positions [from, to) in a part without token ids, which
    // session_part_finish_tiles completes
    session_part read(llama_seq_id seq_id, uint32_t from, uint32_t to) const;

    // read() in two steps, so that the long one, read_tiles(), can be done on
    // any thread while the context computes with other sequences. Nothing may
    // change the sequence meanwhile. Returns the stream that read_tiles() needs.
    size_t       begin_read(llama_seq_id seq_id) const;
    session_part read_tiles(size_t stream, uint32_t from, uint32_t to) const;

    // Appends consecutive parts to a sequence, which has to end where they
    // begin. After an error it still ends there. If that is inside a row of
    // tiles, the positions before it in this row may have the part's values,
    // which are those of the same session.
    void append(llama_seq_id seq_id, const std::vector<session_part> & parts) const;

    // append() in three steps, so that the long one, write(), can be done on
    // any thread while the context computes with other sequences. Nothing may
    // use the sequence from begin_append() to end_append(). Without an
    // end_append() it still ends at `from`.
    // Returns the stream that write() needs.
    size_t begin_append(llama_seq_id seq_id, uint32_t from, uint32_t to) const;
    void   write(size_t stream, const std::vector<session_part> & parts) const;
    void   end_append(llama_seq_id seq_id, uint32_t from, uint32_t to) const;

private:
    // The functions of ggml-tensix.h, which are found by name: the backend
    // needn't be there, and may be loaded at run time.
    using row_size_fn = size_t (*)(const ggml_tensor * cache);
    using get_fn = bool (*)(const ggml_tensor * cache, size_t stream, size_t first, size_t cells, void * data);
    using set_fn = bool (*)(const ggml_tensor * cache, size_t stream, size_t first, size_t cells, const void * data);

    // Sets get_ and set_ and returns true if all layers are in tiles
    bool find_tiles();
    // The sequence's stream; throws if its positions aren't in the cells with
    // the same numbers
    size_t stream_of(llama_seq_id seq_id) const;

    llama_context *                   ctx_;
    std::vector<llama_kv_cache_layer> layers_;
    session_kv_layout                 layout_;
    get_fn                            get_ = nullptr;
    set_fn                            set_ = nullptr;
};
