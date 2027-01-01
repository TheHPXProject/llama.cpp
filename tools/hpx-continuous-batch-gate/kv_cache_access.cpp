// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// See kv_cache_access.h

// before all others: on Windows they include winsock2.h, which has to be before
// windows.h
#include <hpx/modules/execution_base.hpp>

#include "kv_cache_access.h"

#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace {

// Calls f(tensor, v, layer) for the K and the V of each layer until it
// returns false; whether it never did
template <typename F> bool for_each_cache(const std::vector<llama_kv_cache_layer> & layers, F && f) {
    for (uint32_t l = 0; l < layers.size(); l++) {
        if (!f(layers[l].k, false, l) || !f(layers[l].v, true, l)) return false;
    }
    return true;
}

// The whole rows of tiles that hold the positions [from, to)
struct tile_rows {
    size_t first;
    size_t cells;

    tile_rows(uint32_t from, uint32_t to)
        : first(from / session_tile * session_tile),
          cells(((to - 1) / session_tile + 1) * size_t(session_tile) - first) {}
};

}  // namespace

kv_cache_access::kv_cache_access(llama_context * ctx) : ctx_(ctx) {
    const llama_model * model = llama_get_model(ctx);
    const std::string   unsupported = session_model_unsupported(model);
    if (!unsupported.empty()) throw std::runtime_error(unsupported);
    layers_.resize(static_cast<size_t>(llama_model_n_layer(model)));
    for (size_t l = 0; l < layers_.size(); l++) {
        if (!llama_kv_cache_get_layer(ctx, static_cast<int32_t>(l), &layers_[l])) {
            throw std::runtime_error("no plain KV cache with K and V for layer " + std::to_string(l));
        }
    }
    if (layers_.empty()) throw std::runtime_error("the model has no layers");
    // Some models have more layers in the cache than llama_model_n_layer says
    llama_kv_cache_layer more;
    if (llama_kv_cache_get_layer(ctx, static_cast<int32_t>(layers_.size()), &more)) {
        throw std::runtime_error("the KV cache has more layers than the model");
    }

    const llama_kv_cache_layer & first = layers_.front();
    const bool same = for_each_cache(layers_, [&](const ggml_tensor * t, bool v, uint32_t l) {
        const ggml_tensor * t0 = v ? first.v : first.k;
        return t->type == t0->type && t->ne[0] == t0->ne[0] && layers_[l].v_trans == first.v_trans;
    });
    const int64_t heads = llama_model_n_head_kv(model);
    if (!same || heads <= 0 || first.k->ne[0] % heads != 0 || first.v->ne[0] % heads != 0) {
        throw std::runtime_error("the layers of the KV cache differ, or their rows aren't whole heads");
    }

    layout_.n_layer    = static_cast<uint32_t>(layers_.size());
    layout_.n_head_kv  = static_cast<uint32_t>(heads);
    layout_.head_dim_k = static_cast<uint32_t>(first.k->ne[0] / heads);
    layout_.head_dim_v = static_cast<uint32_t>(first.v->ne[0] / heads);
    layout_.k_type     = first.k->type;
    layout_.v_type     = first.v->type;
    layout_.v_trans    = first.v_trans ? 1 : 0;
    if (find_tiles()) layout_ = session_layout_with_tiles(layout_);
}

bool kv_cache_access::find_tiles() {
    // Tiles are copied by cell, so a sequence needs its own stream, in which a
    // position's cell has the same number. Sequence 0 stands for all: they
    // are empty when an engine starts.
    if (layout_.v_trans != 0 || llama_kv_cache_seq_stream(ctx_, 0) < 0) return false;

    const ggml_backend_buffer_t buffer = layers_.front().k->buffer;
    const ggml_backend_dev_t    dev =
        buffer == nullptr ? nullptr : ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buffer));
    if (dev == nullptr) return false;
    const ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);

    const auto row_size =
        reinterpret_cast<row_size_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_tensix_cache_row_size"));
    get_ = reinterpret_cast<get_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_tensix_get_cache_tiles"));
    set_ = reinterpret_cast<set_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_tensix_set_cache_tiles"));
    if (row_size == nullptr || get_ == nullptr || set_ == nullptr) return false;

    // Every layer has to be in tiles (some could be on the CPU, for which the
    // row size is 0), of the size the format of the parts has
    return for_each_cache(layers_, [&](const ggml_tensor * t, bool, uint32_t) {
        return t->ne[0] / layout_.n_head_kv % session_tile == 0 && t->ne[1] % session_tile == 0 &&
               row_size(t) == session_tile * static_cast<size_t>(t->ne[0]) * sizeof(ggml_bf16_t);
    });
}

bool kv_cache_access::has_tiles_of(llama_seq_id seq_id) const {
    return has_tiles() && llama_kv_cache_seq_stream(ctx_, seq_id) >= 0;
}

size_t kv_cache_access::stream_of(llama_seq_id seq_id) const {
    const int32_t stream = llama_kv_cache_seq_stream(ctx_, seq_id);
    if (stream < 0) {
        throw std::runtime_error("the positions of sequence " + std::to_string(seq_id) +
                                 " aren't in the KV cells with the same numbers");
    }
    return static_cast<size_t>(stream);
}

session_part kv_cache_access::read(llama_seq_id seq_id, uint32_t from, uint32_t to) const {
    return read_tiles(begin_read(seq_id), from, to);
}

size_t kv_cache_access::begin_read(llama_seq_id seq_id) const {
    const size_t stream = stream_of(seq_id);
    llama_synchronize(ctx_);
    return stream;
}

session_part kv_cache_access::read_tiles(size_t stream, uint32_t from, uint32_t to) const {
    session_part part;
    part.header.from   = from;
    part.header.to     = to;
    part.header.layout = layout_;
    part.payload.resize(session_part_expected_payload(part.header));

    const tile_rows rows(from, to);
    const bool ok = for_each_cache(layers_, [&](const ggml_tensor * t, bool v, uint32_t l) {
        // on few cores the engine's task may wait for this worker
        hpx::execution_base::this_thread::yield();
        return get_(t, stream, rows.first, rows.cells,
                    part.payload.data() + session_part_tiles_offset(part.header, l, v));
    });
    if (!ok) throw std::runtime_error("the tiles of the KV cache can't be read");
    return part;
}

void kv_cache_access::append(llama_seq_id seq_id, const std::vector<session_part> & parts) const {
    if (parts.empty()) throw std::runtime_error("no parts to append");
    const uint32_t from = parts.front().header.from;
    const uint32_t to   = parts.back().header.to;
    // The tiles first, then the cells: if writing fails, the sequence still
    // ends at `from`.
    write(begin_append(seq_id, from, to), parts);
    end_append(seq_id, from, to);
}

size_t kv_cache_access::begin_append(llama_seq_id seq_id, uint32_t from, uint32_t to) const {
    const size_t stream = stream_of(seq_id);
    if (llama_memory_seq_pos_max(llama_get_memory(ctx_), seq_id) + 1 != static_cast<llama_pos>(from)) {
        throw std::runtime_error("the sequence doesn't end at " + std::to_string(from));
    }
    if (to > cells()) {
        throw std::runtime_error("the KV cache has fewer than " + std::to_string(to) + " cells for a sequence");
    }
    llama_synchronize(ctx_);
    return stream;
}

void kv_cache_access::write(size_t stream, const std::vector<session_part> & parts) const {
    // The first row of tiles may hold positions before the first part, which
    // are written again, with the values the same session had when the part was
    // made. Where two parts share a row the later one's count, so the order
    // matters.
    for (const session_part & part : parts) {
        const session_part_header & h = part.header;
        const tile_rows             rows(h.from, h.to);
        const bool ok = for_each_cache(layers_, [&](const ggml_tensor * t, bool v, uint32_t l) {
            // on few cores the engine's task may wait for this worker
            hpx::execution_base::this_thread::yield();
            return set_(t, stream, rows.first, rows.cells, part.payload.data() + session_part_tiles_offset(h, l, v));
        });
        if (!ok) throw std::runtime_error("the tiles of the KV cache can't be written");
    }
}

void kv_cache_access::end_append(llama_seq_id seq_id, uint32_t from, uint32_t to) const {
    if (!llama_kv_cache_seq_append(ctx_, seq_id, static_cast<llama_pos>(from), static_cast<llama_pos>(to))) {
        throw std::runtime_error("the KV cache doesn't take the cells");
    }
}
