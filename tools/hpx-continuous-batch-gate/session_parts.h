// Session range parts: a resident session's KV state for the token
// positions [from, to) only, in a format that can travel between
// engines and be checked on arrival.
//
// A part is a header followed by a payload. Wire format, version 1, all
// integers little-endian:
//
//   offset  size  field
//        0     4  magic "IXSP"
//        4     4  format_version (1)
//        8     4  header_bytes: size of the whole header, = 92 + L
//       12     4  from: first token position in the part
//       16     4  to: one past the last position
//       20     8  model_id (session_model_id)
//       28     4  n_layer
//       32     4  n_head_kv
//       36     4  head_dim_k
//       40     4  head_dim_v
//       44     4  k_type (ggml_type of the K cache)
//       48     4  v_type (ggml_type of the V cache)
//       52     4  v_trans: 1 if the V cache is stored transposed
//       56     8  prefix_hash: hash of the session's tokens [0, from)
//       64     8  payload_bytes
//       72     8  payload_checksum: FNV-1a 64 of the payload
//       80     4  L: length of the session id
//       84     L  session id
//     84+L     8  header_checksum: FNV-1a 64 of header bytes [0, 84+L)
//
// Payload, with c = to - from, in position order:
//
//   c token ids (int32)
//   for each layer 0 .. n_layer-1:
//     K: c rows of k_row_bytes
//     V: v_trans == 0: c rows of v_row_bytes
//        v_trans == 1: for each of the n_head_kv * head_dim_v elements,
//                      c values of ggml_type_size(v_type) bytes
//
// where k_row_bytes = ggml_row_size(k_type, n_head_kv * head_dim_k) and
// v_row_bytes = ggml_row_size(v_type, n_head_kv * head_dim_v). The rows
// are the bytes llama.cpp keeps in its KV cache, copied unchanged.
//
// Supported: models with one plain KV cache (no sliding-window layers,
// no recurrent or hybrid memory, one position per token), the same K
// and V type and row size in every layer.
//
// Everything here is pure: no engine, no HPX. The engine uses it in
// export_range and the import calls; harnesses can use it to store,
// send and compare parts.

#pragma once

#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

inline constexpr uint32_t session_part_format_version = 1;

// The first word of a sequence state as llama_state_seq_get_data writes it
// (llama.cpp's io_magic), followed by the sequence id it was read from.
inline constexpr uint32_t session_seq_state_magic = 0xaf143cd8;

struct session_kv_layout {
    uint32_t n_layer    = 0;
    uint32_t n_head_kv  = 0;
    uint32_t head_dim_k = 0;
    uint32_t head_dim_v = 0;
    int32_t  k_type     = -1;  // ggml_type
    int32_t  v_type     = -1;  // ggml_type
    uint32_t v_trans    = 0;

    bool operator==(const session_kv_layout & o) const {
        return n_layer == o.n_layer && n_head_kv == o.n_head_kv
            && head_dim_k == o.head_dim_k && head_dim_v == o.head_dim_v
            && k_type == o.k_type && v_type == o.v_type
            && v_trans == o.v_trans;
    }
    bool operator!=(const session_kv_layout & o) const { return !(*this == o); }

    // Bytes of one position in one layer: its K row plus its V values.
    size_t k_row_bytes() const;
    size_t v_pos_bytes() const;
};

struct session_part_header {
    uint32_t          format_version   = session_part_format_version;
    std::string       session_id;
    uint32_t          from             = 0;
    uint32_t          to               = 0;
    uint64_t          model_id         = 0;
    session_kv_layout layout;
    uint64_t          prefix_hash      = 0;
    uint64_t          payload_bytes    = 0;
    uint64_t          payload_checksum = 0;
    uint64_t          header_checksum  = 0;
};

struct session_part {
    session_part_header  header;
    std::vector<uint8_t> payload;
    // Time the exporting engine's task spent on this part. Local to the
    // process that exported it: not part of the wire format, not checked.
    int64_t              engine_us = 0;
};

// FNV-1a 64 over bytes, continuing from `h`.
uint64_t session_fnv1a(const void * data, size_t n,
                       uint64_t h = 0xcbf29ce484222325ull);

// FNV-1a 64 over the token ids as int32 little-endian bytes: the
// prefix_hash of a part that starts after these tokens.
uint64_t session_tokens_hash(const llama_token * tokens, size_t n);

// FNV-1a 64 over the model's description, parameter count, size and
// every GGUF metadata key and value, sorted by key (values cut at 4096
// bytes). Two files with the same metadata and different weights get
// the same id.
uint64_t session_model_id(const llama_model * model);

// Empty if parts can be made for this model; otherwise the reason.
std::string session_model_unsupported(const llama_model * model);

// Header checksum as the wire format defines it.
uint64_t session_part_header_checksum(const session_part_header & h);

// Payload size the header's range and layout require.
uint64_t session_part_expected_payload(const session_part_header & h);

// Fill payload_bytes, payload_checksum and header_checksum.
void session_part_seal(session_part & part);

// Empty if the part is internally consistent (version, sizes,
// checksums, range); otherwise the reason. Does not compare it with
// any engine or session.
std::string session_part_check(const session_part & part);

std::vector<uint8_t> session_part_to_bytes(const session_part & part);
// Throws std::runtime_error on a short, truncated or foreign buffer, or
// an unknown format version. Checksums are checked by session_part_check.
session_part session_part_from_bytes(const uint8_t * data, size_t n);

// The token ids a part carries.
std::vector<llama_token> session_part_tokens(const session_part & part);

// One part covering parts[0].from to parts.back().to, made from
// consecutive parts of one session. Throws on a gap, an overlap, or
// parts that disagree on session, model or layout.
session_part session_parts_merge(const std::vector<session_part> & parts);

// The first tokens of a part: [part.from, to), with the same prefix hash.
// For a store that keeps a session as parts and gets one that starts
// inside its last part (the session was trimmed there). Throws
// std::runtime_error on a part that fails session_part_check, or if `to`
// isn't in (part.from, part.to]; `to` == part.to gives the part itself.
session_part session_part_head(const session_part & part, uint32_t to);

// ---- llama.cpp sequence state ----------------------------------------
// The output of llama_state_seq_get_data or
// llama_state_seq_get_data_range for one sequence, indexed in place (no
// copy of the KV data). Cells are kept in llama.cpp's order;
// by_pos lists them in position order.
struct session_seq_state {
    const uint8_t *        data     = nullptr;
    size_t                 size     = 0;
    uint32_t               n_stream = 0;
    uint32_t               n_cells  = 0;
    bool                   has_layout = false;  // false when empty
    session_kv_layout      layout;
    std::vector<llama_pos> cell_pos;  // per cell, llama.cpp's order
    std::vector<uint32_t>  by_pos;    // cell indices sorted by position
    std::vector<size_t>    k_off;     // per layer: offset of its K block
    std::vector<size_t>    v_off;     // per layer: offset of its V block
};

// Index a sequence's state. n_head_kv comes from the model and turns
// row sizes into head dimensions. Throws std::runtime_error if the
// state is not in the supported form.
session_seq_state session_seq_state_parse(const uint8_t * data, size_t n,
                                          uint32_t n_head_kv);

// A part for positions [from, to) of a session whose tokens are
// `tokens`. `st` is the state of the whole session or of a range that
// covers [from, to): it must hold exactly one cell for every position
// from its lowest to its highest. Throws std::runtime_error otherwise.
session_part session_part_from_state(const session_seq_state &        st,
                                     const std::vector<llama_token> & tokens,
                                     const std::string &              session_id,
                                     uint64_t                         model_id,
                                     uint32_t                         from,
                                     uint32_t                         to);

// A sequence state, ready for llama_state_seq_set_data, holding the
// cells of `base` (the importing engine's current state of the
// session, possibly empty) followed by those of `parts`, in position
// order. The parts must continue base without a gap. Throws
// std::runtime_error on a gap or a layout that differs from base.
std::vector<uint8_t> session_seq_state_append(
    const session_seq_state & base, const std::vector<session_part> & parts);
