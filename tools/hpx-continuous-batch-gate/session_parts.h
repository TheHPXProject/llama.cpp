// Session range parts: a resident session's KV state for the token
// positions [from, to) only, in a format that can travel between
// engines and be checked on arrival.
//
// A part is a header followed by a payload. Wire format, version 2, all
// integers little-endian:
//
//   offset  size  field
//        0     4  magic "IXSP"
//        4     4  format_version (2)
//        8     4  header_bytes: size of the whole header, = 96 + L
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
//       56     4  tile: 0 for rows, 32 for tiles
//       60     8  prefix_hash: hash of the session's tokens [0, from)
//       68     8  payload_bytes
//       76     8  payload_checksum: session_payload_checksum of the payload
//       84     4  L: length of the session id
//       88     L  session id
//     88+L     8  header_checksum: FNV-1a 64 of header bytes [0, 88+L)
//
// Payload with rows (tile == 0), with c = to - from, in position order:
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
// Payload with tiles (tile == 32), for a device that keeps its KV cache so
// (the Tensix cores): both types are BF16, v_trans is 0, and the head
// dimensions are multiples of 32.
//
//   c token ids (int32)
//   for each layer 0 .. n_layer-1, for K and then V, for each head:
//     the rows of tiles from / 32 .. (to - 1) / 32, each with
//     head_dim / 32 tiles of 32 positions x 32 elements
//
// A tile is four faces of 16 x 16 values (top left, top right, bottom
// left, bottom right), each row by row; a position is a row of the tile.
// from and to are exact, but the data is whole rows of tiles: two parts
// that meet inside a row both have it, and the later one's counts. So its
// values before `from` have to be those of the same session. The values
// from `to` on are zero: the same positions give the same bytes, and
// nothing of another session gets into a part.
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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

inline constexpr uint32_t session_part_format_version = 2;

// Positions and elements in a tile, see above
inline constexpr uint32_t session_tile = 32;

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
    uint32_t tile       = 0;   // 0: rows, session_tile: tiles

    bool operator==(const session_kv_layout & o) const {
        return n_layer == o.n_layer && n_head_kv == o.n_head_kv
            && head_dim_k == o.head_dim_k && head_dim_v == o.head_dim_v
            && k_type == o.k_type && v_type == o.v_type
            && v_trans == o.v_trans && tile == o.tile;
    }
    bool operator!=(const session_kv_layout & o) const { return !(*this == o); }

    // Bytes of one position in one layer: its K row plus its V values. With
    // tiles they aren't in one piece.
    size_t k_row_bytes() const;
    size_t v_pos_bytes() const;
};

struct session_part_header {
    std::string       session_id;
    uint64_t          model_id         = 0;
    uint64_t          prefix_hash      = 0;
    uint64_t          payload_bytes    = 0;
    uint64_t          payload_checksum = 0;
    uint64_t          header_checksum  = 0;
    uint32_t          format_version   = session_part_format_version;
    uint32_t          from             = 0;
    uint32_t          to               = 0;
    session_kv_layout layout;
};

// An allocator that leaves the elements uninitialized where
// std::allocator would value-initialize them (resize, the size
// constructor), for buffers that are written whole right after they are
// sized: KV state copied out of llama.cpp, and payloads that a
// deserializer (HPX) reads into. Zeroing them first would touch every
// byte once more, 100 MiB and more for a whole conversation.
template <typename T>
struct session_no_init_allocator : std::allocator<T> {
    using value_type = T;

    template <typename U>
    struct rebind {
        using other = session_no_init_allocator<U>;
    };

    session_no_init_allocator() noexcept = default;

    template <typename U>
    session_no_init_allocator(const session_no_init_allocator<U> &) noexcept {}

    template <typename U>
    void construct(U * p) noexcept(std::is_nothrow_default_constructible_v<U>) {
        ::new (static_cast<void *>(p)) U;
    }

    template <typename U, typename... Args>
    void construct(U * p, Args &&... args) {
        ::new (static_cast<void *>(p)) U(std::forward<Args>(args)...);
    }
};

// Bytes of KV state and of part payloads (see session_no_init_allocator)
using session_bytes = std::vector<uint8_t, session_no_init_allocator<uint8_t>>;

// A copy of bytes: sized without zeroing, then copied with memmove. The
// copy constructor of a vector with an allocator other than std::allocator
// constructs byte by byte, which is fast only where the compiler vectorizes
// the loop (at -O3, not at -O2).
inline session_bytes session_bytes_copy(const session_bytes & bytes) {
    session_bytes copy(bytes.size());
    std::copy(bytes.begin(), bytes.end(), copy.begin());
    return copy;
}

struct session_part {
    session_part_header  header;
    session_bytes        payload;
    // Time the exporting engine's task spent on this part. Local to the
    // process that exported it: not part of the wire format, not checked.
    int64_t              engine_us = 0;
};

// Where the time of engine::import_parts went, in microseconds. Only engine_us
// keeps the engine from its steps if the import runs beside them.
struct session_import_times {
    // until the engine began with it: the current step, operations before it,
    // and the wait for a slot
    int64_t waited_us    = 0;
    // another task, while the engine hadn't begun yet or after that; 0 if
    // engine_us includes it
    int64_t checked_us   = 0;
    // on the engine's task, with the eviction of another session
    int64_t engine_us    = 0;
    // another task; 0 if engine_us includes it
    int64_t written_us   = 0;
    // from there until the engine made the session resident
    int64_t taken_over_us = 0;
};

// A copy of a part, its payload copied as session_bytes_copy does
inline session_part session_part_copy(const session_part & part) {
    return {part.header, session_bytes_copy(part.payload), part.engine_us};
}

// FNV-1a 64 over bytes, continuing from `h`.
uint64_t session_fnv1a(const void * data, size_t n,
                       uint64_t h = 0xcbf29ce484222325ull);

// The checksum of a payload, which has some 150 KB for each token of a 4B
// model: FNV-1a 64 that takes 8 bytes at a time, as a little-endian integer,
// and the last n % 8 bytes one by one. After each multiplication for 8 bytes,
// h ^= h >> 32: without it, a change of a word's high bits would only reach
// the high bits of the result, and a second such change could undo it.
uint64_t session_payload_checksum(const uint8_t * data, size_t n);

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

// For a part with tiles that is filled in place: the offset in the payload of
// a layer's K or V, the rows of tiles of one head after the other
size_t session_part_tiles_offset(const session_part_header & h, uint32_t layer, bool v);

// Completes a part with tiles whose header has everything but prefix_hash,
// sizes and checksums, and whose payload has the tiles: writes the token ids,
// clears the positions from `to` on, and seals it. `tokens` are the whole
// session's.
void session_part_finish_tiles(session_part & part, const std::vector<llama_token> & tokens);

// The first tokens of a part: [part.from, to), with the same prefix hash.
// For a store that keeps a session as parts and gets one that starts
// inside its last part (the session was trimmed there). Throws
// std::runtime_error on a part that fails session_part_check, or if `to`
// isn't in (part.from, part.to]; `to` == part.to gives the part itself.
session_part session_part_head(const session_part & part, uint32_t to);

// The layout of the same cache with F16 rows (V not transposed), and the one
// with tiles
session_kv_layout session_layout_with_rows(session_kv_layout layout);
session_kv_layout session_layout_with_tiles(session_kv_layout layout);

// Consecutive parts of one session with the layout `wanted`. Parts that have
// it already are copied. Tiles become F16 rows part by part; what
// neighbours share is the later one's, as in session_parts_merge. F16 rows
// become tiles as one part, which has to begin with a row of tiles: parts[0]
// starts at a multiple of 32. Values are rounded to nearest even where the
// other type has fewer digits: F16 values from 65408 on become 65536, and that is
// infinite in F16. Throws std::runtime_error for any other pair of
// layouts, and for parts that don't belong together.
std::vector<session_part> session_parts_with_layout(
    const std::vector<const session_part *> & parts, const session_kv_layout & wanted);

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
// std::runtime_error on a gap, a layout that differs from base, or tiles,
// which such a state doesn't have.
std::vector<uint8_t> session_seq_state_append(
    const session_seq_state & base, const std::vector<session_part> & parts);
