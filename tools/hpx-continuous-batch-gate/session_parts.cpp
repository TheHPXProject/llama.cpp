// Session range parts; see session_parts.h for the format.

#include "session_parts.h"

#include "ggml.h"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace {

constexpr uint8_t k_magic[4]        = {'I', 'X', 'S', 'P'};
constexpr size_t  k_fixed_header    = 88;  // bytes before the session id
constexpr size_t  k_header_overhead = k_fixed_header + 8;
constexpr uint64_t k_fnv_basis      = 0xcbf29ce484222325ull;

[[noreturn]] void bad(const std::string & what) {
    throw std::runtime_error(what);
}

// ---- little-endian wire integers --------------------------------------

template <typename Bytes> void put_u32(Bytes & out, uint32_t v) {
    for (int i = 0; i < 4; i++) out.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
template <typename Bytes> void put_u64(Bytes & out, uint64_t v) {
    for (int i = 0; i < 8; i++) out.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
uint32_t get_u32(const uint8_t * p) {
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) v |= static_cast<uint32_t>(p[i]) << (8 * i);
    return v;
}
uint64_t get_u64(const uint8_t * p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= static_cast<uint64_t>(p[i]) << (8 * i);
    return v;
}

// ---- llama.cpp state: native integers, read in sequence --------------

struct state_reader {
    const uint8_t * p;
    size_t          n;
    size_t          at = 0;

    template <typename T> T get() {
        if (n - at < sizeof(T)) bad("sequence state is truncated");
        T v;
        std::memcpy(&v, p + at, sizeof(T));
        at += sizeof(T);
        return v;
    }
    void skip(uint64_t bytes) {
        if (bytes > n - at) bad("sequence state is truncated");
        at += static_cast<size_t>(bytes);
    }
};

template <typename T, typename Bytes> void put_native(Bytes & out, T v) {
    const size_t at = out.size();
    out.resize(at + sizeof(T));
    std::memcpy(out.data() + at, &v, sizeof(T));
}

template <typename Bytes> void put_bytes(Bytes & out, const uint8_t * p, size_t n) {
    if constexpr (std::is_same_v<Bytes, session_bytes>) {
        // sized without zeroing, then copied with memmove: insert would
        // construct byte by byte with an allocator other than std::allocator
        const size_t at = out.size();
        out.resize(at + n);
        std::copy(p, p + n, out.data() + at);
    } else {
        out.insert(out.end(), p, p + n);
    }
}

// ---- layout ------------------------------------------------------------

bool type_ok(int32_t t) {
    if (t < 0 || t >= GGML_TYPE_COUNT) return false;
    const auto type = static_cast<ggml_type>(t);
    return ggml_blck_size(type) > 0 && ggml_type_size(type) > 0;
}

// Elements in a row of `bytes` bytes of type t, or 0 if it is not whole.
uint64_t row_elements(int32_t t, uint64_t bytes) {
    const auto type = static_cast<ggml_type>(t);
    const uint64_t ts = ggml_type_size(type);
    if (bytes == 0 || bytes % ts != 0) return 0;
    return bytes / ts * static_cast<uint64_t>(ggml_blck_size(type));
}

std::string layout_problem(const session_kv_layout & l) {
    if (l.n_layer == 0 || l.n_head_kv == 0 || l.head_dim_k == 0 || l.head_dim_v == 0) {
        return "layout has a zero dimension";
    }
    if (!type_ok(l.k_type) || !type_ok(l.v_type)) return "layout has an unknown type";
    if (l.v_trans > 1) return "layout has a bad v_trans";
    if (l.tile != 0) {
        if (l.tile != session_tile) return "layout has an unknown tile size";
        if (l.k_type != GGML_TYPE_BF16 || l.v_type != GGML_TYPE_BF16 || l.v_trans != 0) {
            return "layout has tiles of another type than BF16";
        }
        if (l.head_dim_k % session_tile != 0 || l.head_dim_v % session_tile != 0) {
            return "layout heads are not whole tiles";
        }
    }
    const auto kt = static_cast<ggml_type>(l.k_type);
    const auto vt = static_cast<ggml_type>(l.v_type);
    // The 32-bit dimensions can make byte counts that overflow size_t or,
    // times a range's length, the payload size. A position's bytes over all
    // layers stay far below 2^31 in any real model. Every step is checked
    // before it is computed: the products of two 32-bit values fit in 64
    // bits, a product with a type size of at most 2^31 bytes does once the
    // element count is at most 2^31.
    constexpr uint64_t limit = uint64_t(1) << 31;
    const uint64_t nk = uint64_t(l.n_head_kv) * l.head_dim_k;
    const uint64_t nv = uint64_t(l.n_head_kv) * l.head_dim_v;
    if (nk > limit || nv > limit) return "layout is too large";
    if (nk % ggml_blck_size(kt) != 0 || nv % ggml_blck_size(vt) != 0) {
        return "layout rows are not whole blocks";
    }
    if (l.v_trans && ggml_blck_size(vt) != 1) return "transposed V with a block type";
    const uint64_t k_row = nk / ggml_blck_size(kt) * ggml_type_size(kt);
    const uint64_t v_pos = nv / ggml_blck_size(vt) * ggml_type_size(vt);
    if (k_row > limit || v_pos > limit) return "layout is too large";
    const uint64_t per_layer = k_row + v_pos;  // at most 2^32, not 0
    if (l.n_layer > limit / per_layer) return "layout is too large";
    return {};
}

// Where a part's payload keeps what.
struct part_view {
    const uint8_t * p;
    size_t          c;
    size_t          k_row;
    size_t          v_pos;
    size_t          v_el;      // transposed V only
    size_t          n_embd_v;  // transposed V only
    bool            trans;

    part_view(const session_part & part)
        : p(part.payload.data()),
          c(part.header.to - part.header.from),
          k_row(part.header.layout.k_row_bytes()),
          v_pos(part.header.layout.v_pos_bytes()),
          v_el(ggml_type_size(static_cast<ggml_type>(part.header.layout.v_type))),
          n_embd_v(size_t(part.header.layout.n_head_kv) * part.header.layout.head_dim_v),
          trans(part.header.layout.v_trans != 0) {}

    const uint8_t * layer(size_t l) const { return p + 4 * c + l * c * (k_row + v_pos); }
    const uint8_t * k(size_t l, size_t i) const { return layer(l) + i * k_row; }
    const uint8_t * v_block(size_t l) const { return layer(l) + c * k_row; }
    const uint8_t * v_row(size_t l, size_t i) const { return v_block(l) + i * v_pos; }
    const uint8_t * v_run(size_t l, size_t j) const { return v_block(l) + j * c * v_el; }
};

// Where a part with tiles keeps what: the K or the V block of a layer has
// the same number of rows of tiles for each head.
struct tiles_view {
    const uint8_t * p;
    size_t          c;
    size_t          rows;     // rows of tiles
    size_t          k_bytes;  // bytes of a head's row of tiles
    size_t          v_bytes;
    size_t          heads;

    tiles_view(const session_part_header & h, const uint8_t * payload)
        : p(payload),
          c(h.to - h.from),
          rows((h.to - 1) / session_tile - h.from / session_tile + 1),
          k_bytes(row_bytes(h.layout.head_dim_k)),
          v_bytes(row_bytes(h.layout.head_dim_v)),
          heads(h.layout.n_head_kv) {}

    static size_t row_bytes(size_t head_dim) { return session_tile * head_dim * sizeof(ggml_bf16_t); }

    // the offset of row of tiles `row` (from the part's first) of a head
    size_t at(size_t layer, bool v, size_t head, size_t row) const {
        const size_t before = layer * heads * (k_bytes + v_bytes) + (v ? heads * k_bytes : 0);
        return 4 * c + rows * (before + head * bytes(v)) + row * bytes(v);
    }
    size_t bytes(bool v) const { return v ? v_bytes : k_bytes; }
};

// Where element `el` of position `pos` is in a head's rows of tiles, in values.
// It and the elements up to the next multiple of 16 are next to each other.
size_t index_in_tiles(size_t pos, size_t el, size_t head_dim) {
    constexpr size_t face = session_tile / 2;
    const size_t tile = pos / session_tile * (head_dim / session_tile) + el / session_tile;
    const size_t r = pos % session_tile, e = el % session_tile;
    return tile * session_tile * session_tile + (r / face * 2 + e / face) * face * face + r % face * face + e % face;
}

void same_kind(const session_part & a, const session_part & b) {
    if (a.header.session_id != b.header.session_id) bad("parts are from different sessions");
    if (a.header.model_id != b.header.model_id) bad("parts are from different models");
    if (a.header.layout != b.header.layout) bad("parts have different KV layouts");
}

// Calls f(layer, v, head) in the order of a payload with tiles: for each
// layer the heads of K, then those of V
template <typename F> void for_each_head(const session_kv_layout & l, F && f) {
    for (size_t layer = 0; layer < l.n_layer; layer++) {
        for (const bool v : {false, true}) {
            for (size_t head = 0; head < l.n_head_kv; head++) f(layer, v, head);
        }
    }
}

// Calls f(offset, n) for the n bytes at each offset of a payload with tiles
// that belong to the positions from `h.to` to the end of the last rows of tiles
template <typename F> void for_each_after_the_last(const session_part_header & h, F && f) {
    const tiles_view t(h, nullptr);
    constexpr size_t n = session_tile / 2;
    for_each_head(h.layout, [&](size_t l, bool v, size_t head) {
        const size_t dim = v ? h.layout.head_dim_v : h.layout.head_dim_k;
        const size_t row = t.at(l, v, head, t.rows - 1);
        for (size_t pos = (h.to - 1) % session_tile + 1; pos < session_tile; pos++) {
            for (size_t el = 0; el < dim; el += n) {
                f(row + index_in_tiles(pos, el, dim) * sizeof(ggml_bf16_t), n * sizeof(ggml_bf16_t));
            }
        }
    });
}

void clear_after_the_last(session_part & part) {
    for_each_after_the_last(part.header, [&](size_t at, size_t n) {
        std::fill_n(part.payload.data() + at, n, uint8_t(0));
    });
}

uint64_t continue_tokens_hash(uint64_t h, const session_part & part) {
    // The payload starts with the token ids as int32 little-endian.
    const size_t n = 4 * size_t(part.header.to - part.header.from);
    if (part.payload.size() < n) bad("part is truncated");
    return session_fnv1a(part.payload.data(), n, h);
}

// Whether the parts given to next() belong together: throws at the first one
// that doesn't continue the one before it
struct consecutive_parts {
    const session_part * last = nullptr;
    uint64_t             hash = 0;

    void next(const session_part & p) {
        if (last == nullptr) {
            hash = p.header.prefix_hash;
        } else {
            same_kind(*last, p);
            if (p.header.from != last->header.to) {
                bad("a part starts at " + std::to_string(p.header.from) + ", the previous one ends at " +
                    std::to_string(last->header.to));
            }
            if (p.header.prefix_hash != hash) {
                bad("the part from " + std::to_string(p.header.from) + " does not continue the tokens before it");
            }
        }
        hash = continue_tokens_hash(hash, p);
        last = &p;
    }
};

}  // namespace

size_t session_kv_layout::k_row_bytes() const {
    return ggml_row_size(static_cast<ggml_type>(k_type), int64_t(n_head_kv) * head_dim_k);
}

size_t session_kv_layout::v_pos_bytes() const {
    const auto vt = static_cast<ggml_type>(v_type);
    const int64_t n = int64_t(n_head_kv) * head_dim_v;
    return v_trans ? size_t(n) * ggml_type_size(vt) : ggml_row_size(vt, n);
}

uint64_t session_fnv1a(const void * data, size_t n, uint64_t h) {
    const auto * p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

uint64_t session_payload_checksum(const uint8_t * data, size_t n) {
    const size_t words = n / 8;
    uint64_t h = k_fnv_basis;
    for (size_t i = 0; i < words; i++) {
        h ^= get_u64(data + 8 * i);
        h *= 0x100000001b3ull;
        h ^= h >> 32;
    }
    return session_fnv1a(data + 8 * words, n % 8, h);
}

uint64_t session_tokens_hash(const llama_token * tokens, size_t n) {
    uint64_t h = k_fnv_basis;
    for (size_t i = 0; i < n; i++) {
        uint8_t b[4];
        const auto v = static_cast<uint32_t>(tokens[i]);
        for (int k = 0; k < 4; k++) b[k] = static_cast<uint8_t>(v >> (8 * k));
        h = session_fnv1a(b, 4, h);
    }
    return h;
}

uint64_t session_model_id(const llama_model * model) {
    std::vector<uint8_t> bytes;
    char buf[4096];
    const int32_t nd = llama_model_desc(model, buf, sizeof(buf));
    if (nd > 0) put_bytes(bytes, reinterpret_cast<uint8_t *>(buf), std::min<size_t>(nd, sizeof(buf) - 1));
    put_u64(bytes, llama_model_n_params(model));
    put_u64(bytes, llama_model_size(model));
    uint64_t h = session_fnv1a(bytes.data(), bytes.size());
    // llama.cpp keeps the metadata in a hash map, so its index order is
    // not stable between builds: hash the pairs sorted by key.
    std::vector<std::pair<std::string, std::string>> meta;
    const int32_t n = llama_model_meta_count(model);
    for (int32_t i = 0; i < n; i++) {
        std::string kv[2];
        for (int k = 0; k < 2; k++) {
            const int32_t len = k == 0
                ? llama_model_meta_key_by_index(model, i, buf, sizeof(buf))
                : llama_model_meta_val_str_by_index(model, i, buf, sizeof(buf));
            kv[k].assign(buf, len < 0 ? 0 : std::min<size_t>(len, sizeof(buf) - 1));
        }
        meta.emplace_back(std::move(kv[0]), std::move(kv[1]));
    }
    std::sort(meta.begin(), meta.end());
    const uint8_t sep = 0;
    for (const auto & [key, value] : meta) {
        h = session_fnv1a(key.data(), key.size(), h);
        h = session_fnv1a(&sep, 1, h);
        h = session_fnv1a(value.data(), value.size(), h);
        h = session_fnv1a(&sep, 1, h);
    }
    return h;
}

std::string session_model_unsupported(const llama_model * model) {
    if (llama_model_is_recurrent(model)) return "the model has recurrent memory";
    if (llama_model_is_hybrid(model)) return "the model has hybrid memory";
    if (llama_model_n_swa(model) > 0) return "the model has sliding-window attention layers";
    switch (llama_model_rope_type(model)) {
        case LLAMA_ROPE_TYPE_MROPE:
        case LLAMA_ROPE_TYPE_IMROPE:
        case LLAMA_ROPE_TYPE_VISION:
            return "the model uses several positions per token";
        default:
            break;
    }
    // MLA caches have no V rows, per-layer embeddings keep a record per cell
    if (!llama_state_seq_ranges_appendable(model)) {
        return "the model's KV cache keeps more than K and V rows per cell, or no V rows";
    }
    return {};
}

namespace {

std::vector<uint8_t> header_bytes_unsealed(const session_part_header & h) {
    std::vector<uint8_t> out;
    out.reserve(k_header_overhead + h.session_id.size());
    put_bytes(out, k_magic, 4);
    put_u32(out, h.format_version);
    put_u32(out, static_cast<uint32_t>(k_header_overhead + h.session_id.size()));
    put_u32(out, h.from);
    put_u32(out, h.to);
    put_u64(out, h.model_id);
    put_u32(out, h.layout.n_layer);
    put_u32(out, h.layout.n_head_kv);
    put_u32(out, h.layout.head_dim_k);
    put_u32(out, h.layout.head_dim_v);
    put_u32(out, static_cast<uint32_t>(h.layout.k_type));
    put_u32(out, static_cast<uint32_t>(h.layout.v_type));
    put_u32(out, h.layout.v_trans);
    put_u32(out, h.layout.tile);
    put_u64(out, h.prefix_hash);
    put_u64(out, h.payload_bytes);
    put_u64(out, h.payload_checksum);
    put_u32(out, static_cast<uint32_t>(h.session_id.size()));
    put_bytes(out, reinterpret_cast<const uint8_t *>(h.session_id.data()), h.session_id.size());
    return out;
}

}  // namespace

uint64_t session_part_header_checksum(const session_part_header & h) {
    const std::vector<uint8_t> b = header_bytes_unsealed(h);
    return session_fnv1a(b.data(), b.size());
}

uint64_t session_part_expected_payload(const session_part_header & h) {
    const uint64_t c = h.to > h.from ? h.to - h.from : 0;
    if (h.layout.tile != 0 && c != 0) return tiles_view(h, nullptr).at(h.layout.n_layer, false, 0, 0);
    return 4 * c + uint64_t(h.layout.n_layer) * c *
                       (h.layout.k_row_bytes() + h.layout.v_pos_bytes());
}

void session_part_seal(session_part & part) {
    part.header.payload_bytes    = part.payload.size();
    part.header.payload_checksum = session_payload_checksum(part.payload.data(), part.payload.size());
    part.header.header_checksum  = session_part_header_checksum(part.header);
}

std::string session_part_check(const session_part & part) {
    const session_part_header & h = part.header;
    if (h.format_version != session_part_format_version) {
        return "unknown format version " + std::to_string(h.format_version);
    }
    if (h.header_checksum != session_part_header_checksum(h)) return "header checksum mismatch";
    const std::string lp = layout_problem(h.layout);
    if (!lp.empty()) return lp;
    if (h.from >= h.to) return "empty range";
    if (part.payload.size() != h.payload_bytes) {
        return "payload is " + std::to_string(part.payload.size()) + " bytes, header says " +
               std::to_string(h.payload_bytes);
    }
    if (h.payload_bytes != session_part_expected_payload(h)) {
        return "payload size does not fit the range and layout";
    }
    if (session_payload_checksum(part.payload.data(), part.payload.size()) != h.payload_checksum) {
        return "payload checksum mismatch";
    }
    if (h.layout.tile != 0) {
        bool zero = true;
        for_each_after_the_last(h, [&](size_t at, size_t n) {
            const uint8_t * p = part.payload.data() + at;
            zero = zero && std::all_of(p, p + n, [](uint8_t b) { return b == 0; });
        });
        if (!zero) return "payload has values after its last position";
    }
    return {};
}

std::vector<uint8_t> session_part_to_bytes(const session_part & part) {
    std::vector<uint8_t> out = header_bytes_unsealed(part.header);
    put_u64(out, part.header.header_checksum);
    put_bytes(out, part.payload.data(), part.payload.size());
    return out;
}

session_part session_part_from_bytes(const uint8_t * data, size_t n) {
    if (n < 12) bad("part is truncated");
    if (std::memcmp(data, k_magic, 4) != 0) bad("not a session part");
    session_part part;
    session_part_header & h = part.header;
    h.format_version = get_u32(data + 4);
    if (h.format_version != session_part_format_version) {
        bad("unknown format version " + std::to_string(h.format_version));
    }
    const uint32_t header_bytes = get_u32(data + 8);
    if (header_bytes < k_header_overhead || header_bytes > n) bad("part is truncated");
    h.from              = get_u32(data + 12);
    h.to                = get_u32(data + 16);
    h.model_id          = get_u64(data + 20);
    h.layout.n_layer    = get_u32(data + 28);
    h.layout.n_head_kv  = get_u32(data + 32);
    h.layout.head_dim_k = get_u32(data + 36);
    h.layout.head_dim_v = get_u32(data + 40);
    h.layout.k_type     = static_cast<int32_t>(get_u32(data + 44));
    h.layout.v_type     = static_cast<int32_t>(get_u32(data + 48));
    h.layout.v_trans    = get_u32(data + 52);
    h.layout.tile       = get_u32(data + 56);
    h.prefix_hash       = get_u64(data + 60);
    h.payload_bytes     = get_u64(data + 68);
    h.payload_checksum  = get_u64(data + 76);
    const uint32_t L    = get_u32(data + 84);
    if (uint64_t(k_header_overhead) + L != header_bytes) bad("part header is malformed");
    h.session_id.assign(reinterpret_cast<const char *>(data + k_fixed_header), L);
    h.header_checksum = get_u64(data + k_fixed_header + L);
    if (n - header_bytes < h.payload_bytes) bad("part is truncated");
    if (n - header_bytes > h.payload_bytes) bad("part has bytes after its payload");
    part.payload.assign(data + header_bytes, data + n);
    return part;
}

std::vector<llama_token> session_part_tokens(const session_part & part) {
    const size_t c = part.header.to - part.header.from;
    if (part.payload.size() < 4 * c) bad("part is truncated");
    std::vector<llama_token> out(c);
    for (size_t i = 0; i < c; i++) out[i] = static_cast<llama_token>(get_u32(part.payload.data() + 4 * i));
    return out;
}

session_part session_parts_merge(const std::vector<session_part> & parts) {
    if (parts.empty()) bad("no parts to merge");
    consecutive_parts order;
    for (size_t i = 0; i < parts.size(); i++) {
        const std::string problem = session_part_check(parts[i]);
        if (!problem.empty()) bad("part " + std::to_string(i) + ": " + problem);
        order.next(parts[i]);
    }

    session_part out;
    out.header      = parts[0].header;
    out.header.to   = parts.back().header.to;
    const session_kv_layout & L = out.header.layout;
    const size_t n_embd_v = size_t(L.n_head_kv) * L.head_dim_v;
    const size_t v_el     = ggml_type_size(static_cast<ggml_type>(L.v_type));
    out.payload.reserve(session_part_expected_payload(out.header));

    for (const session_part & p : parts) {
        put_bytes(out.payload, p.payload.data(), 4 * size_t(p.header.to - p.header.from));
    }
    if (L.tile != 0) {
        for_each_head(L, [&](size_t l, bool v, size_t head) {
            for (size_t i = 0; i < parts.size(); i++) {
                // without the last row if the next part has it, too
                const tiles_view t(parts[i].header, parts[i].payload.data());
                const bool shared = i + 1 < parts.size() && parts[i].header.to % session_tile != 0;
                put_bytes(out.payload, t.p + t.at(l, v, head, 0), (t.rows - (shared ? 1 : 0)) * t.bytes(v));
            }
        });
        session_part_seal(out);
        return out;
    }
    for (size_t l = 0; l < L.n_layer; l++) {
        for (const session_part & p : parts) {
            const part_view v(p);
            put_bytes(out.payload, v.k(l, 0), v.c * v.k_row);
        }
        if (!L.v_trans) {
            for (const session_part & p : parts) {
                const part_view v(p);
                put_bytes(out.payload, v.v_row(l, 0), v.c * v.v_pos);
            }
        } else {
            for (size_t j = 0; j < n_embd_v; j++) {
                for (const session_part & p : parts) {
                    const part_view v(p);
                    put_bytes(out.payload, v.v_run(l, j), v.c * v_el);
                }
            }
        }
    }
    session_part_seal(out);
    return out;
}

session_part session_part_head(const session_part & part, uint32_t to) {
    const std::string problem = session_part_check(part);
    if (!problem.empty()) bad("head of a part: " + problem);
    const session_part_header & h = part.header;
    if (to <= h.from || to > h.to) {
        bad("head of a part: " + std::to_string(to) + " is not in (" + std::to_string(h.from) + ", " +
            std::to_string(h.to) + "]");
    }
    if (to == h.to) return part;

    session_part out;
    out.header    = h;
    out.header.to = to;
    const session_kv_layout & L = h.layout;
    const size_t n_embd_v = size_t(L.n_head_kv) * L.head_dim_v;
    const size_t v_el     = ggml_type_size(static_cast<ggml_type>(L.v_type));
    const size_t c        = to - h.from;
    const part_view v(part);
    out.payload.reserve(session_part_expected_payload(out.header));

    // the same order as in the part, each block shortened to c positions
    put_bytes(out.payload, part.payload.data(), 4 * c);
    if (L.tile != 0) {
        const tiles_view t(h, part.payload.data());
        const tiles_view cut(out.header, nullptr);
        for_each_head(L, [&](size_t l, bool v, size_t head) {
            put_bytes(out.payload, t.p + t.at(l, v, head, 0), cut.rows * cut.bytes(v));
        });
        clear_after_the_last(out);
        session_part_seal(out);
        return out;
    }
    for (size_t l = 0; l < L.n_layer; l++) {
        put_bytes(out.payload, v.k(l, 0), c * v.k_row);
        if (!L.v_trans) {
            put_bytes(out.payload, v.v_row(l, 0), c * v.v_pos);
        } else {
            for (size_t j = 0; j < n_embd_v; j++) put_bytes(out.payload, v.v_run(l, j), c * v_el);
        }
    }
    session_part_seal(out);
    return out;
}

size_t session_part_tiles_offset(const session_part_header & h, uint32_t layer, bool v) {
    return tiles_view(h, nullptr).at(layer, v, 0, 0);
}

void session_part_finish_tiles(session_part & part, const std::vector<llama_token> & tokens) {
    session_part_header & h = part.header;
    if (h.layout.tile != session_tile) bad("the part has no tiles");
    if (h.from >= h.to || h.to > tokens.size()) bad("the session doesn't have the part's range");
    if (part.payload.size() != session_part_expected_payload(h)) bad("the payload has another size than the range");

    std::vector<uint8_t> ids;
    ids.reserve(4 * size_t(h.to - h.from));
    for (uint32_t i = h.from; i < h.to; i++) put_u32(ids, static_cast<uint32_t>(tokens[i]));
    std::copy(ids.begin(), ids.end(), part.payload.begin());

    clear_after_the_last(part);
    h.prefix_hash = session_tokens_hash(tokens.data(), h.from);
    session_part_seal(part);
}

session_kv_layout session_layout_with_rows(session_kv_layout layout) {
    layout.k_type  = GGML_TYPE_F16;
    layout.v_type  = GGML_TYPE_F16;
    layout.v_trans = 0;
    layout.tile    = 0;
    return layout;
}

session_kv_layout session_layout_with_tiles(session_kv_layout layout) {
    layout.k_type  = GGML_TYPE_BF16;
    layout.v_type  = GGML_TYPE_BF16;
    layout.v_trans = 0;
    layout.tile    = session_tile;
    return layout;
}

namespace {

// Calls f(tiles, rows, n) for each run of n values that are next to each other
// in both layouts, for the positions [from, to) of the part `rows`: their
// offsets in the payload of `tiles`, whose rows of tiles have these positions,
// and in the part's own.
template <typename F>
void for_each_run(const session_part_header & tiles, const session_part_header & rows, uint32_t from, uint32_t to,
                  F && f) {
    const session_kv_layout & L = rows.layout;
    const tiles_view t(tiles, nullptr);
    const size_t c     = rows.to - rows.from;
    const size_t start = tiles.from / session_tile * session_tile;
    const size_t k_row = L.k_row_bytes();
    const size_t v_row = L.v_pos_bytes();
    for_each_head(L, [&](size_t l, bool v, size_t head) {
        const size_t dim   = v ? L.head_dim_v : L.head_dim_k;
        const size_t block = 4 * c + c * (l * (k_row + v_row) + (v ? k_row : 0));
        const size_t first = t.at(l, v, head, 0);
        constexpr size_t n = session_tile / 2;
        for (size_t pos = from; pos < to; pos++) {
            for (size_t el = 0; el < dim; el += n) {
                f(first + index_in_tiles(pos - start, el, dim) * sizeof(ggml_bf16_t),
                  block + (pos - rows.from) * (v ? v_row : k_row) + (head * dim + el) * sizeof(ggml_fp16_t), n);
            }
        }
    });
}

// Part i of consecutive ones. The positions in its last row of tiles come from
// the last part that has this row, as in session_parts_merge.
session_part tiles_to_rows(const std::vector<const session_part *> & parts, size_t i, const session_kv_layout & rows) {
    const session_part & part = *parts[i];
    const uint32_t last_row   = (part.header.to - 1) / session_tile;
    const auto next = std::find_if(parts.begin() + ptrdiff_t(i) + 1, parts.end(), [&](const session_part * p) {
        return p->header.from / session_tile != last_row;
    });
    const session_part & last  = **(next - 1);
    const uint32_t       split = std::max(part.header.from, last_row * session_tile);

    session_part out;
    out.header        = part.header;
    out.header.layout = rows;
    out.payload.resize(session_part_expected_payload(out.header));
    std::copy_n(part.payload.data(), 4 * size_t(part.header.to - part.header.from), out.payload.data());
    auto convert = [&](const session_part & source, uint32_t begin, uint32_t end) {
        for_each_run(source.header, out.header, begin, end, [&](size_t from, size_t to, size_t n) {
            // copied, as the payload may not be aligned for the types
            float       f[session_tile / 2];
            ggml_bf16_t b[session_tile / 2];
            ggml_fp16_t h[session_tile / 2];
            std::memcpy(b, source.payload.data() + from, n * sizeof(b[0]));
            ggml_bf16_to_fp32_row(b, f, int64_t(n));
            ggml_fp32_to_fp16_row(f, h, int64_t(n));
            std::memcpy(out.payload.data() + to, h, n * sizeof(h[0]));
        });
    };
    convert(part, part.header.from, split);
    convert(last, split, part.header.to);
    session_part_seal(out);
    return out;
}

// One part of consecutive ones, the first of which begins with a row of tiles
session_part rows_to_tiles(const std::vector<const session_part *> & parts, const session_kv_layout & tiles) {
    session_part out;
    out.header        = parts.front()->header;
    out.header.to     = parts.back()->header.to;
    out.header.layout = tiles;
    out.payload.resize(session_part_expected_payload(out.header));
    uint8_t * tokens = out.payload.data();
    for (const session_part * part : parts) {
        const session_part_header & h_rows = part->header;
        tokens = std::copy_n(part->payload.data(), 4 * size_t(part->header.to - part->header.from), tokens);
        for_each_run(out.header, h_rows, h_rows.from, h_rows.to, [&](size_t to, size_t from, size_t n) {
            float       f[session_tile / 2];
            ggml_bf16_t b[session_tile / 2];
            ggml_fp16_t h[session_tile / 2];
            std::memcpy(h, part->payload.data() + from, n * sizeof(h[0]));
            ggml_fp16_to_fp32_row(h, f, int64_t(n));
            ggml_fp32_to_bf16_row(f, b, int64_t(n));
            std::memcpy(out.payload.data() + to, b, n * sizeof(b[0]));
        });
    }
    clear_after_the_last(out);
    session_part_seal(out);
    return out;
}

}  // namespace

std::vector<session_part> session_parts_with_layout(const std::vector<const session_part *> & parts,
                                                    const session_kv_layout & wanted) {
    std::vector<session_part> out;
    if (parts.empty()) return out;
    consecutive_parts order;
    for (const session_part * p : parts) order.next(*p);

    const session_kv_layout has = parts[0]->header.layout;
    if (has == wanted) {
        out.reserve(parts.size());
        std::transform(parts.begin(), parts.end(), std::back_inserter(out),
                       [](const session_part * p) { return session_part_copy(*p); });
        return out;
    }

    const bool to_rows  = has.tile != 0 && wanted == session_layout_with_rows(has);
    const bool to_tiles = wanted.tile != 0 && has == session_layout_with_rows(has) &&
                          wanted == session_layout_with_tiles(has);
    if (!to_rows && !to_tiles) bad("parts can't be converted between these KV layouts");
    for (const session_part * p : parts) {
        const std::string problem = session_part_check(*p);
        if (!problem.empty()) bad("conversion of a part: " + problem);
    }
    if (to_rows) {
        out.reserve(parts.size());
        for (size_t i = 0; i < parts.size(); i++) out.push_back(tiles_to_rows(parts, i, wanted));
        return out;
    }
    if (parts[0]->header.from % session_tile != 0) bad("the parts don't begin with a row of tiles");
    const std::string problem = layout_problem(wanted);
    if (!problem.empty()) bad(problem);
    out.push_back(rows_to_tiles(parts, wanted));
    return out;
}

session_seq_state session_seq_state_parse(const uint8_t * data, size_t n, uint32_t n_head_kv) {
    if (n_head_kv == 0) bad("n_head_kv is 0");
    session_seq_state st;
    st.data = data;
    st.size = n;
    state_reader r{data, n};
    if (r.get<uint32_t>() != session_seq_state_magic) bad("sequence state has the wrong magic");
    (void) r.get<llama_seq_id>();  // the sequence it was read from
    st.n_stream = r.get<uint32_t>();
    if (st.n_stream == 0) bad("sequence state has no streams");

    for (uint32_t s = 0; s < st.n_stream; s++) {
        const uint32_t cells = r.get<uint32_t>();
        if (cells == 0) continue;
        if (st.n_cells != 0) bad("sequence state has cells in more than one stream");
        st.n_cells = cells;

        st.cell_pos.resize(cells);
        for (uint32_t i = 0; i < cells; i++) {
            st.cell_pos[i] = r.get<llama_pos>();
            if (r.get<uint32_t>() != 1) bad("a cell belongs to more than one sequence");
            (void) r.get<llama_seq_id>();
        }

        const uint32_t v_trans = r.get<uint32_t>();
        const uint32_t n_layer = r.get<uint32_t>();
        if (v_trans > 1 || n_layer == 0) bad("sequence state has a bad data header");
        // llama.cpp rotates K and V only in quantized caches; the rotation
        // isn't part of the layout, so a part could be loaded into a cache
        // that rotates differently
        const uint32_t n_rot_k = r.get<uint32_t>();
        const uint32_t n_rot_v = r.get<uint32_t>();
        if (n_rot_k != 0 || n_rot_v != 0) bad("rotated KV caches are not supported");

        int32_t  k_type = -1, v_type = -1;
        uint64_t k_row = 0, v_row = 0, n_embd_v = 0;
        for (uint32_t l = 0; l < n_layer; l++) {
            const int32_t  t   = r.get<int32_t>();
            const uint64_t row = r.get<uint64_t>();
            if (l == 0) { k_type = t; k_row = row; }
            else if (t != k_type || row != k_row) bad("K type or row size differs between layers");
            st.k_off.push_back(r.at);
            r.skip(uint64_t(cells) * row);
        }
        if (!type_ok(k_type)) bad("unknown K type");
        for (uint32_t l = 0; l < n_layer; l++) {
            const int32_t t = r.get<int32_t>();
            if (!v_trans) {
                const uint64_t row = r.get<uint64_t>();
                if (l == 0) { v_type = t; v_row = row; }
                else if (t != v_type || row != v_row) bad("V type or row size differs between layers");
                st.v_off.push_back(r.at);
                r.skip(uint64_t(cells) * row);
            } else {
                const uint32_t el   = r.get<uint32_t>();
                const uint32_t embd = r.get<uint32_t>();
                if (l == 0) { v_type = t; v_row = el; n_embd_v = embd; }
                else if (t != v_type || el != v_row || embd != n_embd_v) bad("V layout differs between layers");
                if (!type_ok(t) || el != ggml_type_size(static_cast<ggml_type>(t))) bad("bad V element size");
                st.v_off.push_back(r.at);
                r.skip(uint64_t(embd) * cells * el);
            }
        }
        if (!type_ok(v_type)) bad("unknown V type");

        const uint64_t n_embd_k = row_elements(k_type, k_row);
        if (!v_trans) n_embd_v = row_elements(v_type, v_row);
        if (n_embd_k == 0 || n_embd_v == 0 || n_embd_k % n_head_kv != 0 || n_embd_v % n_head_kv != 0) {
            bad("row sizes do not fit n_head_kv");
        }
        st.has_layout = true;
        st.layout.n_layer    = n_layer;
        st.layout.n_head_kv  = n_head_kv;
        st.layout.head_dim_k = static_cast<uint32_t>(n_embd_k / n_head_kv);
        st.layout.head_dim_v = static_cast<uint32_t>(n_embd_v / n_head_kv);
        st.layout.k_type     = k_type;
        st.layout.v_type     = v_type;
        st.layout.v_trans    = v_trans;
        if (st.layout.k_row_bytes() != k_row || (!v_trans && st.layout.v_pos_bytes() != v_row)) {
            bad("row sizes do not fit the types");
        }
    }
    // Anything left over is memory this format does not describe, for
    // example a second cache.
    if (r.at != n) bad("sequence state has bytes this format does not describe");

    st.by_pos.resize(st.n_cells);
    std::iota(st.by_pos.begin(), st.by_pos.end(), 0u);
    std::stable_sort(st.by_pos.begin(), st.by_pos.end(),
                     [&](uint32_t a, uint32_t b) { return st.cell_pos[a] < st.cell_pos[b]; });
    return st;
}

namespace {

// True if the state holds exactly one cell for each of its n_cells
// positions first, first + 1, ...
bool one_cell_per_position(const session_seq_state & st, llama_pos first) {
    for (size_t i = 0; i < st.n_cells; i++) {
        if (st.cell_pos[st.by_pos[i]] != first + static_cast<llama_pos>(i)) return false;
    }
    return true;
}

}  // namespace

session_part session_part_from_state(const session_seq_state &        st,
                                     const std::vector<llama_token> & tokens,
                                     const std::string &              session_id,
                                     uint64_t                         model_id,
                                     uint32_t                         from,
                                     uint32_t                         to) {
    if (from >= to) bad("empty range");
    if (to > tokens.size()) {
        bad("range ends at " + std::to_string(to) + ", the session has " + std::to_string(tokens.size()) + " tokens");
    }
    if (!st.has_layout) bad("the state holds no cells");
    const llama_pos first = st.cell_pos[st.by_pos[0]];
    if (first < 0 || !one_cell_per_position(st, first)) bad("the KV cells are not one per token position");
    if (uint32_t(first) > from || size_t(first) + st.n_cells < to || size_t(first) + st.n_cells > tokens.size()) {
        bad("the state does not cover the range");
    }
    // by_pos index of position p: p - first.
    const uint32_t lo = from - uint32_t(first);
    const uint32_t hi = to - uint32_t(first);

    session_part part;
    session_part_header & h = part.header;
    h.session_id  = session_id;
    h.from        = from;
    h.to          = to;
    h.model_id    = model_id;
    h.layout      = st.layout;
    h.prefix_hash = session_tokens_hash(tokens.data(), from);

    const session_kv_layout & L = st.layout;
    const size_t k_row = L.k_row_bytes();
    const size_t v_pos = L.v_pos_bytes();
    const size_t v_el  = ggml_type_size(static_cast<ggml_type>(L.v_type));
    const size_t n_embd_v = size_t(L.n_head_kv) * L.head_dim_v;
    part.payload.reserve(session_part_expected_payload(h));

    for (uint32_t i = from; i < to; i++) put_u32(part.payload, static_cast<uint32_t>(tokens[i]));
    for (size_t l = 0; l < L.n_layer; l++) {
        for (uint32_t i = lo; i < hi; i++) {
            put_bytes(part.payload, st.data + st.k_off[l] + size_t(st.by_pos[i]) * k_row, k_row);
        }
        if (!L.v_trans) {
            for (uint32_t i = lo; i < hi; i++) {
                put_bytes(part.payload, st.data + st.v_off[l] + size_t(st.by_pos[i]) * v_pos, v_pos);
            }
        } else {
            for (size_t j = 0; j < n_embd_v; j++) {
                for (uint32_t i = lo; i < hi; i++) {
                    const size_t cell = st.by_pos[i];
                    put_bytes(part.payload, st.data + st.v_off[l] + (j * st.n_cells + cell) * v_el, v_el);
                }
            }
        }
    }
    session_part_seal(part);
    return part;
}

std::vector<uint8_t> session_seq_state_append(const session_seq_state &         base,
                                              const std::vector<session_part> & parts) {
    if (parts.empty()) bad("no parts to append");
    if (base.n_stream == 0) bad("base state has no streams");
    const uint32_t n_base = base.n_cells;
    if (n_base != 0 && !one_cell_per_position(base, 0)) bad("the KV cells are not one per token position");

    const session_kv_layout & L = parts[0].header.layout;
    if (L.tile != 0) bad("a sequence state has no tiles");
    if (base.has_layout && base.layout != L) bad("the part's KV layout differs from the session's");
    uint32_t end = n_base;
    for (size_t i = 0; i < parts.size(); i++) {
        const std::string problem = session_part_check(parts[i]);
        if (!problem.empty()) bad(problem);
        same_kind(parts[0], parts[i]);
        if (parts[i].header.from != end) {
            bad("part starts at " + std::to_string(parts[i].header.from) + ", the session ends at " +
                std::to_string(end));
        }
        end = parts[i].header.to;
    }
    const uint32_t total = end;

    const size_t k_row = L.k_row_bytes();
    const size_t v_pos = L.v_pos_bytes();
    const size_t v_el  = ggml_type_size(static_cast<ggml_type>(L.v_type));
    const size_t n_embd_v = size_t(L.n_head_kv) * L.head_dim_v;

    std::vector<uint8_t> out;
    out.reserve(12 + 4 * size_t(base.n_stream) + size_t(total) * 12 + 16 +
                size_t(L.n_layer) * (24 + size_t(total) * (k_row + v_pos)));
    put_native<uint32_t>(out, session_seq_state_magic);
    put_native<llama_seq_id>(out, 0);  // llama.cpp loads into the destination instead
    put_native<uint32_t>(out, base.n_stream);
    // All cells go into the first stream entry: llama.cpp loads a
    // sequence's cells into that sequence's own stream, whichever entry
    // holds them.
    put_native<uint32_t>(out, total);
    for (uint32_t i = 0; i < total; i++) {
        put_native<llama_pos>(out, static_cast<llama_pos>(i));
        put_native<uint32_t>(out, 1);
        put_native<llama_seq_id>(out, 0);  // llama.cpp uses the destination instead
    }
    put_native<uint32_t>(out, L.v_trans);
    put_native<uint32_t>(out, L.n_layer);
    put_native<uint32_t>(out, 0);  // n_rot_k
    put_native<uint32_t>(out, 0);  // n_rot_v
    for (size_t l = 0; l < L.n_layer; l++) {
        put_native<int32_t>(out, L.k_type);
        put_native<uint64_t>(out, k_row);
        for (uint32_t i = 0; i < n_base; i++) {
            put_bytes(out, base.data + base.k_off[l] + size_t(base.by_pos[i]) * k_row, k_row);
        }
        for (const session_part & p : parts) {
            const part_view v(p);
            put_bytes(out, v.k(l, 0), v.c * k_row);
        }
    }
    for (size_t l = 0; l < L.n_layer; l++) {
        put_native<int32_t>(out, L.v_type);
        if (!L.v_trans) {
            put_native<uint64_t>(out, v_pos);
            for (uint32_t i = 0; i < n_base; i++) {
                put_bytes(out, base.data + base.v_off[l] + size_t(base.by_pos[i]) * v_pos, v_pos);
            }
            for (const session_part & p : parts) {
                const part_view v(p);
                put_bytes(out, v.v_row(l, 0), v.c * v_pos);
            }
        } else {
            put_native<uint32_t>(out, static_cast<uint32_t>(v_el));
            put_native<uint32_t>(out, static_cast<uint32_t>(n_embd_v));
            for (size_t j = 0; j < n_embd_v; j++) {
                for (uint32_t i = 0; i < n_base; i++) {
                    put_bytes(out, base.data + base.v_off[l] + (j * base.n_cells + base.by_pos[i]) * v_el, v_el);
                }
                for (const session_part & p : parts) {
                    const part_view v(p);
                    put_bytes(out, v.v_run(l, j), v.c * v_el);
                }
            }
        }
    }
    for (uint32_t s = 1; s < base.n_stream; s++) put_native<uint32_t>(out, 0);
    return out;
}
