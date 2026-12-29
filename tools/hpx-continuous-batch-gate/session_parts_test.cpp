// Unit test for session_parts: no model, no engine, no HPX. Builds
// sequence states in llama.cpp's format (cells out of position order,
// in the second of three streams, V plain and transposed), cuts them
// into parts and checks that the parts travel, merge and rebuild the
// same KV data, and that broken or misplaced parts are refused. The same for
// parts with tiles, and the conversion between tiles and rows.
//
// Prints one line per check and a final
//   SESSION_PARTS_TEST pass=<n> fail=<n>
// Exit code 0 only if every check passed.

#include "session_parts.h"

#include "ggml.h"

#include <cstdio>
#include <cstring>
#include <functional>
#include <iterator>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

int n_pass = 0;
int n_fail = 0;

void check(const std::string & name, bool ok) {
    std::printf("CHECK %s ok=%d\n", name.c_str(), ok ? 1 : 0);
    (ok ? n_pass : n_fail)++;
}

bool throws(const std::function<void()> & f) {
    try {
        f();
    } catch (const std::runtime_error &) {
        return true;
    }
    return false;
}

template <typename T> void put(std::vector<uint8_t> & out, T v) {
    const size_t at = out.size();
    out.resize(at + sizeof(T));
    std::memcpy(out.data() + at, &v, sizeof(T));
}

// The byte a synthetic cache holds for (layer, position, K or V, index).
uint8_t value(size_t layer, int pos, int kind, size_t b) {
    return static_cast<uint8_t>(layer * 31 + size_t(pos) * 7 + b * 3 + size_t(kind) * 101);
}

struct shape {
    uint32_t n_layer   = 3;
    uint32_t n_head_kv = 2;
    uint32_t head_dim  = 8;
    uint32_t v_trans   = 0;
    uint32_t n_stream  = 3;
    uint32_t stream    = 1;  // the stream that holds the cells
};

// A sequence state as llama_state_seq_get_data writes it, F16 K and V,
// with the cells in the order given by `cell_pos`.
std::vector<uint8_t> make_state(const shape & sh, const std::vector<int> & cell_pos) {
    const size_t n_embd = size_t(sh.n_head_kv) * sh.head_dim;
    const size_t el     = ggml_type_size(GGML_TYPE_F16);
    const size_t row    = n_embd * el;
    std::vector<uint8_t> out;
    put<uint32_t>(out, session_seq_state_magic);
    put<int32_t>(out, 2);  // the sequence id in the donor
    put<uint32_t>(out, sh.n_stream);
    for (uint32_t s = 0; s < sh.n_stream; s++) {
        if (s != sh.stream || cell_pos.empty()) {
            put<uint32_t>(out, 0);
            continue;
        }
        put<uint32_t>(out, static_cast<uint32_t>(cell_pos.size()));
        for (int p : cell_pos) {
            put<int32_t>(out, p);
            put<uint32_t>(out, 1);
            put<int32_t>(out, 2);  // the sequence id in the donor
        }
        put<uint32_t>(out, sh.v_trans);
        put<uint32_t>(out, sh.n_layer);
        put<uint32_t>(out, 0);  // n_rot_k
        put<uint32_t>(out, 0);  // n_rot_v
        for (size_t l = 0; l < sh.n_layer; l++) {
            put<int32_t>(out, GGML_TYPE_F16);
            put<uint64_t>(out, row);
            for (int p : cell_pos) {
                for (size_t b = 0; b < row; b++) out.push_back(value(l, p, 0, b));
            }
        }
        for (size_t l = 0; l < sh.n_layer; l++) {
            put<int32_t>(out, GGML_TYPE_F16);
            if (!sh.v_trans) {
                put<uint64_t>(out, row);
                for (int p : cell_pos) {
                    for (size_t b = 0; b < row; b++) out.push_back(value(l, p, 1, b));
                }
            } else {
                put<uint32_t>(out, static_cast<uint32_t>(el));
                put<uint32_t>(out, static_cast<uint32_t>(n_embd));
                for (size_t j = 0; j < n_embd; j++) {
                    for (int p : cell_pos) {
                        for (size_t b = 0; b < el; b++) out.push_back(value(l, p, 1, j * el + b));
                    }
                }
            }
        }
    }
    return out;
}

// True if a parsed state holds positions 0..n-1 with the synthetic values.
bool holds_values(const session_seq_state & st, const shape & sh, size_t n) {
    if (st.n_cells != n) return false;
    const size_t n_embd = size_t(sh.n_head_kv) * sh.head_dim;
    const size_t el     = ggml_type_size(GGML_TYPE_F16);
    const size_t row    = n_embd * el;
    for (size_t i = 0; i < n; i++) {
        const uint32_t c = st.by_pos[i];
        if (st.cell_pos[c] != static_cast<llama_pos>(i)) return false;
        for (size_t l = 0; l < sh.n_layer; l++) {
            for (size_t b = 0; b < row; b++) {
                if (st.data[st.k_off[l] + c * row + b] != value(l, int(i), 0, b)) return false;
                const uint8_t v = sh.v_trans
                    ? st.data[st.v_off[l] + ((b / el) * st.n_cells + c) * el + b % el]
                    : st.data[st.v_off[l] + c * row + b];
                if (v != value(l, int(i), 1, b)) return false;
            }
        }
    }
    return true;
}

bool same_header(const session_part_header & a, const session_part_header & b) {
    return a.format_version == b.format_version && a.session_id == b.session_id &&
           a.from == b.from && a.to == b.to && a.model_id == b.model_id &&
           a.layout == b.layout && a.prefix_hash == b.prefix_hash &&
           a.payload_bytes == b.payload_bytes && a.payload_checksum == b.payload_checksum &&
           a.header_checksum == b.header_checksum;
}

bool same_part(const session_part & a, const session_part & b) {
    return same_header(a.header, b.header) && a.payload == b.payload;
}

void run(uint32_t v_trans) {
    const std::string tag = v_trans ? "vtrans1." : "vtrans0.";
    shape sh;
    sh.v_trans = v_trans;
    const size_t n = 37;
    // Cells out of position order, as a cache that wrapped around might hold them.
    std::vector<int> cell_pos;
    for (int i = 20; i < 37; i++) cell_pos.push_back(i);
    for (int i = 0; i < 20; i++) cell_pos.push_back(i);
    std::vector<llama_token> tokens(n);
    for (size_t i = 0; i < n; i++) tokens[i] = static_cast<llama_token>(1000 + i);
    const uint64_t model = 0x1234abcd5678ef00ull;

    const std::vector<uint8_t> state = make_state(sh, cell_pos);
    const session_seq_state    st    = session_seq_state_parse(state.data(), state.size(), sh.n_head_kv);
    check(tag + "parse_layout",
          st.has_layout && st.n_stream == 3 && st.layout.n_layer == 3 && st.layout.n_head_kv == 2 &&
              st.layout.head_dim_k == 8 && st.layout.head_dim_v == 8 &&
              st.layout.k_type == GGML_TYPE_F16 && st.layout.v_trans == v_trans);
    check(tag + "parse_values", holds_values(st, sh, n));

    std::vector<session_part> parts;
    const uint32_t cuts[] = {0, 5, 17, 37};
    for (int i = 0; i < 3; i++) {
        parts.push_back(session_part_from_state(st, tokens, "s0", model, cuts[i], cuts[i + 1]));
    }
    const session_part whole = session_part_from_state(st, tokens, "s0", model, 0, 37);
    check(tag + "parts_consistent", session_part_check(parts[0]).empty() &&
                                        session_part_check(parts[1]).empty() &&
                                        session_part_check(parts[2]).empty());
    check(tag + "part_size", parts[1].payload.size() ==
                                 12 * (4 + 3 * (32 + 32)) &&
                                 parts[1].header.payload_bytes == parts[1].payload.size());
    check(tag + "part_tokens", session_part_tokens(parts[1]) ==
                                   std::vector<llama_token>(tokens.begin() + 5, tokens.begin() + 17));

    const std::vector<uint8_t> wire = session_part_to_bytes(parts[1]);
    check(tag + "wire_size", wire.size() == 96 + 2 + parts[1].payload.size());
    check(tag + "wire_roundtrip", same_part(session_part_from_bytes(wire.data(), wire.size()), parts[1]));

    check(tag + "merge_equals_whole", same_part(session_parts_merge(parts), whole));

    // a head equals the part made for the shorter range
    const session_part tail = session_part_from_state(st, tokens, "s0", model, 5, 37);
    check(tag + "head_equals_range", same_part(session_part_head(tail, 17), parts[1]));
    check(tag + "head_one_token",
          same_part(session_part_head(tail, 6), session_part_from_state(st, tokens, "s0", model, 5, 6)));
    check(tag + "head_whole_is_part", same_part(session_part_head(tail, 37), tail));
    check(tag + "head_of_whole", same_part(session_part_head(whole, 5), parts[0]));
    check(tag + "refuse_head_empty", throws([&] { session_part_head(tail, 5); }));
    check(tag + "refuse_head_past_end", throws([&] { session_part_head(tail, 38); }));
    session_part bad_tail = tail;
    bad_tail.payload[bad_tail.payload.size() / 2] ^= 0x40;
    check(tag + "refuse_head_corrupt", throws([&] { session_part_head(bad_tail, 17); }));

    session_seq_state empty;
    const std::vector<uint8_t> empty_state = make_state(sh, {});
    empty = session_seq_state_parse(empty_state.data(), empty_state.size(), sh.n_head_kv);
    check(tag + "empty_state", !empty.has_layout && empty.n_cells == 0 && empty.n_stream == 3);

    const std::vector<uint8_t> rebuilt = session_seq_state_append(empty, parts);
    const session_seq_state    rb      = session_seq_state_parse(rebuilt.data(), rebuilt.size(), sh.n_head_kv);
    check(tag + "rebuilt_values", rb.has_layout && rb.layout == st.layout && holds_values(rb, sh, n));
    check(tag + "rebuilt_same_as_whole", session_seq_state_append(empty, {whole}) == rebuilt);

    // Turn by turn: the importer's own state, then the next part.
    const std::vector<uint8_t> step1 = session_seq_state_append(empty, {parts[0], parts[1]});
    const session_seq_state    s1    = session_seq_state_parse(step1.data(), step1.size(), sh.n_head_kv);
    const std::vector<uint8_t> step2 = session_seq_state_append(s1, {parts[2]});
    check(tag + "stepwise_same", step2 == rebuilt);

    // A state that holds only a range of the session, as
    // llama_state_seq_get_data_range returns it.
    std::vector<int> some;
    for (int i = 12; i < 17; i++) some.push_back(i);
    for (int i = 5; i < 12; i++) some.push_back(i);
    const std::vector<uint8_t> range = make_state(sh, some);
    const session_seq_state    sr    = session_seq_state_parse(range.data(), range.size(), sh.n_head_kv);
    check(tag + "range_state_same_part",
          same_part(session_part_from_state(sr, tokens, "s0", model, 5, 17), parts[1]));
    check(tag + "range_state_inner",
          same_part(session_part_from_state(sr, tokens, "s0", model, 7, 13),
                    session_part_from_state(st, tokens, "s0", model, 7, 13)));
    check(tag + "refuse_range_state_before", throws([&] { session_part_from_state(sr, tokens, "s0", model, 4, 17); }));
    check(tag + "refuse_range_state_after", throws([&] { session_part_from_state(sr, tokens, "s0", model, 5, 18); }));
    check(tag + "refuse_no_cells", throws([&] { session_part_from_state(empty, tokens, "s0", model, 0, 5); }));

    // Refusals.
    check(tag + "refuse_gap", throws([&] { session_seq_state_append(empty, {parts[0], parts[2]}); }));
    check(tag + "refuse_not_from_zero", throws([&] { session_seq_state_append(empty, {parts[1]}); }));
    check(tag + "refuse_overlap", throws([&] { session_seq_state_append(s1, {parts[1]}); }));
    check(tag + "refuse_order", throws([&] { session_parts_merge({parts[1], parts[0]}); }));

    session_part bad_payload = parts[2];
    bad_payload.payload[bad_payload.payload.size() / 2] ^= 0x40;
    check(tag + "refuse_payload_corrupt", session_part_check(bad_payload) == "payload checksum mismatch");
    check(tag + "refuse_payload_corrupt_append",
          throws([&] { session_seq_state_append(s1, {bad_payload}); }));

    session_part bad_header = parts[1];
    bad_header.header.from = 6;
    check(tag + "refuse_header_corrupt", session_part_check(bad_header) == "header checksum mismatch");

    session_part short_payload = parts[1];
    short_payload.payload.pop_back();
    check(tag + "refuse_short_payload", !session_part_check(short_payload).empty());

    std::vector<uint8_t> truncated = wire;
    truncated.resize(wire.size() - 10);
    check(tag + "refuse_truncated_bytes",
          throws([&] { session_part_from_bytes(truncated.data(), truncated.size()); }));
    check(tag + "refuse_truncated_header", throws([&] { session_part_from_bytes(wire.data(), 50); }));

    std::vector<uint8_t> v1 = wire;
    v1[4] = 1;
    check(tag + "refuse_version_bytes", throws([&] { session_part_from_bytes(v1.data(), v1.size()); }));
    session_part v1part = parts[1];
    v1part.header.format_version = 1;
    session_part_seal(v1part);
    check(tag + "refuse_version_part", session_part_check(v1part) == "unknown format version 1");

    // Each of these continues where the earlier part ends, so only the
    // property under test is wrong.
    session_part other = session_part_from_state(st, tokens, "s1", model, 5, 17);
    check(tag + "refuse_other_session_merge", throws([&] { session_parts_merge({parts[0], other}); }));
    // The engine's own state carries no session id, so the engine checks
    // a part's session against the import; append can only refuse parts
    // of different sessions given together.
    check(tag + "refuse_other_session_append", throws([&] { session_seq_state_append(empty, {parts[0], other}); }));

    session_part other_model = session_part_from_state(st, tokens, "s0", model + 1, 5, 17);
    check(tag + "refuse_other_model_merge", throws([&] { session_parts_merge({parts[0], other_model}); }));

    std::vector<llama_token> tokens2 = tokens;
    tokens2[3] = 7;
    session_part forked = session_part_from_state(st, tokens2, "s0", model, 5, 17);
    check(tag + "refuse_other_history", throws([&] { session_parts_merge({parts[0], forked}); }));

    check(tag + "refuse_empty_range", throws([&] { session_part_from_state(st, tokens, "s0", model, 5, 5); }));
    check(tag + "refuse_past_end", throws([&] { session_part_from_state(st, tokens, "s0", model, 5, 38); }));

    std::vector<uint8_t> extra = state;
    extra.push_back(0);
    check(tag + "refuse_unknown_state_bytes",
          throws([&] { session_seq_state_parse(extra.data(), extra.size(), sh.n_head_kv); }));

    std::vector<int> twice = cell_pos;
    twice[0] = 21;  // position 21 twice, 20 missing
    const std::vector<uint8_t> dup = make_state(sh, twice);
    const session_seq_state    sd  = session_seq_state_parse(dup.data(), dup.size(), sh.n_head_kv);
    check(tag + "refuse_cells_not_per_position",
          throws([&] { session_part_from_state(sd, tokens, "s0", model, 0, 5); }));

    shape other_shape = sh;
    other_shape.head_dim = 4;
    const std::vector<uint8_t> os  = make_state(other_shape, cell_pos);
    const session_seq_state    ost = session_seq_state_parse(os.data(), os.size(), other_shape.n_head_kv);
    const session_part         op  = session_part_from_state(ost, tokens, "s0", model, 17, 37);
    check(tag + "refuse_other_layout", throws([&] { session_seq_state_append(s1, {op}); }));
}

// Layouts whose byte counts overflow 64 bits, or are only far too large,
// must be refused before any size is computed from them. A sealed part
// with a four-byte payload: one token and, if the row sizes wrapped to 0,
// nothing else.
void overflow_checks() {
    auto check_layout = [](const std::string & name, session_kv_layout l) {
        session_part p;
        p.header.session_id = "s0";
        p.header.from       = 0;
        p.header.to         = 1;
        p.header.model_id   = 1;
        p.header.layout     = l;
        p.payload.assign(4, 0);
        session_part_seal(p);
        check(name, session_part_check(p) == "layout is too large");
    };
    session_kv_layout l;
    l.n_layer    = 1;
    l.n_head_kv  = 1u << 31;
    l.head_dim_k = 1u << 31;
    l.head_dim_v = 1u << 31;
    l.k_type     = GGML_TYPE_F32;
    l.v_type     = GGML_TYPE_F32;
    check_layout("refuse_row_size_wrap", l);  // 2^62 elements of 4 bytes
    l.v_trans = 1;
    check_layout("refuse_row_size_wrap_trans", l);
    l.v_trans    = 0;
    l.n_head_kv  = 1;
    l.head_dim_k = 1u << 31;
    l.head_dim_v = 1;
    check_layout("refuse_row_size_large", l);  // 2^31 elements of 4 bytes
    l.n_layer    = 0xffffffffu;
    l.head_dim_k = 1u << 20;
    l.head_dim_v = 1u << 20;
    check_layout("refuse_layer_product", l);   // 2^32 layers of 8 MB
    l.n_layer    = 1u << 20;
    l.head_dim_k = 1u << 10;
    l.head_dim_v = 1u << 10;
    check_layout("refuse_layer_product_small_rows", l);  // 2^20 layers of 8 KB

    // a real model's layout passes the check (the part then fails on its
    // payload size, not on the layout)
    session_part ok;
    ok.header.session_id        = "s0";
    ok.header.from              = 0;
    ok.header.to                = 1;
    ok.header.model_id          = 1;
    ok.header.layout.n_layer    = 36;
    ok.header.layout.n_head_kv  = 8;
    ok.header.layout.head_dim_k = 128;
    ok.header.layout.head_dim_v = 128;
    ok.header.layout.k_type     = GGML_TYPE_F16;
    ok.header.layout.v_type     = GGML_TYPE_F16;
    ok.payload.assign(4, 0);
    session_part_seal(ok);
    check("real_layout_not_too_large",
          session_part_check(ok) == "payload size does not fit the range and layout");
}

// The value of element `el` of a head at a position: with few enough digits
// for F16 and BF16, and never 0.
float element(size_t layer, bool v, size_t head, size_t pos, size_t el) {
    const size_t n = (layer * 7 + (v ? 3 : 0) + head * 11 + pos * 5 + el) % 200 + 1;
    return (pos % 2 == 0 ? 1.0f : -1.0f) * static_cast<float>(n) / 16.0f;
}

constexpr uint32_t tiles_layers = 2, tiles_heads = 3, tiles_dim_k = 64, tiles_dim_v = 32;

session_part_header tiles_header(uint32_t from, uint32_t to) {
    session_part_header h;
    h.session_id        = "s0";
    h.model_id          = 42;
    h.from              = from;
    h.to                = to;
    h.layout.n_layer    = tiles_layers;
    h.layout.n_head_kv  = tiles_heads;
    h.layout.head_dim_k = tiles_dim_k;
    h.layout.head_dim_v = tiles_dim_v;
    std::vector<llama_token> before(from);
    for (uint32_t i = 0; i < from; i++) before[i] = static_cast<llama_token>(1000 + i);
    h.prefix_hash = session_tokens_hash(before.data(), before.size());
    return h;
}

// The part [from, to) with F16 rows
session_part rows_part(uint32_t from, uint32_t to) {
    std::vector<uint8_t> bytes;
    for (uint32_t i = from; i < to; i++) put<int32_t>(bytes, int32_t(1000 + i));
    for (size_t l = 0; l < tiles_layers; l++) {
        for (const bool v : {false, true}) {
            for (uint32_t pos = from; pos < to; pos++) {
                for (size_t h = 0; h < tiles_heads; h++) {
                    for (size_t el = 0; el < (v ? tiles_dim_v : tiles_dim_k); el++) {
                        put(bytes, ggml_fp32_to_fp16(element(l, v, h, pos, el)));
                    }
                }
            }
        }
    }
    session_part part;
    part.header        = tiles_header(from, to);
    part.header.layout = session_layout_with_rows(part.header.layout);
    part.payload.assign(bytes.begin(), bytes.end());
    session_part_seal(part);
    return part;
}

// The same part as the device has it, written tile by tile and face by face:
// whole rows of tiles, with the session's values before `from`, and zero from
// `to` on
session_part tiles_part(uint32_t from, uint32_t to) {
    std::vector<uint8_t> bytes;
    for (uint32_t i = from; i < to; i++) put<int32_t>(bytes, int32_t(1000 + i));
    for (size_t l = 0; l < tiles_layers; l++) {
        for (const bool v : {false, true}) {
            for (size_t h = 0; h < tiles_heads; h++) {
                for (uint32_t row = from / 32; row * 32 < to; row++) {
                    for (size_t col = 0; col < (v ? tiles_dim_v : tiles_dim_k) / 32; col++) {
                        for (size_t face = 0; face < 4; face++) {
                            for (size_t r = 0; r < 16; r++) {
                                for (size_t c = 0; c < 16; c++) {
                                    const size_t pos = row * 32 + face / 2 * 16 + r;
                                    const size_t el  = col * 32 + face % 2 * 16 + c;
                                    put(bytes, ggml_fp32_to_bf16(pos < to ? element(l, v, h, pos, el) : 0.0f));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    session_part part;
    part.header        = tiles_header(from, to);
    part.header.layout = session_layout_with_tiles(part.header.layout);
    part.payload.assign(bytes.begin(), bytes.end());
    session_part_seal(part);
    return part;
}

std::vector<session_part> with_layout(const std::vector<session_part> & parts, const session_kv_layout & wanted) {
    std::vector<const session_part *> p;
    for (const session_part & part : parts) p.push_back(&part);
    return session_parts_with_layout(p, wanted);
}

void tiles_checks() {
    const std::string tag = "tiles.";
    const uint32_t n = 100;
    const session_part whole = tiles_part(0, n);
    const session_kv_layout tiles = whole.header.layout;
    const session_kv_layout rows  = session_layout_with_rows(tiles);
    check(tag + "part_ok", session_part_check(whole).empty());

    const std::vector<uint8_t> wire = session_part_to_bytes(whole);
    check(tag + "wire_same", same_part(session_part_from_bytes(wire.data(), wire.size()), whole));

    // cuts at the end of a row of tiles, one before and one after it, inside
    // a row, and several parts within one row
    const uint32_t cuts[] = {0, 5, 9, 31, 32, 33, 64, 80, n};
    std::vector<session_part> parts, row_parts;
    bool converted = true;
    for (size_t i = 0; i + 1 < std::size(cuts); i++) {
        parts.push_back(tiles_part(cuts[i], cuts[i + 1]));
        row_parts.push_back(rows_part(cuts[i], cuts[i + 1]));
        const std::vector<session_part> r = with_layout({parts.back()}, rows);
        converted = converted && r.size() == 1 && same_part(r[0], row_parts.back());
    }
    check(tag + "to_rows", converted);

    // completing a part whose tiles were copied from a cache, which still has
    // other values after the part's end
    std::vector<llama_token> tokens(n);
    std::iota(tokens.begin(), tokens.end(), 1000);
    bool finished = true;
    for (const session_part & part : parts) {
        const uint32_t from = part.header.from, to = part.header.to;
        const session_part cache = tiles_part(from, (to + 31) / 32 * 32);
        session_part p;
        p.header              = part.header;
        p.header.prefix_hash  = p.header.payload_bytes = 0;
        p.header.payload_checksum = p.header.header_checksum = 0;
        p.payload.assign(part.payload.size(), 0xff);
        std::copy(cache.payload.begin() + session_part_tiles_offset(cache.header, 0, false), cache.payload.end(),
                  p.payload.begin() + session_part_tiles_offset(p.header, 0, false));
        session_part_finish_tiles(p, tokens);
        finished = finished && same_part(p, part);
    }
    check(tag + "finish", finished);
    check(tag + "refuse_finish_past_end", throws([&] {
        session_part p = parts.back();
        session_part_finish_tiles(p, {tokens.begin(), tokens.end() - 1});
    }));
    check(tag + "refuse_finish_size", throws([&] {
        session_part p = parts.back();
        p.payload.pop_back();
        session_part_finish_tiles(p, tokens);
    }));
    check(tag + "refuse_finish_rows", throws([&] {
        session_part p = row_parts.back();
        session_part_finish_tiles(p, tokens);
    }));
    check(tag + "merge", same_part(session_parts_merge(parts), whole));

    const std::vector<session_part> back = with_layout(row_parts, tiles);
    check(tag + "from_rows", back.size() == 1 && same_part(back[0], whole));
    const std::vector<session_part> later = with_layout({rows_part(32, 40)}, tiles);
    check(tag + "from_rows_later", later.size() == 1 && session_part_check(later[0]).empty() &&
                                       same_part(later[0], tiles_part(32, 40)));
    const std::vector<session_part> same = with_layout(parts, tiles);
    check(tag + "unchanged", same.size() == parts.size() && same_part(same[3], parts[3]));
    check(tag + "none", with_layout({}, tiles).empty());

    bool heads = true;
    for (uint32_t to = 6; to <= n; to++) {
        heads = heads && same_part(session_part_head(tiles_part(5, n), to), tiles_part(5, to));
    }
    check(tag + "head", heads);

    // a session cut back inside a row of tiles that goes on from there; where
    // the values before the cut differ, those of the later part count
    std::vector<session_part> cut = {session_part_head(whole, 40), tiles_part(40, n)};
    check(tag + "cut_back", same_part(session_parts_merge(cut), whole));
    session_part before = tiles_part(0, 40);
    before.payload[4 * 40 + 32 * tiles_dim_k * 2] ^= 1;  // in the row shared
    session_part_seal(before);
    check(tag + "later_counts", same_part(session_parts_merge({before, tiles_part(40, n)}), whole));

    // the same if they are converted first, also with several later parts, and
    // each result has its part's range
    const std::vector<session_part> three = with_layout({before, tiles_part(40, 45), tiles_part(45, n)}, rows);
    check(tag + "later_counts_to_rows", three.size() == 3 && same_part(three[0], rows_part(0, 40)) &&
                                            same_part(three[1], rows_part(40, 45)) &&
                                            same_part(three[2], rows_part(45, n)));

    // Refusals
    check(tag + "refuse_inside_a_row", throws([&] { with_layout({rows_part(5, 40)}, tiles); }));
    check(tag + "refuse_gap", throws([&] { with_layout({row_parts[0], row_parts[2]}, tiles); }));
    check(tag + "refuse_gap_to_rows", throws([&] { with_layout({parts[0], parts[2]}, rows); }));
    check(tag + "refuse_order", throws([&] { with_layout({parts[1], parts[0]}, tiles); }));
    session_part other_tokens = parts[1];
    other_tokens.header.prefix_hash ^= 1;
    session_part_seal(other_tokens);
    check(tag + "refuse_other_tokens", throws([&] { with_layout({parts[0], other_tokens}, rows); }));
    // the last value of the last row of tiles is after position 99
    session_part after = whole;
    after.payload.back() = 0x3f;
    session_part_seal(after);
    check(tag + "refuse_values_after", session_part_check(after) == "payload has values after its last position");
    check(tag + "refuse_mixed", throws([&] { with_layout({parts[0], row_parts[1]}, rows); }));
    check(tag + "refuse_mixed_merge", throws([&] { session_parts_merge({parts[0], row_parts[1]}); }));
    session_kv_layout other = rows;
    other.head_dim_k = 32;
    check(tag + "refuse_other_shape", throws([&] { with_layout(parts, other); }));
    other        = rows;
    other.k_type = GGML_TYPE_F32;
    check(tag + "refuse_other_type", throws([&] { with_layout(parts, other); }));
    other         = rows;
    other.v_trans = 1;
    check(tag + "refuse_transposed", throws([&] { with_layout(parts, other); }));
    session_part broken = parts[1];
    broken.payload[50] ^= 1;
    check(tag + "refuse_corrupt", throws([&] { with_layout({broken}, rows); }));
    const std::vector<uint8_t> none = make_state(shape{}, {});
    check(tag + "refuse_state",
          throws([&] { session_seq_state_append(session_seq_state_parse(none.data(), none.size(), 3), {whole}); }));

    auto layout_check = [&](const std::string & name, session_kv_layout l, const std::string & why) {
        session_part p  = whole;
        p.header.layout = l;
        session_part_seal(p);
        check(tag + name, session_part_check(p) == why);
    };
    other      = tiles;
    other.tile = 16;
    layout_check("refuse_tile_size", other, "layout has an unknown tile size");
    other        = tiles;
    other.v_type = GGML_TYPE_F16;
    layout_check("refuse_tile_type", other, "layout has tiles of another type than BF16");
    other            = tiles;
    other.head_dim_v = 48;
    layout_check("refuse_tile_heads", other, "layout heads are not whole tiles");
}

// The bits of a value in one type, and what they become in the other
void rounding_checks() {
    const std::pair<uint16_t, uint16_t> to_bf16[] = {
        {0x3c00, 0x3f80},  // 1
        {0x3c04, 0x3f80},  // 1 + 1/256, a tie: down to even
        {0x3c0c, 0x3f82},  // 1 + 3/256, a tie: up to even
        {0x3c05, 0x3f81},  // above the tie
        {0x3ffc, 0x4000},  // carries into the exponent
        {0x8000, 0x8000},  // -0
        {0x0001, 0x3380},  // the smallest F16, 2^-24
        {0x7bff, 0x4780},  // 65504, the largest F16
        {0x7c00, 0x7f80}, {0xfc00, 0xff80},  // infinite
    };
    const std::pair<uint16_t, uint16_t> to_f16[] = {
        {0x3f81, 0x3c08},  // 1 + 1/128
        {0x3380, 0x0001},  // 2^-24
        {0x3300, 0x0000},  // 2^-25, a tie: down to even
        {0x4780, 0x7c00},  // 65536: infinite
        {0xff80, 0xfc00},
    };
    session_part rows  = rows_part(0, 1);
    session_part tiles = tiles_part(0, 1);
    // the first values of the first head are at the same place in both
    auto check_all = [&](const char * name, session_part from, const session_kv_layout & to, const auto & values) {
        size_t at = 4;
        for (const auto & [a, b] : values) {
            from.payload[at]     = uint8_t(a);
            from.payload[at + 1] = uint8_t(a >> 8);
            at += 2;
        }
        session_part_seal(from);
        const session_part out = with_layout({from}, to).at(0);
        bool ok = true;
        at = 4;
        for (const auto & [a, b] : values) {
            ok = ok && (out.payload[at] | out.payload[at + 1] << 8) == b;
            at += 2;
        }
        check(name, ok);
    };
    check_all("rounding.to_bf16", rows, tiles.header.layout, to_bf16);
    check_all("rounding.to_f16", tiles, rows.header.layout, to_f16);

    rows.payload[4] = 0x01;  // not a number
    rows.payload[5] = 0x7e;
    session_part_seal(rows);
    const session_part out = with_layout({rows}, tiles.header.layout).at(0);
    const int bits = out.payload[4] | out.payload[5] << 8;
    check("rounding.nan", (bits & 0x7f80) == 0x7f80 && (bits & 0x7f) != 0);
}

void checksum_checks() {
    // against the definition, for each number of bytes after the last 8
    bool ok = true;
    std::vector<uint8_t> bytes;
    for (int i = 0; i < 40; i++) {
        uint64_t h = 0xcbf29ce484222325ull;
        size_t   at = 0;
        for (; at + 8 <= bytes.size(); at += 8) {
            uint64_t word = 0;
            for (size_t k = 0; k < 8; k++) word |= uint64_t(bytes[at + k]) << (8 * k);
            h = (h ^ word) * 0x100000001b3ull;
            h ^= h >> 32;
        }
        for (; at < bytes.size(); at++) h = (h ^ bytes[at]) * 0x100000001b3ull;
        ok = ok && session_payload_checksum(bytes.data(), bytes.size()) == h;
        bytes.push_back(static_cast<uint8_t>(i * 37 + 200));
    }
    check("payload_checksum", ok);

    // two changes of the same bit, in any two of the words
    bool found = true;
    const std::vector<uint8_t> same(40, 0x11);
    const uint64_t sum = session_payload_checksum(same.data(), same.size());
    for (size_t bit = 0; bit < 64; bit++) {
        for (size_t a = 0; a < 5; a++) {
            for (size_t b = a + 1; b < 5; b++) {
                std::vector<uint8_t> two = same;
                for (const size_t word : {a, b}) two[8 * word + bit / 8] ^= uint8_t(1u << bit % 8);
                found = found && session_payload_checksum(two.data(), two.size()) != sum;
            }
        }
    }
    check("payload_checksum_two_changes", found);
}

}  // namespace

int main() {
    try {
        run(0);
        run(1);
        overflow_checks();
        tiles_checks();
        rounding_checks();
        checksum_checks();
    } catch (const std::exception & e) {
        std::printf("CHECK unexpected_exception ok=0 what=%s\n", e.what());
        n_fail++;
    }
    std::printf("SESSION_PARTS_TEST pass=%d fail=%d\n", n_pass, n_fail);
    return n_fail == 0 ? 0 : 1;
}
