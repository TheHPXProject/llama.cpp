// Unit test for session_parts: no model, no engine, no HPX. Builds
// sequence states in llama.cpp's format (cells out of position order,
// in the second of three streams, V plain and transposed), cuts them
// into parts and checks that the parts travel, merge and rebuild the
// same KV data, and that broken or misplaced parts are refused.
//
// Prints one line per check and a final
//   SESSION_PARTS_TEST pass=<n> fail=<n>
// Exit code 0 only if every check passed.

#include "session_parts.h"

#include "ggml.h"

#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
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
    check(tag + "wire_size", wire.size() == 92 + 2 + parts[1].payload.size());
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

    std::vector<uint8_t> v2 = wire;
    v2[4] = 2;
    check(tag + "refuse_version_bytes", throws([&] { session_part_from_bytes(v2.data(), v2.size()); }));
    session_part v2part = parts[1];
    v2part.header.format_version = 2;
    session_part_seal(v2part);
    check(tag + "refuse_version_part", session_part_check(v2part) == "unknown format version 2");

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

}  // namespace

int main() {
    try {
        run(0);
        run(1);
        overflow_checks();
    } catch (const std::exception & e) {
        std::printf("CHECK unexpected_exception ok=0 what=%s\n", e.what());
        n_fail++;
    }
    std::printf("SESSION_PARTS_TEST pass=%d fail=%d\n", n_pass, n_fail);
    return n_fail == 0 ? 0 : 1;
}
