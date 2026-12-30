// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// Converting weights to the layout of the Tensix cores, and the header of the
// file with them. Needs no model and no card.

#include "layout.hpp"
#include "weights.hpp"

#include "ggml.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

    using namespace ggml_tensix;
    using bytes = std::vector<std::uint8_t>;

    int failed = 0;

    void check(std::string const& name, bool ok)
    {
        std::printf("%s: %s\n", name.c_str(), ok ? "ok" : "FAILED");
        failed += ok ? 0 : 1;
    }

    bool refused(std::string const& why, std::function<void()> const& f)
    {
        try
        {
            f();
        }
        catch (std::runtime_error const& e)
        {
            return std::string(e.what()).find(why) != std::string::npos;
        }
        return false;
    }

    converted_tensor tensor(std::string const& name, ggml_type type, std::uint64_t k, std::uint64_t n)
    {
        converted_tensor t;
        t.name = name;
        t.type = type;
        t.ne[0] = k;
        t.ne[1] = n;
        return t;
    }

    // Values of very different sizes, also within the 16 with one exponent
    std::vector<float> values(std::size_t n)
    {
        std::mt19937 gen(42);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> v(n);
        for (std::size_t i = 0; i != n; ++i)
            v[i] = dist(gen) * (i % 7 == 0 ? 0.001f : 1.0f);
        return v;
    }

    bytes as_type(ggml_type type, std::vector<float> const& v, std::size_t k)
    {
        bytes b(ggml_row_size(type, std::int64_t(k)) * (v.size() / k));
        if (type == GGML_TYPE_F32)
            std::memcpy(b.data(), v.data(), b.size());
        else
            ggml_quantize_chunk(type, v.data(), b.data(), 0, std::int64_t(v.size() / k), std::int64_t(k), nullptr);
        return b;
    }

    // Against the whole matrix converted at once, by its definition
    void matrices(ggml_type type, std::size_t k, std::size_t n)
    {
        bytes const from = as_type(type, values(k * n), k);
        std::vector<float> floats(k * n);
        if (type == GGML_TYPE_F32)
            std::memcpy(floats.data(), from.data(), from.size());
        else
            ggml_get_type_traits(type)->to_float(from.data(), floats.data(), std::int64_t(k * n));
        bytes expected(k * n / layout::tile_values * layout::bfp8_tile_bytes);
        layout::pack_bfp8(
            k, n, [&](std::size_t r, std::size_t c) { return floats[c * k + r]; }, expected.data());

        weights_header h;
        h.banks = 4;
        h.tensors.push_back(tensor("w", type, k, n));
        place_tensors(h);
        check(std::string("matrix ") + ggml_type_name(type) + " " + std::to_string(k) + " x " + std::to_string(n),
            h.tensors[0].form == weights_form::bfp8_tiles && converted(h.tensors[0], from.data()) == expected);
    }

    void vectors()
    {
        weights_header h;
        h.banks = 4;
        h.tensors = {tensor("norm", GGML_TYPE_F32, 128, 1), tensor("odd", GGML_TYPE_F32, 100, 1)};
        place_tensors(h);
        std::vector<float> const v = values(128);
        bytes const b = converted(h.tensors[0], v.data());
        bool ok = h.tensors[0].form == weights_form::bf16_row && b.size() == 4 * layout::bf16_tile_bytes;
        for (std::size_t i = 0; ok && i != b.size() / 2; ++i)
        {
            std::uint16_t got = 0;
            std::memcpy(&got, b.data() + 2 * i, 2);
            // row 0 of a tile: the first 16 values of its first two faces
            std::size_t const in_tile = i % layout::tile_values;
            bool const used = in_tile < 16 || (in_tile >= 256 && in_tile < 272);
            std::size_t const at = i / layout::tile_values * 32 + in_tile % 256 + (in_tile >= 256 ? 16 : 0);
            ok = got == (used ? layout::to_bf16(v[at]) : 0);
        }
        check("vector", ok);
        bytes const raw = converted(h.tensors[1], v.data());
        check("kept as it is",
            h.tensors[1].form == weights_form::raw && raw.size() == 400 && std::memcmp(raw.data(), v.data(), 400) == 0);
    }

    // NaN and infinity stay what they are in bfloat16
    void special_values()
    {
        auto const from_bits = [](std::uint32_t b) {
            float v;
            std::memcpy(&v, &b, sizeof(v));
            return v;
        };
        auto const is_nan = [](std::uint16_t h) { return (h & 0x7f80u) == 0x7f80u && (h & 0x7fu) != 0; };
        check("NaN in bfloat16",
            is_nan(layout::to_bf16(from_bits(0x7f800001u))) && is_nan(layout::to_bf16(from_bits(0xff800001u))) &&
                is_nan(layout::to_bf16(from_bits(0x7fc00000u))));
        check("infinity in bfloat16",
            layout::to_bf16(from_bits(0x7f800000u)) == 0x7f80u && layout::to_bf16(from_bits(0xff800000u)) == 0xff80u);
    }

    void headers()
    {
        weights_header h;
        h.banks = 4;
        h.model = 0x0123456789abcdefull;
        // 6 tiles take 2 pages in each bank; the vector's 3 tiles 1
        h.tensors = {tensor("a", GGML_TYPE_Q8_0, 64, 96), tensor("norm", GGML_TYPE_F32, 96, 1),
            tensor("half", GGML_TYPE_F16, 32, 32), tensor("odd", GGML_TYPE_F32, 33, 5),
            tensor("last", GGML_TYPE_F32, 32, 1)};
        place_tensors(h);
        std::uint64_t const a = 8 * 1088, norm = 4 * 2048, half = 4 * 1088, odd = 768;
        check("offsets",
            h.tensors[0].offset == 0 && h.tensors[1].offset == a && h.tensors[2].offset == a + norm &&
                h.tensors[3].offset == a + norm + half && h.tensors[4].offset == a + norm + half + odd &&
                h.data_size == a + norm + half + odd + norm && h.data_offset == 4096);
        check("sizes",
            h.tensors[0].size == 6 * 1088 && h.tensors[1].size == 3 * 2048 && h.tensors[2].size == 1088 &&
                h.tensors[3].size == 33 * 5 * 4);

        bytes const b = to_bytes(h);
        weights_header const back = header_from_bytes(b.data(), b.size());
        check("read back", to_bytes(back) == b && back.tensors[3].name == "odd" && back.model == h.model);
        bytes longer = b;
        longer.resize(h.data_offset);
        check("with more after it", to_bytes(header_from_bytes(longer.data(), longer.size())) == b);

        bool cut = true;
        for (std::size_t n = 0; n != b.size(); ++n)
        {
            bytes const part(b.begin(), b.begin() + std::ptrdiff_t(n));    // so that a read after it is found
            cut = cut && refused("cut off", [&] { header_from_bytes(part.data(), n); });
        }
        check("refused: cut off", cut);
        bool damaged = true;
        for (std::size_t i = 0; i != b.size(); ++i)
        {
            bytes other = b;
            other[i] ^= 0x10;
            damaged = damaged && refused("", [&] { header_from_bytes(other.data(), other.size()); });
        }
        check("refused: any byte changed", damaged);

        auto const changed = [&](std::string const& why, std::function<void(weights_header&)> const& f) {
            weights_header other = h;
            f(other);
            bytes const c = to_bytes(other);    // with the right checksum
            check("refused: " + why, refused(why, [&] { header_from_bytes(c.data(), c.size()); }));
        };
        changed("aren't where they should be", [](weights_header& o) { o.tensors[2].offset += 256; });
        changed("aren't where they should be", [](weights_header& o) { o.tensors[1].form = weights_form::raw; });
        changed("aren't where they should be", [](weights_header& o) { o.data_size -= 1; });
        changed("is there twice", [](weights_header& o) { o.tensors[2].name = "a"; });
        changed("shape or type", [](weights_header& o) { o.tensors[0].type = GGML_TYPE_COUNT; });
        changed("shape or type", [](weights_header& o) { o.tensors[0].ne[1] = ~0ull; });
        changed("number of banks", [](weights_header& o) { o.banks = 0; });
        changed("number of banks", [](weights_header& o) { o.banks = 1u << 31; });
        // together 2^64 bytes: the sum of the sizes would start at 0 again
        changed("too large", [](weights_header& o) {
            o.tensors.assign(8192, tensor("", GGML_TYPE_F64, 1 << 24, 1 << 24));
            for (std::size_t i = 0; i != o.tensors.size(); ++i)
                o.tensors[i].name = std::to_string(i);
        });
    }

    void identities()
    {
        bytes const b = {1, 2, 3, 4, 5, 6, 7, 8, 9};
        bytes other = b;
        other.back() ^= 1;
        std::uint64_t const m = model_hash(b.data(), b.size(), 100);
        // files that are there already have these values
        check("fixed values",
            checksum(nullptr, 0) == 0xcbf29ce484222325ull && checksum(b.data(), 1) == 0xaf63bc4c8601b62cull &&
                checksum(b.data(), b.size()) == 0xe7bff7d95ef5c24bull && m == 0x23ad397ab58a6306ull);
        check("model", m != model_hash(other.data(), other.size(), 100) && m != model_hash(b.data(), b.size(), 101));
    }
}    // namespace

int main()
{
    for (ggml_type const type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0})
        matrices(type, 64, 96);
    // more rows than are converted at a time, and not a multiple of them
    matrices(GGML_TYPE_Q8_0, 32, 2 * weights_block + 64);
    vectors();
    special_values();
    headers();
    identities();
    std::printf("%s\n", failed == 0 ? "all tests passed" : "some tests FAILED");
    return failed == 0 ? 0 : 1;
}
