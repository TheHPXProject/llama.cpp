// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

#include "weights.hpp"

#include "layout.hpp"
#include "parallel.hpp"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <set>
#include <stdexcept>
#include <utility>

namespace ggml_tensix {

    namespace {

        constexpr char magic[8] = {'T', 'T', 'W', 'E', 'I', 'G', 'H', 'T'};
        constexpr std::uint32_t version = 1;
        constexpr std::uint64_t data_alignment = 4096;
        constexpr std::size_t before_tensors = 48;
        // of a tensor's entry, without the name
        constexpr std::size_t entry_size = 4 + 4 + 4 + 5 * 8;
        constexpr std::uint64_t dram_alignment = 64;
        constexpr std::uint32_t max_banks = 8;
        // of a tensor's rows and columns in a file, so that no size overflows
        constexpr std::uint64_t max_length = 1 << 24;
        constexpr std::uint64_t max_data_size = std::uint64_t(1) << 40;

        std::uint64_t round_up(std::uint64_t v, std::uint64_t to)
        {
            return (v + to - 1) / to * to;
        }

        // The bytes a tensor takes in the buffer: what replay_engine::alloc_size
        // gives for a weight. (That also leaves room for tiles of activations
        // and caches, in tensors with such a shape.)
        std::uint64_t room_for(converted_tensor const& t, std::uint32_t banks)
        {
            std::uint64_t const ggmls = ggml_row_size(t.type, std::int64_t(t.ne[0])) * t.ne[1];
            std::uint64_t const page = page_size_of(t.form);
            std::uint64_t const pages = round_up(round_up(t.size, page) / page, banks);
            return round_up(std::max(ggmls, pages * page), banks * dram_alignment);
        }

        template <typename T>
        void put(std::vector<std::uint8_t>& out, T v)
        {
            for (std::size_t i = 0; i != sizeof(T); ++i)
                out.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
        }

        [[noreturn]] void bad(std::string const& what)
        {
            throw std::runtime_error("ggml-tensix: converted weights: " + what);
        }

        struct reader
        {
            std::uint8_t const* p;
            std::size_t left;

            std::uint8_t const* take(std::size_t n)
            {
                if (left < n)
                    bad("the header is cut off");
                std::uint8_t const* const at = p;
                p += n;
                left -= n;
                return at;
            }

            template <typename T>
            T get()
            {
                std::uint8_t const* const b = take(sizeof(T));
                T v = 0;
                for (std::size_t i = 0; i != sizeof(T); ++i)
                    v |= T(b[i]) << (8 * i);
                return v;
            }
        };
    }    // namespace

    void convert_weights(ggml_type type, void const* rows, std::size_t k, std::size_t columns, std::uint8_t* tiles)
    {
        std::size_t const row_bytes = columns / layout::tile * layout::bfp8_tile_bytes;
        std::size_t const strip_values = k * layout::tile;
        std::size_t const strip_size = layout::tile * ggml_row_size(type, std::int64_t(k));
        // 32 of ggml's rows at a time are one column of tiles. Their values stay
        // in the core's cache between the two steps
        parallel_for(columns / layout::tile, [&](std::size_t i) {
            void const* const strip = static_cast<std::uint8_t const*>(rows) + i * strip_size;
            float const* values = static_cast<float const*>(strip);
            if (type != GGML_TYPE_F32)
            {
                thread_local std::vector<float> floats;
                if (floats.size() < strip_values)
                    floats.resize(strip_values);
                ggml_get_type_traits(type)->to_float(strip, floats.data(), std::int64_t(strip_values));
                values = floats.data();
            }
            for (std::size_t tr = 0; tr != k / layout::tile; ++tr)
            {
                // value (r, c) of the K x columns matrix is ggml's row c,
                // column r
                layout::pack_bfp8(layout::tile, layout::tile,
                    [&](std::size_t r, std::size_t c) { return values[c * k + tr * layout::tile + r]; },
                    tiles + tr * row_bytes + i * layout::bfp8_tile_bytes);
            }
        });
    }

    std::uint64_t page_size_of(weights_form form)
    {
        return form == weights_form::bfp8_tiles ? layout::bfp8_tile_bytes :
            form == weights_form::bf16_row      ? layout::bf16_tile_bytes :
                                                  dram_alignment;
    }

    weights_form form_of(ggml_type type, std::uint64_t const (&ne)[2])
    {
        if (ne[0] == 0 || ne[0] % layout::tile != 0)
            return weights_form::raw;
        if (ne[1] == 1)
            return type == GGML_TYPE_F32 ? weights_form::bf16_row : weights_form::raw;
        bool const convertible = type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16 ||
            type == GGML_TYPE_Q8_0;
        return convertible && ne[1] != 0 && ne[1] % layout::tile == 0 ? weights_form::bfp8_tiles : weights_form::raw;
    }

    std::uint64_t size_of(weights_form form, ggml_type type, std::uint64_t const (&ne)[2])
    {
        switch (form)
        {
        case weights_form::bfp8_tiles:
            return ne[0] / layout::tile * (ne[1] / layout::tile) * layout::bfp8_tile_bytes;
        case weights_form::bf16_row:
            return ne[0] / layout::tile * layout::bf16_tile_bytes;
        default:
            return ggml_row_size(type, std::int64_t(ne[0])) * ne[1];
        }
    }

    void place_tensors(weights_header& header)
    {
        if (header.banks == 0 || header.banks > max_banks)
            bad("the number of banks has to be 1 to 8");
        std::uint64_t offset = 0;
        std::size_t size = before_tensors + sizeof(std::uint64_t);    // with the checksum
        for (auto& t : header.tensors)
        {
            t.form = form_of(t.type, t.ne);
            t.size = size_of(t.form, t.type, t.ne);
            t.offset = offset;
            offset += room_for(t, header.banks);
            if (offset > max_data_size)
                bad("the tensors are too large");
            size += entry_size + t.name.size();
        }
        header.data_offset = round_up(size, data_alignment);
        header.data_size = offset;
    }

    std::vector<std::uint8_t> converted(converted_tensor const& t, void const* bytes)
    {
        std::vector<std::uint8_t> out(t.size);
        auto const* const from = static_cast<std::uint8_t const*>(bytes);
        switch (t.form)
        {
        case weights_form::bfp8_tiles:
        {
            std::size_t const k = t.ne[0], n = t.ne[1];
            std::size_t const page = layout::bfp8_tile_bytes, tile_columns = n / layout::tile;
            std::vector<std::uint8_t> tiles;
            for (std::size_t first = 0; first < n; first += weights_block)
            {
                std::size_t const columns = std::min(weights_block, n - first);
                std::size_t const row_bytes = columns / layout::tile * page;
                tiles.resize(k / layout::tile * row_bytes);
                convert_weights(
                    t.type, from + first * ggml_row_size(t.type, std::int64_t(k)), k, columns, tiles.data());
                for (std::size_t r = 0; r != k / layout::tile; ++r)
                {
                    std::copy_n(tiles.data() + r * row_bytes, row_bytes,
                        out.data() + (r * tile_columns + first / layout::tile) * page);
                }
            }
            break;
        }
        case weights_form::bf16_row:
        {
            std::vector<float> values(t.ne[0]);
            std::memcpy(values.data(), from, values.size() * sizeof(float));
            std::vector<std::uint16_t> tiles(layout::tile * t.ne[0]);
            layout::tilize_bf16(1, values.size(), values.data(), tiles.data());
            std::memcpy(out.data(), tiles.data(), out.size());
            break;
        }
        default:
            std::copy_n(from, out.size(), out.data());
            break;
        }
        return out;
    }

    std::vector<std::uint8_t> to_bytes(weights_header const& header)
    {
        std::vector<std::uint8_t> out(std::begin(magic), std::end(magic));
        put(out, version);
        put(out, header.banks);
        put(out, header.model);
        put(out, header.data_offset);
        put(out, header.data_size);
        put(out, static_cast<std::uint32_t>(header.tensors.size()));
        put(out, std::uint32_t(0));
        for (auto const& t : header.tensors)
        {
            put(out, static_cast<std::uint32_t>(t.name.size()));
            out.insert(out.end(), t.name.begin(), t.name.end());
            put(out, static_cast<std::uint32_t>(t.type));
            put(out, static_cast<std::uint32_t>(t.form));
            for (std::uint64_t const v : {t.ne[0], t.ne[1], t.offset, t.size, t.checksum})
                put(out, v);
        }
        put(out, checksum(out.data(), out.size()));
        return out;
    }

    weights_header header_from_bytes(std::uint8_t const* bytes, std::size_t size)
    {
        reader r{bytes, size};
        if (std::memcmp(r.take(sizeof(magic)), magic, sizeof(magic)) != 0)
            bad("this isn't such a file");
        if (auto const v = r.get<std::uint32_t>(); v != version)
            bad("unknown format version " + std::to_string(v));
        weights_header h;
        h.banks = r.get<std::uint32_t>();
        h.model = r.get<std::uint64_t>();
        h.data_offset = r.get<std::uint64_t>();
        h.data_size = r.get<std::uint64_t>();
        auto const n = r.get<std::uint32_t>();
        auto const reserved = r.get<std::uint32_t>();
        for (std::uint32_t i = 0; i != n; ++i)
        {
            converted_tensor t;
            auto const length = r.get<std::uint32_t>();
            auto const* const name = r.take(length);
            t.name.assign(name, name + length);
            // an enum can't hold any number: GGML_TYPE_COUNT is refused below
            auto const type = r.get<std::uint32_t>();
            t.type = type < GGML_TYPE_COUNT ? static_cast<ggml_type>(type) : GGML_TYPE_COUNT;
            t.form = static_cast<weights_form>(r.get<std::uint32_t>());
            t.ne[0] = r.get<std::uint64_t>();
            t.ne[1] = r.get<std::uint64_t>();
            t.offset = r.get<std::uint64_t>();
            t.size = r.get<std::uint64_t>();
            t.checksum = r.get<std::uint64_t>();
            h.tensors.push_back(std::move(t));
        }
        std::size_t const checked = size - r.left;
        if (r.get<std::uint64_t>() != checksum(bytes, checked))
            bad("the header is damaged");

        // The checksum is right, so what follows only fails for a file that
        // another program has written
        if (reserved != 0)
            bad("the header isn't as it should be");
        weights_header expected = h;
        std::set<std::string> names;
        for (auto const& t : h.tensors)
        {
            if (t.type == GGML_TYPE_COUNT || ggml_blck_size(t.type) == 0 || t.ne[0] > max_length ||
                t.ne[1] > max_length ||
                t.ne[0] % std::uint64_t(ggml_blck_size(t.type)) != 0)
                bad("the shape or type of " + t.name + " is wrong");
            if (!names.insert(t.name).second)
                bad(t.name + " is there twice");
        }
        place_tensors(expected);
        bool same = expected.data_offset == h.data_offset && expected.data_size == h.data_size;
        for (std::size_t i = 0; i != h.tensors.size(); ++i)
        {
            auto const &a = h.tensors[i], &b = expected.tensors[i];
            same = same && a.form == b.form && a.size == b.size && a.offset == b.offset;
        }
        if (!same)
            bad("the tensors aren't where they should be");
        return h;
    }

    std::uint64_t checksum(void const* data, std::size_t size)
    {
        constexpr std::uint64_t prime = 0x100000001b3ull;
        auto const* const p = static_cast<std::uint8_t const*>(data);
        std::uint64_t h = 0xcbf29ce484222325ull;
        std::size_t const words = size / 8;
        for (std::size_t i = 0; i != words; ++i)
        {
            std::uint64_t w = 0;
            for (std::size_t b = 0; b != 8; ++b)
                w |= std::uint64_t(p[8 * i + b]) << (8 * b);
            h = (h ^ w) * prime;
            h ^= h >> 32;
        }
        for (std::size_t i = 8 * words; i != size; ++i)
            h = (h ^ p[i]) * prime;
        return h;
    }

    std::uint64_t model_hash(void const* before_data, std::size_t size, std::uint64_t file_size)
    {
        std::vector<std::uint8_t> both;
        put(both, checksum(before_data, size));
        put(both, file_size);
        return checksum(both.data(), both.size());
    }
}    // namespace ggml_tensix
