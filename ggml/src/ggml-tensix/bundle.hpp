// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// A bundle: the recordings the replay engine replays for one model, in one
// file. A tool on a host with tt-metal records the operations (the study's
// results/step-12b1/tools/make_bundle.cpp, with the recorder of step 10a)
// and writes the bundle; the engine reads it and needs nothing of tt-metal
// but tt_metal_replay. Header only, so that the tool writes what the engine
// reads.
//
// What the engine can't take from the images themselves without parsing
// them, the tool writes next to them:
//   - the DRAM banks' range that tt-metal's allocator would hand out, which
//     the engine's allocator takes over (the device is the same in the
//     tool's process and the engine's: same tt-metal, same settings);
//   - per recording, the operation and the shapes it was recorded for, the
//     words each tensor parameter was recorded with (its address first, then
//     its page size or shape: what a patch rewrites), and the DRAM regions of
//     its command buffer and binaries, which must stay as they are.
//
// The format: little-endian, a magic and a version, then plain fields;
// strings and vectors with their 64-bit length first.

#pragma once

#include <algorithm>
#include <cstdint>
#include <istream>
#include <ostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace ggml_tensix::bundle {

    inline constexpr char magic[8] = {'G', 'T', 'X', 'B', 'U', 'N', 'D', 'L'};
    inline constexpr std::uint32_t version = 1;

    // Element types of the recordings' tensors
    enum class dtype : std::uint32_t
    {
        bf16 = 1,
        bfp8_b = 2,
        fp32 = 3,
    };

    // A DRAM region, the same addresses in every bank
    struct region
    {
        std::uint64_t address = 0;
        std::uint64_t size_per_bank = 0;
    };

    // A tensor parameter: its name in the command list, and the words it was
    // recorded with (address first)
    struct parameter
    {
        std::string name;
        std::vector<std::uint32_t> words;
    };

    // One recording. For MUL_MAT: k x n weights, m rows of activations, the
    // parameters "input", "weights" and "output".
    struct recording
    {
        std::string op;      // ggml's name of the operation, "MUL_MAT"
        std::string name;    // the study's name of the shape ("q", "gate")
        std::uint32_t k = 0, n = 0, m = 0;
        dtype input = dtype::bf16, weights = dtype::bfp8_b, output = dtype::bf16;
        std::vector<parameter> parameters;
        std::vector<region> reserved;    // its command buffer and binaries
        std::string image;               // the file of CommandList::save()
    };

    struct contents
    {
        std::string description;    // what made it: tt-metal, settings
        std::uint32_t num_banks = 0;
        region dram;                // the banks' range the allocator may use
        std::vector<recording> recordings;
    };

    namespace detail {
        // the overloads for the structs first, so that the templates'
        // calls for vector elements find them
        void put(std::ostream& out, parameter const& p);
        void put(std::ostream& out, recording const& r);
        void get(std::istream& in, parameter& p);
        void get(std::istream& in, recording& r);

        template <typename T>
        void put(std::ostream& out, T const& v)
        {
            if constexpr (std::is_same_v<T, std::string>)
            {
                put(out, std::uint64_t(v.size()));
                out.write(v.data(), std::streamsize(v.size()));
            }
            else if constexpr (std::is_trivially_copyable_v<T>)
            {
                out.write(reinterpret_cast<char const*>(&v), sizeof(T));
            }
            else
            {    // a vector
                put(out, std::uint64_t(v.size()));
                for (auto const& e : v)
                    put(out, e);
            }
        }
        inline void put(std::ostream& out, parameter const& p)
        {
            put(out, p.name);
            put(out, p.words);
        }
        inline void put(std::ostream& out, recording const& r)
        {
            put(out, r.op);
            put(out, r.name);
            put(out, r.k);
            put(out, r.n);
            put(out, r.m);
            put(out, r.input);
            put(out, r.weights);
            put(out, r.output);
            put(out, r.parameters);
            put(out, r.reserved);
            put(out, r.image);
        }

        template <typename T>
        void get(std::istream& in, T& v)
        {
            if constexpr (std::is_same_v<T, std::string>)
            {
                std::uint64_t n = 0;
                get(in, n);
                v.resize(n);
                in.read(v.data(), std::streamsize(n));
            }
            else if constexpr (std::is_trivially_copyable_v<T>)
            {
                in.read(reinterpret_cast<char*>(&v), sizeof(T));
            }
            else
            {
                std::uint64_t n = 0;
                get(in, n);
                v.resize(n);
                for (auto& e : v)
                    get(in, e);
            }
            if (!in)
                throw std::runtime_error("ggml-tensix: the bundle is truncated");
        }
        inline void get(std::istream& in, parameter& p)
        {
            get(in, p.name);
            get(in, p.words);
        }
        inline void get(std::istream& in, recording& r)
        {
            get(in, r.op);
            get(in, r.name);
            get(in, r.k);
            get(in, r.n);
            get(in, r.m);
            get(in, r.input);
            get(in, r.weights);
            get(in, r.output);
            get(in, r.parameters);
            get(in, r.reserved);
            get(in, r.image);
        }
    }    // namespace detail

    inline void save(contents const& c, std::ostream& out)
    {
        out.write(magic, sizeof(magic));
        detail::put(out, version);
        detail::put(out, c.description);
        detail::put(out, c.num_banks);
        detail::put(out, c.dram);
        detail::put(out, c.recordings);
    }

    inline contents load(std::istream& in)
    {
        char m[sizeof(magic)] = {};
        in.read(m, sizeof(m));
        std::uint32_t v = 0;
        if (!in || !std::equal(m, m + sizeof(m), magic))
            throw std::runtime_error("ggml-tensix: not a bundle of recordings");
        detail::get(in, v);
        if (v != version)
            throw std::runtime_error("ggml-tensix: a bundle of version " + std::to_string(v) +
                ", this build reads version " + std::to_string(version));
        contents c;
        detail::get(in, c.description);
        detail::get(in, c.num_banks);
        detail::get(in, c.dram);
        detail::get(in, c.recordings);
        return c;
    }
}    // namespace ggml_tensix::bundle
