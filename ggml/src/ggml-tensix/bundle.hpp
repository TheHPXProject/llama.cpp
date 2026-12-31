// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// A bundle: the recordings the replay engine replays for one model, in one
// file. A tool on a host with tt-metal records the operations (the study's
// results/step-12b2/tools/make_bundle.cpp, with the recorder of step 10a)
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
//     its command buffer and binaries, which must stay as they are;
//   - its runtime parameters (positions: the KV cache's row), each as a
//     linear function of the position and the input's row, which the tool
//     measured on the program factory, so that the engine needs none of the
//     factory's arithmetic;
//   - named attributes the engine checks ggml's operation against (the
//     norm's epsilon, attention's scale);
//   - the sequences: several of these operations recorded again as one
//     command list, which the engine replays instead where a graph has them in
//     this order;
//   - whether they were recorded in the simulator or on a card: tt-metal
//     builds other kernels for the simulator, and nothing in the images says
//     which ones they are.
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
    // Version 3 has no sequences. A bundle without any is still written as one
    inline constexpr std::uint32_t version = 4;
    inline constexpr std::uint32_t version_without_sequences = 3;

    // Element types of the recordings' tensors
    enum class dtype : std::uint32_t
    {
        bf16 = 1,
        bfp8_b = 2,
        fp32 = 3,
    };

    // What the recordings were made on, and so what they can be replayed on
    enum class target : std::uint32_t
    {
        simulator = 1,
        card = 2,
    };

    // As in "recorded on a card"
    inline char const* name_of(target t) noexcept
    {
        return t == target::card ? "on a card" : "in the simulator";
    }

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

    // A runtime parameter of a recording: a named runtime argument of some
    // kernels, whose value for a position p and an input row r is
    //   base + per_tile * (p / 32) + per_row * (p % 32) + per_input_row * r
    struct runtime_parameter
    {
        std::string name;
        std::int64_t base = 0, per_tile = 0, per_row = 0, per_input_row = 0;

        std::uint32_t value(std::uint64_t position, std::uint64_t input_row) const noexcept
        {
            return static_cast<std::uint32_t>(base + per_tile * std::int64_t(position / 32) +
                per_row * std::int64_t(position % 32) + per_input_row * std::int64_t(input_row));
        }
    };

    // A value the recording was made with that ggml's operation must have
    struct attribute
    {
        std::string name;
        double value = 0;
    };

    // One recording. op is ggml's name of the operation it serves; shape the
    // 4-D shape (TT-NN's order) of the tensor that picks it:
    //   MUL_MAT         k x n weights, m rows of activations; "input",
    //                   "weights", "output"
    //   RMS_NORM        [1, heads, 32, width], the weight fused; "input",
    //                   "weight", "output"; attribute eps
    //   ROPE            [1, heads, 32, 128], cos and sin of each row's
    //                   position as data; "input", "cos", "sin", "output"
    //   GLU             [1, 1, 32, width], silu(in0) * in1; "in0", "in1", "out"
    //   ADD             [1, 1, 32, width]; "in0", "in1", "out"
    //   CPY             [1, 1, 32, width], a copy; "in0", "out"
    //   TRANSPOSE       [1, 32, 32, 128], dimensions 1 and 2 swapped;
    //                   "input", "output"
    //   SET_ROWS        the cache [1, kv heads, capacity, head size], a row of
    //                   the input [1, kv heads, 32, head size] into it;
    //                   "input", "cache"; runtime parameters of the position
    //   SET_ROWS_BLOCK  the cache as for SET_ROWS, all 32 rows of the input
    //                   into the cells from a multiple of 32 on; "input",
    //                   "cache"; runtime parameters of the first cell
    //   SET_ROWS_PARTS  the cache as for SET_ROWS, any rows of the input into
    //                   any streams of the cache: "input", "cache" (the first
    //                   stream), "cells": 129 int32, the number of parts, then
    //                   for each its stream, first cell, first row and number
    //                   of rows: at most 32 parts, each with at least one row.
    //                   Nothing checks that the cache has the stream
    //   FLASH_ATTN_EXT  the caches [1, kv heads, capacity, head size], decode
    //                   attention of q [1, 1, heads, head size] up to the
    //                   position in "cur_pos"; "q", "k", "v", "cur_pos",
    //                   "out"; attributes scale, exp_approx
    //   FLASH_ATTN_EXT_BLOCK  the caches as for FLASH_ATTN_EXT, attention of q
    //                   [1, heads, 32, head size], 32 tokens of a sequence;
    //                   the position of the first, a multiple of 32, in
    //                   "cur_pos"; parameters and attributes as there
    //   FLASH_ATTN_EXT_PARTS  as FLASH_ATTN_EXT_BLOCK, for up to 32 tokens of
    //                   any streams, "k" and "v" being the first one. "cells"
    //                   as for SET_ROWS_PARTS instead of "cur_pos": row i of a
    //                   part sees the cells of its stream up to the part's
    //                   first cell + i. Attribute chunk, required: the number of
    //                   cells read at a time. The engine ends parts before its
    //                   multiples, so a token's result is the same whatever
    //                   else is in the step.
    // The engine needs SET_ROWS, FLASH_ATTN_EXT and TRANSPOSE also in a bundle
    // with the recordings for parts
    struct recording
    {
        std::string op;      // ggml's name of the operation, "MUL_MAT"
        std::string name;    // the study's name of the shape ("q", "gate")
        std::uint32_t k = 0, n = 0, m = 0;
        dtype input = dtype::bf16, weights = dtype::bfp8_b, output = dtype::bf16;
        std::vector<parameter> parameters;
        std::vector<region> reserved;    // its command buffer and binaries
        std::string image;               // the file of CommandList::save()
        std::vector<std::uint32_t> shape;
        std::vector<runtime_parameter> runtime;
        std::vector<attribute> attributes;

        // the attribute's value, or fallback if the recording hasn't it
        double attribute_or(char const* attribute_name, double fallback) const
        {
            for (auto const& a : attributes)
            {
                if (a.name == attribute_name)
                    return a.value;
            }
            return fallback;
        }
    };

    // Several operations in one command list. Its parameters are those of the
    // recordings it stands for, with the operation's place in the list in
    // front, see parameter_name(). The commands don't depend on where they are:
    // the engine puts them where it has room, as often as it needs them, each
    // time with other tensors. The binaries stay where they were recorded, and
    // all copies use them.
    struct sequence
    {
        std::string name;
        std::vector<std::uint32_t> operations;    // indices of contents::recordings
        region commands;                          // where they were recorded
        std::vector<region> binaries;
        std::string image;                        // the file of CommandList::save()
    };

    // "3.input" for the parameter input of the fourth operation
    inline std::string parameter_name(std::size_t operation, std::string const& name)
    {
        return std::to_string(operation) + "." + name;
    }

    struct contents
    {
        std::string description;    // what made it: tt-metal, settings
        target recorded_on = target::simulator;
        std::uint32_t num_banks = 0;
        region dram;                // the banks' range the allocator may use
        std::vector<recording> recordings;
        std::vector<sequence> sequences;
    };

    namespace detail {
        // the overloads for the structs first, so that the templates'
        // calls for vector elements find them
        void put(std::ostream& out, parameter const& p);
        void put(std::ostream& out, runtime_parameter const& p);
        void put(std::ostream& out, attribute const& a);
        void put(std::ostream& out, recording const& r);
        void put(std::ostream& out, sequence const& s);
        void get(std::istream& in, parameter& p);
        void get(std::istream& in, runtime_parameter& p);
        void get(std::istream& in, attribute& a);
        void get(std::istream& in, recording& r);
        void get(std::istream& in, sequence& s);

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
        inline void put(std::ostream& out, runtime_parameter const& p)
        {
            put(out, p.name);
            put(out, p.base);
            put(out, p.per_tile);
            put(out, p.per_row);
            put(out, p.per_input_row);
        }
        inline void put(std::ostream& out, attribute const& a)
        {
            put(out, a.name);
            put(out, a.value);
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
            put(out, r.shape);
            put(out, r.runtime);
            put(out, r.attributes);
        }
        inline void put(std::ostream& out, sequence const& s)
        {
            put(out, s.name);
            put(out, s.operations);
            put(out, s.commands);
            put(out, s.binaries);
            put(out, s.image);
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
        inline void get(std::istream& in, runtime_parameter& p)
        {
            get(in, p.name);
            get(in, p.base);
            get(in, p.per_tile);
            get(in, p.per_row);
            get(in, p.per_input_row);
        }
        inline void get(std::istream& in, attribute& a)
        {
            get(in, a.name);
            get(in, a.value);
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
            get(in, r.shape);
            get(in, r.runtime);
            get(in, r.attributes);
        }
        inline void get(std::istream& in, sequence& s)
        {
            get(in, s.name);
            get(in, s.operations);
            get(in, s.commands);
            get(in, s.binaries);
            get(in, s.image);
        }
    }    // namespace detail

    inline void save(contents const& c, std::ostream& out)
    {
        out.write(magic, sizeof(magic));
        detail::put(out, c.sequences.empty() ? version_without_sequences : version);
        detail::put(out, c.description);
        detail::put(out, c.recorded_on);
        detail::put(out, c.num_banks);
        detail::put(out, c.dram);
        detail::put(out, c.recordings);
        if (!c.sequences.empty())
            detail::put(out, c.sequences);
    }

    inline contents load(std::istream& in)
    {
        char m[sizeof(magic)] = {};
        in.read(m, sizeof(m));
        std::uint32_t v = 0;
        if (!in || !std::equal(m, m + sizeof(m), magic))
            throw std::runtime_error("ggml-tensix: not a bundle of recordings");
        detail::get(in, v);
        if (v != version && v != version_without_sequences)
            throw std::runtime_error("ggml-tensix: a bundle of version " + std::to_string(v) +
                ", this build reads versions " + std::to_string(version_without_sequences) + " and " +
                std::to_string(version));
        contents c;
        detail::get(in, c.description);
        detail::get(in, c.recorded_on);
        if (c.recorded_on != target::simulator && c.recorded_on != target::card)
            throw std::runtime_error("ggml-tensix: the bundle doesn't say what it was recorded on");
        detail::get(in, c.num_banks);
        detail::get(in, c.dram);
        detail::get(in, c.recordings);
        if (v == version)
            detail::get(in, c.sequences);
        for (auto const& s : c.sequences)
        {
            if (s.operations.empty() ||
                std::any_of(s.operations.begin(), s.operations.end(),
                    [&](std::uint32_t i) { return i >= c.recordings.size(); }))
                throw std::runtime_error("ggml-tensix: sequence " + s.name + " of operations the bundle hasn't");
        }
        return c;
    }
}    // namespace ggml_tensix::bundle
