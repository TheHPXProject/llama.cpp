// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// Converts the weights of a GGUF file to the layout they have in the memory of
// a Blackhole card, into a file of their own (ggml/src/ggml-tensix/weights.hpp
// has its format). Needs no card.
//
//   llama-tensix-weights --model FILE --output FILE [--banks 4]
//   llama-tensix-weights --verify FILE [--model FILE]
//
// Only for Qwen3, the model that the backend runs. The file has the weights that
// llama.cpp keeps on the card if all layers are there: all but the embedding,
// which stays in the CPU's memory. A model that uses the embedding as its output
// layer, too, has it on the card as well.
//
// --verify reads such a file and checks all checksums, and with --model that
// it was made from this GGUF file.

#include "weights.hpp"

#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-model.h"
#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <ios>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace {

    using bytes = std::vector<std::uint8_t>;

    struct gguf_free_context
    {
        void operator()(gguf_context* g) const
        {
            gguf_free(g);
        }
    };
    struct ggml_free_context
    {
        void operator()(ggml_context* c) const
        {
            ggml_free(c);
        }
    };

    // The tensors of a GGUF file, without their data
    struct gguf_file
    {
        explicit gguf_file(std::string const& path)
          : in(path, std::ios::binary)
        {
            ggml_context* c = nullptr;
            gguf_init_params const params = {/*.no_alloc = */ true, /*.ctx = */ &c};
            info.reset(gguf_init_from_file(path.c_str(), params));
            tensors.reset(c);
            if (info == nullptr || !in)
                throw std::runtime_error("can't read " + path);
            std::int64_t const split = gguf_find_key(info.get(), "split.count");
            if (split >= 0 && gguf_get_val_u16(info.get(), split) > 1)
                throw std::runtime_error(path + " is one of several files of a model, which isn't supported");
            // for others the order of the tensors and which of them are on the
            // card would have to be checked
            std::int64_t const arch = gguf_find_key(info.get(), "general.architecture");
            if (arch < 0 || gguf_get_kv_type(info.get(), arch) != GGUF_TYPE_STRING ||
                std::string(gguf_get_val_str(info.get(), arch)) != "qwen3")
                throw std::runtime_error(path + " isn't a Qwen3 model");
            size = std::filesystem::file_size(path);
        }

        bytes read(std::uint64_t offset, std::uint64_t n)
        {
            bytes out(n);
            in.seekg(static_cast<std::streamoff>(offset));
            in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n));
            if (!in)
                throw std::runtime_error("the GGUF file is cut off");
            return out;
        }

        bytes data_of(std::string const& name)
        {
            std::int64_t const i = gguf_find_tensor(info.get(), name.c_str());
            return read(gguf_get_data_offset(info.get()) + gguf_get_tensor_offset(info.get(), i),
                gguf_get_tensor_size(info.get(), i));
        }

        std::uint64_t model()
        {
            bytes const before = read(0, gguf_get_data_offset(info.get()));
            return ggml_tensix::model_hash(before.data(), before.size(), size);
        }

        std::ifstream in;
        std::unique_ptr<gguf_context, gguf_free_context> info;
        std::unique_ptr<ggml_context, ggml_free_context> tensors;
        std::uint64_t size = 0;
    };

    // The names of the weights on the card, in the order in which llama.cpp
    // makes them. That is the order in the buffer, and only llama.cpp's code
    // for the model knows it.
    std::vector<std::string> names_in_order(std::string const& path)
    {
        ggml_backend_dev_t no_devices[] = {nullptr};
        llama_model_params params = llama_model_default_params();
        params.devices = no_devices;
        params.n_gpu_layers = 0;
        params.load_mode = LLAMA_LOAD_MODE_NONE;
        params.use_extra_bufts = false;    // all weights in one buffer
        params.no_alloc = true;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> const model(
            llama_model_load_from_file(path.c_str(), params), &llama_model_free);
        if (model == nullptr)
            throw std::runtime_error("llama.cpp can't load " + path);

        std::string const embedding = "token_embd.weight", before_output = "output_norm.weight";
        std::vector<std::string> names;
        bool has_output = false;
        for (auto const& [name, tensor] : llama_internal_get_tensor_map(model.get()))
        {
            has_output = has_output || name == "output.weight";
            if (name != embedding)
                names.push_back(name);
        }
        if (!has_output)
        {
            // the embedding is the output layer, too: then llama.cpp makes it a
            // second time, where it would make the output layer
            auto const at = std::find(names.begin(), names.end(), before_output);
            if (at == names.end())
                throw std::runtime_error("the model has neither an output layer nor " + before_output);
            names.insert(at + 1, embedding);
        }
        return names;
    }

    void convert(std::string const& model, std::string const& output, std::uint32_t banks)
    {
        if (std::filesystem::exists(output))
            throw std::runtime_error(output + " is there already");
        gguf_file gguf(model);
        ggml_tensix::weights_header header;
        header.banks = banks;
        header.model = gguf.model();
        for (std::string const& name : names_in_order(model))
        {
            ggml_tensor const* const t = ggml_get_tensor(gguf.tensors.get(), name.c_str());
            if (t == nullptr)
                throw std::runtime_error("the GGUF file doesn't have " + name);
            if (t->ne[2] != 1 || t->ne[3] != 1)
                throw std::runtime_error(name + " has more than two dimensions");
            ggml_tensix::converted_tensor c;
            c.name = name;
            c.type = t->type;
            c.ne[0] = static_cast<std::uint64_t>(t->ne[0]);
            c.ne[1] = static_cast<std::uint64_t>(t->ne[1]);
            header.tensors.push_back(std::move(c));
        }
        ggml_tensix::place_tensors(header);
        for (auto const& t : header.tensors)
        {
            if (t.form == ggml_tensix::weights_form::raw)
                throw std::runtime_error(t.name + " has a type or shape that the card has no layout for");
        }

        // under another name first: a file with the right name is complete
        std::string const unfinished = output + ".part";
        // Left over from an earlier run. This removes a link, not the file that
        // it points to, which would be overwritten otherwise.
        std::filesystem::remove(unfinished);
        std::map<ggml_tensix::weights_form, std::size_t> count;
        try
        {
            std::ofstream out(unfinished, std::ios::binary | std::ios::trunc);
            auto const write_at = [&](std::uint64_t offset, bytes const& b) {
                out.seekp(static_cast<std::streamoff>(offset));
                out.write(reinterpret_cast<char const*>(b.data()), static_cast<std::streamsize>(b.size()));
                if (!out)
                    throw std::runtime_error("can't write " + unfinished);
            };
            for (auto& t : header.tensors)
            {
                bytes const b = ggml_tensix::converted(t, gguf.data_of(t.name).data());
                t.checksum = ggml_tensix::checksum(b.data(), b.size());
                write_at(header.data_offset + t.offset, b);
                ++count[t.form];
            }
            write_at(0, ggml_tensix::to_bytes(header));
            out.close();
            if (!out)
                throw std::runtime_error("can't write " + unfinished);
            // the last tensor may be shorter than its place
            std::filesystem::resize_file(unfinished, header.data_offset + header.data_size);
            std::filesystem::rename(unfinished, output);
        }
        catch (...)
        {
            std::error_code ignored;
            std::filesystem::remove(unfinished, ignored);
            throw;
        }
        std::printf("%s: %zu matrices, %zu vectors, %.2f MiB for the card, model %016llx\n", output.c_str(),
            count[ggml_tensix::weights_form::bfp8_tiles], count[ggml_tensix::weights_form::bf16_row],
            double(header.data_size) / (1 << 20),
            static_cast<unsigned long long>(header.model));
    }

    void verify(std::string const& path, std::string const& model)
    {
        std::ifstream in(path, std::ios::binary);
        if (!in)
            throw std::runtime_error("can't read " + path);
        std::uint64_t const file_size = std::filesystem::file_size(path);
        auto const read = [&](std::uint64_t offset, std::uint64_t n) {
            bytes b(n);
            in.seekg(static_cast<std::streamoff>(offset));
            in.read(reinterpret_cast<char*>(b.data()), static_cast<std::streamsize>(n));
            if (!in)
                throw std::runtime_error(path + " is cut off");
            return b;
        };
        // the place of the data tells how long the header can be
        std::uint64_t const at = 24;
        bytes const b = read(at, 8);
        std::uint64_t data_offset = 0;
        for (std::size_t i = 0; i != 8; ++i)
            data_offset |= std::uint64_t(b[i]) << (8 * i);
        // a damaged one could ask for the whole file
        std::uint64_t const longest_header = 64 << 20;
        bytes const head = read(0, std::min({data_offset, file_size, longest_header}));
        ggml_tensix::weights_header const header = ggml_tensix::header_from_bytes(head.data(), head.size());
        if (file_size != header.data_offset + header.data_size)
            throw std::runtime_error(path + " has the wrong size");
        if (!model.empty() && gguf_file(model).model() != header.model)
            throw std::runtime_error(path + " wasn't made from " + model);
        for (auto const& t : header.tensors)
        {
            bytes const data = read(header.data_offset + t.offset, t.size);
            if (ggml_tensix::checksum(data.data(), data.size()) != t.checksum)
                throw std::runtime_error(t.name + " is damaged");
        }
        std::printf("%s: %zu tensors, all checksums are right\n", path.c_str(), header.tensors.size());
    }
}    // namespace

int main(int argc, char** argv)
{
    std::map<std::string, std::string> options;
    bool usage = argc < 3 || argc % 2 == 0;
    for (int i = 1; i + 1 < argc; i += 2)
    {
        std::string const name = argv[i];
        usage = usage || (name != "--model" && name != "--output" && name != "--banks" && name != "--verify") ||
            !options.emplace(name, argv[i + 1]).second;
    }
    bool const verifies = options.count("--verify") != 0;
    usage = usage || (verifies ? options.count("--output") + options.count("--banks") != 0 :
                                 options.count("--model") + options.count("--output") != 2);
    if (usage)
    {
        std::fprintf(stderr,
            "usage: %s --model FILE --output FILE [--banks 4]\n"
            "       %s --verify FILE [--model FILE]\n",
            argv[0], argv[0]);
        return 2;
    }
    // of what llama.cpp prints while it loads a model only the problems
    llama_log_set(
        [](ggml_log_level level, char const* text, void*) {
            if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR)
                std::fputs(text, stderr);
        },
        nullptr);
    try
    {
        if (verifies)
        {
            verify(options["--verify"], options.count("--model") != 0 ? options["--model"] : std::string());
            return 0;
        }
        std::string const banks = options.count("--banks") != 0 ? options["--banks"] : "4";
        if (banks.size() != 1 || banks[0] < '1' || banks[0] > '8')
            throw std::runtime_error("--banks takes 1 to 8");
        ggml_backend_load_all();
        convert(options["--model"], options["--output"], static_cast<std::uint32_t>(banks[0] - '0'));
        return 0;
    }
    catch (std::exception const& e)
    {
        std::fprintf(stderr, "llama-tensix-weights: %s\n", e.what());
        return 1;
    }
}
