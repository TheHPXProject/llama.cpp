// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// The replay engine of the Tensix backend against ggml's CPU backend (step
// 12b.1 of the study). Needs the engine's environment (GGML_TENSIX_ENGINE=
// replay, GGML_TENSIX_BUNDLE, GGML_TENSIX_CHIP; in ttsim the simulator's).
//
//   --gguf FILE [--layers 0,35] [--rows 32,7,1]
//       the seven matrix products of the given layers of a Qwen3-4B GGUF
//       (q, k, v, o, gate, up, down), one graph per layer and number of rows
//       with all seven, through the backend with the GGUF's weights and
//       random activations N(0, 1). Each product against three references:
//         - float64 of the values the device holds (the activations in
//           bfloat16, the weights in bfloat8_b, converted as the engine
//           converts them): what the recordings compute; step 10a's
//           tolerance for HiFi2 is norm <= 0.5 %, every element within 1 %
//           of the largest value
//         - float64 with the GGUF's weights and the activations as given:
//           what the conversions cost on top, about 1 % (10a: 0.84-0.87 %)
//         - ggml's CPU backend on the same weights and activations
//   --model FILE [--tokens N] [--prompt TEXT] [--layers-on-device N]
//       a whole model: the same prompt through llama.cpp with all layers on
//       the backend (the products on the replay engine, the rest on the CPU;
//       the output layer's weights on the CPU) and on the CPU alone, the KV
//       cache on the CPU in both; the last position's logits compared, then
//       N tokens decoded greedily by both

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-tensix.h"
#include "gguf.h"
#include "llama.h"

#include "layout.hpp"    // ggml-tensix: the device's values of the conversions

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

    namespace layout = ggml_tensix::layout;

    double seconds_since(std::chrono::steady_clock::time_point t0)
    {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    std::vector<int> int_list(std::string const& s)
    {
        std::vector<int> v;
        std::stringstream in(s);
        for (std::string part; std::getline(in, part, ',');)
            v.push_back(std::stoi(part));
        return v;
    }

    // ||out - ref|| / ||ref||, and the largest |out - ref| as a share of the
    // largest |ref|
    struct error
    {
        double norm = 0, largest = 0;
    };
    template <typename A, typename B>
    error error_of(std::vector<A> const& out, std::vector<B> const& ref)
    {
        double d2 = 0, r2 = 0, dmax = 0, rmax = 0;
        for (std::size_t i = 0; i != ref.size(); ++i)
        {
            double const d = double(out[i]) - double(ref[i]);
            d2 += d * d;
            r2 += double(ref[i]) * double(ref[i]);
            dmax = std::max(dmax, std::abs(d));
            rmax = std::max(rmax, std::abs(double(ref[i])));
        }
        return {std::sqrt(d2 / r2), dmax / rmax};
    }
    std::string str(error e)
    {
        char s[64];
        std::snprintf(s, sizeof(s), "%.3f %% / %.3f %%", 100 * e.norm, 100 * e.largest);
        return s;
    }

    // rows x n = x (rows x k) times w^T (w: n rows of k), in float64
    template <typename X, typename W>
    std::vector<double> product(std::vector<X> const& x, std::vector<W> const& w, std::size_t rows,
        std::size_t k, std::size_t n)
    {
        std::vector<double> y(rows * n);
        for (std::size_t r = 0; r != rows; ++r)
        {
            for (std::size_t c = 0; c != n; ++c)
            {
                double s = 0;
                for (std::size_t i = 0; i != k; ++i)
                    s += double(x[r * k + i]) * double(w[c * k + i]);
                y[r * n + c] = s;
            }
        }
        return y;
    }

    ///////////////////////////////////////////////////////////////////////////
    // The products of a layer

    // A weight of the GGUF: its type, shape and bytes
    struct weight
    {
        std::string name;
        ggml_type type;
        std::int64_t k, n;
        std::vector<std::uint8_t> bytes;
    };

    weight read_weight(gguf_context* g, ggml_context* meta, std::string const& file, std::string const& name)
    {
        std::int64_t const id = gguf_find_tensor(g, name.c_str());
        if (id < 0)
            throw std::runtime_error("no tensor " + name);
        ggml_tensor const* const t = ggml_get_tensor(meta, name.c_str());
        weight w{name, t->type, t->ne[0], t->ne[1], std::vector<std::uint8_t>(ggml_nbytes(t))};
        std::ifstream in(file, std::ios::binary);
        in.seekg(std::streamoff(gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id)));
        in.read(reinterpret_cast<char*>(w.bytes.data()), std::streamsize(w.bytes.size()));
        if (!in)
            throw std::runtime_error("can't read " + name);
        return w;
    }

    std::vector<float> dequantized(weight const& w)
    {
        std::vector<float> v(w.k * w.n);
        if (w.type == GGML_TYPE_F32)
            std::memcpy(v.data(), w.bytes.data(), v.size() * sizeof(float));
        else
            ggml_get_type_traits(w.type)->to_float(w.bytes.data(), v.data(), std::int64_t(v.size()));
        return v;
    }

    // What the device holds of the weights (n rows of k, ggml's order): the
    // engine's conversion to bfloat8_b tiles of the k x n matrix, unpacked
    std::vector<float> device_weights(std::vector<float> const& w, std::size_t k, std::size_t n)
    {
        std::vector<std::uint8_t> tiles(k * n / layout::tile_values * layout::bfp8_tile_bytes);
        layout::pack_bfp8(k, n, [&](std::size_t r, std::size_t c) { return w[c * k + r]; }, tiles.data());
        std::vector<float> const kn = layout::unpack_bfp8(k, n, tiles.data());
        std::vector<float> rows(k * n);
        for (std::size_t c = 0; c != n; ++c)
        {
            for (std::size_t r = 0; r != k; ++r)
                rows[c * k + r] = kn[r * n + c];
        }
        return rows;
    }

    // y = w x for each weight, all in one graph, on one backend; the weights
    // in a buffer marked as weights, as llama.cpp marks them
    std::vector<std::vector<float>> run_products(ggml_backend_t backend, std::vector<weight> const& weights,
        std::vector<std::vector<float>> const& inputs, std::int64_t rows, double* seconds)
    {
        std::size_t const n = weights.size();
        ggml_init_params const wp = {(n + 1) * ggml_tensor_overhead(), nullptr, true};
        ggml_context* const wctx = ggml_init(wp);
        std::vector<ggml_tensor*> ws;
        for (auto const& w : weights)
        {
            ws.push_back(ggml_new_tensor_2d(wctx, w.type, w.k, w.n));
            ggml_set_name(ws.back(), w.name.c_str());
        }
        ggml_backend_buffer_t const wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (std::size_t i = 0; i != n; ++i)
            ggml_backend_tensor_set(ws[i], weights[i].bytes.data(), 0, weights[i].bytes.size());

        ggml_init_params const gp = {
            (3 * n + 1) * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true};
        ggml_context* const gctx = ggml_init(gp);
        ggml_cgraph* const graph = ggml_new_graph(gctx);
        std::vector<ggml_tensor*> xs, ys;
        for (std::size_t i = 0; i != n; ++i)
        {
            xs.push_back(ggml_new_tensor_2d(gctx, GGML_TYPE_F32, weights[i].k, rows));
            ys.push_back(ggml_mul_mat(gctx, ws[i], xs.back()));
            ggml_build_forward_expand(graph, ys.back());
        }
        ggml_backend_buffer_t const gbuf = ggml_backend_alloc_ctx_tensors(gctx, backend);
        for (std::size_t i = 0; i != n; ++i)
        {
            if (!ggml_backend_supports_op(backend, ys[i]))
                throw std::runtime_error(std::string("the backend declines the product with ") +
                    weights[i].name);
            ggml_backend_tensor_set(xs[i], inputs[i].data(), 0, ggml_nbytes(xs[i]));
        }
        auto const t0 = std::chrono::steady_clock::now();
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("the graph failed");
        *seconds = seconds_since(t0);
        std::vector<std::vector<float>> outputs;
        for (std::size_t i = 0; i != n; ++i)
        {
            outputs.emplace_back(ggml_nelements(ys[i]));
            ggml_backend_tensor_get(ys[i], outputs.back().data(), 0, ggml_nbytes(ys[i]));
        }
        ggml_backend_buffer_free(gbuf);
        ggml_free(gctx);
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
        return outputs;
    }

    bool test_products(std::string const& file, std::vector<int> const& layers, std::vector<int> const& row_counts)
    {
        ggml_context* meta = nullptr;
        gguf_init_params const gp = {true, &meta};
        gguf_context* const g = gguf_init_from_file(file.c_str(), gp);
        if (g == nullptr)
            throw std::runtime_error("can't read " + file);

        ggml_backend_t const tensix = ggml_backend_tensix_init();
        ggml_backend_t const cpu = ggml_backend_cpu_init();
        if (tensix == nullptr || cpu == nullptr)
            throw std::runtime_error("no Tensix or CPU backend");
        std::printf("Tensix device: %s\n", ggml_backend_dev_description(ggml_backend_get_device(tensix)));

        char const* const names[] = {"attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"};
        bool ok = true;
        std::mt19937 gen(1);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        for (int layer : layers)
        {
            std::vector<weight> weights;
            std::vector<std::vector<float>> gguf_w, device_w;
            for (char const* name : names)
            {
                weights.push_back(read_weight(g, meta, file, "blk." + std::to_string(layer) + "." + name + ".weight"));
                gguf_w.push_back(dequantized(weights.back()));
                device_w.push_back(device_weights(gguf_w.back(), weights.back().k, weights.back().n));
            }
            for (int rows : row_counts)
            {
                std::vector<std::vector<float>> inputs, device_x;
                for (auto const& w : weights)
                {
                    inputs.emplace_back(rows * w.k);
                    for (float& v : inputs.back())
                        v = normal(gen);
                    device_x.emplace_back(inputs.back().size());
                    std::transform(inputs.back().begin(), inputs.back().end(), device_x.back().begin(),
                        [](float v) { return layout::from_bf16(layout::to_bf16(v)); });
                }
                double t_tensix = 0, t_cpu = 0;
                auto const out = run_products(tensix, weights, inputs, rows, &t_tensix);
                auto const ref_cpu = run_products(cpu, weights, inputs, rows, &t_cpu);
                std::printf("\n== layer %d, %d rows: 7 products in one graph, %.2f s on the Tensix backend, "
                            "%.3f s on the CPU\n",
                    layer, rows, t_tensix, t_cpu);
                std::printf("%-12s %-22s %-22s %-22s %-22s\n", "product", "vs float64 (device)",
                    "vs float64 (GGUF)", "CPU vs float64 (GGUF)", "vs CPU backend");
                for (std::size_t i = 0; i != weights.size(); ++i)
                {
                    auto const& w = weights[i];
                    auto const ref_dev = product(device_x[i], device_w[i], rows, w.k, w.n);
                    auto const ref_gguf = product(inputs[i], gguf_w[i], rows, w.k, w.n);
                    error const e_dev = error_of(out[i], ref_dev);
                    error const e_gguf = error_of(out[i], ref_gguf);
                    // 10a's tolerances: HiFi2 against the device's values; about 1 % against the GGUF
                    bool const pass = e_dev.norm <= 0.005 && e_dev.largest <= 0.01 && e_gguf.norm <= 0.0125;
                    ok = ok && pass;
                    std::printf("%-12s %-22s %-22s %-22s %-22s %s\n", names[i], str(e_dev).c_str(),
                        str(e_gguf).c_str(), str(error_of(ref_cpu[i], ref_gguf)).c_str(),
                        str(error_of(out[i], ref_cpu[i])).c_str(), pass ? "ok" : "FAILED");
                }
            }
        }
        ggml_backend_free(cpu);
        ggml_backend_free(tensix);
        gguf_free(g);
        ggml_free(meta);
        return ok;
    }

    ///////////////////////////////////////////////////////////////////////////
    // A whole model

    struct model_run
    {
        llama_model* model = nullptr;
        llama_context* ctx = nullptr;
        llama_batch_ext* batch = nullptr;
        llama_pos pos = 0;                  // the next token's position
        std::vector<llama_token> tokens;    // generated

        ~model_run()
        {
            llama_batch_ext_free(batch);
            llama_free(ctx);
            llama_model_free(model);
        }
    };

    void open(model_run& m, std::string const& file, bool tensix, int layers_on_device)
    {
        llama_model_params mp = llama_model_default_params();
        static ggml_backend_dev_t tensix_devices[2] = {ggml_backend_dev_by_name("Tensix"), nullptr};
        static ggml_backend_dev_t no_devices[1] = {nullptr};
        // the output layer's weights stay on the CPU: their product isn't
        // one of the recorded shapes, and with them on the backend the CPU
        // would read them back at every step
        static llama_model_tensor_buft_override const output_on_cpu[2] = {
            {"^output\\.weight$", ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}};
        mp.devices = tensix ? tensix_devices : no_devices;
        mp.n_gpu_layers = tensix ? layers_on_device : 0;
        if (tensix)
            mp.tensor_buft_overrides = output_on_cpu;
        mp.load_mode = LLAMA_LOAD_MODE_NONE;
        m.model = llama_model_load_from_file(file.c_str(), mp);
        if (m.model == nullptr)
            throw std::runtime_error("can't load " + file);
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 256;
        cp.n_batch = 32;
        cp.n_ubatch = 32;    // the recordings take up to 32 rows
        cp.offload_kqv = false;    // the KV cache and attention on the CPU (12b.1)
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.n_threads = cp.n_threads_batch = 8;
        m.ctx = llama_init_from_model(m.model, cp);
        if (m.ctx == nullptr)
            throw std::runtime_error("can't make a context");
        m.batch = llama_batch_ext_init(m.ctx);
    }

    // decodes tokens, returns the last position's logits
    std::vector<float> decode(model_run& m, std::vector<llama_token> const& tokens, double* seconds)
    {
        llama_batch_ext_clear(m.batch);
        for (std::size_t i = 0; i != tokens.size(); ++i)
        {
            std::int32_t const idx = llama_batch_ext_add_token(m.batch, 0, tokens[i]);
            llama_pos const pos = m.pos++;
            if (idx < 0 || !llama_batch_ext_set_pos(m.batch, idx, &pos) ||
                !llama_batch_ext_set_output_logits(m.batch, idx, i + 1 == tokens.size()))
                throw std::runtime_error("can't make the batch");
        }
        auto const t0 = std::chrono::steady_clock::now();
        if (llama_process(m.ctx, LLAMA_PROCESS_TYPE_DECODE, m.batch) != 0)
            throw std::runtime_error("llama_process failed");
        *seconds = seconds_since(t0);
        int const n = llama_vocab_n_tokens(llama_model_get_vocab(m.model));
        float const* const l = llama_get_logits_ith(m.ctx, -1);
        return {l, l + n};
    }

    std::vector<int> top(std::vector<float> const& logits, int k)
    {
        std::vector<int> ids(logits.size());
        for (std::size_t i = 0; i != ids.size(); ++i)
            ids[i] = int(i);
        std::partial_sort(ids.begin(), ids.begin() + k, ids.end(),
            [&](int a, int b) { return logits[a] > logits[b]; });
        ids.resize(k);
        return ids;
    }

    std::string piece(llama_model const* model, llama_token t)
    {
        char buf[128];
        int const n = llama_token_to_piece(llama_model_get_vocab(model), t, buf, sizeof(buf), 0, true);
        return n > 0 ? std::string(buf, n) : std::string();
    }

    bool test_model(std::string const& file, std::string const& prompt, int n_tokens, int layers_on_device)
    {
        llama_backend_init();
        model_run cpu, tensix;
        open(cpu, file, false, 0);
        auto const t_load = std::chrono::steady_clock::now();
        open(tensix, file, true, layers_on_device);
        std::printf("loaded the model onto the Tensix backend in %.1f s\n", seconds_since(t_load));
        // the weights must really be in the card's memory, not on the CPU
        std::size_t free = 0, total = 0;
        ggml_backend_dev_memory(ggml_backend_dev_by_name("Tensix"), &free, &total);
        std::printf("Tensix memory in use: %.2f GiB of %.2f GiB\n", double(total - free) / double(1ull << 30),
            double(total) / double(1ull << 30));
        if (total - free < (std::size_t(1) << 30))
            throw std::runtime_error("the model's weights aren't on the Tensix backend");

        llama_vocab const* const vocab = llama_model_get_vocab(cpu.model);
        std::vector<llama_token> tokens(prompt.size() + 8);
        int const n = llama_tokenize(vocab, prompt.c_str(), std::int32_t(prompt.size()), tokens.data(),
            std::int32_t(tokens.size()), true, false);
        if (n <= 0 || n > 32)
            throw std::runtime_error("the prompt must have 1 to 32 tokens");
        tokens.resize(n);
        std::printf("prompt \"%s\": %d tokens\n", prompt.c_str(), n);

        bool same_tokens = true;
        std::vector<llama_token> in_cpu = tokens, in_tensix = tokens;
        for (int step = 0; step <= n_tokens; ++step)
        {
            double t_cpu = 0, t_tensix = 0;
            auto const l_cpu = decode(cpu, in_cpu, &t_cpu);
            auto const l_tensix = decode(tensix, in_tensix, &t_tensix);
            auto const top_cpu = top(l_cpu, 5);
            auto const top_tensix = top(l_tensix, 5);
            int overlap = 0;
            for (int t : top_tensix)
                overlap += std::count(top_cpu.begin(), top_cpu.end(), t) != 0;
            std::printf("\n== %s: %.1f s on the Tensix backend, %.2f s on the CPU\n",
                step == 0 ? "prompt" : ("token " + std::to_string(step)).c_str(), t_tensix, t_cpu);
            std::printf("logits vs the CPU's: %s; top token %d \"%s\" (CPU: %d \"%s\"), top-5 overlap %d of 5\n",
                str(error_of(l_tensix, l_cpu)).c_str(), top_tensix[0], piece(tensix.model, top_tensix[0]).c_str(),
                top_cpu[0], piece(cpu.model, top_cpu[0]).c_str(), overlap);
            same_tokens = same_tokens && top_tensix[0] == top_cpu[0];
            in_cpu = {top_cpu[0]};
            in_tensix = {top_tensix[0]};
            cpu.tokens.push_back(top_cpu[0]);
            tensix.tokens.push_back(top_tensix[0]);
        }
        std::string text_cpu, text_tensix;
        for (auto t : cpu.tokens)
            text_cpu += piece(cpu.model, t);
        for (auto t : tensix.tokens)
            text_tensix += piece(tensix.model, t);
        std::printf("\nCPU:    %s%s\nTensix: %s%s\n", prompt.c_str(), text_cpu.c_str(), prompt.c_str(),
            text_tensix.c_str());
        llama_backend_free();
        return same_tokens;
    }
}    // namespace

int main(int argc, char** argv)
{
    std::string gguf, model, prompt = "The capital of France is";
    std::vector<int> layers = {0, 35}, rows = {32, 7, 1};
    int tokens = 1, layers_on_device = -1;    // all
    for (int i = 1; i + 1 < argc; i += 2)
    {
        std::string const a = argv[i], v = argv[i + 1];
        if (a == "--gguf")
            gguf = v;
        else if (a == "--model")
            model = v;
        else if (a == "--layers")
            layers = int_list(v);
        else if (a == "--rows")
            rows = int_list(v);
        else if (a == "--tokens")
            tokens = std::stoi(v);
        else if (a == "--prompt")
            prompt = v;
        else if (a == "--layers-on-device")
            layers_on_device = std::stoi(v);
    }
    if (gguf.empty() == model.empty())
    {
        std::fprintf(stderr,
            "usage: test-tensix-replay --gguf FILE [--layers 0,35] [--rows 32,7,1]\n"
            "       test-tensix-replay --model FILE [--tokens N] [--prompt TEXT] [--layers-on-device N]\n");
        return 2;
    }
    try
    {
        bool const ok = !gguf.empty() ? test_products(gguf, layers, rows) :
                                        test_model(model, prompt, tokens, layers_on_device);
        std::printf("\nVERDICT %s\n", ok ? "passed" : "FAILED");
        return ok ? 0 : 1;
    }
    catch (std::exception const& e)
    {
        std::printf("\nVERDICT error: %s\n", e.what());
        return 1;
    }
}
