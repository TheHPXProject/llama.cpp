// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// The replay engine of the Tensix backend against ggml's CPU backend (steps
// 12b.1 and 12b.2 of the study). Needs the engine's environment
// (GGML_TENSIX_ENGINE=replay, GGML_TENSIX_BUNDLE, GGML_TENSIX_CHIP; in ttsim
// the simulator's).
//
//   --gguf FILE [--layers 0,35 | --tensors NAMES] [--rows 32,7,1]
//       the seven matrix products of the given layers of a Qwen3-4B GGUF
//       (q, k, v, o, gate, up, down), one graph per layer and number of rows
//       with all seven, through the backend with the GGUF's weights and
//       random activations N(0, 1). More than 32 rows go through a scheduler
//       with the CPU backend: the engine declines them, and the CPU reads the
//       weights back from the card. Each product against three references:
//         - float64 of the values the device holds (the activations in
//           bfloat16, the weights in bfloat8_b, converted as the engine
//           converts them): what the recordings compute; step 10a's
//           tolerance for HiFi2 is norm <= 0.5 %, every element within 1 %
//           of the largest value
//         - float64 with the GGUF's weights and the activations as given:
//           what the conversions cost on top, about 1 % (10a: 0.84-0.87 %)
//         - ggml's CPU backend on the same weights and activations
//       With --tensors NAMES instead of --layers the products with these
//       weights, one graph per weight. token_embd.weight is the output layer
//       of a model that ties it to the embedding. Refused where the memory
//       isn't enough for it, as on a node of the card: there --model with
//       --reference tests the output layer.
//   --layer FILE [--layers 0,35] [--lengths 1,33,140,1000] [--rows 32,7,1]
//       one step of a whole Qwen3-4B layer (12b.2): the graph of llama.cpp's
//       Qwen3 layer for 32, 7 and 1 tokens, with the GGUF's weights, a KV
//       cache in the backend's memory that holds `length` cells after the
//       step, the tokens' K and V written into its last ones and attended
//       over (flash attention), and for one token the last layer's output
//       row; everything on the backend, against the same graph on the CPU
//       backend. Twice more with a cell that the mask hides, which the
//       recorded attention can't do. Intermediate results are compared with
//       tolerances compounded from steps 10a, 10c and 10d, the caches cell by
//       cell. Every batch also has to give what its tokens give one by one
//       on the backend (not with --one-by-one 0): bit for bit, or within the
//       tolerances for 32 tokens that attention takes in one replay, if the
//       bundle has no recording for any tokens (in the caches -0 counts as 0).
//       Then views on whole tiles: an ADD of a view of columns. Sequences in
//       streams of their own, in one step and alone, and parts of such a
//       cache read and written. Last, llama.cpp's greedy sampler on random
//       logits, if the bundle has it; with --greedy 1 it has to, and has to
//       find the tokens of several rows together.
//   --model FILE [--tokens N] [--prompt TEXT] [--layers-on-device N]
//           [--write-reference FILE | --reference FILE] [--greedy 1]
//       a whole model: the same prompt through llama.cpp on the CPU alone,
//       and then with all layers and the KV cache on the backend (the output
//       layer too, if the bundle has it), flash attention on in both; the last
//       position's logits compared, then N tokens decoded greedily by both.
//       A prompt of more than 32 tokens takes a step for each 32 of them.
//       The scheduler's splits of each step are counted (GGML_SCHED_DEBUG=1),
//       and it is printed where its time goes (GGML_TENSIX_TIMES=1).
//       The model has to fit into the CPU's memory for the first half. Where
//       it doesn't, as on a node of the card, --reference takes the results
//       of the CPU from a file that --write-reference has written on another
//       machine, for the same model, prompt and number of tokens. Writing
//       needs neither the backend nor its environment, and doesn't replace
//       a file that is there already. On a node leave
//       --layers-on-device alone: each layer kept on the CPU takes about
//       0.1 GB of its memory. With --greedy 1 llama.cpp's greedy sampler is
//       in the backend's graph: only the tokens are compared, the logits
//       aren't read.
//   --model FILE --conversations 1,4,8 [--tokens N] [--prompt TEXT]
//           [--layers-on-device N]
//       a whole model with several conversations, each in a stream of the
//       cache of its own: first each one alone, then the given numbers of
//       them in the same steps, all tokens picked in the backend's graph.
//       They have to get the tokens that each one gets alone. Prints the time
//       of each step and where it goes, and how long it takes to save a
//       conversation from the cache and to restore it into another stream,
//       where it has to go on alike. Compares nothing with the CPU. Up to
//       16 conversations, the largest number 1, 2, 4, 8 or 16. Each asks for
//       the capital of another country, TEXT comes before that. On the card
//       each one takes the memory of a whole stream (4096 cells, 576 MiB for
//       Qwen3-4B), however long it is.
//   --model FILE --guesses 3 --tokens 10 [--prompt TEXT]
//           [--layers-on-device N]
//       a whole model whose steps have guesses of the next tokens, 0, 1, ...
//       or all of them right in turn; the cells of the wrong ones are removed.
//       The reply has to be that of one token at a time. Compares nothing
//       with the CPU.

#if defined(GGML_TENSIX_HPX)
#include <hpx/hpx_start.hpp>    // before all others, see ggml-tensix's locks.hpp
#include <hpx/modules/async_local.hpp>
#include <hpx/modules/runtime_local.hpp>
#endif

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-tensix.h"
#include "gguf.h"
#include "llama.h"

#include "bundle.hpp"    // ggml-tensix: the recordings of a bundle
#include "layout.hpp"    // ggml-tensix: the device's values of the conversions

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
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
        {
            std::size_t end = 0;
            v.push_back(std::stoi(part, &end));
            if (end != part.size())    // "1 4 8" would be 1
                throw std::invalid_argument("not a list of numbers");
        }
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

    // One CPU backend for the references and the scheduler
    ggml_backend_t cpu_backend()
    {
        static ggml_backend_t const cpu = ggml_backend_cpu_init();
        return cpu;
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
        // ggml would abort, and the card's command queue not be given back
        if (wbuf == nullptr)
            throw std::runtime_error("the backend has no memory for the weights");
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
        // More rows than the recordings take: through a scheduler, which
        // runs the products on the CPU with the weights read back
        bool const scheduled = rows > 32 && backend != cpu_backend();
        ggml_backend_buffer_t gbuf = nullptr;
        ggml_backend_sched_t sched = nullptr;
        if (scheduled)
        {
            ggml_backend_t backends[2] = {backend, cpu_backend()};
            sched = ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, false);
            for (auto* x : xs)
                ggml_set_input(x);
            if (!ggml_backend_sched_alloc_graph(sched, graph))
                throw std::runtime_error("the scheduler can't allocate the graph");
        }
        else
        {
            gbuf = ggml_backend_alloc_ctx_tensors(gctx, backend);
            if (gbuf == nullptr)
                throw std::runtime_error("the backend has no memory for the inputs and outputs");
        }
        for (std::size_t i = 0; i != n; ++i)
        {
            if (!scheduled && !ggml_backend_supports_op(backend, ys[i]))
                throw std::runtime_error(std::string("the backend declines the product with ") +
                    weights[i].name);
            ggml_backend_tensor_set(xs[i], inputs[i].data(), 0, ggml_nbytes(xs[i]));
        }
        auto const t0 = std::chrono::steady_clock::now();
        if ((scheduled ? ggml_backend_sched_graph_compute(sched, graph) : ggml_backend_graph_compute(backend, graph)) !=
            GGML_STATUS_SUCCESS)
            throw std::runtime_error("the graph failed");
        *seconds = seconds_since(t0);
        if (scheduled)
        {
            int on_backend = 0;
            for (std::size_t i = 0; i != n; ++i)
                on_backend += ggml_backend_sched_get_tensor_backend(sched, ys[i]) == backend;
            std::printf("%d rows through the scheduler: %d splits, %d of %zu products on the Tensix backend\n",
                int(rows), ggml_backend_sched_get_n_splits(sched), on_backend, n);
        }
        std::vector<std::vector<float>> outputs;
        for (std::size_t i = 0; i != n; ++i)
        {
            outputs.emplace_back(ggml_nelements(ys[i]));
            ggml_backend_tensor_get(ys[i], outputs.back().data(), 0, ggml_nbytes(ys[i]));
        }
        if (sched != nullptr)
            ggml_backend_sched_free(sched);
        if (gbuf != nullptr)
            ggml_backend_buffer_free(gbuf);
        ggml_free(gctx);
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
        return outputs;
    }

    // In bytes
    double available_memory()
    {
        std::ifstream in("/proc/meminfo");
        for (std::string line; std::getline(in, line);)
        {
            double kb = 0;
            if (std::sscanf(line.c_str(), "MemAvailable: %lf kB", &kb) == 1)
                return kb * 1024;
        }
        throw std::runtime_error("can't tell how much memory is available");
    }

    // Refuses a tensor that the products can't be tested with, for at most
    // `rows` rows. To be called before the backend is used: a program that
    // aborts, or is killed for want of memory, doesn't give the card's command
    // queue back.
    void check_tensor(ggml_tensor const* t, std::string const& name, int rows)
    {
        if (t == nullptr)
            throw std::runtime_error("no tensor " + name);
        // A matrix of whole tiles, as device_weights() needs it, of a type
        // that dequantized() converts and ggml_mul_mat() takes without a scale
        bool const whole_tiles = ggml_nelements(t) != 0 && t->ne[0] % std::int64_t(layout::tile) == 0 &&
            t->ne[1] % std::int64_t(layout::tile) == 0 && t->ne[2] == 1 && t->ne[3] == 1;
        bool const converts = t->type == GGML_TYPE_F32 || ggml_get_type_traits(t->type)->to_float != nullptr;
        if (!whole_tiles || !converts || ggml_needs_scale(t->type))
            throw std::runtime_error(name + " isn't a matrix the test can compute references for");

        // Of the weight, at most four copies as floats at a time, and its
        // bytes twice. For more than 32 rows it is read back for the CPU: a
        // fifth copy, and its bytes four times. Of the rows, four copies of
        // the inputs as floats (two here, two in the graphs), and of the
        // outputs eight (the backend's and the CPU's, two each, and two
        // references in float64).
        bool const read_back = rows > 32;
        double const needed = (read_back ? 4.0 : 2.0) * double(ggml_nbytes(t)) +
            sizeof(float) *
                ((read_back ? 5.0 : 4.0) * double(ggml_nelements(t)) +
                    rows * (4.0 * double(t->ne[0]) + 8.0 * double(t->ne[1])));
        if (needed > available_memory())
            throw std::runtime_error("not enough memory for the products with " + name);
    }

    // tensors: the names of weights to use instead of the layers'
    bool test_products(std::string const& file, std::vector<int> const& layers, std::vector<std::string> const& tensors,
        std::vector<int> const& row_counts)
    {
        ggml_context* meta = nullptr;
        gguf_init_params const gp = {true, &meta};
        gguf_context* const g = gguf_init_from_file(file.c_str(), gp);
        if (g == nullptr)
            throw std::runtime_error("can't read " + file);
        if (std::any_of(row_counts.begin(), row_counts.end(), [](int rows) { return rows < 1; }))
            throw std::runtime_error("--rows takes numbers of at least 1");

        // before the backend is used, see check_tensor()
        int const most_rows = row_counts.empty() ? 0 : *std::max_element(row_counts.begin(), row_counts.end());
        for (std::string const& name : tensors)
            check_tensor(ggml_get_tensor(meta, name.c_str()), name, most_rows);

        ggml_backend_t const tensix = ggml_backend_tensix_init();
        ggml_backend_t const cpu = cpu_backend();
        if (tensix == nullptr || cpu == nullptr)
            throw std::runtime_error("no Tensix or CPU backend");
        std::printf("Tensix device: %s\n", ggml_backend_dev_description(ggml_backend_get_device(tensix)));

        struct group
        {
            std::string title;
            std::vector<std::string> names, weights;    // as printed, in the file
        };
        std::vector<group> groups;
        for (std::string const& tensor : tensors)
            groups.push_back({tensor, {tensor.substr(0, tensor.find('.'))}, {tensor}});
        if (tensors.empty())
        {
            for (int layer : layers)
            {
                group one{"layer " + std::to_string(layer), {}, {}};
                for (char const* name : {"attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"})
                {
                    one.names.push_back(name);
                    one.weights.push_back("blk." + std::to_string(layer) + "." + name + ".weight");
                }
                groups.push_back(std::move(one));
            }
        }
        bool ok = true;
        std::mt19937 gen(1);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        for (group const& one : groups)
        {
            std::vector<weight> weights;
            std::vector<std::vector<float>> gguf_w, device_w;
            for (std::string const& name : one.weights)
            {
                weights.push_back(read_weight(g, meta, file, name));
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
                std::printf("\n== %s, %d rows: %zu products in one graph, %.4f s on the Tensix backend, "
                            "%.4f s on the CPU\n",
                    one.title.c_str(), rows, weights.size(), t_tensix, t_cpu);
                std::printf("%-12s %-22s %-22s %-22s %-22s\n", "product", "vs float64 (device)",
                    "vs float64 (GGUF)", "CPU vs float64 (GGUF)", "vs CPU backend");
                for (std::size_t i = 0; i != weights.size(); ++i)
                {
                    auto const& w = weights[i];
                    auto const ref_dev = product(device_x[i], device_w[i], rows, w.k, w.n);
                    auto const ref_gguf = product(inputs[i], gguf_w[i], rows, w.k, w.n);
                    error const e_dev = error_of(out[i], ref_dev);
                    error const e_gguf = error_of(out[i], ref_gguf);
                    // 10a's tolerances: HiFi2 against the device's values; about 1 % against the GGUF.
                    // More than 32 rows run on the CPU, which quantizes the activations to Q8_0 and gets the
                    // weights back from the card requantized: its own error on top (12b.1: 0.51-0.56 %)
                    bool const pass = rows > 32 ?
                        e_dev.norm <= 0.0125 && e_gguf.norm <= 0.0175 :
                        e_dev.norm <= 0.005 && e_dev.largest <= 0.01 && e_gguf.norm <= 0.0125;
                    ok = ok && pass;
                    std::printf("%-12s %-22s %-22s %-22s %-22s %s\n", one.names[i].c_str(), str(e_dev).c_str(),
                        str(e_gguf).c_str(), str(error_of(ref_cpu[i], ref_gguf)).c_str(),
                        str(error_of(out[i], ref_cpu[i])).c_str(), pass ? "ok" : "FAILED");
                }
            }
        }
        ggml_backend_free(tensix);
        gguf_free(g);
        ggml_free(meta);
        return ok;
    }

    ///////////////////////////////////////////////////////////////////////////
    // A whole layer (12b.2)

    // Qwen3's hyperparameters the layer graph needs, from the GGUF
    struct layer_params
    {
        float eps = 0, freq_base = 0;
        int n_ctx_orig = 0;
    };

    layer_params read_layer_params(gguf_context* g)
    {
        auto const key = [&](char const* name) {
            std::int64_t const id = gguf_find_key(g, name);
            if (id < 0)
                throw std::runtime_error(std::string("no key ") + name);
            return id;
        };
        layer_params p;
        p.eps = gguf_get_val_f32(g, key("qwen3.attention.layer_norm_rms_epsilon"));
        p.freq_base = gguf_get_val_f32(g, key("qwen3.rope.freq_base"));
        p.n_ctx_orig = int(gguf_get_val_u32(g, key("qwen3.context_length")));
        return p;
    }

    // What one step of a layer gets: its tokens' hidden states and the
    // earlier cells of the KV cache (length - tokens of kv_size, the rest
    // zero). With kv_size cells, the mask of 32 tokens has the shape of a KV
    // cache, which the backend must not take it for.
    constexpr std::int64_t head_size = 128, n_head = 32, n_head_kv = 8, kv_size = 1024;
    constexpr std::int64_t kv_width = head_size * n_head_kv;

    struct layer_inputs
    {
        std::vector<float> x;
        std::vector<ggml_fp16_t> k_cache, v_cache;    // [cache_streams][kv_size][kv_width]
        int length = 0;                              // cells after the step
        int tokens = 1;                              // of the step, in the last cells
        int hidden = -1;                             // a cell that the mask hides from all tokens
        // Sequences in streams of their own, as in a cache that isn't
        // unified: how many the cache has, those with tokens in this step
        // (as many each, a sequence's tokens one after the other), and the
        // first of them
        int cache_streams = 1, streams = 1, first_stream = 0;
        // A free cell before the others that the first token goes into, as
        // llama.cpp may choose one after cells were given up; its position and
        // what it sees are the same. -1: none
        int first_into = -1;
        // The cells of a stream that attention gets, from the first on:
        // llama.cpp passes those in use, rounded up, and not all of them
        std::int64_t n_kv = kv_size;

        // The cells after the step differ, so that a stream that takes
        // another one's position or cache gives wrong results
        int length_of(int stream) const
        {
            return length - stream;
        }
        int per_stream() const
        {
            return tokens / streams;
        }
        // Token t's cell in its stream, and among those of the whole cache
        int cell_of(int t) const
        {
            return length_of(t / per_stream()) - per_stream() + t % per_stream();
        }
        std::int64_t index_of(int t) const
        {
            int const cell = t == 0 && first_into >= 0 ? first_into : cell_of(t);
            return std::int64_t(first_stream + t / per_stream()) * kv_size + cell;
        }
    };

    // The intermediate results compared, with the tolerances (relative
    // error norms) compounded from 10a (products: 1.25 % against the GGUF's
    // weights), 10c (norms 0.25 %, rope 0.3 %, SwiGLU 0.6 %, add 0.2 %) and
    // 10d (decode attention with the approximate exponential, 2.5 %), each
    // result's error the sum of those on its path, plus 0.2 % for the
    // layer's input rounded to bfloat16 (10a and 10c measured against the
    // device's own inputs, this against the CPU's in float32). Kcur is an
    // exception: in layer 0 the weights' rounding to bfloat8_b alone, with
    // everything else exact, puts some random tokens 2.8 % off where most are
    // at 0.7 % (layer 35: 1.2 % at most), and the product's fidelity adds to
    // it (4.2 % seen for a token).
    struct compared
    {
        char const* name;
        double tolerance;
    };
    constexpr compared layer_results[] = {{"attn_norm", 0.0045}, {"Qcur", 0.0225}, {"Kcur", 0.045},
        {"attn", 0.0475}, {"attn_out", 0.060}, {"ffn_inp", 0.062}, {"ffn_out", 0.0915}, {"l_out", 0.0935}};
    // the first of them that attention has a part in: attn
    constexpr std::size_t first_attended = 3;

    // The backend's bundle; empty without one
    ggml_tensix::bundle::contents const& bundle()
    {
        static auto const contents = [] {
            char const* const path = std::getenv("GGML_TENSIX_BUNDLE");
            if (path == nullptr)
                return ggml_tensix::bundle::contents{};
            std::ifstream in(path, std::ios::binary);
            return ggml_tensix::bundle::load(in);
        }();
        return contents;
    }

    // Whether it has a recording of the operation
    bool bundle_has(char const* op)
    {
        auto const& recordings = bundle().recordings;
        return std::any_of(recordings.begin(), recordings.end(), [&](auto const& r) { return r.op == op; });
    }

    // Whether the bundle has a list of a whole layer with the recordings that
    // take any tokens. Then each layer of any step is to be replayed as a
    // whole, but for the last one, which has the output row
    bool has_lists_for_any_step()
    {
        auto const& all = bundle();
        return std::any_of(all.sequences.begin(), all.sequences.end(), [&](auto const& sequence) {
            auto const has = [&](char const* op) {
                return std::any_of(sequence.operations.begin(), sequence.operations.end(),
                    [&](std::uint32_t i) { return all.recordings.at(i).op == op; });
            };
            return has("SET_ROWS_PARTS") && has("FLASH_ATTN_EXT_PARTS");
        });
    }

    // The same bits give the same number (FNV-1a), to compare two runs
    std::uint32_t checksum(std::vector<float> const& values)
    {
        auto const* const bytes = reinterpret_cast<std::uint8_t const*>(values.data());
        return std::accumulate(bytes, bytes + values.size() * sizeof(float), std::uint32_t(2166136261),
            [](std::uint32_t h, std::uint8_t b) { return (h ^ b) * 16777619u; });
    }

    struct layer_outputs
    {
        std::vector<std::vector<float>> results;    // as layer_results
        std::vector<ggml_fp16_t> k_cache, v_cache;
        int nodes = 0;
        double seconds = 0;
    };

    // One step of llama.cpp's Qwen3 layer (src/models/qwen3.cpp,
    // build_attn_mha() with flash attention, the KV cache's cpy_k/cpy_v)
    // for some tokens on a backend: weights in a buffer of weights, the cache
    // and the inputs in a buffer of any use, the graph's tensors in
    // ggml-alloc's compute buffer; the graph computed by the backend alone
    layer_outputs run_layer(ggml_backend_t backend, std::vector<weight> const& w, layer_params const& p,
        layer_inputs const& in, bool last_layer)
    {
        ggml_init_params const wp = {16 * ggml_tensor_overhead(), nullptr, true};
        ggml_context* const wctx = ggml_init(wp);
        std::vector<ggml_tensor*> wt;
        for (auto const& x : w)
        {
            wt.push_back(x.n == 1 ? ggml_new_tensor_1d(wctx, x.type, x.k) : ggml_new_tensor_2d(wctx, x.type, x.k, x.n));
            ggml_set_name(wt.back(), x.name.c_str());
        }
        ggml_backend_buffer_t const wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
        // as llama.cpp's model loader marks its buffers: the engine keeps
        // weights in bfloat8_b tiles, vectors in bfloat16 tiles
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (std::size_t i = 0; i != w.size(); ++i)
            ggml_backend_tensor_set(wt[i], w[i].bytes.data(), 0, w[i].bytes.size());
        auto const W = [&](char const* name) {
            for (auto* t : wt)
            {
                if (std::strstr(t->name, name) != nullptr)
                    return t;
            }
            throw std::runtime_error(std::string("no weight ") + name);
        };

        // the inputs and the cache, in a buffer of any use as llama.cpp's
        // KV cache is
        std::int64_t const n = in.tokens;
        ggml_init_params const ip = {16 * ggml_tensor_overhead(), nullptr, true};
        ggml_context* const ictx = ggml_init(ip);
        ggml_tensor* const x = ggml_new_tensor_2d(ictx, GGML_TYPE_F32, w[0].k, n);
        ggml_tensor* const pos = ggml_new_tensor_1d(ictx, GGML_TYPE_I32, n);
        ggml_tensor* const idx = ggml_new_tensor_1d(ictx, GGML_TYPE_I64, n);
        ggml_tensor* const out_ids = ggml_new_tensor_1d(ictx, GGML_TYPE_I32, 1);
        ggml_tensor* const k_cache = ggml_new_tensor_3d(ictx, GGML_TYPE_F16, kv_width, kv_size, in.cache_streams);
        ggml_tensor* const v_cache = ggml_new_tensor_3d(ictx, GGML_TYPE_F16, kv_width, kv_size, in.cache_streams);
        ggml_backend_buffer_t const ibuf = ggml_backend_alloc_ctx_tensors(ictx, backend);
        // the tokens are in the last cells, each at its cell's position, and
        // see the cells up to their own
        std::int32_t const out_id = 0;
        std::vector<std::int32_t> positions(n);
        std::vector<std::int64_t> token_cells(n);
        std::vector<ggml_fp16_t> m(in.n_kv * n);
        for (std::int64_t t = 0; t != n; ++t)
        {
            token_cells[t] = in.index_of(int(t));
            positions[t] = in.cell_of(int(t));
            for (std::int64_t c = 0; c != in.n_kv; ++c)
                m[t * in.n_kv + c] = ggml_fp32_to_fp16(c <= positions[t] && c != in.hidden ? 0.0f : -INFINITY);
        }
        ggml_backend_tensor_set(x, in.x.data(), 0, ggml_nbytes(x));
        ggml_backend_tensor_set(pos, positions.data(), 0, ggml_nbytes(pos));
        ggml_backend_tensor_set(idx, token_cells.data(), 0, ggml_nbytes(idx));
        ggml_backend_tensor_set(out_ids, &out_id, 0, sizeof(out_id));
        ggml_backend_tensor_set(k_cache, in.k_cache.data(), 0, ggml_nbytes(k_cache));
        ggml_backend_tensor_set(v_cache, in.v_cache.data(), 0, ggml_nbytes(v_cache));

        // the graph, as llama.cpp builds it, with the mask an input in the
        // compute buffer as there
        ggml_init_params const gp = {256 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true};
        ggml_context* const gctx = ggml_init(gp);
        std::int64_t const per_stream = in.per_stream();
        ggml_tensor* const mask = ggml_new_tensor_4d(gctx, GGML_TYPE_F16, in.n_kv, per_stream, 1, in.streams);
        ggml_set_input(mask);
        auto const norm = [&](ggml_tensor* t, ggml_tensor* weight) {
            return ggml_mul(gctx, ggml_rms_norm(gctx, t, p.eps), weight);
        };
        auto const rope = [&](ggml_tensor* t) {
            return ggml_rope_ext(gctx, t, pos, nullptr, int(head_size), GGML_ROPE_TYPE_NEOX, p.n_ctx_orig,
                p.freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        };
        ggml_tensor* const attn_norm = norm(x, W("attn_norm"));
        ggml_tensor* q = ggml_mul_mat(gctx, W("attn_q."), attn_norm);
        ggml_tensor* k = ggml_mul_mat(gctx, W("attn_k."), attn_norm);
        ggml_tensor* v = ggml_mul_mat(gctx, W("attn_v."), attn_norm);
        q = rope(norm(ggml_reshape_3d(gctx, q, head_size, n_head, n), W("attn_q_norm")));
        k = rope(norm(ggml_reshape_3d(gctx, k, head_size, n_head_kv, n), W("attn_k_norm")));
        v = ggml_reshape_3d(gctx, v, head_size, n_head_kv, n);
        // the KV cache's cpy_k and cpy_v: the tokens' rows into their cells,
        // which are counted over all streams
        auto const all_cells = [&](ggml_tensor* c) {
            return in.cache_streams == 1 ? c : ggml_reshape_2d(gctx, c, kv_width, kv_size * in.cache_streams);
        };
        ggml_tensor* const set_k = ggml_set_rows(gctx, all_cells(k_cache), ggml_reshape_2d(gctx, k, kv_width, n), idx);
        ggml_tensor* const set_v = ggml_set_rows(gctx, all_cells(v_cache), ggml_reshape_2d(gctx, v, kv_width, n), idx);
        // get_k/get_v's views of the streams' cells, permuted as
        // build_attn_mha does
        auto const cells = [&](ggml_tensor* c) {
            ggml_tensor* const view = ggml_view_4d(gctx, c, head_size, n_head_kv, in.n_kv, in.streams,
                ggml_row_size(c->type, head_size), c->nb[1], c->nb[2], in.first_stream * c->nb[2]);
            return ggml_permute(gctx, view, 0, 2, 1, 3);
        };
        ggml_tensor* const qv = ggml_permute(gctx,
            ggml_view_4d(gctx, q, head_size, n_head, per_stream, in.streams, q->nb[1], q->nb[2],
                q->nb[2] * per_stream, 0),
            0, 2, 1, 3);
        ggml_tensor* const fa = ggml_flash_attn_ext(gctx, qv, cells(k_cache), cells(v_cache), mask,
            1.0f / std::sqrt(float(head_size)), 0.0f, 0.0f);
        ggml_flash_attn_ext_set_n_kv_max(fa, 0);
        ggml_prec_set_acc(fa, GGML_PREC_F32);
        ggml_tensor* const attn = ggml_reshape_2d(gctx, fa, head_size * n_head, n);
        ggml_tensor* attn_out = ggml_mul_mat(gctx, W("attn_output"), attn);
        ggml_tensor* inp_sa = x;
        if (last_layer)
        {
            // the last layer keeps the rows of the outputs
            attn_out = ggml_get_rows(gctx, attn_out, out_ids);
            inp_sa = ggml_get_rows(gctx, inp_sa, out_ids);
        }
        ggml_tensor* const ffn_inp = ggml_add(gctx, attn_out, inp_sa);
        ggml_tensor* const ffn_norm = norm(ffn_inp, W("ffn_norm"));
        ggml_tensor* const swiglu = ggml_swiglu_split(gctx, ggml_mul_mat(gctx, W("ffn_gate"), ffn_norm),
            ggml_mul_mat(gctx, W("ffn_up"), ffn_norm));
        ggml_tensor* const ffn_out = ggml_mul_mat(gctx, W("ffn_down"), swiglu);
        ggml_tensor* const l_out = ggml_add(gctx, ffn_out, ffn_inp);
        ggml_tensor* const results[] = {attn_norm, q, k, attn, attn_out, ffn_inp, ffn_out, l_out};

        ggml_cgraph* const graph = ggml_new_graph(gctx);
        // llama.cpp's order, which a bundle's list of a whole layer has: q, v
        // and k, then the cache is written before attention reads it
        ggml_build_forward_expand(graph, q);
        ggml_build_forward_expand(graph, v);
        ggml_build_forward_expand(graph, k);
        ggml_build_forward_expand(graph, set_k);
        ggml_build_forward_expand(graph, set_v);
        for (auto* r : results)
            ggml_set_output(r);
        ggml_build_forward_expand(graph, l_out);

        // a step is one split: the backend takes every operation. Asked before
        // the graph is allocated, as the scheduler does
        layer_outputs out;
        for (int i = 0; i != ggml_graph_n_nodes(graph); ++i)
        {
            ggml_tensor* const node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_VIEW ||
                node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE)
                continue;
            ++out.nodes;
            if (!ggml_backend_supports_op(backend, node))
                throw std::runtime_error(std::string("the backend declines ") + ggml_op_desc(node) + " " +
                    node->name);
        }
        ggml_gallocr_t const galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (!ggml_gallocr_alloc_graph(galloc, graph))
            throw std::runtime_error("can't allocate the layer's graph");
        ggml_backend_tensor_set(mask, m.data(), 0, ggml_nbytes(mask));
        auto const t0 = std::chrono::steady_clock::now();
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("the layer's graph failed");
        out.seconds = seconds_since(t0);
        for (auto* r : results)
        {
            out.results.emplace_back(ggml_nelements(r));
            ggml_backend_tensor_get(r, out.results.back().data(), 0, ggml_nbytes(r));
        }
        out.k_cache.resize(ggml_nelements(k_cache));
        out.v_cache.resize(ggml_nelements(v_cache));
        ggml_backend_tensor_get(k_cache, out.k_cache.data(), 0, ggml_nbytes(k_cache));
        ggml_backend_tensor_get(v_cache, out.v_cache.data(), 0, ggml_nbytes(v_cache));

        ggml_gallocr_free(galloc);
        ggml_free(gctx);
        ggml_backend_buffer_free(ibuf);
        ggml_free(ictx);
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
        return out;
    }

    std::vector<float> to_float(std::vector<ggml_fp16_t> const& v, std::size_t from, std::size_t n)
    {
        std::vector<float> f(n);
        for (std::size_t i = 0; i != n; ++i)
            f[i] = ggml_fp16_to_fp32(v[from + i]);
        return f;
    }

    // A view of whole tiles of columns: an ADD of columns 2560 to 5119 of a
    // [9728, 1] activation (the tile at page 80, of bank 0) runs on the
    // backend; columns 32 to 2591 (page 1) can't be addressed and are
    // declined
    bool test_views(ggml_backend_t tensix)
    {
        ggml_init_params const ip = {8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true};
        ggml_context* const ctx = ggml_init(ip);
        ggml_tensor* const a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 9728, 1);
        ggml_tensor* const b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2560, 1);
        ggml_backend_buffer_t const buf = ggml_backend_alloc_ctx_tensors(ctx, tensix);
        std::vector<float> av(9728), bv(2560);
        std::mt19937 gen(3);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        for (auto& v : av)
            v = normal(gen);
        for (auto& v : bv)
            v = normal(gen);
        ggml_backend_tensor_set(a, av.data(), 0, ggml_nbytes(a));
        ggml_backend_tensor_set(b, bv.data(), 0, ggml_nbytes(b));

        ggml_tensor* const aligned = ggml_add(ctx, ggml_view_2d(ctx, a, 2560, 1, a->nb[1], 2560 * sizeof(float)), b);
        ggml_tensor* const unaligned = ggml_add(ctx, ggml_view_2d(ctx, a, 2560, 1, a->nb[1], 32 * sizeof(float)), b);
        bool const declined = !ggml_backend_supports_op(tensix, unaligned);
        bool const supported = ggml_backend_supports_op(tensix, aligned);
        ggml_cgraph* const graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, aligned);
        ggml_gallocr_t const galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(tensix));
        error e{1, 1};
        if (supported && ggml_gallocr_alloc_graph(galloc, graph) &&
            ggml_backend_graph_compute(tensix, graph) == GGML_STATUS_SUCCESS)
        {
            std::vector<float> out(2560), ref(2560);
            ggml_backend_tensor_get(aligned, out.data(), 0, ggml_nbytes(aligned));
            for (std::size_t i = 0; i != ref.size(); ++i)
                ref[i] = layout::from_bf16(layout::to_bf16(av[2560 + i])) + layout::from_bf16(layout::to_bf16(bv[i]));
            e = error_of(out, ref);
        }
        // the add in bfloat16: half an ulp of bfloat16 on the sum
        bool const ok = declined && supported && e.norm <= 0.004;
        std::printf("views: ADD of the columns at page 80 %s (vs the host: %s), at page 1 %s: %s\n",
            supported ? "supported" : "DECLINED", str(e).c_str(), declined ? "declined" : "SUPPORTED",
            ok ? "pass" : "FAIL");
        ggml_gallocr_free(galloc);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return ok;
    }

    // The same cache's tiles without a conversion: they have to be the values
    // that ggml's rows have, in the order that ggml-tensix.h describes, and
    // written to other cells they have to arrive there and nowhere else
    bool test_cache_tiles(ggml_backend_t tensix, ggml_tensor const* cache, std::vector<ggml_fp16_t> expected)
    {
        ggml_backend_reg_t const reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(tensix));
        auto const row_size = reinterpret_cast<ggml_backend_tensix_cache_row_size_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_tensix_cache_row_size"));
        auto const get = reinterpret_cast<ggml_backend_tensix_get_cache_tiles_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_tensix_get_cache_tiles"));
        auto const set = reinterpret_cast<ggml_backend_tensix_set_cache_tiles_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_tensix_set_cache_tiles"));
        std::size_t const width = cache->ne[0], cells = cache->ne[1];
        if (!row_size || !get || !set || row_size(cache) != 32 * width * sizeof(std::uint16_t))
        {
            std::printf("cache tiles: no functions, or the wrong size of a row: FAIL\n");
            return false;
        }
        // value c of a cell of the 64 from cell `first` of a stream on, found
        // by what the header says, not by the backend's own functions
        constexpr std::size_t count = 64;
        auto const index = [&](std::size_t cell, std::size_t c) {
            std::size_t const h = c / head_size, d = c % head_size;
            std::size_t const tile = h * (count / 32) * (head_size / 32) + cell / 32 * (head_size / 32) + d / 32;
            std::size_t const r = cell % 32, k = d % 32;
            return tile * 1024 + (r / 16 * 2 + k / 16) * 256 + r % 16 * 16 + k % 16;
        };
        std::vector<std::uint16_t> tiles(count * width);
        bool same = get(cache, 1, 32, count, tiles.data());
        for (std::size_t cell = 0; same && cell != count; ++cell)
        {
            for (std::size_t c = 0; same && c != width; ++c)
                same = ggml_fp32_to_fp16(layout::from_bf16(tiles[index(cell, c)])) ==
                    expected[((cells + 32 + cell) * width + c)];
        }
        // into the third stream, from its first cell on
        bool written = set(cache, 2, 0, count, tiles.data());
        std::copy_n(expected.begin() + (cells + 32) * width, count * width, expected.begin() + 2 * cells * width);
        std::vector<ggml_fp16_t> all(expected.size());
        ggml_backend_tensor_get(cache, all.data(), 0, ggml_nbytes(cache));
        written = written && all == expected;
        // refused: parts of rows, cells after the last, and a stream that
        // isn't there
        bool const refused = !get(cache, 0, 5, 32, tiles.data()) && !get(cache, 0, 0, 33, tiles.data()) &&
            !get(cache, 0, cells - 32, 64, tiles.data()) && !get(cache, 3, 0, 32, tiles.data()) &&
            !set(cache, 0, cells, 32, tiles.data());
        std::printf("cache tiles: read %s, written %s, wrong cells %s\n", same ? "pass" : "FAIL",
            written ? "pass" : "FAIL", refused ? "refused: pass" : "accepted: FAIL");
        return same && written && refused;
    }

    // The note for whoever takes the queue over: how many programs have used it
    // since the host handed it over. Not cleared at the end, so that a program
    // that takes over (take-over=yes) finds it
    bool test_note(ggml_backend_dev_t device)
    {
        ggml_backend_reg_t const reg = ggml_backend_dev_backend_reg(device);
        auto const get = reinterpret_cast<ggml_backend_tensix_get_note_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_tensix_get_note"));
        auto const set = reinterpret_cast<ggml_backend_tensix_set_note_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_tensix_set_note"));
        if (!get || !set)
        {
            std::printf("note: no functions: FAIL\n");
            return false;
        }
        // every byte is used, and says where it is
        auto const note_of = [](std::uint8_t programs) {
            std::vector<std::uint8_t> note(GGML_BACKEND_TENSIX_NOTE_SIZE);
            for (std::size_t i = 0; programs != 0 && i != note.size(); ++i)
                note[i] = static_cast<std::uint8_t>(programs + i * 7 + i / 256);
            return note;
        };
        std::vector<std::uint8_t> found(GGML_BACKEND_TENSIX_NOTE_SIZE, 0xff), again = found;
        std::vector<std::uint8_t> const none(found.size());
        bool ok = get(device, found.data());
        std::uint8_t const earlier = found == none ? 0 : found[0];
        ok = ok && found == note_of(earlier);
        std::vector<std::uint8_t> const mine = note_of(static_cast<std::uint8_t>(earlier + 1));
        ok = ok && set(device, mine.data()) && get(device, again.data()) && again == mine;
        // another backend's device has none
        ggml_backend_dev_t const cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ok = ok && !get(cpu, again.data()) && !set(cpu, none.data()) && !get(nullptr, again.data());
        std::printf("note: left by %d earlier programs: %s\n", earlier, ok ? "pass" : "FAIL");
        return ok;
    }

    // Weights that are tiles already: what the backend converts has to be the
    // tiles that ggml-tensix.h describes, and tiles written in pieces have to
    // give the same weight as the conversion
    bool test_weight_tiles(ggml_backend_t tensix)
    {
        ggml_backend_reg_t const reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(tensix));
        auto const size_of = reinterpret_cast<ggml_backend_tensix_weight_tiles_size_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_tensix_weight_tiles_size"));
        auto const get = reinterpret_cast<ggml_backend_tensix_get_weight_tiles_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_tensix_get_weight_tiles"));
        auto const set = reinterpret_cast<ggml_backend_tensix_set_weight_tiles_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_tensix_set_weight_tiles"));
        if (!size_of || !get || !set)
        {
            std::printf("weight tiles: no functions: FAIL\n");
            return false;
        }
        // the shape of the K and V products of Qwen3-4B, and of its norms
        constexpr std::int64_t width = 2560;
        ggml_init_params const ip = {8 * ggml_tensor_overhead(), nullptr, true};
        ggml_context* const ctx = ggml_init(ip);
        ggml_tensor* const matrices[] = {ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, kv_width),
            ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, kv_width)};
        ggml_tensor* const vectors[] = {
            ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width)};
        ggml_backend_buffer_t const buf = ggml_backend_alloc_ctx_tensors(ctx, tensix);
        if (buf == nullptr)
            throw std::runtime_error("the backend has no memory for the weights");
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);    // as llama.cpp's
        std::mt19937 gen(7);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        bool ok = true;
        for (bool const matrix : {true, false})
        {
            ggml_tensor* const from = matrix ? matrices[0] : vectors[0];
            ggml_tensor* const to = matrix ? matrices[1] : vectors[1];
            std::vector<float> values(ggml_nelements(from));
            for (float& v : values)
                v = normal(gen);
            // The first ones test the rounding, with results worked out by hand
            // from the header's rule: what follows uses the backend's own
            // conversion, or accepts half a step in both directions
            struct rounded
            {
                float value;
                int tile;    // the bfloat16, or the code in bfloat8_b
            };
            auto const p2 = [](int e) { return std::ldexp(1.0f, e); };
            std::vector<rounded> const by_hand = matrix ?
                // a row of 16 with the exponent of 1: a step is 2^-6
                std::vector<rounded>{{1.0f, 64}, {p2(-7), 0}, {3 * p2(-7), 2}, {5 * p2(-7), 2},
                    {-3 * p2(-7), 0x82}, {-p2(-7), 0}, {p2(-7) + p2(-23), 1}, {p2(-7) + p2(-24), 0},
                    {2.0f - p2(-10), 127}, {p2(-130), 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}} :
                // a step is 2^-7
                std::vector<rounded>{{1 + p2(-8), 0x3f80}, {1 + 3 * p2(-8), 0x3f82}, {-1 - 3 * p2(-8), 0xbf82},
                    {1 + p2(-8) + p2(-23), 0x3f81}, {1 + 3 * p2(-8) - p2(-23), 0x3f81}, {-p2(-130), 0x8000}};
            for (std::size_t i = 0; i != by_hand.size(); ++i)
                values[matrix ? i * width : i] = by_hand[i].value;
            std::vector<std::uint8_t> expected;
            if (matrix)
            {
                expected.resize(values.size() / layout::tile_values * layout::bfp8_tile_bytes);
                layout::pack_bfp8(width, kv_width,
                    [&](std::size_t r, std::size_t c) { return values[c * width + r]; }, expected.data());
            }
            else
            {
                std::vector<std::uint16_t> tiles(32 * width);
                for (std::size_t i = 0; i != values.size(); ++i)
                    tiles[i / 32 * 1024 + i % 32 / 16 * 256 + i % 16] = layout::to_bf16(values[i]);
                expected.resize(tiles.size() * 2);
                std::memcpy(expected.data(), tiles.data(), expected.size());
            }
            std::size_t page = 0;
            std::size_t const size = size_of(from, &page);
            bool const sized = size == expected.size() && page == (matrix ? 1088u : 2048u);
            ggml_backend_tensor_set(from, values.data(), 0, ggml_nbytes(from));
            std::vector<std::uint8_t> tiles(expected.size());
            bool read = sized && get(from, 0, size, tiles.data()) && tiles == expected;
            for (std::size_t i = 0; read && i != by_hand.size(); ++i)
            {
                std::uint16_t found = tiles[64 + i];    // behind the exponents
                if (!matrix)
                    std::memcpy(&found, tiles.data() + 2 * i, 2);
                read = found == by_hand[i].tile;
            }
            // pack_bfp8 is the backend's own: decode a matrix by what the
            // header says, rounded to nearest after the last bits are
            // cut off, unless m is at its limit
            for (std::size_t i = 0; matrix && read && i != values.size(); ++i)
            {
                std::size_t const r = i % width, c = i / width;
                std::uint8_t const* const tile = tiles.data() + (r / 32 * (kv_width / 32) + c / 32) * 1088;
                std::size_t const row = (r % 32 / 16 * 2 + c % 32 / 16) * 16 + r % 16;
                std::uint8_t const code = tile[64 + row * 16 + c % 16];
                float const step = std::ldexp(1.0f, tile[row] - 127 - 6);
                float const value = (code & 0x80 ? -step : step) * float(code & 0x7f);
                float largest = 0.0f;    // of the 16 values with this exponent
                for (std::size_t k = c / 16 * 16; k != c / 16 * 16 + 16; ++k)
                    largest = std::max(largest, std::fabs(values[k * width + r]));
                read = tile[row] == std::ilogb(largest) + 127 &&
                    std::fabs(value - values[i]) <= ((code & 0x7f) == 127 ? step : step / 2 + step / (1 << 17));
            }

            // in pieces that start and end in any bank, the last one first
            bool written = sized;
            std::size_t const cuts[] = {0, page, 6 * page, 13 * page, size};
            for (std::size_t i = std::size(cuts) - 1; written && i != 0; --i)
                written = set(to, cuts[i - 1], cuts[i] - cuts[i - 1], expected.data() + cuts[i - 1]);
            std::vector<float> a(values.size()), b(values.size());
            ggml_backend_tensor_get(from, a.data(), 0, ggml_nbytes(from));
            ggml_backend_tensor_get(to, b.data(), 0, ggml_nbytes(to));
            std::vector<std::uint8_t> piece(3 * page);
            written = written && a == b && get(to, 5 * page, piece.size(), piece.data()) &&
                std::equal(piece.begin(), piece.end(), expected.begin() + 5 * page);
            std::vector<std::uint8_t> const wrong(size, 0xa5);
            bool const refused = sized && !set(to, 5, page, wrong.data()) && !set(to, 0, page - 1, wrong.data()) &&
                !set(to, size, page, wrong.data()) && !get(to, page, size, tiles.data()) &&
                !get(to, size + page, page, tiles.data()) &&
                // offset + size is a small number again
                !set(to, page, SIZE_MAX / page * page, wrong.data()) &&
                // and nothing was written
                get(to, 0, size, tiles.data()) && tiles == expected;
            std::printf("weight tiles, a %s: read %s, written %s, wrong ranges %s\n", matrix ? "matrix" : "vector",
                read ? "pass" : "FAIL", written ? "pass" : "FAIL", refused ? "refused: pass" : "accepted: FAIL");
            ok = ok && read && written && refused;
        }
        // Where they are: in the order of their allocation, each in the free
        // range of the banks and after the one before
        auto const place_of = reinterpret_cast<ggml_backend_tensix_weight_place_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_tensix_weight_place"));
        auto const tensors_of = reinterpret_cast<ggml_backend_tensix_tensors_of_buffer_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_tensix_tensors_of_buffer"));
        ggml_tensor const* found[5] = {};
        bool placed = place_of != nullptr && tensors_of != nullptr && tensors_of(vectors[0], found, 5) == 4 &&
            found[0] == matrices[0] && found[1] == matrices[1] && found[2] == vectors[0] && found[3] == vectors[1];
        std::uint64_t free = 0;
        for (int i = 0; placed && i != 4; ++i)
        {
            ggml_backend_tensix_place p = {};
            std::size_t page = 0;
            std::size_t const size = size_of(found[i], &page);
            placed = place_of(found[i], &p) && p.page_size == page && p.n_pages * page == size && p.n_banks != 0;
            if (!placed)
                break;
            std::uint64_t const end = p.first_page + (p.n_pages + p.n_banks - 1) / p.n_banks * page;
            placed = p.first_page >= std::max(free, p.free_begin) && p.first_page % 64 == 0 && end <= p.free_end;
            free = end;
        }
        std::printf("weight tiles: their places %s\n", placed ? "pass" : "FAIL");
        ok = ok && placed;
        // no weights in tiles: a view, a KV cache, an activation of two tokens,
        // and a tensor without memory
        ggml_context* const other = ggml_init(ip);
        ggml_tensor* const none[] = {ggml_view_1d(other, vectors[1], width, 0),
            ggml_new_tensor_3d(other, GGML_TYPE_F16, kv_width, 96, 3),
            ggml_new_tensor_2d(other, GGML_TYPE_F32, width, 2), ggml_new_tensor_1d(other, GGML_TYPE_F32, width)};
        bool others = size_of(none[3], nullptr) == 0;
        ggml_backend_buffer_t const other_buf = ggml_backend_alloc_ctx_tensors(other, tensix);
        if (other_buf == nullptr)
            throw std::runtime_error("the backend has no memory for the other tensors");
        std::vector<std::uint8_t> some(2048);
        for (int i = 0; i != 3; ++i)
        {
            ggml_backend_tensix_place p = {};
            others = others && size_of(none[i], nullptr) == 0 && place_of && !place_of(none[i], &p) &&
                !get(none[i], 0, some.size(), some.data()) && !set(none[i], 0, some.size(), some.data());
        }
        std::printf("weight tiles: other tensors %s\n", others ? "refused: pass" : "accepted: FAIL");
        ok = ok && others;
        ggml_backend_buffer_free(other_buf);
        ggml_free(other);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return ok;
    }

    // Parts of a KV cache with streams, as llama.cpp saves and restores a
    // sequence: any cells of a stream through a view of it, and bytes that
    // don't start with a cell or go on into the next stream. The engine
    // writes whole rows of tiles (32 cells), and reads the first and the last
    // one before if the part covers them only partly
    bool test_cache_parts(ggml_backend_t tensix)
    {
        constexpr std::int64_t cells = 96, streams = 3, row = kv_width * std::int64_t(sizeof(ggml_fp16_t));
        ggml_init_params const ip = {8 * ggml_tensor_overhead(), nullptr, true};
        ggml_context* const ctx = ggml_init(ip);
        ggml_tensor* const cache = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kv_width, cells, streams);
        ggml_tensor* const second = ggml_view_2d(ctx, cache, kv_width, cells, cache->nb[1], cache->nb[2]);
        ggml_backend_buffer_t const buf = ggml_backend_alloc_ctx_tensors(ctx, tensix);
        std::mt19937 gen(5);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        // values that float16 and bfloat16 both hold exactly
        auto const random = [&](std::size_t bytes) {
            std::vector<ggml_fp16_t> v(bytes / sizeof(ggml_fp16_t));
            for (auto& x : v)
                x = ggml_fp32_to_fp16(layout::from_bf16(layout::to_bf16(normal(gen))));
            return v;
        };
        std::vector<ggml_fp16_t> expected = random(ggml_nbytes(cache));
        ggml_backend_tensor_set(cache, expected.data(), 0, ggml_nbytes(cache));
        auto const bytes_of = [&](std::size_t at) { return reinterpret_cast<std::uint8_t*>(expected.data()) + at; };
        struct part
        {
            ggml_tensor* tensor;
            std::int64_t at, size;    // in bytes
        };
        part const parts[] = {{second, 0, cells * row}, {second, 5 * row, 2 * row}, {second, 0, 7 * row},
            {second, 32 * row, 32 * row}, {second, 5 * row, 32 * row},
            {second, 30 * row, 40 * row}, {second, 0, 70 * row}, {second, 20 * row, 44 * row},
            {cache, 90 * row, 110 * row}, {cache, 40 * row + 6, 3 * row}};
        bool ok = true;
        for (auto const& p : parts)
        {
            std::size_t const in_cache = p.at + (p.tensor == second ? cache->nb[2] : 0);
            std::vector<std::uint8_t> got(p.size);
            ggml_backend_tensor_get(p.tensor, got.data(), p.at, p.size);
            bool const read = std::memcmp(got.data(), bytes_of(in_cache), p.size) == 0;
            // write other values there: they have to arrive, and nothing else
            // may change
            auto const values = random(p.size);
            ggml_backend_tensor_set(p.tensor, values.data(), p.at, p.size);
            std::memcpy(bytes_of(in_cache), values.data(), p.size);
            std::vector<ggml_fp16_t> all(expected.size());
            ggml_backend_tensor_get(cache, all.data(), 0, ggml_nbytes(cache));
            bool const written = all == expected;
            std::printf("cache parts: %lld bytes from %zu on: read %s, written %s\n", (long long) p.size, in_cache,
                read ? "pass" : "FAIL", written ? "pass" : "FAIL");
            ok = ok && read && written;
        }
        ok = test_cache_tiles(tensix, cache, expected) && ok;
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return ok;
    }

    // The tokens of a batch, one step each, every step with the cache the one
    // before left: what the batch has to give, whatever the CPU's results are
    layer_outputs run_layer_one_by_one(ggml_backend_t backend, std::vector<weight> const& w, layer_params const& p,
        layer_inputs const& in)
    {
        std::size_t const width = in.x.size() / in.tokens;
        layer_outputs all;
        all.results.resize(std::size(layer_results));
        layer_inputs one = in;
        one.tokens = one.streams = 1;
        for (int t = 0; t != in.tokens; ++t)
        {
            one.length = in.cell_of(t) + 1;
            one.first_stream = in.first_stream + t / in.per_stream();
            one.first_into = t == 0 ? in.first_into : -1;
            one.x.assign(in.x.begin() + t * width, in.x.begin() + (t + 1) * width);
            layer_outputs step = run_layer(backend, w, p, one, false);
            for (std::size_t i = 0; i != all.results.size(); ++i)
                all.results[i].insert(all.results[i].end(), step.results[i].begin(), step.results[i].end());
            one.k_cache = std::move(step.k_cache);
            one.v_cache = std::move(step.v_cache);
            all.seconds += step.seconds;
        }
        all.k_cache = std::move(one.k_cache);
        all.v_cache = std::move(one.v_cache);
        return all;
    }

    // How many operations the engine has run on the host since this was set to
    // zero, from its log. The results would be right all the same.
    int on_the_host = 0;
    // How many bytes it has read back for its own use, also since then
    long long engine_read = 0;
    // How many command lists it has replayed, of one or of many operations
    std::size_t replays = 0, whole_layers = 0;
    bool show_times = false;    // the user has asked for the engine's lines

    void count_on_the_host(ggml_log_level level, char const* text, void*)
    {
        if (std::strncmp(text, "ggml-tensix: ", 13) == 0 && std::strstr(text, " on the host (") != nullptr)
            ++on_the_host;
        long long bytes = 0;
        if (std::sscanf(text, "ggml-tensix: engine read %lld bytes", &bytes) == 1)
            engine_read += bytes;
        std::size_t sequences = 0, singles = 0;
        if (std::sscanf(text, "ggml-tensix: engine replayed %zu sequences and %zu single", &sequences, &singles) == 2)
        {
            replays += sequences + singles;
            whole_layers += sequences;
        }
        if (level != GGML_LOG_LEVEL_DEBUG || show_times)
            std::fputs(text, stderr);
    }

    // llama.cpp's greedy sampler on logits as it puts it into the graph: PAD
    // by a row, and ARGMAX of one of the rows. The first of equal values, as
    // the sampler takes it on the CPU (ggml's ARGMAX there takes the last)
    // required: a bundle without these operations is an error
    bool test_greedy(ggml_backend_t tensix, bool required)
    {
        constexpr std::int64_t n_vocab = 151936;    // as recorded, Qwen3's
        bool ok = true;
        std::mt19937 gen(4);
        std::normal_distribution<float> normal(0.0f, 3.0f);
        // the tokens with logits, and the row sampled: from 16 on, a row is in
        // the lower half of its tiles
        for (auto const& [rows, row] : {std::pair{3, 0}, std::pair{3, 2}, std::pair{20, 18}, std::pair{1, 0}})
        {
            ggml_init_params const ip = {16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true};
            ggml_context* const ctx = ggml_init(ip);
            // the first rows of a tile full of values, as if an earlier batch
            // had left the others: PAD has to clear them
            ggml_tensor* const tile = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_vocab, layout::tile);
            ggml_tensor* const logits = ggml_view_2d(ctx, tile, n_vocab, rows, tile->nb[1], 0);
            ggml_tensor* const padded = ggml_pad(ctx, logits, 0, 1, 0, 0);
            ggml_tensor* const one = ggml_view_1d(ctx, padded, n_vocab, row * padded->nb[1]);
            ggml_tensor* const token = ggml_argmax(ctx, ggml_reshape_1d(ctx, one, n_vocab));
            if (!ggml_backend_supports_op(tensix, padded) || !ggml_backend_supports_op(tensix, token))
            {
                std::printf("greedy sampler: not in this bundle%s\n", required ? ": FAIL" : "");
                ggml_free(ctx);
                return ok && !required;
            }
            // the logits of more tokens than a tile has rows are on the CPU:
            // rounded for the backend, they might give another token
            ggml_context* const other = ggml_init(ip);
            ggml_tensor* const many = ggml_new_tensor_2d(other, GGML_TYPE_F32, n_vocab, layout::tile + 1);
            bool const declined =
                !ggml_backend_supports_op(tensix, ggml_argmax(other, ggml_view_1d(other, many, n_vocab, 0)));
            ggml_free(other);
            ggml_cgraph* const graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, token);
            ggml_backend_buffer_t const buf = ggml_backend_alloc_ctx_tensors(ctx, tensix);
            std::vector<float> values(n_vocab * layout::tile), out(n_vocab * (rows + 1)), sampled(n_vocab);
            for (auto& v : values)
                v = normal(gen);
            // two equal largest ones in the sampled row, in different tiles
            std::int64_t const first = 1234, second = 120001;
            values[row * n_vocab + first] = values[row * n_vocab + second] = 50.0f;
            ggml_backend_tensor_set(tile, values.data(), 0, ggml_nbytes(tile));
            bool const ran = ggml_backend_graph_compute(tensix, graph) == GGML_STATUS_SUCCESS;
            std::int32_t got = -1;
            std::size_t different = 0;
            if (ran)
            {
                ggml_backend_tensor_get(token, &got, 0, sizeof(got));
                ggml_backend_tensor_get(padded, out.data(), 0, ggml_nbytes(padded));
                ggml_backend_tensor_get(one, sampled.data(), 0, ggml_nbytes(one));    // reads this row only
                for (std::size_t i = 0; i != out.size(); ++i)
                    different += out[i] !=
                        (i < std::size_t(n_vocab * rows) ? layout::from_bf16(layout::to_bf16(values[i])) : 0.0f);
            }
            bool const pass = ran && got == first && different == 0 && declined &&
                std::equal(sampled.begin(), sampled.end(), out.begin() + row * n_vocab);
            ok = ok && pass;
            std::printf("greedy sampler: row %d of %d: token %d (expected %d), %zu padded values differ: %s\n", row,
                rows, int(got), int(first), different, pass ? "pass" : "FAIL");
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
        return ok;
    }

    // The tokens of several rows in one graph, as with several sequences in a
    // step, or several outputs of one: an ARGMAX for each, on the padded logits.
    // The engine finds them together, and reads no row of logits.
    // required: as for test_greedy
    bool test_greedy_rows(ggml_backend_t tensix, bool required)
    {
        constexpr std::int64_t n_vocab = 151936;
        bool ok = true;
        std::mt19937 gen(6);
        std::normal_distribution<float> normal(0.0f, 3.0f);
        std::vector<int> all(31);    // and PAD's row: a tile
        std::iota(all.begin(), all.end(), 0);
        struct batch
        {
            int rows;
            std::vector<int> asked;
        };
        // two; not in order and with a gap; as many as eight; one that isn't
        // the first; a gap and more than eight; as many as fit
        for (auto const& [rows, asked] : {batch{2, {0, 1}}, batch{7, {5, 0, 2}}, batch{8, {0, 1, 2, 3, 4, 5, 6, 7}},
                 batch{3, {2}}, batch{12, {0, 11}}, batch{31, all}})
        {
            ggml_init_params const ip = {
                (12 + 4 * asked.size()) * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true};
            ggml_context* const ctx = ggml_init(ip);
            ggml_tensor* const logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_vocab, rows);
            ggml_tensor* const padded = ggml_pad(ctx, logits, 0, 1, 0, 0);
            std::vector<ggml_tensor*> tokens;
            ggml_cgraph* const graph = ggml_new_graph(ctx);
            bool supported = ggml_backend_supports_op(tensix, padded);
            // An ARGMAX that isn't computed, as of a sequence without a token
            // in this step: one before the others must not pass for the first
            // of them, and one after them must not add its row
            auto const not_computed = [&](int row) {
                ggml_tensor* const token = ggml_argmax(ctx, ggml_view_1d(ctx, padded, n_vocab, row * padded->nb[1]));
                ggml_build_forward_expand(graph, token);
                token->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
            };
            not_computed(0);
            // nor must one of no rows, which the backend leaves out
            ggml_build_forward_expand(
                graph, ggml_argmax(ctx, ggml_view_2d(ctx, padded, n_vocab, 0, padded->nb[1], 0)));
            // then the token of a part of a row, which is read, and must not
            // pass for the first of the others either
            constexpr std::int64_t part = 1000;
            ggml_tensor* const of_a_part = ggml_argmax(ctx, ggml_view_1d(ctx, padded, part, 0));
            supported = supported && ggml_backend_supports_op(tensix, of_a_part);
            ggml_build_forward_expand(graph, of_a_part);
            for (int row : asked)
            {
                ggml_tensor* const one = ggml_view_1d(ctx, padded, n_vocab, row * padded->nb[1]);
                tokens.push_back(ggml_argmax(ctx, ggml_reshape_1d(ctx, one, n_vocab)));
                supported = supported && ggml_backend_supports_op(tensix, tokens.back());
                ggml_build_forward_expand(graph, tokens.back());
            }
            not_computed(rows);    // the row that PAD adds
            if (!supported)
            {
                std::printf("tokens of several rows: not in this bundle%s\n", required ? ": FAIL" : "");
                ggml_free(ctx);
                return ok && !required;
            }
            ggml_backend_buffer_t const buf = ggml_backend_alloc_ctx_tensors(ctx, tensix);
            std::size_t wrong = 0;
            long long read = 0;
            // twice with other values: the second graph must not get the
            // tokens of the first
            for (int run = 0; run != 2; ++run)
            {
                std::vector<float> values(n_vocab * rows);
                for (auto& v : values)
                    v = normal(gen);
                std::vector<std::int32_t> expected(rows);
                for (int row = 0; row != rows; ++row)
                {
                    // two equal largest ones, another pair in each row, in
                    // the same tile in every other one
                    expected[row] = 1024 + 4704 * row + run;
                    values[row * n_vocab + expected[row]] = 50.0f;
                    values[row * n_vocab + (row % 2 == 0 ? n_vocab - 1 - row : expected[row] + 20)] = 50.0f;
                }
                // the largest of the part, less than those of the row
                std::int32_t const expected_of_a_part = 100 + run;
                values[expected_of_a_part] = 40.0f;
                ggml_backend_tensor_set(logits, values.data(), 0, ggml_nbytes(logits));
                engine_read = 0;
                if (ggml_backend_graph_compute(tensix, graph) != GGML_STATUS_SUCCESS)
                    throw std::runtime_error("the graph with several tokens failed");
                read += engine_read;
                std::int32_t got_of_a_part = -1;
                ggml_backend_tensor_get(of_a_part, &got_of_a_part, 0, sizeof(got_of_a_part));
                wrong += got_of_a_part != expected_of_a_part;
                for (std::size_t i = 0; i != asked.size(); ++i)
                {
                    std::int32_t got = -1;
                    ggml_backend_tensor_get(tokens[i], &got, 0, sizeof(got));
                    wrong += got != expected[asked[i]];
                }
            }
            // an index for each row up to the last, in each run, and the part
            read -= 2 * part * std::int64_t(sizeof(float));
            bool const together =
                read == 2 * (*std::max_element(asked.begin(), asked.end()) + 1) * int(sizeof(std::int32_t));
            bool const pass = wrong == 0 && (together || !required);
            ok = ok && pass;
            std::printf("tokens of several rows: %zu of %d rows, twice: %zu wrong, %lld bytes read (%s): %s\n",
                asked.size(), rows, wrong, read, together ? "picked together" : "logits read", pass ? "pass" : "FAIL");
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
        return ok;
    }

    // A sampler may change the logits of its row between two tokens: the second
    // is that of the new ones. SET_ROWS replaces a row, on the host.
    bool test_greedy_changed(ggml_backend_t tensix, bool required)
    {
        constexpr std::int64_t n_vocab = 151936;
        ggml_init_params const ip = {16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true};
        ggml_context* const ctx = ggml_init(ip);
        ggml_tensor* const logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_vocab, 2);
        ggml_tensor* const row = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_vocab, 1);
        ggml_tensor* const index = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_tensor* const padded = ggml_pad(ctx, logits, 0, 1, 0, 0);
        auto const token = [&](ggml_tensor* t, int i) {
            return ggml_argmax(ctx, ggml_view_1d(ctx, t, n_vocab, i * t->nb[1]));
        };
        ggml_tensor* const first = token(padded, 0);
        ggml_tensor* const before = token(padded, 1);
        ggml_tensor* const changed = ggml_set_rows(ctx, padded, row, index);
        ggml_tensor* const after = token(changed, 1);
        ggml_cgraph* const graph = ggml_new_graph(ctx);
        for (auto* t : {first, before, changed, after})
            ggml_build_forward_expand(graph, t);
        for (int i = 0; i != ggml_graph_n_nodes(graph); ++i)
        {
            ggml_tensor* const node = ggml_graph_node(graph, i);
            if (node->op != GGML_OP_VIEW && !ggml_backend_supports_op(tensix, node))
            {
                std::printf("a token after its logits changed: not in this bundle%s\n", required ? ": FAIL" : "");
                ggml_free(ctx);
                return !required;
            }
        }
        ggml_backend_buffer_t const buf = ggml_backend_alloc_ctx_tensors(ctx, tensix);
        std::vector<float> values(2 * n_vocab, 0.0f), new_row(n_vocab, 0.0f);
        values[7] = values[n_vocab + 70000] = new_row[90000] = 1.0f;
        std::int32_t const one = 1;
        ggml_backend_tensor_set(logits, values.data(), 0, ggml_nbytes(logits));
        ggml_backend_tensor_set(row, new_row.data(), 0, ggml_nbytes(row));
        ggml_backend_tensor_set(index, &one, 0, sizeof(one));
        if (ggml_backend_graph_compute(tensix, graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("the graph with changed logits failed");
        std::int32_t got[3] = {-1, -1, -1};
        ggml_tensor* const tokens[3] = {first, before, after};
        for (int i = 0; i != 3; ++i)
            ggml_backend_tensor_get(tokens[i], &got[i], 0, sizeof(got[i]));
        bool const pass = got[0] == 7 && got[1] == 70000 && got[2] == 90000;
        std::printf("a token after its logits changed: %d, %d, then %d (expected 7, 70000, 90000): %s\n", int(got[0]),
            int(got[1]), int(got[2]), pass ? "pass" : "FAIL");
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return pass;
    }

    bool test_layer(std::string const& file, std::vector<int> const& layers, std::vector<int> const& lengths,
        std::vector<int> const& row_counts, bool one_by_one, bool greedy)
    {
        // the cells after the step, the tokens in it, a cell they don't see,
        // the streams, and the first token's cell (layer_inputs)
        struct step
        {
            int length, tokens, hidden;
            int cache_streams = 1, streams = 1, first_stream = 0;
            int first_into = -1;
        };
        std::vector<step> steps;
        // a batch that fits into no length would not be tested at all
        for (int tokens : row_counts)
        {
            if (std::none_of(lengths.begin(), lengths.end(), [&](int length) { return tokens <= length; }))
                throw std::runtime_error("no length has room for " + std::to_string(tokens) + " rows");
        }
        for (int length : lengths)
        {
            if (length < 1 || length > kv_size)
                throw std::runtime_error("lengths from 1 to " + std::to_string(kv_size));
            for (int tokens : row_counts)
            {
                if (tokens < 1 || tokens > 32)
                    throw std::runtime_error("1 to 32 rows");
                if (tokens <= length)
                    steps.push_back({length, tokens, -1});
            }
        }
        // a mask as with a second sequence in the same stream, which the recorded
        // attention can't take: that runs on the CPU, inside the backend
        steps.push_back({33, 7, 5});
        steps.push_back({33, 1, 5});
        // sequences in streams of their own: one that isn't in the first
        // stream, with one token and with several, several in one step, as many
        // tokens as a step can have, and several with a hidden cell, on the CPU
        // again
        steps.push_back({33, 1, -1, 3, 1, 2});
        steps.push_back({33, 7, -1, 3, 1, 2});
        steps.push_back({35, 6, -1, 4, 3, 1});
        steps.push_back({45, 32, -1, 4, 4, 0});
        steps.push_back({35, 6, 5, 4, 3, 1});
        // tokens whose cells don't follow each other: the cache is written in
        // other parts than attention reads
        steps.push_back({22, 3, -1, 1, 1, 0, 5});
        // attention reads the cache in chunks of 128 cells: the first tokens
        // need one of them, the others two
        steps.push_back({130, 5, -1});
        // as many parts as a step can have, more than are computed at a time
        steps.push_back({40, 32, -1, 32, 32, 0});

        ggml_context* meta = nullptr;
        gguf_init_params const gip = {true, &meta};
        gguf_context* const g = gguf_init_from_file(file.c_str(), gip);
        if (g == nullptr)
            throw std::runtime_error("can't read " + file);
        layer_params const p = read_layer_params(g);
        int const n_layer = int(gguf_get_val_u32(g, gguf_find_key(g, "qwen3.block_count")));

        show_times = std::getenv("GGML_TENSIX_TIMES") != nullptr;
        setenv("GGML_TENSIX_TIMES", "1", 1);    // the engine logs what it does
        ggml_log_set(count_on_the_host, nullptr);
        ggml_backend_t const tensix = ggml_backend_tensix_init();
        ggml_backend_t const cpu = cpu_backend();
        if (tensix == nullptr || cpu == nullptr)
            throw std::runtime_error("no Tensix or CPU backend");
        std::printf("Tensix device: %s\n", ggml_backend_dev_description(ggml_backend_get_device(tensix)));
        std::printf("eps %g, rope base %g, %d layers\n", double(p.eps), double(p.freq_base), n_layer);

        char const* const names[] = {"attn_norm", "attn_q", "attn_k", "attn_v", "attn_output", "attn_q_norm",
            "attn_k_norm", "ffn_norm", "ffn_gate", "ffn_up", "ffn_down"};
        bool ok = test_note(ggml_backend_get_device(tensix));
        std::mt19937 gen(2);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        // the cache holds bfloat16 values on the card: a history that
        // float16 and bfloat16 both hold exactly is the same on both
        auto const history = [&] {
            return ggml_fp32_to_fp16(layout::from_bf16(layout::to_bf16(normal(gen))));
        };
        for (int layer : layers)
        {
            std::vector<weight> weights;
            for (char const* name : names)
                weights.push_back(read_weight(g, meta, file, "blk." + std::to_string(layer) + "." + name + ".weight"));
            for (auto const& [length, tokens, hidden, cache_streams, streams, first_stream, first_into] : steps)
            {
                layer_inputs in;
                in.length = length;
                in.tokens = tokens;
                in.hidden = hidden;
                in.cache_streams = cache_streams;
                in.streams = streams;
                in.first_stream = first_stream;
                in.first_into = first_into;
                if (cache_streams > 1)
                    in.n_kv = 256;    // as llama.cpp rounds up a short sequence
                in.x.resize(weights[0].k * tokens);
                for (auto& v : in.x)
                    v = normal(gen);
                in.k_cache.assign(kv_width * kv_size * cache_streams, ggml_fp32_to_fp16(0.0f));
                in.v_cache = in.k_cache;
                for (int stream = 0; stream != cache_streams; ++stream)
                {
                    // streams without tokens in this step have cells, too
                    int const s = stream - first_stream;
                    int const earlier = s >= 0 && s < streams ? in.length_of(s) - in.per_stream() : length;
                    std::int64_t const at = stream * kv_size * kv_width;
                    for (std::int64_t i = at; i != at + earlier * kv_width; ++i)
                    {
                        in.k_cache[i] = history();
                        in.v_cache[i] = history();
                    }
                }
                // the last layer's GET_ROWS, which the backend takes for one
                // token only
                bool const last = layer == n_layer - 1 && tokens == 1;
                layer_outputs const ref = run_layer(cpu, weights, p, in, last);
                on_the_host = 0;
                replays = whole_layers = 0;
                layer_outputs const out = run_layer(tensix, weights, p, in, last);
                std::size_t const lists = replays, whole = whole_layers;
                // only attention with a hidden cell, and always that one
                bool const placed = on_the_host == (hidden < 0 ? 0 : 1);
                ok = ok && placed;
                std::printf("\n== layer %d, %d tokens, %d cells%s", layer, tokens, length,
                    hidden < 0 ? "" : ", one of them hidden");
                if (cache_streams > 1)
                    std::printf(", %d of %d streams from %d on", streams, cache_streams, first_stream);
                if (first_into >= 0)
                    std::printf(", the first token in cell %d", first_into);
                std::printf(": %d operations in one graph on the Tensix backend, %.1f s (CPU %.3f s)\n", out.nodes,
                    out.seconds, ref.seconds);
                std::printf("  %d of them on the host: %s\n", on_the_host, placed ? "pass" : "FAIL");
                // attention on the host and the output row aren't in a list
                if (has_lists_for_any_step() && hidden < 0 && !last)
                {
                    bool const pass = whole == 1 && lists == 1;
                    std::printf("  %zu command lists replayed, %zu of them of a whole layer: %s\n", lists, whole,
                        pass ? "pass" : "FAIL");
                    ok = ok && pass;
                }
                for (std::size_t i = 0; i != std::size(layer_results); ++i)
                {
                    // of the whole step, and of the token with the largest
                    error const e = error_of(out.results[i], ref.results[i]);
                    error worst{0, 0};
                    std::size_t const n = ref.results[i].size() / tokens;
                    for (int t = 0; t != tokens; ++t)
                    {
                        auto const token = [&](std::vector<float> const& v) {
                            return std::vector<float>(v.begin() + t * n, v.begin() + (t + 1) * n);
                        };
                        error const one = error_of(token(out.results[i]), token(ref.results[i]));
                        if (std::isnan(one.norm) || one.norm > worst.norm)
                            worst = one;
                    }
                    // a single token's error varies more: seen up to 1.9
                    // times the tolerance (attn in layer 0), the same with
                    // the token in a step of its own (Kcur in layer 0: 5.03 %)
                    double const of_token = 2 * layer_results[i].tolerance;
                    double const of_step = tokens == 1 ? of_token : layer_results[i].tolerance;
                    bool const pass = e.norm <= of_step && worst.norm <= of_token;
                    ok = ok && pass;
                    std::printf("  %-10s %s (tolerance %.2f %%), worst token %s: %s\n", layer_results[i].name,
                        str(e).c_str(), 100 * of_step, str(worst).c_str(), pass ? "pass" : "FAIL");
                }
                // The batch against its tokens one by one: the same bits,
                // except from attention on if the bundle has a recording for
                // 32 tokens that start at a multiple of 32, but not the one
                // for any tokens, which a single one also takes
                bool const tile_row =
                    tokens == int(layout::tile) && in.cell_of(0) % int(layout::tile) == 0;
                bool const block = streams == 1 && tile_row && bundle_has("FLASH_ATTN_EXT_BLOCK") &&
                    !bundle_has("FLASH_ATTN_EXT_PARTS");
                if (one_by_one && tokens > 1 && hidden < 0)
                {
                    replays = 0;
                    layer_outputs const single = run_layer_one_by_one(tensix, weights, p, in);
                    // With recordings for any tokens, a step takes as many
                    // command lists as one of its tokens. If one was replayed
                    // token by token, the results would be right as well.
                    if (bundle_has("SET_ROWS_PARTS") && bundle_has("FLASH_ATTN_EXT_PARTS"))
                    {
                        bool const once = lists != 0 && replays == lists * std::size_t(tokens);
                        std::printf("  %zu command lists replayed, one by one %zu: %s\n", lists, replays,
                            once ? "pass" : "FAIL");
                        ok = ok && once;
                    }
                    for (std::size_t i = 0; i != std::size(layer_results); ++i)
                    {
                        std::size_t different = 0;
                        for (std::size_t j = 0; j != single.results[i].size(); ++j)
                            different += out.results[i][j] != single.results[i][j];
                        error const e = error_of(out.results[i], single.results[i]);
                        bool const attended = i >= first_attended;
                        bool const pass =
                            different == 0 || (block && attended && e.norm <= layer_results[i].tolerance);
                        std::printf("  %-10s one by one: %zu of %zu values differ, %s: %s\n", layer_results[i].name,
                            different, single.results[i].size(), str(e).c_str(), pass ? "pass" : "FAIL");
                        ok = ok && pass;
                    }
                    // Values, not bits, with older bundles: their recording for
                    // a single row writes -0 as 0, the others copy it
                    bool const bits = bundle_has("SET_ROWS_PARTS");
                    std::size_t differing = 0;
                    for (auto const& [name, a, b] : {std::tuple{"K", &out.k_cache, &single.k_cache},
                             std::tuple{"V", &out.v_cache, &single.v_cache}})
                    {
                        for (std::size_t i = 0; i != a->size(); ++i)
                        {
                            bool const equal = bits ? (*a)[i] == (*b)[i] :
                                                      ggml_fp16_to_fp32((*a)[i]) == ggml_fp16_to_fp32((*b)[i]);
                            if (!equal && ++differing <= 5)
                                std::printf("  cache %s, cell %zu, value %zu: 0x%04x, one by one 0x%04x\n", name,
                                    i / std::size_t(kv_width), i % std::size_t(kv_width), unsigned((*a)[i]),
                                    unsigned((*b)[i]));
                        }
                    }
                    bool const same = differing == 0;
                    std::printf("  caches     one by one: %zu values differ: %s\n", differing, same ? "pass" : "FAIL");
                    ok = ok && same;
                }
                // the tokens' cells against the CPU's, every other cell as written
                std::vector<char> written_now(in.k_cache.size(), 0);
                for (int t = 0; t != in.tokens; ++t)
                    std::fill_n(written_now.begin() + in.index_of(t) * kv_width, kv_width, char(1));
                auto const of_the_tokens = [&](std::vector<ggml_fp16_t> const& cache) {
                    std::vector<float> values;
                    for (int t = 0; t != in.tokens; ++t)
                    {
                        auto const row = to_float(cache, in.index_of(t) * kv_width, kv_width);
                        values.insert(values.end(), row.begin(), row.end());
                    }
                    return values;
                };
                for (auto [name, o, r, written] : {std::tuple{"K", &out.k_cache, &ref.k_cache, &in.k_cache},
                         std::tuple{"V", &out.v_cache, &ref.v_cache, &in.v_cache}})
                {
                    error const e = error_of(of_the_tokens(*o), of_the_tokens(*r));
                    std::size_t changed = 0;
                    for (std::size_t i = 0; i != o->size(); ++i)
                        changed += !written_now[i] && (*o)[i] != (*written)[i];
                    // K is Kcur; V is the product alone (10a), both stored in bfloat16
                    // As above, a single token's K may be further off
                    double const tolerance = *name != 'K' ? 0.0145 : tokens == 1 ? 0.09 : 0.045;
                    bool const pass = e.norm <= tolerance && changed == 0;
                    ok = ok && pass;
                    std::printf("  cache %s: the tokens' cells %s, %zu other values changed: %s\n", name,
                        str(e).c_str(), changed, pass ? "pass" : "FAIL");
                }
            }
        }
        ok = test_views(tensix) && ok;
        ok = test_cache_parts(tensix) && ok;
        ok = test_weight_tiles(tensix) && ok;
        ok = test_greedy(tensix, greedy) && ok;
        ok = test_greedy_rows(tensix, greedy) && ok;
        ok = test_greedy_changed(tensix, greedy) && ok;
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
        llama_pos pos = 0;    // the next token's position
        std::vector<llama_sampler*> samplers;    // in the graph, one for each sequence, if any

        model_run() = default;
        model_run(model_run const&) = delete;
        model_run& operator=(model_run const&) = delete;
        ~model_run()
        {
            llama_batch_ext_free(batch);
            llama_free(ctx);
            for (llama_sampler* const s : samplers)    // after the context that uses them
                llama_sampler_free(s);
            llama_model_free(model);
        }
    };

    // The last sampler of a chain in the graph if only the token is wanted.
    // llama.cpp copies what the samplers leave to the host, also the logits
    // that nothing has changed (for llama_get_sampled_logits_ith()): this one
    // leaves nothing but the token.
    llama_sampler* only_the_token()
    {
        static llama_sampler_i iface = [] {
            llama_sampler_i i = {};
            i.name = [](llama_sampler const*) { return "only-the-token"; };
            i.apply = [](llama_sampler*, llama_token_data_array*) {};
            i.backend_init = [](llama_sampler*, ggml_backend_buffer_type_t, std::uint32_t) { return true; };
            i.backend_apply = [](llama_sampler*, ggml_context*, ggml_cgraph*, llama_sampler_data* data) {
                data->logits = data->probs = data->candidates = nullptr;
            };
            return i;
        }();
        return llama_sampler_init(&iface, nullptr);
    }

    // The tokens of one step: the recordings take up to 32 rows. Longer
    // prompts take several steps
    constexpr std::size_t max_batch = 32;

    // The recorded attention's cells
    constexpr std::size_t max_context = 4096;

    // The cells for a prompt and the tokens after it, not known exactly
    // before the model is there: a token has at least one byte
    std::uint32_t context_size(std::string const& prompt, int n_tokens)
    {
        std::size_t const cells = (prompt.size() + 8 + std::size_t(n_tokens) + 255) / 256 * 256;
        return std::uint32_t(std::clamp(cells, std::size_t(512), max_context));
    }

    // greedy: with llama.cpp's greedy sampler in the graph. context: the cells
    // of each sequence, which has a stream of the cache of its own. outputs: of
    // how many tokens of a sequence the sampler picks the next one in a step
    void open(model_run& m, std::string const& file, bool tensix, int layers_on_device, std::uint32_t context,
        bool greedy = false, int sequences = 1, int outputs = 1)
    {
        llama_model_params mp = llama_model_default_params();
        static ggml_backend_dev_t tensix_devices[2] = {ggml_backend_dev_by_name("Tensix"), nullptr};
        static ggml_backend_dev_t no_devices[1] = {nullptr};
        mp.devices = tensix ? tensix_devices : no_devices;
        mp.n_gpu_layers = tensix ? layers_on_device : 0;
        mp.load_mode = LLAMA_LOAD_MODE_NONE;
        m.model = llama_model_load_from_file(file.c_str(), mp);
        if (m.model == nullptr)
            throw std::runtime_error("can't load " + file);
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = context * std::uint32_t(sequences);
        cp.n_seq_max = std::uint32_t(sequences);
        cp.kv_unified = false;
        cp.ubatch_aligned = true;    // blocks of the cache in one replay
        cp.n_batch = max_batch;
        cp.n_ubatch = max_batch;
        // the KV cache on the backend, in sdpa_decode's tiles; decode
        // attention there too (flash attention, as tt-llama.cpp's), and on
        // the CPU for the reference
        cp.offload_kqv = true;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        // not more than there are cores: ggml's threads wait for each other
        // in busy loops, which is slow if they have to share cores
        cp.n_threads = cp.n_threads_batch = std::int32_t(std::clamp(std::thread::hardware_concurrency(), 1u, 8u));
        // no more than the test asks for: with a sampler in the graph,
        // llama.cpp samples once for every output there may be
        if (greedy)
        {
            cp.n_outputs_max = std::uint32_t(sequences * outputs);
            cp.n_outputs_max_per_seq = std::uint32_t(outputs);
        }
        m.ctx = llama_init_from_model(m.model, cp);
        if (m.ctx == nullptr)
            throw std::runtime_error("can't make a context");
        for (int i = 0; greedy && i != sequences; ++i)
        {
            m.samplers.push_back(llama_sampler_chain_init(llama_sampler_chain_default_params()));
            llama_sampler_chain_add(m.samplers.back(), llama_sampler_init_greedy());
            llama_sampler_chain_add(m.samplers.back(), only_the_token());
            if (!llama_set_sampler(m.ctx, i, m.samplers.back()))
                throw std::runtime_error("llama.cpp doesn't take the sampler into the graph");
        }
        m.batch = llama_batch_ext_init(m.ctx);
    }

    // decodes tokens, returns the last position's logits; the time is that of
    // the whole step, with the batch made. With a sampler in the graph the
    // logits stay where they are: returns the one token it has taken. Without
    // output (a part of a prompt before the last one) returns nothing.
    std::vector<float> decode(model_run& m, std::vector<llama_token> const& tokens, double* seconds,
        bool output = true)
    {
        auto const t0 = std::chrono::steady_clock::now();
        llama_batch_ext_clear(m.batch);
        for (std::size_t i = 0; i != tokens.size(); ++i)
        {
            std::int32_t const idx = llama_batch_ext_add_token(m.batch, 0, tokens[i]);
            llama_pos const pos = m.pos++;
            if (idx < 0 || !llama_batch_ext_set_pos(m.batch, idx, &pos) ||
                !llama_batch_ext_set_output_logits(m.batch, idx, output && i + 1 == tokens.size()))
                throw std::runtime_error("can't make the batch");
        }
        if (llama_process(m.ctx, LLAMA_PROCESS_TYPE_DECODE, m.batch) != 0)
            throw std::runtime_error("llama_process failed");
        *seconds = seconds_since(t0);
        if (!output)
            return {};
        if (!m.samplers.empty())
        {
            llama_token const token = llama_get_sampled_token_ith(m.ctx, -1);
            if (token == LLAMA_TOKEN_NULL)
                throw std::runtime_error("no token was sampled in the graph");
            return {float(token)};
        }
        int const n = llama_vocab_n_tokens(llama_model_get_vocab(m.model));
        float const* const l = llama_get_logits_ith(m.ctx, -1);
        return {l, l + n};
    }

    // The parts of a prompt, a step each
    std::vector<std::vector<llama_token>> parts_of(std::vector<llama_token> const& prompt)
    {
        std::vector<std::vector<llama_token>> parts;
        for (std::size_t i = 0; i < prompt.size(); i += max_batch)
            parts.emplace_back(prompt.begin() + i, prompt.begin() + std::min(i + max_batch, prompt.size()));
        return parts;
    }

    // The k largest, always in the same order: of equal ones the first token
    // comes first, whatever k is. NaN counts as -infinity.
    std::vector<int> top(std::vector<float> const& logits, int k)
    {
        auto const value = [&](int i) {
            return std::isnan(logits[i]) ? -std::numeric_limits<float>::infinity() : logits[i];
        };
        std::vector<int> ids(logits.size());
        for (std::size_t i = 0; i != ids.size(); ++i)
            ids[i] = int(i);
        std::partial_sort(ids.begin(), ids.begin() + k, ids.end(),
            [&](int a, int b) { return value(a) != value(b) ? value(a) > value(b) : a < b; });
        ids.resize(k);
        return ids;
    }

    std::string piece(llama_model const* model, llama_token t)
    {
        char buf[128];
        int const n = llama_token_to_piece(llama_model_get_vocab(model), t, buf, sizeof(buf), 0, true);
        return n > 0 ? std::string(buf, n) : std::string();
    }

    // The scheduler's splits of the graphs computed, from its debug output
    // (GGML_SCHED_DEBUG=1, printed when a graph is assigned to backends;
    // LLAMA_GRAPH_REUSE_DISABLE=1 makes that happen at every step)
    struct split_counter
    {
        int splits = 0, on_tensix = 0;
        std::string backends;    // the splits' backends in order
    };
    split_counter splits;

    // Where the time of a step on the backend goes, from the backend's debug
    // output (GGML_TENSIX_TIMES=1). Each line comes when what it tells of has
    // ended, so the time of its arrival is that moment.
    struct step_times
    {
        struct sum
        {
            int n = 0;
            double ms = 0, bytes = 0;    // of the tensors: tiles take more
            double largest = 0;          // the bytes of one of them

            void add(double ms_, double bytes_ = 0)
            {
                ++n;
                ms += ms_;
                bytes += bytes_;
                largest = std::max(largest, bytes_);
            }
        };
        std::chrono::steady_clock::time_point begin, last_end;    // of the step, of the last graph
        double before = 0;                                        // ms from begin to the first graph
        int on_host = 0;                                          // operations that the engine ran on the CPU
        double looks = 0;    // of HPX's scheduling loop during the waits
        int sequences = 0, singles = 0;                           // replays of several operations, and of one
        sum graphs, waits, engine_reads, choices;                 // the last three are within the graphs
        sum reads, writes, after;                                 // copies outside the graphs, after: since the last

        static double ms(std::chrono::steady_clock::duration d)
        {
            return std::chrono::duration<double, std::milli>(d).count();
        }

        void add(char const* line)
        {
            auto const now = std::chrono::steady_clock::now();
            int nodes = 0, several = 0, single = 0;
            double t = 0, bytes = 0;
            if (std::sscanf(line, "ggml-tensix: graph of %d nodes in %lf", &nodes, &t) == 2)
            {
                if (graphs.n == 0)
                    before = ms(now - begin) - t;
                graphs.add(t);
                last_end = now;
                after = {};
            }
            else if (std::strstr(line, " on the host (") != nullptr)
                ++on_host;
            else if (std::sscanf(line, "ggml-tensix: engine replayed %d sequences and %d", &several, &single) == 2)
            {
                sequences += several;
                singles += single;
            }
            else if (std::sscanf(line, "ggml-tensix: engine waited %lf ms, %lf looks", &t, &bytes) == 2)
            {
                waits.add(t);
                looks += bytes;
            }
            else if (std::sscanf(line, "ggml-tensix: engine chose tokens in %lf", &t) == 1)
                choices.add(t);
            else if (std::sscanf(line, "ggml-tensix: engine read %lf bytes in %lf", &bytes, &t) == 2)
                engine_reads.add(t, bytes);
            else if (std::sscanf(line, "ggml-tensix: read %lf bytes in %lf", &bytes, &t) == 2)
            {
                reads.add(t, bytes);
                after.add(t, bytes);
            }
            else if (std::sscanf(line, "ggml-tensix: wrote %lf bytes in %lf", &bytes, &t) == 2)
            {
                writes.add(t, bytes);
                after.add(t, bytes);
            }
        }

        // The same in one line, for the parts of a prompt
        void print_line(double total) const
        {
            std::printf("%.1f ms: %.1f before the first graph, %.1f in %d graphs (waits for the card %.1f), %.1f "
                        "for the rest; %d tensors read %.1f (%.0f bytes)\n",
                total, before, graphs.ms, graphs.n, waits.ms, total - before - graphs.ms, reads.n, reads.ms,
                reads.bytes);
        }

        // total: of the whole step, which has just ended
        void print(double total) const
        {
            if (graphs.n == 0)
                return;
            double const until_end = ms(last_end - begin);
            // "before" has the building of the graph in it, which this test
            // does for each step with LLAMA_GRAPH_REUSE_DISABLE. The rest of the
            // graphs' time: preparing and writing the commands, waiting for
            // space in the queue, and operations that the engine runs on the
            // CPU.
            std::printf("times in ms: %.1f before the backend's first graph, %.1f in its %d graphs, %.1f between them, "
                        "%.1f after the last\n",
                before, graphs.ms, graphs.n, std::max(until_end - before - graphs.ms, 0.0), total - until_end);
            std::printf("  in the graphs: %d waits for the card %.1f (%.0f looks), %d values read %.1f, the rest %.1f; "
                        "%d operations on the CPU\n",
                waits.n, waits.ms, looks, engine_reads.n, engine_reads.ms,
                graphs.ms - waits.ms - engine_reads.ms, on_host);
            if (choices.n != 0)    // with GGML_TENSIX_TIME_ARGMAX=1
                std::printf("  %d ARGMAX apart from the rest %.3f\n", choices.n, choices.ms);
            std::printf("  outside of them: %d tensors read %.1f (%.0f bytes), %d written %.1f (%.0f bytes); of that "
                        "after the last graph %.1f\n",
                reads.n, reads.ms, reads.bytes, writes.n, writes.ms, writes.bytes, after.ms);
            std::printf("  replays: %d of whole sequences, %d of single operations\n", sequences, singles);
        }
    };
    step_times times;

    // The backend's own sums, which are there without the debug output
    ggml_backend_tensix_times backend_times(ggml_backend_dev_t device)
    {
        auto const get = reinterpret_cast<ggml_backend_tensix_get_times_t>(ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(device), "ggml_backend_tensix_get_times"));
        ggml_backend_tensix_times t = {};
        if (get == nullptr || !get(device, &t))
            throw std::runtime_error("the backend doesn't tell its times");
        return t;
    }

    // Do they agree with the output of a step? Only the times of single waits
    // and reads are in both. The output takes time as well, which is in the
    // backend's sums only for what goes on around it.
    bool sums_agree(ggml_backend_tensix_times const& before, ggml_backend_tensix_times const& after,
        step_times const& step)
    {
        auto const close_to = [](std::int64_t ns, double ms) {
            return std::abs(double(ns) / 1e6 - ms) <= 0.5 + 0.02 * ms;
        };
        bool const ok = after.graphs - before.graphs == step.graphs.n &&
            after.on_host - before.on_host == step.on_host &&
            after.copies - before.copies == step.reads.n + step.writes.n &&
            after.lists - before.lists == step.sequences && after.singles - before.singles == step.singles &&
            close_to(after.waiting_ns - before.waiting_ns, step.waits.ms) &&
            close_to(after.reading_ns - before.reading_ns, step.engine_reads.ms);
        std::printf("  the backend's sums: %.1f preparing, %.1f sending, %.1f waiting, %.1f reading, %.1f on the host, "
                    "%.1f copying: %s\n",
            double(after.preparing_ns - before.preparing_ns) / 1e6, double(after.sending_ns - before.sending_ns) / 1e6,
            double(after.waiting_ns - before.waiting_ns) / 1e6,
            double(after.reading_ns - before.reading_ns) / 1e6, double(after.on_host_ns - before.on_host_ns) / 1e6,
            double(after.copying_ns - before.copying_ns) / 1e6, ok ? "pass" : "FAIL");
        return ok;
    }

    void count_splits(ggml_log_level level, char const* text, void*)
    {
        // continuations belong to the message before them
        static ggml_log_level last = GGML_LOG_LEVEL_INFO;
        if (level != GGML_LOG_LEVEL_CONT)
            last = level;
        if (char const* const at = std::strstr(text, "## SPLIT #"))
        {
            ++splits.splits;
            // "## SPLIT #n: BACKEND # k inputs"
            if (char const* const colon = std::strchr(at, ':'))
            {
                std::string name(colon + 2);
                name = name.substr(0, name.find(' '));
                splits.on_tensix += name == "Tensix";
                splits.backends += (splits.backends.empty() ? "" : ", ") + name;
            }
        }
        if (level == GGML_LOG_LEVEL_DEBUG)
            times.add(text);
        if (last != GGML_LOG_LEVEL_DEBUG)
            std::fputs(text, stderr);
    }

    // What tells a model from others: its name, the type of its weights and
    // their size. All of that is known without loading the weights. Two
    // models that differ in nothing else, such as two trainings of the same
    // network under one name, look the same here. The test then compares
    // with the wrong logits, and passes if the tokens happen to be the same.
    std::string model_name(llama_model const* model)
    {
        std::string name;
        for (char const* key : {"general.name", "general.file_type"})
        {
            char value[128] = "";
            llama_model_meta_val_str(model, key, value, sizeof(value));
            name += value + std::string(", ");
        }
        return name + std::to_string(llama_model_size(model)) + " bytes";
    }

    // n_tokens: how many are decoded after the prompt. All of them need a cell,
    // which is checked here and not only when the cache is full
    std::vector<llama_token> tokenized(llama_model const* model, std::string const& prompt, int n_tokens)
    {
        std::vector<llama_token> tokens(prompt.size() + 8);
        int const n = llama_tokenize(llama_model_get_vocab(model), prompt.c_str(), std::int32_t(prompt.size()),
            tokens.data(), std::int32_t(tokens.size()), true, false);
        if (n <= 0)
            throw std::runtime_error("the prompt has no tokens, or can't be tokenized");
        if (std::size_t(n) + std::size_t(n_tokens) > max_context)
        {
            throw std::runtime_error("the prompt's " + std::to_string(n) + " tokens and " + std::to_string(n_tokens) +
                " more don't fit into the cache's " + std::to_string(max_context) + " cells");
        }
        tokens.resize(n);
        return tokens;
    }

    // What the CPU alone makes of a prompt: the logits of its last position
    // and of the tokens decoded greedily after it
    struct reference
    {
        struct step
        {
            double seconds = 0;
            std::vector<float> logits;
        };
        std::string model;                  // see model_name()
        std::vector<llama_token> prompt;
        std::vector<step> steps;            // the prompt, then each token
    };

    void refuse_nan(std::vector<float> const& logits, char const* where)
    {
        if (std::any_of(logits.begin(), logits.end(), [](float x) { return std::isnan(x); }))
            throw std::runtime_error(std::string("a logit is NaN in ") + where);
    }

    reference make_reference(std::string const& file, std::string const& prompt, int n_tokens)
    {
        model_run cpu;
        open(cpu, file, false, 0, context_size(prompt, n_tokens));
        reference ref{model_name(cpu.model), tokenized(cpu.model, prompt, n_tokens), {}};
        // in the same parts as on the backend, all of them in the first step
        std::vector<std::vector<llama_token>> const parts = parts_of(ref.prompt);
        double before = 0;    // of the parts before the last one
        for (std::size_t i = 0; i + 1 != parts.size(); ++i)
        {
            double t = 0;
            decode(cpu, parts[i], &t, false);
            before += t;
        }
        std::vector<llama_token> in = parts.back();
        for (int i = 0; i <= n_tokens; ++i)
        {
            reference::step s;
            s.logits = decode(cpu, in, &s.seconds);
            s.seconds += std::exchange(before, 0);
            refuse_nan(s.logits, "the CPU's results");
            in = {top(s.logits, 1)[0]};
            ref.steps.push_back(std::move(s));
        }
        return ref;
    }

    // The file: this line, then the reference's members in their order, each
    // string and vector after its length. For machines with the same byte
    // order.
    constexpr char reference_magic[] = "test-tensix-replay reference 1\n";

    template <typename T>
    void write(std::ostream& out, T const* data, std::size_t n)
    {
        std::uint64_t const size = n;
        out.write(reinterpret_cast<char const*>(&size), sizeof(size));
        out.write(reinterpret_cast<char const*>(data), std::streamsize(n * sizeof(T)));
    }

    // Container: std::string or std::vector. limit: more elements than that
    // are an error in the file
    template <typename Container>
    Container read(std::istream& in, std::uint64_t limit)
    {
        std::uint64_t size = 0;
        in.read(reinterpret_cast<char*>(&size), sizeof(size));
        if (!in || size > limit)
            throw std::runtime_error("the reference is damaged");
        Container c;
        c.resize(std::size_t(size));
        in.read(reinterpret_cast<char*>(c.data()), std::streamsize(size * sizeof(typename Container::value_type)));
        if (!in)
            throw std::runtime_error("the reference is too short");
        return c;
    }

    // out: open already, path is its name
    void write_reference(reference const& ref, std::ofstream& out, std::string const& path)
    {
        out << reference_magic;
        write(out, ref.model.data(), ref.model.size());
        write(out, ref.prompt.data(), ref.prompt.size());
        for (auto const& s : ref.steps)
        {
            write(out, &s.seconds, 1);
            write(out, s.logits.data(), s.logits.size());
        }
        out.close();
        if (!out)
            throw std::runtime_error("can't write " + path);
    }

    // max_steps: a file with more is refused before it fills the memory
    reference read_reference(std::string const& path, std::size_t max_steps)
    {
        std::ifstream in(path, std::ios::binary);
        if (!in)
            throw std::runtime_error("can't open " + path);
        std::string magic(sizeof(reference_magic) - 1, '\0');
        in.read(magic.data(), std::streamsize(magic.size()));
        if (!in || magic != reference_magic)
            throw std::runtime_error(path + " isn't a reference that --write-reference has written");
        reference ref;
        ref.model = read<std::string>(in, 1024);
        ref.prompt = read<std::vector<llama_token>>(in, max_context);
        while (in.peek() != std::ifstream::traits_type::eof())
        {
            if (ref.steps.size() == max_steps)
                throw std::runtime_error("the reference has more than the " + std::to_string(max_steps) +
                    " steps that the prompt and --tokens make");
            reference::step s;
            auto const seconds = read<std::vector<double>>(in, 1);
            s.seconds = seconds.empty() ? 0 : seconds[0];
            s.logits = read<std::vector<float>>(in, 1u << 20);
            refuse_nan(s.logits, "the reference");
            ref.steps.push_back(std::move(s));
        }
        return ref;
    }

    // Only the vocabulary, without a context, the weights or the backend
    void open_vocabulary(model_run& m, std::string const& file)
    {
        ggml_backend_dev_t no_devices[1] = {nullptr};
        llama_model_params mp = llama_model_default_params();
        mp.vocab_only = true;
        mp.devices = no_devices;
        mp.n_gpu_layers = 0;
        m.model = llama_model_load_from_file(file.c_str(), mp);
        if (m.model == nullptr)
            throw std::runtime_error("can't load the vocabulary of " + file);
    }

    // Throws if ref isn't of this model, prompt and number of tokens. Loads
    // only the vocabulary and doesn't use the backend, so that a mistake
    // shows before gigabytes are written to the card.
    void check_reference(reference const& ref, std::string const& file, std::string const& prompt, int n_tokens)
    {
        if (ref.steps.size() != std::size_t(n_tokens) + 1)
            throw std::runtime_error("the reference has " + std::to_string(ref.steps.size()) +
                " steps, the prompt and --tokens make " + std::to_string(n_tokens + 1));
        model_run vocabulary;
        open_vocabulary(vocabulary, file);
        if (ref.model != model_name(vocabulary.model))
            throw std::runtime_error("the reference is of another model: " + ref.model);
        if (ref.prompt != tokenized(vocabulary.model, prompt, n_tokens))
            throw std::runtime_error("the reference is of another prompt");
        std::size_t const n_vocab = std::size_t(llama_vocab_n_tokens(llama_model_get_vocab(vocabulary.model)));
        for (auto const& s : ref.steps)
        {
            if (s.logits.size() != n_vocab)
                throw std::runtime_error("the reference has another number of logits");
        }
    }

    // The device, once it is sure that there is one with an engine
    ggml_backend_dev_t tensix_device()
    {
        // Without the engine llama.cpp would put all weights into the CPU's
        // memory, which may be too small for them. Asking for the memory
        // makes the engine, the description says why there is none.
        ggml_backend_dev_t const dev = ggml_backend_dev_by_name("Tensix");
        if (dev == nullptr)
            throw std::runtime_error("there is no Tensix device");
        std::size_t free = 0, total = 0;
        ggml_backend_dev_memory(dev, &free, &total);
        if (total == 0)
            throw std::runtime_error(ggml_backend_dev_description(dev));
        std::printf("device: %s\n", ggml_backend_dev_description(dev));
        return dev;
    }

    // ref: from make_reference() or a file. cpu: whose times it has
    bool compare_model(reference const& ref, std::string const& file, std::string const& prompt, int n_tokens,
        int layers_on_device, char const* cpu, bool greedy)
    {
        ggml_backend_dev_t const dev = tensix_device();
        std::size_t free = 0, total = 0;
        // before the weights, as a loader does that asks what is there already
        bool const note = test_note(dev);

        model_run tensix;
        auto const t_load = std::chrono::steady_clock::now();
        open(tensix, file, true, layers_on_device, context_size(prompt, n_tokens), greedy);
        std::printf("loaded the model onto the Tensix backend in %.1f s\n", seconds_since(t_load));
        // the weights must really be in the card's memory, not on the CPU
        ggml_backend_dev_memory(dev, &free, &total);
        std::printf("Tensix memory in use: %.2f GiB of %.2f GiB\n", double(total - free) / double(1ull << 30),
            double(total) / double(1ull << 30));
        // of the parts asked for: all layers, and the output layer as one more.
        // An eighth, as a file with floats is up to four times as large as the
        // tiles, and the embeddings stay on the CPU
        int const most = llama_model_n_layer(tensix.model) + 1;
        int const asked = layers_on_device < 0 ? most : std::min(layers_on_device, most);
        if (total - free < std::filesystem::file_size(file) / 8 * asked / most)
            throw std::runtime_error("the model's weights aren't on the Tensix backend");

        std::printf("prompt \"%s\": %d tokens\n", prompt.c_str(), int(ref.prompt.size()));

        // the parts of the prompt before the last one, which has no results
        // to compare: a line with the times for each
        std::vector<std::vector<llama_token>> const parts = parts_of(ref.prompt);
        double t_parts = 0;
        bool read_back = false;
        for (std::size_t i = 0; i + 1 != parts.size(); ++i)
        {
            double t = 0;
            splits = {};
            times = {};
            times.begin = std::chrono::steady_clock::now();
            decode(tensix, parts[i], &t, false);
            t_parts += t;
            std::printf("part %d, up to cell %d: %d splits, ", int(i + 1), int((i + 1) * max_batch), splits.splits);
            times.print_line(t * 1000);
            // Nothing is asked for, so nothing may come back from the card:
            // layers on the CPU are the first ones, the card's come after
            // them. An operation with rows that the backend declines shows
            // here, as its inputs are copied to the CPU, its weights too.
            if (times.reads.bytes > 0)
            {
                std::printf("a part without results read %.0f bytes from the backend: FAIL\n", times.reads.bytes);
                read_back = true;
            }
        }
        std::vector<llama_token> in = parts.back();

        bool same_tokens = true, one_split = true, whole_layers = true, right_sums = true;
        bool logits_read = false;
        std::string text_cpu, text_tensix;
        for (int step = 0; step <= n_tokens; ++step)
        {
            auto const& [t_cpu, l_cpu] = ref.steps[step];
            double t_tensix = 0;
            splits = {};
            times = {};
            ggml_backend_tensix_times const before = backend_times(dev);
            times.begin = std::chrono::steady_clock::now();
            auto const l_tensix = decode(tensix, in, &t_tensix);
            ggml_backend_tensix_times const after = backend_times(dev);
            split_counter const step_splits = splits;
            step_times const step_times_ = times;
            if (step == 0 && parts.size() > 1)
            {
                std::printf("part %d: %.3f s, the whole prompt: %.3f s in %d parts, %.0f tokens per second\n",
                    int(parts.size()), t_tensix, t_parts + t_tensix, int(parts.size()),
                    double(ref.prompt.size()) / (t_parts + t_tensix));
            }
            auto const top_cpu = top(l_cpu, 5);
            auto const top_tensix = greedy ? std::vector<int>{int(l_tensix[0])} : top(l_tensix, 5);
            std::string const piece_cpu = piece(tensix.model, top_cpu[0]);
            std::string const piece_tensix = piece(tensix.model, top_tensix[0]);
            int overlap = 0;
            for (int t : top_tensix)
                overlap += std::count(top_cpu.begin(), top_cpu.end(), t) != 0;
            std::printf("\n== %s: %.3f s on the Tensix backend, %.3f s on %s\n",
                step == 0 ? "prompt" : ("token " + std::to_string(step)).c_str(),
                t_tensix + (step == 0 ? t_parts : 0.0), t_cpu, cpu);
            if (greedy)
                std::printf("token sampled in the graph: %d \"%s\" (CPU: %d \"%s\")\n", top_tensix[0],
                    piece_tensix.c_str(), top_cpu[0], piece_cpu.c_str());
            else
                std::printf("logits vs the CPU's: %s; top token %d \"%s\" (CPU: %d \"%s\"), top-5 overlap %d of 5, "
                            "checksum %08x\n",
                    str(error_of(l_tensix, l_cpu)).c_str(), top_tensix[0], piece_tensix.c_str(), top_cpu[0],
                    piece_cpu.c_str(), overlap, checksum(l_tensix));
            std::printf("splits of the step on the Tensix side: %d (%s)\n", step_splits.splits,
                step_splits.backends.c_str());
            step_times_.print(t_tensix * 1000);
            right_sums = sums_agree(before, after, step_times_) && right_sums;
            same_tokens = same_tokens && top_tensix[0] == top_cpu[0];
            // what the sampler in the graph is for. The engine's own reads
            // count as well: without a recording it picks the token on the
            // host. Not the sum: a long prompt's other tensors have as much
            if (greedy &&
                std::max(step_times_.reads.largest, step_times_.engine_reads.largest) >=
                    double(l_cpu.size() * sizeof(float)))
            {
                std::printf("the logits were read, though the token was picked in the graph: FAIL\n");
                logits_read = true;
            }
            // a decoding step (one token) is one split on the backend, with
            // the embedding on the CPU before it, and the output layer after
            // it if the bundle has no recording for that
            if (step > 0 && step_splits.on_tensix != 1)
            {
                std::printf("a decoding step must be one split on the Tensix backend: FAIL\n");
                one_split = false;
            }
            // each layer of a token is replayed as a whole if the bundle has
            // it, but for the last one, which has the output row in between
            if (step > 0 && !bundle().sequences.empty() && step_times_.sequences != std::max(asked - 2, 0))
            {
                std::printf("%d layers must be replayed as a whole: FAIL\n", std::max(asked - 2, 0));
                whole_layers = false;
            }
            in = {top_tensix[0]};
            text_cpu += piece_cpu;
            text_tensix += piece_tensix;
        }
        std::printf("\nCPU:    %s%s\nTensix: %s%s\n", prompt.c_str(), text_cpu.c_str(), prompt.c_str(),
            text_tensix.c_str());
        return note && same_tokens && one_split && whole_layers && right_sums && !logits_read && !read_back;
    }

    // Whether a step of one pass did on the device all that it should, for the
    // modes that compare only tokens: no operation on the host, and each layer
    // replayed as a whole if the bundle can do that, but for the last one,
    // which has the output rows in between. layers_on_device as in open().
    bool replayed_whole(model_run const& m, step_times const& step, int layers_on_device)
    {
        int const most = llama_model_n_layer(m.model) + 1;    // the output layer, too
        int const asked = layers_on_device < 0 ? most : std::min(layers_on_device, most);
        int const layers = std::max(asked - 2, 0);
        bool const on_device = step.on_host == 0;
        if (!on_device)
            std::printf("%d operations on the host: FAIL\n", step.on_host);
        bool const whole = !has_lists_for_any_step() || step.sequences == layers;
        if (!whole)
            std::printf("%d layers replayed as a whole, not %d: FAIL\n", step.sequences, layers);
        return on_device && whole;
    }

    // One step for several conversations: tokens[i] are the next ones of the
    // conversation in sequence first + i, equally many of each, at most
    // max_batch together. Returns the token that the sampler in the graph takes
    // for each conversation, with every also after each of its tokens before
    // the last one, or without output (not the end of the prompts) nothing. The
    // sequences follow each other and are in order: otherwise llama.cpp makes
    // several passes of it.
    std::vector<llama_token> decode_together(model_run& m, std::vector<std::vector<llama_token>> const& tokens,
        llama_seq_id first, std::size_t pos, bool output, double* seconds, bool every = false)
    {
        auto const t0 = std::chrono::steady_clock::now();
        llama_batch_ext_clear(m.batch);
        std::vector<std::int32_t> outputs;    // the batch's indices of the tokens with a result
        for (std::size_t s = 0; s != tokens.size(); ++s)
        {
            for (std::size_t i = 0; i != tokens[s].size(); ++i)
            {
                std::int32_t const idx = llama_batch_ext_add_token(m.batch, first + llama_seq_id(s), tokens[s][i]);
                llama_pos const p = llama_pos(pos + i);
                bool const wanted = output && (every || i + 1 == tokens[s].size());
                if (idx < 0 || !llama_batch_ext_set_pos(m.batch, idx, &p) ||
                    !llama_batch_ext_set_output_logits(m.batch, idx, wanted))
                    throw std::runtime_error("can't make the batch");
                if (wanted)
                    outputs.push_back(idx);
            }
        }
        if (llama_process(m.ctx, LLAMA_PROCESS_TYPE_DECODE, m.batch) != 0)
            throw std::runtime_error("llama_process failed");
        std::vector<llama_token> picked;
        for (std::int32_t const idx : outputs)
        {
            picked.push_back(llama_get_sampled_token_ith(m.ctx, idx));
            if (picked.back() == LLAMA_TOKEN_NULL)
                throw std::runtime_error("no token was sampled in the graph");
        }
        *seconds = seconds_since(t0);
        return picked;
    }

    // Saves a conversation from the backend's cache and restores it into another
    // stream, as AccretiX's backup of the cache does, and says how long that
    // takes. What is in the stream then has to be what was saved, and the
    // conversation has to go on as if nothing had happened. prompt, reply: a
    // conversation and what the backend has answered to it. other: another
    // prompt, which is in the stream before.
    bool test_saving(model_run& m, std::vector<llama_token> const& prompt, std::vector<llama_token> const& reply,
        std::vector<llama_token> const& other)
    {
        using clock = std::chrono::steady_clock;
        llama_memory_t const memory = llama_get_memory(m.ctx);
        llama_memory_clear(memory, false);
        llama_seq_id const from = 0, to = 1;
        // returns the time
        auto const fill = [&](std::vector<llama_token> const& tokens, llama_seq_id sequence) {
            auto const t0 = clock::now();
            std::size_t pos = 0;
            double t = 0;
            for (auto const& part : parts_of(tokens))
            {
                pos += part.size();
                decode_together(m, {part}, sequence, pos - part.size(), pos == tokens.size(), &t);
            }
            return seconds_since(t0);
        };
        auto const print = [](char const* what, std::size_t tokens, std::size_t bytes, double seconds) {
            std::printf("%s %zu tokens: %.1f ms, %zu bytes, %.1f MB/s\n", what, tokens, seconds * 1000, bytes,
                double(bytes) / 1e6 / seconds);
        };
        // The cells from p0 on. Not in the time: making the buffer
        auto const save = [&](char const* what, llama_seq_id sequence, std::size_t p0, std::size_t p1) {
            std::vector<std::uint8_t> state(
                llama_state_seq_get_size_range(m.ctx, sequence, llama_pos(p0), llama_pos(p1)));
            auto const t0 = clock::now();
            std::size_t const bytes = llama_state_seq_get_data_range(
                m.ctx, state.data(), state.size(), sequence, llama_pos(p0), llama_pos(p1));
            double const t = seconds_since(t0);
            if (bytes == 0 || bytes != state.size())
                throw std::runtime_error("a conversation can't be saved");
            print(what, p1 - p0, bytes, t);
            return state;
        };
        std::printf("\n");

        // all but the reply's last token, which hasn't been decoded
        std::vector<llama_token> all = prompt;
        all.insert(all.end(), reply.begin(), reply.end() - 1);
        std::size_t const n = all.size();
        double const t_fill = fill(all, from);
        // the end of the conversation alone, as after a turn
        std::size_t const turn = std::min<std::size_t>(n, 80);
        save("saving the last", from, n - turn, n);
        std::vector<std::uint8_t> const saved = save("saving", from, 0, n);
        double t = 0;
        std::vector<llama_token> const next = {reply.back()};
        llama_token const expected = decode_together(m, {next}, from, n, true, &t)[0];

        fill(other, to);
        auto const t0 = clock::now();
        if (llama_state_seq_set_data(m.ctx, saved.data(), saved.size(), to) == 0)
            throw std::runtime_error("a conversation can't be restored");
        print("restoring", n, saved.size(), seconds_since(t0));
        std::printf("computing the same %zu tokens: %.1f ms\n", n, t_fill * 1000);

        // The same K and V. Before them each state has 12 bytes, the number of
        // cells of every stream (4 bytes), and after its own stream's number a
        // record of 12 bytes for each cell. So they start later in a later
        // stream, and the other streams' numbers after it follow them.
        std::vector<std::uint8_t> const restored = save("saving the restored", to, 0, n);
        std::size_t const records = 12 + 4 + 12 * n, streams = 4 * llama_n_seq_max(m.ctx);
        std::size_t const size = saved.size() - std::min(saved.size(), 12 + streams + 12 * n);
        if (size == 0 || restored.size() != saved.size())
            throw std::runtime_error("the saved conversations have an unexpected size");
        std::size_t differ = 0;
        for (std::size_t i = 0; i != size; ++i)
            differ += saved[records + 4 * from + i] != restored[records + 4 * to + i];
        llama_token const got = decode_together(m, {next}, to, n, true, &t)[0];
        std::printf("the restored conversation: %zu of %zu bytes of K and V differ: %s\n", differ, size,
            differ == 0 ? "pass" : "FAIL");
        std::printf("it goes on with token %d (%d expected): %s\n", got, expected, got == expected ? "pass" : "FAIL");
        return differ == 0 && got == expected;
    }

    // What the conversations ask, the end of their prompts: the replies differ,
    // so that a conversation with another one's cache or token shows.
    char const* const countries[] = {"France", "Japan", "Italy", "Egypt", "Spain", "Germany", "Russia", "China",
        "Greece", "Austria", "Poland", "Norway", "Cuba", "Peru", "Iran", "Portugal"};
    constexpr int max_conversations = int(std::size(countries));

    // Several conversations in one step: do they get the tokens that each one
    // gets alone, and how long does a step take? Needs no results of the CPU:
    // that one conversation is right is compare_model()'s to check. prompt:
    // before the question, the same for all, to make them longer.
    bool test_conversations(std::string const& file, std::string const& prompt, int n_tokens, int layers_on_device,
        std::vector<int> const& counts)
    {
        setenv("GGML_SCHED_DEBUG", "1", 1);
        setenv("GGML_TENSIX_TIMES", "1", 1);
        setenv("LLAMA_GRAPH_REUSE_DISABLE", "1", 1);
        llama_log_set(count_splits, nullptr);
        llama_backend_init();
        int const most = *std::max_element(counts.begin(), counts.end());
        bool ok = true;
        {
            // the prompts first: what is wrong with them shows before
            // gigabytes are written to the card
            std::vector<std::vector<llama_token>> prompts;
            std::size_t length = max_context, longest = 0;    // in tokens, in bytes
            {
                model_run vocabulary;
                open_vocabulary(vocabulary, file);
                for (int i = 0; i != most; ++i)
                {
                    std::string const text = prompt + "The capital of " + countries[i] + " is";
                    // one more token: test_saving() goes on with it
                    prompts.push_back(tokenized(vocabulary.model, text, n_tokens + 1));
                    length = std::min(length, prompts.back().size());
                    longest = std::max(longest, text.size());
                }
            }
            // equally many tokens of each in a step: without the first ones of
            // the longer prompts
            for (auto& p : prompts)
                p.erase(p.begin(), p.end() - std::ptrdiff_t(length));

            tensix_device();
            model_run m;
            open(m, file, true, layers_on_device, context_size(std::string(longest, ' '), n_tokens + 1), true, most);
            double const logits =
                double(llama_vocab_n_tokens(llama_model_get_vocab(m.model))) * double(sizeof(float));

            // The first step plans the graphs, which isn't to be measured
            double untimed = 0;
            decode_together(m, {{prompts[0][0]}}, 0, 0, true, &untimed);

            // The conversation whose values each stream has
            std::vector<int> held(most, -1);
            // The replies of the given conversations, which are in the
            // sequences first, first + 1, ... and in the same batches.
            // seconds: of the prompts, and of the steps after them
            auto const replies = [&](std::vector<int> const& who, int first, bool print, double (&seconds)[2]) {
                // frees the cells, what they hold stays
                llama_memory_clear(llama_get_memory(m.ctx), false);
                std::copy(who.begin(), who.end(), held.begin() + first);
                std::size_t const n = who.size(), per_step = max_batch / n;
                std::vector<std::vector<llama_token>> result(n), in(n);
                seconds[0] = seconds[1] = 0;
                for (std::size_t pos = 0; pos != length + std::size_t(n_tokens);)
                {
                    bool const in_prompt = pos < length;
                    std::size_t const size = in_prompt ? std::min(per_step, length - pos) : 1;
                    for (std::size_t s = 0; in_prompt && s != n; ++s)
                    {
                        auto const at = prompts[who[s]].begin() + std::ptrdiff_t(pos);
                        in[s].assign(at, at + std::ptrdiff_t(size));
                    }
                    bool const output = pos + size >= length;
                    double t = 0;
                    splits = {};
                    times = {};
                    times.begin = std::chrono::steady_clock::now();
                    std::vector<llama_token> const picked = decode_together(m, in, first, pos, output, &t);
                    step_times const step_times_ = times;
                    seconds[in_prompt ? 0 : 1] += t;
                    pos += size;
                    for (std::size_t s = 0; s != picked.size(); ++s)
                    {
                        result[s].push_back(picked[s]);
                        in[s] = {picked[s]};
                    }
                    if (print)
                    {
                        std::printf("\n== %zu conversations, %zu tokens of each up to cell %zu%s: %.1f ms, "
                                    "%d splits (%s)\n",
                            n, size, pos, output ? "" : ", without a result", t * 1000, splits.splits,
                            splits.backends.c_str());
                        step_times_.print(t * 1000);
                    }
                    if (step_times_.graphs.n == 0)
                        throw std::runtime_error("a step computed nothing on the Tensix backend");
                    // One pass: the backend's graph, in two parts if the rows
                    // with a result are picked on the CPU between them, or an
                    // empty second one if there are none. More
                    // are several passes, or an operation that the backend
                    // has declined.
                    if (step_times_.graphs.n > 2)
                    {
                        std::printf("a step took %d graphs on the backend, not 1 or 2: FAIL\n", step_times_.graphs.n);
                        ok = false;
                    }
                    ok = replayed_whole(m, step_times_, layers_on_device) && ok;
                    if (std::max(step_times_.reads.largest, step_times_.engine_reads.largest) >= logits)
                    {
                        std::printf("the logits were read, though the tokens were picked in the graph: FAIL\n");
                        ok = false;
                    }
                }
                return result;
            };
            auto const text = [&](std::vector<llama_token> const& tokens) {
                std::string t;
                for (llama_token const token : tokens)
                    t += piece(m.model, token);
                return t;
            };

            std::vector<std::vector<llama_token>> alone;
            double t[2] = {}, t_alone[2] = {};
            for (int i = 0; i != most; ++i)
            {
                alone.push_back(replies({i}, i, false, t)[0]);
                t_alone[0] += t[0];
                t_alone[1] += t[1];
                std::printf("conversation %d alone: \"%s\"\n", i + 1, text(alone.back()).c_str());
            }
            std::printf("one conversation: %.1f ms for its prompt of %zu tokens\n", t_alone[0] * 1000 / most, length);
            if (n_tokens != 0)
                std::printf("one conversation: %.1f ms for a step\n", t_alone[1] * 1000 / most / n_tokens);
            auto sorted = alone;
            std::sort(sorted.begin(), sorted.end());
            std::printf("different replies: %d of %d%s\n",
                int(std::unique(sorted.begin(), sorted.end()) - sorted.begin()), most,
                most > 1 && sorted.front() == sorted.back() ? ", mixed up conversations can't show" : "");
            for (int const n : counts)
            {
                // In the last n streams, if possible in an order in which each gets
                // another conversation than it still has the values of, so
                // that one that isn't written shows.
                int const first = most - n;
                std::vector<int> who(n);
                std::iota(who.begin(), who.end(), 0);
                for (int i = 0; i != n; ++i)
                {
                    bool changed = true;
                    for (int s = 0; s != n; ++s)
                        changed = changed && who[s] != held[first + s];
                    if (changed)
                        break;
                    std::rotate(who.begin(), who.begin() + 1, who.end());
                }
                auto const together = replies(who, first, true, t);
                std::printf("\n");
                bool same = true;
                for (int s = 0; s != n; ++s)
                {
                    std::vector<llama_token> const &a = alone[who[s]], &b = together[s];
                    if (a == b)
                        continue;
                    same = false;
                    auto const at = std::mismatch(a.begin(), a.end(), b.begin());
                    std::printf("conversation %d together: \"%s\", alone: \"%s\", first at token %d: %d, not %d\n",
                        who[s] + 1, text(b).c_str(), text(a).c_str(), int(at.first - a.begin()) + 1, *at.second,
                        *at.first);
                }
                std::printf("%d conversations together: the tokens of each one alone: %s\n", n,
                    same ? "pass" : "FAIL");
                std::printf("%d conversations: %.1f ms for their prompts, %.1f tokens per second\n", n, t[0] * 1000,
                    double(n * length) / t[0]);
                if (n_tokens != 0)
                    std::printf("%d conversations: %.1f ms for a step, %.1f tokens per second\n", n,
                        t[1] * 1000 / n_tokens, n * n_tokens / t[1]);
                ok = ok && same;
            }
            if (most > 1)
                ok = test_saving(m, prompts[0], alone[0], prompts[1]) && ok;
        }
        llama_backend_free();
        return ok;
    }

    // A reply with guessed tokens in its steps, as the HPX engine makes it: a
    // step has the token before and some guesses of the next ones, from any
    // cell on. The cells of wrong guesses are removed and written again. The
    // reply has to be the same as one token at a time. In turn none, one, ...,
    // all of the guesses are right. Compares nothing with the CPU.
    bool test_guesses(std::string const& file, std::string const& prompt, int n_tokens, int layers_on_device,
        int guesses)
    {
        setenv("GGML_TENSIX_TIMES", "1", 1);
        llama_log_set(count_splits, nullptr);
        llama_backend_init();
        bool ok = true;
        {
            tensix_device();
            model_run m;
            // room for the guesses after the last token
            open(m, file, true, layers_on_device, context_size(prompt, n_tokens + guesses), true, 1, 1 + guesses);
            std::vector<llama_token> const tokens = tokenized(m.model, prompt, n_tokens + guesses);
            int const vocabulary = llama_vocab_n_tokens(llama_model_get_vocab(m.model));
            double const logits = double(vocabulary) * double(sizeof(float));
            // frees the cells, and puts these tokens into the first ones
            auto const fill = [&](std::vector<llama_token> const& all, bool output) {
                llama_memory_clear(llama_get_memory(m.ctx), false);
                std::size_t pos = 0;
                std::vector<llama_token> picked;
                double t = 0;
                for (auto const& part : parts_of(all))
                {
                    pos += part.size();
                    picked = decode_together(m, {part}, 0, pos - part.size(), output && pos == all.size(), &t);
                }
                return picked;
            };

            std::vector<llama_token> reply = {fill(tokens, true).at(0)};
            double t = 0, t_single = 0;
            for (int i = 0; i != n_tokens; ++i)
            {
                times = {};
                times.begin = std::chrono::steady_clock::now();
                reply.push_back(
                    decode_together(m, {{reply.back()}}, 0, tokens.size() + std::size_t(i), true, &t)[0]);
                t_single += t;
                ok = replayed_whole(m, times, layers_on_device) && ok;
            }
            std::string text;
            for (llama_token const token : reply)
                text += piece(m.model, token);
            std::printf("one token at a time: \"%s\", %.1f ms for a step\n", text.c_str(),
                t_single * 1000 / std::max(n_tokens, 1));

            // The cells still have the K and V of the reply. Other tokens' there
            // first, so that a cell that isn't written shows
            std::vector<llama_token> others(tokens.size() + std::size_t(n_tokens + guesses));
            for (std::size_t i = 0; i != others.size(); ++i)
                others[i] = llama_token((1000 + 7 * i) % std::size_t(vocabulary));
            fill(others, false);
            bool const same_prompt = fill(tokens, true).at(0) == reply[0];
            ok = ok && same_prompt;
            if (!same_prompt)
                std::printf("the prompt's token isn't the same the second time: FAIL\n");
            // known: the tokens of the reply so far, the last of which hasn't
            // been decoded
            std::size_t known = 1;
            for (int step = 0; known < reply.size(); ++step)
            {
                std::size_t const right =
                    std::min(std::size_t(step % (guesses + 1)), reply.size() - known);
                std::vector<llama_token> in = {reply[known - 1]};
                for (std::size_t i = 0; i != std::size_t(guesses); ++i)
                {
                    // after a wrong guess all others are of no use, too
                    llama_token const next = known + i < reply.size() ? reply[known + i] : 0;
                    in.push_back(i < right ? next : (next + 1 + llama_token(i)) % vocabulary);
                }
                std::size_t const pos = tokens.size() + known - 1;
                times = {};
                times.begin = std::chrono::steady_clock::now();
                std::vector<llama_token> const picked = decode_together(m, {in}, 0, pos, true, &t, true);
                step_times const step_times_ = times;
                // what follows the token before and each right guess
                bool same = true;
                for (std::size_t i = 0; i <= right && known + i < reply.size(); ++i)
                {
                    if (picked.at(i) == reply[known + i])
                        continue;
                    same = false;
                    std::printf("\nin row %d: token %d \"%s\", one at a time %d \"%s\"", int(i), picked[i],
                        piece(m.model, picked[i]).c_str(), reply[known + i], piece(m.model, reply[known + i]).c_str());
                }
                std::printf("\n== %d guesses from cell %d on, %d of them right: %.1f ms, the tokens %s\n", guesses,
                    int(pos + 1), int(right), t * 1000, same ? "as one at a time: pass" : "differ: FAIL");
                step_times_.print(t * 1000);
                ok = replayed_whole(m, step_times_, layers_on_device) && ok && same;
                if (std::max(step_times_.reads.largest, step_times_.engine_reads.largest) >= logits)
                {
                    std::printf("the logits were read, though the tokens were picked in the graph: FAIL\n");
                    ok = false;
                }
                if (!llama_memory_seq_rm(llama_get_memory(m.ctx), 0, llama_pos(pos + 1 + right), -1))
                    throw std::runtime_error("the cells of wrong guesses can't be removed");
                known += 1 + right;
            }
        }
        llama_backend_free();
        return ok;
    }

    // written: only write the CPU's results there. given: take them from there
    bool test_model(std::string const& file, std::string const& prompt, int n_tokens, int layers_on_device,
        std::string const& written, std::string const& given, bool greedy)
    {
        setenv("GGML_SCHED_DEBUG", "1", 1);
        setenv("GGML_TENSIX_TIMES", "1", 1);
        setenv("LLAMA_GRAPH_REUSE_DISABLE", "1", 1);
        llama_log_set(count_splits, nullptr);
        // first, a mistake in the file's name shows before anything is set up
        reference ref;
        if (!given.empty())
            ref = read_reference(given, std::size_t(n_tokens) + 1);
        llama_backend_init();
        bool ok = true;
        if (!written.empty())
        {
            // Never over a file that is there: it may be an earlier
            // reference, or by mistake the model. "x" makes a new one or
            // fails, also if the name is a link. Before the CPU's part,
            // which takes long.
            std::FILE* const created = std::fopen(written.c_str(), "wx");
            if (created == nullptr)
                throw std::runtime_error("can't make " + written + ": " + std::strerror(errno));
            std::fclose(created);
            std::ofstream out(written, std::ios::binary);
            if (!out)
                throw std::runtime_error("can't write " + written);
            try
            {
                write_reference(make_reference(file, prompt, n_tokens), out, written);
            }
            catch (...)
            {
                out.close();
                std::remove(written.c_str());
                throw;
            }
            std::printf("wrote the CPU's results for the prompt and %d tokens to %s\n", n_tokens, written.c_str());
        }
        else if (!given.empty())
        {
            check_reference(ref, file, prompt, n_tokens);
            ok = compare_model(ref, file, prompt, n_tokens, layers_on_device, "the CPU that made the reference",
                greedy);
        }
        else
        {
            ok = compare_model(
                make_reference(file, prompt, n_tokens), file, prompt, n_tokens, layers_on_device, "the CPU", greedy);
        }
        llama_backend_free();
        return ok;
    }
}    // namespace

static int run(int argc, char** argv)
{
    // a line at a time also into a file: a run on the card is watched there
    std::setvbuf(stdout, nullptr, _IOLBF, BUFSIZ);
    std::string gguf, model, layer, written, given, prompt;
    std::vector<std::string> tensors;
    std::vector<int> layers = {0, 35}, rows = {32, 7, 1}, lengths = {1, 33, 140, 1000}, conversations;
    int tokens = 1, guesses = 0, layers_on_device = -1;    // all
    // an option without a value or an unknown one is an error: without its
    // --reference the test would load the whole model on the CPU
    bool usage = argc % 2 == 0, layers_given = false, one_by_one = true, greedy = false;
    try
    {
        for (int i = 1; i + 1 < argc; i += 2)
        {
            std::string const a = argv[i], v = argv[i + 1];
            // the next option in place of a value: the value is missing
            if (v.empty() || v.compare(0, 2, "--") == 0)
            {
                usage = true;
                break;
            }
            if (a == "--gguf")
                gguf = v;
            else if (a == "--model")
                model = v;
            else if (a == "--layer")
                layer = v;
            else if (a == "--lengths")
                lengths = int_list(v);
            else if (a == "--layers")
            {
                layers = int_list(v);
                layers_given = true;
            }
            else if (a == "--tensors")
            {
                std::stringstream names(v);
                for (std::string name; std::getline(names, name, ',');)
                    tensors.push_back(name);
            }
            else if (a == "--rows")
                rows = int_list(v);
            else if (a == "--one-by-one")
                one_by_one = std::stoi(v) != 0;
            else if (a == "--greedy")
                greedy = std::stoi(v) != 0;
            else if (a == "--tokens")
                tokens = std::stoi(v);
            else if (a == "--prompt")
                prompt = v;
            else if (a == "--layers-on-device")
                layers_on_device = std::stoi(v);
            else if (a == "--conversations")
                conversations = int_list(v);
            else if (a == "--guesses")
            {
                guesses = std::stoi(v);
                // a step has one more token, and the logits a row of zeros
                usage = usage || guesses < 1 || guesses > int(max_batch) - 2;
            }
            else if (a == "--write-reference")
                written = v;
            else if (a == "--reference")
                given = v;
            else
                usage = true;
        }
    }
    catch (std::exception const&)    // not a number
    {
        usage = true;
    }
    // the tensors take the place of the layers
    usage = usage || (!tensors.empty() && (gguf.empty() || layers_given));
    // they are compared with each other, not with a reference; the tokens are
    // always picked in the graph
    usage = usage || (!conversations.empty() && (model.empty() || !written.empty() || !given.empty()));
    // compared with single tokens, picked in the graph
    usage = usage ||
        (guesses != 0 && (model.empty() || !conversations.empty() || !written.empty() || !given.empty()));
    // steps with 0, 1, ... and all guesses right, each once. A number that was
    // refused above could overflow here.
    if (!usage && guesses != 0 && tokens < (guesses + 1) * (guesses + 2) / 2)
    {
        std::fprintf(stderr, "--guesses %d needs --tokens %d or more\n", guesses, (guesses + 1) * (guesses + 2) / 2);
        usage = true;
    }
    usage = usage || std::any_of(conversations.begin(), conversations.end(),
                         [](int n) { return n < 1 || n > max_conversations; });
    // llama.cpp plans its graphs for 32 tokens, rounded up to a multiple of the
    // conversations: more than 32 the backend doesn't take
    usage = usage || (!conversations.empty() &&
                         int(max_batch) % *std::max_element(conversations.begin(), conversations.end()) != 0);
    if (prompt.empty() && conversations.empty())
        prompt = "The capital of France is";
    if (usage || int(!gguf.empty()) + int(!layer.empty()) + int(!model.empty()) != 1 || tokens < 0 ||
        (model.empty() && !(written.empty() && given.empty())) || (!written.empty() && !given.empty()))
    {
        std::fprintf(stderr,
            "usage: test-tensix-replay --gguf FILE [--layers 0,35 | --tensors NAMES] [--rows 32,7,1]\n"
            "       test-tensix-replay --layer FILE [--layers 0,35] [--lengths 1,33,140,1000]\n"
            "                          [--rows 32,7,1] [--one-by-one 0] [--greedy 1]\n"
            "       test-tensix-replay --model FILE [--tokens N] [--prompt TEXT] [--layers-on-device N]\n"
            "                          [--write-reference FILE | --reference FILE] [--greedy 1]\n"
            "       test-tensix-replay --model FILE --conversations 1,4,8 [--tokens N] [--prompt TEXT]\n"
            "                          [--layers-on-device N]\n"
            "       test-tensix-replay --model FILE --guesses 3 --tokens 10 [--prompt TEXT]\n"
            "                          [--layers-on-device N]\n");
        return 2;
    }
    try
    {
        bool const ok = !gguf.empty() ? test_products(gguf, layers, tensors, rows) :
            !layer.empty()            ? test_layer(layer, layers, lengths, rows, one_by_one, greedy) :
            !conversations.empty()    ? test_conversations(model, prompt, tokens, layers_on_device, conversations) :
            guesses != 0              ? test_guesses(model, prompt, tokens, layers_on_device, guesses) :
                                        test_model(model, prompt, tokens, layers_on_device, written, given, greedy);
        std::printf("\nVERDICT %s\n", ok ? "passed" : "FAILED");
        return ok ? 0 : 1;
    }
    catch (std::exception const& e)
    {
        std::printf("\nVERDICT error: %s\n", e.what());
        return 1;
    }
}

// On an HPX thread if the engine is to wait as one
int main(int argc, char** argv)
{
#if defined(GGML_TENSIX_HPX)
    char const* const wait = std::getenv("GGML_TENSIX_WAIT");
    if (wait != nullptr && std::string(wait).starts_with("poll"))
    {
        hpx::init_params params;
        // idle workers stay awake, and llama.cpp needs more than a small stack
        params.cfg = {"hpx.os_threads=4", "hpx.ignore_batch_env!=1", "hpx.max_idle_backoff_time=0",
            "hpx.stacks.small_size=0x800000"};
        static char program[] = "test-tensix-replay";
        static char* args[] = {program, nullptr};
        if (!hpx::start(nullptr, 1, args, params))
            return 1;
        int const result = hpx::run_as_hpx_thread([&] { return run(argc, argv); });
        hpx::post([] { hpx::finalize(); });
        hpx::stop();
        return result;
    }
#endif
    return run(argc, argv);
}
