// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// The sums of where the Tensix backend's time goes, with its emulated engine:
// needs no card.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-tensix.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

namespace {

    int failed = 0;

    void check(char const* name, bool ok)
    {
        std::printf("%s: %s\n", name, ok ? "ok" : "FAILED");
        failed += ok ? 0 : 1;
    }

    std::int64_t sum(ggml_backend_tensix_times const& t)
    {
        return t.preparing_ns + t.sending_ns + t.waiting_ns + t.reading_ns + t.on_host_ns + t.copying_ns;
    }

    struct free_all
    {
        void operator()(ggml_context* p) const { ggml_free(p); }
        void operator()(ggml_backend_t p) const { ggml_backend_free(p); }
        void operator()(ggml_backend_buffer_t p) const { ggml_backend_buffer_free(p); }
    };
}    // namespace

int main()
{
    auto const start = std::chrono::steady_clock::now();
    ggml_backend_load_all();
    ggml_backend_dev_t const device = ggml_backend_dev_by_name("Tensix");
    ggml_backend_dev_t const cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (device == nullptr || cpu == nullptr)
    {
        std::printf("no Tensix or no CPU device\n");
        return 1;
    }
    auto const get = reinterpret_cast<ggml_backend_tensix_get_times_t>(ggml_backend_reg_get_proc_address(
        ggml_backend_dev_backend_reg(device), "ggml_backend_tensix_get_times"));
    if (get == nullptr)
    {
        std::printf("no function for the times\n");
        return 1;
    }

    ggml_backend_tensix_times before = {}, copied = {}, computed = {}, idle = {};
    check("other devices have no times", !get(cpu, &before) && !get(nullptr, &before));

    std::unique_ptr<ggml_backend, free_all> const backend(ggml_backend_dev_init(device, nullptr));
    ggml_init_params const params = {16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true};
    std::unique_ptr<ggml_context, free_all> const ctx(ggml_init(params));
    ggml_tensor* const a = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 1024, 64);
    ggml_tensor* const b = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 1024, 64);
    ggml_tensor* const once = ggml_add(ctx.get(), a, b);
    ggml_tensor* const twice = ggml_add(ctx.get(), once, b);
    ggml_cgraph* const graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, twice);
    std::unique_ptr<ggml_backend_buffer, free_all> const buffer(
        ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
    if (!backend || !buffer)
    {
        std::printf("no backend, or no memory\n");
        return 1;
    }

    check("the times can be asked", get(device, &before));

    std::vector<float> values(1024 * 64, 1.0f);
    ggml_backend_tensor_set(a, values.data(), 0, ggml_nbytes(a));
    ggml_backend_tensor_set(b, values.data(), 0, ggml_nbytes(b));
    get(device, &copied);
    check("two tensors were copied", copied.copies == before.copies + 2 && copied.copying_ns > before.copying_ns);
    check("nothing else was done",
        copied.graphs == before.graphs && copied.on_host == before.on_host &&
            sum(copied) - copied.copying_ns == sum(before) - before.copying_ns);

    bool const ran = ggml_backend_graph_compute(backend.get(), graph) == GGML_STATUS_SUCCESS;
    get(device, &computed);
    // the emulated engine computes everything on the host
    check("a graph with two operations on the host",
        ran && computed.graphs == copied.graphs + 1 && computed.on_host == copied.on_host + 2 &&
            computed.on_host_ns > copied.on_host_ns && computed.preparing_ns > copied.preparing_ns);
    check("the emulated engine replays nothing",
        computed.lists == 0 && computed.singles == 0 && computed.sending_ns == 0);
    check("a graph copies nothing", computed.copies == copied.copies && computed.copying_ns == copied.copying_ns);

    ggml_backend_tensor_get(twice, values.data(), 0, ggml_nbytes(twice));
    check("the result is right", values.front() == 3.0f && values.back() == 3.0f);

    // each moment is in one of the times only
    get(device, &idle);
    std::int64_t const all = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - start).count();
    check("the times are not longer than the program", sum(idle) > 0 && sum(idle) <= all);

    ggml_backend_tensix_times later = {};
    get(device, &later);
    check("nothing grows while the backend does nothing", sum(later) == sum(idle));

    // not about the times, but this test needs no card either
    auto const tensors_of = reinterpret_cast<ggml_backend_tensix_tensors_of_buffer_t>(ggml_backend_reg_get_proc_address(
        ggml_backend_dev_backend_reg(device), "ggml_backend_tensix_tensors_of_buffer"));
    auto const place_of = reinterpret_cast<ggml_backend_tensix_weight_place_t>(ggml_backend_reg_get_proc_address(
        ggml_backend_dev_backend_reg(device), "ggml_backend_tensix_weight_place"));
    ggml_tensor const* tensors[5] = {};
    ggml_backend_tensix_place place = {};
    check("the tensors of a buffer, in their order", tensors_of != nullptr && tensors_of(b, tensors, 5) == 4 &&
        tensors[0] == a && tensors[1] == b && tensors[2] == once && tensors[3] == twice && tensors[4] == nullptr);
    tensors[1] = nullptr;
    check("no more than there is room for", tensors_of(b, tensors, 1) == 4 && tensors[1] == nullptr);
    check("the emulated engine has no place in a card", place_of != nullptr && !place_of(a, &place));

    std::printf("%d failed\n", failed);
    return failed == 0 ? 0 : 1;
}
