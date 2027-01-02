// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// The Tensix backend of ggml: its registry, device, buffer type, buffers and
// backend. Everything that depends on how operations run and where the memory
// is lives behind ggml_tensix::engine (memory.hpp); this file only adapts that
// to ggml's interfaces.
//
// One device: a card's Tensix cores as seen from the node this process runs
// on. The device is of type GPU, so that llama.cpp puts layers' weights in
// its buffers (-ngl) and ggml's scheduler sends the operations on them to it;
// operations it doesn't support run on the CPU, with ggml copying their
// inputs and outputs.

#include "locks.hpp"    // these two first, see there
#include "zones.hpp"

#include "ggml-tensix.h"

#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "memory.hpp"
#include "times.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

    using ggml_tensix::address_of;
    using ggml_tensix::device_address;
    using ggml_tensix::doing;
    using ggml_tensix::log_times;
    using ggml_tensix::pointer_to;
    using ggml_tensix::stopwatch;
    using ggml_tensix::work;
    using ggml_tensix::zone;

    ///////////////////////////////////////////////////////////////////////////
    // The device's context: the engine, made on first use and kept for the
    // process (the card's memory and command queue are the process's).
    struct device_context
    {
        ggml_tensix::once_flag once;
        std::unique_ptr<ggml_tensix::engine> engine;
        std::string error;

        // Says which engine there is once it was made, see
        // device_get_description
        std::string made_description;
        std::atomic<char const*> description{"Tensix cores"};

        ggml_tensix::engine* get()
        {
            ggml_tensix::call_once(once, [this] {
                engine = ggml_tensix::make_engine(error);
                made_description = engine ?
                    std::string("Tensix cores (") + engine->name() + ")" :
                    std::string("Tensix cores (unavailable: ") + error + ")";
                description.store(
                    made_description.c_str(), std::memory_order_release);
                if (!engine)
                    GGML_LOG_WARN("ggml-tensix: %s\n", error.c_str());
            });
            return engine.get();
        }
    };

    device_context& the_device_context()
    {
        static device_context context;
        return context;
    }

    ggml_tensix::engine& engine_of(ggml_backend_buffer_t buffer)
    {
        return *static_cast<device_context*>(buffer->buft->device->context)
                    ->engine;
    }

    ///////////////////////////////////////////////////////////////////////////
    // Buffers: one block of the card's memory each. tensor->data are device
    // addresses as pointers.
    struct buffer_context
    {
        device_address address;
        std::vector<ggml_tensor const*> tensors;    // see ggml-tensix.h
    };

    buffer_context& context_of(ggml_backend_buffer_t buffer)
    {
        return *static_cast<buffer_context*>(buffer->context);
    }

    void buffer_free(ggml_backend_buffer_t buffer)
    {
        engine_of(buffer).deallocate(context_of(buffer).address);
        delete &context_of(buffer);
    }

    void* buffer_get_base(ggml_backend_buffer_t buffer)
    {
        return pointer_to(context_of(buffer).address);
    }

    ggml_status buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor* tensor)
    {
        // those of graphs come anew with each graph, and go with it
        if (buffer->usage != GGML_BACKEND_BUFFER_USAGE_COMPUTE && tensor->view_src == nullptr)
            context_of(buffer).tensors.push_back(tensor);
        return GGML_STATUS_SUCCESS;
    }

    // Tensors go through the engine's tensor-aware copies, which know their
    // layout in the card's memory (memory.hpp); a memset of a tensor too, as
    // its bytes may not be where ggml thinks.
    void buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor* tensor,
        uint8_t value, size_t offset, size_t size)
    {
        doing const copy(work::copying);
        std::vector<uint8_t> const bytes(size, value);
        engine_of(buffer).write_tensor(tensor, bytes.data(), offset, size);
    }

    void buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor* tensor,
        void const* data, size_t offset, size_t size)
    {
        zone const z("tensix: write tensor");
        doing const copy(work::copying);
        stopwatch const watch;
        engine_of(buffer).write_tensor(tensor, data, offset, size);
        if (log_times())
            GGML_LOG_DEBUG("ggml-tensix: wrote %zu bytes in %.3f ms (%s)\n", size, watch.ms(), tensor->name);
    }

    void buffer_get_tensor(ggml_backend_buffer_t buffer,
        ggml_tensor const* tensor, void* data, size_t offset, size_t size)
    {
        zone const z("tensix: read tensor");
        doing const copy(work::copying);
        stopwatch const watch;
        engine_of(buffer).read_tensor(tensor, data, offset, size);
        if (log_times())
            GGML_LOG_DEBUG("ggml-tensix: read %zu bytes in %.3f ms (%s)\n", size, watch.ms(), tensor->name);
    }

    void buffer_clear(ggml_backend_buffer_t buffer, uint8_t value)
    {
        engine_of(buffer).fill(context_of(buffer).address, value, buffer->size);
    }

    ggml_backend_buffer_i const buffer_interface = {
        /* .free_buffer     = */ buffer_free,
        /* .get_base        = */ buffer_get_base,
        /* .init_tensor     = */ buffer_init_tensor,
        /* .memset_tensor   = */ buffer_memset_tensor,
        /* .set_tensor      = */ buffer_set_tensor,
        /* .get_tensor      = */ buffer_get_tensor,
        /* .set_tensor_2d   = */ nullptr,
        /* .get_tensor_2d   = */ nullptr,
        // copies between tensors fall back to get and set through the CPU
        /* .cpy_tensor      = */ nullptr,
        /* .clear           = */ buffer_clear,
        /* .reset           = */ nullptr,
        /* .set_tensor_n    = */ nullptr,
        /* .get_tensor_n    = */ nullptr,
        /* .cpy_tensor_n    = */ nullptr,
    };

    ///////////////////////////////////////////////////////////////////////////
    // The buffer type
    char const* buft_get_name(ggml_backend_buffer_type_t)
    {
        return "Tensix";
    }

    ggml_backend_buffer_t buft_alloc_buffer(
        ggml_backend_buffer_type_t buft, size_t size)
    {
        auto* const engine =
            static_cast<device_context*>(buft->device->context)->get();
        if (engine == nullptr)
            return nullptr;
        // ggml asks for empty buffers too; they still need an address. The
        // emulated engine's memory is a vector on the host, which throws if
        // there isn't enough, and ggml frees its other buffers only for null.
        device_address a = 0;
        try
        {
            a = engine->allocate(size == 0 ? 1 : size);
        }
        catch (std::bad_alloc const&)
        {
        }
        if (a == 0)
        {
            GGML_LOG_ERROR("ggml-tensix: can't allocate %zu bytes in the card's "
                           "memory\n",
                size);
            return nullptr;
        }
        return ggml_backend_buffer_init(buft, buffer_interface, new buffer_context{a, {}}, size);
    }

    size_t buft_get_alignment(ggml_backend_buffer_type_t buft)
    {
        auto* const engine =
            static_cast<device_context*>(buft->device->context)->get();
        return engine ? engine->alignment() : 64;
    }

    size_t buft_get_max_size(ggml_backend_buffer_type_t buft)
    {
        auto* const engine =
            static_cast<device_context*>(buft->device->context)->get();
        return engine ? engine->memory_total() : 0;
    }

    size_t buft_get_alloc_size(ggml_backend_buffer_type_t buft, ggml_tensor const* tensor)
    {
        auto* const engine =
            static_cast<device_context*>(buft->device->context)->get();
        return engine ? engine->alloc_size(tensor) : ggml_nbytes(tensor);
    }

    bool buft_is_host(ggml_backend_buffer_type_t)
    {
        return false;    // the CPU can't dereference tensor->data
    }

    ///////////////////////////////////////////////////////////////////////////
    // The backend (a stream of operations)
    char const* backend_get_name(ggml_backend_t)
    {
        return "Tensix";
    }

    void backend_free(ggml_backend_t backend)
    {
        delete backend;
    }

    // Operations that only describe another view of their source: nothing to
    // run, their data pointer is set by ggml already.
    bool is_view(ggml_tensor const* node)
    {
        switch (node->op)
        {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;
        default:
            return false;
        }
    }

    ggml_status backend_graph_compute(ggml_backend_t backend, ggml_cgraph* graph)
    {
        auto* const engine =
            static_cast<device_context*>(backend->device->context)->get();
        if (engine == nullptr)
            return GGML_STATUS_FAILED;

        // Start every operation of the split, then wait once: on the card,
        // all of them go into the command queue and run while this waits.
        // The engine may take several nodes as one operation.
        // A failure still waits for what was queued, which also drops what
        // the engine remembers of the split (positions, the mask).
        auto const failed = [&] {
            try
            {
                engine->finish();
            }
            catch (std::exception const& e)
            {
                GGML_LOG_ERROR("ggml-tensix: %s\n", e.what());
            }
            return GGML_STATUS_FAILED;
        };
        zone const all("tensix: graph");
        doing const graph_work(work::preparing);
        stopwatch const watch;
        try
        {
            for (int i = 0; i < graph->n_nodes;)
            {
                ggml_tensor* const node = graph->nodes[i];
                if (is_view(node) || ggml_is_empty(node) || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0)
                {
                    ++i;
                    continue;
                }
                if (!engine->supports(node))
                {
                    GGML_LOG_ERROR("ggml-tensix: got %s, which it doesn't support\n",
                        ggml_op_desc(node));
                    return failed();
                }
                zone const one(ggml_op_desc(node));
                i += engine->start(graph, i);
            }
            engine->finish();
            if (log_times())
                GGML_LOG_DEBUG("ggml-tensix: graph of %d nodes in %.3f ms\n", graph->n_nodes, watch.ms());
        }
        catch (std::exception const& e)
        {
            GGML_LOG_ERROR("ggml-tensix: %s\n", e.what());
            return failed();
        }
        return GGML_STATUS_SUCCESS;
    }

    ggml_backend_i const backend_interface = {
        /* .get_name                = */ backend_get_name,
        /* .free                    = */ backend_free,
        /* .set_tensor_async        = */ nullptr,
        /* .get_tensor_async        = */ nullptr,
        /* .set_tensor_2d_async     = */ nullptr,
        /* .get_tensor_2d_async     = */ nullptr,
        /* .cpy_tensor_async        = */ nullptr,
        /* .synchronize             = */ nullptr,
        /* .graph_plan_create       = */ nullptr,
        /* .graph_plan_free         = */ nullptr,
        /* .graph_plan_update       = */ nullptr,
        /* .graph_plan_compute      = */ nullptr,
        /* .graph_compute           = */ backend_graph_compute,
        /* .event_record            = */ nullptr,
        /* .event_wait              = */ nullptr,
        /* .graph_optimize          = */ nullptr,
    };

    ggml_guid_t backend_guid()
    {
        static ggml_guid guid = {0x54, 0x65, 0x6e, 0x73, 0x69, 0x78, 0x2d, 0x42,
            0x48, 0x2d, 0x68, 0x70, 0x78, 0x2d, 0x30, 0x31};
        return &guid;
    }

    ///////////////////////////////////////////////////////////////////////////
    // The device
    char const* device_get_name(ggml_backend_dev_t)
    {
        return "Tensix";
    }

    // Doesn't make the engine: ggml's registry logs the descriptions in debug
    // builds while it is made itself, and the emulated engine needs the
    // registry for the CPU backend.
    char const* device_get_description(ggml_backend_dev_t dev)
    {
        auto* const context = static_cast<device_context*>(dev->context);
        return context->description.load(std::memory_order_acquire);
    }

    void device_get_memory(ggml_backend_dev_t dev, size_t* free, size_t* total)
    {
        auto* const engine = static_cast<device_context*>(dev->context)->get();
        *free = engine ? engine->memory_free() : 0;
        *total = engine ? engine->memory_total() : 0;
    }

    // enum: ggml has a function of the same name
    enum ggml_backend_dev_type device_get_type(ggml_backend_dev_t)
    {
        return GGML_BACKEND_DEVICE_TYPE_GPU;
    }

    void device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props* props)
    {
        // makes the engine, which the description then tells about
        device_get_memory(dev, &props->memory_free, &props->memory_total);
        props->name = device_get_name(dev);
        props->description = device_get_description(dev);
        props->type = device_get_type(dev);
        props->device_id = nullptr;    // not a PCI device seen from here
        props->caps = {
            /* .async                 = */ false,
            /* .host_buffer           = */ false,
            /* .buffer_from_host_ptr  = */ false,
            /* .events                = */ false,
            /* .mmap_support          = */ false,
            /* .fast_async_host_input = */ false,
        };
    }

    ggml_backend_buffer_type_t device_get_buffer_type(ggml_backend_dev_t dev);

    ggml_backend_t device_init_backend(ggml_backend_dev_t dev, char const*)
    {
        if (static_cast<device_context*>(dev->context)->get() == nullptr)
            return nullptr;
        return new ggml_backend{
            /* .guid    = */ backend_guid(),
            /* .iface   = */ backend_interface,
            /* .device  = */ dev,
            /* .context = */ nullptr,
        };
    }

    bool device_supports_op(ggml_backend_dev_t dev, ggml_tensor const* op)
    {
        // Operations without rows, too: a part of a prompt that asks for no
        // logits has an output layer of zero rows. Declined, it would go to
        // the CPU, and the scheduler would copy its weights back for it.
        if (is_view(op) || ggml_is_empty(op))
            return true;
        auto* const engine = static_cast<device_context*>(dev->context)->get();
        if (engine == nullptr || !engine->supports(op))
            return false;
        // the inputs have to be in the card's memory already, or ggml copies
        // them there: both work, see supports_buft
        return true;
    }

    bool device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft)
    {
        return buft == device_get_buffer_type(dev);
    }

    // Operations whose weights are in another buffer: only worth moving to
    // the card if it pays for copying the weights, which it doesn't yet.
    bool device_offload_op(ggml_backend_dev_t, ggml_tensor const*)
    {
        return false;
    }

    ggml_backend_device_i const device_interface = {
        /* .get_name             = */ device_get_name,
        /* .get_description      = */ device_get_description,
        /* .get_memory           = */ device_get_memory,
        /* .get_type             = */ device_get_type,
        /* .get_props            = */ device_get_props,
        /* .init_backend         = */ device_init_backend,
        /* .get_buffer_type      = */ device_get_buffer_type,
        /* .get_host_buffer_type = */ nullptr,
        /* .buffer_from_host_ptr = */ nullptr,
        /* .supports_op          = */ device_supports_op,
        /* .supports_buft        = */ device_supports_buft,
        /* .offload_op           = */ device_offload_op,
        /* .event_new            = */ nullptr,
        /* .event_free           = */ nullptr,
        /* .event_synchronize    = */ nullptr,
    };

    ///////////////////////////////////////////////////////////////////////////
    // The registry
    char const* reg_get_name(ggml_backend_reg_t)
    {
        return "Tensix";
    }

    // no device if GGML_TENSIX_ENGINE names no known engine (as a GPU
    // backend on a machine without a GPU: the layers then stay on the CPU).
    // Only the name is checked: starting the engine here would recurse, as
    // the emulated engine itself looks up the CPU device.
    size_t reg_get_device_count(ggml_backend_reg_t)
    {
        return ggml_tensix::engine_known() ? 1 : 0;
    }

    ggml_backend_dev_t reg_get_device(ggml_backend_reg_t reg, size_t index);

    // The tiles of a KV cache and of weights, see ggml-tensix.h. A tensor of
    // another backend has none.
    bool is_ours(ggml_tensor const* t)
    {
        return t->buffer != nullptr && t->buffer->iface.set_tensor == buffer_set_tensor;
    }
    size_t cache_row_size(ggml_tensor const* cache)
    {
        return is_ours(cache) ? engine_of(cache->buffer).cache_row_size(cache) : 0;
    }
    // Calls f; an exception mustn't get into a C interface
    template <typename F>
    bool copy_note(ggml_backend_dev_t device, F&& f)
    {
        try
        {
            if (device == nullptr || device->context != &the_device_context())
                throw std::runtime_error("this isn't a device of this backend");
            ggml_tensix::engine* const engine = the_device_context().get();
            if (engine == nullptr)
                throw std::runtime_error(the_device_context().error);
            f(*engine);
            return true;
        }
        catch (std::exception const& e)
        {
            GGML_LOG_ERROR("ggml-tensix: the note: %s\n", e.what());
            return false;
        }
    }
    bool get_note(ggml_backend_dev_t device, void* data)
    {
        return copy_note(device, [&](ggml_tensix::engine& e) { e.read_note(data); });
    }
    bool set_note(ggml_backend_dev_t device, void const* data)
    {
        return copy_note(device, [&](ggml_tensix::engine& e) { e.write_note(data); });
    }

    // Calls f with the engine; an exception mustn't get into a C interface
    template <typename F>
    bool copy_tiles(ggml_tensor const* t, char const* what, F&& f)
    {
        try
        {
            if (!is_ours(t))
                throw std::runtime_error(std::string(t->name) + " isn't in the memory of this backend");
            zone const z("tensix: copy tiles");
            stopwatch const watch;
            f(engine_of(t->buffer));
            ggml_tensix::all_times().add_copy(std::int64_t(watch.ms() * 1e6));
            if (log_times())
                GGML_LOG_DEBUG("ggml-tensix: %s tiles in %.3f ms (%s)\n", what, watch.ms(), t->name);
            return true;
        }
        catch (std::exception const& e)
        {
            GGML_LOG_ERROR("ggml-tensix: copying tiles: %s\n", e.what());
            return false;
        }
    }
    bool get_cache_tiles(ggml_tensor const* cache, size_t stream, size_t first, size_t cells, void* data)
    {
        return copy_tiles(cache, "read",
            [&](ggml_tensix::engine& e) { e.read_cache_tiles(cache, stream, first, cells, data); });
    }
    bool set_cache_tiles(ggml_tensor const* cache, size_t stream, size_t first, size_t cells, void const* data)
    {
        return copy_tiles(cache, "wrote",
            [&](ggml_tensix::engine& e) { e.write_cache_tiles(cache, stream, first, cells, data); });
    }

    size_t weight_tiles_size(ggml_tensor const* weight, size_t* page_size)
    {
        auto const size = is_ours(weight) ? engine_of(weight->buffer).weight_tiles_size(weight) :
                                            ggml_tensix::engine::tiles_size{};
        if (page_size != nullptr)
            *page_size = size.page;
        return size.all;
    }
    bool weight_place(ggml_tensor const* weight, ggml_backend_tensix_place* place)
    {
        return is_ours(weight) && engine_of(weight->buffer).weight_place(weight, *place);
    }
    size_t tensors_of_buffer(ggml_tensor const* tensor, ggml_tensor const** tensors, size_t n)
    {
        if (!is_ours(tensor))
            return 0;
        auto const& all = context_of(tensor->buffer).tensors;
        std::copy_n(all.begin(), std::min(n, all.size()), tensors);
        return all.size();
    }
    bool get_weight_tiles(ggml_tensor const* weight, size_t offset, size_t size, void* data)
    {
        return copy_tiles(
            weight, "read", [&](ggml_tensix::engine& e) { e.read_weight_tiles(weight, offset, size, data); });
    }
    bool set_weight_tiles(ggml_tensor const* weight, size_t offset, size_t size, void const* data)
    {
        return copy_tiles(
            weight, "wrote", [&](ggml_tensix::engine& e) { e.write_weight_tiles(weight, offset, size, data); });
    }

    bool get_times(ggml_backend_dev_t device, ggml_backend_tensix_times* times)
    {
        if (device == nullptr || device->context != &the_device_context())
            return false;
        ggml_tensix::work_times const& all = ggml_tensix::all_times();
        times->preparing_ns = all.ns(work::preparing);
        times->sending_ns = all.ns(work::sending);
        times->waiting_ns = all.ns(work::waiting);
        times->reading_ns = all.ns(work::reading);
        times->on_host_ns = all.ns(work::on_host);
        times->copying_ns = all.ns(work::copying);
        times->graphs = all.times_begun(work::preparing);
        times->lists = all.lists();
        times->singles = all.singles();
        times->on_host = all.times_begun(work::on_host);
        times->copies = all.times_begun(work::copying);
        return true;
    }

    void* reg_get_proc_address(ggml_backend_reg_t, char const* name)
    {
        // typed first, so that a signature that differs from the header's
        // doesn't compile
        static ggml_backend_tensix_cache_row_size_t const row_size = cache_row_size;
        static ggml_backend_tensix_get_cache_tiles_t const get = get_cache_tiles;
        static ggml_backend_tensix_set_cache_tiles_t const set = set_cache_tiles;
        if (std::strcmp(name, "ggml_backend_tensix_cache_row_size") == 0)
            return reinterpret_cast<void*>(row_size);
        if (std::strcmp(name, "ggml_backend_tensix_get_cache_tiles") == 0)
            return reinterpret_cast<void*>(get);
        if (std::strcmp(name, "ggml_backend_tensix_set_cache_tiles") == 0)
            return reinterpret_cast<void*>(set);

        static ggml_backend_tensix_weight_tiles_size_t const weight_size = weight_tiles_size;
        static ggml_backend_tensix_get_weight_tiles_t const get_weight = get_weight_tiles;
        static ggml_backend_tensix_set_weight_tiles_t const set_weight = set_weight_tiles;
        if (std::strcmp(name, "ggml_backend_tensix_weight_tiles_size") == 0)
            return reinterpret_cast<void*>(weight_size);
        if (std::strcmp(name, "ggml_backend_tensix_get_weight_tiles") == 0)
            return reinterpret_cast<void*>(get_weight);
        if (std::strcmp(name, "ggml_backend_tensix_set_weight_tiles") == 0)
            return reinterpret_cast<void*>(set_weight);

        static ggml_backend_tensix_weight_place_t const place = weight_place;
        static ggml_backend_tensix_tensors_of_buffer_t const tensors = tensors_of_buffer;
        if (std::strcmp(name, "ggml_backend_tensix_weight_place") == 0)
            return reinterpret_cast<void*>(place);
        if (std::strcmp(name, "ggml_backend_tensix_tensors_of_buffer") == 0)
            return reinterpret_cast<void*>(tensors);

        static ggml_backend_tensix_get_note_t const note = get_note;
        static ggml_backend_tensix_set_note_t const new_note = set_note;
        if (std::strcmp(name, "ggml_backend_tensix_get_note") == 0)
            return reinterpret_cast<void*>(note);
        if (std::strcmp(name, "ggml_backend_tensix_set_note") == 0)
            return reinterpret_cast<void*>(new_note);

        static ggml_backend_tensix_get_times_t const times = get_times;
        if (std::strcmp(name, "ggml_backend_tensix_get_times") == 0)
            return reinterpret_cast<void*>(times);
        return nullptr;
    }

    ggml_backend_reg_i const reg_interface = {
        /* .get_name         = */ reg_get_name,
        /* .get_device_count = */ reg_get_device_count,
        /* .get_device       = */ reg_get_device,
        /* .get_proc_address = */ reg_get_proc_address,
    };

    ggml_backend_reg the_reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ reg_interface,
        /* .context     = */ nullptr,
    };

    ggml_backend_device the_device = {
        /* .iface   = */ device_interface,
        /* .reg     = */ &the_reg,
        /* .context = */ &the_device_context(),
    };

    ggml_backend_buffer_type the_buffer_type = {
        /* .iface   = */ {
            /* .get_name         = */ buft_get_name,
            /* .alloc_buffer     = */ buft_alloc_buffer,
            /* .alloc_buffer_n   = */ nullptr,
            /* .get_alignment    = */ buft_get_alignment,
            /* .get_max_size     = */ buft_get_max_size,
            /* .get_alloc_size   = */ buft_get_alloc_size,
            /* .get_alloc_size_n = */ nullptr,
            /* .is_host          = */ buft_is_host,
        },
        /* .device  = */ &the_device,
        /* .context = */ nullptr,
    };

    ggml_backend_buffer_type_t device_get_buffer_type(ggml_backend_dev_t)
    {
        return &the_buffer_type;
    }

    ggml_backend_dev_t reg_get_device(ggml_backend_reg_t, size_t index)
    {
        GGML_ASSERT(index == 0);
        return &the_device;
    }
}    // namespace

///////////////////////////////////////////////////////////////////////////////
namespace ggml_tensix {

    namespace {
        std::string engine_name()
        {
            char const* const name = std::getenv("GGML_TENSIX_ENGINE");
            return name != nullptr && *name != '\0' ? name : "emulated";
        }
    }    // namespace

    bool engine_known()
    {
        std::string const which = engine_name();
#ifdef GGML_TENSIX_REPLAY
        if (which == "replay")
            return true;
#endif
        return which == "emulated";
    }

    std::unique_ptr<engine> make_engine(std::string& error)
    {
        std::string const which = engine_name();
        try
        {
            if (which == "emulated")
                return make_emulated_engine();
#ifdef GGML_TENSIX_REPLAY
            if (which == "replay")
                return make_replay_engine();
#endif
            error = "unknown engine \"" + which + "\" (GGML_TENSIX_ENGINE)";
        }
        catch (std::exception const& e)
        {
            error = e.what();
        }
        return nullptr;
    }
}    // namespace ggml_tensix

///////////////////////////////////////////////////////////////////////////////
ggml_backend_t ggml_backend_tensix_init(void)
{
    return device_init_backend(&the_device, nullptr);
}

bool ggml_backend_is_tensix(ggml_backend_t backend)
{
    return backend != nullptr && ggml_guid_matches(backend->guid, backend_guid());
}

ggml_backend_reg_t ggml_backend_tensix_reg(void)
{
    return &the_reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_tensix_reg)
