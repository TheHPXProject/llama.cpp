# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: MIT

# The Tensix backend. Its emulated engine needs nothing but the C++ standard
# library and is always built.
#
# With GGML_TENSIX_REPLAY also its replay engine, which replays tt-metal's
# recordings with tt_metal_replay (TheHPXProject/tt-metal, tt_metal/replay,
# built on its own and installed: find_package(tt_metal_replay)). Nothing else
# of tt-metal: the chip is reached through a library loaded at run time
# (chip.hpp).
#
# With GGML_TENSIX_NODE also that library for programs on the card's own CPUs,
# ggml-tensix-node. It needs HPX built with TheHPXProject/hpx-blackhole-modules
# and HPX_TENSIX_WITH_REPLAY=ON, and the same tt_metal_replay. Programs that run
# on HPX need GGML_HPX, too: without it the backend converts the weights with
# threads of its own, which share one core if an HPX thread starts them.

# The emulated engine calls ggml, which itself links to this library: the
# linkers of Windows and macOS refuse that in shared libraries. On Windows
# llama-tensix-weights couldn't link either, as it uses an internal function of
# llama.
if (BUILD_SHARED_LIBS AND (WIN32 OR APPLE))
    message(FATAL_ERROR "GGML_TENSIX needs BUILD_SHARED_LIBS=OFF on Windows and macOS")
endif()

ggml_add_backend_library(ggml-tensix
                         ggml-tensix.cpp
                         locks.hpp
                         memory.hpp
                         times.hpp
                         zones.hpp
                         emulated.cpp
                        )

# its loops on HPX's threads, as those of the CPU backend, and HPX's locks
if (GGML_HPX)
    if (NOT TARGET HPX::hpx)
        find_package(HPX REQUIRED)
    endif()

    target_compile_definitions(ggml-tensix PRIVATE GGML_TENSIX_HPX)
    target_link_libraries(ggml-tensix PRIVATE HPX::hpx)
endif()

if (GGML_TENSIX_REPLAY)
    message(STATUS "Tensix backend: the emulated and the replay engine")

    find_package(tt_metal_replay REQUIRED)

    target_sources(ggml-tensix PRIVATE
                   replay.cpp
                   bundle.hpp
                   card_wait.hpp
                   chip.hpp
                   layout.hpp
                   parallel.cpp
                   parallel.hpp
                   program_zones.hpp
                   weights.cpp
                   weights.hpp
                  )

    # tt_metal_replay's headers are C++20
    target_compile_features(ggml-tensix PRIVATE cxx_std_20)
    target_compile_definitions(ggml-tensix PRIVATE GGML_TENSIX_REPLAY)
    target_link_libraries(ggml-tensix PRIVATE TT::Metalium::Replay ${CMAKE_DL_LIBS})

    if (GGML_TENSIX_NODE)
        message(STATUS "Tensix backend: the chip for programs on the card's CPUs")

        if (NOT TARGET HPX::hpx)
            find_package(HPX REQUIRED)
        endif()

        # loaded with dlopen(), never linked
        add_library(ggml-tensix-node MODULE
                    node_chip.cpp
                    chip.hpp
                    handover_file.hpp
                    locks.hpp
                    zones.hpp
                   )
        # this library always has HPX, whatever GGML_HPX is
        target_compile_definitions(ggml-tensix-node PRIVATE GGML_TENSIX_HPX)
        target_compile_features(ggml-tensix-node PRIVATE cxx_std_20)
        target_link_libraries(ggml-tensix-node PRIVATE HPX::hpx TT::Metalium::Replay)
        install(TARGETS ggml-tensix-node LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
    endif()
elseif (GGML_TENSIX_NODE)
    message(FATAL_ERROR "GGML_TENSIX_NODE needs GGML_TENSIX_REPLAY=ON")
else()
    message(STATUS "Tensix backend: the emulated engine")
endif()
