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

ggml_add_backend_library(ggml-tensix
                         ggml-tensix.cpp
                         memory.hpp
                         emulated.cpp
                        )

if (GGML_TENSIX_REPLAY)
    message(STATUS "Tensix backend: the emulated and the replay engine")

    find_package(tt_metal_replay REQUIRED)

    target_sources(ggml-tensix PRIVATE
                   replay.cpp
                   bundle.hpp
                   chip.hpp
                   layout.hpp
                  )

    # tt_metal_replay's headers are C++20
    target_compile_features(ggml-tensix PRIVATE cxx_std_20)
    target_compile_definitions(ggml-tensix PRIVATE GGML_TENSIX_REPLAY)
    target_link_libraries(ggml-tensix PRIVATE TT::Metalium::Replay ${CMAKE_DL_LIBS})
else()
    message(STATUS "Tensix backend: the emulated engine")
endif()
