# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: MIT

# The Tensix backend. So far only its emulated engine, which needs nothing
# but the C++ standard library; the engine that replays command lists on the
# card will add HPX's async_tensix module here.

message(STATUS "Tensix backend: the emulated engine")

ggml_add_backend_library(ggml-tensix
                         ggml-tensix.cpp
                         memory.hpp
                         emulated.cpp
                        )
