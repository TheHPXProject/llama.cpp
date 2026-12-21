# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# A build environment for projects that use the HPX engine of llama.cpp
# (tools/hpx-continuous-batch-gate), for instance in their CI:
#
# * HPX, built from TheHPXProject/hpx at HPX_REF, with the distributed runtime,
#   the TCP parcelport and supervision (which projects use to watch localities
#   that come and go), installed into /opt/hpx (hpxrun.py in /opt/hpx/bin)
# * llama.cpp from the build context with the HPX engine, installed into
#   /opt/llama-hpx-engine; find_package(llama-hpx-engine) gives the engine
#
# Both prefixes are in CMAKE_PREFIX_PATH, so that find_package() finds them
# without further hints. No model files are included.
#
# Built by .github/workflows/hpx-engine-image.yml, from the root of the
# repository:
#
#   docker build -f .devops/hpx-engine.Dockerfile --build-arg HPX_REF=master .

ARG BASE_IMAGE=stellargroup/build_env:17

# HPX alone is a stage of its own, so that its build can be cached apart from
# that of llama.cpp
FROM ${BASE_IMAGE} AS hpx

# a branch, a tag or a commit of TheHPXProject/hpx
ARG HPX_REF=master
ARG HPX_REPOSITORY=https://github.com/TheHPXProject/hpx.git

# the number of parallel compile jobs; HPX needs about 2 GB per job
ARG BUILD_JOBS=4

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# hpxrun.py needs Python 3; install it if the base image doesn't have it
RUN if ! command -v python3 > /dev/null; then \
        apt-get update \
        && apt-get install -y --no-install-recommends python3 \
        && rm -rf /var/lib/apt/lists/*; \
    fi

# HPX. Fetching a single commit works for branches, tags and commits alike.
# The system allocator keeps the image free of further dependencies, and Asio
# is fetched as the base image doesn't have it.
RUN git init -q /tmp/hpx \
    && git -C /tmp/hpx fetch -q --depth 1 "${HPX_REPOSITORY}" "${HPX_REF}" \
    && git -C /tmp/hpx checkout -q FETCH_HEAD \
    && git -C /tmp/hpx log -1 --format='HPX %H %s' \
    && cmake -S /tmp/hpx -B /tmp/hpx-build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/opt/hpx \
        -DCMAKE_INSTALL_LIBDIR=lib \
        -DHPX_WITH_DISTRIBUTED_RUNTIME=ON \
        -DHPX_WITH_NETWORKING=ON \
        -DHPX_WITH_PARCELPORT_TCP=ON \
        -DHPX_WITH_SUPERVISION=ON \
        -DHPX_WITH_FETCH_ASIO=ON \
        -DHPX_WITH_MALLOC=system \
        -DHPX_WITH_EXAMPLES=OFF \
        -DHPX_WITH_TESTS=OFF \
    && cmake --build /tmp/hpx-build -j "${BUILD_JOBS}" \
    && cmake --install /tmp/hpx-build \
    && git -C /tmp/hpx rev-parse HEAD > /opt/hpx/HPX_COMMIT \
    && rm -rf /tmp/hpx /tmp/hpx-build

FROM hpx AS engine

# llama.cpp with the HPX engine, from the build context, which is mounted only
# for this step so that the sources don't end up in the image. The libraries
# are shared, as the package of the engine expects. GGML_NATIVE=OFF: the image
# runs on other machines than the one it was built on. The unified binary
# (app/) needs the server, which isn't built.
# GGML_HPX: the compute threads of the CPU backend are HPX threads, so that
# they share the cores with the rest of the program instead of competing.
RUN --mount=type=bind,source=.,target=/src/llama.cpp \
    cmake -S /src/llama.cpp -B /tmp/llama-build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/opt/llama-hpx-engine \
        -DCMAKE_INSTALL_LIBDIR=lib \
        -DHPX_DIR=/opt/hpx/lib/cmake/HPX \
        -DBUILD_SHARED_LIBS=ON \
        -DGGML_NATIVE=OFF \
        -DLLAMA_BUILD_COMMON=ON \
        -DLLAMA_BUILD_TOOLS=ON \
        -DLLAMA_TOOLS_INSTALL=ON \
        -DLLAMA_BUILD_HPX_CONTINUOUS_BATCH_GATE=ON \
        -DLLAMA_BUILD_SERVER=OFF \
        -DLLAMA_BUILD_APP=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_OPENSSL=OFF \
        -DGGML_OPENMP=OFF \
        -DGGML_HPX=ON \
    && cmake --build /tmp/llama-build -j "${BUILD_JOBS}" \
    && cmake --install /tmp/llama-build \
    && rm -rf /tmp/llama-build

# the libraries of both prefixes are found at run time without RPATH, and
# hpxrun.py is in the PATH
RUN printf '%s\n' /opt/hpx/lib /opt/llama-hpx-engine/lib \
        > /etc/ld.so.conf.d/hpx-llama.conf \
    && ldconfig

ENV CMAKE_PREFIX_PATH=/opt/hpx:/opt/llama-hpx-engine
ENV PATH=/opt/hpx/bin:/opt/llama-hpx-engine/bin:${PATH}
