# tools/docker/24.04/Dockerfile
# check=skip=UndefinedVar

###################
# Base Docker Image
# From Ubuntu 24.04
###################

ARG BASE_IMAGE=ubuntu:24.04
FROM ${BASE_IMAGE} AS base

#############################################################
# CPU-ONLY IMAGE
# An image without GPU functionality can be built as a target
# from this Dockerfile, i.e. add `--target cpu` when building
# the docker image.
#############################################################

FROM base AS cpu

# So tzdata package doesn't ask for user interaction
ENV DEBIAN_FRONTEND=noninteractive

RUN mkdir -p /code/build
WORKDIR /code/build

# Install any needed packages to run cmake with full CHORD build options
RUN apt-get update && \
    apt-get install -y \
        bison \
        black \
        build-essential \
        ccache \
        clang \
        clang-format \
        cmake \
        coreutils \
        curl \
        doxygen \
        dpdk \
        dpdk-dev \
        file \
        flex \
        g++ \
        gcc \
        gdb \
        git \
        graphviz \
        iwyu \
        libairspy-dev \
        libbladerf-dev \
        libblosc2-dev \
        libboost-filesystem-dev \
        libboost-system-dev \
        libboost-test-dev \
        libbz2-dev \
        libdpdk-dev \
        libevent-dev \
        libfftw3-dev \
        libgdal-dev \
        libhdf5-dev \
        liblapack-dev \
        liblapacke-dev \
        liblz4-dev \
        libnuma-dev \
        libomp-dev \
        libopenblas-dev \
        libssl-dev \
        libstdc++-14-dev \
        libsystemd-dev \
        libxtensor-dev \
        libyaml-cpp-dev \
        lld \
        make \
        pkg-config \
        python3 \
        python3-breathe \
        python3-dev \
        python3-pip \
        python3-sphinx \
        python3-sphinx-rtd-theme \
        python3-venv \
        software-properties-common \
        valgrind \
        wget \
        && \
    apt-get clean && apt-get autoclean && rm -rf /var/lib/apt/lists/*

# Keep pip packages separate from Ubuntu's Python packages.
RUN python3 -m venv /opt/kotekan_env
ENV PATH="/opt/kotekan_env/bin:${PATH}"

# Disable pip caching to keep the image smaller.
ENV PIP_NO_CACHE_DIR=1
RUN python3 -m pip install --upgrade \
        astropy \
        bitshuffle \
        click \
        cmake_format \
        flask \
        flask-cors \
        future \
        h5py \
        hdf5plugin \
        jinja2 \
        mpmath \
        msgpack \
        numpy \
        pkgconfig \
        posix_ipc \
        pytest \
        pytest-cpp \
        pytest-localserver \
        pytest-timeout \
        pytest-xdist \
        requests \
        ruamel.yaml \
        tabulate

# PilotProxy's bundle exporter and Python reference, for the DTV detector tests
# (tests/ci-scripts/pilotproxy). Keep the commit equal to upstream_commit in
# external/pilotproxy/VENDOR.json; the tests check it.
RUN python3 -m pip install \
        "pilot-proxy @ https://github.com/WVURAIL/pilotproxy/archive/0c4f613a22d4fc9f5109b4bed738828a1234ffa1.tar.gz"

# Uncomment this to check what version got installed
# RUN python3 -m pip show <package>
# RUN apt-cache policy <package>

# Install Blaze v3.8.2 for the eigenvalue processes. Pin the cache size: Blaze bakes the build
# host's L3 size into a header and rejects values above 100 MB at compile time.
# 30 MiB matches the per-socket L3 of the CHORD compute nodes.
RUN mkdir src && \
    ( \
        git clone https://bitbucket.org/blaze-lib/blaze.git blaze && \
        cd blaze && \
        git checkout 3156507a4b7a6a9cd413ef87df0a0aa2b1c697d9 && \
        cmake -B cmake-build \
            -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_INSTALL_PREFIX=/usr/local \
            -DBLAZE_CACHE_SIZE_AUTO=OFF \
            -DBLAZE_CACHE_SIZE=31457280 \
            && \
        cmake --build cmake-build --parallel $(nproc) && \
        cmake --install cmake-build && \
    true) && \
    rm -rf src

# Install ASDF (depends on Blosc2)
RUN mkdir src && \
    ( \
        cd src && \
        git clone -n https://github.com/jbmertens/asdf-cxx && \
        cd asdf-cxx && \
        git checkout 13a7112 && \
        cmake -B cmake-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr/local && \
        cmake --build cmake-build --parallel $(nproc) && \
        cmake --install cmake-build && \
    true) && \
    rm -rf src
# Depends on lz4.pc (called liblz4.pc in apt install)
RUN ln -s /usr/lib/x86_64-linux-gnu/pkgconfig/liblz4.pc /usr/local/lib/pkgconfig/lz4.pc

# Install HighFive v3.3.0
RUN mkdir src && \
    ( \
        cd src && \
        git clone https://github.com/highfive-devs/highfive && \
        cd highfive && \
        git checkout be0ddb3d43ce0f53db2d8b1438e819c5a5cb278a && \
        git submodule update --init --recursive && \
        cmake -B cmake-build \
            -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_INSTALL_PREFIX=/usr/local \
            -DHIGHFIVE_UNIT_TESTS=OFF \
            -DHIGHFIVE_EXAMPLES=OFF \
            -DHIGHFIVE_BUILD_DOCS=OFF \
            -DHIGHFIVE_TEST_HALF_FLOAT=ON \
            && \
        cmake --build cmake-build --parallel $(nproc) && \
        cmake --install cmake-build && \
    true) && \
    rm -rf src

# Set ccache to store things sensibly
ENV CCACHE_NOHASHDIR=1
ENV CCACHE_BASEDIR=/code/kotekan/
ENV CCACHE_DIR=/code/kotekan/.ccache/
ENV CCACHE_COMPRESS=1
ENV CCACHE_MAXSIZE=1G

# Set the plugin path so kotekan can find bitshuffle
# Ideally this would be determined dynamically, but for now...
ENV HDF5_PLUGIN_PATH=/opt/kotekan_env/lib/python3.12/site-packages/hdf5plugin/plugins

ENV KOTEKAN_BUILD_DIRNAME=build-2404

# Code is often cloned into /code/kotekan
# Don't worry about permission issues in here
RUN git config --global --add safe.directory /code/kotekan
# Add this to pythonpath
ENV PYTHONPATH=/code/kotekan/python/

# Do nothing when the container launches
CMD ["/bin/bash"]


##############################################################
# INTEL IMAGE
# This image extends the cpu image with the Intel oneAPI
# C/C++ compilers (icx/icpx). It is a separate target (rather
# than part of the cpu image) to keep the cpu and gpu images
# small, i.e. build with `--target intel`.
##############################################################

FROM cpu AS intel

# Add the Intel oneAPI apt repository and install the DPC++/C++
# compilers (icx/icpx), pinned to a specific oneAPI release.
# The gdb-oneapi debugger (~530 MB) is forced in by a hard package
# dependency but is not needed for CI builds, so remove it in the
# same layer to keep the image smaller.
RUN wget -qO /usr/share/keyrings/oneapi-archive-keyring.asc \
        https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB && \
    echo "deb [signed-by=/usr/share/keyrings/oneapi-archive-keyring.asc] https://apt.repos.intel.com/oneapi all main" \
        > /etc/apt/sources.list.d/oneAPI.list && \
    apt-get update && \
    apt-get install -y --no-install-recommends intel-oneapi-compiler-dpcpp-cpp-2026.1 && \
    apt-get clean && apt-get autoclean && rm -rf /var/lib/apt/lists/* && \
    rm -rf /opt/intel/oneapi/debugger

# Make icx/icpx and the Intel runtime libraries available without
# needing to source /opt/intel/oneapi/setvars.sh. The symlinks
# keep the compilers reachable even where the image ENV is not
# propagated (e.g. some CI step runners).
ENV PATH="/opt/intel/oneapi/compiler/latest/bin${PATH:+:${PATH}}"
ENV LD_LIBRARY_PATH="/opt/intel/oneapi/compiler/latest/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
RUN ln -s /opt/intel/oneapi/compiler/latest/bin/icx /usr/local/bin/icx && \
    ln -s /opt/intel/oneapi/compiler/latest/bin/icpx /usr/local/bin/icpx


##############################################################
# GPU IMAGE
# This image extends the cpu image with NVIDIA drivers and the
# CUDA toolkit.
##############################################################

FROM cpu AS gpu

# CUDA / opencl driver installs and packages
RUN mkdir src && \
    ( cd src &&\
        wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb && \
        dpkg -i cuda-keyring_1.1-1_all.deb && \
        apt-get -y update && \
        apt-get install -y cuda-toolkit nvidia-open && \
        apt-get install -y --no-install-recommends libopencl-clang-17-dev opencl-headers ocl-icd-opencl-dev && \
        apt-get clean && rm -rf /var/lib/apt/lists/* && \
    true) && \
    rm -rf src

# Install mathdx for CHIME beamformer
RUN mkdir src && \
    ( \
        cd src && \
        wget https://developer.nvidia.com/downloads/compute/cuFFTDx/redist/cuFFTDx/cuda13/nvidia-mathdx-26.03.0-cuda13.tar.gz && \
        echo "95c274405102f6a263f79eb04447bd7539f66ce649779bd8e225fcb8cc71594d  nvidia-mathdx-26.03.0-cuda13.tar.gz" | sha256sum -c && \
        tar -xzf nvidia-mathdx-26.03.0-cuda13.tar.gz && \
        cd nvidia-mathdx-26.03.0-cuda13 && \
        mv nvidia/mathdx/26.03/include /usr/local/include/mathdx && \
        cp -a nvidia/mathdx/26.03/lib/* /usr/local/lib/ && \
        cp -a nvidia/mathdx/26.03/src/* /usr/local/src/ && \
    true) && \
    rm -rf src

ENV CUDADIR=/usr/local/cuda
ENV PATH="${PATH:+${PATH}:}/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/local/cuda/bin"
ENV LD_LIBRARY_PATH="${CUDADIR}/lib64:/usr/local/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
ENV CPLUS_INCLUDE_PATH="${CUDADIR}/include${CPLUS_INCLUDE_PATH:+:${CPLUS_INCLUDE_PATH}}"
