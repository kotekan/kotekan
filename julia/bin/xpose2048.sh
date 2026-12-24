#!/bin/bash

# This script generates the Julia-based CUDA transpose kernels: xpose2048 for CHIME and xpose256
# for HIRAX.
# Run it from the kotekan base directory like ./julia/bin/xpose2048.sh

set -euxo pipefail

scriptdir=$(dirname "$0")
cd "$scriptdir/.."

kernels='xpose2048_chime xpose256_hirax128'

mkdir -p output

# Delete previous output (so that we don't accidentally re-use it)
for kernel in ${kernels}; do
    rm -f output/${kernel}.cxx
    rm -f output/${kernel}.jl
    rm -f output/${kernel}.ptx
    rm -f output/${kernel}.sass
    rm -f output/${kernel}.yaml
    rm -f ../lib/cuda/generated/cudaTranspose${kernel#xpose}.cpp
    rm -f ../lib/cuda/generated/Transpose${kernel#xpose}.jl
    rm -f ../lib/cuda/generated/Transpose${kernel#xpose}.ptx
    rm -f ../lib/cuda/generated/Transpose${kernel#xpose}.yaml
done

# Generate kernel
for kernel in ${kernels}; do
    julia --project=@. --optimize kernels/${kernel}.jl 2>&1 | tee output/${kernel}.out &
done
wait

# Check whether kernels were generated
for kernel in ${kernels}; do
    test -f output/${kernel}.cxx
    test -f output/${kernel}.jl
    test -f output/${kernel}.ptx
    test -f output/${kernel}.sass
    test -f output/${kernel}.yaml
done

# Format generated C++ code
for kernel in ${kernels}; do
    clang-format-18 -i output/${kernel}.cxx &
done

# Format generated Julia code
for kernel in ${kernels}; do
    julia --project=@. --eval 'using JuliaFormatter; JuliaFormatter.format_file("'output/${kernel}.jl'")' &
done
wait

# Copy kernels into Kotekan
for kernel in ${kernels}; do
    cp output/${kernel}.cxx ../lib/cuda/generated/cudaTranspose${kernel#xpose}.cpp
    cp output/${kernel}.jl ../lib/cuda/generated/Transpose${kernel#xpose}.jl
    cp output/${kernel}.ptx ../lib/cuda/generated/Transpose${kernel#xpose}.ptx
    cp output/${kernel}.yaml ../lib/cuda/generated/Transpose${kernel#xpose}.yaml
done
