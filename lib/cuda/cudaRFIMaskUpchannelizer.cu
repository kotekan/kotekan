// RFI mask upchannelizer kernel for an A40 GPU (sm_86).
//
// See cudaRFIMaskUpchannelizer.hpp for the public launcher API.

#include "cudaRFIMaskUpchannelizer.hpp"

#include "upchannelizeReference.hpp" // for upchan_default_num_taps

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace {

// Number of `uint64` per row and frequency (a row holds 1024 time samples)
constexpr int words_per_row = 1024 / 64;

// Whether input bits [t0, t0 + n) of input channel `f` are all set
__device__ inline bool all_bits_set(const std::uint64_t* const rfi_mask,
                                    const std::ptrdiff_t num_frequencies_in, const std::ptrdiff_t f,
                                    const std::ptrdiff_t ringbuf_size_in,
                                    const std::ptrdiff_t ringbuf_pos_in, const std::ptrdiff_t t0,
                                    const std::ptrdiff_t n) {
    for (std::ptrdiff_t t = t0; t < t0 + n;) {
        const std::ptrdiff_t phys = (ringbuf_pos_in + t / 1024) % ringbuf_size_in;
        const std::uint64_t word =
            rfi_mask[(phys * num_frequencies_in + f) * words_per_row + t % 1024 / 64];
        const int bit = int(t % 64);
        const int take = int(t0 + n - t < 64 - bit ? t0 + n - t : 64 - bit);
        const std::uint64_t mask =
            (take == 64 ? ~std::uint64_t(0) : (std::uint64_t(1) << take) - 1) << bit;
        if ((word & mask) != mask)
            return false;
        t += take;
    }
    return true;
}

// Each thread produces one output `uint64` (64 output bits) of one coarse channel and writes it
// to that channel's `U` fine channels.
__global__ void upchannelize_rfi_mask(std::uint64_t* __restrict__ const rfi_mask_U,
                                      const std::uint64_t* __restrict__ const rfi_mask,
                                      const std::ptrdiff_t num_frequencies_in,
                                      const std::ptrdiff_t num_frequencies_out, const int Fmin,
                                      const int Fmax, const std::ptrdiff_t num_rows_out,
                                      const std::ptrdiff_t ringbuf_size_in,
                                      const std::ptrdiff_t ringbuf_pos_in, const int bit_offset_in,
                                      const std::ptrdiff_t ringbuf_size_out,
                                      const std::ptrdiff_t ringbuf_pos_out, const int U) {
    constexpr int M = kotekan::upchan_default_num_taps;

    const std::ptrdiff_t idx = std::ptrdiff_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::ptrdiff_t nf = Fmax - Fmin;
    if (idx >= num_rows_out * nf * words_per_row)
        return;
    const int q = int(idx % words_per_row);
    const std::ptrdiff_t f = idx / words_per_row % nf;
    const std::ptrdiff_t o = idx / words_per_row / nf;

    std::uint64_t out_word = 0;
    for (int j = 0; j < 64; ++j) {
        const std::ptrdiff_t tbar = (o * words_per_row + q) * 64 + j;
        const bool bit = all_bits_set(rfi_mask, num_frequencies_in, Fmin + f, ringbuf_size_in,
                                      ringbuf_pos_in, bit_offset_in + tbar * U, M * U);
        out_word |= std::uint64_t(bit) << j;
    }

    const std::ptrdiff_t phys = (ringbuf_pos_out + o) % ringbuf_size_out;
    for (int u = 0; u < U; ++u)
        rfi_mask_U[(phys * num_frequencies_out + f * U + u) * words_per_row + q] = out_word;
}

} // namespace

void launch_upchannelize_rfi_mask(std::uint64_t* const rfi_mask_U,
                                  const std::uint64_t* const rfi_mask,
                                  const std::ptrdiff_t num_frequencies_in,
                                  const std::ptrdiff_t num_frequencies_out, const int Fmin,
                                  const int Fmax, const std::ptrdiff_t num_rows_out,
                                  const std::ptrdiff_t ringbuf_size_in,
                                  const std::ptrdiff_t ringbuf_pos_in, const int bit_offset_in,
                                  const std::ptrdiff_t ringbuf_size_out,
                                  const std::ptrdiff_t ringbuf_pos_out, const int U,
                                  const cudaStream_t stream) {
    assert(rfi_mask_U);
    assert(rfi_mask);
    assert(0 <= Fmin && Fmin <= Fmax && Fmax <= num_frequencies_in);
    assert(U >= 1);
    assert(std::ptrdiff_t(Fmax - Fmin) * U <= num_frequencies_out);
    assert(ringbuf_size_in > 0 && ringbuf_pos_in >= 0);
    assert(ringbuf_size_out > 0 && ringbuf_pos_out >= 0);
    assert(0 <= bit_offset_in && bit_offset_in < 1024);

    const std::ptrdiff_t num_threads = num_rows_out * (Fmax - Fmin) * words_per_row;
    if (num_threads <= 0)
        return;
    const int threads_per_block = 256;
    const std::ptrdiff_t num_blocks = (num_threads + threads_per_block - 1) / threads_per_block;
    upchannelize_rfi_mask<<<num_blocks, threads_per_block, 0, stream>>>(
        rfi_mask_U, rfi_mask, num_frequencies_in, num_frequencies_out, Fmin, Fmax, num_rows_out,
        ringbuf_size_in, ringbuf_pos_in, bit_offset_in, ringbuf_size_out, ringbuf_pos_out, U);
}

void cpu_upchannelize_rfi_mask(std::uint64_t* const rfi_mask_U, const std::uint64_t* const rfi_mask,
                               const std::ptrdiff_t num_frequencies_in,
                               const std::ptrdiff_t num_frequencies_out, const int Fmin,
                               const int Fmax, const std::ptrdiff_t num_rows_out,
                               const std::ptrdiff_t ringbuf_size_in,
                               const std::ptrdiff_t ringbuf_pos_in, const int bit_offset_in,
                               const std::ptrdiff_t ringbuf_size_out,
                               const std::ptrdiff_t ringbuf_pos_out, const int U) {
    assert(rfi_mask_U);
    assert(rfi_mask);
    assert(0 <= Fmin && Fmin <= Fmax && Fmax <= num_frequencies_in);
    assert(U >= 1);
    assert(std::ptrdiff_t(Fmax - Fmin) * U <= num_frequencies_out);
    assert(0 <= bit_offset_in && bit_offset_in < 1024);

    constexpr int M = kotekan::upchan_default_num_taps;

    // Input bit `t` (logical time) of input channel `f`
    const auto in_bit = [&](const std::ptrdiff_t t, const std::ptrdiff_t f) {
        const std::ptrdiff_t phys = (ringbuf_pos_in + t / 1024) % ringbuf_size_in;
        const std::uint8_t byte = reinterpret_cast<const std::uint8_t*>(
            rfi_mask)[(phys * num_frequencies_in + f) * 128 + t % 1024 / 8];
        return (byte >> (t % 8)) & 1;
    };

    for (std::ptrdiff_t o = 0; o < num_rows_out; ++o) {
        const std::ptrdiff_t phys = (ringbuf_pos_out + o) % ringbuf_size_out;
        for (int f = Fmin; f < Fmax; ++f) {
            for (int tlo = 0; tlo < 1024; ++tlo) {
                const std::ptrdiff_t tbar = o * 1024 + tlo;
                int bit = 1;
                const std::ptrdiff_t t0 = bit_offset_in + tbar * U;
                for (std::ptrdiff_t t = t0; t < t0 + std::ptrdiff_t(M) * U; ++t)
                    bit &= in_bit(t, f);
                for (int u = 0; u < U; ++u) {
                    std::uint8_t& byte = reinterpret_cast<std::uint8_t*>(
                        rfi_mask_U)[(phys * num_frequencies_out + (f - Fmin) * U + u) * 128
                                    + tlo / 8];
                    byte = std::uint8_t((byte & ~(1 << (tlo % 8))) | (bit << (tlo % 8)));
                }
            }
        }
    }
}
