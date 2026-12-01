// Power of the baseband beams, averaged in time.
//
// See cudaBasebandBeamPower.hpp for the public launcher API.

#include "cudaBasebandBeamPower.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace {

// The largest number of output bins per frame: one per 64 samples of a 32768-sample frame
constexpr int max_num_outputs = 512;

constexpr int threads_per_block = 256;

// |J|^2 of one sample
__host__ __device__ inline std::uint32_t sample_power(const std::uint8_t b) {
    const int re = int(b >> 4) - 8;
    const int im = int(b & 15) - 8;
    return std::uint32_t(re * re + im * im);
}

// 256 times the mean of `sum` over `count` samples of one polarization, times 2 for the two
// polarizations; 0 for no samples
__host__ __device__ inline std::uint16_t scaled_mean(const std::uint64_t sum,
                                                     const std::uint64_t count) {
    if (count == 0)
        return 0;
    const std::uint64_t value = (512 * sum + count / 2) / count;
    return std::uint16_t(value < 65535 ? value : 65535);
}

} // namespace

// One block per (beam, frequency); one thread per 64 samples of one polarization at a time
__global__ void bb_power_kernel(std::uint16_t* __restrict__ const power,
                                const std::uint8_t* __restrict__ const J,
                                const std::uint64_t* __restrict__ const bb_pl_mask,
                                const std::ptrdiff_t num_beams, const std::ptrdiff_t num_frequencies,
                                const std::ptrdiff_t num_times,
                                const std::ptrdiff_t num_times_per_output,
                                const std::ptrdiff_t ringbuf_size,
                                const std::ptrdiff_t ringbuf_pos) {
    __shared__ unsigned long long sums[max_num_outputs];
    __shared__ unsigned long long counts[max_num_outputs];

    const std::ptrdiff_t freq = blockIdx.x;
    const std::ptrdiff_t beam = blockIdx.y;
    const std::ptrdiff_t num_rows = num_times / 64;
    const std::ptrdiff_t num_outputs = num_times / num_times_per_output;

    for (std::ptrdiff_t o = threadIdx.x; o < num_outputs; o += blockDim.x) {
        sums[o] = 0;
        counts[o] = 0;
    }
    __syncthreads();

    for (std::ptrdiff_t w = threadIdx.x; w < 2 * num_rows; w += blockDim.x) {
        const std::ptrdiff_t polr = w / num_rows;
        const std::ptrdiff_t row = w % num_rows;
        const std::uint64_t valid =
            bb_pl_mask[(((ringbuf_pos + row) % ringbuf_size) * num_frequencies + freq) * 2 + polr];
        const uint4* const samples = reinterpret_cast<const uint4*>(
            &J[((beam * num_frequencies + freq) * 2 + polr) * num_times + row * 64]);
        std::uint32_t sum = 0;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint4 v = samples[q];
            const std::uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int t = 16 * q + i;
                if ((valid >> t) & 1)
                    sum += sample_power(std::uint8_t(words[i / 4] >> (8 * (i % 4))));
            }
        }
        const std::ptrdiff_t o = row * 64 / num_times_per_output;
        atomicAdd(&sums[o], (unsigned long long)sum);
        atomicAdd(&counts[o], (unsigned long long)__popcll(valid));
    }
    __syncthreads();

    for (std::ptrdiff_t o = threadIdx.x; o < num_outputs; o += blockDim.x)
        power[(o * num_beams + beam) * num_frequencies + freq] = scaled_mean(sums[o], counts[o]);
}

void launch_bb_power(std::uint16_t* const power, const std::uint8_t* const J,
                     const std::uint64_t* const bb_pl_mask, const std::ptrdiff_t num_beams,
                     const std::ptrdiff_t num_frequencies, const std::ptrdiff_t num_times,
                     const std::ptrdiff_t num_times_per_output, const std::ptrdiff_t ringbuf_size,
                     const std::ptrdiff_t ringbuf_pos, const cudaStream_t stream) {
    assert(power);
    assert(J);
    assert(bb_pl_mask);
    assert(num_beams > 0 && num_beams <= 65535); // gridDim.y limit
    assert(num_frequencies > 0);
    assert(num_times_per_output > 0 && num_times_per_output % 64 == 0);
    assert(num_times > 0 && num_times % num_times_per_output == 0);
    assert(num_times / 64 <= max_num_outputs);
    assert(ringbuf_size >= num_times / 64 && 0 <= ringbuf_pos);

    const dim3 nthreads(threads_per_block, 1, 1);
    const dim3 nblocks(num_frequencies, num_beams, 1);
    bb_power_kernel<<<nblocks, nthreads, 0, stream>>>(power, J, bb_pl_mask, num_beams,
                                                      num_frequencies, num_times,
                                                      num_times_per_output, ringbuf_size,
                                                      ringbuf_pos);
}

void cpu_bb_power(std::uint16_t* const power, const std::uint8_t* const J,
                  const std::uint64_t* const bb_pl_mask, const std::ptrdiff_t num_beams,
                  const std::ptrdiff_t num_frequencies, const std::ptrdiff_t num_times,
                  const std::ptrdiff_t num_times_per_output, const std::ptrdiff_t ringbuf_size,
                  const std::ptrdiff_t ringbuf_pos) {
    assert(num_times_per_output > 0 && num_times_per_output % 64 == 0);
    assert(num_times > 0 && num_times % num_times_per_output == 0);
    assert(ringbuf_size >= num_times / 64 && 0 <= ringbuf_pos);

    const std::ptrdiff_t num_outputs = num_times / num_times_per_output;
    for (std::ptrdiff_t beam = 0; beam < num_beams; ++beam)
        for (std::ptrdiff_t freq = 0; freq < num_frequencies; ++freq)
            for (std::ptrdiff_t o = 0; o < num_outputs; ++o) {
                std::uint64_t sum = 0, count = 0;
                for (std::ptrdiff_t polr = 0; polr < 2; ++polr)
                    for (std::ptrdiff_t t = o * num_times_per_output;
                         t < (o + 1) * num_times_per_output; ++t) {
                        const std::ptrdiff_t row = (ringbuf_pos + t / 64) % ringbuf_size;
                        const std::uint64_t valid =
                            bb_pl_mask[(row * num_frequencies + freq) * 2 + polr];
                        if ((valid >> (t % 64)) & 1) {
                            sum += sample_power(
                                J[((beam * num_frequencies + freq) * 2 + polr) * num_times + t]);
                            ++count;
                        }
                    }
                power[(o * num_beams + beam) * num_frequencies + freq] = scaled_mean(sum, count);
            }
}
