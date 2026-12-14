// Polarization products of the baseband beams, averaged in time.
//
// See cudaBasebandBeamPower.hpp for the public launcher API.

#include "cudaBasebandBeamPower.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr int threads_per_block = 256;

// The sums of the four products over some samples
struct products {
    std::int32_t v[bb_power_num_products];
};

// Add the products of one sample, X = xr + i xi and Y = yr + i yi
__host__ __device__ inline void add_products(products& sum, const int xr, const int xi,
                                             const int yr, const int yi) {
    sum.v[0] += xr * xr + xi * xi;
    sum.v[1] += yr * yr + yi * yi;
    sum.v[2] += xr * yr + xi * yi;
    sum.v[3] += xi * yr - xr * yi;
}

// Only the two auto-products can use a negative value to mark an empty bin.
__host__ __device__ inline std::int16_t rounded_mean(const std::int64_t sum,
                                                     const std::int64_t count, const int p) {
    if (count == 0)
        return p < 2 ? -1 : 0;
    const std::int64_t magnitude = ((sum < 0 ? -sum : sum) * 2 + count) / (2 * count);
    const std::int64_t value = sum < 0 ? -magnitude : magnitude;
    return std::int16_t(value < -32768 ? -32768 : value > 32767 ? 32767 : value);
}

} // namespace

// One block per (beam, frequency); one thread per 64 samples of both polarizations at a time
__global__ void
bb_power_kernel(std::int16_t* __restrict__ const power, const std::int8_t* __restrict__ const J,
                const std::uint64_t* __restrict__ const bb_pl_mask, const std::ptrdiff_t num_beams,
                const std::ptrdiff_t num_frequencies, const std::ptrdiff_t num_times,
                const std::ptrdiff_t num_times_per_output, const std::ptrdiff_t ringbuf_size,
                const std::ptrdiff_t ringbuf_pos) {
    // The sums are signed, added as two's complement
    __shared__ unsigned long long sums[bb_power_max_num_outputs][bb_power_num_products];
    __shared__ unsigned long long counts[bb_power_max_num_outputs];

    const std::ptrdiff_t freq = blockIdx.x;
    const std::ptrdiff_t beam = blockIdx.y;
    const std::ptrdiff_t num_rows = num_times / 64;
    const std::ptrdiff_t num_outputs = num_times / num_times_per_output;

    for (std::ptrdiff_t o = threadIdx.x; o < num_outputs; o += blockDim.x) {
#pragma unroll
        for (int p = 0; p < bb_power_num_products; ++p)
            sums[o][p] = 0;
        counts[o] = 0;
    }
    __syncthreads();

    for (std::ptrdiff_t row = threadIdx.x; row < num_rows; row += blockDim.x) {
        const std::uint64_t* const mask =
            &bb_pl_mask[(((ringbuf_pos + row) % ringbuf_size) * num_frequencies + freq) * 2];
        const std::uint64_t valid = mask[0] & mask[1];
        const std::int8_t* const J_x =
            &J[2 * (((beam * num_frequencies + freq) * 2 + 0) * num_times + row * 64)];
        const uint4* const x_samples = reinterpret_cast<const uint4*>(J_x);
        const uint4* const y_samples = reinterpret_cast<const uint4*>(J_x + 2 * num_times);
        products sum = {};
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const uint4 xv = x_samples[q];
            const uint4 yv = y_samples[q];
            const std::uint32_t x_words[4] = {xv.x, xv.y, xv.z, xv.w};
            const std::uint32_t y_words[4] = {yv.x, yv.y, yv.z, yv.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int t = 8 * q + i;
                if ((valid >> t) & 1) {
                    const std::uint32_t x = x_words[i / 2] >> (16 * (i % 2));
                    const std::uint32_t y = y_words[i / 2] >> (16 * (i % 2));
                    add_products(sum, std::int8_t(x & 0xff), std::int8_t((x >> 8) & 0xff),
                                 std::int8_t(y & 0xff), std::int8_t((y >> 8) & 0xff));
                }
            }
        }
        const std::ptrdiff_t o = row * 64 / num_times_per_output;
#pragma unroll
        for (int p = 0; p < bb_power_num_products; ++p)
            atomicAdd(&sums[o][p], (unsigned long long)(long long)sum.v[p]);
        atomicAdd(&counts[o], (unsigned long long)__popcll(valid));
    }
    __syncthreads();

    for (std::ptrdiff_t o = threadIdx.x; o < num_outputs; o += blockDim.x)
#pragma unroll
        for (int p = 0; p < bb_power_num_products; ++p)
            power[((o * num_beams + beam) * num_frequencies + freq) * bb_power_num_products + p] =
                rounded_mean((long long)sums[o][p], (long long)counts[o], p);
}

void launch_bb_power(std::int16_t* const power, const std::int8_t* const J,
                     const std::uint64_t* const bb_pl_mask, const std::ptrdiff_t num_beams,
                     const std::ptrdiff_t num_frequencies, const std::ptrdiff_t num_times,
                     const std::ptrdiff_t num_times_per_output, const std::ptrdiff_t ringbuf_size,
                     const std::ptrdiff_t ringbuf_pos, const cudaStream_t stream) {
    assert(power);
    assert(J);
    assert(bb_pl_mask);
    assert(reinterpret_cast<std::uintptr_t>(J) % 16 == 0); // read as uint4
    assert(num_beams > 0 && num_beams <= 65535);           // gridDim.y limit
    assert(num_frequencies > 0);
    assert(num_times_per_output > 0 && num_times_per_output % 64 == 0);
    assert(num_times > 0 && num_times % num_times_per_output == 0);
    assert(num_times / num_times_per_output <= bb_power_max_num_outputs);
    assert(ringbuf_size >= num_times / 64 && 0 <= ringbuf_pos);

    const dim3 nthreads(threads_per_block, 1, 1);
    const dim3 nblocks(num_frequencies, num_beams, 1);
    bb_power_kernel<<<nblocks, nthreads, 0, stream>>>(
        power, J, bb_pl_mask, num_beams, num_frequencies, num_times, num_times_per_output,
        ringbuf_size, ringbuf_pos);
}

void cpu_bb_power(std::int16_t* const power, const std::int8_t* const J,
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
                std::int64_t sum[bb_power_num_products] = {};
                std::int64_t count = 0;
                for (std::ptrdiff_t t = o * num_times_per_output;
                     t < (o + 1) * num_times_per_output; ++t) {
                    const std::ptrdiff_t row = (ringbuf_pos + t / 64) % ringbuf_size;
                    const std::uint64_t* const mask =
                        &bb_pl_mask[(row * num_frequencies + freq) * 2];
                    if (((mask[0] & mask[1]) >> (t % 64)) & 1) {
                        const std::int8_t* const x =
                            &J[2 * (((beam * num_frequencies + freq) * 2 + 0) * num_times + t)];
                        const std::int8_t* const y = x + 2 * num_times;
                        products one = {};
                        add_products(one, x[0], x[1], y[0], y[1]);
                        for (int p = 0; p < bb_power_num_products; ++p)
                            sum[p] += one.v[p];
                        ++count;
                    }
                }
                for (int p = 0; p < bb_power_num_products; ++p)
                    power[((o * num_beams + beam) * num_frequencies + freq) * bb_power_num_products
                          + p] = rounded_mean(sum[p], count, p);
            }
}
