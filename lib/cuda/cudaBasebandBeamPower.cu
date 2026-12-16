// Polarization products of the baseband beams, averaged in time.
//
// See cudaBasebandBeamPower.hpp for the public launcher API.

#include "cudaBasebandBeamPower.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr int warps_per_block = 8;

// The sums of the four products over some samples
template<typename T>
struct products {
    T v[bb_power_num_products];
};

// Add the products of one sample, X = xr + i xi and Y = yr + i yi
template<typename T>
__host__ __device__ inline void add_products(products<T>& sum, const int xr, const int xi,
                                             const int yr, const int yi) {
    sum.v[0] += xr * xr + xi * xi;
    sum.v[1] += yr * yr + yi * yi;
    sum.v[2] += xr * yr + xi * yi;
    sum.v[3] += xi * yr - xr * yi;
}

// Only the two auto-products can use a negative value to mark an empty bin.
template<typename T>
__host__ __device__ inline std::int16_t rounded_mean(const T sum, const T count, const int p) {
    if (count == 0)
        return p < 2 ? -1 : 0;
    const T magnitude = ((sum < 0 ? -sum : sum) * 2 + count) / (2 * count);
    const T value = sum < 0 ? -magnitude : magnitude;
    return std::int16_t(value < -32768 ? -32768 : value > 32767 ? 32767 : value);
}

} // namespace

// One warp per (beam, frequency, output bin). Adjacent lanes read adjacent groups
// of eight complex samples from each polarization.
template<typename T>
__global__ void
bb_power_kernel(short4* __restrict__ const power, const uint4* __restrict__ const J,
                const ulonglong2* __restrict__ const bb_pl_mask, const std::ptrdiff_t num_times,
                const std::ptrdiff_t num_times_per_output, const std::ptrdiff_t num_outputs,
                const std::ptrdiff_t ringbuf_size, const std::ptrdiff_t ringbuf_pos) {
    const std::ptrdiff_t freq = blockIdx.x;
    const std::ptrdiff_t beam = blockIdx.y;
    const std::ptrdiff_t num_frequencies = gridDim.x;
    const std::ptrdiff_t num_beams = gridDim.y;
    const int lane = threadIdx.x % warpSize;
    const std::ptrdiff_t o = blockIdx.z * warps_per_block + threadIdx.x / warpSize;
    if (o >= num_outputs)
        return;

    const uint4* const x_samples = J + (beam * num_frequencies + freq) * 2 * (num_times / 8);
    const uint4* const y_samples = x_samples + num_times / 8;
    products<T> sum = {};
    T count = 0;
    const std::ptrdiff_t first = o * num_times_per_output;
    for (std::ptrdiff_t t = first + lane * 8; t < first + num_times_per_output; t += warpSize * 8) {
        const uint4 xv = x_samples[t / 8];
        const uint4 yv = y_samples[t / 8];
        const std::uint32_t x_words[4] = {xv.x, xv.y, xv.z, xv.w};
        const std::uint32_t y_words[4] = {yv.x, yv.y, yv.z, yv.w};

        // The frame fits in the ring, so its rows wrap at most once.
        std::ptrdiff_t row = ringbuf_pos + t / 64;
        if (row >= ringbuf_size)
            row -= ringbuf_size;
        const ulonglong2 mask = bb_pl_mask[row * num_frequencies + freq];
        const unsigned valid = ((mask.x & mask.y) >> (t % 64)) & 0xff;
        count += __popc(valid);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if ((valid >> i) & 1) {
                const std::uint32_t x = x_words[i / 2] >> (16 * (i % 2));
                const std::uint32_t y = y_words[i / 2] >> (16 * (i % 2));
                add_products(sum, std::int8_t(x & 0xff), std::int8_t((x >> 8) & 0xff),
                             std::int8_t(y & 0xff), std::int8_t((y >> 8) & 0xff));
            }
        }
    }

#pragma unroll
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
#pragma unroll
        for (int p = 0; p < bb_power_num_products; ++p)
            sum.v[p] += __shfl_down_sync(0xffffffff, sum.v[p], offset);
        count += __shfl_down_sync(0xffffffff, count, offset);
    }

    if (lane == 0)
        power[(o * num_beams + beam) * num_frequencies + freq] =
            make_short4(rounded_mean(sum.v[0], count, 0), rounded_mean(sum.v[1], count, 1),
                        rounded_mean(sum.v[2], count, 2), rounded_mean(sum.v[3], count, 3));
}

void launch_bb_power(std::int16_t* const power, const std::int8_t* const J,
                     const std::uint64_t* const bb_pl_mask, const std::ptrdiff_t num_beams,
                     const std::ptrdiff_t num_frequencies, const std::ptrdiff_t num_times,
                     const std::ptrdiff_t num_times_per_output, const std::ptrdiff_t ringbuf_size,
                     const std::ptrdiff_t ringbuf_pos, const cudaStream_t stream) {
    assert(power);
    assert(J);
    assert(bb_pl_mask);
    assert(reinterpret_cast<std::uintptr_t>(J) % alignof(uint4) == 0);
    assert(reinterpret_cast<std::uintptr_t>(bb_pl_mask) % alignof(ulonglong2) == 0);
    assert(reinterpret_cast<std::uintptr_t>(power) % alignof(short4) == 0);
    assert(num_beams > 0 && num_beams <= 65535); // gridDim.y limit
    assert(num_frequencies > 0);
    assert(num_times_per_output > 0 && num_times_per_output % 64 == 0);
    assert(num_times > 0 && num_times % num_times_per_output == 0);
    assert(num_times / num_times_per_output <= bb_power_max_num_outputs);
    assert(ringbuf_size >= num_times / 64 && 0 <= ringbuf_pos);

    const std::ptrdiff_t num_outputs = num_times / num_times_per_output;
    const dim3 nblocks(num_frequencies, num_beams,
                       (num_outputs + warps_per_block - 1) / warps_per_block);
    // Each product is at most 32768 in magnitude. The numerator in rounded_mean
    // needs room for twice the sum plus the number of valid samples.
    const auto kernel = num_times_per_output <= INT32_MAX / (2 * 32768 + 1)
                            ? bb_power_kernel<std::int32_t>
                            : bb_power_kernel<std::int64_t>;
    kernel<<<nblocks, 32 * warps_per_block, 0, stream>>>(
        reinterpret_cast<short4*>(power), reinterpret_cast<const uint4*>(J),
        reinterpret_cast<const ulonglong2*>(bb_pl_mask), num_times, num_times_per_output,
        num_outputs, ringbuf_size, ringbuf_pos % ringbuf_size);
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
                        products<std::int32_t> one = {};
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
