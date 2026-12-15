// 4-bit FRB beam quantizer for CHORD

#include "DataType.hpp"
#include "cudaQuantizeKernel4.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

////////////////////////////////////////////////////////////////////////////////

// Global constants

// The output is quantized in "chunks". Each chunk has a different offset and scale.
static constexpr int chunk_size = 256;

// For efficiency we proceess several chunks at once on the GPU.
static constexpr int nchunks = 32;

// Number of threads per block
static constexpr int nthreads = nchunks;

////////////////////////////////////////////////////////////////////////////////

// Helper types and functions

// A struct holding 4 consecutive `half2` values
struct half2x4 {
    __half2 x, y, z, w;
};

// Load 4 `half2` values from memory simultaneously. This is more efficient than loading each
// `half2` separately.
__device__ static inline half2x4 load_half2x4(const __half2* __restrict__ const ptr) {
    const int4 data = *reinterpret_cast<const int4*>(ptr);
    return reinterpret_cast<const half2x4&>(data);
}

// Round to nearest integer, avoiding all the implementation-defined cases
static int sane_lrint(const float x) {
    using std::isnan, std::lrint;
    // INT_MIN = -2^31 is exact in float; INT_MAX = 2^31 - 1 rounds up to 2^31
    // when promoted, so the upper check uses `>=`.
    if (isnan(x))
        return 0; // we could mask to -8 instead
    if (x < INT_MIN)
        return INT_MIN;
    if (x >= INT_MAX)
        return INT_MAX;
    return int(lrint(x));
}

////////////////////////////////////////////////////////////////////////////////

// Kernels (called by the drivers below)

// Quantize a "chunk". This is a CPU implementation that is
// straightforward and thus "obviously correct". If the GPU version
// produces a different result, then the GPU version is wrong.
void cpu_quantize4_chunk(const __half* __restrict__ const input,
                         const std::uint8_t* __restrict__ const pl_mask, const int pl_mask_stride,
                         __half* __restrict__ const outputf,
                         kotekan::int4x2_t* __restrict__ const outputi, const float stddev_cutoff) {
    static_assert(chunk_size >= 0);
    // The chunk size must be even because we process 2 `half` values simultaneously to create 1
    // output byte.
    static_assert(chunk_size % 2 == 0);

    using std::isfinite, std::max, std::min, std::sqrt;

    // Find the mean of all valid input values, skipping samples that the packet loss mask marks as
    // invalid and samples that are not finite. Calculate everything as `float` to avoid overflow.
    // (Without valid values the mean is nan, and the offset and scale below become zero.)
    int count = 0;
    float sum = 0;
    for (int i = 0; i < chunk_size; ++i) {
        const float x = __half2float(input[i]);
        if (!pl_mask[i * pl_mask_stride] || !isfinite(x))
            continue;
        ++count;
        sum += x;
    }
    const float mean = sum / count;
    // Find the standard deviation, normalized by the number of valid samples, in a second pass.
    // This avoids the cancellation in `sum(x^2) / count - mean^2` when the mean is much larger
    // than the standard deviation.
    float sumd2 = 0;
    for (int i = 0; i < chunk_size; ++i) {
        const float x = __half2float(input[i]);
        if (!pl_mask[i * pl_mask_stride] || !isfinite(x))
            continue;
        const float d = x - mean;
        sumd2 += d * d;
    }
    const float stddev = sqrt(sumd2 / count);
    // Calculate offset and scale.
    // There are 15 possible int4 values since we don't use -8 for regular values.
    // Values are reconstructed as `offset + scale * n`, with `int4 n`.
    // NaN and infinity in the input, and samples the packet loss mask marks as invalid, are
    // represented as `n = -8`.
    constexpr int outi_min = -7;
    constexpr int outi_max = +7;
    constexpr float outf_min = outi_min - 0.5f;
    constexpr float outf_max = outi_max + 0.5f;
    // We want this mapping:
    //     mean                          => 0
    //     mean - stddev * stddev_cutoff => outf_min
    //     mean + stddev * stddev_cutoff => outf_max
    const float outf_range = outf_max - outf_min;
    const float in_range = 2 * stddev * stddev_cutoff;

    float offset = mean;
    float scale = in_range / outf_range;
    __half offseth = __float2half(offset);
    __half scaleh = __float2half(scale);

    // Avoid non-finite numbers
    if (!isfinite(__half2float(offseth)) || !isfinite(__half2float(scaleh))) {
        offset = 0.0f;
        scale = 0.0f;
        offseth = __float2half(offset);
        scaleh = __float2half(scale);
    }

    // Store offset and scale in the output array
    outputf[0] = offseth;
    outputf[1] = scaleh;

    // Recalculate offset and scale from the stored half precision values. Multiply by the
    // reciprocal of the scale, as the GPU version does; a zero scale gives y = 0 for all values.
    offset = __half2float(offseth);
    scale = __half2float(scaleh);
    const float inv_scale = scale == 0 ? 0.0f : 1.0f / scale;

    // We encode values as signed 4-bit integers. We combine two 4-bit integers into one byte. The
    // lower 4 bits hold the first value, the upper 4 bits hold the second value.
    for (int i = 0; i < chunk_size; i += 2) {
        // Get values
        const float x0 = __half2float(input[i + 0]);
        const float x1 = __half2float(input[i + 1]);
        // Scale
        const float y0 = (x0 - offset) * inv_scale;
        const float y1 = (x1 - offset) * inv_scale;
        // Round
        const int j0 = sane_lrint(y0);
        const int j1 = sane_lrint(y1);
        // Clamp; use -8 for nan, infinity, and invalid samples
        const bool valid0 = pl_mask[(i + 0) * pl_mask_stride];
        const bool valid1 = pl_mask[(i + 1) * pl_mask_stride];
        const int k0 = !valid0 || !isfinite(x0) ? -8 : max(outi_min, min(outi_max, j0));
        const int k1 = !valid1 || !isfinite(x1) ? -8 : max(outi_min, min(outi_max, j1));
        // Combine
        const kotekan::int4x2_t k01(k0, k1);
        // Store
        outputi[i / 2] = k01;
    }
}

// Quantize a set of "chunk"s. This is an efficient GPU implementation.
__global__ void gpu_quantize4_chunks(
    const __half* __restrict__ const input0, const std::uint8_t* __restrict__ const pl_mask,
    const int pl_mask_stride, __half* __restrict__ const outputf0,
    kotekan::int4x2_t* __restrict__ const outputi0, const int input_size1, const int input_size2,
    const int input_size3, const int input_stride2, const int input_stride3,
    const int outputf_size1, const int outputf_size2, const int outputf_size3,
    const int outputf_stride2, const int outputf_stride3, const int outputi_size1,
    const int outputi_size2, const int outputi_size3, const int outputi_stride2,
    const int outputi_stride3, const float stddev_cutoff) {
    static_assert(chunk_size >= 0);
    static_assert(chunk_size % (8 * nthreads) == 0);

    using std::isfinite, std::sqrt;

    // Calculate array indices and convert to SIMD reference
    const auto input = [&](const int dim1, const int dim2, const int dim3) -> const __half2& {
        assert(dim1 >= 0 && dim1 < input_size1);
        assert(dim2 >= 0 && dim2 < input_size2);
        assert(dim3 >= 0 && dim3 < input_size3);
        return *(const __half2*)&(input0[dim1 + input_stride2 * dim2 + input_stride3 * dim3]);
    };
    const auto outputi = [&](const int dim1, const int dim2, const int dim3) -> std::uint32_t& {
        assert(dim1 >= 0 && dim1 < outputi_size1);
        assert(dim2 >= 0 && dim2 < outputi_size2);
        assert(dim3 >= 0 && dim3 < outputi_size3);
        return *(std::uint32_t*)&(outputi0[dim1 + outputi_stride2 * dim2 + outputi_stride3 * dim3]);
    };
    const auto outputf = [&](const int dim1, const int dim2, const int dim3) -> __half2& {
        assert(dim1 >= 0 && dim1 < outputf_size1);
        assert(dim2 >= 0 && dim2 < outputf_size2);
        assert(dim3 >= 0 && dim3 < outputf_size3);
        return *(__half2*)&(outputf0[dim1 + outputf_stride2 * dim2 + outputf_stride3 * dim3]);
    };

    // // Find our position in the arrays
    const int thread = threadIdx.x;
    const int dim1 = blockIdx.x * chunk_size;
    const int dim2 = blockIdx.y;
    const int dim3 = blockIdx.z * nchunks;

    static_assert(nchunks == nthreads);
    static_assert(chunk_size == 8 * nthreads);

    // The packet loss mask is the same for all beams. Load this thread's 8 values once; masked
    // and non-finite samples are skipped when finding the mean and standard deviation, and are
    // encoded as -8.
    bool valid[8];
    for (int i = 0; i < 8; ++i)
        valid[i] = pl_mask[(dim1 + 8 * thread + i) * pl_mask_stride + dim2];

    // We store offset and scale only after finishing the loop over all chunks. Each thread stores
    // one offset/scale pair.
    __half2 outf;
    // Loop over all chunks in the frame
    for (int chunk = 0; chunk < nchunks; ++chunk) {

        // Load all values in this chunk. We load all values at once in the beginning.
        const half2x4 xs = load_half2x4(&input(dim1 + 8 * thread, dim2, dim3 + chunk));
        const __half2 x01 = xs.x;
        const __half2 x23 = xs.y;
        const __half2 x45 = xs.z;
        const __half2 x67 = xs.w;

        const float x0 = __half2float(__low2half(x01));
        const float x1 = __half2float(__high2half(x01));
        const float x2 = __half2float(__low2half(x23));
        const float x3 = __half2float(__high2half(x23));
        const float x4 = __half2float(__low2half(x45));
        const float x5 = __half2float(__high2half(x45));
        const float x6 = __half2float(__low2half(x67));
        const float x7 = __half2float(__high2half(x67));

        // Skip masked and non-finite values, and count the remaining ones
        const bool u0 = valid[0] && isfinite(x0);
        const bool u1 = valid[1] && isfinite(x1);
        const bool u2 = valid[2] && isfinite(x2);
        const bool u3 = valid[3] && isfinite(x3);
        const bool u4 = valid[4] && isfinite(x4);
        const bool u5 = valid[5] && isfinite(x5);
        const bool u6 = valid[6] && isfinite(x6);
        const bool u7 = valid[7] && isfinite(x7);

        int count = ((u0 + u1) + (u2 + u3)) + ((u4 + u5) + (u6 + u7));
        count += __shfl_sync(0xffffffff, count, thread ^ 0x01);
        count += __shfl_sync(0xffffffff, count, thread ^ 0x02);
        count += __shfl_sync(0xffffffff, count, thread ^ 0x04);
        count += __shfl_sync(0xffffffff, count, thread ^ 0x08);
        count += __shfl_sync(0xffffffff, count, thread ^ 0x10);

        const float v0 = u0 ? x0 : 0.0f;
        const float v1 = u1 ? x1 : 0.0f;
        const float v2 = u2 ? x2 : 0.0f;
        const float v3 = u3 ? x3 : 0.0f;
        const float v4 = u4 ? x4 : 0.0f;
        const float v5 = u5 ? x5 : 0.0f;
        const float v6 = u6 ? x6 : 0.0f;
        const float v7 = u7 ? x7 : 0.0f;

        float sum = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
        sum += __shfl_sync(0xffffffff, sum, thread ^ 0x01);
        sum += __shfl_sync(0xffffffff, sum, thread ^ 0x02);
        sum += __shfl_sync(0xffffffff, sum, thread ^ 0x04);
        sum += __shfl_sync(0xffffffff, sum, thread ^ 0x08);
        sum += __shfl_sync(0xffffffff, sum, thread ^ 0x10);
        // (Without valid values the mean is nan, and the offset and scale below become zero.)
        const float mean = sum / count;

        // Sum the squared deviations from the mean in a second pass. This avoids the cancellation
        // in `sum(x^2) / count - mean^2` when the mean is much larger than the standard deviation.
        const float d0 = u0 ? x0 - mean : 0.0f;
        const float d1 = u1 ? x1 - mean : 0.0f;
        const float d2 = u2 ? x2 - mean : 0.0f;
        const float d3 = u3 ? x3 - mean : 0.0f;
        const float d4 = u4 ? x4 - mean : 0.0f;
        const float d5 = u5 ? x5 - mean : 0.0f;
        const float d6 = u6 ? x6 - mean : 0.0f;
        const float d7 = u7 ? x7 - mean : 0.0f;
        float sumd2 = ((d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3))
                      + ((d4 * d4 + d5 * d5) + (d6 * d6 + d7 * d7));
        sumd2 += __shfl_sync(0xffffffff, sumd2, thread ^ 0x01);
        sumd2 += __shfl_sync(0xffffffff, sumd2, thread ^ 0x02);
        sumd2 += __shfl_sync(0xffffffff, sumd2, thread ^ 0x04);
        sumd2 += __shfl_sync(0xffffffff, sumd2, thread ^ 0x08);
        sumd2 += __shfl_sync(0xffffffff, sumd2, thread ^ 0x10);
        const float stddev = sqrt(sumd2 / count);
        constexpr int outi_min = -7;
        constexpr int outi_max = +7;
        constexpr float outf_min = outi_min - 0.5f;
        constexpr float outf_max = outi_max + 0.5f;
        constexpr float outf_range = outf_max - outf_min;
        const float in_range = 2 * stddev * stddev_cutoff;
        const float offset = mean;
        const float scale = in_range / outf_range;

        __half offseth = __float2half_rn(offset);
        __half scaleh = __float2half_rn(scale);

        // Avoid non-finite numbers
        if (!isfinite(__half2float(offseth)) || !isfinite(__half2float(scaleh))) {
            offseth = __float2half_rn(0.0f);
            scaleh = __float2half_rn(0.0f);
        }

        if (chunk == thread)
            outf = __halves2half2(offseth, scaleh);

        // Quantize in float32 with the stored offset and scale, as the CPU version does.
        // Multiplying by the reciprocal of the scale is faster than dividing by the scale.
        const float offsetf = __half2float(offseth);
        const float scalef = __half2float(scaleh);
        const float inv_scalef = scalef == 0 ? 0.0f : 1.0f / scalef;
        const auto quantize = [&](const float x, const bool valid) {
            if (!valid || !isfinite(x))
                return -8;
            const float y = (x - offsetf) * inv_scalef;
            return __float2int_rn(fminf(fmaxf(y, float(outi_min)), float(outi_max)));
        };
        const int i0 = quantize(x0, valid[0]);
        const int i1 = quantize(x1, valid[1]);
        const int i2 = quantize(x2, valid[2]);
        const int i3 = quantize(x3, valid[3]);
        const int i4 = quantize(x4, valid[4]);
        const int i5 = quantize(x5, valid[5]);
        const int i6 = quantize(x6, valid[6]);
        const int i7 = quantize(x7, valid[7]);

        const std::uint32_t outi =
            (std::uint32_t(i0 & 0x0f) << 0x00) | (std::uint32_t(i1 & 0x0f) << 0x04)
            | (std::uint32_t(i2 & 0x0f) << 0x08) | (std::uint32_t(i3 & 0x0f) << 0x0c)
            | (std::uint32_t(i4 & 0x0f) << 0x10) | (std::uint32_t(i5 & 0x0f) << 0x14)
            | (std::uint32_t(i6 & 0x0f) << 0x18) | (std::uint32_t(i7 & 0x0f) << 0x1c);

        outputi((dim1 + 8 * thread) / 2, dim2, dim3 + chunk) = outi;
    }
    outputf(2 * dim1 / chunk_size, dim2, dim3 + thread) = outf;
}

////////////////////////////////////////////////////////////////////////////////

// Drivers (externally visible)

void cpu_quantize4(const __half* __restrict__ const input,
                   const std::uint8_t* __restrict__ const pl_mask, const int pl_mask_stride,
                   __half* __restrict__ const outputf,
                   kotekan::int4x2_t* __restrict__ const outputi, const int input_size1,
                   const int input_size2, const int input_size3, const int input_stride2,
                   const int input_stride3, const int outputf_size1, const int outputf_size2,
                   const int outputf_size3, const int outputf_stride2, const int outputf_stride3,
                   const int outputi_size1, const int outputi_size2, const int outputi_size3,
                   const int outputi_stride2, const int outputi_stride3,
                   const float stddev_cutoff) {
    assert(input);
    assert(pl_mask);
    assert(outputf);
    assert(outputi);

    assert(input_size1 >= 0);
    assert(input_size2 >= 0);
    assert(input_size3 >= 0);
    assert(input_stride2 >= 0);
    assert(input_stride3 >= 0);
    assert(outputf_size1 >= 0);
    assert(outputf_size2 >= 0);
    assert(outputf_size3 >= 0);
    assert(outputf_stride2 >= 0);
    assert(outputf_stride3 >= 0);
    assert(outputi_size1 >= 0);
    assert(outputi_size2 >= 0);
    assert(outputi_size3 >= 0);
    assert(outputi_stride2 >= 0);
    assert(outputi_stride3 >= 0);
    assert(pl_mask_stride >= input_size2);
    static_assert(chunk_size > 0);

    static_assert(chunk_size % 2 == 0);
    assert(input_size1 % 2 == 0);
    assert(input_size1 % chunk_size == 0);

    assert(outputf_size1 == 2 * input_size1 / chunk_size);
    assert(outputf_size2 == input_size2);
    assert(outputf_size3 == input_size3);
    assert(outputi_size1 == input_size1 / 2);
    assert(outputi_size2 == input_size2);
    assert(outputi_size3 == input_size3);

    for (int dim3 = 0; dim3 < input_size3; ++dim3) {
        for (int dim2 = 0; dim2 < input_size2; ++dim2) {
            for (int dim1 = 0; dim1 < input_size1; dim1 += chunk_size) {
                const int input_dim1 = dim1;
                const int outputf_dim1 = 2 * dim1 / chunk_size;
                const int outputi_dim1 = dim1 / 2;
                const int input_offset = input_dim1 + input_stride2 * dim2 + input_stride3 * dim3;
                const int outputf_offset =
                    outputf_dim1 + outputf_stride2 * dim2 + outputf_stride3 * dim3;
                const int outputi_offset =
                    outputi_dim1 + outputi_stride2 * dim2 + outputi_stride3 * dim3;
                const int pl_mask_offset = input_dim1 * pl_mask_stride + dim2;
                cpu_quantize4_chunk(input + input_offset, pl_mask + pl_mask_offset, pl_mask_stride,
                                    outputf + outputf_offset, outputi + outputi_offset,
                                    stddev_cutoff);
            }
        }
    }
}

void gpu_quantize4(const __half* __restrict__ const input,
                   const std::uint8_t* __restrict__ const pl_mask, const int pl_mask_stride,
                   __half* __restrict__ const outputf,
                   kotekan::int4x2_t* __restrict__ const outputi, const int input_size1,
                   const int input_size2, const int input_size3, const int input_stride2,
                   const int input_stride3, const int outputf_size1, const int outputf_size2,
                   const int outputf_size3, const int outputf_stride2, const int outputf_stride3,
                   const int outputi_size1, const int outputi_size2, const int outputi_size3,
                   const int outputi_stride2, const int outputi_stride3, const float stddev_cutoff,
                   cudaStream_t stream) {
    assert(input);
    assert(pl_mask);
    assert(outputf);
    assert(outputi);

    assert(input_size1 >= 0);
    assert(input_size2 >= 0);
    assert(input_size3 >= 0);
    assert(input_stride2 >= 0);
    assert(input_stride3 >= 0);
    assert(outputf_size1 >= 0);
    assert(outputf_size2 >= 0);
    assert(outputf_size3 >= 0);
    assert(outputf_stride2 >= 0);
    assert(outputf_stride3 >= 0);
    assert(outputi_size1 >= 0);
    assert(outputi_size2 >= 0);
    assert(outputi_size3 >= 0);
    assert(outputi_stride2 >= 0);
    assert(outputi_stride3 >= 0);
    assert(pl_mask_stride >= input_size2);
    static_assert(chunk_size > 0);
    static_assert(nchunks > 0);

    static_assert(chunk_size % 2 == 0);
    assert(input_size1 % 2 == 0);
    assert(input_size1 % chunk_size == 0);
    assert(input_size3 % nchunks == 0);

    assert(outputf_size1 == 2 * input_size1 / chunk_size);
    assert(outputf_size2 == input_size2);
    assert(outputf_size3 == input_size3);
    assert(outputi_size1 == input_size1 / 2);
    assert(outputi_size2 == input_size2);
    assert(outputi_size3 == input_size3);

    dim3 nblocks;
    nblocks.x = input_size1 / chunk_size;
    nblocks.y = input_size2;
    nblocks.z = input_size3 / nchunks;
    const int shmem_nbytes = 0;
    gpu_quantize4_chunks<<<nblocks, nthreads, shmem_nbytes, stream>>>(
        input, pl_mask, pl_mask_stride, outputf, outputi, input_size1, input_size2, input_size3,
        input_stride2, input_stride3, outputf_size1, outputf_size2, outputf_size3, outputf_stride2,
        outputf_stride3, outputi_size1, outputi_size2, outputi_size3, outputi_stride2,
        outputi_stride3, stddev_cutoff);
}
