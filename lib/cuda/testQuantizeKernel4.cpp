// Test 4-bit FRB beam quantizer for CHORD

#include "Config.hpp"              // for Config
#include "DataType.hpp"            // for int4x2_t, float16_t
#include "Stage.hpp"               // for Stage
#include "StageFactory.hpp"        // for REGISTER_KOTEKAN_STAGE
#include "bufferContainer.hpp"     // for bufferContainer
#include "cudaQuantizeKernel4.hpp" // for cpu_quantize4, gpu_quantize4
#include "cudaUtils.hpp"           // for CHECK_CUDA_ERROR
#include "cuda_fp16.h"             // for __half, __half::operator float
#include "cuda_runtime.h"          // for cudaMalloc
#include "cuda_runtime_api.h"      // for cudaMemcpy
#include "driver_types.h"          // for cudaMemcpyKind
#include "errors.h"                // for TEST_PASSED
#include "kotekanLogging.hpp"      // for FATAL_ERROR, INFO

#include "fmt.hpp" // for compile_string_to_view

#include <algorithm>  // for fill, fill_n
#include <cassert>    // for assert
#include <cfloat>     // for FLT_MAX
#include <cmath>      // for fabs, isfinite, fmax, isnan, fmin, sqrt, lrint
#include <cstdint>    // for uint8_t
#include <cstdlib>    // for abort
#include <functional> // for function
#include <string>     // for allocator, string
#include <vector>     // for vector

class testQuantizeKernel4 : public kotekan::Stage {
public:
    testQuantizeKernel4(kotekan::Config& config, const std::string& unique_name,
                        kotekan::bufferContainer& buffer_container) :
        Stage(config, unique_name, buffer_container, [](const kotekan::Stage& stage) {
            return const_cast<kotekan::Stage&>(stage).main_thread();
        }) {}

    virtual ~testQuantizeKernel4() {}

    void main_thread() override {
        const float16_t fpoison(0.0f / 0.0f);
        const kotekan::int4x2_t ipoison(-8, -8);

        const float epsilon = 1.0e-3; // We're using float16

        const int chunk_size = 256;

        const int ntimes = 512;
        const int nfreqs = 32;
        const int nbeams = 64;

        const float stddev_cutoff = 3.0f;

        ////////////////////////////////////////////////////////////////////////////////

        // layout: input[beam, freq, time]
        std::vector<float16_t> input(ntimes * nfreqs * nbeams);
        assert(ntimes % chunk_size == 0);
        const int nchunks = ntimes / chunk_size;
        assert(ntimes % 2 == 0);
        std::vector<float16_t> offsetscale(2 * nchunks * nfreqs * nbeams);
        std::vector<kotekan::int4x2_t> beams(ntimes / 2 * nfreqs * nbeams);

        // Invent some data
        const auto f = [&](const int beam, const int freq, const int time) -> float {
            const float x = (time + 0.5) / ntimes;
            switch ((beam + freq) % 11) {
                case 0:
                    return 0.0f;
                case 1:
                    return 0.1f * beam;
                case 2:
                    return time % 2;
                case 3:
                    return x;
                case 4:
                    return 0.5f * x + 0.5f * x * x * x;
                case 5:
                    return 0.5f * x + 0.5f * x * x * x + 10 * (time % 23 == 0);
                case 6:
                    return 1000.0f * time; // large but not infinity
                case 7:
                    return 10000.0f * time; // some values are infinity
                case 8:
                    return time / 1000.0f; // small, but 1/x is less than infinity
                case 9:
                    return time / 10000.0f; // small, and some 1/x are infinity
                case 10:
                    // nan and +/-infinity among small values
                    return 0.5f * x + 0.5f * x * x * x
                           + (time % 23 == 0   ? 0.0f / 0.0f
                              : time % 29 == 0 ? +1.0f / 0.0f
                              : time % 31 == 0 ? -1.0f / 0.0f
                                               : 0.0f);
            }
            std::abort();
        };

        // Invent a packet loss mask (true = valid). It does not depend on the beam.
        const auto valid = [&](const int freq, const int time) -> bool {
            switch (freq % 5) {
                case 0:
                    return true;
                case 1:
                    return time % 7 != 0;
                case 2:
                    return !(100 <= time % chunk_size && time % chunk_size < 140);
                case 3:
                    return time >= chunk_size; // the first chunk is fully masked
                case 4:
                    return time % 23 != 0; // masks the not-a-numbers above
            }
            std::abort();
        };

        ////////////////////////////////////////////////////////////////////////////////

        // Set packet loss mask; use a larger stride to test it. The 3 extra entries per time are
        // padding that the quantizer does not read.
        const int pl_mask_stride = nfreqs + 3;
        std::vector<std::uint8_t> pl_mask(ntimes * pl_mask_stride, 0xff);
        for (int time = 0; time < ntimes; ++time)
            for (int freq = 0; freq < nfreqs; ++freq)
                pl_mask.at(time * pl_mask_stride + freq) = valid(freq, time);

        // Set input
        for (int beam = 0; beam < nbeams; ++beam) {
            for (int freq = 0; freq < nfreqs; ++freq) {
                for (int time = 0; time < ntimes; ++time) {
                    const float x = f(beam, freq, time % chunk_size);
                    const int idx = time + ntimes * (freq + nfreqs * beam);
                    input.at(idx) = float16_t(x);
                }
            }
        }

        // A function to check the result
        const auto check_result = [&]() {
            using std::fabs, std::fmax, std::fmin, std::isfinite, std::isnan, std::sqrt;

            for (int beam = 0; beam < nbeams; ++beam) {
                for (int freq = 0; freq < nfreqs; ++freq) {
                    for (int chunk = 0; chunk < nchunks; ++chunk) {

                        // Calculate expected result from the valid samples
                        //
                        // When comparing to the expected result, two things can go wrong:
                        // 1. The scale can be zero, or can be close to zero (`scale_may_collapse`)
                        // 2. The input can contain large numbers (`may_overflow`)
                        //
                        // We need to handle both cases, and we need to be lenient when comparing
                        // when this happens. For example, there might be an overflow on the GPU,
                        // but not in the CPU implementation. This should not be flagged as error.
                        int count = 0;
                        float sum = 0, sum2 = 0, minval = +FLT_MAX, maxval = -FLT_MAX;
                        bool may_overflow = false;
                        for (int time = 0; time < chunk_size; ++time) {
                            // Masked samples, nan, and infinity are skipped
                            const float x = input.at(chunk * chunk_size + time
                                                     + ntimes * (freq + nfreqs * beam));
                            if (!valid(freq, chunk * chunk_size + time) || !isfinite(x))
                                continue;
                            ++count;
                            sum += x;
                            sum2 += x * x;
                            minval = fmin(minval, x);
                            maxval = fmax(maxval, x);
                            // Allow the respective float16 calculations to overflow
                            may_overflow |= fabs(x) >= 2048.0f;
                        }
                        may_overflow |= !isfinite(sum) || fabs(sum) >= 2048.0f || !isfinite(sum2)
                                        || fabs(sum2) >= 2048.0f;
                        // Allow the scale to be inaccurate when all inputs are close together
                        const bool scale_may_collapse = fabs(maxval - minval) < 10 * epsilon;
                        const float mean = sum / count;
                        const float stddev = sqrt(fmax(0.0f, sum2 / count - mean * mean));
                        const int int4_range = 15; // avoid -8
                        float expected_offset = mean;
                        float expected_scale = 2 * stddev_cutoff * stddev / int4_range;
                        if (!isfinite(expected_offset) || !isfinite(expected_scale)) {
                            may_overflow = count > 0;
                            expected_offset = 0.0f;
                            expected_scale = 0.0f;
                        }

                        const float offset =
                            offsetscale.at(2 * chunk + 2 * nchunks * (freq + nfreqs * beam) + 0);
                        const float scale =
                            offsetscale.at(2 * chunk + 2 * nchunks * (freq + nfreqs * beam) + 1);
                        if (!isfinite(offset))
                            FATAL_ERROR("Found non-finite offset {}", offset);
                        if (!isfinite(scale))
                            FATAL_ERROR("Found non-finite scale {}", scale);
                        // A nan or infinity must not affect the rest of its chunk
                        if (expected_scale != 0.0f && scale == 0.0f && offset == 0.0f)
                            FATAL_ERROR("Found offset and scale 0 for a chunk with valid finite "
                                        "samples: beam {}, freq {}, chunk {}, want offset {}, "
                                        "scale {}",
                                        beam, freq, chunk, expected_offset, expected_scale);

                        // A chunk whose valid finite values are all equal has scale 0, and its
                        // offset is that value
                        int nvalid = 0;
                        bool is_constant = true;
                        float constant_value = 0.0f;
                        for (int time = 0; time < chunk_size; ++time) {
                            const float x = input.at(chunk * chunk_size + time
                                                     + ntimes * (freq + nfreqs * beam));
                            if (!valid(freq, chunk * chunk_size + time) || !isfinite(x))
                                continue;
                            if (nvalid++ == 0)
                                constant_value = x;
                            else
                                is_constant &= x == constant_value;
                        }
                        is_constant &= nvalid > 0;
                        if (is_constant && !(scale == 0.0f && offset == constant_value))
                            FATAL_ERROR(
                                "Found constant chunk with offset {}, scale {}; want offset "
                                "{}, scale 0: beam {}, freq {}, chunk {}",
                                offset, scale, constant_value, beam, freq, chunk);

                        // Check relative error of offset
                        bool offset_is_good =
                            fabs(offset - expected_offset)
                            <= epsilon * fmax(1.0f, fmax(fabs(offset), fabs(expected_offset)));
                        // If we think an overflow is allowed, and if the other implementation might
                        // have detected one (offset=0), then all is fine as well
                        if (may_overflow && offset == 0.0f)
                            offset_is_good = true;
                        if (!offset_is_good)
                            FATAL_ERROR("Found inaccurate offset: beam {}, want {}, have {}, "
                                        "scale_may_collapse={}",
                                        beam, expected_offset, offset, scale_may_collapse);

                        // Check error of scale, relative for large scales
                        bool scale_is_good =
                            fabs(scale - expected_scale)
                            <= epsilon * fmax(1.0f, fmax(fabs(scale), fabs(expected_scale)));
                        // If the scale is close to zero then don't worry about the scale at all
                        if (scale_may_collapse)
                            scale_is_good = true;
                        // If we think an overflow is allowed, and if the other implementation might
                        // have detected one (offset=0), then all is fine as well
                        if (may_overflow && scale == 0.0f)
                            scale_is_good = true;
                        if (!scale_is_good)
                            FATAL_ERROR("Found inaccurate scale: beam{}, want {}, have {}, "
                                        "scale_may_collapse={}",
                                        beam, expected_scale, scale, scale_may_collapse);

                        for (int time2 = chunk * chunk_size; time2 < (chunk + 1) * chunk_size;
                             time2 += 2) {
                            const kotekan::int4x2_t i01 =
                                beams.at(time2 / 2 + ntimes / 2 * (freq + nfreqs * beam));
                            for (int time = time2; time < time2 + 2; ++time) {
                                const int idx = time + ntimes * (freq + nfreqs * beam);
                                const float expected_x = input.at(idx);

                                const int i = i01[time - time2];
                                const float x = i == -8 ? 0.0f / 0.0f : offset + scale * i;

                                // Masked values, nan, and infinity are encoded as -8
                                if (!valid(freq, time) || !isfinite(expected_x)) {
                                    if (i != -8)
                                        FATAL_ERROR("Found masked or non-finite value encoded as "
                                                    "{}: beam {}, freq {}, time {}",
                                                    i, beam, freq, time);
                                    continue;
                                }
                                // Valid values are never encoded as -8
                                if (i == -8)
                                    FATAL_ERROR("Found valid value encoded as -8: beam {}, freq "
                                                "{}, time {}",
                                                beam, freq, time);
                                // The code is exactly the stored offset and scale applied to the
                                // value. (The offset and scale themselves depend on the summation
                                // order, so the CPU and GPU versions may choose different ones.)
                                const float inv_scale = scale == 0 ? 0.0f : 1.0f / scale;
                                const int expected_i = int(std::lrint(
                                    fmin(fmax((expected_x - offset) * inv_scale, -7.0f), 7.0f)));
                                if (i != expected_i)
                                    FATAL_ERROR("Found value {} encoded as {}, want {}: beam {}, "
                                                "freq {}, time {}, offset {}, scale {}",
                                                expected_x, i, expected_i, beam, freq, time, offset,
                                                scale);

                                bool isgood = false;

                                // Allow the value to be clamped
                                if (i == -7 && x > expected_x)
                                    isgood = true;
                                if (i == +7 && x < expected_x)
                                    isgood = true;
                                // The value should differ by no more than scale/2
                                isgood |= fabs(x - expected_x)
                                          <= fmax(scale, expected_scale) / 2 + epsilon;
                                // Handle non-finite inputs
                                if (may_overflow && offset == 0.0f && scale == 0.0f)
                                    isgood = true;
                                if (scale_may_collapse && scale == 0.0f && i != -8
                                    && !isnan(expected_x))
                                    isgood = true;
                                // If all values are close together, then the scale is tiny compared
                                // to the offset, and float16 rounding dominates the error
                                if (scale_may_collapse && i != -8 && !isnan(expected_x)
                                    && fabs(x - expected_x)
                                           <= epsilon * fmax(1.0f, fabs(expected_x)))
                                    isgood = true;
                                if (!isgood)
                                    FATAL_ERROR("Found inaccurate value: "
                                                "beam {}, freq {}, time {}, "
                                                "want {}, have {}, "
                                                "offset {}, scale {}, "
                                                "may_overflow={}, "
                                                "expected_offset={}, expected_scale={}",
                                                beam, freq, time, expected_x, x, offset, scale,
                                                may_overflow, expected_offset, expected_scale);
                            }
                        }
                    }
                }
            }
        };

        ////////////////////////////////////////////////////////////////////////////////

        // Poison output
        std::fill(offsetscale.begin(), offsetscale.end(), fpoison);
        std::fill(beams.begin(), beams.end(), ipoison);

        // Quantize on the CPU
        INFO("Testing on CPU...");
        cpu_quantize4(input.data(), pl_mask.data(), pl_mask_stride,                   //
                      offsetscale.data(), beams.data(),                               //
                      ntimes, nfreqs, nbeams, ntimes, ntimes * nfreqs,                //
                      2 * nchunks, nfreqs, nbeams, 2 * nchunks, 2 * nchunks * nfreqs, //
                      ntimes / 2, nfreqs, nbeams, ntimes / 2, ntimes / 2 * nfreqs,    //
                      stddev_cutoff                                                   //
        );

        // Check CPU result
        check_result();

        ////////////////////////////////////////////////////////////////////////////////

        // Allocate memory on the GPU
        float16_t* gpu_input;
        CHECK_CUDA_ERROR(cudaMalloc(&gpu_input, input.size() * sizeof *input.data()));
        std::uint8_t* gpu_pl_mask;
        CHECK_CUDA_ERROR(cudaMalloc(&gpu_pl_mask, pl_mask.size() * sizeof *pl_mask.data()));
        float16_t* gpu_offsetscale;
        CHECK_CUDA_ERROR(
            cudaMalloc(&gpu_offsetscale, offsetscale.size() * sizeof *offsetscale.data()));
        kotekan::int4x2_t* gpu_beams;
        CHECK_CUDA_ERROR(cudaMalloc(&gpu_beams, beams.size() * sizeof *beams.data()));

        // Poison output
        std::fill(offsetscale.begin(), offsetscale.end(), fpoison);
        std::fill(beams.begin(), beams.end(), ipoison);

        // Copy input and poisoned outputs to GPU
        CHECK_CUDA_ERROR(cudaMemcpy(gpu_input, input.data(), input.size() * sizeof *input.data(),
                                    cudaMemcpyHostToDevice));
        CHECK_CUDA_ERROR(cudaMemcpy(gpu_pl_mask, pl_mask.data(),
                                    pl_mask.size() * sizeof *pl_mask.data(),
                                    cudaMemcpyHostToDevice));
        CHECK_CUDA_ERROR(cudaMemcpy(gpu_offsetscale, offsetscale.data(),
                                    offsetscale.size() * sizeof *offsetscale.data(),
                                    cudaMemcpyHostToDevice));
        CHECK_CUDA_ERROR(cudaMemcpy(gpu_beams, beams.data(), beams.size() * sizeof *beams.data(),
                                    cudaMemcpyHostToDevice));

        // Quantize on the GPU
        INFO("Testing on GPU...");
        gpu_quantize4(gpu_input, gpu_pl_mask, pl_mask_stride,                         //
                      gpu_offsetscale, gpu_beams,                                     //
                      ntimes, nfreqs, nbeams, ntimes, ntimes * nfreqs,                //
                      2 * nchunks, nfreqs, nbeams, 2 * nchunks, 2 * nchunks * nfreqs, //
                      ntimes / 2, nfreqs, nbeams, ntimes / 2, ntimes / 2 * nfreqs,    //
                      stddev_cutoff,                                                  //
                      nullptr                                                         //
        );

        // Copy output from GPU
        CHECK_CUDA_ERROR(cudaMemcpy(offsetscale.data(), gpu_offsetscale,
                                    offsetscale.size() * sizeof *offsetscale.data(),
                                    cudaMemcpyDeviceToHost));
        CHECK_CUDA_ERROR(cudaMemcpy(beams.data(), gpu_beams, beams.size() * sizeof *beams.data(),
                                    cudaMemcpyDeviceToHost));

        // Check GPU result
        check_result();

        // Done.
        TEST_PASSED();
    }
};

REGISTER_KOTEKAN_STAGE(testQuantizeKernel4);
