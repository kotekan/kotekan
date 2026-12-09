/**
 * @file
 * @brief The semi-codeless P(Y) replica's chips written into a slot's code table on the device:
 *        P (gpsPCode.hpp) times each chip's W dump level (gnssPwCode.hpp fill_axis).
 */
#ifndef CUDA_GNSS_PW_FILL_HPP
#define CUDA_GNSS_PW_FILL_HPP

#include <cstdint>        // for int8_t, int64_t, uint8_t
#include <cuda_runtime.h> // for cudaError_t, cudaStream_t

namespace gnss_cuda {

/// One satellite's span of chips for one record.
struct PwFillJob {
    int64_t k0;      ///< week chip index of the span's first chip
    int64_t j0;      ///< week dump index of levels[lvl_offset]
    int first;       ///< the first chip's index in the slot's table, in [0, code_len)
    int n;           ///< chips in the span
    int code_offset; ///< the slot's offset in the code table
    int prn;         ///< 1..37
    int lvl_offset;  ///< this satellite's first level in @c levels
    int n_lvl;       ///< its levels; a chip whose dump is outside them is written as 0
};

/**
 * For each job, chips k0 ... k0 + n - 1 of the week into code[code_offset + (first + x) mod
 * code_len]: the dump level of chip k (levels[lvl_offset + k / 22 - j0], 0 for a missing dump),
 * negated where P is 1, and 0 outside the week. As gnss::pw::fill_axis on the host.
 *
 * @param x1, x2  gps_p::x1_chips() and x2_chips() on the device (0 / 1 per chip)
 * @param levels  every job's dump levels, concatenated
 * @param max_n   the largest job's n (the launch's width)
 * @param code    the despread engine's code table (GnssCudaDespread::device_code)
 */
cudaError_t launch_pw_fill(const uint8_t* x1, const uint8_t* x2, const int8_t* levels,
                           const PwFillJob* jobs, int n_job, int max_n, int code_len, int8_t* code,
                           cudaStream_t stream);

} // namespace gnss_cuda

#endif // CUDA_GNSS_PW_FILL_HPP
