#include "cudaGnssPwFill.hpp"

namespace gnss_cuda {

namespace {

// gpsPCode.hpp's and gnssPwCode.hpp's constants, repeated so this unit needs no host header.
constexpr int64_t X1_CHIPS = 15345000;
constexpr int64_t X2_CHIPS = 15345037;
constexpr int64_t WEEK_CHIPS = 403200 * X1_CHIPS;
constexpr int W_CHIPS = 22;

/// Block row y is a job; one thread per chip of its span.
__global__ void pw_fill_kernel(const uint8_t* __restrict__ x1, const uint8_t* __restrict__ x2,
                               const int8_t* __restrict__ levels,
                               const PwFillJob* __restrict__ jobs, int code_len,
                               int8_t* __restrict__ code) {
    const PwFillJob job = jobs[blockIdx.y];
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (x >= job.n)
        return;
    const int64_t k = job.k0 + x;
    int8_t out = 0;
    if (k >= 0 && k < WEEK_CHIPS) {
        const int64_t j = k / W_CHIPS - job.j0;
        if (j >= 0 && j < job.n_lvl) {
            const int8_t lvl = levels[job.lvl_offset + j];
            const int64_t m = k - job.prn;
            const int p = x1[k % X1_CHIPS] ^ (m < 0 ? x2[X2_CHIPS - 1] : x2[m % X2_CHIPS]);
            out = p ? (int8_t)-lvl : lvl;
        }
    }
    int idx = job.first + x;
    if (idx >= code_len)
        idx -= code_len;
    code[job.code_offset + idx] = out;
}

} // namespace

cudaError_t launch_pw_fill(const uint8_t* x1, const uint8_t* x2, const int8_t* levels,
                           const PwFillJob* jobs, int n_job, int max_n, int code_len, int8_t* code,
                           cudaStream_t stream) {
    if (n_job <= 0 || max_n <= 0)
        return cudaSuccess;
    if (max_n > code_len)
        return cudaErrorInvalidValue;
    const int threads = 256;
    const dim3 grid((unsigned)((max_n + threads - 1) / threads), (unsigned)n_job);
    pw_fill_kernel<<<grid, threads, 0, stream>>>(x1, x2, levels, jobs, code_len, code);
    return cudaGetLastError();
}

} // namespace gnss_cuda
