/**
 * @file
 * @brief Gather the GNSS tiles out of the extended N^2 visibility triangle.
 *
 * The extended triangle stays on the GPU; the GNSS consumers need only the mixed
 * (synthetic x live-antenna) tiles of the comb channels, plus the antenna x antenna and
 * synthetic x synthetic tiles when a gather asks for them. cudaCorrelatorDual builds each
 * selection list once, when it knows the comb, so the kernel is a flat gather over (tile,
 * int32) pairs: consecutive threads copy consecutive int32s of one 512-int32 tile, coalesced on
 * both sides.
 */

#include <cuda_runtime.h>

#include <cstdint>

namespace gnss_cuda {

__global__ static void gather_tiles_kernel(const std::int32_t* __restrict__ vis,
                                           const int2* __restrict__ sel,
                                           const std::int32_t* __restrict__ out_pos, int n_sel,
                                           int n_out, int vmat_fstride, int vmat_tstride,
                                           std::int32_t* __restrict__ out) {
    // grid.x spans tiles*512/blockDim; grid.y = nt_outer
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_sel * 512)
        return;
    const int k = idx >> 9;      // tile index in the selection
    const int w = idx & 511;     // int32 within the tile
    const int t = blockIdx.y;    // outer time (sub-integration)
    const int2 s = sel[k];       // (freq, int32 offset within the (t,f) slice)
    const int o = out_pos ? out_pos[k] : k; // place in the output's Tc slice
    out[((size_t)t * n_out + o) * 512 + w] =
        vis[(size_t)t * vmat_tstride + (size_t)s.x * vmat_fstride + s.y + w];
}

cudaError_t launch_gather_gnss_tiles(const std::int32_t* vis, const int2* sel,
                                     const std::int32_t* out_pos, int n_sel, int n_out,
                                     int nt_outer, int vmat_fstride, int vmat_tstride,
                                     std::int32_t* out, cudaStream_t stream) {
    if (n_sel <= 0)
        return cudaSuccess;
    const int threads = 256;
    dim3 grid((n_sel * 512 + threads - 1) / threads, nt_outer);
    gather_tiles_kernel<<<grid, threads, 0, stream>>>(vis, sel, out_pos, n_sel, n_out, vmat_fstride,
                                                      vmat_tstride, out);
    return cudaGetLastError();
}

} // namespace gnss_cuda
