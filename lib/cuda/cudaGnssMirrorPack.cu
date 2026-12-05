#include "cudaGnssMirrorPack.hpp"
#include "gnssMirrorPack.hpp" // for pack_value, MIRROR_N_PRN, MIRROR_LANES

namespace gnss_cuda {

namespace {

/// One thread per (hop, channel, lane); consecutive threads take consecutive lanes, so each
/// (hop, channel) row of lanes is one coalesced store.
__global__ void mirror_pack_kernel(const uint8_t* __restrict__ codes,
                                   const uint8_t* __restrict__ run, const double* __restrict__ rot,
                                   const float* __restrict__ scale,
                                   const int* __restrict__ chan_map, int n_chan, int n_hops,
                                   int hops_per_record, int frame_chan_stride, int lane_base,
                                   int lane_pitch, unsigned char* __restrict__ synth) {
    using gnss::mirror::MIRROR_LANES;
    using gnss::mirror::MIRROR_N_PRN;
    constexpr int n_lanes = MIRROR_LANES * MIRROR_N_PRN;
    const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = (int)(idx % n_lanes);
    const int c = (int)((idx / n_lanes) % n_chan);
    const int k = (int)(idx / ((long)n_lanes * n_chan));
    if (k >= n_hops)
        return;
    const int s = lane / MIRROR_LANES, r = k / hops_per_record;
    unsigned char out = 0x88;
    if (run[r * MIRROR_N_PRN + s]) {
        const double* f = rot + 3 * s;
        out = gnss::mirror::pack_value(codes[(size_t)c * n_hops + k],
                                       f[0] + (double)k * (f[1] + f[2] * (double)k), scale[c]);
    }
    synth[((size_t)k * frame_chan_stride + chan_map[c]) * lane_pitch + lane_base + lane] = out;
}

} // namespace

cudaError_t launch_mirror_pack(const uint8_t* codes, const uint8_t* run, const double* rot,
                               const float* scale, const int* chan_map, int n_chan, int n_hops,
                               int hops_per_record, int frame_chan_stride, int lane_base,
                               int lane_pitch, unsigned char* synth, cudaStream_t stream) {
    const long total =
        (long)n_hops * n_chan * gnss::mirror::MIRROR_LANES * gnss::mirror::MIRROR_N_PRN;
    const int threads = 256;
    const long blocks = (total + threads - 1) / threads;
    mirror_pack_kernel<<<(unsigned)blocks, threads, 0, stream>>>(
        codes, run, rot, scale, chan_map, n_chan, n_hops, hops_per_record, frame_chan_stride,
        lane_base, lane_pitch, synth);
    return cudaGetLastError();
}

} // namespace gnss_cuda
