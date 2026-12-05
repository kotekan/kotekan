/**
 * @file
 * @brief The mirror row's synthetic stations: each running satellite's conjugated template,
 *        quantized to 4+4 bits (gnssMirrorPack.hpp pack_value), for cudaCorrelatorDual.
 */
#ifndef CUDA_GNSS_MIRROR_PACK_HPP
#define CUDA_GNSS_MIRROR_PACK_HPP

#include <cstdint>        // for uint8_t
#include <cuda_runtime.h> // for cudaError_t, cudaStream_t

namespace gnss_cuda {

/**
 * Write the mirror row's lanes for one frame into the synthetic-input array, [hop][comb
 * channel][lane], as gnss::mirror::pack_at does on the host: lane l of the row is slot l / 2
 * (PRN slot + 1), P and P_HEAD alike; a slot not running in the hop's record, or a missing
 * mirror sample, is 0x88.
 *
 * @param codes    [n_chan][n_hops] mirror codes (gnss::mirror::MISSING where none)
 * @param run      [n_hops / hops_per_record][MIRROR_N_PRN]
 * @param rot      [MIRROR_N_PRN][3] each slot's rotation a + b k + c k^2, cycles
 * @param scale    [n_chan] pack scale
 * @param chan_map [n_chan] each channel's position on the synth array's channel axis
 */
cudaError_t launch_mirror_pack(const uint8_t* codes, const uint8_t* run, const double* rot,
                               const float* scale, const int* chan_map, int n_chan, int n_hops,
                               int hops_per_record, int frame_chan_stride, int lane_base,
                               int lane_pitch, unsigned char* synth, cudaStream_t stream);

} // namespace gnss_cuda

#endif // CUDA_GNSS_MIRROR_PACK_HPP
