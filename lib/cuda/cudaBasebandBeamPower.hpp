// Polarization products of the baseband beams, averaged in time.
//
// For each beam, frequency and output time bin, the means over the bin's valid samples of
//
//     0: |J_X|^2    1: |J_Y|^2    2: Re(J_X conj(J_Y))    3: Im(J_X conj(J_Y))
//
// where a sample (time, frequency) is valid if its bits in the baseband beamformer PL mask are set
// for both polarizations. The output is int16, rounded to nearest. A bin without valid samples
// holds (-1, -1, 0, 0). Beamformer output is within ±127 per component, which gives at most 32258.

#ifndef CUDA_BASEBAND_BEAM_POWER_HPP
#define CUDA_BASEBAND_BEAM_POWER_HPP

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

// Maximum number of output bins per frame
constexpr std::ptrdiff_t bb_power_max_num_outputs = 512;

// The products per beam, frequency and bin
constexpr int bb_power_num_products = 4;

// Array layouts. The PL mask is a ring buffer along time, measured in `time_64` rows (each
// `uint64` holds 64 consecutive time bits, bit `t % 64` for time `t`); logical row `r` lives at
// physical row `(ringbuf_pos + r) % ringbuf_size`:
//
//     int8   J         [num_beams][num_frequencies][2][num_times][2]       (input)
//     uint64 bb_pl_mask[ringbuf_size][num_frequencies][2]                  (input)
//     int16  power     [num_times / num_times_per_output][num_beams][num_frequencies][4] (output)
//
// The last axis of `J` is the real and the imaginary part of a sample.
// The GPU reads `J` and `bb_pl_mask` in aligned 16-byte vectors and writes `power`
// in aligned 8-byte vectors.
//
//   power                - output buffer
//   J                    - input beams
//   bb_pl_mask           - input PL mask of the beams
//   num_beams            - number of beams
//   num_frequencies      - number of frequencies
//   num_times            - number of time samples, a multiple of num_times_per_output
//   num_times_per_output - time samples per output bin, a multiple of 64
//   ringbuf_size         - PL mask ring buffer size in rows
//   ringbuf_pos          - PL mask row of the first time sample
//   stream               - CUDA stream to launch on
void launch_bb_power(std::int16_t* power, const std::int8_t* J, const std::uint64_t* bb_pl_mask,
                     std::ptrdiff_t num_beams, std::ptrdiff_t num_frequencies,
                     std::ptrdiff_t num_times, std::ptrdiff_t num_times_per_output,
                     std::ptrdiff_t ringbuf_size, std::ptrdiff_t ringbuf_pos, cudaStream_t stream);

// CPU reference for `launch_bb_power` (same arguments, minus the CUDA stream).
void cpu_bb_power(std::int16_t* power, const std::int8_t* J, const std::uint64_t* bb_pl_mask,
                  std::ptrdiff_t num_beams, std::ptrdiff_t num_frequencies,
                  std::ptrdiff_t num_times, std::ptrdiff_t num_times_per_output,
                  std::ptrdiff_t ringbuf_size, std::ptrdiff_t ringbuf_pos);

#endif // CUDA_BASEBAND_BEAM_POWER_HPP
