// Power of the baseband beams, averaged in time.
//
// For each beam, frequency and output time bin: 512 times the mean of |J|^2 over the bin's valid
// samples of both polarizations, where a sample (time, frequency, polarization) is valid if its
// bit in the baseband beamformer PL mask is set. With the same valid samples in X and Y that is
// 256 times the mean of |J_X|^2 + |J_Y|^2. The output is uint16, rounded to nearest, and 0 where
// no sample of the bin is valid. Beamformer output is within ±7 per component, which gives at
// most 50176; a larger value would saturate at 65535.

#ifndef CUDA_BASEBAND_BEAM_POWER_HPP
#define CUDA_BASEBAND_BEAM_POWER_HPP

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

// The most output bins one frame can have: the kernel keeps their sums in shared memory
constexpr std::ptrdiff_t bb_power_max_num_outputs = 512;

// Array layouts. The PL mask is a ring buffer along time, measured in `time_64` rows (each
// `uint64` holds 64 consecutive time bits, bit `t % 64` for time `t`); logical row `r` lives at
// physical row `(ringbuf_pos + r) % ringbuf_size`:
//
//     uint8  J         [num_beams][num_frequencies][2][num_times]          (input)
//     uint64 bb_pl_mask[ringbuf_size][num_frequencies][2]                  (input)
//     uint16 power     [num_times / num_times_per_output][num_beams][num_frequencies] (output)
//
// Each `J` byte is one complex sample, int4x2_swapped_withoffset: (real + 8) in the high nibble,
// (imaginary + 8) in the low nibble.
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
void launch_bb_power(std::uint16_t* power, const std::uint8_t* J, const std::uint64_t* bb_pl_mask,
                     std::ptrdiff_t num_beams, std::ptrdiff_t num_frequencies,
                     std::ptrdiff_t num_times, std::ptrdiff_t num_times_per_output,
                     std::ptrdiff_t ringbuf_size, std::ptrdiff_t ringbuf_pos, cudaStream_t stream);

// CPU reference for `launch_bb_power` (same arguments, minus the CUDA stream).
void cpu_bb_power(std::uint16_t* power, const std::uint8_t* J, const std::uint64_t* bb_pl_mask,
                  std::ptrdiff_t num_beams, std::ptrdiff_t num_frequencies,
                  std::ptrdiff_t num_times, std::ptrdiff_t num_times_per_output,
                  std::ptrdiff_t ringbuf_size, std::ptrdiff_t ringbuf_pos);

#endif // CUDA_BASEBAND_BEAM_POWER_HPP
