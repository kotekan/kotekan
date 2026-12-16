// RFI mask upchannelizer kernel (A40 / sm_86).
//
// Carries the RFI mask of the coarse channels onto the upchannelized time grid and the fine
// channels. Each upchannelized output sample depends on M*U consecutive input samples (M = PFB
// taps, U = upchannelization factor), so it is valid only if all of them are valid -- a logical
// AND. All U fine channels of a coarse channel get that channel's mask.

#ifndef CUDA_RFI_MASK_UPCHANNELIZER_HPP
#define CUDA_RFI_MASK_UPCHANNELIZER_HPP

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

// Upchannelize the RFI mask by a factor `U`, over a frequency sub-range.
//
// Array layouts (one bit per time sample; a row holds 1024 time samples of each frequency as 16
// `uint64`):
//
//     uint64 rfi_mask  [ringbuf_size_in] [num_frequencies_in] [16]   (input)
//     uint64 rfi_mask_U[ringbuf_size_out][num_frequencies_out][16]   (output)
//
// This processes input frequency channels [Fmin, Fmax) and writes input channel `f` to the `U`
// output channels [(f-Fmin)*U, (f-Fmin+1)*U). The output buffer may over-allocate frequencies
// (num_frequencies_out >= (Fmax-Fmin)*U); the unwritten channels are left untouched. Logical input
// row `r` lives at physical row `(ringbuf_pos_in + r) % ringbuf_size_in`; likewise for the output.
// The input time axis starts `bit_offset_in` bits into logical input row 0, and the output starts
// at word `word_offset_out` of logical output row 0. Output bit `tbar` (counted from there) is the
// AND of input bits [bit_offset_in + U*tbar, bit_offset_in + U*tbar + M*U).
//
//   rfi_mask_U          - output buffer (upchannelized mask)
//   rfi_mask            - input buffer
//   num_frequencies_in  - input frequency dimension
//   num_frequencies_out - output frequency dimension (total available; >= (Fmax - Fmin) * U)
//   Fmin, Fmax          - input coarse-channel range to process
//   num_words_out       - number of output words (64 output bits each) to produce
//   ringbuf_size_in     - input ring buffer size in rows
//   ringbuf_pos_in      - input ring buffer current start position in rows
//   bit_offset_in       - first input time sample within the first input row, in [0, 1024)
//   ringbuf_size_out    - output ring buffer size in rows
//   ringbuf_pos_out     - output ring buffer current start position in rows
//   word_offset_out     - first output word within the first output row, in [0, 16)
//   U                   - upchannelization factor
//   stream              - CUDA stream to launch on
void launch_upchannelize_rfi_mask(std::uint64_t* rfi_mask_U, const std::uint64_t* rfi_mask,
                                  std::ptrdiff_t num_frequencies_in,
                                  std::ptrdiff_t num_frequencies_out, int Fmin, int Fmax,
                                  std::ptrdiff_t num_words_out, std::ptrdiff_t ringbuf_size_in,
                                  std::ptrdiff_t ringbuf_pos_in, int bit_offset_in,
                                  std::ptrdiff_t ringbuf_size_out, std::ptrdiff_t ringbuf_pos_out,
                                  int word_offset_out, int U, cudaStream_t stream);

// CPU reference for `launch_upchannelize_rfi_mask` (same arguments, minus the CUDA stream). It
// handles one bit at a time and is the oracle for the GPU kernel.
void cpu_upchannelize_rfi_mask(std::uint64_t* rfi_mask_U, const std::uint64_t* rfi_mask,
                               std::ptrdiff_t num_frequencies_in,
                               std::ptrdiff_t num_frequencies_out, int Fmin, int Fmax,
                               std::ptrdiff_t num_words_out, std::ptrdiff_t ringbuf_size_in,
                               std::ptrdiff_t ringbuf_pos_in, int bit_offset_in,
                               std::ptrdiff_t ringbuf_size_out, std::ptrdiff_t ringbuf_pos_out,
                               int word_offset_out, int U);

#endif // CUDA_RFI_MASK_UPCHANNELIZER_HPP
