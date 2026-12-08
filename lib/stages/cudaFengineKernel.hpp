/**
 * @file
 * @brief CUDA F-engine kernels for the Jetson Orin Nano: raw uint8 ADC lines in, int4+4 spectra out (fold, cuFFT
 *        R2C, quantize). Used by @ref cudaFengine. The same algorithm and layouts as maliFengineKernel.hpp.
 *
 * Input  x  : offset-binary uint8, time slow, 2 polarizations interleaved (x0 y0 x1 y1 ...). Either laid out as
 *             lines of LP payload bytes, each preceded by an 8-byte header (skipped) and padded to a stride of S
 *             bytes, or contiguous (LP = 0).
 * Output out: int4+4 [B][N/2][2] (time, channel, polarization), real part in the high nibble, imaginary in the
 *             low, each offset by 8 (kotekan's int4x2_swapped_withoffset), round(gain x value) half-even, clipped.
 * PFB       : fold out_b[p] = (1/(N/2)) * sum_q h[q*N+p] * x[(b-P+1+q)*N+p], then a real FFT of length N (cuFFT),
 *             then times gain[j][pol]. Blocks before block 0 are the previous frame's last P-1 blocks (kept by the
 *             engine from its previous run) or zeros. Channel j of Nyquist zone z is r2c bin j + 1 for odd z; for
 *             even z the kernel folds (-1)^n into the prototype and channel j is bin j (un-inverted).
 * Kept separate from the stage so that only this file is compiled by nvcc.
 */
#ifndef CUDA_FENGINE_KERNEL_HPP
#define CUDA_FENGINE_KERNEL_HPP

#include <cstddef> // for size_t
#include <cstdint> // for uint8_t

namespace cudaFengineKernel {

struct EngineParams {
    int N, P, zone;     ///< FFT length (power of two, 256..16384), PFB taps, Nyquist zone (>= 1)
    int LP, S;          ///< line payload bytes (power of two >= 8; 0 = contiguous input) and line stride
    int B;              ///< time blocks per frame; each block = N time samples x 2 polarizations
    const float* proto; ///< N*P float32 prototype (plain: the even-zone (-1)^n is applied inside)
    const float* gain;  ///< [N/2][2] float32, per channel and polarization
    void* stream;       ///< cudaStream_t to run on
};

/// Allocate the device buffers (fold output, spectrum, history), the cuFFT plan and the constant tables.
/// Throws std::runtime_error on any CUDA or cuFFT error.
void* engine_init(const EngineParams& p);
/// Enqueue one frame on the stream: x -> out (both device-accessible addresses). With @p use_hist the blocks
/// before block 0 are the history kept from the previous run, else zeros. Then (P > 1) keeps this frame's last
/// P-1 blocks as the history for the next run. Does not block.
void engine_run(void* e, const uint8_t* x, uint8_t* out, bool use_hist);
/// One line describing the configuration, for the log.
const char* engine_describe(void* e);
/// Release the engine's device memory and plan.
void engine_free(void* e);

} // namespace cudaFengineKernel

#endif
