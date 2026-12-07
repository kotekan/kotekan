/**
 * @file
 * @brief OpenCL F-engine kernel for the Mali-G610 (Orange Pi 5 Pro): raw uint8 ADC lines in, int4+4 spectra out,
 *        in one kernel launch. Used by @ref maliFengine.
 *
 * Input  x  : offset-binary uint8, time slow, 2 polarizations interleaved (x0 y0 x1 y1 ...). Either laid out as
 *             lines of LP payload bytes, each preceded by an 8-byte header (skipped) and padded to a stride of S
 *             bytes, or contiguous (LP = 1: no headers).
 * Output out: int4+4 [B][N/2][2] (time, channel, polarization), one byte per channel per polarization, real part
 *             in the high nibble, imaginary in the low, each offset by 8 (kotekan's int4x2_swapped_withoffset),
 *             round(gain x value) half-even, clipped to [-7, 7].
 * PFB       : fold out_b[p] = (1/(N/2)) * sum_q h[q*N+p] * x[(b-P+1+q)*N+p] with zero history before block 0, then
 *             a real FFT of length N, then times gain[j][pol]. Channel j of Nyquist zone z is r2c bin j + 1 for odd
 *             z, and for even z the conjugate of the mirrored bin, un-inverted (the kernel folds (-1)^n into the
 *             prototype). The ADC's DC bin is dropped in both.
 */
#ifndef MALI_FENGINE_KERNEL_HPP
#define MALI_FENGINE_KERNEL_HPP

#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 300
#endif
#include <CL/cl.h> // for cl_mem, cl_context, ...
#include <cstddef> // for size_t

namespace maliFengineKernel {

struct EngineParams {
    int N, P, zone;      ///< FFT length (power of two, 256..16384), PFB taps, Nyquist zone (>= 1)
    int LP, S;           ///< line payload bytes (power of two >= 8; 1 = contiguous input) and line stride
    int B;               ///< time blocks per launch; each block = N time samples x 2 polarizations
    size_t xbytes;       ///< size of the input buffer in bytes (whole lines, headers included)
    const float* proto;  ///< N*P float32 prototype (plain: the even-zone (-1)^n is applied inside)
    const float* gain;   ///< [N/2][2] float32, per channel and polarization
    cl_platform_id plat;
    cl_device_id dev;
    cl_context ctx;
    cl_command_queue q;
};

/// Build the program and the constant tables. Throws std::runtime_error on any OpenCL error.
void* engine_init(const EngineParams& p);
/// Enqueue the whole job, x -> out for all B blocks, as one kernel on p.q. Does not block.
void engine_run(void* e, cl_mem x, cl_mem out, cl_uint nwait = 0, const cl_event* wait = nullptr,
                cl_event* done = nullptr);
/// One line describing the configuration (work-group size, scratch, register spills), for the log.
const char* engine_describe(void* e);
/// Release the engine's OpenCL objects.
void engine_free(void* e);

} // namespace maliFengineKernel

#endif
