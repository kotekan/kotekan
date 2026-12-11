// 8-bit FRB beam quantizer for CHIME, using the float16 FRB beamformer and CHIME's
// sending-to-Bonsai network format

#ifndef CUDA_QUANTIZE_KERNEL_8_HPP
#define CUDA_QUANTIZE_KERNEL_8_HPP

#include "DataType.hpp"

#include <cstdint>
#include <cuda_runtime.h>

// Quantize the FRB beams to unsigned 8 bits in chunks of 16 times and 16 frequencies. Each chunk
// has a float16 offset and scale, and a code n is reconstructed as `offset + scale * n`. The
// minimum and maximum of the chunk's valid finite samples map to the outer edges of the codes 1 and
// 254. Code 0 marks an invalid sample: masked, nan, or infinity. Code 255 is unused. A chunk whose
// offset or scale would not be finite (no valid finite samples, or float16 overflow) has offset and
// scale 0.
//
// `pl_mask[time * pl_mask_stride + freq]` is the packet loss mask of the input (1 = valid). Masked
// samples, nan, and infinity are skipped when choosing each chunk's offset and scale.
void cpu_quantize8(const float16_t* input, const std::uint8_t* pl_mask, int pl_mask_stride,
                   float16_t* outputf, std::uint8_t* outputi);

void gpu_quantize8(const float16_t* input, const std::uint8_t* pl_mask, int pl_mask_stride,
                   float16_t* outputf, std::uint8_t* outputi, cudaStream_t stream);

#endif // #ifndef CUDA_QUANTIZE_KERNEL_8_HPP
