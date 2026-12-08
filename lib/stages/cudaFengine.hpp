/**
 * @file
 * @brief F-engine on the GPU of a Jetson (CUDA + cuFFT): raw ADC lines to int4 spectra.
 *  - cudaFengine : public adcFengine
 */

#ifndef CUDA_FENGINE_HPP
#define CUDA_FENGINE_HPP

#include "Config.hpp"          // for Config
#include "adcFengine.hpp"      // for adcFengine
#include "buffer.hpp"          // for Buffer
#include "bufferContainer.hpp" // for bufferContainer

#include <stdint.h> // for uint8_t
#include <string>   // for string
#include <vector>   // for vector

/**
 * @class cudaFengine
 * @brief @ref adcFengine on the GPU of the Jetson Orin Nano (CUDA): fold, cuFFT R2C, quantize.
 *
 * Three kernels per frame (cudaFengineKernel.cu; the J1 / Test 8 port of the Mali 3-kernel path, 2100-2566 MS/s
 * per polarization at N = 256..16384, so far above the 1 GbE limit that no fused kernel is needed). The PFB
 * history across frames: the engine keeps the frame's last P-1 blocks in a device buffer, and the next frame's
 * fold reads them in place of blocks -(P-1)..-1.
 *
 * Zero copy: the Jetson's GPU shares DRAM with the CPU. The kotekan frames (ordinary page-aligned memory, which
 * the Tegra VI fills through V4L2 USERPTR) are registered with cudaHostRegister at start-up, and the kernels read
 * the input and write the output in place. If registration fails, or with @c zero_copy false, the stage copies
 * through device buffers instead.
 *
 * Configuration, buffers and metrics: see @ref adcFengine (metric prefix kotekan_cudafengine_).
 *
 * Built when CMake finds a CUDA compiler and cuFFT, independent of USE_CUDA (on the Jetson:
 * -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc).
 *
 * @author Calvin Leung
 */
class cudaFengine : public adcFengine {
public:
    cudaFengine(kotekan::Config& config, const std::string& unique_name,
                kotekan::bufferContainer& buffer_container);
    ~cudaFengine() override;

protected:
    /// Device, stream, kernel engine, frame registration or device buffers.
    void gpu_setup() override;
    void gpu_run(int frame_in, uint8_t* in, int frame_out, uint8_t* out, bool hist_ok) override;

private:
    /// Register every frame of @p buf with CUDA and fill @p dev with their device addresses; on any failure
    /// undo and return false.
    bool register_frames(Buffer* buf, std::vector<uint8_t*>& dev);
    void teardown();

    void* _stream = nullptr; ///< cudaStream_t
    void* _eng = nullptr;
    std::vector<uint8_t*> _in_reg, _out_reg; ///< device addresses of registered frames (empty when copying)
    std::vector<void*> _registered;          ///< host addresses to unregister
    uint8_t* _in_dev = nullptr;              ///< device copies when not registered
    uint8_t* _out_dev = nullptr;
};

#endif
