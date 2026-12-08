/**
 * @file
 * @brief F-engine on the Mali GPU of an SBC (OpenCL): raw ADC lines to int4 spectra.
 *  - maliFengine : public adcFengine
 */

#ifndef MALI_FENGINE_HPP
#define MALI_FENGINE_HPP

#include "Config.hpp"            // for Config
#include "adcFengine.hpp"        // for adcFengine
#include "buffer.hpp"            // for Buffer
#include "bufferContainer.hpp"   // for bufferContainer
#include "maliFengineKernel.hpp" // for cl_mem, ...

#include <stdint.h> // for intptr_t, uint8_t
#include <string>   // for string
#include <vector>   // for vector

/**
 * @class maliFengine
 * @brief @ref adcFengine on the Mali-G610 of the Orange Pi 5 Pro (OpenCL).
 *
 * The whole chain is one OpenCL kernel (maliFengineKernel.cpp, the Test 9 kernel), so only the uint8
 * input and the int4 output touch memory. The PFB history across frames: this frame's first P-1 spectra
 * are recomputed from a small staging copy of the frame boundary (the previous frame's last P-1 blocks
 * and this frame's first P-1).
 *
 * Zero copy: frames from a DMA heap (Buffer option @c dma_heap) are imported as dma-bufs
 * (cl_arm_import_memory), other frames as host memory; if either import fails, or with
 * @c zero_copy false, the stage copies through device buffers instead.
 *
 * Configuration, buffers and metrics: see @ref adcFengine (metric prefix kotekan_malifengine_).
 *
 * Needs the Mali OpenCL driver at run time (on the Orange Pi: OCL_ICD_VENDORS and LD_LIBRARY_PATH for the
 * libmali blob, see GOTCHAS).
 *
 * @author Calvin Leung
 */
class maliFengine : public adcFengine {
public:
    maliFengine(kotekan::Config& config, const std::string& unique_name,
                kotekan::bufferContainer& buffer_container);
    ~maliFengine() override;

protected:
    /// Platform, device, context, queue, the two kernel engines, frame imports, staging buffers.
    void gpu_setup() override;
    void gpu_run(int frame_in, uint8_t* in, int frame_out, uint8_t* out, bool hist_ok) override;

private:
    /// Release everything gpu_setup made.
    void cl_teardown();
    /// Import frame @p id of @p buf into OpenCL (dma-buf if it has one, else host memory); 0 on failure.
    cl_mem import_frame(Buffer* buf, int id, cl_mem_flags flags);
    /// Enqueue copies of payload bytes [a, b) of an input frame (line layout) to @p dst at offset @p d.
    void copy_payload(cl_mem src, size_t a, size_t b, cl_mem dst, size_t d);

    cl_platform_id _plat = nullptr;
    cl_device_id _dev = nullptr;
    cl_context _ctx = nullptr;
    cl_command_queue _q = nullptr;
    void* _eng = nullptr;      ///< the frame: B spectra from the line layout, zero history
    void* _eng_hist = nullptr; ///< the frame boundary: 2(P-1) blocks from the contiguous staging buffer
    std::vector<cl_mem> _in_mem, _out_mem; ///< imported frames (empty when copying)
    cl_mem _in_dev = nullptr, _out_dev = nullptr;     ///< device copies when not importing
    cl_mem _stage = nullptr, _stage_out = nullptr;    ///< history staging: input, output
    typedef cl_mem (*import_fn)(cl_context, cl_mem_flags, const intptr_t*, void*, size_t, cl_int*);
    import_fn _import = nullptr;
};

#endif
