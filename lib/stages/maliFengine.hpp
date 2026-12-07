/**
 * @file
 * @brief F-engine on the Mali GPU of an SBC (OpenCL): raw ADC lines to int4 spectra.
 *  - maliFengine : public kotekan::Stage
 */

#ifndef MALI_FENGINE_HPP
#define MALI_FENGINE_HPP

#include "Config.hpp"            // for Config
#include "Stage.hpp"             // for Stage
#include "buffer.hpp"            // for Buffer
#include "bufferContainer.hpp"   // for bufferContainer
#include "maliFengineKernel.hpp" // for cl_mem, ...
#include "prometheusMetrics.hpp" // for Counter, Gauge

#include <stdint.h> // for int64_t
#include <string>   // for string
#include <vector>   // for vector

/**
 * @class maliFengine
 * @brief Polyphase filter bank on the GPU: 2-polarization uint8 ADC samples in, CHORD int4 voltages out.
 *
 * Each input frame holds raw ADC data as the FPGA sends it over CSI-2: offset-binary uint8, two
 * polarizations interleaved per time sample (x0 y0 x1 y1 ...), in lines of @c line_payload bytes, each
 * preceded by the FPGA's 8-byte header and padded to @c line_stride bytes (the V4L2 bytesperline). With
 * @c line_payload 0 the frame is contiguous samples. A frame must hold a whole number of transforms of
 * N = 2 * @c spectrum_length time samples.
 *
 * Each block of N time samples becomes one spectrum per polarization: a @c num_taps polyphase fold with
 * the @c pfb_window prototype (the same design as @ref fftwEngine, pfbPrototype.hpp), a real FFT of length N,
 * times quant_gain x channel_gains[j], rounded half-even and clipped to [-7, 7]. The whole chain is one
 * OpenCL kernel (maliFengineKernel.cpp, the Test 9 kernel), so only the uint8 input and the int4 output
 * touch memory. The fold reads the previous frame's last num_taps - 1 blocks: when the input's
 * fpga_seq_num is continuous, those spectra are recomputed from a small staging copy of the frame
 * boundary; after a gap (or on the first frame) they see zeros for the missing history and are counted in
 * lost_timesamples.
 *
 * Channels: N/2 per polarization, the ADC's DC bin dropped. In odd Nyquist zones channel j is r2c bin j+1;
 * in even zones the spectrum comes out un-inverted (channel j is at (z-1) fs/2 + j fs/N). The output
 * metadata's coarse_freq holds CHORD frequency ids (freq = floor(z/2) fs +- id fs/N, down in even zones):
 * j+1 in odd zones, N/2-j in even zones.
 *
 * Zero copy: frames from a DMA heap (Buffer option @c dma_heap) are imported as dma-bufs
 * (cl_arm_import_memory), other frames as host memory; if either import fails, or with
 * @c zero_copy false, the stage copies through device buffers instead.
 *
 * Needs the Mali OpenCL driver at run time (on the Orange Pi: OCL_ICD_VENDORS and LD_LIBRARY_PATH for the
 * libmali blob, see GOTCHAS).
 *
 * @par Buffers
 * @buffer in_buf Raw ADC frames, from @ref v4l2Input (line headers) or any producer.
 *     @buffer_format uint8 lines: [8-byte header][line_payload bytes][padding to line_stride]
 *     @buffer_metadata chordMetadata; fpga_seq_num = index of the frame's first ADC time sample
 * @buffer out_buf Voltages, an ndarray buffer of int4x2_swapped_withoffset with extents
 *                 [frame time samples / N, spectrum_length, 2, 1] (T, F, P, D) and a quantity_name
 *                 (e.g. "E"), which names the array in the metadata.
 *     @buffer_format int4x2_swapped_withoffset
 *     @buffer_metadata chordMetadata; fpga_seq_num = input fpga_seq_num / N (one per spectrum)
 *
 * @conf spectrum_length  Int (default 8192). Channels per polarization; FFT length N = 2 x spectrum_length,
 *                        a power of two from 256 to 16384.
 * @conf num_taps         Int (default 4). PFB taps; 1 is a plain FFT.
 * @conf pfb_window       String (default "hamming"). "rect", "hann", "hamming" or "blackman".
 * @conf nyquist_zone     Int (default 1). Nyquist zone of the ADC (>= 1).
 * @conf quant_gain       Float (default 1). Gain before requantization; the fold divides by N/2 first, as
 *                        in @ref fftwEngine.
 * @conf channel_gains    Float array of spectrum_length (optional). Per-channel gain, times quant_gain.
 * @conf line_payload     Int (default 0). Payload bytes per line (a power of two >= 8), each line preceded
 *                        by an 8-byte header; 0 = contiguous samples, no headers.
 * @conf line_stride      Int (default line_payload + 8). Bytes per line in the frame (the V4L2 bytesperline).
 * @conf zero_copy        Bool (default true). Import the frames into OpenCL instead of copying them.
 *
 * @par Metrics
 * @metric kotekan_malifengine_gpu_seconds  Wall time of the last frame's GPU work (enqueue to finish).
 * @metric kotekan_malifengine_history_restarts_total  Frames whose first num_taps - 1 spectra lacked the
 *                                                       previous frame (first frame, or a gap).
 *
 * @author Calvin Leung
 */
class maliFengine : public kotekan::Stage {
public:
    maliFengine(kotekan::Config& config, const std::string& unique_name,
                kotekan::bufferContainer& buffer_container);
    ~maliFengine() override;

    void main_thread() override;

private:
    /// Platform, device, context, queue, the two kernel engines, frame imports, staging buffers.
    void cl_setup();
    /// Release everything cl_setup made.
    void cl_teardown();
    /// Import frame @p id of @p buf into OpenCL (dma-buf if it has one, else host memory); 0 on failure.
    cl_mem import_frame(Buffer* buf, int id, cl_mem_flags flags);
    /// Enqueue copies of payload bytes [a, b) of an input frame (line layout) to @p dst at offset @p d.
    void copy_payload(cl_mem src, size_t a, size_t b, cl_mem dst, size_t d);

    Buffer* in_buf;
    Buffer* out_buf;

    // Configuration
    int _N, _L, _P, _zone;
    int _line_payload, _line_stride; ///< 0, 0 for contiguous input
    int64_t _samples_per_frame;      ///< ADC time samples per input frame
    int _B;                          ///< spectra per frame
    bool _zero_copy;
    std::vector<float> _proto; ///< N * P prototype
    std::vector<float> _gain;  ///< [L][2]
    std::vector<int> _coarse_freq, _upchan_factor, _upchan_index;

    // OpenCL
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

    kotekan::prometheus::Gauge* _m_gpu_seconds = nullptr;
    kotekan::prometheus::Counter* _m_restarts = nullptr;
};

#endif
