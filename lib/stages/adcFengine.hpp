/**
 * @file
 * @brief Base of the SBC GPU F-engines (@ref maliFengine, @ref cudaFengine): raw ADC lines to int4 spectra.
 *  - adcFengine : public kotekan::Stage
 */

#ifndef ADC_FENGINE_HPP
#define ADC_FENGINE_HPP

#include "Config.hpp"            // for Config
#include "Stage.hpp"             // for Stage
#include "buffer.hpp"            // for Buffer
#include "bufferContainer.hpp"   // for bufferContainer
#include "prometheusMetrics.hpp" // for Counter, Gauge

#include <stdint.h> // for int64_t, uint8_t
#include <string>   // for string
#include <vector>   // for vector

/**
 * @class adcFengine
 * @brief Polyphase filter bank on an SBC GPU: 2-polarization uint8 ADC samples in, CHORD int4 voltages out.
 *
 * Each input frame holds raw ADC data as the FPGA sends it over CSI-2: offset-binary uint8, two
 * polarizations interleaved per time sample (x0 y0 x1 y1 ...), in lines of @c line_payload bytes, each
 * preceded by the FPGA's 8-byte header and padded to @c line_stride bytes (the V4L2 bytesperline). With
 * @c line_payload 0 the frame is contiguous samples. A frame must hold a whole number of transforms of
 * N = 2 * @c spectrum_length time samples.
 *
 * Each block of N time samples becomes one spectrum per polarization: a @c num_taps polyphase fold with
 * the @c pfb_window prototype (the same design as @ref fftwEngine, pfbPrototype.hpp), a real FFT of length N,
 * times quant_gain x channel_gains[j], rounded half-even and clipped to [-7, 7]. The fold reads the
 * previous frame's last num_taps - 1 blocks: when the input's fpga_seq_num is continuous, the backend
 * keeps those blocks from the previous frame; after a gap (or on the first frame) the first num_taps - 1
 * spectra see zeros for the missing history and are counted in lost_timesamples.
 *
 * Channels: N/2 per polarization, the ADC's DC bin dropped. In odd Nyquist zones channel j is r2c bin j+1;
 * in even zones the spectrum comes out un-inverted (channel j is at (z-1) fs/2 + j fs/N). The output
 * metadata's coarse_freq holds CHORD frequency ids (freq = floor(z/2) fs +- id fs/N, down in even zones):
 * j+1 in odd zones, N/2-j in even zones.
 *
 * This class holds everything that does not depend on the GPU: the configuration and its checks, the
 * PFB history bookkeeping across frames, the output metadata and the metrics. A backend implements
 * gpu_setup() and gpu_run(): @ref maliFengine (OpenCL, Mali-G610 on the Orange Pi 5 Pro) and
 * @ref cudaFengine (CUDA + cuFFT, Jetson Orin Nano).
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
 * @conf zero_copy        Bool (default true). Let the GPU read and write the kotekan frames in place
 *                        instead of copying them (how is the backend's).
 *
 * @par Metrics (prefix kotekan_malifengine_ or kotekan_cudafengine_, after the backend)
 * @metric kotekan_<backend>_gpu_seconds  Wall time of the last frame's GPU work (copies included).
 * @metric kotekan_<backend>_history_restarts_total  Frames whose first num_taps - 1 spectra lacked the
 *                                                     previous frame (first frame, or a gap).
 *
 * @author Calvin Leung
 */
class adcFengine : public kotekan::Stage {
public:
    void main_thread() override;

protected:
    /// @p backend: the stage type ("maliFengine", "cudaFengine"), for messages and metric names.
    adcFengine(kotekan::Config& config, const std::string& unique_name,
               kotekan::bufferContainer& buffer_container, const std::string& backend);

    /// Set up the GPU; called once, at the start of main_thread. Throws std::runtime_error on failure.
    virtual void gpu_setup() = 0;
    /**
     * Run the F-engine on input frame @p frame_in (host address @p in) into output frame @p frame_out
     * (@p out), and wait until it is done. With @p hist_ok the first P-1 spectra read the previous
     * frame's last P-1 blocks, which the backend kept at its previous call; otherwise zeros. When P > 1
     * the backend keeps this frame's last P-1 blocks for the next call. Throws std::runtime_error.
     */
    virtual void gpu_run(int frame_in, uint8_t* in, int frame_out, uint8_t* out, bool hist_ok) = 0;

    Buffer* in_buf;
    Buffer* out_buf;
    const std::string _backend;

    // Configuration
    int _N, _L, _P, _zone;
    int _line_payload, _line_stride; ///< 0, 0 for contiguous input
    int64_t _samples_per_frame;      ///< ADC time samples per input frame
    int _B;                          ///< spectra per frame
    bool _zero_copy;
    std::vector<float> _proto; ///< N * P prototype (plain: the even-zone (-1)^n is the backend's)
    std::vector<float> _gain;  ///< [L][2]

private:
    bool _config_ok = false; ///< the constructor's checks passed
    std::vector<int> _coarse_freq, _upchan_factor, _upchan_index;
    kotekan::prometheus::Gauge* _m_gpu_seconds = nullptr;
    kotekan::prometheus::Counter* _m_restarts = nullptr;
};

#endif
