/*****************************************
@file
@brief Coherently dedisperse each frequency of a single beam and compute its power.
- BasebandDedisperser : public kotekan::Stage
*****************************************/
#ifndef BASEBAND_DEDISPERSER_HPP
#define BASEBAND_DEDISPERSER_HPP

#include "Config.hpp"            // for Config
#include "NDArray.hpp"           // for GenericNDArray
#include "Stage.hpp"             // for Stage
#include "buffer.hpp"            // for Buffer
#include "bufferContainer.hpp"   // for bufferContainer
#include "prometheusMetrics.hpp" // for Counter, Gauge

#include <atomic>             // for atomic
#include <condition_variable> // for condition_variable
#include <cstdint>            // for int64_t
#include <deque>              // for deque
#include <fftw3.h>            // for fftwf_plan
#include <map>                // for map
#include <memory>             // for shared_ptr
#include <mutex>              // for mutex
#include <string>             // for string
#include <thread>             // for thread
#include <vector>             // for vector

/**
 * @class BasebandDedisperser
 * @brief Per frequency of a single beam (from BasebandBeamformer): tail mask, intra-channel
 *        coherent dedispersion at the event's DM, power, and the normalised series the
 *        search uses.
 *
 * For each input frame (both polarisations of one frequency, `valid_to` complex64 samples):
 *  1. tail mask: everything after the last sample where both polarisations are present is
 *     set to NaN (`tail` samples are kept); gaps before it stay NaN and count as zeros in
 *     the dedispersion, so lost frames cost only their own samples;
 *  2. coherent dedispersion of the first `tail` samples at the metadata's DM (FFTW), then
 *     power |x|^2 per polarisation;
 *  3. `norm`: the polarisation-summed power minus its median, over 1.4826 x MAD; the
 *     channel is flagged as RFI if more than 1% of samples are beyond 5 sigma;
 *  4. `norm_ds`: `norm` averaged over 64-sample bins (NaN-aware), to locate the burst.
 *
 * End-of-event marker frames pass through unchanged.
 *
 * @par Metrics
 * @metric kotekan_baseband_dedisperser_frequencies_total  Frequencies dedispersed.
 * @metric kotekan_baseband_dedisperser_frequency_seconds  Time to process the last frequency.
 *
 * @par Buffers
 * @buffer in_buf      One frequency of a beam per frame.
 *         @buffer_format ndarray cfloat32 [P=2][T=max_samples]
 *         @buffer_metadata SingleBeamMetadata
 * The four outputs hold the same frequency at the same frame index (they need the same
 * `num_frames`), NaN past each frequency's samples:
 * @buffer out_beam    The tail-masked beam.
 *         @buffer_format ndarray cfloat32 [P=2][T=max_samples]
 *         @buffer_metadata SingleBeamMetadata (`tail` and `rfi` set)
 * @buffer out_power   Dedispersed power.
 *         @buffer_format ndarray float32 [P=2][T=max_samples]
 *         @buffer_metadata SingleBeamMetadata
 * @buffer out_norm    Normalised, polarisation-summed power.
 *         @buffer_format ndarray float32 [T=max_samples]
 *         @buffer_metadata SingleBeamMetadata
 * @buffer out_norm_ds `norm` in 64-sample bins.
 *         @buffer_format ndarray float32 [T=max_samples / 64]
 *         @buffer_metadata SingleBeamMetadata
 *
 * @conf  max_samples   Int. Samples per frequency (as the beamformer's).
 * @conf  num_threads   Int (default 8). Frequencies processed at once. Every frequency of a
 *                      dump completes at its end, so this sets how fast that burst clears
 *                      (~7 ms each: 0.4 s for 1024 on 8 threads, 2.6 s on 2).
 */
class BasebandDedisperser : public kotekan::Stage {
public:
    BasebandDedisperser(kotekan::Config& config, const std::string& unique_name,
                        kotekan::bufferContainer& buffer_container);
    ~BasebandDedisperser() override;

    void main_thread() override;

    /// Shapes of the power outputs, for `max_samples` samples per frequency (the beam output's
    /// is SingleBeamMetadata::beam_frame_desc)
    static std::shared_ptr<kotekan::GenericNDArray> power_desc(int64_t max_samples);
    static std::shared_ptr<kotekan::GenericNDArray> norm_desc(int64_t max_samples);
    static std::shared_ptr<kotekan::GenericNDArray> norm_ds_desc(int64_t max_samples);

private:
    struct Job {
        int in_id;
        int out_id;
        std::shared_ptr<std::atomic<bool>> done;
    };

    void worker_loop();
    void process(const Job& job);
    void release_done();
    /// The beam output's metadata, copied to the other three outputs
    void copy_metadata(int out_id);
    /// FFTW plans for one length, created once (under the FFTW planner lock)
    std::pair<fftwf_plan, fftwf_plan> plans_for(int64_t n);

    int64_t _max_samples;
    uint32_t _num_threads;
    double _sample_us; ///< one sample, from the telescope

    Buffer* in_buf;
    Buffer* out_beam;
    Buffer* out_power;
    Buffer* out_norm;
    Buffer* out_norm_ds;

    kotekan::prometheus::Counter& _freqs_metric;
    kotekan::prometheus::Gauge& _freq_seconds_metric;

    std::mutex _plans_mtx;
    std::map<int64_t, std::pair<fftwf_plan, fftwf_plan>> _plans;

    std::mutex _jobs_mtx;
    std::condition_variable _jobs_cv;
    std::deque<Job> _jobs;
    bool _stop_workers = false;
    std::vector<std::thread> _workers;

    std::mutex _done_mtx;
    std::deque<Job> _inflight;
    /// signalled when frames are released, so the main loop never holds every frame of a buffer
    std::condition_variable _done_cv;
};

#endif // BASEBAND_DEDISPERSER_HPP
