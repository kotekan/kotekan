/*****************************************
@file
@brief Form a single tied-array beam from baseband dump frames, as they arrive.
- BasebandBeamformer : public kotekan::Stage
*****************************************/
#ifndef BASEBAND_BEAMFORMER_HPP
#define BASEBAND_BEAMFORMER_HPP

#include "BasebandMetadata.hpp"  // for BasebandMetadata
#include "Config.hpp"            // for Config
#include "NDArray.hpp"           // for GenericNDArray
#include "Stage.hpp"             // for Stage
#include "buffer.hpp"            // for Buffer
#include "bufferContainer.hpp"   // for bufferContainer
#include "prometheusMetrics.hpp" // for Counter, Gauge
#include "restServer.hpp"        // for connectionInstance

#include "json.hpp" // for json

#include <atomic>             // for atomic
#include <cmath>              // for NAN
#include <complex>            // for complex
#include <condition_variable> // for condition_variable
#include <cstdint>            // for uint64_t, uint32_t, int64_t
#include <deque>              // for deque
#include <map>                // for map
#include <memory>             // for shared_ptr
#include <mutex>              // for mutex
#include <string>             // for string
#include <thread>             // for thread
#include <vector>             // for vector

/**
 * @class BasebandBeamformer
 * @brief Beamform each baseband dump to one pointing while its frames arrive.
 *
 * For every event this stage forms one tied-array beam (both polarisations) at
 * the RA/Dec it is given over REST, and emits each frequency of the beam as one
 * frame of `out_buf` once all of that frequency's samples have arrived (or the
 * event has gone quiet for `idle_timeout` seconds).
 *
 * Only the central `max_samples` samples of each frequency's dump are kept (as
 * the baseband pipeline's `--max-seconds`), starting on a multiple of 64 samples.
 *
 * Weights are the fringestop phase at the dump's midpoint (per frequency) times
 * the conjugate gain, from:
 *  - the feed geometry in `layout_file` (written by baseband-analysis'
 *    `realtime-singlebeam export-layout`): per input in frame order, `chan_id`,
 *    `x` and `y` positions / c (s), static `delay` (s) and `pol` (0: S, 1: E,
 *    -1: not a feed);
 *  - the daily gain solution `config.get_cal_file` would pick for the event
 *    (closest in time, made after the FPGA restart, passing `gain_assessment`),
 *    from `gains_dir`, or `gain_file` for every event.
 *
 * Each frame is 512 samples x `num_elements` inputs of 4+4-bit offset-encoded
 * complex data (re = (b >> 4) - 8, im = (b & 15) - 8); a 0 byte is a missing
 * sample, and makes that polarisation's beam sample NaN. Samples that never
 * arrive are NaN as well.
 *
 * Feed it with a `Valve` from the receive buffer: this stage may wait (for an
 * event's pointing, or for `out_buf`), and must never hold up the disk writer.
 *
 * @par Buffers
 * @buffer in_buf  Baseband frames.
 *         @buffer_format ndarray int4x2_swapped_withoffset [T=samples_per_data_set]
 *                        [I=num_elements]
 *         @buffer_metadata BasebandMetadata
 * @buffer out_buf One frequency of a beam per frame.
 *         @buffer_format ndarray cfloat32 [P=2][T=max_samples]
 *         @buffer_metadata SingleBeamMetadata
 *
 * @conf  num_elements         Int. Inputs per sample (2048).
 * @conf  samples_per_data_set Int. Samples per frame (512).
 * @conf  max_samples          Int. Samples kept per frequency (e.g. 97280 for 0.25 s).
 * @conf  layout_file          String. HDF5 feed geometry (see above).
 * @conf  gains_dir            String. Daily gain solutions directory, with `hdf5_files/`
 *                             and the `broker_*_scl` directories. Or:
 * @conf  gain_file            String. One gain file for every event.
 * @conf  num_threads          Int (default 4). Kernel threads.
 * @conf  event_wait           Double (default 60). Seconds to wait for an event's pointing
 *                             before skipping its frames.
 * @conf  idle_timeout         Double (default 5). Seconds without frames before an event is
 *                             closed and its incomplete frequencies emitted.
 * @conf  gain_refresh_interval Double (default 600). Seconds between looks for a new gain
 *                             solution; the newest good one is assessed and loaded in the
 *                             background (and at startup), so a live event finds it ready.
 * @conf  gain_preload_time    Double (default 0: now). Unix time to preload gains for, e.g.
 *                             the date of an old event being replayed.
 *
 * @par REST endpoints
 * @endpoint /<unique_name>/event  POST {"event_id": int, "ra_cirs": deg, "dec_cirs": deg,
 *           "dm": float, and optionally "ra": deg, "dec": deg, "beam_no": int,
 *           "dm_error": float, "dm_range": float, "max_seconds": float}: the pointing, DM,
 *           search parameters and window of an event, before or while its frames arrive.
 *           The pointing is in CIRS at the time of the dump; the telescope object's Earth
 *           orientation parameters take it to the telescope frame, so its EOP table must be
 *           kept current (`eop_updatable_config`). "ra" and "dec" (J2000) are only recorded in
 *           the output file. `max_seconds` is rounded to the nearest 1024 samples (as the
 *           pipeline's `--max-seconds`) and capped at `max_samples`.
 *
 * When an event closes, a marker frame (no data, `end_of_event` = 1, `event_nfreq` = the
 * number of frequencies sent) follows its last frequency on `out_buf`.
 * @endpoint /<unique_name>/status GET  Events in progress.
 *
 * @par Metrics
 * @metric kotekan_baseband_beamformer_frames_total            Frames beamformed.
 * @metric kotekan_baseband_beamformer_frames_skipped_total    Frames without a pointing.
 * @metric kotekan_baseband_beamformer_frequencies_total       Frequencies emitted.
 * @metric kotekan_baseband_beamformer_kernel_seconds          Kernel time of the last event
 *                                                             closed, over its frequencies.
 * @metric kotekan_baseband_beamformer_close_seconds           Last event closed: seconds from
 *                                                             its last frame to closing it.
 */
class BasebandBeamformer : public kotekan::Stage {
public:
    BasebandBeamformer(kotekan::Config& config, const std::string& unique_name,
                       kotekan::bufferContainer& buffer_container);
    ~BasebandBeamformer() override;

    void main_thread() override;

private:
    /// Pointing and DM of an event, as posted.
    struct Pointing {
        double ra_cirs;  ///< degrees
        double dec_cirs; ///< degrees
        double ra = NAN; ///< J2000 degrees, if given (recorded, not used)
        double dec = NAN;
        double dm;
        int64_t beam_no = -1;    ///< L1 beam, if given
        double dm_error = 0;     ///< L1's DM error, if given
        double dm_range = 0;     ///< DM search half-range, if given (0: the writer's rule)
        int64_t max_samples = 0; ///< window asked for, in samples (0: the configured one)
        double posted = 0;       ///< monotonic seconds
    };

    /// One frequency of one event's beam.
    struct FreqBeam {
        uint64_t event_id;
        uint32_t freq_id;
        uint64_t time0_fpga = 0; ///< first sample of the kept window
        double time0_ctime = 0;
        double time0_ctime_offset = 0;
        /// as the dump's BasebandMetadata
        uint64_t event_start_fpga = 0;
        uint64_t event_end_fpga = 0;
        uint64_t fpga0_ns = 0;
        int32_t num_elements = 0;
        double first_packet_recv_time = 0;
        double fringestop_ctime = 0;
        int64_t ntime = 0;
        Pointing pointing;
        std::string gain_path;
        /// weights: real and imaginary parts for pol 0 then pol 1, [4][num_elements]
        std::vector<float> weights;
        /// membership of each input in pol 0 and pol 1 (0 or 0xff), [2][num_elements]
        std::vector<uint8_t> members;
        /// the beam, float [2 pol][ntime][re, im], NaN where no sample arrived
        std::vector<float> beam;
        std::atomic<int64_t> samples{0};
        std::atomic<int64_t> frames{0};
        std::atomic<bool> emitted{false};
        std::atomic<int64_t> kernel_ns{0}; ///< kernel time, summed over frames
        /// a marker sent after the event's last frequency: no data, `event_nfreq` set
        bool end_of_event = false;
        int32_t event_nfreq = 0;
    };

    /// One event in progress.
    struct Event {
        uint64_t event_id;
        double first_seen;    ///< monotonic seconds
        double last_seen;     ///< monotonic seconds
        bool skipped = false; ///< no pointing arrived in time
        bool ready = false;   ///< pointing and gains known
        Pointing pointing;
        std::string gain_path;
        /// gains in frame order, [freq][num_elements]
        std::shared_ptr<std::vector<std::complex<float>>> gains;
        std::map<uint32_t, std::shared_ptr<FreqBeam>> freqs;
        int inflight = 0; ///< frames handed to the kernel threads and not yet done
        int64_t frames_skipped = 0;
    };

    /// A frame handed to a kernel thread.
    struct Job {
        int frame_id;
        std::shared_ptr<FreqBeam> beam;
        int64_t start;                           ///< first beam sample written
        int64_t row;                             ///< first frame row used
        int64_t n;                               ///< number of samples
        std::shared_ptr<std::atomic<bool>> done; ///< set when the frame can be released
    };

    // REST
    void event_callback(kotekan::connectionInstance& conn, nlohmann::json& json);
    void status_callback(kotekan::connectionInstance& conn);

    // per event / frequency setup (main thread)
    bool prepare_event(Event& event, const BasebandMetadata& meta);
    std::shared_ptr<FreqBeam> make_freq_beam(Event& event, const BasebandMetadata& meta);

    // gains
    std::string choose_gain_file(double event_time, double restart_time);
    bool gain_file_is_good(const std::string& h5_name);
    std::shared_ptr<std::vector<std::complex<float>>> load_gains(const std::string& path);

    // threads
    void kernel_loop();
    void output_loop();
    void closer_loop();
    /// keep the newest good gain solution assessed and loaded, so events don't wait for it
    void refresher_loop();
    void emit(const std::shared_ptr<FreqBeam>& beam);
    /// mark finished frames empty, in order; call with `_done_mtx` held
    void release_done_frames();

    // the dot product
    void beamform_rows(const uint8_t* frame, int64_t row, int64_t n, const FreqBeam& fb,
                       float* out) const;

    // config
    uint32_t _num_elements;
    uint32_t _samples_per_frame;
    int64_t _max_samples;
    std::string _gains_dir;
    std::string _gain_file;
    uint32_t _num_threads;
    double _event_wait;
    double _idle_timeout;
    double _sample_s;   ///< one sample, from the telescope
    uint32_t _num_freq; ///< frequencies in a gain solution, from the telescope
    double _gain_refresh_interval;
    double _gain_preload_time;

    // layout, in frame order
    std::vector<uint16_t> _chan_id;
    std::vector<double> _x, _y, _delay;
    std::vector<int8_t> _pol;

    Buffer* in_buf;
    Buffer* out_buf;

    // events: pointings posted over REST, and events in progress
    std::mutex _events_mtx;
    std::condition_variable _pointing_cv;
    std::map<uint64_t, Pointing> _pointings;
    std::map<uint64_t, std::shared_ptr<Event>> _events;
    /// events closed recently (monotonic close time): their late frames are skipped
    std::map<uint64_t, double> _closed;

    // gains: verdicts per solution and the solutions loaded
    std::mutex _gains_mtx;
    std::map<std::string, bool> _gain_verdicts;
    std::map<std::string, std::shared_ptr<std::vector<std::complex<float>>>> _gain_cache;

    // kernel threads
    std::mutex _jobs_mtx;
    std::condition_variable _jobs_cv;
    std::deque<Job> _jobs;
    std::vector<std::thread> _kernel_threads;
    // frames in flight, in order; released (marked empty) from the front when done
    std::mutex _done_mtx;
    std::deque<std::pair<int, std::shared_ptr<std::atomic<bool>>>> _inflight_frames;
    /// signalled when frames are released, so the main loop never holds every frame of in_buf
    std::condition_variable _done_cv;

    // output
    std::mutex _out_mtx;
    std::condition_variable _out_cv; ///< only the output thread waits on it
    /// the closer and refresher wait on this for shutdown: on `_out_cv` they could take the
    /// wakeup meant for the output thread and leave an event's last frame unemitted
    std::condition_variable _stop_cv;
    std::deque<std::shared_ptr<FreqBeam>> _to_emit;
    std::thread _output_thread;
    std::thread _closer_thread;
    std::thread _refresher_thread;
    bool _threads_stop = false;

    kotekan::prometheus::Counter& _frames_metric;
    kotekan::prometheus::Counter& _skipped_metric;
    kotekan::prometheus::Counter& _freqs_metric;
    kotekan::prometheus::Gauge& _kernel_seconds_metric;
    kotekan::prometheus::Gauge& _close_seconds_metric;
};

#endif // BASEBAND_BEAMFORMER_HPP
