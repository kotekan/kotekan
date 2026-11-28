/*****************************************
@file
@brief Write each event's single beam, with a DM and width search, to a singlebeam HDF5 file.
- SingleBeamWriter : public kotekan::Stage
*****************************************/
#ifndef SINGLE_BEAM_WRITER_HPP
#define SINGLE_BEAM_WRITER_HPP

#include "Config.hpp"             // for Config
#include "SingleBeamMetadata.hpp" // for SingleBeamMetadata
#include "Stage.hpp"              // for Stage
#include "buffer.hpp"             // for Buffer
#include "bufferContainer.hpp"    // for bufferContainer
#include "prometheusMetrics.hpp"  // for Counter, Gauge

#include <complex>            // for complex
#include <condition_variable> // for condition_variable
#include <cstdint>            // for int64_t, uint64_t
#include <deque>              // for deque
#include <map>                // for map
#include <memory>             // for shared_ptr
#include <mutex>              // for mutex
#include <string>             // for string
#include <thread>             // for thread
#include <vector>             // for vector

/**
 * @class SingleBeamWriter
 * @brief Collect an event's frequencies from BasebandDedisperser, search DM and width, and
 *        write `singlebeam_<event_id>.h5` in the layout of baseband-analysis' offline fast
 *        singlebeam (`FastSingleBeam._write`), plus the realtime attributes.
 *
 * An event is written when its end-of-event marker arrives. Frames keep their order from the
 * beamformer on, so the marker follows every frequency of the event that made it; fewer than
 * the marker announces is logged as a warning and the file is written with those. The search (a
 * port of baseband-analysis' `realtime/search.py`) starts at the trigger DM +- `dm_range`, on the
 * channels not flagged as RFI; its result goes into the file's `realtime_search` attribute and the
 * log.
 *
 * @par Buffers
 * @buffer in_buf Per-frequency products (see BasebandDedisperser).
 *         @buffer_metadata SingleBeamMetadata
 *
 * @conf  max_samples   Int. Samples per frequency (as the beamformer's).
 * @conf  out_dir       String. Where to write the files.
 * @conf  layout_file   String. The beamformer's layout file (its `index_map_input`).
 * @conf  dm_range      Double (default 5). Smallest DM search half-range around the trigger DM.
 * @conf  dm_search_errors Double (default 5). The half-range is at least this many times the
 *                      event's DM error. An event's own `dm_range` (from the REST post) wins.
 * @conf  fft_pad       Bool (default true). As the dedisperser's (recorded in the file).
 * @conf  latitude      Double (default CHIME). Degrees, for `tiedbeam_locations`.
 * @conf  longitude     Double (default CHIME). Degrees east.
 *
 * @par Metrics
 * @metric kotekan_singlebeam_events_written_total  Files written.
 * @metric kotekan_singlebeam_write_seconds         Search + write time of the last event.
 */
class SingleBeamWriter : public kotekan::Stage {
public:
    SingleBeamWriter(kotekan::Config& config, const std::string& unique_name,
                     kotekan::bufferContainer& buffer_container);

    void main_thread() override;

private:
    struct FreqProduct {
        SingleBeamMetadata meta;
        double taken = 0;                      ///< monotonic seconds the writer took the frame
        double copied = 0;                     ///< ... and had copied it out
        std::vector<std::complex<float>> beam; ///< [2][ntime]
        std::vector<float> power;              ///< [2][ntime]
        std::vector<float> norm;               ///< [ntime]
        std::vector<float> norm_ds;            ///< [ntime / 64]
    };

    struct EventData {
        uint64_t event_id = 0;
        std::vector<std::shared_ptr<FreqProduct>> freqs;
        int64_t expected = -1; ///< frequencies the end-of-event marker announces
        SingleBeamMetadata marker;
        double marker_taken = 0; ///< monotonic seconds the writer took the marker
    };

    void writer_loop();
    void write_event(EventData& ev);
    /// Log where the time went for each frequency and for the event
    void log_timing(const EventData& ev, double t_start, double t_search, double t_done) const;

    int64_t _max_samples;
    std::string _out_dir;
    std::string _layout_file;
    double _dm_range;
    double _dm_search_errors;
    bool _fft_pad;
    double _latitude;
    double _longitude;

    Buffer* in_buf;

    std::map<uint64_t, EventData> _events;

    std::mutex _queue_mtx;
    std::condition_variable _queue_cv;
    std::deque<EventData> _queue;
    bool _stop_writer = false;

    kotekan::prometheus::Counter& _written_metric;
    kotekan::prometheus::Gauge& _write_seconds_metric;
};

#endif // SINGLE_BEAM_WRITER_HPP
