/*****************************************
@file
@brief Baseband BasebandWriter stage.
- BasebandWriter : public
*****************************************/
#ifndef BASEBAND_WRITER_HPP
#define BASEBAND_WRITER_HPP

#include "BasebandFileRaw.hpp"   // for BasebandFileRaw
#include "Config.hpp"            // for Config
#include "Stage.hpp"             // for Stage
#include "buffer.hpp"            // for Buffer
#include "bufferContainer.hpp"   // for bufferContainer
#include "prometheusMetrics.hpp" // for Gauge, Counter
#include "visUtil.hpp"           // for movingAverage

#include <condition_variable> // for condition_variable
#include <cstdint>            // for uint32_t, uint64_t
#include <mutex>              // for mutex
#include <set>                // for set
#include <string>             // for string
#include <thread>             // for thread
#include <unordered_map>      // for unordered_map
#include <utility>            // for pair

/**
 * @class BasebandWriter
 * @brief
 *
 * @par Buffers
 * @buffer in_buf The buffer streaming data to write
 *         @buffer_format BasebandBuffer structured
 *         @buffer_metadata BasebandMetadata
 *
 * @conf   root_path        String. Location in filesystem to write to.
 *
 * @conf   frequencies_per_file Int (default 1). A file takes the frames of this many
 *                          frequency ids, in the order they arrive, and is named for
 *                          the first id of its block. A number larger than every
 *                          frequency id gives one file per event.
 *
 * @conf   dump_timeout     Double (default 60). Close dump files when they
 *                          have been inactive this long (in seconds).
 *
 * @conf   max_frames_per_second Double (default 0) Maximum throughput in
 *                          frames/s at which data is taken out of the input
 *                          buffer. Value of 0 or less disabled the throttling.
 *
 * @par Metrics
 * @metric kotekan_baseband_writeout_in_progress
 *         Set to 1 when a frequency is being written to, 0 otherwise.
 *
 * @metric kotekan_baseband_writeout_active_events
 *         The number of events with any raw files still open
 *
 * @metric kotekan_writer_write_time_seconds
 *         The time to hand a frame to its file, which does not wait for the disk and
 *         writes small frames in groups. An exponential moving average over ~10 samples.
 *
 * @metric kotekan_writer_bytes_total
 *         Number of bytes taken for the files since the start of this stage
 *
 * @note The on-disk file format is summarized in
 *       docs/sphinx/user/file_formats/chime_archive.rst. Any change to the
 *       file layout written by this stage should be reflected there.
 */
class BasebandWriter : public kotekan::Stage {
public:
    BasebandWriter(kotekan::Config& config, const std::string& unique_name,
                   kotekan::bufferContainer& buffer_container);

    void main_thread() override;

private:
    /// Write the frames of `in_buf` until the stage stops
    void write_frames();

    /// Tell the file-closing thread to exit, and wait for it
    void stop_closing_thread(std::thread& closing_thread);

    /**
     * @brief write a frame of data into a baseband dump file
     *
     * @param in_buf   The buffer the frame is in.
     * @param frame_id The id of the frame to write.
     */
    void write_data(Buffer* in_buf, int frame_id);

    /**
     * @brief runs the loop to periodically close stale dump files
     */
    void close_old_events();

    // Parameters saved from the config file
    std::string _root_path;
    uint32_t _frequencies_per_file;
    double _dump_timeout;
    double _max_frames_per_second;
    uint32_t _frame_size;

    /// Input buffer to read from
    Buffer* in_buf;

    // Convenience class just so we can have a pair of raw file and time with a single "string"
    // constructor that can be used from `map::emplace`
    class BasebandWriterDestination {
    public:
        BasebandWriterDestination(const std::string&, const uint32_t&);
        BasebandFileRaw file;
        double last_updated;
    };
    /// The files of an event, by the first frequency id of each
    using EventFiles = std::unordered_map<uint32_t, BasebandWriterDestination>;
    /// The set of active baseband dump files, keyed by their event id to
    /// frequency map (the first frequency id of a file)
    std::unordered_map<uint64_t, EventFiles> baseband_events;

    /// The files that the file-closing thread has taken out of the map and is closing, by
    /// event and first frequency id
    std::set<std::pair<uint64_t, uint32_t>> closing_files;

    /// synchronizes access to the event map and `closing_files`
    std::mutex mtx;

    /// notifies `write_data` that a file has left `closing_files`
    std::condition_variable file_closed;

    /// notifies the file-closing thread (i.e., running `close_old_events`)
    std::condition_variable stop_closing;

    /// tells the file-closing thread to exit; guarded by `mtx`
    bool closing_stop = false;

    /// Keep track of the average write time
    movingAverage write_time;

    // Prometheus metric to indicate when a per-frequency writeout is in progress
    kotekan::prometheus::Gauge& write_in_progress_metric;

    // Prometheus metric that counts the number of event dumps with files still open
    kotekan::prometheus::Gauge& active_event_dumps_metric;

    // Prometheus metric to expose the value of `write_time`
    kotekan::prometheus::Gauge& write_time_metric;

    // Prometheus counter of total bytes written by the stage
    kotekan::prometheus::Counter& bytes_written_metric;
};

#endif // BASEBAND_WRITER_HPP
