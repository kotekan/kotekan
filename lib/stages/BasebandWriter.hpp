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
#include <memory>             // for unique_ptr
#include <mutex>              // for mutex
#include <string>             // for string
#include <unordered_map>      // for unordered_map
#include <vector>             // for vector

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
 * @conf   dump_timeout     Double (default 60). Close dump files when they
 *                          have been inactive this long (in seconds).
 *
 * @conf   max_frames_per_second Double (default 0) Maximum throughput in
 *                          frames/s at which data is taken out of the input
 *                          buffer, for the stage as a whole. Value of 0 or less
 *                          disabled the throttling.
 *
 * @conf   num_threads      Int (optional). Number of writer threads. Each
 *                          thread writes the frequencies with
 *                          `freq_id % num_threads` equal to its index and passes
 *                          over the rest, so each file has one writer and the
 *                          writes to disk run in parallel. With more than one
 *                          thread, each registers as its own consumer of `in_buf`
 *                          (`<stage name>/thread_<i>`). If not set, one thread per
 *                          CPU the stage may use, up to 8: the CPUs in its
 *                          `cpu_affinity` that the process is allowed to run on
 *                          (all of the process's if the list is empty), limited
 *                          by the container's CPU quota. The choice is logged at
 *                          startup.
 *
 * @par Metrics
 * @metric kotekan_baseband_writeout_in_progress
 *         Set to 1 when a frequency is being written to, 0 otherwise.
 *
 * @metric kotekan_baseband_writeout_active_events
 *         The number of events with any raw files still open
 *
 * @metric kotekan_writer_write_time_seconds
 *         The write time of the raw writer. An exponential moving average over ~10
 *         samples.
 *
 * @metric kotekan_writer_bytes_total
 *         Number of bytes written to files since the start of this stage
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
    // Convenience class just so we can have a pair of raw file and time with a single "string"
    // constructor that can be used from `map::emplace`
    class BasebandWriterDestination {
    public:
        BasebandWriterDestination(const std::string&, const uint32_t&);
        BasebandFileRaw file;
        double last_updated;
    };

    /// One writer thread: its consumer name on `in_buf` and the files it owns.
    struct WriterThread {
        uint32_t index;
        std::string consumer_name;

        /// The thread's open dump files, keyed by event id, then frequency id
        std::unordered_map<uint64_t, std::unordered_map<uint32_t, BasebandWriterDestination>>
            baseband_events;

        /// synchronizes access to `baseband_events` (this thread and the file-closing thread)
        std::mutex mtx;
    };

    /**
     * @brief take frames from `in_buf` and write this thread's share of them
     */
    void writer_loop(WriterThread& writer);

    /**
     * @brief write a frame of data into a baseband dump file
     *
     * @param writer   The writer thread whose files to use.
     * @param frame_id The id of the frame to write.
     */
    void write_data(WriterThread& writer, int frame_id);

    /**
     * @brief runs the loop to periodically close stale dump files
     */
    void close_old_events();

    // Parameters saved from the config file
    std::string _root_path;
    double _dump_timeout;
    double _max_frames_per_second;
    uint32_t _num_threads;
    uint32_t _frame_size;

    /// Input buffer to read from
    Buffer* in_buf;

    /// The writer threads' state
    std::vector<std::unique_ptr<WriterThread>> writers;

    /// notifies the file-closing thread (i.e., running `close_old_events`) to exit
    std::mutex closing_mtx;
    std::condition_variable stop_closing;
    /// tells the file-closing thread to exit; guarded by `closing_mtx`
    bool closing_stop = false;

    /// Keep track of the average write time; guarded by `stats_mtx`
    movingAverage write_time;
    std::mutex stats_mtx;

    /// Number of threads writing a frame right now; guarded by `stats_mtx`
    int writes_in_progress = 0;

    /// Number of writer threads with files open for each event; guarded by `stats_mtx`.
    /// Lock order: a writer's `mtx` first, then `stats_mtx`.
    std::unordered_map<uint64_t, int> active_events;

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
