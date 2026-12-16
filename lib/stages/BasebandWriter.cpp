#include "BasebandWriter.hpp"

#include "BasebandFrameView.hpp" // for BasebandFrameView
#include "BasebandMetadata.hpp"  // for BasebandMetadata
#include "StageFactory.hpp"      // for REGISTER_KOTEKAN_STAGE
#include "kotekanLogging.hpp"    // for DEBUG, INFO, ERROR, FATAL_ERROR, WARN
#include "visUtil.hpp"           // for current_time, frameID, modulo, movingAverage

#include "fmt.hpp" // for compile_string_to_view, format, format_string

#include <algorithm>  // for max
#include <cerrno>     // for errno, EEXIST
#include <chrono>     // for duration, operator-, operator/, operator>, seconds, ste...
#include <cmath>      // for ceil
#include <cstring>    // for strerror
#include <exception>  // for exception
#include <fstream>    // for ifstream
#include <functional> // for bind, function, ref
#include <math.h>     // for round
#include <memory>     // for __shared_ptr_access, shared_ptr, make_unique
#include <ratio>      // for ratio
#include <stddef.h>   // for size_t
#include <stdexcept>  // for runtime_error
#include <sys/stat.h> // for mkdir, stat, S_ISDIR, S_IRGRP, S_IROTH, S_IRWXU, S_IXGRP, S_IXOTH
#include <thread>     // for sleep_for, thread
#include <tuple>      // for forward_as_tuple
#include <utility>    // for pair, piecewise_construct, move
#if !defined(MAC_OSX)
#include <sched.h> // for sched_getaffinity, cpu_set_t, CPU_ISSET, CPU_COUNT
#endif

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;
using kotekan::prometheus::Metrics;

REGISTER_KOTEKAN_STAGE(BasebandWriter);

namespace {

// Writer threads used when `num_threads` is not set: one per usable CPU, up to this many. Writing
// is mostly waiting on the disk, and every thread looks at every frame, so more threads than this
// add buffer overhead faster than they add throughput.
constexpr uint32_t MAX_AUTO_THREADS = 8;

// The CPU limit of the container (cgroup v2 `cpu.max`, or v1 `cpu.cfs_quota_us`), rounded up to
// whole CPUs; 0 if there is none.
uint32_t cgroup_cpu_limit() {
    double quota = -1, period = 0;
    std::ifstream v2("/sys/fs/cgroup/cpu.max");
    std::string q;
    if (v2 >> q >> period) {
        if (q != "max")
            quota = std::stod(q);
    } else {
        std::ifstream v1q("/sys/fs/cgroup/cpu/cpu.cfs_quota_us");
        std::ifstream v1p("/sys/fs/cgroup/cpu/cpu.cfs_period_us");
        if (!(v1q >> quota && v1p >> period))
            quota = -1;
    }
    if (quota <= 0 || period <= 0)
        return 0;
    return static_cast<uint32_t>(std::ceil(quota / period));
}

// CPUs this stage may run on: its `cpu_affinity` cores that the process is allowed to use (all
// the process's cores if the list is empty), capped by the container's CPU limit.
uint32_t usable_cpus(const std::vector<int>& cpu_affinity) {
    uint32_t n = std::max(1u, std::thread::hardware_concurrency());
#if !defined(MAC_OSX)
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
        n = static_cast<uint32_t>(CPU_COUNT(&allowed));
        if (!cpu_affinity.empty()) {
            uint32_t in_both = 0;
            for (int cpu : cpu_affinity)
                in_both += cpu >= 0 && cpu < CPU_SETSIZE && CPU_ISSET(cpu, &allowed) ? 1 : 0;
            if (in_both > 0)
                n = in_both;
        }
    }
#endif
    const uint32_t limit = cgroup_cpu_limit();
    if (limit > 0)
        n = std::min(n, limit);
    return std::max(1u, n);
}

} // namespace

BasebandWriter::BasebandWriterDestination::BasebandWriterDestination(const std::string& file_name,
                                                                     const uint32_t& frame_size) :
    file(file_name, frame_size), last_updated(current_time()) {}


BasebandWriter::BasebandWriter(Config& config, const std::string& unique_name,
                               bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&BasebandWriter::main_thread, this)),

    _root_path(config.get_default<std::string>(unique_name, "root_path", ".")),
    _dump_timeout(config.get_default<double>(unique_name, "dump_timeout", 60)),
    _max_frames_per_second(config.get_default<double>(unique_name, "max_frames_per_second", 0)),
    _num_threads(config.get_default<uint32_t>(unique_name, "num_threads", 0)),
    in_buf(get_buffer("in_buf")), write_in_progress_metric(Metrics::instance().add_gauge(
                                      "kotekan_baseband_writeout_in_progress", unique_name)),
    active_event_dumps_metric(
        Metrics::instance().add_gauge("kotekan_baseband_writeout_active_events", unique_name)),
    write_time_metric(
        Metrics::instance().add_gauge("kotekan_writer_write_time_seconds", unique_name)),
    bytes_written_metric(
        Metrics::instance().add_counter("kotekan_writer_bytes_total", unique_name)) {
    size_t metadata_size = BasebandMetadata().get_serialized_size();
    _frame_size = config.get<uint32_t>(unique_name, "samples_per_data_set")
                      * config.get<uint32_t>(unique_name, "num_elements")
                  + metadata_size;
    if (_num_threads == 0) {
        // Not set: one thread per CPU this stage may use, up to MAX_AUTO_THREADS
        const uint32_t cpus = usable_cpus(get_cpu_affinity());
        _num_threads = std::min(cpus, MAX_AUTO_THREADS);
        INFO("{:d} writer threads ({:d} usable CPUs, at most {:d})", _num_threads, cpus,
             MAX_AUTO_THREADS);
    } else {
        INFO("{:d} writer threads (num_threads)", _num_threads);
    }
    // Each writer thread is its own consumer of `in_buf`. A single thread keeps the stage's
    // name, so the default configuration registers exactly as before.
    for (uint32_t i = 0; i < _num_threads; ++i) {
        auto writer = std::make_unique<WriterThread>();
        writer->index = i;
        writer->consumer_name =
            _num_threads == 1 ? unique_name : fmt::format("{:s}/thread_{:d}", unique_name, i);
        in_buf->register_consumer(writer->consumer_name);
        writers.push_back(std::move(writer));
    }
}


void BasebandWriter::main_thread() {
    // The writer threads inherit this thread's CPU affinity, so apply it before starting them
    apply_cpu_affinity();

    std::thread closing_thread(&BasebandWriter::close_old_events, this);

    std::vector<std::thread> threads;
    for (auto& writer : writers) {
        threads.emplace_back(&BasebandWriter::writer_loop, this, std::ref(*writer));
    }
    for (auto& thread : threads) {
        thread.join();
    }

    {
        std::lock_guard<std::mutex> lk(closing_mtx);
        closing_stop = true;
    }
    stop_closing.notify_one();
    closing_thread.join();
}


void BasebandWriter::writer_loop(WriterThread& writer) {
    frameID frame_id(in_buf);
    const std::string& consumer_name = writer.consumer_name;

    // Each thread throttles to its share of the stage's maximum throughput
    const double max_frames_per_second = _max_frames_per_second / _num_threads;
    auto period_start = std::chrono::steady_clock::now();
    unsigned int frames_in_period = 0;

    try {
        while (!stop_thread) {
            // Wait for the buffer to be filled with data
            if (in_buf->wait_for_full_frame(consumer_name, frame_id) == nullptr) {
                break;
            }

            // Pass over the frequencies the other writer threads write
            if (_num_threads > 1
                && BasebandFrameView(in_buf, frame_id).metadata()->freq_id % _num_threads
                       != writer.index) {
                in_buf->mark_frame_empty(consumer_name, frame_id++);
                continue;
            }

            // Write the frame to its event+frequency destination file
            write_data(writer, frame_id);

            const auto now = std::chrono::steady_clock::now();
            const std::chrono::duration<double> diff = now - period_start;
            if (diff > std::chrono::seconds(1)) {
                DEBUG("Restart step count ({:.3f} s)", diff.count());
                period_start = now;
                frames_in_period = 1;
            } else {
                ++frames_in_period;

                double period_throughput = frames_in_period / diff.count();
                DEBUG("Current step count: {} ({:.2f})", frames_in_period, period_throughput);
                if (max_frames_per_second > 0 && period_throughput > max_frames_per_second) {
                    WARN("Throughput exceeded: {:.2f} >> {}", period_throughput,
                         max_frames_per_second);
                    const std::chrono::duration<double> remaining_in_period =
                        std::chrono::seconds(1) - diff;
                    if (frames_in_period >= max_frames_per_second) {
                        INFO("Sleep until the end of the period: {:.3}s",
                             remaining_in_period.count());
                    } else {
                        const auto throttle_rate =
                            remaining_in_period / (max_frames_per_second - frames_in_period);
                        INFO("Over the quota after {} frames; ({}s remaining, throttle by {:.3} "
                             "s)",
                             frames_in_period, remaining_in_period.count(), throttle_rate.count());
                        std::this_thread::sleep_for(throttle_rate);
                    }
                }
            }

            // Mark the buffer and move on
            in_buf->mark_frame_empty(consumer_name, frame_id++);
        }
    } catch (std::exception& e) {
        FATAL_ERROR("BasebandWriter {:s} stopped: {:s}", consumer_name, e.what());
    }
}


void BasebandWriter::write_data(WriterThread& writer, int frame_id) {
    const auto frame = BasebandFrameView(in_buf, frame_id);
    const auto metadata = frame.metadata();

    const auto event_id = metadata->event_id;
    const auto freq_id = metadata->freq_id;
    DEBUG("Frame {} from {}/{}", metadata->frame_fpga_seq, event_id, freq_id);

    {
        std::lock_guard<std::mutex> stats_lk(stats_mtx);
        write_in_progress_metric.set(++writes_in_progress > 0);
    }

    // Lock this thread's event->freq->file map
    std::unique_lock lk(writer.mtx);

    const std::string event_directory_name =
        fmt::format("{:s}/baseband_raw_{:d}", _root_path, event_id);
    if (writer.baseband_events.count(event_id) == 0) {
        // Another writer thread (or an earlier run) may have created the directory already.
        // That is fine as long as it is a directory.
        if (mkdir(event_directory_name.c_str(), S_IRWXU | S_IRGRP | S_IXGRP | S_IROTH | S_IXOTH)
            != 0) {
            const int errsv = errno;
            struct stat st;
            if (errsv != EEXIST || stat(event_directory_name.c_str(), &st) != 0
                || !S_ISDIR(st.st_mode)) {
                throw std::runtime_error(fmt::format(
                    "Cannot create event directory {:s}: {:s}", event_directory_name,
                    errsv == EEXIST ? "exists but is not a directory" : std::strerror(errsv)));
            }
        }
        std::lock_guard<std::mutex> stats_lk(stats_mtx);
        ++active_events[event_id];
        active_event_dumps_metric.set(active_events.size());
    }

    const std::string file_name =
        fmt::format("{:s}/baseband_{:d}_{:d}", event_directory_name, event_id, freq_id);
    if (writer.baseband_events[event_id].count(freq_id) == 0) {
        // NOTE: emplace the file instance or it will get closed by the destructor
        writer.baseband_events[event_id].emplace(std::piecewise_construct,
                                                 std::forward_as_tuple(freq_id),
                                                 std::forward_as_tuple(file_name, _frame_size));
    }
    auto& freq_dump_destination = writer.baseband_events[event_id].at(freq_id);
    BasebandFileRaw& baseband_file = freq_dump_destination.file;

    const double start = current_time();
    int32_t write_status = baseband_file.write_frame({in_buf, frame_id});
    freq_dump_destination.last_updated = current_time();
    const double elapsed = freq_dump_destination.last_updated - start;

    {
        std::lock_guard<std::mutex> stats_lk(stats_mtx);
        write_in_progress_metric.set(--writes_in_progress > 0);
    }

    if (write_status == -1) {
        ERROR("Output file is corrupt, dropping frame going to {:s}", file_name);
    } else if (write_status == 0) {
        FATAL_ERROR("Cannot write to file {:s}, maybe out of disk space?", file_name);
    } else {
        DEBUG("Written frame with event id {:d} and freq {:d} to {:s}", event_id, freq_id,
              file_name);

        bytes_written_metric.inc(frame.data_size() + metadata->get_serialized_size());

        // Update average write time in prometheus
        std::lock_guard<std::mutex> stats_lk(stats_mtx);
        write_time.add_sample(elapsed);
        write_time_metric.set(write_time.average());
    }
}


void BasebandWriter::close_old_events() {
    DEBUG("Starting the file-closing thread");
    // Do not run the loop more often than once a minute
    const int sweep_cadence_s = std::max(60.0, round(_dump_timeout / 2));
    while (true) {
        double now = current_time();
        DEBUG("Run file-closing thread {:.1f}", now);
        {
            std::unique_lock<std::mutex> lk(closing_mtx);
            if (stop_closing.wait_for(lk, std::chrono::seconds(sweep_cadence_s),
                                      [this]() { return closing_stop; })) {
                // notified to exit (the predicate also filters spurious wakeups)
                break;
            }
        }

        // Otherwise, we've waited long enough and can do the sweep, one writer thread at a time
        for (auto& writer : writers) {
            std::lock_guard<std::mutex> lk(writer->mtx);
            auto& baseband_events = writer->baseband_events;
            for (auto event_it = baseband_events.begin(); event_it != baseband_events.end();) {
                for (auto event_freq = event_it->second.begin();
                     event_freq != event_it->second.end();) {
                    // close the frequency file that's been inactive for over a minute
                    if (now - event_freq->second.last_updated > _dump_timeout) {
                        INFO("Closing {}", event_freq->second.file.name);
                        event_freq = event_it->second.erase(event_freq);
                    } else {
                        ++event_freq;
                    }
                }
                if (event_it->second.empty()) {
                    std::lock_guard<std::mutex> stats_lk(stats_mtx);
                    if (--active_events[event_it->first] <= 0) {
                        active_events.erase(event_it->first);
                    }
                    active_event_dumps_metric.set(active_events.size());
                    event_it = baseband_events.erase(event_it);
                } else {
                    ++event_it;
                }
            }
        }
    }
    DEBUG("File-closing thread done");
}
