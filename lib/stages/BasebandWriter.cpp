#include "BasebandWriter.hpp"

#include "BasebandFrameView.hpp" // for BasebandFrameView
#include "BasebandMetadata.hpp"  // for BasebandMetadata
#include "StageFactory.hpp"      // for REGISTER_KOTEKAN_STAGE
#include "kotekanLogging.hpp"    // for DEBUG, INFO, ERROR, FATAL_ERROR, WARN
#include "visUtil.hpp"           // for current_time, frameID, modulo, movingAverage

#include "fmt.hpp" // for compile_string_to_view, format, format_string

#include <algorithm>  // for max
#include <chrono>     // for duration, operator-, operator/, operator>, seconds, ste...
#include <functional> // for bind, function
#include <math.h>     // for round
#include <memory>     // for __shared_ptr_access, shared_ptr
#include <ratio>      // for ratio
#include <stddef.h>   // for size_t
#include <stdexcept>  // for invalid_argument
#include <sys/stat.h> // for mkdir, S_IRGRP, S_IROTH, S_IRWXU, S_IXGRP, S_IXOTH
#include <thread>     // for sleep_for, thread
#include <tuple>      // for forward_as_tuple
#include <utility>    // for pair, piecewise_construct, move
#include <vector>     // for vector

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;
using kotekan::prometheus::Metrics;

REGISTER_KOTEKAN_STAGE(BasebandWriter);

BasebandWriter::BasebandWriterDestination::BasebandWriterDestination(const std::string& file_name,
                                                                     const uint32_t& frame_size) :
    file(file_name, frame_size), last_updated(current_time()) {}


BasebandWriter::BasebandWriter(Config& config, const std::string& unique_name,
                               bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&BasebandWriter::main_thread, this)),

    _root_path(config.get_default<std::string>(unique_name, "root_path", ".")),
    _frequencies_per_file(config.get_default<uint32_t>(unique_name, "frequencies_per_file", 1)),
    _dump_timeout(config.get_default<double>(unique_name, "dump_timeout", 60)),
    _max_frames_per_second(config.get_default<double>(unique_name, "max_frames_per_second", 0)),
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
    if (in_buf->frame_size + metadata_size != _frame_size)
        throw std::invalid_argument(fmt::format(
            fmt("BasebandWriter: the frames of {:s} are {:d} bytes, but samples_per_data_set * "
                "num_elements is {:d}."),
            in_buf->buffer_name, in_buf->frame_size, _frame_size - metadata_size));
    if (_frequencies_per_file == 0)
        throw std::invalid_argument("BasebandWriter: frequencies_per_file must be 1 or more.");
    in_buf->register_consumer(unique_name);
}


void BasebandWriter::main_thread() {
    std::thread closing_thread(&BasebandWriter::close_old_events, this);
    try {
        write_frames();
    } catch (...) {
        // A thread that is still running ends the process when it is destroyed
        stop_closing_thread(closing_thread);
        throw;
    }
    stop_closing_thread(closing_thread);
}


void BasebandWriter::write_frames() {
    frameID frame_id(in_buf);
    auto period_start = std::chrono::steady_clock::now();
    unsigned int frames_in_period = 0;

    while (!stop_thread) {
        // Wait for the buffer to be filled with data
        if (in_buf->wait_for_full_frame(unique_name, frame_id) == nullptr) {
            break;
        }

        // Write the frame to its event+frequency destination file
        write_data(in_buf, frame_id);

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
            if (_max_frames_per_second > 0 && period_throughput > _max_frames_per_second) {
                WARN("Throughput exceeded: {:.2f} >> {}", period_throughput,
                     _max_frames_per_second);
                const std::chrono::duration<double> remaining_in_period =
                    std::chrono::seconds(1) - diff;
                if (frames_in_period >= _max_frames_per_second) {
                    INFO("Sleep until the end of the period: {:.3}s", remaining_in_period.count());
                } else {
                    const auto throttle_rate =
                        remaining_in_period / (_max_frames_per_second - frames_in_period);
                    INFO("Over the quota after {} frames; ({}s remaining, throttle by {:.3} s)",
                         frames_in_period, remaining_in_period.count(), throttle_rate.count());
                    std::this_thread::sleep_for(throttle_rate);
                }
            }
        }

        // Mark the buffer and move on
        in_buf->mark_frame_empty(unique_name, frame_id++);
    }
}


void BasebandWriter::stop_closing_thread(std::thread& closing_thread) {
    {
        std::lock_guard<std::mutex> lk(mtx);
        closing_stop = true;
    }
    stop_closing.notify_one();
    closing_thread.join();
}


void BasebandWriter::write_data(Buffer* in_buf, int frame_id) {
    const auto frame = BasebandFrameView(in_buf, frame_id);
    const auto metadata = frame.metadata();

    const auto event_id = metadata->event_id;
    const auto freq_id = metadata->freq_id;
    // A file is named for the first frequency id of its block
    const uint32_t file_freq_id = freq_id - freq_id % _frequencies_per_file;
    DEBUG("Frame {} from {}/{}", metadata->frame_fpga_seq, event_id, freq_id);

    write_in_progress_metric.set(1);

    // Lock the event->freq->file map
    std::unique_lock lk(mtx);
    // A file that is being closed is opened again only once its last frames are written
    file_closed.wait(lk, [&]() { return closing_files.count({event_id, file_freq_id}) == 0; });
    active_event_dumps_metric.set(baseband_events.size());

    const std::string event_directory_name =
        fmt::format("{:s}/baseband_raw_{:d}", _root_path, event_id);
    if (baseband_events.count(event_id) == 0) {
        mkdir(event_directory_name.c_str(), S_IRWXU | S_IRGRP | S_IXGRP | S_IROTH | S_IXOTH);
    }

    const std::string file_name =
        fmt::format("{:s}/baseband_{:d}_{:d}", event_directory_name, event_id, file_freq_id);
    if (baseband_events[event_id].count(file_freq_id) == 0) {
        // NOTE: emplace the file instance or it will get closed by the destructor
        baseband_events[event_id].emplace(std::piecewise_construct,
                                          std::forward_as_tuple(file_freq_id),
                                          std::forward_as_tuple(file_name, _frame_size));
    }
    auto& freq_dump_destination = baseband_events[event_id].at(file_freq_id);
    BasebandFileRaw& baseband_file = freq_dump_destination.file;

    const double start = current_time();
    int32_t write_status = baseband_file.write_frame({in_buf, frame_id});
    freq_dump_destination.last_updated = current_time();
    const double elapsed = freq_dump_destination.last_updated - start;

    write_in_progress_metric.set(0);

    if (write_status == -1) {
        ERROR("Output file is corrupt, dropping frame going to {:s}", file_name);
    } else if (write_status == 0) {
        FATAL_ERROR("Cannot write to file {:s}, maybe out of disk space?", file_name);
    } else {
        DEBUG("Written frame with event id {:d} and freq {:d} to {:s}", event_id, freq_id,
              file_name);

        bytes_written_metric.inc(frame.data_size() + metadata->get_serialized_size());

        // Update average write time in prometheus
        write_time.add_sample(elapsed);
        write_time_metric.set(write_time.average());
    }
}


void BasebandWriter::close_old_events() {
    DEBUG("Starting the file-closing thread");
    // Do not run the loop more often than once a minute
    const int sweep_cadence_s = std::max(60.0, round(_dump_timeout / 2));
    while (!stop_thread) {
        std::unique_lock lk(mtx);
        if (stop_closing.wait_for(lk, std::chrono::seconds(sweep_cadence_s),
                                  [this]() { return closing_stop; })) {
            // notified to exit (the predicate also filters spurious wakeups)
            return;
        }

        // Otherwise, we've waited long enough and can do the sweep. The idle files are taken
        // out of the map and closed without the lock: a close writes the last frames of the
        // file and waits for them to reach the disk.
        const double now = current_time();
        DEBUG("Run file-closing thread {:.1f}", now);
        std::vector<std::pair<uint64_t, EventFiles::node_type>> idle;
        for (auto event_it = baseband_events.begin(); event_it != baseband_events.end();) {
            for (auto event_freq = event_it->second.begin();
                 event_freq != event_it->second.end();) {
                // close the frequency file that's been inactive for over a minute
                if (now - event_freq->second.last_updated > _dump_timeout) {
                    closing_files.insert({event_it->first, event_freq->first});
                    idle.emplace_back(event_it->first, event_it->second.extract(event_freq++));
                } else {
                    ++event_freq;
                }
            }
            if (event_it->second.empty()) {
                event_it = baseband_events.erase(event_it);
            } else {
                ++event_it;
            }
        }
        active_event_dumps_metric.set(baseband_events.size());
        lk.unlock();

        size_t num_closed = 0;
        bool complete = true;
        bool stopping = false;
        std::string failed_file;
        while (num_closed < idle.size() && complete && !stopping) {
            auto& [event_id, file] = idle[num_closed++];
            INFO("Closing {}", file.mapped().file.name);
            complete = file.mapped().file.close();
            if (!complete)
                failed_file = file.mapped().file.name;
            {
                std::lock_guard<std::mutex> closed_lk(mtx);
                closing_files.erase({event_id, file.key()});
                stopping = closing_stop;
            }
            file_closed.notify_all();
        }

        // On a stop or a failure, the files not closed go back to the map for the destructor
        if (num_closed < idle.size()) {
            {
                std::lock_guard<std::mutex> back_lk(mtx);
                for (size_t i = num_closed; i < idle.size(); ++i) {
                    closing_files.erase({idle[i].first, idle[i].second.key()});
                    baseband_events[idle[i].first].insert(std::move(idle[i].second));
                }
            }
            file_closed.notify_all();
        }

        if (!complete) {
            try {
                FATAL_ERROR("Cannot write to file {:s}, maybe out of disk space?", failed_file);
            } catch (const FatalError&) {
                // FATAL_ERROR has started the shutdown; this thread only ends
                return;
            }
        }
    }
    DEBUG("File-closing thread done");
}
