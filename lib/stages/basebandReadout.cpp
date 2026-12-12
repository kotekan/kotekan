#include "basebandReadout.hpp"

#include "BasebandMetadata.hpp"   // for BasebandMetadata
#include "Config.hpp"             // for Config
#include "StageFactory.hpp"       // for REGISTER_KOTEKAN_STAGE
#include "Telescope.hpp"          // for Telescope
#include "basebandApiManager.hpp" // for basebandApiManager
#include "buffer.hpp"             // for Buffer
#include "chordMetadata.hpp"
#include "kotekanLogging.hpp"    // for INFO, DEBUG, WARN
#include "prometheusMetrics.hpp" // for Counter, Gauge, MetricFamily, Metrics
#include "visUtil.hpp"           // for input_ctype, frameID, ts_to_double, modulo, parse_reor...

#include "fmt.hpp" // for compile_string_to_view, join

#include <algorithm>  // for max, copy, equal, min, stable_sort
#include <assert.h>   // for assert
#include <chrono>     // for system_clock, nanoseconds
#include <cstdint>    // for int64_t, uint32_t, uint64_t, uint8_t
#include <cstdio>     // for snprintf
#include <ctime>      // for timespec
#include <functional> // for bind, function
#include <math.h>     // for fmod
#include <memory>     // for shared_ptr, unique_ptr, make_shared, make_unique
#include <numeric>    // for iota
#include <stdexcept>  // for runtime_error
#include <string.h>   // for memcpy, memset
#include <sys/time.h> // for timeval, timeradd
#include <thread>     // for thread, sleep_for
#include <tuple>      // for get
#include <utility>    // for pair


using kotekan::basebandApiManager;
using kotekan::basebandDumpData;
using kotekan::basebandDumpStatus;
using kotekan::basebandReadoutManager;
using kotekan::basebandRequest;
using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;

REGISTER_KOTEKAN_STAGE(basebandReadout);


basebandReadout::basebandReadout(Config& config, const std::string& unique_name,
                                 bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&basebandReadout::main_thread, this)),
    _num_frames_buffer(config.get<int>(unique_name, "num_frames_buffer")),
    _num_elements(config.get<int>(unique_name, "num_elements")),
    // TODO: rename this parameter to `num_freq_per_stream` in the config
    _num_freq_per_stream(config.get_default<uint32_t>(unique_name, "num_local_freq", 1)),
    _samples_per_data_set(config.get<int>(unique_name, "samples_per_data_set")),
    _max_dump_samples(config.get_default<uint64_t>(unique_name, "max_dump_samples", 1 << 30)),
    in_buf(get_buffer("in_buf")), next_frame(0), oldest_frame(-1), frame_locks(_num_frames_buffer),
    out_buf(get_buffer("out_buf")), out_frame_id(out_buf),
    beam_buf(config.exists(unique_name, "beam_buf") ? get_buffer("beam_buf") : nullptr),
    beam_frame_id(beam_buf ? beam_buf : out_buf),
    readout_counter(kotekan::prometheus::Metrics::instance().add_counter(
        "kotekan_baseband_readout_total", unique_name, {"freq_id", "status"})),
    readout_sent_frame_counter(kotekan::prometheus::Metrics::instance().add_counter(
        "kotekan_baseband_readout_sent_frames_total", unique_name, {"freq_id"})),
    readout_dropped_frame_counter(kotekan::prometheus::Metrics::instance().add_counter(
        "kotekan_baseband_readout_dropped_frames_total", unique_name, {"freq_id"})),
    readout_in_progress_metric(kotekan::prometheus::Metrics::instance().add_gauge(
        "kotekan_baseband_readout_in_progress", unique_name, {"freq_id"})) {

    // Get the correlator input meanings, unreordered.
    auto input_reorder = parse_reorder_default(config, unique_name);
    _inputs = std::get<1>(input_reorder);
    auto inputs_copy = _inputs;
    auto order_inds = std::get<0>(input_reorder);
    for (size_t i = 0; i < _inputs.size(); i++) {
        _inputs[order_inds[i]] = inputs_copy[i];
    }

    // Memcopy byte alignments assume the following.
    if (_num_elements % 128) {
        throw std::runtime_error("num_elements must be multiple of 128");
    }

    in_buf->register_consumer(unique_name);

    out_buf->register_producer(unique_name);
    if (beam_buf)
        beam_buf->register_producer(unique_name);

    // Ensure input buffer is long enough.
    if (in_buf->num_frames <= _num_frames_buffer) {
        // This process of creating an error std::string is rediculous. Figure out what
        // the std::string way to do this is.
        const int msg_len = 200;
        char msg[200];
        snprintf(msg, msg_len, "Input buffer (%d frames) not large enough to buffer %d frames",
                 in_buf->num_frames, _num_frames_buffer);
        throw std::runtime_error(msg);
    }
}

void basebandReadout::main_thread() {

    auto& tel = Telescope::instance();
    int frame_id = 0;

    std::unique_ptr<std::thread> lt;

    std::vector<basebandReadoutManager*> mgrs;
    std::vector<uint32_t> freq_ids(_num_freq_per_stream);
    std::vector<uint32_t> readout_order(_num_freq_per_stream);
    while (!stop_thread) {

        if (in_buf->wait_for_full_frame(unique_name, frame_id % in_buf->num_frames) == nullptr) {
            break;
        }

        if (!lt) {
            const auto fpga0_tv = tel.to_time(0);
            fpga0_ns = fpga0_tv.tv_sec * 1'000'000'000 + fpga0_tv.tv_nsec;

            int in_buf_frame = frame_id % in_buf->num_frames;
            for (uint32_t stream_freq_idx = 0; stream_freq_idx < _num_freq_per_stream;
                 ++stream_freq_idx) {
                uint32_t freq_id =
                    get_chord_metadata(in_buf, in_buf_frame)->get_coarse_freq()[stream_freq_idx];
                freq_ids[stream_freq_idx] = freq_id;

                DEBUG("Initialize baseband metrics for freq_id: {:d}/{:d}", freq_id,
                      stream_freq_idx);
                readout_counter.labels({std::to_string(freq_id), "done"}).inc(0);
                readout_counter.labels({std::to_string(freq_id), "error"}).inc(0);
                readout_counter.labels({std::to_string(freq_id), "no_data"}).inc(0);
                readout_sent_frame_counter.labels({std::to_string(freq_id)}).inc(0);
                readout_dropped_frame_counter.labels({std::to_string(freq_id)}).inc(0);
                readout_in_progress_metric.labels({std::to_string(freq_id)}).set(0);
            }
            // A dispersed signal arrives at the highest frequency first, and the ring buffer
            // overwrites the earliest data first, so read the frequencies out in that order.
            std::iota(readout_order.begin(), readout_order.end(), 0);
            std::stable_sort(readout_order.begin(), readout_order.end(),
                             [&](uint32_t a, uint32_t b) {
                                 return tel.to_freq_MHz(freq_ids[a]) > tel.to_freq_MHz(freq_ids[b]);
                             });
            // The readout takes one request from each frequency in turn, so a request must
            // reach all of them or none: register them together.
            mgrs = basebandApiManager::instance().register_readout_stage(freq_ids);
            INFO("Starting request-listening thread for freq_id: {}", fmt::join(freq_ids, ", "));
            lt = std::make_unique<std::thread>(
                [&] { this->readout_thread(freq_ids, mgrs, readout_order); });
        }

        int done_frame = add_replace_frame(frame_id);
        if (done_frame >= 0) {
            in_buf->mark_frame_empty(unique_name, done_frame % in_buf->num_frames);
        }

        frame_id++;
    }
    for (auto mgr : mgrs) {
        mgr->stop();
    }

    if (lt) {
        lt->join();
    }
}

void basebandReadout::readout_thread(const std::vector<uint32_t>& freq_ids,
                                     const std::vector<basebandReadoutManager*>& mgrs,
                                     const std::vector<uint32_t>& readout_order) {
    while (!stop_thread) {
        // Code that listens and waits for triggers and fills in trigger parameters.
        // Latency is *key* here. We want to call extract_data within 100ms
        // of L4 sending the trigger.

        // A trigger queues one request for each frequency.
        for (uint32_t stream_freq_idx : readout_order) {
            uint32_t freq_id = freq_ids[stream_freq_idx];

            auto next_request = mgrs[stream_freq_idx]->get_next_waiting_request();
            if (!next_request) {
                // The wait was cancelled, kotekan is exiting.
                return;
            }

            // basebandDumpStatus& dump_status, std::mutex& request_mtx
            auto [dump_status, request_mtx] = *next_request;

            start_processing(dump_status, request_mtx);

            readout_in_progress_metric.labels({std::to_string(freq_id)}).set(1);
            const basebandRequest request = dump_status.request;
            // Cut a request longer than max_dump_samples down to its middle, which is where
            // the signal at the nominal DM is.
            int64_t start_fpga = request.start_fpga;
            int64_t length_fpga = request.length_fpga;
            if (length_fpga > _max_dump_samples) {
                if (start_fpga >= 0)
                    start_fpga += (length_fpga - _max_dump_samples) / 2;
                length_fpga = _max_dump_samples;
            }
            {
                std::lock_guard<std::mutex> lock(request_mtx);
                dump_status.bytes_total = length_fpga * _num_elements;
                dump_status.bytes_remaining = dump_status.bytes_total;
            }
            basebandDumpData::Status status = basebandDumpData::Status::NoBeams;
            int64_t num_samples = 0;
            if (!request.beamformed || beam_buf) {
                auto data = wait_for_data(request.event_id, freq_id, stream_freq_idx, start_fpga,
                                          length_fpga);
                status = data.status;

                if (status == basebandDumpData::Status::Ok) {
                    if (request.beamformed)
                        status = extract_data(data, beam_buf, beam_frame_id, num_samples);
                    else
                        status = extract_data(data, out_buf, out_frame_id, num_samples);
                }
            }
            readout_in_progress_metric.labels({std::to_string(freq_id)}).set(0);

            end_processing(status, freq_id, dump_status, request_mtx, length_fpga, num_samples);
        }
    }
}

void basebandReadout::start_processing(basebandDumpStatus& dump_status, std::mutex& request_mtx) {
    // Reading the request parameters should be safe even without a
    // lock, as they are read-only once received.
    const basebandRequest request = dump_status.request;
    INFO("Received baseband dump request for event {:d}: {:d} samples starting at count "
         "{:d}. (next_frame: {:d})",
         request.event_id, request.length_fpga, request.start_fpga, next_frame);

    {
        std::lock_guard<std::mutex> lock(request_mtx);
        dump_status.state = basebandDumpStatus::State::INPROGRESS;
        dump_status.started = std::make_shared<std::chrono::system_clock::time_point>(
            std::chrono::system_clock::now());
        // Note: the length of the dump still needs to be set with
        // actual sizes. This is done in `extract_data` as it verifies what
        // is available in the current buffers.
    }
}

void basebandReadout::end_processing(basebandDumpData::Status status, const uint32_t freq_id,
                                     basebandDumpStatus& dump_status, std::mutex& request_mtx,
                                     const int64_t length_fpga, const int64_t num_samples) {
    // At this point we know how much of the requested data we managed to read from the
    // buffer (which may be nothing if the request as received too late).
    {
        std::lock_guard<std::mutex> lock(request_mtx);
        // The stage that forms the beams counts the samples of a dump of beams
        if (!dump_status.request.beamformed)
            dump_status.bytes_remaining = (length_fpga - num_samples) * _num_elements;
        if (status != basebandDumpData::Status::Ok) {
            INFO("Captured no data for event {:d} and freq {:d}.", dump_status.request.event_id,
                 freq_id);
            dump_status.state = basebandDumpStatus::State::ERROR;
            dump_status.finished = std::make_shared<std::chrono::system_clock::time_point>(
                std::chrono::system_clock::now());
            switch (status) {
                case basebandDumpData::Status::TooLong:
                    dump_status.reason = "Request length exceeds the configured limit.";
                    readout_counter.labels({std::to_string(freq_id), "error"}).inc();
                    break;
                case basebandDumpData::Status::Late:
                    dump_status.reason = "No data captured.";
                    readout_counter.labels({std::to_string(freq_id), "no_data"}).inc();
                    break;
                case basebandDumpData::Status::TooEarly:
                    dump_status.reason = "Requested data is further ahead than the buffer is long.";
                    readout_counter.labels({std::to_string(freq_id), "error"}).inc();
                    break;
                case basebandDumpData::Status::ReserveFailed:
                    dump_status.reason = "No free space in the baseband buffer";
                    readout_counter.labels({std::to_string(freq_id), "error"}).inc();
                    break;
                case basebandDumpData::Status::NoBeams:
                    dump_status.reason = "This kotekan forms no beams from dumps.";
                    readout_counter.labels({std::to_string(freq_id), "error"}).inc();
                    break;
                case basebandDumpData::Status::Cancelled:
                    dump_status.reason = "Kotekan exiting.";
                    readout_counter.labels({std::to_string(freq_id), "error"}).inc();
                    break;
                default:
                    INFO("Unknown dump status: {}", int(status));
                    throw std::runtime_error(
                        "Unhandled basebandDumpData::Status case in a switch statement.");
            }
        } else {
            if (num_samples < length_fpga) {
                dump_status.warning =
                    fmt::format(fmt("{:d} of {:d} samples captured: the others had left the "
                                    "baseband buffer."),
                                num_samples, length_fpga);
                WARN("Event {:d}, freq {:d}: {:s}", dump_status.request.event_id, freq_id,
                     dump_status.warning);
            }
            readout_counter.labels({std::to_string(freq_id), "done"}).inc();
            dump_status.captured = true;
            // A dump of beams is done when they are formed
            if (dump_status.request.beamformed && !dump_status.beams_formed)
                return;
            dump_status.state = basebandDumpStatus::State::DONE;
        }
        dump_status.finished = std::make_shared<std::chrono::system_clock::time_point>(
            std::chrono::system_clock::now());
    }
}

int basebandReadout::add_replace_frame(int frame_id) {
    std::lock_guard<std::mutex> lock(manager_lock);
    int replaced_frame = -1;
    assert(frame_id == next_frame);

    // This will block if we are trying to replace a frame currenty being read out.
    frame_locks[frame_id % _num_frames_buffer].lock();
    // Somehow in C `-1 % _num_frames_buffer == -1` which makes no sence to me.
    // So add `_num_frames_buffer` to `oldest_frame`.
    bool replace_oldest =
        (frame_id % _num_frames_buffer == (oldest_frame + _num_frames_buffer) % _num_frames_buffer);
    if (replace_oldest) {
        replaced_frame = oldest_frame;
        oldest_frame++;
    }
    frame_locks[frame_id % _num_frames_buffer].unlock();

    next_frame++;
    return replaced_frame;
}

basebandDumpData basebandReadout::wait_for_data(const uint64_t event_id, const uint32_t freq_id,
                                                const uint32_t stream_freq_idx,
                                                int64_t trigger_start_fpga,
                                                int64_t trigger_length_fpga) {
    DEBUG("Waiting for samples to copy into the baseband readout buffer");

    if (trigger_length_fpga > _samples_per_data_set * _num_frames_buffer / 2) {
        // Too long, I won't allow it.
        return basebandDumpData::Status::TooLong;
    }

    // This assumes that the frame's timestamps are in order, but not that they
    // are necessarily contiguous.
    auto& tel = Telescope::instance();
    const double fpga_period_s = ts_to_double(tel.seq_length());

    int dump_start_frame = 0;
    int dump_end_frame = 0;
    int64_t trigger_end_fpga = trigger_start_fpga + trigger_length_fpga;
    double max_wait_time = 1.;
    double min_wait_time = _samples_per_data_set * fpga_period_s;
    bool advance_info = false;
    bool data_ready = false;

    while (!stop_thread) {
        int64_t frame_fpga_seq = -1;
        manager_lock.lock();
        dump_start_frame = (oldest_frame > 0) ? oldest_frame : 0;
        dump_end_frame = dump_start_frame;

        for (int frame_index = dump_start_frame; frame_index < next_frame; frame_index++) {
            int in_buf_frame = frame_index % in_buf->num_frames;
            auto metadata = get_chord_metadata(in_buf, in_buf_frame);
            frame_fpga_seq = metadata->get_fpga_seq_num();

            // if the request specified -1 for the start time, use the earliest
            // timestamp available
            if (trigger_start_fpga < 0) {
                trigger_start_fpga = frame_fpga_seq;
                trigger_end_fpga = trigger_start_fpga + trigger_length_fpga;
            }

            if (trigger_end_fpga <= frame_fpga_seq)
                continue;
            if (trigger_start_fpga >= frame_fpga_seq + _samples_per_data_set) {
                dump_start_frame = frame_index + 1;
                continue;
            }
            dump_end_frame = frame_index + 1;
        }
        lock_range(dump_start_frame, dump_end_frame);

        // Now that the relevant frames are locked, we can unlock the rest of the buffer so
        // it can continue to operate.
        manager_lock.unlock();

        // Check if the trigger is 'prescient'. That is, if any of the requested data has
        // not yet arrived.
        int64_t last_sample_present = frame_fpga_seq + _samples_per_data_set;
        if (last_sample_present < trigger_end_fpga) {
            int64_t time_to_wait_seq = trigger_end_fpga - last_sample_present;
            // The frequencies are read out in the order a dispersed signal arrives, so the next
            // one is never far ahead. Data further ahead than the ring is long means a wrong
            // start time: do not hold up the requests behind it.
            if (frame_fpga_seq >= 0
                && time_to_wait_seq > (int64_t)_samples_per_data_set * _num_frames_buffer) {
                unlock_range(dump_start_frame, dump_end_frame);
                return basebandDumpData::Status::TooEarly;
            }
            if (!advance_info) {
                // We only need to print this the first time
                INFO("Advance dump trigger for {:d}, waiting for {:d} samples ({:.2f} sec)",
                     event_id, time_to_wait_seq, time_to_wait_seq * fpga_period_s);
                advance_info = true;
            }
            time_to_wait_seq += _samples_per_data_set;
            double wait_time = time_to_wait_seq * fpga_period_s;
            wait_time = std::min(wait_time, max_wait_time);
            wait_time = std::max(wait_time, min_wait_time);
            std::this_thread::sleep_for(std::chrono::duration<double>(wait_time));
        } else {
            // We have the data we need, break from the loop and copy it out.
            if (advance_info) {
                INFO("Done waiting for dump data for {:d}.", event_id);
            }
            data_ready = true;
            break;
        }
        unlock_range(dump_start_frame, dump_end_frame);
    }
    // Once the frame range is locked for the dump, hand it to `extract_data`
    // even if a shutdown just started: it releases the locks on all paths.
    if (!data_ready) {
        return basebandDumpData::Status::Cancelled;
    } else if (dump_start_frame >= dump_end_frame) {
        // Trigger was too late and missed the data. Return an empty dataset.
        INFO("Baseband dump trigger is too late: {:d} >= {:d}", dump_start_frame, dump_end_frame);
        return basebandDumpData::Status::Late;
    } else {
        INFO("Dump data ready for {:d}/{:d}: frames {:d}-{:d}.", event_id, freq_id,
             dump_start_frame, dump_end_frame);
        return basebandDumpData(event_id, freq_id, stream_freq_idx, trigger_start_fpga,
                                trigger_length_fpga, dump_start_frame, dump_end_frame);
    }
}

basebandDumpData::Status basebandReadout::extract_data(basebandDumpData data, Buffer* out_buf,
                                                       frameID& out_frame_id,
                                                       int64_t& num_samples) {
    num_samples = 0;
    DEBUG("Ready to copy samples into the baseband readout buffer");
    assert(data.dump_start_frame < data.dump_end_frame);

    auto& tel = Telescope::instance();
    const double fpga_period_s = ts_to_double(tel.seq_length());

    const uint64_t event_id = data.event_id;

    int in_buf_frame = data.dump_start_frame % in_buf->num_frames;
    auto first_meta = get_chord_metadata(in_buf, in_buf_frame);

    const uint32_t stream_freq_idx = data.stream_freq_idx;
    const uint32_t freq_id = data.freq_id;
    auto& frame_sent_counter = readout_sent_frame_counter.labels({std::to_string(freq_id)});
    auto& frame_dropped_counter = readout_dropped_frame_counter.labels({std::to_string(freq_id)});

    // Figure out how much data we have.
    int64_t data_start_fpga = std::max(data.trigger_start_fpga, first_meta->get_fpga_seq_num());
    // For now just assume that we have the last sample, because the locking logic
    // currently waits for it. Could be made to be more robust.
    int64_t data_end_fpga = data.trigger_start_fpga + data.trigger_length_fpga;

    // Left at zero when the capture does not record packet arrival times.
    timespec packet_time0 = {0, 0};
    if (first_meta->has_first_packet_recv_time()) {
        timeval tmp, delta;
        delta.tv_sec = 0;
        delta.tv_usec =
            (data.trigger_start_fpga - first_meta->get_fpga_seq_num()) * fpga_period_s * 1e6;
        timeval first_packet_recv_time = first_meta->get_first_packet_recv_time();
        timeradd(&first_packet_recv_time, &delta, &tmp);
        packet_time0 = {tmp.tv_sec, tmp.tv_usec * 1000};
    }

    timespec time0 = tel.to_time(data_start_fpga);
    double ftime0 = ts_to_double(time0);
    double ftime0_offset = (time0.tv_nsec - fmod(ftime0, 1.) * 1e9) / 1e9;

    INFO("Dump data for {:d}/{:d}: frames {:d}-{:d}; samples {}-{}.", event_id, freq_id,
         data.dump_start_frame, data.dump_end_frame, data_start_fpga, data_end_fpga);

    // Number of time samples per output frame
    const int out_frame_samples = out_buf->frame_size / _num_elements;

    // Current frame & metadata in the output buffer
    uint8_t* out_frame = nullptr;
    BasebandMetadata* out_metadata = nullptr;

    // Available space in the `out_frame` (as interval of length `out_remaining`
    // time_samples, starting at `out_start`)
    int64_t out_start = 0;
    int64_t out_remaining = 0;

    // If the output buffer is full, or we get a shutdown signal (null frame),
    // then instead of continuing to try and get a new output frame for each input frame
    // simple stop extracting data and release all the input frames.
    bool stop_extract = false;

    int frame_index = data.dump_start_frame;
    for (; !stop_thread && frame_index < data.dump_end_frame; frame_index++) {

        if (stop_extract) {
            frame_dropped_counter.inc();
            frame_locks[frame_index % _num_frames_buffer].unlock();
            continue;
        }

        in_buf_frame = frame_index % in_buf->num_frames;
        auto metadata = get_chord_metadata(in_buf, in_buf_frame);
        uint8_t* in_buf_data = in_buf->frames[in_buf_frame];
        int64_t frame_fpga_seq = metadata->get_fpga_seq_num();
        int64_t in_start = std::max(data_start_fpga - frame_fpga_seq, (int64_t)0);
        int64_t in_end = std::min(data_end_fpga - frame_fpga_seq, (int64_t)_samples_per_data_set);
        DEBUG("Next input frame: {},  samples {}-{}", frame_index, in_start, in_end);
        while (in_start < in_end) {
            // Do we need a new output frame?
            if (out_remaining == 0) {
                // Is there an available output frame?
                if (!out_buf->is_frame_empty(out_frame_id)) {
                    // No, skip this frame
                    WARN("Output buffer full ({:d}). Dropping frame {:d}/{:d}", out_frame_id,
                         event_id, frame_index);
                    frame_dropped_counter.inc();
                    stop_extract = true;
                    break;
                }
                // Get a pointer to the new out frame (cannot block because of the check above)
                out_frame = out_buf->wait_for_empty_frame(unique_name, out_frame_id);
                if (out_frame == nullptr) {
                    // Skip this frame
                    WARN("Cannot get an output frame ({:d}). Dropping frame {:d}/{:d}",
                         out_frame_id, event_id, frame_index);
                    frame_dropped_counter.inc();
                    stop_extract = true;
                    break;
                }

                out_start = 0;
                out_remaining = out_frame_samples;

                out_buf->allocate_new_metadata_object(out_frame_id);
                out_metadata = (BasebandMetadata*)(out_buf->get_metadata(out_frame_id).get());

                out_metadata->event_id = event_id;
                out_metadata->freq_id = freq_id;
                out_metadata->event_start_fpga = data.trigger_start_fpga;
                out_metadata->event_end_fpga = data.trigger_start_fpga + data.trigger_length_fpga;

                out_metadata->time0_fpga = data_start_fpga;
                out_metadata->time0_ctime = ftime0;
                out_metadata->time0_ctime_offset = ftime0_offset;

                out_metadata->first_packet_recv_time = ts_to_double(packet_time0);
                out_metadata->fpga0_ns = fpga0_ns;
                out_metadata->frame_fpga_seq = frame_fpga_seq + in_start;
                out_metadata->valid_to = 0; // gets adjusted as we copy the data
                out_metadata->num_elements = _num_elements;
                out_metadata->reserved = -1;
            }

            // copy the data
            int64_t copy_len;
            if (_num_freq_per_stream == 1) {
                copy_len = std::min(in_end - in_start, out_remaining);
                DEBUG("Copy samples {}/{}-{} to {}/{} ({} bytes)", frame_index, in_start,
                      in_start + copy_len * _num_elements, out_frame_id, out_start,
                      copy_len * _num_elements);
                memcpy(out_frame + (out_start * _num_elements),
                       in_buf_data + (in_start * _num_elements), copy_len * _num_elements);
            } else {
                copy_len = std::min((int64_t)1, out_remaining);
                DEBUG("Copy samples {}/{}-{} for in-frame frequency {} to {}/{} ({} bytes, "
                      "starting at {})",
                      frame_index, in_start, in_start + copy_len * _num_elements, stream_freq_idx,
                      out_frame_id, out_start, copy_len * _num_elements,
                      (in_start * _num_freq_per_stream + stream_freq_idx) * _num_elements);
                memcpy(out_frame + (out_start * _num_elements),
                       in_buf_data
                           + (in_start * _num_freq_per_stream + stream_freq_idx) * _num_elements,
                       copy_len * _num_elements);
            }
            in_start += copy_len;
            num_samples += copy_len;
            out_start += copy_len;
            out_metadata->valid_to = out_start;
            out_remaining -= copy_len;
            if (out_remaining == 0) {
                out_buf->mark_frame_full(unique_name, out_frame_id++);
                frame_sent_counter.inc();
            }
        }

        // Done with this frame. Allow it to participate in the ring buffer.
        frame_locks[frame_index % _num_frames_buffer].unlock();
    }

    // after all input frames are done, flush the out frame if it's incomplete:
    if (out_remaining > 0) {
        DEBUG("Clearing out the remaining {} samples of the frame: {}/{} ({} bytes)", out_remaining,
              out_frame_id, out_start, (out_remaining * _num_elements));
        // 0x88 is 0 + 0i in the offset-encoded 4+4 bit samples
        memset(out_frame + (out_start * _num_elements), 0x88, out_remaining * _num_elements);
        out_buf->mark_frame_full(unique_name, out_frame_id++);
        frame_sent_counter.inc();
    }

    // Frames the loop got to were already unlocked there; release the rest if
    // the loop was cut short by a shutdown.
    unlock_range(frame_index, data.dump_end_frame);

    if (stop_thread) {
        return basebandDumpData::Status::Cancelled;
    } else if (stop_extract) {
        return basebandDumpData::Status::ReserveFailed;
    } else {
        return basebandDumpData::Status::Ok;
    }
}

void basebandReadout::lock_range(int start_frame, int end_frame) {
    for (int frame_index = start_frame; frame_index < end_frame; frame_index++) {
        frame_locks[frame_index % _num_frames_buffer].lock();
    }
}

void basebandReadout::unlock_range(int start_frame, int end_frame) {
    for (int frame_index = start_frame; frame_index < end_frame; frame_index++) {
        frame_locks[frame_index % _num_frames_buffer].unlock();
    }
}
