#include "basebandBeamReadout.hpp"

#include "BasebandMetadata.hpp"   // for BasebandMetadata
#include "Config.hpp"             // for Config
#include "StageFactory.hpp"       // for REGISTER_KOTEKAN_STAGE
#include "Telescope.hpp"          // for Telescope
#include "basebandApiManager.hpp" // for basebandApiManager
#include "buffer.hpp"             // for Buffer
#include "chordMetadata.hpp"      // for get_chord_metadata, chordMetadata
#include "kotekanLogging.hpp"     // for INFO, DEBUG, FATAL_ERROR
#include "prometheusMetrics.hpp"  // for Counter, MetricFamily, Metrics
#include "visUtil.hpp"            // for ts_to_double

#include "fmt.hpp" // for format, join

#include <algorithm>  // for lower_bound, max, min, sort, stable_sort, unique
#include <chrono>     // for system_clock
#include <ctime>      // for timespec
#include <functional> // for bind
#include <math.h>     // for fmod
#include <memory>     // for make_shared, static_pointer_cast
#include <numeric>    // for iota
#include <stdexcept>  // for runtime_error
#include <string.h>   // for memcpy, memset
#include <thread>     // for thread
#include <utility>    // for swap

using kotekan::basebandApiManager;
using kotekan::basebandDumpStatus;
using kotekan::basebandRequest;
using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;

REGISTER_KOTEKAN_STAGE(basebandBeamReadout);

basebandBeamReadout::basebandBeamReadout(Config& config, const std::string& unique_name,
                                         bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container,
          std::bind(&basebandBeamReadout::main_thread, this)),
    _num_beams(config.get<int>(unique_name, "bb_num_beams")),
    _num_freq(config.get<int>(unique_name, "num_local_freq")),
    _num_frames_buffer(config.get<int>(unique_name, "num_frames_buffer")),
    _max_dump_samples(config.get_default<int64_t>(unique_name, "max_dump_samples", 1 << 30)),
    _max_request_ahead_s(config.get_default<double>(unique_name, "max_request_ahead_s", 60.)),
    in_buf(get_buffer("in_buf")), out_buf(get_buffer("out_buf")),
    _num_samples(in_buf->frame_size / (4 * std::max(_num_beams * _num_freq, 1))),
    _out_samples(out_buf->frame_size / 4), frame_seq(in_buf->num_frames),
    readout_counter(kotekan::prometheus::Metrics::instance().add_counter(
        "kotekan_baseband_beam_readout_total", unique_name, {"freq_id", "status"})),
    readout_sent_frame_counter(kotekan::prometheus::Metrics::instance().add_counter(
        "kotekan_baseband_beam_readout_sent_frames_total", unique_name, {"freq_id"})) {

    if (_num_beams < 1 || _num_freq < 1 || _num_frames_buffer < 1)
        throw std::runtime_error(
            "bb_num_beams, num_local_freq and num_frames_buffer must be at least 1");
    // A frame is [B][F][P][T][C] with 2 polarizations and (real, imaginary)
    if (_num_samples < 1 || in_buf->frame_size != size_t(4 * _num_beams * _num_freq * _num_samples))
        throw std::runtime_error(
            fmt::format(fmt("in_buf frames have {:d} bytes, not 4 for each sample of {:d} beams "
                            "and {:d} frequencies"),
                        in_buf->frame_size, _num_beams, _num_freq));
    if (_out_samples < 1 || _out_samples > _num_samples
        || out_buf->frame_size != size_t(4 * _out_samples))
        throw std::runtime_error(
            fmt::format(fmt("out_buf frames have {:d} bytes, not 4 for each of 1 to {:d} "
                            "samples of one beam and frequency"),
                        out_buf->frame_size, _num_samples));
    if (in_buf->num_frames <= _num_frames_buffer)
        throw std::runtime_error(
            fmt::format(fmt("in_buf has {:d} frames, not more than the {:d} to keep"),
                        in_buf->num_frames, _num_frames_buffer));
    // The readout takes an output frame for each beam before it copies from the ring
    if (out_buf->num_frames < _num_beams)
        throw std::runtime_error(fmt::format(fmt("out_buf has {:d} frames, fewer than the {:d} "
                                                 "beams"),
                                             out_buf->num_frames, _num_beams));
    out_frames.resize(_num_beams);

    in_buf->register_consumer(unique_name);
    out_buf->register_producer(unique_name);
}

void basebandBeamReadout::main_thread() {
    auto& tel = Telescope::instance();
    std::thread request_t;
    std::thread readout_t;

    while (!stop_thread) {
        const int frame_id = next_frame % in_buf->num_frames;
        if (in_buf->wait_for_full_frame(unique_name, frame_id) == nullptr)
            break;
        const auto meta = get_chord_metadata(in_buf, frame_id);

        int64_t released_frame = -1;
        {
            std::lock_guard<std::mutex> lock(ring_mtx);
            frame_seq[frame_id] = meta->get_fpga_seq_num();
            ++next_frame;
            if (next_frame - oldest_frame > _num_frames_buffer)
                released_frame = oldest_frame++;
        }

        if (mgrs.empty()) {
            if (meta->dims != 6 || meta->dim[1] != _num_beams || meta->dim[2] != _num_freq
                || meta->dim[3] != 2 || meta->dim[4] != _num_samples || meta->dim[5] != 2)
                FATAL_ERROR("The frames of in_buf are {:s}, not [1][{:d}][{:d}][2][{:d}][2]",
                            meta->get_dimensions_string(), _num_beams, _num_freq, _num_samples);
            const std::vector<int> coarse_freq = meta->get_coarse_freq();
            if (coarse_freq.size() != size_t(_num_freq))
                FATAL_ERROR("The frames of in_buf name {:d} frequencies, not {:d}",
                            coarse_freq.size(), _num_freq);
            freq_ids.assign(coarse_freq.begin(), coarse_freq.end());

            const auto fpga0_tv = tel.to_time(0);
            fpga0_ns = fpga0_tv.tv_sec * 1'000'000'000 + fpga0_tv.tv_nsec;

            for (uint32_t freq_id : freq_ids) {
                readout_counter.labels({std::to_string(freq_id), "done"}).inc(0);
                readout_counter.labels({std::to_string(freq_id), "error"}).inc(0);
                readout_sent_frame_counter.labels({std::to_string(freq_id)}).inc(0);
            }
            // A dispersed signal arrives at the highest frequency first, and the ring
            // overwrites the earliest data first, so read the frequencies out in that order.
            readout_order.resize(_num_freq);
            std::iota(readout_order.begin(), readout_order.end(), 0);
            std::stable_sort(readout_order.begin(), readout_order.end(),
                             [&](uint32_t a, uint32_t b) {
                                 return tel.to_freq_MHz(freq_ids[a]) > tel.to_freq_MHz(freq_ids[b]);
                             });
            // A request must reach all the frequencies or none: register them together.
            mgrs = basebandApiManager::instance().register_beam_readout_stage(freq_ids);
            INFO("Starting the readout of baseband beams for freq_id: {}",
                 fmt::join(freq_ids, ", "));
            request_t = std::thread(&basebandBeamReadout::request_thread, this);
            readout_t = std::thread(&basebandBeamReadout::readout_thread, this);
        }

        ring_cv.notify_one();
        if (released_frame >= 0)
            in_buf->mark_frame_empty(unique_name, released_frame % in_buf->num_frames);
    }

    for (auto mgr : mgrs)
        mgr->stop();
    {
        std::lock_guard<std::mutex> lock(ring_mtx);
        ring_stopped = true;
    }
    ring_cv.notify_one();
    if (request_t.joinable())
        request_t.join();
    if (readout_t.joinable())
        readout_t.join();
}

void basebandBeamReadout::request_thread() {
    while (!stop_thread) {
        // A request queues one dump for each frequency
        beamDump dump;
        for (auto mgr : mgrs) {
            const auto next_request = mgr->get_next_waiting_request();
            if (!next_request)
                // The wait was cancelled, kotekan is exiting.
                return;
            dump.freqs.push_back({mgr, &next_request->first});
        }
        const basebandRequest& request = dump.freqs[0].status->request;
        dump.event_id = request.event_id;
        dump.beams = request.beams;
        {
            std::lock_guard<std::mutex> lock(ring_mtx);
            waiting.push_back(std::move(dump));
        }
        ring_cv.notify_one();
    }
}

void basebandBeamReadout::readout_thread() {
    std::vector<beamDump> open;
    int64_t seen_frame = 0;

    while (true) {
        std::vector<beamDump> received;
        {
            std::unique_lock<std::mutex> lock(ring_mtx);
            ring_cv.wait(
                lock, [&] { return ring_stopped || next_frame != seen_frame || !waiting.empty(); });
            if (ring_stopped)
                return;
            seen_frame = next_frame;
            received.swap(waiting);
        }
        for (auto& dump : received)
            if (open_dump(dump))
                open.push_back(std::move(dump));

        for (auto dump = open.begin(); dump != open.end();) {
            bool done = true;
            for (uint32_t freq_idx : readout_order) {
                if (!read_frequency(*dump, freq_idx))
                    return;
                done = done && dump->freqs[freq_idx].done;
            }
            if (done) {
                INFO("Baseband beam dump of event {:d} ended, {:d} of {:d} frequencies with "
                     "an error.",
                     dump->event_id, dump->num_errors, _num_freq);
                dump = open.erase(dump);
            } else {
                ++dump;
            }
        }
    }
}

bool basebandBeamReadout::open_dump(beamDump& dump) {
    std::sort(dump.beams.begin(), dump.beams.end());
    dump.beams.erase(std::unique(dump.beams.begin(), dump.beams.end()), dump.beams.end());
    if (dump.beams.empty()) {
        dump.beams.resize(_num_beams);
        std::iota(dump.beams.begin(), dump.beams.end(), 0);
    }
    INFO("Received baseband beam dump request for event {:d}: beams {}", dump.event_id,
         fmt::join(dump.beams, ", "));
    // Dump the beams of the request that the stage has, and name the others in the status
    const auto unknown = std::lower_bound(dump.beams.begin(), dump.beams.end(), _num_beams);
    if (unknown != dump.beams.end()) {
        dump.note = fmt::format(fmt("Beams not in the stage: {}."),
                                fmt::join(unknown, dump.beams.end(), ", "));
        dump.beams.erase(unknown, dump.beams.end());
    }
    std::string no_beams;
    if (dump.beams.empty())
        std::swap(no_beams, dump.note);
    const int64_t max_ahead_fpga =
        _max_request_ahead_s * 1e9 / Telescope::instance().seq_length_nsec();

    int64_t first_frame, ring_start_fpga, ring_end_fpga;
    {
        std::lock_guard<std::mutex> lock(ring_mtx);
        first_frame = oldest_frame;
        ring_start_fpga = frame_seq[oldest_frame % in_buf->num_frames];
        ring_end_fpga = frame_seq[(next_frame - 1) % in_buf->num_frames] + _num_samples;
    }

    for (uint32_t freq_idx = 0; freq_idx < uint32_t(_num_freq); ++freq_idx) {
        freqDump& freq = dump.freqs[freq_idx];
        const basebandRequest& request = freq.status->request;
        // Cut a request longer than max_dump_samples down to its middle, which is where
        // the signal at the nominal DM is.
        int64_t start_fpga = request.start_fpga;
        int64_t length_fpga = request.length_fpga;
        if (length_fpga > _max_dump_samples) {
            if (start_fpga >= 0)
                start_fpga += (length_fpga - _max_dump_samples) / 2;
            length_fpga = _max_dump_samples;
        }
        // A request without a start time is for the earliest samples of the ring
        if (start_fpga < 0)
            start_fpga = ring_start_fpga;
        freq.start_fpga = start_fpga;
        freq.end_fpga = start_fpga + length_fpga;
        freq.next_fpga = start_fpga;
        freq.next_frame = first_frame;

        freq.manager->update(*freq.status, [](basebandDumpStatus& status) {
            status.state = basebandDumpStatus::State::INPROGRESS;
            status.started = std::make_shared<std::chrono::system_clock::time_point>(
                std::chrono::system_clock::now());
        });

        if (!no_beams.empty())
            end_frequency(dump, freq_idx, no_beams);
        // The dispersion delay puts the low frequencies of a request ahead of the ring, and
        // the readout waits for them. Data further ahead means a wrong start time.
        else if (start_fpga - ring_end_fpga > max_ahead_fpga)
            end_frequency(dump, freq_idx,
                          "Requested data is further ahead than max_request_ahead_s.");
    }
    return no_beams.empty();
}

bool basebandBeamReadout::read_frequency(beamDump& dump, const uint32_t freq_idx) {
    freqDump& freq = dump.freqs[freq_idx];
    const uint32_t freq_id = freq_ids[freq_idx];
    const int num_beams = dump.beams.size();

    while (!freq.done) {
        // The output frame has the samples [out_start, out_end), from the ring frame `frame` on
        int64_t frame, out_start, out_end;
        {
            std::lock_guard<std::mutex> lock(ring_mtx);
            freq.next_frame = std::max(freq.next_frame, oldest_frame);
            if (freq.next_frame == next_frame)
                // The rest of the dump is not in the ring yet
                return true;
            frame = freq.next_frame;
            const int64_t frame_fpga_seq = frame_seq[frame % in_buf->num_frames];
            if (freq.next_fpga >= frame_fpga_seq + _num_samples) {
                // The frame is before the dump
                ++freq.next_frame;
                continue;
            }
            out_start = std::max(freq.next_fpga, frame_fpga_seq);
            out_end = std::min(out_start + _out_samples, freq.end_fpga);
            // Wait until the ring has the samples of the whole output frame, unless it
            // skips some of them
            int64_t f = frame;
            int64_t ring_end = frame_fpga_seq + _num_samples;
            while (ring_end < out_end && f + 1 < next_frame
                   && frame_seq[(f + 1) % in_buf->num_frames] == ring_end) {
                ++f;
                ring_end += _num_samples;
            }
            if (out_start < out_end && ring_end < out_end && f + 1 == next_frame)
                return true;
        }
        if (out_end <= out_start) {
            // The frame is past the dump, and so the rest of the dump was not in the ring
            end_frequency(dump, freq_idx, freq.num_copied ? "" : "No data captured.");
            break;
        }

        for (int i = 0; i < num_beams; ++i) {
            out_frames[i] = out_buf->wait_for_empty_frame(unique_name,
                                                          (out_frame_id + i) % out_buf->num_frames);
            if (out_frames[i] == nullptr)
                return false;
        }
        // The output frame has the samples [out_start, out_start + copied)
        int64_t copied = 0;
        {
            std::lock_guard<std::mutex> lock(ring_mtx);
            if (frame < oldest_frame)
                // The ring released the frame while the readout waited for output frames
                continue;
            for (int64_t f = frame; f < next_frame && out_start + copied < out_end; ++f) {
                const int64_t seq = frame_seq[f % in_buf->num_frames];
                if (f > frame && seq != out_start + copied)
                    // The ring skips samples
                    break;
                const int64_t first = out_start + copied - seq;
                const int64_t n = std::min(out_end - out_start - copied, _num_samples - first);
                const uint8_t* in_frame = in_buf->frames[f % in_buf->num_frames];
                for (int i = 0; i < num_beams; ++i) {
                    for (int pol = 0; pol < 2; ++pol) {
                        const int64_t in_offset =
                            ((int64_t(dump.beams[i]) * _num_freq + freq_idx) * 2 + pol)
                            * _num_samples;
                        memcpy(out_frames[i] + (pol * _out_samples + copied) * 2,
                               in_frame + (in_offset + first) * 2, n * 2);
                    }
                }
                copied += n;
                freq.next_frame = f;
            }
        }
        for (int i = 0; i < num_beams; ++i)
            for (int pol = 0; pol < 2; ++pol)
                memset(out_frames[i] + (pol * _out_samples + copied) * 2, 0,
                       (_out_samples - copied) * 2);

        if (freq.num_copied == 0) {
            freq.time0_fpga = out_start;
            const timespec time0 = Telescope::instance().to_time(freq.time0_fpga);
            freq.time0_ctime = ts_to_double(time0);
            freq.time0_ctime_offset = (time0.tv_nsec - fmod(freq.time0_ctime, 1.) * 1e9) / 1e9;
        }

        for (int i = 0; i < num_beams; ++i) {
            out_buf->allocate_new_metadata_object(out_frame_id);
            auto out_metadata =
                std::static_pointer_cast<BasebandMetadata>(out_buf->get_metadata(out_frame_id));
            out_metadata->event_id = dump.event_id;
            out_metadata->freq_id = freq_id;
            out_metadata->event_start_fpga = freq.start_fpga;
            out_metadata->event_end_fpga = freq.end_fpga;
            out_metadata->time0_fpga = freq.time0_fpga;
            out_metadata->time0_ctime = freq.time0_ctime;
            out_metadata->time0_ctime_offset = freq.time0_ctime_offset;
            // The beams have no packet arrival time
            out_metadata->first_packet_recv_time = 0;
            out_metadata->fpga0_ns = fpga0_ns;
            out_metadata->frame_fpga_seq = out_start;
            out_metadata->valid_to = copied;
            out_metadata->num_elements = 4;
            out_metadata->beam = dump.beams[i];
            out_buf->mark_frame_full(unique_name, out_frame_id);
            out_frame_id = (out_frame_id + 1) % out_buf->num_frames;
        }
        readout_sent_frame_counter.labels({std::to_string(freq_id)}).inc(num_beams);

        freq.num_copied += copied;
        freq.next_fpga = out_start + copied;
        if (freq.next_fpga >= freq.end_fpga)
            end_frequency(dump, freq_idx, "");
    }
    return true;
}

void basebandBeamReadout::end_frequency(beamDump& dump, const uint32_t freq_idx,
                                        const std::string& error) {
    freqDump& freq = dump.freqs[freq_idx];
    freq.done = true;
    std::string reason = error;
    if (error.empty() && freq.num_copied < freq.end_fpga - freq.start_fpga)
        reason = "Samples of the dump were not in the ring.";
    if (!dump.note.empty())
        reason += (reason.empty() ? "" : " ") + dump.note;
    if (!error.empty())
        ++dump.num_errors;
    if (!reason.empty())
        DEBUG("Baseband beam dump of event {:d}, freq {:d}: {:s}", dump.event_id,
              freq_ids[freq_idx], reason);
    freq.manager->update(*freq.status, [&](basebandDumpStatus& status) {
        status.state =
            error.empty() ? basebandDumpStatus::State::DONE : basebandDumpStatus::State::ERROR;
        status.reason = reason;
        status.finished = std::make_shared<std::chrono::system_clock::time_point>(
            std::chrono::system_clock::now());
    });
    readout_counter.labels({std::to_string(freq_ids[freq_idx]), error.empty() ? "done" : "error"})
        .inc();
}
