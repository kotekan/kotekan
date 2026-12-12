#include "basebandDumpBeamformer.hpp"

#include "BasebandMetadata.hpp"   // for BasebandMetadata
#include "StageFactory.hpp"       // for REGISTER_KOTEKAN_STAGE, StageMakerTemplate
#include "basebandApiManager.hpp" // for basebandApiManager
#include "chordMetadata.hpp"      // for get_chord_metadata
#include "kotekanLogging.hpp"     // for WARN, FATAL_ERROR

#include "fmt.hpp" // for format, fmt

#include <algorithm>  // for clamp, copy_n, fill_n, find, max, min
#include <chrono>     // for duration
#include <cstddef>    // for size_t
#include <functional> // for bind
#include <iterator>   // for next
#include <memory>     // for static_pointer_cast
#include <numeric>    // for iota
#include <stdexcept>  // for runtime_error
#include <thread>     // for thread

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;

REGISTER_KOTEKAN_STAGE(basebandDumpBeamformer);

basebandDumpBeamformer::basebandDumpBeamformer(Config& config, const std::string& unique_name,
                                               bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container,
          std::bind(&basebandDumpBeamformer::main_thread, this)),
    num_dishes(config.get<int>(unique_name, "num_elements") / 2),
    num_local_freq(config.get<int>(unique_name, "num_local_freq")),
    bb_num_beams(config.get<int>(unique_name, "bb_num_beams")),
    bb_phase_lifetime_in_samples(
        config.get<std::int64_t>(unique_name, "bb_phase_lifetime_in_samples")),
    num_phase_frames(config.get<std::int64_t>(unique_name, "num_phase_frames")),
    phase_wait_s(config.get_default<double>(unique_name, "phase_wait_s", 10.0)),
    beams(config.get_default<std::vector<int>>(unique_name, "beams", {})),
    in_buf(get_buffer("in_buf")), A_buffer(get_buffer("bb_phase")),
    S_buffer(get_buffer("bb_scale")), out_buf(get_buffer("out_buf")),
    frame_counter(kotekan::prometheus::Metrics::instance().add_counter(
        "kotekan_baseband_dump_beamformer_frames_total", unique_name, {"status"})) {
    frame_counter.labels({"done"}).inc(0);
    frame_counter.labels({"dropped"}).inc(0);
    if (beams.empty()) {
        beams.resize(bb_num_beams);
        std::iota(beams.begin(), beams.end(), 0);
    }
    for (int beam : beams)
        if (beam < 0 || beam >= bb_num_beams)
            throw std::runtime_error(
                fmt::format(fmt("beam {:d} is not one of the {:d} beams"), beam, bb_num_beams));
    if (num_phase_frames < 1 || bb_phase_lifetime_in_samples < 1)
        throw std::runtime_error(
            "num_phase_frames and bb_phase_lifetime_in_samples must be positive");

    const std::size_t A_size = std::size_t(num_local_freq) * 2 * bb_num_beams * num_dishes * 2;
    const std::size_t S_size = std::size_t(num_local_freq) * 2 * bb_num_beams * 4;
    if (A_buffer->frame_size != A_size || S_buffer->frame_size != S_size)
        throw std::runtime_error(
            fmt::format(fmt("bb_phase and bb_scale frames have {:d} and {:d} bytes, expected "
                            "{:d} and {:d}"),
                        A_buffer->frame_size, S_buffer->frame_size, A_size, S_size));
    // An input sample has one byte for each input, an output sample two for each beam and
    // polarization.
    if (in_buf->frame_size % (2 * num_dishes)
        || out_buf->frame_size != in_buf->frame_size / (2 * num_dishes) * 4)
        throw std::runtime_error(
            fmt::format(fmt("in_buf and out_buf frames have {:d} and {:d} bytes; they must hold "
                            "the same samples of {:d} inputs and of one beam"),
                        in_buf->frame_size, out_buf->frame_size, 2 * num_dishes));
    if (out_buf->num_frames < int(beams.size()))
        throw std::runtime_error(
            fmt::format(fmt("out_buf has {:d} frames, fewer than the {:d} beams of a dump frame"),
                        out_buf->num_frames, beams.size()));

    in_buf->register_consumer(unique_name);
    A_buffer->register_consumer(unique_name);
    S_buffer->register_consumer(unique_name);
    out_buf->register_producer(unique_name);

    held.resize(in_buf->num_frames);
    history_seq.assign(num_phase_frames, -1);
    history_A.resize(num_phase_frames * num_local_freq * 2 * beams.size() * num_dishes * 2);
    history_S.resize(num_phase_frames * num_local_freq * 2 * beams.size());
}

void basebandDumpBeamformer::main_thread() {
    std::thread dump(&basebandDumpBeamformer::dump_thread, this);
    try {
        keep_phases();
    } catch (...) {
        // A FATAL_ERROR has started the shutdown, which ends the dump thread
        dump.join();
        throw;
    }
    {
        // With the mutex, so that a dump thread about to wait does not miss this
        std::lock_guard<std::mutex> lock(history_mutex);
    }
    history_cv.notify_all();
    dump.join();
}

void basebandDumpBeamformer::keep_phases() {
    const std::size_t num_beams = beams.size();
    for (std::int64_t frame_index = 0; !stop_thread; ++frame_index) {
        const int A_frame_id = frame_index % A_buffer->num_frames;
        const int S_frame_id = frame_index % S_buffer->num_frames;
        const std::int8_t* const A_frame =
            (const std::int8_t*)A_buffer->wait_for_full_frame(unique_name, A_frame_id);
        if (!A_frame)
            break;
        const std::int32_t* const S_frame =
            (const std::int32_t*)S_buffer->wait_for_full_frame(unique_name, S_frame_id);
        if (!S_frame)
            break;

        const auto A_meta = get_chord_metadata(A_buffer, A_frame_id);
        const std::int64_t seq = A_meta->get_fpga_seq_num();
        if (std::int64_t(get_chord_metadata(S_buffer, S_frame_id)->get_fpga_seq_num()) != seq)
            FATAL_ERROR("The phases are of FPGA sample {:d} and the scales of another", seq);

        {
            std::lock_guard<std::mutex> lock(history_mutex);
            if (frequency_channels.empty()) {
                frequency_channels = A_meta->get_coarse_freq();
                if (int(frequency_channels.size()) != num_local_freq)
                    FATAL_ERROR("The phases have {:d} frequencies, expected {:d}",
                                frequency_channels.size(), num_local_freq);
            }
            // The phases that a waiting frame needs, before they are replaced
            hold_phases();
            const std::size_t slot = (seq / bb_phase_lifetime_in_samples) % num_phase_frames;
            const std::size_t A_stride = num_dishes * 2;
            std::int8_t* const A_slot =
                &history_A[slot * num_local_freq * 2 * num_beams * A_stride];
            std::int32_t* const S_slot = &history_S[slot * num_local_freq * 2 * num_beams];
            for (std::size_t fp = 0; fp < std::size_t(num_local_freq) * 2; ++fp) {
                for (std::size_t b = 0; b < num_beams; ++b) {
                    const std::size_t from = fp * bb_num_beams + beams[b];
                    std::copy_n(A_frame + from * A_stride, A_stride,
                                A_slot + (fp * num_beams + b) * A_stride);
                    S_slot[fp * num_beams + b] = S_frame[from];
                }
            }
            history_seq[slot] = seq;
            history_end = seq + bb_phase_lifetime_in_samples;
        }
        history_cv.notify_all();

        A_buffer->mark_frame_empty(unique_name, A_frame_id);
        S_buffer->mark_frame_empty(unique_name, S_frame_id);
    }
}

std::shared_ptr<const basebandDumpBeamformer::Phases>
basebandDumpBeamformer::copy_phases(const std::int64_t seq, const std::uint32_t freq_id) {
    const auto freq = std::find(frequency_channels.begin(), frequency_channels.end(), int(freq_id));
    if (freq == frequency_channels.end())
        return nullptr;
    const std::size_t f = freq - frequency_channels.begin();

    // The phase matrices need not start at a multiple of their lifetime
    const std::int64_t k0 = seq / bb_phase_lifetime_in_samples;
    for (std::int64_t k = k0; k >= 0 && k >= k0 - 1; --k) {
        const std::size_t slot = k % num_phase_frames;
        const std::int64_t slot_seq = history_seq[slot];
        if (slot_seq >= 0 && slot_seq <= seq && seq < slot_seq + bb_phase_lifetime_in_samples) {
            // Frames of one frequency and time share their phases
            std::weak_ptr<const Phases>& shared = held_phases[{slot_seq, f}];
            if (auto phases = shared.lock())
                return phases;
            const std::size_t num = 2 * beams.size();
            const std::size_t A_stride = num_dishes * 2;
            auto phases = std::make_shared<Phases>();
            phases->seq = slot_seq;
            phases->A.assign(&history_A[(slot * num_local_freq + f) * num * A_stride],
                             &history_A[(slot * num_local_freq + f) * num * A_stride]
                                 + num * A_stride);
            phases->S.assign(&history_S[(slot * num_local_freq + f) * num],
                             &history_S[(slot * num_local_freq + f) * num] + num);
            shared = phases;
            return phases;
        }
    }
    return nullptr;
}

std::shared_ptr<const basebandDumpBeamformer::Phases>
basebandDumpBeamformer::get_phases(const std::int64_t seq, const std::uint32_t freq_id) {
    std::unique_lock<std::mutex> lock(history_mutex);
    history_cv.wait_for(lock, std::chrono::duration<double>(phase_wait_s),
                        [&] { return stop_thread || seq < history_end; });
    if (stop_thread || seq >= history_end)
        return nullptr;
    return copy_phases(seq, freq_id);
}

void basebandDumpBeamformer::hold_phases() {
    for (auto it = held_phases.begin(); it != held_phases.end();)
        it = it->second.expired() ? held_phases.erase(it) : std::next(it);

    const std::int64_t frame_samples = in_buf->frame_size / (2 * num_dishes);
    // The frames from num_taken on are full or empty until the dump thread takes them. A frame
    // can be in its slot only once the dump thread has released the frame that was there.
    for (hold_next = std::max(hold_next, num_taken); hold_next < num_released + in_buf->num_frames;
         ++hold_next) {
        const int frame_id = hold_next % in_buf->num_frames;
        if (in_buf->is_frame_empty(frame_id))
            return;
        const auto meta =
            std::static_pointer_cast<BasebandMetadata>(in_buf->get_metadata(frame_id));
        const std::int64_t end =
            meta->frame_fpga_seq + std::clamp<std::int64_t>(meta->valid_to, 0, frame_samples);
        // A frame that ends past the newest phases is held when they are there
        if (end > history_end)
            return;
        held[frame_id].clear();
        for (std::int64_t seq = meta->frame_fpga_seq; seq < end;) {
            const auto phases = copy_phases(seq, meta->freq_id);
            if (!phases)
                break;
            held[frame_id].push_back(phases);
            seq = phases->seq + bb_phase_lifetime_in_samples;
        }
    }
}

void basebandDumpBeamformer::form_beam(const std::uint8_t* const E, const std::int8_t* const A,
                                       const std::int32_t* const S, std::int8_t* const J,
                                       const std::int64_t num_samples, const int num_beams,
                                       const int b, const int num_dishes,
                                       const std::int64_t frame_samples,
                                       const std::int64_t sample0) {
    std::vector<std::int32_t> Ere(num_dishes), Eim(num_dishes), Are(num_dishes), Aim(num_dishes);
    for (int p = 0; p < 2; ++p) {
        const std::int8_t* const A_beam = A + std::size_t(p * num_beams + b) * num_dishes * 2;
        for (int d = 0; d < num_dishes; ++d) {
            Are[d] = A_beam[2 * d];
            Aim[d] = A_beam[2 * d + 1];
        }
        const std::int64_t scale = S[p * num_beams + b];
        std::int8_t* const J_beam = J + (p * frame_samples + sample0) * 2;
        for (std::int64_t t = 0; t < num_samples; ++t) {
            const std::uint8_t* const E_sample = E + (t * 2 + p) * num_dishes;
            // Real in the high nibble, imaginary in the low one, each offset by 8
            for (int d = 0; d < num_dishes; ++d) {
                Ere[d] = int(E_sample[d] >> 4) - 8;
                Eim[d] = int(E_sample[d] & 0xf) - 8;
            }
            std::int32_t Jre = 0, Jim = 0;
            for (int d = 0; d < num_dishes; ++d) {
                Jre += Are[d] * Ere[d] - Aim[d] * Eim[d];
                Jim += Are[d] * Eim[d] + Aim[d] * Ere[d];
            }
            // Scale, round and clamp as the GPU kernel does
            J_beam[2 * t] = std::clamp<std::int64_t>((Jre * scale + (1 << 23)) >> 24, -127, 127);
            J_beam[2 * t + 1] =
                std::clamp<std::int64_t>((Jim * scale + (1 << 23)) >> 24, -127, 127);
        }
    }
}

std::vector<int>
basebandDumpBeamformer::request_beams(kotekan::basebandReadoutManager* const readout,
                                      const std::uint64_t event_id) const {
    std::vector<int> frame_beams;
    const auto dump = readout ? readout->find(event_id) : nullptr;
    if (!dump || dump->request.beams.empty()) {
        frame_beams.resize(beams.size());
        std::iota(frame_beams.begin(), frame_beams.end(), 0);
        return frame_beams;
    }
    for (const int beam : dump->request.beams) {
        const auto it = std::find(beams.begin(), beams.end(), beam);
        if (it == beams.end())
            return {};
        frame_beams.push_back(it - beams.begin());
    }
    return frame_beams;
}

void basebandDumpBeamformer::dump_thread() {
    const int num_beams = beams.size();
    const std::int64_t frame_samples = in_buf->frame_size / (2 * num_dishes);
    int out_frame_id = 0;
    for (int in_frame_id = 0; !stop_thread; in_frame_id = (in_frame_id + 1) % in_buf->num_frames) {
        const std::uint8_t* const in_frame = in_buf->wait_for_full_frame(unique_name, in_frame_id);
        if (!in_frame)
            break;
        const auto in_meta =
            std::static_pointer_cast<BasebandMetadata>(in_buf->get_metadata(in_frame_id));

        auto* const readout =
            kotekan::basebandApiManager::instance().find_readout_manager(in_meta->freq_id);
        const std::vector<int> frame_beams = request_beams(readout, in_meta->event_id);
        // Why the frame is dropped, if it is
        std::string error;
        if (frame_beams.empty())
            error = "The stage does not form a beam of the request.";

        // The phases of the frame are held while it waits here
        std::vector<std::int8_t*> out_frames;
        for (std::size_t i = 0; i < frame_beams.size(); ++i) {
            out_frames.push_back((std::int8_t*)out_buf->wait_for_empty_frame(
                unique_name, (out_frame_id + i) % out_buf->num_frames));
            if (!out_frames.back())
                break;
        }
        if (!out_frames.empty() && !out_frames.back())
            break;
        std::vector<std::shared_ptr<const Phases>> frame_phases;
        {
            std::lock_guard<std::mutex> lock(history_mutex);
            frame_phases.swap(held[in_frame_id]);
            ++num_taken;
        }

        // The samples past valid_to are padding, and their beams are 0
        const std::int64_t num_valid =
            std::clamp<std::int64_t>(in_meta->valid_to, 0, frame_samples);
        for (std::int64_t t = 0; error.empty() && t < num_valid;) {
            const std::int64_t seq = in_meta->frame_fpga_seq + t;
            std::shared_ptr<const Phases> phases;
            for (const auto& held_for_frame : frame_phases)
                if (held_for_frame->seq <= seq
                    && seq < held_for_frame->seq + bb_phase_lifetime_in_samples)
                    phases = held_for_frame;
            if (!phases)
                phases = get_phases(seq, in_meta->freq_id);
            if (!phases) {
                error = "No phases to form the beams with.";
                break;
            }
            const std::int64_t num =
                std::min(phases->seq + bb_phase_lifetime_in_samples - seq, num_valid - t);
            for (std::size_t i = 0; i < frame_beams.size(); ++i)
                form_beam(in_frame + t * 2 * num_dishes, phases->A.data(), phases->S.data(),
                          out_frames[i], num, num_beams, frame_beams[i], num_dishes, frame_samples,
                          t);
            t += num;
        }
        for (std::int8_t* const out_frame : out_frames)
            for (int p = 0; p < 2; ++p)
                std::fill_n(out_frame + (p * frame_samples + num_valid) * 2,
                            (frame_samples - num_valid) * 2, 0);

        if (readout && !stop_thread)
            readout->beam_frame_done(in_meta->event_id, num_valid * 2 * num_dishes,
                                     in_meta->frame_fpga_seq + num_valid
                                         >= std::int64_t(in_meta->event_end_fpga),
                                     error);

        if (error.empty()) {
            for (const int b : frame_beams) {
                out_buf->allocate_new_metadata_object(out_frame_id);
                out_buf->get_metadata(out_frame_id)->deepCopy(in_buf->get_metadata(in_frame_id));
                std::static_pointer_cast<BasebandMetadata>(out_buf->get_metadata(out_frame_id))
                    ->beam = beams[b];
                out_buf->mark_frame_full(unique_name, out_frame_id);
                out_frame_id = (out_frame_id + 1) % out_buf->num_frames;
            }
            frame_counter.labels({"done"}).inc();
        } else if (!stop_thread) {
            WARN("Dropping the frame of event {:d}, frequency {:d}, FPGA sample {:d}: {:s}",
                 in_meta->event_id, in_meta->freq_id, in_meta->frame_fpga_seq, error);
            frame_counter.labels({"dropped"}).inc();
        }
        in_buf->mark_frame_empty(unique_name, in_frame_id);
        {
            // After the frame is empty, so that hold_phases does not take it for the next one
            std::lock_guard<std::mutex> lock(history_mutex);
            ++num_released;
        }
    }
}
