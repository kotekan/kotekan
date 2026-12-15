#include "sumBBBeamPower.hpp"

#include "StageFactory.hpp"   // for REGISTER_KOTEKAN_STAGE, StageMakerTemplate
#include "configUpdater.hpp"  // for configUpdater
#include "kotekanLogging.hpp" // for FATAL_ERROR, INFO, WARN
#include "truncate.hpp"       // for bit_truncate

#include <algorithm>  // for copy, fill, min
#include <cmath>      // for isfinite, llround, sqrt
#include <exception>  // for exception
#include <functional> // for _Bind_helper<>::type, bind, placeholders
#include <numeric>    // for lcm
#include <stdexcept>  // for invalid_argument

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;

REGISTER_KOTEKAN_STAGE(sumBBBeamPower);

// The products per beam, frequency and time: cudaBasebandBeamPower's bb_power_num_products
static const int num_products = 4;
// Keep the scaled sum within ±2^30 so bit_truncate can round it in int32.
static const int64_t max_num_times_per_output = 32768;

void from_json(const nlohmann::json& j, sumBBBeamPower::BeamOutput& b) {
    b.write = j.at("write").get<bool>();
    const auto& k = j.at("num_times_per_output");
    if (!k.is_number_integer())
        throw std::invalid_argument("num_times_per_output must be an integer");
    b.num_times_per_output = k.get<int64_t>();
    b.truncation = j.value("truncation", 0.f);
}

sumBBBeamPower::sumBBBeamPower(Config& config, const std::string& unique_name,
                               bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&sumBBBeamPower::main_thread, this)),
    in_buf(get_buffer("in_buf")), out_buf(get_buffer("out_buf")), out_id(out_buf) {
    in_buf->register_consumer(unique_name);
    out_buf->register_producer(unique_name);

    in_desc = in_buf->require_frame_desc<kotekan::GenericNDArray>();
    const std::vector<std::ptrdiff_t> extents = in_desc->get_extents();
    if (in_desc->get_value_datatype() != kotekan::int16 || extents.size() != 4
        || extents[3] != num_products)
        FATAL_ERROR("sumBBBeamPower: in_buf {:s} must be int16 [Tbp, B, F, 4]",
                    in_buf->buffer_name);
    num_times = extents[0];
    num_beams = extents[1];
    num_freq = extents[2];
    in_time_downsampling = in_desc->get_dimscaling(0);
    out_buf->ensure_frame_desc(kotekan::GenericNDArray::describe(
        kotekan::int32, "bb_beam_power", {num_times, num_freq, num_products},
        {in_desc->get_dimname(0), in_desc->get_dimname(2), in_desc->get_dimname(3)},
        {in_time_downsampling, 1, 1}));
    out_desc = out_buf->get_frame_desc<kotekan::GenericNDArray>();

    beams.resize(num_beams);
    for (BeamSum& beam : beams) {
        beam.sum.resize(num_times * num_freq * num_products);
        beam.count.resize(num_times * num_freq);
        beam.truncation.resize(num_times);
    }

    // The initial block arrives through this callback during subscribe()
    if (config.exists(unique_name, "updatable_config/beam_outputs")) {
        kotekan::configUpdater::instance().subscribe(
            config.get<std::string>(unique_name, "updatable_config/beam_outputs"),
            std::bind(&sumBBBeamPower::update_beam_outputs, this, std::placeholders::_1));
    } else {
        nlohmann::json block;
        block["beam_outputs"] = config.get<nlohmann::json>(unique_name, "beam_outputs");
        if (!update_beam_outputs(block))
            FATAL_ERROR("sumBBBeamPower: beam_outputs is not valid");
    }
}

bool sumBBBeamPower::update_beam_outputs(nlohmann::json& json) {
    // Returning false rejects the update: configUpdater then stops kotekan
    std::vector<BeamOutput> new_outputs;
    try {
        new_outputs = json.at("beam_outputs").get<std::vector<BeamOutput>>();
    } catch (std::exception& e) {
        WARN("Rejecting beam outputs update: {:s}", e.what());
        return false;
    }
    if (std::ptrdiff_t(new_outputs.size()) != num_beams) {
        WARN("Rejecting beam outputs update: {:d} beams, but there are {:d}", new_outputs.size(),
             num_beams);
        return false;
    }
    for (const BeamOutput& b : new_outputs)
        if (b.num_times_per_output < 1 || b.num_times_per_output > max_num_times_per_output
            || !std::isfinite(b.truncation) || b.truncation < 0) {
            WARN("Rejecting beam outputs update: num_times_per_output {:d} (expected 1 to {:d}), "
                 "truncation {:f} (expected finite and nonnegative)",
                 b.num_times_per_output, max_num_times_per_output, b.truncation);
            return false;
        }
    std::lock_guard<std::mutex> lock(outputs_mtx);
    outputs = std::move(new_outputs);
    INFO("Beam outputs update: {:s}", json.at("beam_outputs").dump());
    return true;
}

void sumBBBeamPower::schedule_outputs(const uint64_t first_bin, const bool initial) {
    std::vector<BeamOutput> updates;
    {
        std::lock_guard<std::mutex> lock(outputs_mtx);
        updates.swap(outputs);
    }
    for (std::size_t b = 0; b < updates.size(); ++b) {
        BeamSum& beam = beams[b];
        const BeamOutput& next = updates[b];
        if (initial) {
            beam.output = beam.requested = next;
            continue;
        }
        if (next == beam.requested)
            continue;
        beam.requested = next;
        // Remember the first common sample boundary even if it falls in a gap.
        const uint64_t period = std::lcm(beam.output.write ? beam.output.num_times_per_output : 1,
                                         next.write ? next.num_times_per_output : 1);
        beam.change_bin = (first_bin + period - 1) / period * period;
    }
}

void sumBBBeamPower::add_bins(BeamSum& beam, const int b, const int16_t* const in,
                              const std::ptrdiff_t begin, const std::ptrdiff_t end,
                              const int64_t frame_number,
                              const std::shared_ptr<chordMetadata>& meta) {
    if (!beam.started) {
        const int64_t k = beam.output.num_times_per_output;
        beam.started = true;
        beam.frame_k = k;
        beam.output_frame = frame_number / k;
        beam.fpga_seq_num =
            meta->get_fpga_seq_num() - (frame_number % k) * num_times * in_time_downsampling;
        beam.meta = meta;
        std::fill(beam.sum.begin(), beam.sum.end(), 0);
        std::fill(beam.count.begin(), beam.count.end(), 0);
    }
    const int64_t k = beam.frame_k;
    // The input time bin t of this frame goes to the output time sample t_out
    const int64_t first_time = (frame_number % k) * num_times;
    for (std::ptrdiff_t t = begin; t < end; ++t) {
        const std::ptrdiff_t t_out = (first_time + t) / k;
        beam.truncation[t_out] = beam.output.truncation;
        const int16_t* const in_row = in + (t * num_beams + b) * num_freq * num_products;
        int64_t* const sum_row = beam.sum.data() + t_out * num_freq * num_products;
        int32_t* const count_row = beam.count.data() + t_out * num_freq;
        for (std::ptrdiff_t f = 0; f < num_freq; ++f) {
            const int16_t* const v = in_row + f * num_products;
            if (v[0] < 0)
                continue;
            for (int p = 0; p < num_products; ++p)
                sum_row[f * num_products + p] += v[p];
            ++count_row[f];
        }
    }
}

bool sumBBBeamPower::send_frame(BeamSum& beam, const int b) {
    uint8_t* const out_frame = out_buf->wait_for_empty_frame(unique_name, out_id);
    if (out_frame == nullptr)
        return false;
    int32_t* const out = (int32_t*)out_frame;
    const int64_t k = beam.frame_k;
    for (std::ptrdiff_t t = 0; t < num_times; ++t) {
        const double truncation = beam.truncation[t];
        for (std::ptrdiff_t f = 0; f < num_freq; ++f) {
            const std::ptrdiff_t i = t * num_freq + f;
            const int32_t n = beam.count[i];
            int32_t* const v = out + i * num_products;
            if (n == 0) {
                const int32_t empty[num_products] = {-1, -1, 0, 0};
                std::copy(empty, empty + num_products, v);
                continue;
            }
            for (int p = 0; p < num_products; ++p)
                v[p] = std::llround(double(beam.sum[i * num_products + p]) * k / n);
            if (truncation > 0) {
                // The voltage samples summed, if the input bins lost none
                const double num_samples = double(n) * in_time_downsampling;
                const double cross_noise =
                    std::sqrt(double(v[0]) * double(v[1]) / (2 * num_samples));
                const double noise[num_products] = {v[0] / std::sqrt(num_samples),
                                                    v[1] / std::sqrt(num_samples), cross_noise,
                                                    cross_noise};
                for (int p = 0; p < num_products; ++p)
                    v[p] = bit_truncate(v[p], int32_t(std::min(truncation * noise[p], 1e9)));
            }
        }
    }

    out_buf->allocate_new_metadata_object(out_id);
    const auto out_meta = get_chord_metadata(out_buf, out_id);
    out_meta->deepCopy(beam.meta);
    out_meta->set_from_frame_desc(out_desc);
    out_meta->set_fpga_seq_num(beam.fpga_seq_num);
    out_meta->set_time_downsampling_fpga(k * in_time_downsampling);
    out_meta->set_beam_id(b);
    out_buf->mark_frame_full(unique_name, out_id++);
    beam.started = false;
    beam.meta.reset();
    return true;
}

void sumBBBeamPower::main_thread() {
    frameID in_id(in_buf);
    const int64_t frame_length = num_times * in_time_downsampling;
    int64_t last_seq = -1;
    std::vector<int> freq;

    while (!stop_thread) {
        const uint8_t* const in_frame = in_buf->wait_for_full_frame(unique_name, in_id);
        if (in_frame == nullptr)
            break;
        const auto meta = get_chord_metadata(in_buf, in_id);
        if (!meta)
            FATAL_ERROR("sumBBBeamPower: {:s}[{:d}] has no chordMetadata", in_buf->buffer_name,
                        (int)in_id);
        meta->check_frame_desc(in_desc);
        if (!meta->has_fpga_seq_num() || !meta->has_time_downsampling_fpga()
            || !meta->has_coarse_freq())
            FATAL_ERROR("sumBBBeamPower: {:s} frames need fpga_seq_num, time_downsampling_fpga "
                        "and coarse_freq",
                        in_buf->buffer_name);
        if (meta->get_time_downsampling_fpga() != in_time_downsampling)
            FATAL_ERROR("sumBBBeamPower: time_downsampling_fpga {:d} does not match the time "
                        "axis scaling {:d}",
                        meta->get_time_downsampling_fpga(), in_time_downsampling);
        const int64_t seq = meta->get_fpga_seq_num();
        if (last_seq < 0) {
            freq = meta->get_coarse_freq();
            if (std::ptrdiff_t(freq.size()) != num_freq)
                FATAL_ERROR("sumBBBeamPower: coarse_freq has {:d} entries, expected {:d}",
                            freq.size(), num_freq);
        } else if (meta->get_coarse_freq() != freq) {
            FATAL_ERROR("sumBBBeamPower: {:s} changed coarse_freq at FPGA sample {:d}",
                        in_buf->buffer_name, seq);
        }
        // Frames may be missing, but their start times must stay on the same grid.
        if (seq <= last_seq || (last_seq >= 0 && (seq - last_seq) % frame_length != 0))
            FATAL_ERROR("sumBBBeamPower: fpga_seq_num {:d} does not follow {:d} with frame "
                        "length {:d}",
                        seq, last_seq, frame_length);
        const int64_t frame_number = seq / frame_length;
        const uint64_t first_bin = frame_number * num_times;
        schedule_outputs(first_bin, last_seq < 0);
        last_seq = seq;

        const auto* const in = reinterpret_cast<const int16_t*>(in_frame);
        for (int b = 0; b < num_beams; ++b) {
            BeamSum& beam = beams[b];
            if (beam.started && frame_number / beam.frame_k != beam.output_frame)
                if (!send_frame(beam, b))
                    return;

            std::ptrdiff_t begin = 0;
            if (!(beam.output == beam.requested) && beam.change_bin < first_bin + num_times) {
                if (beam.change_bin > first_bin) {
                    begin = beam.change_bin - first_bin;
                    if (beam.output.write)
                        add_bins(beam, b, in, 0, begin, frame_number, meta);
                }
                // Switching off, or a truncation change, keeps the frame until its end.
                if (beam.started && beam.requested.write
                    && beam.requested.num_times_per_output != beam.frame_k)
                    if (!send_frame(beam, b))
                        return;
                beam.output = beam.requested;
            }
            if (beam.output.write)
                add_bins(beam, b, in, begin, num_times, frame_number, meta);
            if (beam.started && frame_number % beam.frame_k == beam.frame_k - 1)
                if (!send_frame(beam, b))
                    return;
        }
        in_buf->mark_frame_empty(unique_name, in_id++);
    }
}
