#include "setBBBeams.hpp"

#include "Config.hpp"          // for Config
#include "N2Util.hpp"          // for frameID
#include "StageFactory.hpp"    // for REGISTER_KOTEKAN_STAGE
#include "beamUtil.hpp"        // for FixedBBBeam, TrackingBBBeam
#include "buffer.hpp"          // for Buffer
#include "bufferContainer.hpp" // for bufferContainer
#include "chordMetadata.hpp"   // for chordMetadata, metadata_is_chord, CHORD_META_MAX_DIM, CHO...
#include "configUpdater.hpp"   // for configUpdater
#include "kotekanLogging.hpp"  // for FATAL_ERROR, DEBUG, INFO, WARN
#include "restServer.hpp"      // for restServer, connectionInstance

#include <cmath>      // for isfinite, fabs, NAN
#include <cstring>    // for memcmp, memcpy
#include <exception>  // for exception
#include <functional> // for bind, placeholders
#include <mutex>      // for lock_guard
#include <vector>     // for vector

using Beams::FixedBBBeam;
using Beams::TrackingBBBeam;
using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::connectionInstance;
using kotekan::restServer;
using kotekan::Stage;
using N2::frameID;

constexpr double deg2rad = M_PI / 180.0;

REGISTER_KOTEKAN_STAGE(setBBBeams);

// Whether the position of a tracking beam is one the stage can point at
static bool valid_position(const TrackingBBBeam& b) {
    return b.fixed ? std::isfinite(b.az_deg) && b.el_deg > 0 && b.el_deg <= 90
                   : std::isfinite(b.ra_cirs_deg) && std::isfinite(b.dec_cirs_deg)
                         && std::fabs(b.dec_cirs_deg) <= 90;
}

// The unit vector in the topocentric frame (East, North, Up) at an azimuth and elevation
static vec3d_t topo_vector(const double az_deg, const double el_deg) {
    const double az = deg2rad * az_deg;
    const double el = deg2rad * el_deg;
    return {sin(az) * cos(el), cos(az) * cos(el), sin(el)};
}

setBBBeams::setBBBeams(Config& config, const std::string& unique_name,
                       bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&setBBBeams::main_thread, this)),
    fixed_mode(config.get<std::string>(unique_name, "fixed_mode")),
    num_beams(config.get<uint32_t>(unique_name, "num_beams")),
    time_downsampling_fpga(config.get<uint64_t>(unique_name, "time_downsampling_fpga")),
    pointing_record_period(config.get_default<uint64_t>(unique_name, "pointing_record_period", 0)),
    fixed_beam_table(config.get_default<std::vector<FixedBBBeam>>(unique_name, "fixed_beams", {})),
    tracking_beam_table(
        config.get_default<std::vector<TrackingBBBeam>>(unique_name, "tracking_beams", {})),
    num_x(config.get_default<uint32_t>(unique_name, "num_x", 0)),
    num_y(config.get_default<uint32_t>(unique_name, "num_y", 0)),
    x_min(config.get_default<double>(unique_name, "x_min", 0.0)),
    x_max(config.get_default<double>(unique_name, "x_max", 0.0)),
    y_min(config.get_default<double>(unique_name, "y_min", 0.0)),
    y_max(config.get_default<double>(unique_name, "y_max", 0.0)) {

    // Get Buffer
    metadata_source = get_buffer("metadata_source");
    metadata_source->register_consumer(unique_name);
    out_pos_buf = get_buffer("out_pos_buf");
    out_pos_buf->register_producer(unique_name);
    out_id_buf = get_buffer("out_id_buf");
    out_id_buf->register_producer(unique_name);
    out_pointing_buf =
        config.exists(unique_name, "out_pointing_buf") ? get_buffer("out_pointing_buf") : nullptr;
    if (out_pointing_buf != nullptr)
        out_pointing_buf->register_producer(unique_name);

    // Check mode & assign num_beams
    if (fixed_mode == "manual") {
        fixed_beams = fixed_beam_table;
    } else if (fixed_mode == "grid") {
        if (num_x == 0 || num_y == 0)
            FATAL_ERROR("grid mode, but num_x ({:d}) or num_y ({:d}) is 0", num_x, num_y);
        fixed_beams = build_grid_beams();
    } else if (fixed_mode == "grid_degrees") {
        if (num_x == 0 || num_y == 0)
            FATAL_ERROR("grid_degrees mode, but num_x ({:d}) or num_y ({:d}) is 0", num_x, num_y);
        fixed_beams = build_grid_deg_beams();
    } else {
        FATAL_ERROR("Unknown fixed_mode: {:s}", fixed_mode);
    }
    tracking_beams = tracking_beam_table;
    for (const TrackingBBBeam& b : tracking_beams)
        if (!valid_position(b))
            FATAL_ERROR("tracking_beams has a position out of range: {}", b);
    // The initial block arrives through this callback during subscribe()
    if (config.exists(unique_name, "updatable_config/tracking_beams"))
        kotekan::configUpdater::instance().subscribe(
            config.get<std::string>(unique_name, "updatable_config/tracking_beams"),
            std::bind(&setBBBeams::update_tracking_beams, this, std::placeholders::_1));

    if (fixed_mode == "manual" && fixed_beams.empty() && tracking_beams.empty())
        FATAL_ERROR("manual mode, but `fixed_beams` and `tracking_beams` are empty");
    if (fixed_beams.size() + tracking_beams.size() != num_beams)
        FATAL_ERROR("Number of fixed {:d} + tracking {:d} beams != num_beams {:d}",
                    fixed_beams.size(), tracking_beams.size(), num_beams);

    using namespace std::placeholders;
    restServer& rest_server = restServer::instance();
    rest_server.register_get_callback(unique_name + "/beams",
                                      std::bind(&setBBBeams::send_beams, this, _1));

    out_pos_buf->require_frame_desc(kotekan::NDArray<float, 2>::describe(
        "bb_beam_positions", {static_cast<ptrdiff_t>(num_beams), 2}, {"B", "X/Y"}, {1, 1}));
    out_id_buf->require_frame_desc(kotekan::NDArray<uint64_t, 1>::describe(
        "bb_beam_ids", {static_cast<ptrdiff_t>(num_beams)}, {"B"}, {1}));
    if (out_pointing_buf != nullptr)
        out_pointing_buf->require_frame_desc(kotekan::NDArray<float, 2>::describe(
            "bb_pointing", {static_cast<ptrdiff_t>(num_beams), 3}, {"B", "RA/Dec/on"}, {1, 1}));
}

setBBBeams::~setBBBeams() {
    restServer& rest_server = restServer::instance();
    rest_server.remove_get_callback(unique_name + "/beams");
}

void setBBBeams::send_beams(connectionInstance& conn) {
    nlohmann::json reply = {};
    reply.emplace("fixed_beams", fixed_beams);
    {
        std::lock_guard<std::mutex> lock(tracking_mtx);
        reply.emplace("tracking_beams", tracking_beams);
    }
    conn.send_json_reply(reply);
}

bool setBBBeams::update_tracking_beams(nlohmann::json& json) {
    // Returning false rejects the update: configUpdater then stops kotekan
    std::vector<TrackingBBBeam> beams;
    try {
        beams = json.at("tracking_beams").get<std::vector<TrackingBBBeam>>();
    } catch (std::exception& e) {
        WARN("Rejecting tracking beams update: {:s}", e.what());
        return false;
    }
    for (const TrackingBBBeam& b : beams)
        if (!valid_position(b)) {
            WARN("Rejecting tracking beams update: {}", b);
            return false;
        }
    std::lock_guard<std::mutex> lock(tracking_mtx);
    // The initial block sets the number of tracking beams
    if (tracking_version > 0 && beams.size() != tracking_beams.size()) {
        WARN("Rejecting tracking beams update: {:d} beams, but there are {:d}", beams.size(),
             tracking_beams.size());
        return false;
    }
    tracking_beams = std::move(beams);
    ++tracking_version;
    INFO("Tracking beams update {:d}: {:s}", tracking_version,
         nlohmann::json(tracking_beams).dump());
    return true;
}

std::vector<FixedBBBeam> setBBBeams::build_grid_beams() const {

    std::vector<FixedBBBeam> grid_beams(num_x * num_y);

    for (uint32_t by = 0; by < num_y; by++) {
        for (uint32_t bx = 0; bx < num_x; bx++) {
            const uint32_t b = bx + num_x * by;

            // A single beam along an axis sits at the midpoint
            double x = num_x == 1 ? (x_min + x_max) / 2
                                  : (x_min * (num_x - bx - 1) + x_max * bx) / (num_x - 1);
            double y = num_y == 1 ? (y_min + y_max) / 2
                                  : (y_min * (num_y - by - 1) + y_max * by) / (num_y - 1);
            grid_beams.at(b) = {.id = b, .x_dir_grid = x, .y_dir_grid = y};
        }
    }

    return grid_beams;
}

std::vector<FixedBBBeam> setBBBeams::build_grid_deg_beams() const {

    std::vector<FixedBBBeam> grid_beams(num_x * num_y);

    for (uint32_t by = 0; by < num_y; by++) {
        for (uint32_t bx = 0; bx < num_x; bx++) {
            const uint32_t b = bx + num_x * by;

            // A single beam along an axis sits at the midpoint
            double x = num_x == 1 ? (x_min + x_max) / 2
                                  : (x_min * (num_x - bx - 1) + x_max * bx) / (num_x - 1);
            double y = num_y == 1 ? (y_min + y_max) / 2
                                  : (y_min * (num_y - by - 1) + y_max * by) / (num_y - 1);
            grid_beams.at(b) = {
                .id = b, .x_dir_grid = sin(x * deg2rad), .y_dir_grid = sin(y * deg2rad)};
        }
    }

    return grid_beams;
}


void setBBBeams::main_thread() {

    frameID metadata_source_frame_id(metadata_source);
    frameID pos_frame_id(out_pos_buf);
    // The record for out_pointing_buf: the one in force, the output frame it applies from, and
    // whether it still has to be written
    int pointing_frame_id = 0;
    std::vector<float> record;
    uint64_t record_seq_num = 0;
    uint64_t record_frame = 0;
    bool record_pending = false;
    frameID id_frame_id(out_id_buf);

    if (stop_thread)
        return;

    // Grab the input buffer we're using for a clock.
    uint8_t* metadata_source_frame =
        (uint8_t*)metadata_source->wait_for_full_frame(unique_name, metadata_source_frame_id);
    if (metadata_source_frame == nullptr)
        return;

    // Grab the metadata and ensure it has the fields we need.
    const std::shared_ptr<const chordMetadata> metadata_source_meta =
        get_chord_metadata(metadata_source, metadata_source_frame_id);
    if (!metadata_source_meta->has_fpga_seq_num())
        FATAL_ERROR("metadata_source {:s} has no fpga_seq_num, needed for setting clock.",
                    metadata_source->buffer_name);

    // Grab the seq num
    uint64_t input_seq = metadata_source_meta->get_fpga_seq_num();
    // and the frequencies, which calcBBPhase needs for the phases
    const std::vector<int> coarse_freq = metadata_source_meta->has_coarse_freq()
                                             ? metadata_source_meta->get_coarse_freq()
                                             : std::vector<int>();

    // All we need, release the frame.
    metadata_source->mark_frame_empty(unique_name, metadata_source_frame_id++);
    // And unregister from the buffer entirely (otherwise would have to mark all frame as they come
    // in)
    metadata_source->unregister_consumer(unique_name);

    // Start this stream at the voltage stream's first sequence number, without rounding to our
    // own cadence: the GPU-side consumers locate phase-matrix element `k` at
    // `k * time_downsampling_fpga` FPGA samples after the logical beginning of the voltage ring
    // buffer, so both streams have to share an origin. (Same reasoning as PR #1644 for the bad
    // feed mask.)
    uint64_t num_frames = 0;         // Total number of frame output
    const uint64_t seq0 = input_seq; // seq number of 1st output frame

    while (!stop_thread) {
        // Grab output buffer frames
        float* beam_pos = (float*)out_pos_buf->wait_for_empty_frame(unique_name, pos_frame_id);
        if (beam_pos == nullptr)
            break;
        uint64_t* beam_id = (uint64_t*)out_id_buf->wait_for_empty_frame(unique_name, id_frame_id);
        if (beam_id == nullptr)
            break;

        // Compute the seq_num for this output frame
        uint64_t seq_num = seq0 + num_frames * time_downsampling_fpga;

        // Get the EOP at the center of this frame, needed for tracking beams.
        const Telescope& tel = Telescope::instance();
        const uint64_t t_inst_ns = tel.to_time_ns(seq_num + time_downsampling_fpga / 2);
        const EOP eop = tel.get_EOP_at_time_ns(t_inst_ns);

        // The tracking beams in force for this frame
        std::vector<TrackingBBBeam> tracking;
        {
            std::lock_guard<std::mutex> lock(tracking_mtx);
            tracking = tracking_beams;
        }
        // [B][RA/Dec/on]
        std::vector<float> pointing(3 * size_t(num_beams));

        DEBUG("Writing {:d} beams to {:s} and {:s}", fixed_beams.size() + tracking.size(),
              out_pos_buf->buffer_name, out_id_buf->buffer_name);

        // Write the fixed beams
        for (size_t b = 0; b < fixed_beams.size(); b++) {
            beam_id[b] = fixed_beams.at(b).id;
            beam_pos[2 * b + 0] = fixed_beams.at(b).x_dir_grid;
            beam_pos[2 * b + 1] = fixed_beams.at(b).y_dir_grid;
            pointing[3 * b + 0] = pointing[3 * b + 1] = NAN;
            pointing[3 * b + 2] = 1;
        }

        // Write the tracking beams
        const size_t b_off = fixed_beams.size();
        for (size_t b = 0; b < tracking.size(); b++) {
            beam_id[b + b_off] = tracking.at(b).id;

            // Get the pointing vector in the grid frame for this beam, from its RA and DEC or
            // from its fixed azimuth and elevation.
            const TrackingBBBeam& beam = tracking.at(b);
            const vec3d_t n_grid =
                beam.fixed ? tel.vec_topo_to_grid(topo_vector(beam.az_deg, beam.el_deg))
                           : tel.vec_cirs_ra_dec_to_grid(beam.ra_cirs_deg, beam.dec_cirs_deg, eop);
            // The position has no z component, so a target below the horizon cannot be given
            const bool on = beam.active && n_grid[2] > 0;
            // Set the beam position
            beam_pos[2 * (b + b_off) + 0] = on ? n_grid[0] : NAN;
            beam_pos[2 * (b + b_off) + 1] = on ? n_grid[1] : NAN;
            pointing[3 * (b + b_off) + 0] = beam.fixed ? beam.az_deg : beam.ra_cirs_deg;
            pointing[3 * (b + b_off) + 1] = beam.fixed ? beam.el_deg : beam.dec_cirs_deg;
            pointing[3 * (b + b_off) + 2] = on ? (beam.fixed ? 2 : 1) : 0;
        }

        // Set pos metadata
        out_pos_buf->allocate_new_metadata_object(pos_frame_id);
        const std::shared_ptr<chordMetadata> pos_meta =
            get_chord_metadata(out_pos_buf, pos_frame_id);

        // Set ndarray sizes and timing
        pos_meta->set_from_frame_desc(out_pos_buf->get_frame_desc<kotekan::GenericNDArray>());
        pos_meta->set_fpga_seq_num(seq_num);
        pos_meta->set_time_downsampling_fpga(time_downsampling_fpga);
        if (!coarse_freq.empty())
            pos_meta->set_coarse_freq(coarse_freq);

        // Check consistency just in case
        pos_meta->check_frame_desc(out_pos_buf->get_frame_desc<kotekan::GenericNDArray>());

        // Set id metadata
        out_id_buf->allocate_new_metadata_object(id_frame_id);
        const std::shared_ptr<chordMetadata> id_meta = get_chord_metadata(out_id_buf, id_frame_id);

        // Check consistency just in case
        id_meta->set_from_frame_desc(out_id_buf->get_frame_desc<kotekan::GenericNDArray>());
        id_meta->set_fpga_seq_num(seq_num);
        id_meta->set_time_downsampling_fpga(time_downsampling_fpga);
        if (!coarse_freq.empty())
            id_meta->set_coarse_freq(coarse_freq);

        // Check consistency just in case
        id_meta->check_frame_desc(out_id_buf->get_frame_desc<kotekan::GenericNDArray>());

        // Record the pointings from the first frame they apply to. The values are compared as
        // bytes, since NaN is not equal to itself.
        if (out_pointing_buf != nullptr) {
            const size_t record_size = pointing.size() * sizeof(float);
            const bool changed = record.size() != pointing.size()
                                 || std::memcmp(record.data(), pointing.data(), record_size) != 0;
            const bool repeat = !record_pending && pointing_record_period != 0
                                && num_frames - record_frame >= pointing_record_period;
            if (changed || repeat) {
                if (record_pending)
                    WARN("{:s} was full: the pointing record from FPGA sample {:d} is not written",
                         out_pointing_buf->buffer_name, record_seq_num);
                record = pointing;
                record_seq_num = seq_num;
                record_frame = num_frames;
                record_pending = true;
            }
            // A full buffer must not hold up the positions: the record waits for a later frame
            if (record_pending && out_pointing_buf->is_frame_empty(pointing_frame_id)) {
                uint8_t* frame =
                    out_pointing_buf->wait_for_empty_frame(unique_name, pointing_frame_id);
                if (frame == nullptr)
                    break;
                std::memcpy(frame, record.data(), record_size);
                out_pointing_buf->allocate_new_metadata_object(pointing_frame_id);
                const std::shared_ptr<chordMetadata> pointing_meta =
                    get_chord_metadata(out_pointing_buf, pointing_frame_id);
                pointing_meta->set_from_frame_desc(
                    out_pointing_buf->get_frame_desc<kotekan::GenericNDArray>());
                pointing_meta->set_fpga_seq_num(record_seq_num);
                out_pointing_buf->mark_frame_full(unique_name, pointing_frame_id);
                pointing_frame_id = (pointing_frame_id + 1) % out_pointing_buf->num_frames;
                record_pending = false;
            }
        }

        // Increment frames so next loop gets a new seq_num
        num_frames++;

        // Release filled frames.
        out_pos_buf->mark_frame_full(unique_name, pos_frame_id++);
        out_id_buf->mark_frame_full(unique_name, id_frame_id++);
    }
}
