#include "Config.hpp"                   // for Config
#include "N2Util.hpp"                   // for frameID
#include "StageFactory.hpp"             // for REGISTER_KOTEKAN_STAGE
#include "UpchannelizationSchedule.hpp" // for upchan_output_offset
#include "beamUtil.hpp"                 // for FRBBeam
#include "buffer.hpp"                   // for Buffer
#include "bufferContainer.hpp"          // for bufferContainer
#include "chordMetadata.hpp"  // for chordMetadata, metadata_is_chord, CHORD_META_MAX_DIM, CHO...
#include "kotekanLogging.hpp" // for FATAL_ERROR, DEBUG, INFO
#include "restServer.hpp"     // for restServer, connectionInstance

#include <vector>

using Beams::FRBBeam;
using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::connectionInstance;
using kotekan::restServer;
using kotekan::Stage;
using N2::frameID;

constexpr double deg2rad = M_PI / 180.0;


/**
 * @class setFRBBeams
 * @brief Produce FRB beam positions and ids.
 *
 * This stage produces the FRB beam positions and IDs used downstream. Beams are fixed relative to
 * the telescope, and scan with the Earth's rotation.
 *
 * This stage runs continuously, emitting one frame every `time_downsampling_fpga` FPGA samples,
 * the lifetime of the FRB2 beamforming weights calculated from the positions. The positions do not
 * change yet, but the plumbing allows for time-dependent beams.
 *
 * Beam positions may be set in multiple ways depending on the `mode` parameter:
 *   - `"manual"`: Read beams from the `beams` config parameter, which is a list of
 *              FRBBeam objects.
 *   - `"grid"`: A rectangular grid of beams on the sky, uniform in vector components nx & ny.
 *              Requires `num_x`, `num_y`, `x_min`, `x_max`, `y_min`, `y_max` parameters. With a
 *              single beam along an axis, that beam sits midway between the minimum and maximum.
 *              The beam at grid position (bx, by) has ID `bx + num_x * by`.
 *   - `"grid_degrees"`: As `grid`, but the grid is uniform in angle theta_x and theta_y from
 *              telescope zenith. `x_min`, etc are interpreted as angles in degrees.
 *              theta_x = arcsin(nx), theta_y = arcsin(ny).
 *
 * The output beam position buffer contains the nx and ny components of each beam pointing
 * vector in the GRID frame (ie. direction cosines relative to the telescope).
 *
 * In the GRID frame, a pointing vector n has components n = (nx, ny, nz). n is normalized (|n| =
 * 1), and the components nx, ny, nz are dimensionless. An upward-looking beam position will have nz
 * > 0, which can be computed from nz = sqrt(1 - nx^2 - ny^2).
 *
 * Beam IDs are u64 values used to identify beams in post.
 *
 * @par Buffers
 * @buffer metadata_source  Any time-dependent buffer with an `fpga_seq_num`, typically the voltage
 *                          buffer. Only its first frame is read; the output stream starts at its
 *                          `fpga_seq_num` plus the time offset of the upchannelizers' output
 *                          (see `upchan_output_offset`), where the FRB1 output begins.
 *      @buffer_format      Any
 *      @buffer_metadata    chordMetadata
 * @buffer out_pos_buf      Output beam positions in the GRID frame.
 *      @buffer_format      NDArray float32 [num_beams, 2]
 *      @buffer_metadata    chordMetadata
 * @buffer out_id_buf       Output beam IDs.
 *      @buffer_format      NDArray uint64 [num_beams]
 *      @buffer_metadata    chordMetadata
 *
 * @conf mode       string. Mode to generate beams.
 * @conf num_beams  uint32. Total number of beams being produced. Must equal the number of
 *                          beams the mode produces (the length of `beams`, or num_x * num_y).
 * @conf time_downsampling_fpga   uint64. Number of fpga sequence number ticks between output
 *                          frames.
 * @conf max_upchannelization_factor  int. The largest upchannelization factor of the run; it
 *                          determines the upchannelizers' output offset.
 * @conf upchan_output_alignment  int. Optional. Rounds the output offset up to a multiple of this.
 * @conf beams      List of FRBBeam. For `mode` = "manual". Beams to produce, each given as
 *                          `{id: uint64, x_dir_grid: double, y_dir_grid: double}`, where
 *                          x_dir_grid and y_dir_grid are nx and ny.
 * @conf num_x      uint32. For `mode` = "grid" or "grid_degrees". Number of beams in grid X
 *                          direction (~East/West)
 * @conf num_y      uint32. For `mode` = "grid" or "grid_degrees". Number of beams in grid Y
 *                          direction (~North/South)
 * @conf x_min      double. For `mode` = "grid" or "grid_degrees". Minimum value of nx
 *                          ("grid", dimensionless) or theta_x ("grid_degrees", degrees)
 * @conf x_max      double. For `mode` = "grid" or "grid_degrees". Maximum value of nx
 *                          ("grid", dimensionless) or theta_x ("grid_degrees", degrees)
 * @conf y_min      double. For `mode` = "grid" or "grid_degrees". Minimum value of ny
 *                          ("grid", dimensionless) or theta_y ("grid_degrees", degrees)
 * @conf y_max      double. For `mode` = "grid" or "grid_degrees". Maximum value of ny
 *                          ("grid", dimensionless) or theta_y ("grid_degrees", degrees)
 *
 */
class setFRBBeams : public Stage {
public:
    setFRBBeams(Config& config, const std::string& unique_name, bufferContainer& buffer_container);
    ~setFRBBeams();
    void main_thread() override;

    void send_beams(connectionInstance& conn) const;

protected:
    std::vector<FRBBeam> build_grid_beams() const;
    std::vector<FRBBeam> build_grid_deg_beams() const;
    std::vector<FRBBeam> build_chime_beams() const;
    std::vector<FRBBeam> build_seth_beams() const;

private:
    Buffer* metadata_source;
    Buffer* out_pos_buf;
    Buffer* out_id_buf;
    const std::string mode;
    const uint32_t num_beams;
    const uint64_t time_downsampling_fpga;
    // The FRB1 output begins this many FPGA samples after the voltages
    const uint64_t output_offset;
    const std::vector<FRBBeam> beam_table;
    const uint32_t num_x;
    const uint32_t num_y;
    const double x_min;
    const double x_max;
    const double y_min;
    const double y_max;
    const double r_max;
    const double angle_step;
    const uint32_t roundrobin_n_nodes;
    std::vector<FRBBeam> beams;
    // permute index i to round-robin beams between roundrobin_n_nodes
    // roundrobin_index(i) gives you the index where you should place
    // the output in grid_beams[].
    uint32_t roundrobin_index(uint32_t i) const;
};

REGISTER_KOTEKAN_STAGE(setFRBBeams);

setFRBBeams::setFRBBeams(Config& config, const std::string& unique_name,
                         bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&setFRBBeams::main_thread, this)),
    mode(config.get<std::string>(unique_name, "mode")),
    num_beams(config.get<uint32_t>(unique_name, "num_beams")),
    time_downsampling_fpga(config.get<uint64_t>(unique_name, "time_downsampling_fpga")),
    output_offset(upchan_output_offset(config, unique_name)),
    beam_table(config.get_default<std::vector<FRBBeam>>(unique_name, "beams", {})),
    num_x(config.get_default<uint32_t>(unique_name, "num_x", 0)),
    num_y(config.get_default<uint32_t>(unique_name, "num_y", 0)),
    x_min(config.get_default<double>(unique_name, "x_min", 0.0)),
    x_max(config.get_default<double>(unique_name, "x_max", 0.0)),
    y_min(config.get_default<double>(unique_name, "y_min", 0.0)),
    y_max(config.get_default<double>(unique_name, "y_max", 0.0)),
    // seth's placement algorithm: will need (~10) spline terms also - don't currently have code for
    // this
    r_max(config.get_default<double>(unique_name, "r_max", 0.0)),
    angle_step(config.get_default<double>(unique_name, "angle_step", 0.0)),
    // turn on round-robin mode and specify how many pirate nodes we expect
    roundrobin_n_nodes(config.get_default<uint32_t>(unique_name, "roundrobin_n_nodes", 0)) {

    if (time_downsampling_fpga == 0)
        FATAL_ERROR("time_downsampling_fpga must be positive");

    // Get Buffer
    metadata_source = get_buffer("metadata_source");
    metadata_source->register_consumer(unique_name);
    out_pos_buf = get_buffer("out_pos_buf");
    out_pos_buf->register_producer(unique_name);
    out_id_buf = get_buffer("out_id_buf");
    out_id_buf->register_producer(unique_name);

    // Check mode & assign num_beams
    if (mode == "manual") {
        if (beam_table.size() == 0)
            FATAL_ERROR("manual mode, but `beams` is empty");
        beams = beam_table;
    } else if (mode == "grid") {
        if (num_x == 0 || num_y == 0)
            FATAL_ERROR("grid mode, but num_x ({:d}) or num_y ({:d}) is 0", num_x, num_y);
        beams = build_grid_beams();
    } else if (mode == "grid_degrees") {
        if (num_x == 0 || num_y == 0)
            FATAL_ERROR("grid_degrees mode, but num_x ({:d}) or num_y ({:d}) is 0", num_x, num_y);
        beams = build_grid_deg_beams();
    } else if (mode == "seth") {
        beams = build_seth_beams();
    } else {
        FATAL_ERROR("Unknown mode: {:s}", mode);
    }

    if (beams.size() != num_beams)
        FATAL_ERROR("num_beams {:d} != number of constructed beams {:d}", num_beams, beams.size());

    using namespace std::placeholders;
    restServer& rest_server = restServer::instance();
    rest_server.register_get_callback(unique_name + "/beams",
                                      std::bind(&setFRBBeams::send_beams, this, _1));

    out_pos_buf->require_frame_desc(kotekan::NDArray<float, 2>::describe(
        "frb2_beam_positions", {static_cast<ptrdiff_t>(num_beams), 2}, {"R", "X/Y"}, {1, 1}));
    out_id_buf->require_frame_desc(kotekan::NDArray<uint64_t, 1>::describe(
        "frb2_beam_ids", {static_cast<ptrdiff_t>(num_beams)}, {"R"}, {1}));
}

setFRBBeams::~setFRBBeams() {
    restServer& rest_server = restServer::instance();
    rest_server.remove_get_callback(unique_name + "/beams");
}

uint32_t setFRBBeams::roundrobin_index(uint32_t i) const {
    if (roundrobin_n_nodes == 0)
        return i;
    // We want to put the beams that are going to be sent to one node
    // to be adjacent in the array; imagine reshaping the array into
    // N_per_node by N_nodes and then filling it in a transposed order.

    // 0 3 6   <- node 0
    // 1 4 7   <- node 1
    // 2 5
    // <---> n_per_node

    // round up
    const uint32_t n_per_node = (num_beams + roundrobin_n_nodes - 1) / roundrobin_n_nodes;
    const uint32_t i_node = i % roundrobin_n_nodes;
    const uint32_t i_within_node = i / roundrobin_n_nodes;
    return n_per_node * i_node + i_within_node;
}

void setFRBBeams::send_beams(connectionInstance& conn) const {
    nlohmann::json reply = {};
    reply.emplace("beams", beams);
    conn.send_json_reply(reply);
}

/**
 * @brief Compute a grid of beams, uniform in nx & ny
 **/
std::vector<FRBBeam> setFRBBeams::build_grid_beams() const {

    std::vector<FRBBeam> grid_beams(num_x * num_y);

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

/**
 * @brief Compute a grid of beams, uniform in theta_x & theta_y
 **/
std::vector<FRBBeam> setFRBBeams::build_grid_deg_beams() const {

    std::vector<FRBBeam> grid_beams(num_x * num_y);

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

std::vector<FRBBeam> setFRBBeams::build_chime_beams() const {
    FATAL_ERROR("chime beams not implemented.");
}

std::vector<FRBBeam> setFRBBeams::build_seth_beams() const {
    // This is just a placeholder for Seth's algorithm - don't
    // currently have the details about the spline used to place the
    // beams radially
    std::vector<FRBBeam> grid_beams(num_beams);
    for (uint32_t b = 0; b < num_beams; b++) {
        // hack - sqrt placement rather than Seth's spline-based approach
        float radius = sqrt((float)b / (float)(num_beams - 1)) * r_max * deg2rad;
        float angle = b * angle_step * deg2rad;
        float x = radius * cos(angle);
        float y = radius * sin(angle);
        uint32_t rr_b = roundrobin_index(b);
        grid_beams.at(rr_b) = {.id = b, .x_dir_grid = sin(x), .y_dir_grid = sin(y)};
    }
    return grid_beams;
}

void setFRBBeams::main_thread() {

    frameID metadata_source_frame_id(metadata_source);
    frameID pos_frame_id(out_pos_buf);
    frameID id_frame_id(out_id_buf);

    if (stop_thread)
        return;

    // Grab the input buffer we're using for a clock.
    INFO("waiting for metadata frame...");
    uint8_t* metadata_source_frame =
        (uint8_t*)metadata_source->wait_for_full_frame(unique_name, metadata_source_frame_id);
    if (metadata_source_frame == nullptr)
        return;
    INFO("Got metadata frame");

    // Grab the metadata and ensure it has the fields we need.
    const std::shared_ptr<const chordMetadata> metadata_source_meta =
        get_chord_metadata(metadata_source, metadata_source_frame_id);
    if (!metadata_source_meta->has_fpga_seq_num())
        FATAL_ERROR("metadata_source {:s} has no fpga_seq_num, needed for setting clock.",
                    metadata_source->buffer_name);
    // `output_offset` counts FPGA samples; see `upchan_output_offset`
    if (!metadata_source_meta->has_time_downsampling_fpga()
        || metadata_source_meta->get_time_downsampling_fpga() != 1)
        FATAL_ERROR("metadata_source {:s} must hold voltages with time_downsampling_fpga 1, where "
                    "the FRB1 output offset is defined",
                    metadata_source->buffer_name);

    // Grab the seq num
    const uint64_t input_seq = metadata_source_meta->get_fpga_seq_num();

    // All we need, release the frame.
    metadata_source->mark_frame_empty(unique_name, metadata_source_frame_id++);
    // And unregister from the buffer entirely (otherwise would have to mark all frame as they come
    // in)
    metadata_source->unregister_consumer(unique_name);
    INFO("Parsed metadata");

    // Start this stream where the FRB1 output begins, without rounding to our own cadence:
    // cudaFRBBeamReformer locates weights matrix `k` at `k * time_downsampling_fpga` FPGA samples
    // after the logical beginning of its input ring buffer, the FRB1 output, so both streams have
    // to share an origin. (Same reasoning as setBBBeams.)
    uint64_t num_frames = 0;                         // Total number of frame output
    const uint64_t seq0 = input_seq + output_offset; // seq number of 1st output frame

    while (!stop_thread) {
        INFO("Waiting for empty beam-position frame...");
        float* beam_pos = (float*)out_pos_buf->wait_for_empty_frame(unique_name, pos_frame_id);
        if (beam_pos == nullptr)
            break;
        INFO("Waiting for empty beam-id frame...");
        uint64_t* beam_id = (uint64_t*)out_id_buf->wait_for_empty_frame(unique_name, id_frame_id);
        if (beam_id == nullptr)
            break;

        // Compute the seq_num for this output frame
        const uint64_t seq_num = seq0 + num_frames * time_downsampling_fpga;

        DEBUG("Writing {:d} beams to {:s} and {:s} for fpga_seq_num {:d}", beams.size(),
              out_pos_buf->buffer_name, out_id_buf->buffer_name, seq_num);

        for (size_t b = 0; b < beams.size(); b++) {
            beam_id[b] = beams.at(b).id;
            beam_pos[2 * b + 0] = beams.at(b).x_dir_grid;
            beam_pos[2 * b + 1] = beams.at(b).y_dir_grid;
        }

        out_pos_buf->allocate_new_metadata_object(pos_frame_id);
        const std::shared_ptr<chordMetadata> pos_meta =
            get_chord_metadata(out_pos_buf, pos_frame_id);

        pos_meta->set_from_frame_desc(out_pos_buf->get_frame_desc<kotekan::GenericNDArray>());
        pos_meta->set_fpga_seq_num(seq_num);
        pos_meta->set_time_downsampling_fpga(time_downsampling_fpga);

        pos_meta->check_frame_desc(out_pos_buf->get_frame_desc<kotekan::GenericNDArray>());

        out_id_buf->allocate_new_metadata_object(id_frame_id);
        const std::shared_ptr<chordMetadata> id_meta = get_chord_metadata(out_id_buf, id_frame_id);

        id_meta->set_from_frame_desc(out_id_buf->get_frame_desc<kotekan::GenericNDArray>());
        id_meta->set_fpga_seq_num(seq_num);
        id_meta->set_time_downsampling_fpga(time_downsampling_fpga);

        id_meta->check_frame_desc(out_id_buf->get_frame_desc<kotekan::GenericNDArray>());

        // Increment frames so next loop gets a new seq_num
        num_frames++;

        INFO("Set beam_pos frame {:d} and beam_id frame {:d}", pos_frame_id, id_frame_id);
        out_pos_buf->mark_frame_full(unique_name, pos_frame_id++);
        out_id_buf->mark_frame_full(unique_name, id_frame_id++);
    }
    INFO("Exiting setFrbBeams loop");
}
