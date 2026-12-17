/*****************************************
@file
@brief Produce baseband beam positions and ids.
- setBBBeams : public kotekan::Stage
*****************************************/
#ifndef SET_BB_BEAMS_HPP
#define SET_BB_BEAMS_HPP

#include "Config.hpp"          // for Config
#include "Stage.hpp"           // for Stage
#include "beamUtil.hpp"        // for FixedBBBeam, TrackingBBBeam
#include "buffer.hpp"          // for Buffer
#include "bufferContainer.hpp" // for bufferContainer
#include "restServer.hpp"      // for connectionInstance

#include "json.hpp" // for json

#include <cstdint> // for uint32_t, uint64_t
#include <mutex>   // for mutex
#include <string>  // for string
#include <vector>  // for vector

/**
 * @class setBBBeams
 * @brief Produce baseband beam positions and ids.
 *
 * This stage produces the baseband beam positions and IDs used downstream. Beams may be "fixed" or
 * "tracking".  Fixed beams are fixed relative to the telescope, and scan with the Earth's
 * rotation. Tracking beams track a point on the sky, and move relative to the telescope.
 *
 * Fixed beam positions may be set in multiple ways depending on the `fixed_mode` parameter:
 *   - `"manual"`: Read beams from the `fixed_beams` config parameter, which is a list of
 *              FixedBBBeam objects.
 *   - `"grid"`: A rectangular grid of beams on the sky, uniform in vector components nx & ny.
 *              Requires `num_x`, `num_y`, `x_min`, `x_max`, `y_min`, `y_max` parameters. With a
 *              single beam along an axis, that beam sits midway between the minimum and maximum.
 *   - `"grid_degrees"`: As `grid`, but the grid is uniform in angle theta_x and theta_y from
 *              telescope zenith. `x_min`, etc are interpreted as angles in degrees.
 *
 * Tracking beams are set by the `tracking_beams` config parameter, a list of `TrackingBBBeam`
 * objects, each with the RA & DEC of the target location in CIRS. An entry with `az_deg` and
 * `el_deg` in place of `ra_cirs_deg` and `dec_cirs_deg` is a fixed pointing: the azimuth from
 * geodetic North through East and the elevation above the geodetic horizon, in degrees. Such a
 * beam scans with the Earth's rotation as a fixed beam does, and an update can change it into a
 * beam on a target and back. With
 * `updatable_config/tracking_beams`, they come instead from that updatable config block, whose
 * `tracking_beams` entry is the same list: a POST to it re-points the tracking beams from the next
 * output frame. The number of tracking beams is that of the initial block and does not change.
 * An update with another number, a missing field, both kinds of position in one entry, or a
 * position that is not finite or has |Dec| > 90 or an elevation outside (0, 90] is rejected, which
 * stops kotekan, as it does for every updatable config block. `out_pointing_buf` records which beam
 * pointed where from which FPGA sample.
 *
 * A tracking beam is on if it has `active: true` (the default) and its target is above the
 * horizon of the GRID frame. A beam that is off has the position (NaN, NaN). calcBBPhase turns
 * that into zero phases, so the beam's voltage is zero.
 *
 * The output beam position buffer contains the nx and ny components of each beam pointing
 * vector in the GRID frame (ie. direction cosines relative to the telescope). Tracking beams will
 * have time dependent beam positions. The position of a tracking beam is that at the centre of
 * the frame.
 *
 * Beam IDs are u64 values used to identify beams in post.
 *
 * This stage runs continuously, emitting one frame every `time_downsampling_fpga` FPGA samples,
 * so that tracking beams can be time-dependent. The positions are consumed by calcBBPhase, which
 * turns them into a phase matrix at the same cadence.
 *
 * @par Buffers
 * @buffer metadata_source     Any time-dependent buffer with an `fpga_seq_num`. Used to synchronize
 *                          output buffers. Only first frame is read. `host_voltage_buffer`
 *                          recommended. Its `coarse_freq`, if set, is copied to the output
 *                          frames; calcBBPhase uses it if it has no `frequency_channels`.
 *      @buffer_format      Any
 *      @buffer_metadata    chordMetadata
 * @buffer out_pos_buf      Output beam positions in the GRID frame.
 *      @buffer_format      NDArray float32 [num_beams, 2]
 *      @buffer_metadata    chordMetadata
 * @buffer out_id_buf       Output beam IDs.
 *      @buffer_format      NDArray uint64 [num_beams]
 *      @buffer_metadata    chordMetadata
 * @buffer out_pointing_buf Optional. The record of which beam pointed where, and when. A
 *                          frame is written for the first output frame, and for each output
 *                          frame from which a pointing changes or a beam goes on or off. It has
 *                          the `fpga_seq_num` of that output frame. With
 *                          `pointing_record_period`, the record in force is also repeated.
 *                          Each beam has three values. The first two are the CIRS RA and Dec of
 *                          a tracking beam in degrees, also while the beam is off, or the
 *                          azimuth and elevation of a tracking beam with a fixed pointing. They
 *                          are NaN for a fixed beam. The third is 0 if the beam is off, 1 if it
 *                          is on, and 2 if it is on with a fixed pointing; the record of a
 *                          beam that is off does not say which kind its two values are. If
 *                          the buffer has no empty frame, the record waits for one and the
 *                          positions are not delayed. A record that still waits when the
 *                          pointings change again is not written; a warning names it.
 *      @buffer_format      NDArray float32 [num_beams, 3]
 *      @buffer_metadata    chordMetadata
 *
 * @conf fixed_mode         string. Mode to generate fixed beams.
 * @conf num_beams          uint32. Total number of beams to produce (fixed + tracking). Must be
 *                          consistent with fixed + tracking.
 * @conf time_downsampling_fpga   uint64. Number of fpga sequence number ticks between output
 *                          frames.
 * @conf fixed_beams        List of FixedBBBeam.  For `fixed_mode` = "manual". Beams to produce.
 * @conf num_x              uint32. For `fixed_mode` = "grid" or "grid_degrees". Number of beams in
 *                          grid X direction (~East/West)
 * @conf num_y              uint32. For `fixed_mode` = "grid" or "grid_degrees". Number of beams in
 *                          grid Y direction (~North/South)
 * @conf x_min              double. For `fixed_mode` = "grid" or "grid_degrees". Minimum value of nx
 *                          ("grid", dimensionless) or theta_x ("grid_degrees", degrees)
 * @conf x_max              double. For `fixed_mode` = "grid" or "grid_degrees". Maximum value of nx
 *                          ("grid", dimensionless) or theta_x ("grid_degrees", degrees)
 * @conf y_min              double. For `fixed_mode` = "grid" or "grid_degrees". Minimum value of ny
 *                          ("grid", dimensionless) or theta_y ("grid_degrees", degrees)
 * @conf y_max              double. For `fixed_mode` = "grid" or "grid_degrees". Maximum value of ny
 *                          ("grid", dimensionless) or theta_y ("grid_degrees", degrees)
 * @conf tracking_beams     List of TrackingBBBeam.  The tracking beams to produce.
 * @conf updatable_config/tracking_beams  String, optional. Path of an updatable config block
 *                          holding `tracking_beams`, in place of the config parameter.
 * @conf pointing_record_period  uint64, default 0. If not 0, `out_pointing_buf` also gets a
 *                          frame every this many output frames, so that a consumer that
 *                          missed a record gets the pointings again.
 *
 */
class setBBBeams : public kotekan::Stage {
public:
    setBBBeams(kotekan::Config& config, const std::string& unique_name,
               kotekan::bufferContainer& buffer_container);
    ~setBBBeams();
    void main_thread() override;

    void send_beams(kotekan::connectionInstance& conn);

    /// Callback for the updatable config block; see the class comment.
    bool update_tracking_beams(nlohmann::json& json);

protected:
    std::vector<Beams::FixedBBBeam> build_grid_beams() const;
    std::vector<Beams::FixedBBBeam> build_grid_deg_beams() const;

private:
    Buffer* metadata_source;
    Buffer* out_pos_buf;
    Buffer* out_id_buf;
    Buffer* out_pointing_buf; // optional
    const std::string fixed_mode;
    const uint32_t num_beams;
    const uint64_t time_downsampling_fpga;
    const uint64_t pointing_record_period;
    const std::vector<Beams::FixedBBBeam> fixed_beam_table;
    const std::vector<Beams::TrackingBBBeam> tracking_beam_table;
    const uint32_t num_x;
    const uint32_t num_y;
    const double x_min;
    const double x_max;
    const double y_min;
    const double y_max;
    std::vector<Beams::FixedBBBeam> fixed_beams;
    /// Guarded by tracking_mtx, with tracking_version, which counts the updates and is 0 until
    /// the initial block has arrived
    std::vector<Beams::TrackingBBBeam> tracking_beams;
    uint64_t tracking_version = 0;
    std::mutex tracking_mtx;
};

#endif // SET_BB_BEAMS_HPP
