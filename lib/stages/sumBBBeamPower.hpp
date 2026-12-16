/*****************************************
@file
@brief Sum the baseband beam polarization products in time, one output frame per beam.
- sumBBBeamPower : public kotekan::Stage
*****************************************/
#ifndef SUM_BB_BEAM_POWER_HPP
#define SUM_BB_BEAM_POWER_HPP

#include "Config.hpp"          // for Config
#include "NDArray.hpp"         // for GenericNDArray
#include "Stage.hpp"           // for Stage
#include "buffer.hpp"          // for Buffer
#include "bufferContainer.hpp" // for bufferContainer
#include "chordMetadata.hpp"   // for chordMetadata
#include "visUtil.hpp"         // for frameID

#include "json.hpp" // for json

#include <cstddef> // for ptrdiff_t
#include <cstdint> // for int16_t, int32_t, int64_t, uint64_t
#include <memory>  // for shared_ptr
#include <mutex>   // for mutex
#include <string>  // for string
#include <vector>  // for vector

/**
 * @class sumBBBeamPower
 * @brief Sum the baseband beam polarization products in time, one output frame per beam.
 *
 * The input is the output of cudaBasebandBeamPower: for each time bin, beam and frequency the
 * four products, each the mean over the bin's valid samples. Input frames must have the same
 * ordered coarse frequencies and time sampling, and may skip whole frames.
 *
 * Each beam has its own output: whether it is written, how many input time bins one output time
 * sample sums (`num_times_per_output`), and a truncation. The settings come from
 * `beam_outputs`, or from the updatable config block named by `updatable_config/beam_outputs`,
 * whose `beam_outputs` entry is the same list. The stage checks for updates at each input
 * frame. Each beam changes at the next output sample boundary common to the old and new
 * cadences. When switching a beam on or off, only the enabled cadence matters. A later update
 * replaces a pending change. Invalid updates stop kotekan.
 *
 * An output frame holds one beam. It has as many time samples as an input frame, so a beam with
 * `num_times_per_output` k sends one frame per k input frames, when the last of them arrives.
 * The k input frames are those whose frame number, `fpga_seq_num` over the length of a frame,
 * has the same quotient by k, so every stage on the array cuts the time at the same samples.
 * Its metadata is that of the first input frame added to it, with `fpga_seq_num` of its first
 * time sample, even if the beam was switched on after it, `time_downsampling_fpga` the FPGA
 * samples per output time sample, and `beam_id` the beam's index in the input. A beam
 * switched off keeps its frame until the frame's k input frames end, and continues it if
 * switched on again at the same cadence. A cadence change ends the frame, so two frames can
 * have the same `beam_id` and `fpga_seq_num`, with different `time_downsampling_fpga`.
 * A truncation change keeps the frame and applies to subsequent samples. The scaling of
 * the time axis in the array description is that of the input, whatever k is.
 *
 * A value is the sum of the k input bins. Empty bins marked (-1, -1, 0, 0) and missing frames
 * are left out. The sum of the n remaining bins, including valid zeros, is scaled by k / n.
 * A value with no contributing bin is (-1, -1, 0, 0), as in the input.
 *
 * With `truncation` f > 0 each value is rounded to a multiple of a power of two with an error
 * of at most f times its noise. The noise of |J_X|^2 and |J_Y|^2 is the value over sqrt(N),
 * where N is the number of voltage samples summed, and that of the two cross terms is
 * sqrt(|J_X|^2 |J_Y|^2 / (2 N)).
 *
 * @par Buffers
 * @buffer in_buf   The polarization products of every beam.
 *     @buffer_format   NDArray int16 [Tbp, B, F, 4]
 *     @buffer_metadata chordMetadata
 * @buffer out_buf  The summed polarization products of one beam.
 *     @buffer_format   NDArray int32 [Tbp, F, 4]
 *     @buffer_metadata chordMetadata
 *
 * @conf beam_outputs  List with one entry per beam, in the order of the input: `write` (bool),
 *                     `num_times_per_output` (int, 1 to 32768, allowing for rounding in int32)
 *                     and `truncation` (float >= 0, default 0: all bits kept).
 * @conf updatable_config/beam_outputs  String, optional. Path of an updatable config block
 *                     holding `beam_outputs`, in place of the config parameter.
 */
class sumBBBeamPower : public kotekan::Stage {
public:
    sumBBBeamPower(kotekan::Config& config, const std::string& unique_name,
                   kotekan::bufferContainer& buffer_container);
    void main_thread() override;

    /// Callback for the updatable config block; see the class comment.
    bool update_beam_outputs(nlohmann::json& json);

    /// The settings of one beam's output
    struct BeamOutput {
        bool write = false;
        int64_t num_times_per_output = 1;
        float truncation = 0;
        bool operator==(const BeamOutput& other) const {
            return write == other.write && num_times_per_output == other.num_times_per_output
                   && truncation == other.truncation;
        }
    };

private:
    // One beam's output frame in the making
    struct BeamSum {
        BeamOutput output;
        BeamOutput requested;
        // First input bin on the new cadence, counted from the start of frame zero
        uint64_t change_bin = 0;
        // False until the first input frame of an output frame is added
        bool started = false;
        // The frame's num_times_per_output, which outlasts a switch-off
        int64_t frame_k = 1;
        // The number of the output frame: the input frame number over frame_k
        int64_t output_frame = 0;
        // FPGA sample of its first time sample
        int64_t fpga_seq_num = 0;
        // Metadata of the first input frame added
        std::shared_ptr<chordMetadata> meta;
        // Sums [Tbp][F][4] and the number of input bins in them [Tbp][F]
        std::vector<int64_t> sum;
        std::vector<int32_t> count;
        std::vector<float> truncation;
    };

    void schedule_outputs(uint64_t first_bin, bool initial);
    void add_bins(BeamSum& beam, int b, const int16_t* in, std::ptrdiff_t begin, std::ptrdiff_t end,
                  int64_t frame_number, const std::shared_ptr<chordMetadata>& meta);
    /// Write the output frame of `beam`; false if the buffer is shutting down
    bool send_frame(BeamSum& beam, int b);

    Buffer* const in_buf;
    Buffer* const out_buf;
    std::shared_ptr<const kotekan::GenericNDArray> in_desc;
    std::shared_ptr<const kotekan::GenericNDArray> out_desc;
    std::ptrdiff_t num_times = 0;
    std::ptrdiff_t num_beams = 0;
    std::ptrdiff_t num_freq = 0;
    // FPGA samples per input time bin
    int64_t in_time_downsampling = 0;

    // Latest update, cleared when the stage takes it
    std::mutex outputs_mtx;
    std::vector<BeamOutput> outputs;

    std::vector<BeamSum> beams;
    frameID out_id;
};

#endif // SUM_BB_BEAM_POWER_HPP
