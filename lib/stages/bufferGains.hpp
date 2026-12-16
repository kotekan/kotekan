/**
 * @file
 * @brief Buffer posted per-input complex gains.
 *  - bufferGains : public kotekan::Stage
 */

#ifndef BUFFER_GAINS_HPP
#define BUFFER_GAINS_HPP

#include "Config.hpp"            // for Config
#include "FrameDesc.hpp"         // for FrameDesc
#include "Stage.hpp"             // for Stage
#include "buffer.hpp"            // for Buffer
#include "bufferContainer.hpp"   // for bufferContainer
#include "prometheusMetrics.hpp" // for Counter

#include <complex>  // for complex
#include <cstdint>  // for uint64_t
#include <memory>   // for shared_ptr
#include <stddef.h> // for size_t
#include <string>   // for string
#include <vector>   // for vector

class gainSchedule;

/**
 * @class bufferGains
 * @brief Turn posted per-input complex gains into frames of a gains buffer.
 *
 * Subscribes to an updatable config block, fed by the calibration service through choco. An
 * update carries the gains of every input at a list of frequencies; this stage keeps the ones
 * for its own frequencies and writes them as one frame of @c out_buf, where N2Accumulate and the
 * beamformer weight stages pick them up. Instances on one endpoint decode each update once and
 * require coverage of every local frequency before accepting it. A consumer selects gains by the
 * first FPGA sample of its input frame. Unlike loadFeedGains, which reads the gains from files
 * named in the update, this stage takes them inline.
 *
 * An update is a JSON object with these keys (every key of the config block must be present in
 * every POST; keys this stage does not read, such as `weight`, are accepted
 * and ignored):
 * - `update_id`: String, named in log messages.
 * - `start_time`: Unix seconds. Zero or absent means the next frame. Positive times
 *   require a GPS clock. The first frame starting at or after that time uses the update.
 * - `freq_id`: One non-negative integer per row of `gain`. Include every local frequency
 *   once, in any order. Extra frequencies are allowed. Duplicate IDs are rejected.
 * - `gain`: Object `{"shape": [num_freq, num_elements], "dtype": "complex64",
 *   "encoding": "base64", "data": String}`: the gains, row-major, as base64 of the
 *   little-endian complex64 array. Elements are in the frame's [P][D] order, the order of the
 *   telescope's dish_inputs table. Every value must be finite; bad inputs belong in the bad
 *   feed mask. An empty object `{}` means @c default_gains.
 *
 * The block's initial values arrive through the same path at startup, so a block whose `gain`
 * is `{}` gives @c default_gains until the first POST, and one carrying gains starts from
 * them. A POSTed update that is malformed, has the wrong number of elements, holds a value
 * that is not finite, or lacks one of this stage's frequency ids is logged, counted and
 * ignored, so the previous gains stay in force; a bad initial block stops kotekan.
 *
 * The frequency ids of this stage are the `coarse_freq` of the first frame of
 * @c metadata_source, as for bufferBadInputs; the frames of @c out_buf carry them as
 * `coarse_freq`. POSTs awaiting metadata return HTTP 202. GET the endpoint's /status
 * for their disposition. Until then the initial gains remain usable. The queue is ordered by
 * start time and retains updates until every reader has passed them. A full queue returns
 * 503. Late or conflicting timed updates return 400. /config holds the initial or active
 * block. A restart does not replay future updates.
 *
 * @par Buffers
 * @buffer metadata_source  Any buffer with chordMetadata; only its first frame is read.
 *     @buffer_metadata chordMetadata
 * @buffer out_buf  The gains, one frame per update, elements in [P][D] order.
 *     @buffer_format NDArray float32 [num_local_freq, num_polarizations, num_dishes, 2]
 *     @buffer_metadata chordMetadata (quantity "gain", coarse_freq, fpga_seq_num)
 *
 * @conf num_local_freq      Int. Number of frequency ids of this stage.
 * @conf num_polarizations   Int.
 * @conf num_dishes          Int.
 * @conf default_gains       Array of two Floats, default [1, 0]. The (real, imag) gain of every
 *                           input until gains are posted.
 * @conf gain_queue_size     Int. Limit on outstanding updates per endpoint (default 16).
 *                           Each output ring limits the queue to its depth minus one,
 *                           with a minimum of one change. Multiple readers need two slots.
 * @conf updatable_config/gains  String. Path of the updatable config block.
 *
 * @par Metrics
 * @metric kotekan_buffergains_update_count  Frames produced, i.e. updates applied.
 * @metric kotekan_buffergains_invalid_update_count  Invalid updates rejected by the
 *     shared gains endpoint.
 *
 * @author James Mertens
 */
class bufferGains : public kotekan::Stage {
public:
    bufferGains(kotekan::Config& config, const std::string& unique_name,
                kotekan::bufferContainer& buffer_container);

    void main_thread() override;

private:
    std::shared_ptr<gainSchedule> schedule;
    Buffer* out_buf;
    Buffer* metadata_source;
    int num_local_freq;
    int num_polarizations;
    int num_dishes;
    size_t num_elements;
    std::complex<float> default_gain;

    kotekan::prometheus::Counter& updates_counter;
    kotekan::prometheus::Counter& invalid_updates_counter;
};

/// The frame layout of a gains buffer, as bufferGains writes it: float32 "gain" [F][P][D][C].
std::shared_ptr<const kotekan::FrameDesc> gains_frame_desc(int num_freq, int num_polarizations,
                                                           int num_dishes);

/**
 * @class gainsReader
 * @brief Select gains for the consumer's FPGA frame.
 *
 * A live reader waits only for revisions due at this frame. Replay buffers without a
 * schedule retain the original polling behaviour.
 */
class gainsReader {
public:
    /// Registers @p consumer (the stage's unique name) as a consumer of @p buf.
    gainsReader(Buffer* buf, const std::string& consumer);

    /**
     * @brief Take all gains due at @p seq and retain the last in @p gains.
     *
     * @param coarse_freq  The caller's frequencies, in its order; a frame with others is fatal.
     * @param gains        [F][P][D] complex, sized by the caller to the frame.
     * @param seq          First FPGA sample of the consumer frame.
     * @return The number of frames taken, or -1 at shutdown.
     */
    int update(const std::vector<int>& coarse_freq, std::vector<std::complex<float>>& gains,
               uint64_t seq);

    /// The frame the current gains came from; valid once update() has taken one.
    int frame_id() const {
        return last_frame_id;
    }

private:
    std::shared_ptr<gainSchedule> schedule;
    uint64_t consumed = 0;
    Buffer* buf;
    std::string consumer;
    int next_frame_id = 0;
    int last_frame_id = -1;
};

#endif // BUFFER_GAINS_HPP
