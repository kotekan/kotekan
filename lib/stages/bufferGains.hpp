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
#include "configUpdater.hpp"     // for configUpdater
#include "prometheusMetrics.hpp" // for Counter

#include "json.hpp" // for json

#include <atomic>   // for atomic
#include <complex>  // for complex
#include <map>      // for map
#include <memory>   // for shared_ptr, unique_ptr
#include <mutex>    // for mutex
#include <stddef.h> // for size_t
#include <stdint.h> // for int64_t
#include <string>   // for string
#include <time.h>   // for timespec
#include <vector>   // for vector

// Not included here: its visUtil.hpp would clash with N2Accumulate.hpp, which includes this file.
template<class T>
class updateQueue;

/**
 * @class bufferGains
 * @brief Turn posted per-input complex gains into a stream of gains frames.
 *
 * Subscribes to an updatable config block, fed by the calibration service through choco. An
 * update carries the gains of every input at a list of frequencies; this stage keeps the ones
 * for its own frequencies. Unlike loadFeedGains, which reads the gains from files named in the
 * update, this stage takes them inline.
 *
 * As bufferBadInputs does for the bad feed mask, the stage writes one frame per
 * @c gains_lifetime_in_samples FPGA samples, starting at the FPGA sequence number of the first
 * frame of @c metadata_source, so that consumer frame `k` reads gains frame `k`. A consumer with
 * another cadence needs its own instance. Each frame holds the gains of the newest update whose
 * start time is at or before the frame's start (through the telescope; by the wall clock
 * without GPS time), or @c default_gains before any. The frame metadata carry the update's
 * `update_id`, `"default"` for @c default_gains.
 *
 * Frames are produced whenever the output buffer has room, so the stage runs ahead of its
 * consumers by the buffer depth. An update whose start time precedes a frame already produced
 * is late: it is counted, logged and applied from the next frame produced. An update without a
 * start time, or with one at or before FPGA sample 0, applies from the next frame produced.
 *
 * An update is a JSON object with these keys (every key of the config block must be present in
 * every POST; keys this stage does not read, such as `weight`, are accepted and ignored):
 * - `update_id`: Non-empty string of at most @c gains_update_id_length bytes. It identifies the
 *   gains in the frames, in log messages and in gains records (see gainsRecord).
 * - `start_time`: Unix seconds, posted as a float. See above.
 * - `freq_id`: One non-negative integer per row of `gain`. Include every local frequency once,
 *   in any order. Extra frequencies are allowed.
 * - `gain`: Object `{"shape": [num_freq, num_elements], "dtype": "complex64",
 *   "encoding": "base64", "data": String}`: the gains, row-major, as base64 of the
 *   little-endian complex64 array. Elements are in the frame's [P][D] order, the order of the
 *   telescope's dish_inputs table. Every value must be finite; bad inputs belong in the bad
 *   feed mask. An empty object `{}` means @c default_gains.
 *
 * A POST is validated before any subscriber of the endpoint applies it (see configUpdater), so
 * the instances of all NUMA halves accept it or none does, and a rejected one does not reach the
 * config. It is rejected with HTTP 503 until this stage knows its frequencies, and with HTTP 400
 * if it is malformed, lacks a local frequency, or starts before the newest queued update. The
 * initial block of the config arrives through the same path at startup; a bad one stops kotekan.
 *
 * The frequency ids of this stage are the `coarse_freq` of the first frame of
 * @c metadata_source, or of each of its buffers in turn if it is a list, as for CHIME's
 * per-frequency voltage buffers; the frames of @c out_buf carry them as `coarse_freq`.
 *
 * @par Buffers
 * @buffer metadata_source  Any buffer with chordMetadata, or a list of them whose first frames
 *     start at the same FPGA sequence number; only the first frame of each is read.
 *     @buffer_metadata chordMetadata
 * @buffer out_buf  The gains, one frame per lifetime, elements in [P][D] order.
 *     @buffer_format NDArray float32 [1, num_local_freq, num_polarizations, num_dishes, 2]
 *     @buffer_metadata chordMetadata (quantity "gain", fpga_seq_num, time_downsampling_fpga,
 *                      coarse_freq, update_id)
 *
 * @conf num_local_freq      Int. Number of frequency ids of this stage.
 * @conf num_polarizations   Int.
 * @conf num_dishes          Int.
 * @conf gains_lifetime_in_samples  Int. Number of FPGA samples one gains frame is valid for.
 * @conf default_gains       Array of two Floats, default [1, 0]. The (real, imag) gain of every
 *                           input before the first update applies.
 * @conf num_kept_updates    Int. Default 5. Number of updates kept in the queue.
 * @conf updatable_config/gains  String. Path of the updatable config block.
 *
 * @par Metrics
 * @metric kotekan_buffergains_update_count  Updates that took effect.
 * @metric kotekan_buffergains_late_update_count  Updates applied after their start time.
 * @metric kotekan_buffergains_invalid_update_count  POSTed updates rejected with HTTP 400.
 *
 * @author James Mertens
 */
class bufferGains : public kotekan::Stage {
public:
    bufferGains(kotekan::Config& config, const std::string& unique_name,
                kotekan::bufferContainer& buffer_container);
    ~bufferGains() override;

    void main_thread() override;

    /// Checks a POSTed update; see the class comment.
    kotekan::configUpdater::validation validate_gains(const nlohmann::json& json);
    /// Queues an update; see the class comment.
    bool receive_gains(nlohmann::json& json);

private:
    /// A parsed update.
    struct gainUpdate {
        std::string update_id;
        /// The row of `gain` of each frequency id
        std::map<int, size_t> row;
        /// [row.size()][num_elements], row-major; empty for default_gains.
        std::vector<std::complex<float>> gain;
        /// False if posted without a start time, or with one at or before FPGA sample 0
        bool has_start_time = false;
    };

    /// Parse an update and its start time; throws std::invalid_argument or
    /// std::runtime_error on a malformed one.
    gainUpdate parse_update(const nlohmann::json& json, timespec& start_ts) const;
    /// The first local frequency the update has no gains for, or -1.
    int missing_frequency(const gainUpdate& update) const;

    Buffer* out_buf;
    std::vector<Buffer*> metadata_sources;
    int num_local_freq;
    int num_polarizations;
    int num_dishes;
    size_t num_elements;
    int64_t gains_lifetime_in_samples;
    std::complex<float> default_gain;

    /// Apply updates by FPGA time; false without GPS time.
    bool use_fpga_time;

    /// Posted updates, keyed by their start time.
    std::unique_ptr<updateQueue<gainUpdate>> updates;

    /// The frequency ids of this stage; empty until main_thread() reads them from
    /// metadata_sources.
    std::vector<int> coarse_freq;
    /// Guards coarse_freq.
    mutable std::mutex mtx;

    /// The time, in ns, at which the last produced frame looked up its update; an update
    /// without a start time is queued just after it.
    std::atomic<int64_t> last_ref_time_ns = 0;

    kotekan::prometheus::Counter& updates_counter;
    kotekan::prometheus::Counter& late_updates_counter;
    kotekan::prometheus::Counter& invalid_updates_counter;
};

/// The frame layout of a gains buffer, as bufferGains writes it: float32 "gain"
/// [Tg=1][F][P][D][C], each frame valid for @p lifetime FPGA samples.
std::shared_ptr<const kotekan::FrameDesc> gains_frame_desc(int64_t lifetime, int num_freq,
                                                           int num_polarizations, int num_dishes);

/// The longest `update_id`, in bytes, that bufferGains accepts and a gains record holds
constexpr int gains_update_id_length = 64;

/// The frame layout of a gains record: uint8 "gains_update_id" [gains_update_id_length], the
/// `update_id` padded with NUL bytes.
std::shared_ptr<const kotekan::FrameDesc> gains_update_id_frame_desc();

/**
 * @class gainsReader
 * @brief Reads a bufferGains output stream in step with the consumer's own frames.
 */
class gainsReader {
public:
    /// Registers @p consumer (the stage's unique name) as a consumer of @p buf.
    gainsReader(Buffer* buf, const std::string& consumer);

    /**
     * @brief Read the next gains frame, which must start at FPGA sample @p seq.
     *
     * @param coarse_freq  The caller's frequencies, in its order; a frame with others is fatal.
     * @param seq          The first FPGA sample of the caller's frame; a frame starting at
     *                     another is fatal.
     * @param gains        [F][P][D] complex, sized by the caller to the frame.
     * @return False at shutdown.
     */
    bool read(const std::vector<int>& coarse_freq, int64_t seq,
              std::vector<std::complex<float>>& gains);

    /// The `update_id` of the frame read last; empty if the frame had none, as for frames read
    /// from files.
    const std::string& update_id() const {
        return id;
    }

    /// The frame read last.
    int frame_id() const {
        return last_frame_id;
    }

private:
    Buffer* buf;
    std::string consumer;
    int next_frame_id = 0;
    int last_frame_id = -1;
    std::string id;
};

class chordMetadata;

/**
 * @class gainsRecord
 * @brief Record which gains a stage applies from which FPGA sample.
 *
 * A stage that applies gains read with gainsReader writes, like setBBBeams' pointing record, a
 * frame with the `update_id` in force for its first output frame and for each output frame from
 * which another `update_id` applies. The record frame has that output frame's `fpga_seq_num` and
 * frequency metadata. With a period, the record in force is also repeated every that many output
 * frames. If the buffer has no empty frame, the record waits for one, so that the stage is not
 * delayed; a record that still waits when the gains change again is not written, and a warning
 * names it.
 */
class gainsRecord {
public:
    /// Registers @p producer (the stage's unique name) as the producer of @p buf, whose frames
    /// have gains_update_id_frame_desc().
    gainsRecord(Buffer* buf, const std::string& producer, int64_t period);

    /**
     * @brief Call once for each output frame, in order.
     *
     * @param frame_index The index of the output frame, counting from 0
     * @param update_id   The `update_id` of the gains the output frame uses
     * @param meta        The metadata of the output frame
     * @return false at shutdown
     */
    bool update(int64_t frame_index, const std::string& update_id, const chordMetadata& meta);

private:
    Buffer* buf;
    std::string producer;
    int64_t period;

    // The record in force, the output frame it applies from, and whether it waits to be written.
    // The frequency metadata are empty if the output frame has none.
    std::string update_id;
    int64_t seq_num = 0;
    std::vector<int> coarse_freq, freq_upchan_factor, freq_upchan_index;
    int64_t frame_index = -1;
    bool pending = false;
    int frame_id = 0;
};

#endif // BUFFER_GAINS_HPP
