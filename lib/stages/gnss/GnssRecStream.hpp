#ifndef GNSS_REC_STREAM_STAGE_HPP
#define GNSS_REC_STREAM_STAGE_HPP

#include "Config.hpp"
#include "Stage.hpp"
#include "buffer.hpp"
#include "bufferContainer.hpp"
#include "gnssRecPack.hpp"
#include "gnssRecStream.hpp"
#include "metadata.hpp"
#include "prometheusMetrics.hpp"

#include "json.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

/**
 * @class GnssRecStream
 * @brief Sends every record's prompt correlations off the node: one packed frame
 *        (gnssRecStream.hpp) per GPU frame of a half, read from the tiles and control arrays the
 *        record assembler reads.
 *
 * The two input buffers feed the tracker, and through cudaOutputData they can hold up the GPU, so
 * this stage never keeps a frame of them for long. The stage's thread is their consumer and does
 * nothing else: it hands a frame to a second thread, the packer, waits for it at most
 * @c max_hold_ms, and releases the frame whatever became of the packing. A frame that was released
 * first is not sent. It releases a frame unread when the packer is still busy with an older one or
 * more than two input frames are full. An exception in the packer is counted, and
 * @c MAX_ERRORS of them in a row turn the stream off. Nothing is fatal once the node runs.
 *
 * The packer never waits for an output frame: with none empty it drops the frame. So the receiver
 * can be away, slow or stuck. Every dropped frame is counted, by cause, in the header of the next
 * frame sent and in the metric.
 *
 * @par buffers
 * @buffer tiles_buf the half's tiles, with chordMetadata.
 * @buffer ctl_buf   the half's control array.
 * @buffer out_buf   record stream frames, for GnssRecStreamSend. It needs a metadata pool, and
 *                   frames of Packer::max_frame_bytes to hold every slot; rows that do not fit are
 *                   left out.
 *
 * @conf records      String. The half's GnssGpuRecordAssemble, a host whose rows name their band
 *                    (gnss_row, band_freq_ids): the chains are its rows.
 * @conf gpu          Int. The half, for the header.
 * @conf max_hold_ms  Double, default 40. The longest wait for the packing of one frame.
 * @conf updatable_config/gnss_rec_stream  String. The updatable block with the switch:
 *                    @c enabled (bool) and @c leave_out (list of chain names that are not sent).
 * While it is off the stage only releases its input.
 *
 * @par Metrics
 * @metric kotekan_gnss_rec_stream_frames_total  GPU frames by what became of them (label result:
 *         packed, off, late, full, mismatch, error).
 * @metric kotekan_gnss_rec_stream_pack_seconds  How long the last packed frame took.
 */
class GnssRecStream : public kotekan::Stage {
public:
    /// Input frames that may be full when the stage takes one, itself included. cudaOutputData
    /// takes a frame before the GPU starts on it, so some of the empty ones are already spoken for.
    static constexpr int MAX_FULL = 2;
    /// Failed frames in a row that turn the stream off.
    static constexpr int MAX_ERRORS = 10;

    GnssRecStream(kotekan::Config& config, const std::string& unique_name,
                  kotekan::bufferContainer& buffer_container);
    ~GnssRecStream() override;
    void main_thread() override;

protected:
    /// Packs one frame. Virtual for the test, which makes it slow or makes it throw.
    virtual std::string pack(const uint8_t* ctl, const int32_t* tiles, int64_t seq0, uint64_t on,
                             gnss_rec::StreamHeader& h, uint8_t* out);

private:
    /// What becomes of a frame; the order of StreamHeader's counters and RESULTS.
    enum Result { PACKED, OFF, LATE, FULL, MISMATCH, FAILED, N_RESULT };
    static const std::array<const char*, N_RESULT> RESULTS;

    struct Job {
        uint64_t frame_no = 0;
        uint64_t on = 0; ///< bit per chain
        const uint8_t* ctl = nullptr;
        const int32_t* tiles = nullptr;
        std::shared_ptr<metadataObject> meta; ///< of the tiles
    };

    /// Offers the packer a frame and waits for it, at most _max_hold.
    void offer(Job job);
    void pack_thread();
    Result pack_job(const Job& job);
    void count(Result r);

    /// The switch block's chains as bits, 0 for off, or why it is refused.
    std::string read_switch(const nlohmann::json& j, uint64_t& on) const;
    bool switch_callback(nlohmann::json& j);

    Buffer* _tiles_buf;
    Buffer* _ctl_buf;
    Buffer* _out_buf;
    std::unique_ptr<gnss_rec::Packer> _packer;
    std::chrono::duration<double, std::milli> _max_hold;
    gnss_rec::StreamHeader _header{}; ///< what is the same in every frame, and the running totals
    int _out_id = 0;

    std::atomic<uint64_t> _on{0}; ///< bit i: chain i is sent; 0: the stream is off

    /// The packer's state: a job waits or is being packed; the same after its input was released.
    enum class State { idle, packing, abandoned };
    std::mutex _mtx;
    std::condition_variable _cv;
    State _state = State::idle; ///< under _mtx, as are _job and _end
    Job _job;
    bool _end = false;

    int _errors = 0; ///< in a row
    std::atomic<bool> _warned{false};
    std::array<std::atomic<uint64_t>, N_RESULT> _n{};
    std::array<kotekan::prometheus::Counter*, N_RESULT> _metric{};
    kotekan::prometheus::Gauge& _pack_seconds;
};

#endif // GNSS_REC_STREAM_STAGE_HPP
