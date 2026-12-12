/*****************************************
@file
@brief Stages for triggered baseband recording
- basebandDumpData
- basebandReadout : public kotekan::Stage
*****************************************/
#ifndef BASEBAND_READOUT_H
#define BASEBAND_READOUT_H

#include "Config.hpp"                 // for Config
#include "Stage.hpp"                  // for Stage
#include "basebandReadoutManager.hpp" // for basebandDumpData, basebandDumpStatus, basebandRead...
#include "buffer.hpp"                 // for Buffer
#include "bufferContainer.hpp"        // for bufferContainer
#include "prometheusMetrics.hpp"      // for MetricFamily, Counter, Gauge
#include "visUtil.hpp"                // for input_ctype, frameID

#include <cstddef> // for size_t
#include <cstdint> // for uint32_t, int64_t, uint64_t
#include <mutex>   // for mutex
#include <string>  // for string
#include <vector>  // for vector


constexpr size_t TARGET_CHUNK_SIZE = 1024 * 1024;


/**
 * @class basebandReadout
 * @brief Stage for copying triggered baseband dumps out of a ring of baseband data.
 *
 * This task manages a kotekan buffer, keeping it mostly full such that subsets
 * of the data can be written upon triggered request. A request is read out one
 * frequency at a time, highest frequency first, each frequency into its own output frames.
 * The readout waits for requested data that has not arrived yet, as the low frequencies of
 * a dispersed signal have not, and the requests behind it wait too. A frequency whose data
 * is further ahead than the ring is long ends with an error. So does one that finds the
 * output buffer full, which keeps the frames it had copied before then.
 *
 * @par Buffers
 * @buffer in_buf buffer to manage and read. Must be several frames larger than
 *                ``num_frames_buffer`` config parameter.
 *         @buffer_format DPDK baseband ``samples_per_data_set x num_local_freq x num_elements``
 *                        bytes
 *         @buffer_metadata chordMetadata
 *
 * @buffer out_buf The extracted baseband data, one frequency per frame
 *         @buffer_format ``frame_size / num_elements`` time samples of ``num_elements``
 *                        bytes, offset-encoded 4+4 bit. The last frame of a frequency's
 *                        dump is padded with 0x88 (0 + 0i) past the metadata's
 *                        ``valid_to``.
 *         @buffer_metadata BasebandMetadata
 * @buffer beam_buf Optional. Takes the frames of a request with ``beamformed`` set, in place
 *                  of ``out_buf`` and in the same format, for basebandDumpBeamformer. Without
 *                  it such a request ends with an error. As for ``out_buf``, frames that
 *                  find the buffer full are dropped, so it must hold what
 *                  basebandDumpBeamformer has not yet taken of a dump.
 *         @buffer_format as ``out_buf``
 *         @buffer_metadata BasebandMetadata
 *
 * @conf  num_elements          Int. The number of elements (i.e. inputs) in the
 *                              correlator data.
 * @conf  samples_per_data_set  Int. The number of time samples in an input frame.
 * @conf  max_dump_samples      Int, default 2^30. Maximum number of samples in the dump
 *                              of one frequency. A longer request is cut down to its
 *                              middle samples.
 * @conf  num_frames_buffer     Int. Number of buffer frames to simultaneously keep
 *                              full of data. Should be few less than in_buf length.
 * @conf  num_local_freq        UInt, default 1. Number of frequencies in each input frame.
 *
 * @par Metrics
 * @metric kotekan_baseband_readout_total
 *         The count of requests handled by an instance of this stage.
 *         Labels:
 *         - status: 'done', 'error', 'no_data'
 *         - freq_id: channel frequency received by this stage
 * @metric kotekan_baseband_readout_dropped_frames_total
 *         The count of DPDK frames dropped because the output buffer is backed up
 * @metric kotekan_baseband_readout_in_progress
 *         Indicator set to 1 when a per-frequency writeout is in progress, 0 otherwise
 * @metric kotekan_baseband_readout_sent_frames_total
 *         The count of baseband frames sent to the output buffer for transmission
 *
 * @author Kiyoshi Masui, Davor Cubranic
 */
class basebandReadout : public kotekan::Stage {
public:
    basebandReadout(kotekan::Config& config, const std::string& unique_name,
                    kotekan::bufferContainer& buffer_container);
    virtual ~basebandReadout() = default;
    void main_thread() override;

private:
    // settings from the config file
    int _num_frames_buffer;
    int _num_elements;
    uint32_t _num_freq_per_stream;
    int _samples_per_data_set;
    int64_t _max_dump_samples;
    std::vector<input_ctype> _inputs;

    Buffer* in_buf;
    int next_frame, oldest_frame;
    std::vector<std::mutex> frame_locks;

    /// The time of FPGA frame=0
    uint64_t fpga0_ns;

    Buffer* out_buf;
    frameID out_frame_id;

    /// Frames of the dumps to form beams from; null when this kotekan forms none
    Buffer* beam_buf;
    frameID beam_frame_id;

    std::mutex manager_lock;

    /**
     * @brief Process incoming requests by copying the baseband data from the ring buffer
     *
     * @param freq_ids channel frequency of each in-frame frequency index
     * @param readout_manager request queue of each in-frame frequency index
     * @param readout_order in-frame frequency indices in the order to read them out
     */
    void readout_thread(const std::vector<uint32_t>& freq_ids,
                        const std::vector<kotekan::basebandReadoutManager*>& readout_manager,
                        const std::vector<uint32_t>& readout_order);

    //@{
    /// @brief convenience methods for updating request status and metrics */
    void start_processing(kotekan::basebandDumpStatus& dump_status, std::mutex& request_mtx);
    void end_processing(kotekan::basebandDumpData::Status status, const uint32_t freq_id,
                        kotekan::basebandDumpStatus& dump_status, std::mutex& request_mtx,
                        int64_t length_fpga, int64_t num_samples);
    //@}

    int add_replace_frame(int frame_id);
    void lock_range(int start_frame, int end_frame);
    void unlock_range(int start_frame, int end_frame);

    /**
     * @brief Cue up the ring buffer to the requested event's data
     *
     * @param event_id unique identifier of the event in the FRB pipeline
     * @param freq_id channel frequency received by this stage
     * @param stream_freq_idx in-frame frequency index for the multifrequency stream
     * @param trigger_start_fpga start time, or -1 to use the earliest data available
     * @param trigger_length_fpga number of FPGA samples to include in the dump
     *
     * @return A fully initialized `basebandDumpData` if the call succeeded, or
     * an empty one if the frame data was not available for the time requested:
     * overwritten already (`Late`), or more than the ring's length ahead (`TooEarly`)
     */
    kotekan::basebandDumpData wait_for_data(const uint64_t event_id, const uint32_t freq_id,
                                            const uint32_t stream_freq_idx,
                                            int64_t trigger_start_fpga,
                                            int64_t trigger_length_fpga);

    /**
     * @brief Copy the event data for a single frequency out of the ring buffer into the output
     * buffer.
     *
     * @param data struct pointing to data to copy out of the ring buffer.
     * @param out_buf the buffer to copy into: `out_buf` or `beam_buf`
     * @param out_frame_id the next frame of that buffer
     * @param num_samples set to the number of samples copied
     *
     * @return `kotekan::basebandDumpData::Status::Ok` if the data was successfully copied, or one
     * of the other enum values if there was an error: `ReserveFailed` if the output buffer
     * filled up before all of it was copied
     */
    kotekan::basebandDumpData::Status extract_data(kotekan::basebandDumpData data, Buffer* out_buf,
                                                   frameID& out_frame_id, int64_t& num_samples);

    kotekan::prometheus::MetricFamily<kotekan::prometheus::Counter>& readout_counter;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Counter>& readout_sent_frame_counter;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Counter>& readout_dropped_frame_counter;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& readout_in_progress_metric;
};

#endif
