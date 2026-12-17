/*****************************************
@file
@brief Stage for triggered dumps of the baseband beams
- basebandBeamReadout : public kotekan::Stage
*****************************************/
#ifndef BASEBAND_BEAM_READOUT_HPP
#define BASEBAND_BEAM_READOUT_HPP

#include "Config.hpp"                 // for Config
#include "Stage.hpp"                  // for Stage
#include "basebandReadoutManager.hpp" // for basebandDumpStatus, basebandReadoutManager
#include "buffer.hpp"                 // for Buffer
#include "bufferContainer.hpp"        // for bufferContainer
#include "prometheusMetrics.hpp"      // for MetricFamily, Counter

#include <condition_variable> // for condition_variable
#include <cstdint>            // for int64_t, uint32_t, uint64_t, uint8_t
#include <mutex>              // for mutex
#include <string>             // for string
#include <vector>             // for vector

/**
 * @class basebandBeamReadout
 * @brief Stage for copying triggered dumps out of a ring of baseband beams.
 *
 * The stage keeps the last ``num_frames_buffer`` frames of the GPU's baseband beams in
 * ``in_buf``. A POST to ``/baseband`` with ``beamformed`` asks for the samples of a time
 * span, which differs between the frequencies by the dispersion delay, in some or all of
 * the beams. The stage copies them to ``out_buf`` as the ring gets them, in frames of
 * ``out_buf``'s size from the first sample of each frequency on, so that only the last frame
 * of a frequency is partly empty.
 *
 * The stage works on all the requests it has at a time, so the spans of two requests can
 * overlap. It never holds a frame of the ring back: when ``out_buf`` is full the readout
 * waits and the ring moves on. Samples that leave the ring before they are read are not in
 * the dump. A frequency that lost its first samples this way, or whose request came after
 * them, starts later. The status of a frequency is an error only if it got no samples. One
 * that got some of its samples is done, and the ``reason`` of its status says that samples
 * were not in the ring. Beams of the request that the stage does not have are left out and
 * named in the ``reason``.
 *
 * The readout waits for a span that is ahead of the ring, as the low frequencies of a
 * dispersed signal are: at 150 MHz the delay after 400 MHz is 0.158 s for each pc cm-3. A
 * span that starts more than ``max_request_ahead_s`` after the newest sample is refused.
 * The default of 60 s takes a request for 150 MHz up to a DM of about 380 pc cm-3, less
 * about 6 pc cm-3 for each second that the request comes after the signal at 400 MHz.
 *
 * @par Buffers
 * @buffer in_buf The beams, as cudaOutputData copies them from the GPU. Must have more
 *                frames than ``num_frames_buffer``.
 *         @buffer_format int8 [Thi=1][B][F][P][T][C], C = (real, imaginary)
 *         @buffer_metadata chordMetadata
 * @buffer out_buf One beam of one frequency for consecutive samples of the dump, at most
 *                 those of an input frame. Must have at least ``bb_num_beams`` frames.
 *         @buffer_format int8 [P][T][C], with the samples of the dump from the start of
 *                        the T axis and 0 past the metadata's ``valid_to``. A frame is
 *                        short of its size only at the end of a frequency, or where the
 *                        ring skips samples.
 *         @buffer_metadata BasebandMetadata
 *
 * @conf  bb_num_beams       Int. The number of beams in an input frame.
 * @conf  num_local_freq     Int. The number of frequencies in an input frame.
 * @conf  num_frames_buffer  Int. The number of input frames to keep.
 * @conf  max_dump_samples   Int, default 2^30. Maximum number of samples in the dump of one
 *                           frequency. A longer request is cut down to its middle samples.
 * @conf  max_request_ahead_s  Double, default 60. How far ahead of the newest sample the span
 *                           of a frequency can start, in seconds.
 *
 * @par Metrics
 * @metric kotekan_baseband_beam_readout_total
 *         The count of requests handled. Labels:
 *         - status: 'done', 'error'
 *         - freq_id: channel frequency
 * @metric kotekan_baseband_beam_readout_sent_frames_total
 *         The count of frames sent to the output buffer. Labels:
 *         - freq_id: channel frequency
 */
class basebandBeamReadout : public kotekan::Stage {
public:
    basebandBeamReadout(kotekan::Config& config, const std::string& unique_name,
                        kotekan::bufferContainer& buffer_container);
    virtual ~basebandBeamReadout() = default;
    /// Keeps the ring: takes each new frame and releases the oldest
    void main_thread() override;

private:
    /// The dump of one frequency of a request
    struct freqDump {
        kotekan::basebandReadoutManager* manager;
        kotekan::basebandDumpStatus* status;
        /// The samples of the dump are [start_fpga, end_fpga)
        int64_t start_fpga = 0;
        int64_t end_fpga = 0;
        /// The first sample that is not read yet
        int64_t next_fpga = 0;
        /// The first frame of the ring that is not read yet
        int64_t next_frame = 0;
        /// The first sample that was copied, and its time
        int64_t time0_fpga = 0;
        double time0_ctime = 0;
        double time0_ctime_offset = 0;
        /// The number of samples copied
        int64_t num_copied = 0;
        bool done = false;
    };

    /// A request that is not finished
    struct beamDump {
        uint64_t event_id = 0;
        /// The beams to dump, ascending
        std::vector<int> beams;
        /// The dump of each in-frame frequency index
        std::vector<freqDump> freqs;
        /// The number of frequencies that ended with an error
        int num_errors = 0;
        /// The beams of the request that the stage does not have, for the status
        std::string note;
    };

    /// Takes the requests from the readout managers, until shutdown
    void request_thread();

    /// Copies the samples of the open requests out of the ring, until shutdown
    void readout_thread();

    /**
     * @brief Start to work on a request: set the samples of each frequency and its status.
     *
     * @param dump the request
     * @return false if the stage has none of the beams of the request. Its frequencies
     *         end with an error.
     */
    bool open_dump(beamDump& dump);

    /**
     * @brief Copy the samples of one frequency that the ring has.
     *
     * @param dump     the request
     * @param freq_idx the in-frame frequency index
     * @return false on shutdown
     */
    bool read_frequency(beamDump& dump, uint32_t freq_idx);

    /// Set the status of a frequency whose dump ended: an error if `error` is not empty,
    /// otherwise done, with a reason if samples or beams are missing.
    void end_frequency(beamDump& dump, uint32_t freq_idx, const std::string& error);

    // settings from the config file
    const int _num_beams;
    const int _num_freq;
    const int _num_frames_buffer;
    const int64_t _max_dump_samples;
    const double _max_request_ahead_s;

    Buffer* in_buf;
    Buffer* out_buf;
    int out_frame_id = 0;
    /// The output frames of the beams of a dump, for the readout thread
    std::vector<uint8_t*> out_frames;
    /// The number of samples in an input frame
    const int64_t _num_samples;
    /// The number of samples in an output frame
    const int64_t _out_samples;

    /// The time of FPGA frame=0
    uint64_t fpga0_ns = 0;
    /// Channel frequency of each in-frame frequency index
    std::vector<uint32_t> freq_ids;
    /// The in-frame frequency indices, highest frequency first
    std::vector<uint32_t> readout_order;
    /// Request queue of each in-frame frequency index
    std::vector<kotekan::basebandReadoutManager*> mgrs;

    /// Guards the members below. The readout holds it while it copies from a frame of the
    /// ring, so that the frame is not released under it.
    std::mutex ring_mtx;
    /// Signals a new frame or a new request
    std::condition_variable ring_cv;
    /// The ring holds the frames [oldest_frame, next_frame), counted from the first one;
    /// frame i is frame i % in_buf->num_frames of in_buf
    int64_t next_frame = 0;
    int64_t oldest_frame = 0;
    /// The first FPGA sample of each frame of in_buf
    std::vector<int64_t> frame_seq;
    /// Requests the readout has not started on
    std::vector<beamDump> waiting;
    /// The ring has taken its last frame: the stage is shutting down
    bool ring_stopped = false;

    kotekan::prometheus::MetricFamily<kotekan::prometheus::Counter>& readout_counter;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Counter>& readout_sent_frame_counter;
};

#endif
