/*****************************************
@file
@brief Stage that forms the baseband beams from triggered baseband dumps
- basebandDumpBeamformer : public kotekan::Stage
*****************************************/
#ifndef BASEBAND_DUMP_BEAMFORMER_HPP
#define BASEBAND_DUMP_BEAMFORMER_HPP

#include "Config.hpp"                 // for Config
#include "Stage.hpp"                  // for Stage
#include "basebandReadoutManager.hpp" // for basebandReadoutManager
#include "buffer.hpp"                 // for Buffer
#include "bufferContainer.hpp"        // for bufferContainer
#include "prometheusMetrics.hpp"      // for MetricFamily, Counter

#include <condition_variable> // for condition_variable
#include <cstddef>            // for size_t
#include <cstdint>            // for int64_t, int8_t, int32_t
#include <map>                // for map
#include <memory>             // for shared_ptr, weak_ptr
#include <mutex>              // for mutex
#include <string>             // for string
#include <utility>            // for pair
#include <vector>             // for vector

/**
 * @class basebandDumpBeamformer
 * @brief Form the baseband beams from the frames of a triggered baseband dump.
 *
 * A dump frame holds samples that are older than the ones the GPU beamformer works on, by up
 * to the length of the baseband ring. This stage keeps the phases and scales that calcBBPhase
 * made for the last ``num_phase_frames`` phase lifetimes, and applies to each sample the ones
 * of its time, with the GPU kernel's arithmetic: J = clamp(round(S / 2^24 Σ_d A E), ±127).
 * The beams of a dump are thus the ones the GPU formed at that time, with the same pointings,
 * gains and bad inputs.
 *
 * A dump frame that arrives before the phases of its time waits for them, up to
 * ``phase_wait_s``. The phases of a frame that waits in ``in_buf`` are held for it, however
 * long it waits. A frame whose phases are not there, or whose frequency calcBBPhase does
 * not make phases for, is dropped.
 *
 * The stage reports each frame to the readout manager of its frequency: the dump of a
 * frequency is done when the beams of its last frame are formed, and is an error if a frame
 * was dropped.
 *
 * @par Buffers
 * @buffer in_buf Dump frames from basebandReadout's ``beam_buf``
 *         @buffer_format int4x2_swapped_withoffset [T][P][D], one frequency per frame
 *         @buffer_metadata BasebandMetadata
 * @buffer bb_phase The phases from calcBBPhase
 *         @buffer_format int8 [Tbb=1][F][P][B][D][C]
 *         @buffer_metadata chordMetadata
 * @buffer bb_scale The scales from calcBBPhase
 *         @buffer_format int32 [Tbb=1][F][P][B]
 *         @buffer_metadata chordMetadata
 * @buffer out_buf One beam for the samples of one input frame. An input frame gives a frame
 *         for each beam of its request, in the request's order, or for each of ``beams`` if
 *         the request names none. A request for a beam that is not in ``beams`` is an error.
 *         @buffer_format int8 [P][T][C], C = (real, imaginary)
 *         @buffer_metadata BasebandMetadata, copied from the input frame, with the beam
 *
 * @conf num_elements                 Int. Number of inputs, dishes times polarizations.
 * @conf num_local_freq               Int. Number of frequencies in the phases.
 * @conf bb_num_beams                 Int. Number of beams in the phases.
 * @conf bb_phase_lifetime_in_samples Int. How many FPGA samples one phase matrix covers.
 * @conf num_phase_frames             Int. How many phase matrices to keep. This must cover
 *                                    the baseband ring and the time basebandReadout takes
 *                                    to copy a dump out of it: a frame that reaches
 *                                    ``in_buf`` after its phases were replaced is dropped.
 * @conf beams                        Array of int, default all. The beams that can be
 *                                    formed: the stage keeps the phases of these.
 * @conf phase_wait_s                 Float, default 10. How long a dump frame waits for
 *                                    phases that calcBBPhase has not made yet.
 *
 * @par Metrics
 * @metric kotekan_baseband_dump_beamformer_frames_total
 *         The count of dump frames taken. Labels:
 *         - status: 'done', or 'dropped' for a frame without phases or with a request for a
 *           beam that is not in ``beams``
 */
class basebandDumpBeamformer : public kotekan::Stage {
public:
    basebandDumpBeamformer(kotekan::Config& config, const std::string& unique_name,
                           kotekan::bufferContainer& buffer_container);
    virtual ~basebandDumpBeamformer() = default;
    /// Keeps the phases and scales as calcBBPhase makes them
    void main_thread() override;

    /**
     * @brief Form a beam from the samples of one frequency.
     *
     * @param E the samples, int4x2_swapped_withoffset [T][P][D]
     * @param A the phases of that frequency, int8 [P][B][D][C]
     * @param S the scales of that frequency, [P][B]
     * @param J the beam, int8 [P][T][C] with ``frame_samples`` on the T axis; only the
     *          samples from ``sample0`` on are written
     * @param num_samples   the length of the T axis of E
     * @param num_beams     the length of the B axes
     * @param beam          the beam to form, an index on the B axes
     * @param num_dishes    the length of the D axes
     * @param frame_samples the length of the T axis of J
     * @param sample0       where on the T axis of J the samples of E go
     */
    static void form_beam(const std::uint8_t* E, const std::int8_t* A, const std::int32_t* S,
                          std::int8_t* J, std::int64_t num_samples, int num_beams, int beam,
                          int num_dishes, std::int64_t frame_samples, std::int64_t sample0);

private:
    /// Keeps the phases and scales as they come, until shutdown
    void keep_phases();

    /// Forms the beams of the dump frames
    void dump_thread();

    /**
     * @brief The beams to form for a dump, as indices into ``beams``.
     *
     * @param readout the readout manager of the dump's frequency, or nullptr if it has none
     * @param event_id the event of the dump
     * @return The beams of the request, or all of ``beams`` if it names none or there is no
     *         request. Empty if the request has a beam that is not in ``beams``.
     */
    std::vector<int> request_beams(kotekan::basebandReadoutManager* readout,
                                   std::uint64_t event_id) const;

    /// The phases and scales of one frequency from one phase matrix
    struct Phases {
        /// The first FPGA sample they cover
        std::int64_t seq;
        /// The phases, [P][B][D][C] of the beams of ``beams``
        std::vector<std::int8_t> A;
        /// The scales, [P][B]
        std::vector<std::int32_t> S;
    };

    /**
     * @brief Copy the phases and scales of one frequency at one time out of the history.
     *
     * Call it with the history locked.
     *
     * @param seq the FPGA sample
     * @param freq_id the frequency channel
     * @return The phases, or nullptr if the history does not have them
     */
    std::shared_ptr<const Phases> copy_phases(std::int64_t seq, std::uint32_t freq_id);

    /// As copy_phases, after a wait of up to ``phase_wait_s`` for phases not made yet
    std::shared_ptr<const Phases> get_phases(std::int64_t seq, std::uint32_t freq_id);

    /// Hold the phases of the frames that wait in ``in_buf``. Call it with the history locked.
    void hold_phases();

    const int num_dishes;
    const int num_local_freq;
    const int bb_num_beams;
    const std::int64_t bb_phase_lifetime_in_samples;
    const std::int64_t num_phase_frames;
    const double phase_wait_s;
    std::vector<int> beams;

    Buffer* const in_buf;
    Buffer* const A_buffer;
    Buffer* const S_buffer;
    Buffer* const out_buf;

    /// Guards the history
    std::mutex history_mutex;
    std::condition_variable history_cv;
    /// The first FPGA sample of each kept phase matrix, -1 for none
    std::vector<std::int64_t> history_seq;
    /// The kept phases [num_phase_frames][F][P][B][D][C] and scales [num_phase_frames][F][P][B]
    std::vector<std::int8_t> history_A;
    std::vector<std::int32_t> history_S;
    /// The first FPGA sample after the newest kept phase matrix
    std::int64_t history_end = -1;
    /// The frequency channel of each frequency of the phases
    std::vector<int> frequency_channels;
    /// The phases held for each frame of ``in_buf``
    std::vector<std::vector<std::shared_ptr<const Phases>>> held;
    /// The held phases by first FPGA sample and frequency, which frames share
    std::map<std::pair<std::int64_t, std::size_t>, std::weak_ptr<const Phases>> held_phases;
    /// How many frames of ``in_buf`` the dump thread has taken, and the count of the first
    /// one whose phases are not held yet
    std::int64_t num_taken = 0;
    std::int64_t hold_next = 0;
    /// How many frames of ``in_buf`` the dump thread has marked empty
    std::int64_t num_released = 0;

    kotekan::prometheus::MetricFamily<kotekan::prometheus::Counter>& frame_counter;
};

#endif
