/*****************************************
@file
@brief Metadata for one frequency of a single tied-array beam formed from a baseband dump.
- SingleBeamMetadata : public metadataObject
*****************************************/
#ifndef SINGLE_BEAM_METADATA_HPP
#define SINGLE_BEAM_METADATA_HPP

#include "metadata.hpp" // for metadataObject

#include "json.hpp" // for json

#include <memory>   // for shared_ptr
#include <stddef.h> // for size_t
#include <stdint.h> // for uint64_t, int32_t, int64_t

/**
 * @class SingleBeamMetadata
 * @brief Describes a frame holding one frequency of a beam: both polarisations,
 *        `ntime` complex64 samples each, starting at `time0_fpga`.
 */
/**
 * @brief When one frequency passed each step of the beam stages: monotonic (steady_clock)
 *        seconds, comparable only within one kotekan process. Zero where a step didn't happen.
 */
struct SingleBeamTiming {
    double first_frame; ///< the beamformer took the frequency's first baseband frame
    double last_frame;  ///< ... and its last
    double beamformed;  ///< the last frame's samples were in the beam (or the event closed)
    double emitted;     ///< the beam frame was marked full for the dedisperser
    double dd_taken;    ///< the dedisperser took the frame
    double dd_start;    ///< a dedisperser worker started on it
    double dd_end;      ///< ... and finished
    double kernel_s;    ///< beamformer kernel time, summed over the frequency's frames
    double wait_s;      ///< frames' time from being taken to the kernel starting, summed
};

class SingleBeamMetadata : public metadataObject {
public:
    void deepCopy(std::shared_ptr<const metadataObject> other) override;
    size_t get_serialized_size() override;
    size_t set_from_bytes(const char* bytes, size_t length) override;
    size_t serialize(char* bytes) override;
    nlohmann::json to_json() override;

    /// event and frequency ID
    uint64_t event_id;
    uint64_t freq_id;
    //@{
    /// The first sample of the beam (the start of the kept window of the dump)
    uint64_t time0_fpga;
    double time0_ctime;
    double time0_ctime_offset;
    //@}
    /// Number of samples per polarisation in the beam
    int64_t ntime;
    /// Number of those samples that arrived (the rest are NaN)
    int64_t nsamples_received;
    /// Number of baseband frames that contributed
    int64_t nframes;
    /// Pointing (J2000, degrees) and the DM the event was triggered at (pc cm^-3)
    double ra;
    double dec;
    double dm;
    /// Time of arrival of the packet containing the first sample of the dump
    double first_packet_recv_time;
    /// Unix time the beam was fringestopped to (the dump's midpoint at this frequency)
    double fringestop_ctime;
    /// L1 beam the pointing came from (-1 if not given)
    int64_t beam_no;
    /// L1's DM error, and the DM search half-range asked for (0: the writer's default)
    double dm_error;
    double dm_range;
    /// Samples before the first missing one (set by the dedisperser; the rest is NaN)
    int64_t tail;
    /// Whether the channel looks like RFI (set by the dedisperser)
    int32_t rfi;
    /// 1 for the marker frame sent after an event's last frequency (no data)
    int32_t end_of_event;
    /// In the marker: how many frequencies of the event were sent
    int32_t event_nfreq;
    int32_t reserved;
    /// File name of the gain solution used (NUL-terminated)
    char calibrator[96];
    /// When the frequency passed each stage
    SingleBeamTiming timing;
};

void to_json(nlohmann::json& j, const SingleBeamMetadata& m);
void from_json(const nlohmann::json& j, SingleBeamMetadata& m);

#endif // SINGLE_BEAM_METADATA_HPP
