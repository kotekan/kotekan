/*****************************************
@file
@brief Metadata for one frequency of a single tied-array beam formed from a baseband dump.
- SingleBeamMetadata : public BasebandMetadata
*****************************************/
#ifndef SINGLE_BEAM_METADATA_HPP
#define SINGLE_BEAM_METADATA_HPP

#include "BasebandMetadata.hpp" // for BasebandMetadata
#include "NDArray.hpp"          // for GenericNDArray

#include "json.hpp" // for json

#include <memory>   // for shared_ptr
#include <stddef.h> // for size_t
#include <stdint.h> // for int64_t, int32_t

/**
 * @class SingleBeamMetadata
 * @brief Describes a frame holding one frequency of a beam: both polarisations, `valid_to`
 *        complex64 samples each.
 *
 * The `BasebandMetadata` fields keep their meaning for the dump the beam was formed from,
 * except that the frame holds the beam's kept window: `time0_fpga`, `time0_ctime` and
 * `time0_ctime_offset` are its first sample, and `valid_to` its length.
 */
class SingleBeamMetadata : public BasebandMetadata {
public:
    void deepCopy(std::shared_ptr<const metadataObject> other) override;
    size_t get_serialized_size() override;
    size_t set_from_bytes(const char* bytes, size_t length) override;
    size_t serialize(char* bytes) override;
    nlohmann::json to_json() override;

    /// Shape of a beam frame: cfloat32 [P=2][T=max_samples]
    static std::shared_ptr<kotekan::GenericNDArray> beam_frame_desc(int64_t max_samples);

    /// Number of the beam's samples that arrived (the rest are NaN)
    int64_t nsamples_received;
    /// Number of baseband frames that contributed
    int64_t nframes;
    /// Pointing: CIRS (degrees), used for the beam, and J2000 (degrees, NaN if not given),
    /// recorded in the file; and the DM the event was triggered at (pc cm^-3)
    double ra_cirs;
    double dec_cirs;
    double ra;
    double dec;
    double dm;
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
    int32_t beam_reserved;
    /// File name of the gain solution used (NUL-terminated)
    char calibrator[96];
};

void to_json(nlohmann::json& j, const SingleBeamMetadata& m);
void from_json(const nlohmann::json& j, SingleBeamMetadata& m);

#endif // SINGLE_BEAM_METADATA_HPP
