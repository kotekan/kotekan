#ifndef BASEBAND_METADATA_HPP
#define BASEBAND_METADATA_HPP

#include "metadata.hpp" // for metadataObject

#include "json.hpp" // for json

#include <memory>   // for shared_ptr
#include <stddef.h> // for size_t
#include <stdint.h> // for uint64_t, int32_t, int64_t

class BasebandMetadata : public metadataObject {
public:
    /// deep copy operator
    void deepCopy(std::shared_ptr<const metadataObject> other) override;

    /// Returns the size of objects of this type when serialized into bytes.
    size_t get_serialized_size() override;

    /// Sets this metadata object's values from the given byte array
    /// of the given length.  Returns the number of bytes consumed.
    size_t set_from_bytes(const char* bytes, size_t length) override;

    /// Serializes this metadata object into the given byte array,
    /// expected to be of length (at least) get_serialized_size().
    size_t serialize(char* bytes) override;

    nlohmann::json to_json() override;

    /// event and frequency ID
    uint64_t event_id;
    uint64_t freq_id;

    //@{
    /// Event start and end fpga seq at this frequency
    uint64_t event_start_fpga;
    uint64_t event_end_fpga;
    //@}

    //@{
    /// Timestamp of the first captured sample
    uint64_t time0_fpga;
    double time0_ctime;
    double time0_ctime_offset;
    //@}

    /// Time of arrival of the packet containing the first sample, or 0 if the capture does
    /// not record it
    double first_packet_recv_time;

    /// FPGA seq of the first sample in this frame
    int64_t frame_fpga_seq;

    /// Number of valid samples in this frame
    int64_t valid_to;

    /// The time of FPGA frame=0
    uint64_t fpga0_ns;

    /// Number of inputs per sample, which is the bytes per sample. For a frame of a beam, 4:
    /// the real and imaginary parts of the two polarizations.
    int32_t num_elements;

    /// The beam of a frame of basebandBeamReadout, -1 for a frame of inputs. The byte
    /// format has it plus 1, so that the 0 of a file from before it reads as inputs. Files
    /// from before the format set its padding to 0 can have any value here.
    int32_t beam;
};

void to_json(nlohmann::json& j, const BasebandMetadata& m);
void from_json(const nlohmann::json& j, BasebandMetadata& m);

#endif // BASEBAND_METADATA_HPP
