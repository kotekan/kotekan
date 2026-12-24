#include "SingleBeamMetadata.hpp"

#include "factory.hpp" // for REGISTER_TYPE_WITH_FACTORY

#include <algorithm> // for min
#include <assert.h>  // for assert
#include <cstring>   // for memcpy, memset, strnlen
#include <json.hpp>  // for json
#include <memory>    // for shared_ptr, dynamic_pointer_cast
#include <string>    // for string

REGISTER_TYPE_WITH_FACTORY(metadataObject, SingleBeamMetadata);

/// The fields after the BasebandMetadata ones, as serialized
struct SingleBeamMetadataFormat {
    int64_t nsamples_received;
    int64_t nframes;
    double ra_cirs;
    double dec_cirs;
    double ra;
    double dec;
    double dm;
    double fringestop_ctime;
    int64_t beam_no;
    double dm_error;
    double dm_range;
    int64_t tail;
    int32_t rfi;
    int32_t end_of_event;
    int32_t event_nfreq;
    int32_t beam_reserved;
    char calibrator[96];
};

std::shared_ptr<kotekan::GenericNDArray> SingleBeamMetadata::beam_frame_desc(int64_t max_samples) {
    return kotekan::GenericNDArray::describe(kotekan::cfloat32, "beam", {2, max_samples},
                                             {"P", "T"}, {1, 1});
}

void SingleBeamMetadata::deepCopy(std::shared_ptr<const metadataObject> other) {
    auto sb_other = std::dynamic_pointer_cast<const SingleBeamMetadata>(other);
    assert(sb_other);
    *this = *sb_other;
}

size_t SingleBeamMetadata::get_serialized_size() {
    return BasebandMetadata::get_serialized_size() + sizeof(SingleBeamMetadataFormat);
}

size_t SingleBeamMetadata::set_from_bytes(const char* bytes, [[maybe_unused]] size_t length) {
    const size_t base = BasebandMetadata::get_serialized_size();
    const size_t sz = get_serialized_size();
    assert(length >= sz);
    BasebandMetadata::set_from_bytes(bytes, length);
    const auto* fmt = reinterpret_cast<const SingleBeamMetadataFormat*>(bytes + base);
    nsamples_received = fmt->nsamples_received;
    nframes = fmt->nframes;
    ra_cirs = fmt->ra_cirs;
    dec_cirs = fmt->dec_cirs;
    ra = fmt->ra;
    dec = fmt->dec;
    dm = fmt->dm;
    fringestop_ctime = fmt->fringestop_ctime;
    beam_no = fmt->beam_no;
    dm_error = fmt->dm_error;
    dm_range = fmt->dm_range;
    tail = fmt->tail;
    rfi = fmt->rfi;
    end_of_event = fmt->end_of_event;
    event_nfreq = fmt->event_nfreq;
    beam_reserved = fmt->beam_reserved;
    std::memcpy(calibrator, fmt->calibrator, sizeof(calibrator));
    calibrator[sizeof(calibrator) - 1] = '\0';
    return sz;
}

size_t SingleBeamMetadata::serialize(char* bytes) {
    const size_t base = BasebandMetadata::get_serialized_size();
    const size_t sz = get_serialized_size();
    // the base zeroes the whole buffer (its size is this object's), then writes its fields
    BasebandMetadata::serialize(bytes);
    auto* fmt = reinterpret_cast<SingleBeamMetadataFormat*>(bytes + base);
    fmt->nsamples_received = nsamples_received;
    fmt->nframes = nframes;
    fmt->ra_cirs = ra_cirs;
    fmt->dec_cirs = dec_cirs;
    fmt->ra = ra;
    fmt->dec = dec;
    fmt->dm = dm;
    fmt->fringestop_ctime = fringestop_ctime;
    fmt->beam_no = beam_no;
    fmt->dm_error = dm_error;
    fmt->dm_range = dm_range;
    fmt->tail = tail;
    fmt->rfi = rfi;
    fmt->end_of_event = end_of_event;
    fmt->event_nfreq = event_nfreq;
    fmt->beam_reserved = beam_reserved;
    std::memcpy(fmt->calibrator, calibrator, sizeof(calibrator));
    return sz;
}

nlohmann::json SingleBeamMetadata::to_json() {
    nlohmann::json rtn = {};
    ::to_json(rtn, *this);
    return rtn;
}

void to_json(nlohmann::json& j, const SingleBeamMetadata& m) {
    to_json(j, static_cast<const BasebandMetadata&>(m));
    j["nsamples_received"] = m.nsamples_received;
    j["nframes"] = m.nframes;
    j["ra_cirs"] = m.ra_cirs;
    j["dec_cirs"] = m.dec_cirs;
    j["ra"] = m.ra;
    j["dec"] = m.dec;
    j["dm"] = m.dm;
    j["fringestop_ctime"] = m.fringestop_ctime;
    j["beam_no"] = m.beam_no;
    j["dm_error"] = m.dm_error;
    j["dm_range"] = m.dm_range;
    j["tail"] = m.tail;
    j["rfi"] = m.rfi;
    j["end_of_event"] = m.end_of_event;
    j["event_nfreq"] = m.event_nfreq;
    j["calibrator"] = std::string(m.calibrator, strnlen(m.calibrator, sizeof(m.calibrator)));
}

void from_json(const nlohmann::json& j, SingleBeamMetadata& m) {
    from_json(j, static_cast<BasebandMetadata&>(m));
    j.at("nsamples_received").get_to(m.nsamples_received);
    j.at("nframes").get_to(m.nframes);
    j.at("ra_cirs").get_to(m.ra_cirs);
    j.at("dec_cirs").get_to(m.dec_cirs);
    j.at("ra").get_to(m.ra);
    j.at("dec").get_to(m.dec);
    j.at("dm").get_to(m.dm);
    j.at("fringestop_ctime").get_to(m.fringestop_ctime);
    j.at("beam_no").get_to(m.beam_no);
    j.at("dm_error").get_to(m.dm_error);
    j.at("dm_range").get_to(m.dm_range);
    j.at("tail").get_to(m.tail);
    j.at("rfi").get_to(m.rfi);
    j.at("end_of_event").get_to(m.end_of_event);
    j.at("event_nfreq").get_to(m.event_nfreq);
    const std::string cal = j.at("calibrator").get<std::string>();
    std::memset(m.calibrator, 0, sizeof(m.calibrator));
    std::memcpy(m.calibrator, cal.data(), std::min(cal.size(), sizeof(m.calibrator) - 1));
}
