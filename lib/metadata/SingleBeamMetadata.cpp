#include "SingleBeamMetadata.hpp"

#include "factory.hpp" // for REGISTER_TYPE_WITH_FACTORY

#include <algorithm> // for min
#include <assert.h>  // for assert
#include <cstring>   // for memset
#include <json.hpp>  // for json
#include <memory>    // for shared_ptr, dynamic_pointer_cast

REGISTER_TYPE_WITH_FACTORY(metadataObject, SingleBeamMetadata);

struct SingleBeamMetadataFormat {
    uint64_t event_id;
    uint64_t freq_id;
    uint64_t time0_fpga;
    double time0_ctime;
    double time0_ctime_offset;
    int64_t ntime;
    int64_t nsamples_received;
    int64_t nframes;
    double ra;
    double dec;
    double dm;
    double first_packet_recv_time;
    double fringestop_ctime;
    int64_t beam_no;
    double dm_error;
    double dm_range;
    int64_t tail;
    int32_t rfi;
    int32_t end_of_event;
    int32_t event_nfreq;
    int32_t reserved;
    char calibrator[96];
    SingleBeamTiming timing;
};

void SingleBeamMetadata::deepCopy(std::shared_ptr<const metadataObject> other) {
    auto sb_other = std::dynamic_pointer_cast<const SingleBeamMetadata>(other);
    assert(sb_other);
    *this = *sb_other;
}

size_t SingleBeamMetadata::get_serialized_size() {
    return sizeof(SingleBeamMetadataFormat);
}

size_t SingleBeamMetadata::set_from_bytes(const char* bytes, [[maybe_unused]] size_t length) {
    size_t sz = get_serialized_size();
    assert(length >= sz);
    const auto* fmt = reinterpret_cast<const SingleBeamMetadataFormat*>(bytes);
    event_id = fmt->event_id;
    freq_id = fmt->freq_id;
    time0_fpga = fmt->time0_fpga;
    time0_ctime = fmt->time0_ctime;
    time0_ctime_offset = fmt->time0_ctime_offset;
    ntime = fmt->ntime;
    nsamples_received = fmt->nsamples_received;
    nframes = fmt->nframes;
    ra = fmt->ra;
    dec = fmt->dec;
    dm = fmt->dm;
    first_packet_recv_time = fmt->first_packet_recv_time;
    fringestop_ctime = fmt->fringestop_ctime;
    beam_no = fmt->beam_no;
    dm_error = fmt->dm_error;
    dm_range = fmt->dm_range;
    tail = fmt->tail;
    rfi = fmt->rfi;
    end_of_event = fmt->end_of_event;
    event_nfreq = fmt->event_nfreq;
    reserved = fmt->reserved;
    std::memcpy(calibrator, fmt->calibrator, sizeof(calibrator));
    calibrator[sizeof(calibrator) - 1] = '\0';
    timing = fmt->timing;
    return sz;
}

size_t SingleBeamMetadata::serialize(char* bytes) {
    size_t sz = get_serialized_size();
    auto* fmt = reinterpret_cast<SingleBeamMetadataFormat*>(bytes);
    memset(bytes, 0, sz);
    fmt->event_id = event_id;
    fmt->freq_id = freq_id;
    fmt->time0_fpga = time0_fpga;
    fmt->time0_ctime = time0_ctime;
    fmt->time0_ctime_offset = time0_ctime_offset;
    fmt->ntime = ntime;
    fmt->nsamples_received = nsamples_received;
    fmt->nframes = nframes;
    fmt->ra = ra;
    fmt->dec = dec;
    fmt->dm = dm;
    fmt->first_packet_recv_time = first_packet_recv_time;
    fmt->fringestop_ctime = fringestop_ctime;
    fmt->beam_no = beam_no;
    fmt->dm_error = dm_error;
    fmt->dm_range = dm_range;
    fmt->tail = tail;
    fmt->rfi = rfi;
    fmt->end_of_event = end_of_event;
    fmt->event_nfreq = event_nfreq;
    fmt->reserved = reserved;
    std::memcpy(fmt->calibrator, calibrator, sizeof(calibrator));
    fmt->timing = timing;
    return sz;
}

nlohmann::json SingleBeamMetadata::to_json() {
    nlohmann::json rtn = {};
    ::to_json(rtn, *this);
    return rtn;
}

void to_json(nlohmann::json& j, const SingleBeamMetadata& m) {
    j["event_id"] = m.event_id;
    j["freq_id"] = m.freq_id;
    j["time0_fpga"] = m.time0_fpga;
    j["time0_ctime"] = m.time0_ctime;
    j["time0_ctime_offset"] = m.time0_ctime_offset;
    j["ntime"] = m.ntime;
    j["nsamples_received"] = m.nsamples_received;
    j["nframes"] = m.nframes;
    j["ra"] = m.ra;
    j["dec"] = m.dec;
    j["dm"] = m.dm;
    j["first_packet_recv_time"] = m.first_packet_recv_time;
    j["fringestop_ctime"] = m.fringestop_ctime;
    j["beam_no"] = m.beam_no;
    j["dm_error"] = m.dm_error;
    j["dm_range"] = m.dm_range;
    j["tail"] = m.tail;
    j["rfi"] = m.rfi;
    j["end_of_event"] = m.end_of_event;
    j["event_nfreq"] = m.event_nfreq;
    j["calibrator"] = std::string(m.calibrator, strnlen(m.calibrator, sizeof(m.calibrator)));
    j["timing"] = {{"first_frame", m.timing.first_frame},
                   {"last_frame", m.timing.last_frame},
                   {"beamformed", m.timing.beamformed},
                   {"emitted", m.timing.emitted},
                   {"dd_taken", m.timing.dd_taken},
                   {"dd_start", m.timing.dd_start},
                   {"dd_end", m.timing.dd_end},
                   {"kernel_s", m.timing.kernel_s},
                   {"wait_s", m.timing.wait_s}};
}

void from_json(const nlohmann::json& j, SingleBeamMetadata& m) {
    j.at("event_id").get_to(m.event_id);
    j.at("freq_id").get_to(m.freq_id);
    j.at("time0_fpga").get_to(m.time0_fpga);
    j.at("time0_ctime").get_to(m.time0_ctime);
    j.at("time0_ctime_offset").get_to(m.time0_ctime_offset);
    j.at("ntime").get_to(m.ntime);
    j.at("nsamples_received").get_to(m.nsamples_received);
    j.at("nframes").get_to(m.nframes);
    j.at("ra").get_to(m.ra);
    j.at("dec").get_to(m.dec);
    j.at("dm").get_to(m.dm);
    j.at("first_packet_recv_time").get_to(m.first_packet_recv_time);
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
    m.timing = SingleBeamTiming{};
    if (j.contains("timing")) {
        const auto& t = j.at("timing");
        t.at("first_frame").get_to(m.timing.first_frame);
        t.at("last_frame").get_to(m.timing.last_frame);
        t.at("beamformed").get_to(m.timing.beamformed);
        t.at("emitted").get_to(m.timing.emitted);
        t.at("dd_taken").get_to(m.timing.dd_taken);
        t.at("dd_start").get_to(m.timing.dd_start);
        t.at("dd_end").get_to(m.timing.dd_end);
        t.at("kernel_s").get_to(m.timing.kernel_s);
        t.at("wait_s").get_to(m.timing.wait_s);
    }
}
