#include "GnssFleetPlanSend.hpp"

#include "StageFactory.hpp"
#include "gnssFleetPlan.hpp"

REGISTER_KOTEKAN_STAGE(GnssFleetPlanSend);

GnssFleetPlanSend::GnssFleetPlanSend(kotekan::Config& config, const std::string& unique_name,
                                     kotekan::bufferContainer& buffer_container) :
    bufferSend(config, unique_name, buffer_container), _buf(get_buffer("buf")) {}

size_t GnssFleetPlanSend::frame_send_bytes(int frame_id) {
    return gnss::fleet_plan::frame_bytes(_buf->frames[frame_id], (size_t)_buf->frame_size);
}
