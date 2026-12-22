#include "GnssRecStreamSend.hpp"

#include "StageFactory.hpp"
#include "gnssRecStream.hpp"

REGISTER_KOTEKAN_STAGE(GnssRecStreamSend);

GnssRecStreamSend::GnssRecStreamSend(kotekan::Config& config, const std::string& unique_name,
                                     kotekan::bufferContainer& buffer_container) :
    bufferSend(config, unique_name, buffer_container), _buf(get_buffer("buf")) {
    distrust_server = true;
}

size_t GnssRecStreamSend::frame_send_bytes(int frame_id) {
    const size_t n = gnss_rec::frame_length(_buf->frames[frame_id], _buf->frame_size);
    return n > 0 ? n : _buf->frame_size;
}
