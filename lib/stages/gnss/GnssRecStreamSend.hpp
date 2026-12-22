#ifndef GNSS_REC_STREAM_SEND_HPP
#define GNSS_REC_STREAM_SEND_HPP

#include "Config.hpp"
#include "buffer.hpp"
#include "bufferContainer.hpp"
#include "bufferSend.hpp"

#include <cstddef>
#include <string>

/**
 * @class GnssRecStreamSend
 * @brief A bufferSend of record stream frames that sends each frame at its own length.
 * The buffer is sized for every slot running; each frame is sent as the bytes its header states
 * (gnssRecStream.hpp), and the far side's bufferRecv takes the shorter frames with
 * allow_short_frames. The receiver may be away for days while the stream is off, and must not hold
 * up a node that stops: see bufferSend::distrust_server.
 * @par buffers
 * @buffer buf record stream frames.
 * Every other key, and the metrics, are bufferSend's.
 */
class GnssRecStreamSend : public bufferSend {
public:
    GnssRecStreamSend(kotekan::Config& config, const std::string& unique_name,
                      kotekan::bufferContainer& buffer_container);

protected:
    size_t frame_send_bytes(int frame_id) override;

private:
    Buffer* _buf;
};

#endif // GNSS_REC_STREAM_SEND_HPP
