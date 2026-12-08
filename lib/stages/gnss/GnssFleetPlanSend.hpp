#ifndef GNSS_FLEET_PLAN_SEND_HPP
#define GNSS_FLEET_PLAN_SEND_HPP

#include "Config.hpp"
#include "buffer.hpp"
#include "bufferContainer.hpp"
#include "bufferSend.hpp"

#include <cstddef>
#include <string>

/**
 * @class GnssFleetPlanSend
 * @brief A bufferSend of fleet lane plan frames that sends each frame at its own length.
 * A report or plan buffer (gnssFleetPlan.hpp) is sized for the most lanes a frame may hold;
 * each frame is sent as the bytes its header counts, and the far side's bufferRecv takes the
 * shorter frames with allow_short_frames. A frame that is neither is sent whole.
 * @par buffers
 * @buffer buf report or plan frames.
 * Every other key, and the metrics, are bufferSend's.
 */
class GnssFleetPlanSend : public bufferSend {
public:
    GnssFleetPlanSend(kotekan::Config& config, const std::string& unique_name,
                      kotekan::bufferContainer& buffer_container);

protected:
    size_t frame_send_bytes(int frame_id) override;

private:
    Buffer* _buf;
};

#endif // GNSS_FLEET_PLAN_SEND_HPP
