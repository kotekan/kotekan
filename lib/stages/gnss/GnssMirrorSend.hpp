/**
 * @file
 * @brief The mirror stream: GnssMirrorBand's mirror channels to a TCP stream of MIRR records.
 *  - GnssMirrorSend : public kotekan::Stage
 */

#ifndef GNSS_MIRROR_SEND_STAGE_HPP
#define GNSS_MIRROR_SEND_STAGE_HPP

#include "Config.hpp"          // for Config
#include "Stage.hpp"           // for Stage
#include "buffer.hpp"          // for Buffer
#include "bufferContainer.hpp" // for bufferContainer
#include "restServer.hpp"      // for connectionInstance

#include <condition_variable> // for condition_variable
#include <cstdint>            // for int64_t, uint8_t, uint32_t
#include <deque>              // for deque
#include <mutex>              // for mutex
#include <string>             // for string
#include <vector>             // for vector

/**
 * @class GnssMirrorSend
 * @brief Each frame of mirror channels with a GPS time, at 2 bits per component, to a TCP
 *        server as one MIRR record (gnss::mirr_record): the mirror stream to CHORD.
 *
 * A reader thread quantizes each frame as it fills; the stage's thread writes the records,
 * numbered per connection, each stamped with the host time it goes out. A frame without a GPS
 * time (GnssMirrorBand before set_clock) is dropped and counted. A send that fails or takes
 * over @c send_timeout_s closes the connection, which is retried every @c reconnect_time;
 * meanwhile the records are dropped and counted, and the input is never held back.
 *
 * @par REST
 * GET `<unique_name>/get_status`: the connection, counts, and lag_s, the newest record's last
 * sample's age in GPS time when it went out.
 *
 * @buffer in_buf GnssMirrorBand's out_buf.
 *     @buffer_format as GnssMirrorBand's out_buf
 *     @buffer_metadata GnssChanMetadata: the first sample's GPS time, ns
 *
 * @conf min_freq_id    Int. As GnssMirrorBand's.
 * @conf max_freq_id    Int. As GnssMirrorBand's.
 * @conf channel_hz     Double. As GnssMirrorBand's; 2 s must be whole channel samples.
 * @conf server_ip      String (default "127.0.0.1").
 * @conf server_port    Int (default 12090).
 * @conf reconnect_time Double (default 5). Seconds between connection attempts.
 * @conf send_timeout_s Double (default 0.25). A send slower than this closes the connection.
 * @conf queue_max      Int (default 16). Records held for the writer; the oldest beyond are
 *                      dropped.
 */
class GnssMirrorSend : public kotekan::Stage {
public:
    GnssMirrorSend(kotekan::Config& config, const std::string& unique_name,
                   kotekan::bufferContainer& buffer_container);
    ~GnssMirrorSend() override;
    void main_thread() override;

private:
    /// in_buf's frames to the queue, until the stage stops.
    void read_input();
    void get_status_callback(kotekan::connectionInstance& conn);
    bool try_connect();
    bool send_all(const std::vector<uint8_t>& bytes);
    void close_connection();

    /// A record waiting for the writer.
    struct Pending {
        std::vector<uint8_t> record;
        double t_last_gps; ///< its last sample's GPS time, s
    };

    Buffer* _in_buf;
    int _min_freq_id;
    size_t _n_chan;
    int64_t _period_ns;
    std::string _server_ip;
    int _server_port;
    double _reconnect_s, _send_timeout_s;
    size_t _queue_max;

    std::mutex _m; ///< guards everything below
    std::condition_variable _cv;
    std::deque<Pending> _queue;
    int _fd = -1;
    uint32_t _seq = 0;
    double _lag_s = -1;
    long long _n_records = 0, _n_bytes = 0, _n_no_clock = 0;
    long long _n_dropped_queue = 0, _n_dropped_down = 0, _n_connects = 0;
};

#endif // GNSS_MIRROR_SEND_STAGE_HPP
