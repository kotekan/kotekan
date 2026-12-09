/**
 * @file
 * @brief The W dump stream (WBIT records) onto gnss::pw::Board.
 *  - GnssPwRecv : public kotekan::Stage
 */

#ifndef GNSS_PW_RECV_STAGE_HPP
#define GNSS_PW_RECV_STAGE_HPP

#include "Config.hpp"          // for Config
#include "Stage.hpp"           // for Stage
#include "bufferContainer.hpp" // for bufferContainer
#include "restServer.hpp"      // for connectionInstance

#include <map>
#include <mutex>
#include <stdint.h>
#include <string>

/**
 * @class GnssPwRecv
 * @brief A TCP connection to the relay's WBIT port: each GPS satellite's W dumps (the
 *        independent receiver's voltage with the carrier and P wiped, summed over each W bit)
 *        onto gnss::pw::Board, from which the GPS_L2PW rows of cudaGnssInject build the
 *        semi-codeless P(Y) replica. No buffers.
 *
 * The dumps are indexed in each satellite's own code time (gnssPwRecord.hpp), so the stage
 * needs no clock: it checks a record's form and passes it on. A connection that breaks, sends a
 * malformed record or is silent for @c recv_timeout_s is closed and retried every
 * @c reconnect_time.
 *
 * @conf relay_host     String. The relay's IPv4 address.
 * @conf wbit_port      Int (default 12095). The relay's WBIT port.
 * @conf leap_s         Int (default 18). GPS - UTC, s (for the reported lag only).
 * @conf reconnect_time Double (default 5). Seconds between connection attempts.
 * @conf recv_timeout_s Double (default 5). A connection silent this long is closed.
 *
 * @par REST
 * GET `<unique_name>/get_status`: the connection, records, bytes, refusals by reason, lag_s
 * (GPS time now less the newest record's sending time), and per satellite its records, newest
 * dump index, axis and the age of its newest record.
 */
class GnssPwRecv : public kotekan::Stage {
public:
    GnssPwRecv(kotekan::Config& config, const std::string& unique_name,
               kotekan::bufferContainer& buffer_container);
    ~GnssPwRecv() override;
    void main_thread() override;

private:
    /// Read exactly @p n bytes; false on a close, an error or the timeout.
    bool read_all(int fd, uint8_t* p, size_t n);
    int try_connect();
    double gps_now_s() const;
    void get_status_callback(kotekan::connectionInstance& conn);

    std::string _relay_host;
    int _port = 12095, _leap_s = 18;
    double _reconnect_s = 5.0, _timeout_s = 5.0;

    std::mutex _m;
    bool _connected = false;
    long long _records = 0, _bytes = 0, _connects = 0;
    std::map<std::string, long long> _refused;
    double _lag_s = -1;
    std::map<int, double> _last_t; ///< PRN -> its newest record's sending time, GPS s
};

#endif
