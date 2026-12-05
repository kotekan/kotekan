/**
 * @file
 * @brief The mirror stream into a node: MIRR and MPHS records from the relay onto the
 *        process-wide gnss::mirror::Board.
 *  - GnssMirrorRecv : public kotekan::Stage
 */

#ifndef GNSS_MIRROR_RECV_STAGE_HPP
#define GNSS_MIRROR_RECV_STAGE_HPP

#include "Config.hpp"          // for Config
#include "Stage.hpp"           // for Stage
#include "bufferContainer.hpp" // for bufferContainer
#include "restServer.hpp"      // for connectionInstance

#include "json.hpp" // for json

#include <atomic>  // for atomic
#include <cstdint> // for int64_t
#include <map>     // for map
#include <mutex>   // for mutex
#include <string>  // for string
#include <vector>  // for vector

/**
 * @class GnssMirrorRecv
 * @brief Two TCP connections to the mirror relay, one carrying MIRR records (the mirror
 *        channels at 2 bits), one MPHS records (each satellite's rotation), onto
 *        gnss::mirror::Board for the GPU halves' mirror injectors. No buffers.
 *
 * The board keeps @c freq_ids by channel sample (hop) on the F-engine's grid in GPS time at the
 * array, hop n at frame0 + n x 5120 ns + @c tau_ns (gnssMirrorFeed.hpp). frame0 is the
 * telescope's time of sample 0 unless @c frame0_unix_ns is set. A record off that grid by more
 * than @c grid_tol_ns is refused and counted: the sender is on another F-engine start or tau.
 * A connection that breaks, sends a malformed record or is silent for @c recv_timeout_s is
 * closed and retried every @c reconnect_time.
 *
 * @conf relay_host     String. The relay's IPv4 address.
 * @conf mirr_port      Int (default 12092). The relay's MIRR port.
 * @conf mphs_port      Int (default 12093). The relay's MPHS port.
 * @conf freq_ids       Int list. The channels to keep (this node's mirror channels).
 * @conf tau_ns         Int. The array's receiver clock, ns (the broker's PVT; 14820 on
 *                      2026-12-04).
 * @conf leap_s         Int (default 18). GPS - UTC, s.
 * @conf frame0_unix_ns Int (default 0: the telescope's). Sample 0's UTC Unix time, ns.
 * @conf grid_tol_ns    Int (default 50). Largest accepted distance of a record from the grid.
 *                      The sender places its samples to ~10 ns; a tau 5000 ns off reads as
 *                      -120 ns (mod 5120), so a wider gate would pass a wrong tau.
 * @conf capacity_log2  Int (default 18). The board keeps 2^capacity_log2 hops (1.34 s).
 * @conf reconnect_time Double (default 5). Seconds between connection attempts.
 * @conf recv_timeout_s Double (default 5). A connection silent this long is closed.
 *
 * @par REST
 * GET `<unique_name>/get_status`: per stream the connection, records, bytes, refusals by
 * reason, and lag_s (GPS time now less the newest record's last sample, or its model time);
 * the grid's offset_ns past the even GPS seconds against the records', the last residual,
 * newest_hop, and the satellites with models.
 * POST `<unique_name>/set_tau`: {"tau_ns": N}, a new receiver clock; the board starts empty.
 * tau +- 5120 ns keeps the grid and moves every template by one hop: the whole-hop part of tau,
 * which no phase slope across channels can see, is found by trying those at commissioning.
 */
class GnssMirrorRecv : public kotekan::Stage {
public:
    GnssMirrorRecv(kotekan::Config& config, const std::string& unique_name,
                   kotekan::bufferContainer& buffer_container);
    ~GnssMirrorRecv() override;
    void main_thread() override;

private:
    /// One connection's counters; guarded by _m.
    struct Stream {
        bool connected = false;
        long long records = 0, bytes = 0, connects = 0;
        std::map<std::string, long long> refused;
        double lag_s = -1;
    };

    /// Connect to @p port and read its records until the stage stops.
    void run_stream(int port, bool mirr);
    /// Read exactly @p n bytes; false on a close, an error or the timeout.
    bool read_all(int fd, uint8_t* p, size_t n);
    int try_connect(int port);
    void configure_board(int64_t tau_ns);
    double gps_now_s() const;
    void get_status_callback(kotekan::connectionInstance& conn);
    void set_tau_callback(kotekan::connectionInstance& conn, nlohmann::json& request);

    std::string _relay_host;
    int _mirr_port, _mphs_port;
    std::vector<int> _fids;
    int _leap_s;
    int64_t _frame0_unix_ns;
    int64_t _tol_ns;
    int _cap_log2;
    double _reconnect_s, _timeout_s;

    std::mutex _m; ///< guards everything below
    Stream _mirr, _mphs;
    int64_t _tau_ns;
    int64_t _last_resid = 0, _last_offset_ns = -1;
    std::map<int, int64_t> _model_t; ///< newest model time per PRN, GPS ns
};

#endif // GNSS_MIRROR_RECV_STAGE_HPP
