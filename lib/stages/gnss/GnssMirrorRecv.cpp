#include "GnssMirrorRecv.hpp"

#include "StageFactory.hpp"   // for REGISTER_KOTEKAN_STAGE
#include "Telescope.hpp"      // for Telescope
#include "gnssMirrorFeed.hpp" // for Board, parse_mirr, parse_mphs, Grid
#include "kotekanLogging.hpp" // for FATAL_ERROR, INFO, WARN

#include <arpa/inet.h>  // for inet_pton, htons
#include <cerrno>       // for errno, EINPROGRESS, EINTR, ETIMEDOUT
#include <chrono>       // for system_clock, duration
#include <fcntl.h>      // for fcntl, F_GETFL, F_SETFL, O_NONBLOCK
#include <functional>   // for bind
#include <netinet/in.h> // for sockaddr_in
#include <poll.h>       // for poll, pollfd, POLLIN, POLLOUT
#include <sys/socket.h> // for socket, connect, recv, getsockopt
#include <thread>       // for thread, sleep_for
#include <unistd.h>     // for close

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;
namespace mir = gnss::mirror;

REGISTER_KOTEKAN_STAGE(GnssMirrorRecv);

namespace {
/// Larger than any record the sender makes (a MIRR of 211 channels is 330,689 B).
constexpr uint32_t MAX_RECORD = 16u << 20;
} // namespace

GnssMirrorRecv::GnssMirrorRecv(Config& config, const std::string& unique_name,
                               bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&GnssMirrorRecv::main_thread, this)) {
    _relay_host = config.get<std::string>(unique_name, "relay_host");
    _mirr_port = config.get_default<int>(unique_name, "mirr_port", 12092);
    _mphs_port = config.get_default<int>(unique_name, "mphs_port", 12093);
    _fids = config.get<std::vector<int>>(unique_name, "freq_ids");
    _tau_ns = config.get<int64_t>(unique_name, "tau_ns");
    _leap_s = config.get_default<int>(unique_name, "leap_s", 18);
    _frame0_unix_ns = config.get_default<int64_t>(unique_name, "frame0_unix_ns", 0);
    _tol_ns = config.get_default<int64_t>(unique_name, "grid_tol_ns", 200);
    _cap_log2 = config.get_default<int>(unique_name, "capacity_log2", 18);
    _reconnect_s = config.get_default<double>(unique_name, "reconnect_time", 5.0);
    _timeout_s = config.get_default<double>(unique_name, "recv_timeout_s", 5.0);
    in_addr probe{};
    if (inet_pton(AF_INET, _relay_host.c_str(), &probe) != 1)
        FATAL_ERROR("GnssMirrorRecv[{:s}]: relay_host '{:s}' is not an IPv4 address", unique_name,
                    _relay_host);
    if (_fids.empty() || _cap_log2 < 14 || _cap_log2 > 24)
        FATAL_ERROR("GnssMirrorRecv[{:s}]: needs freq_ids and capacity_log2 in [14, 24]",
                    unique_name);
    if (_frame0_unix_ns == 0) {
        const auto& tel = Telescope::instance();
        if (!tel.gps_time_enabled())
            FATAL_ERROR("GnssMirrorRecv[{:s}]: the telescope has no GPS time and frame0_unix_ns "
                        "is not set: the mirror's GPS times cannot be placed",
                        unique_name);
        _frame0_unix_ns = tel.to_time_ns(0);
    }
    configure_board(_tau_ns);

    kotekan::restServer::instance().register_get_callback(
        unique_name + "/get_status",
        std::bind(&GnssMirrorRecv::get_status_callback, this, std::placeholders::_1));
    kotekan::restServer::instance().register_post_callback(
        unique_name + "/set_tau", std::bind(&GnssMirrorRecv::set_tau_callback, this,
                                            std::placeholders::_1, std::placeholders::_2));
}

GnssMirrorRecv::~GnssMirrorRecv() {
    kotekan::restServer::instance().remove_get_callback(unique_name + "/get_status");
    kotekan::restServer::instance().remove_json_callback(unique_name + "/set_tau");
}

void GnssMirrorRecv::configure_board(int64_t tau_ns) {
    const mir::Grid g = mir::Grid::from_unix(_frame0_unix_ns, _leap_s, tau_ns);
    mir::Board::instance().configure(g, _fids, _cap_log2);
    INFO("GnssMirrorRecv[{:s}]: {:d} channels, frame0 {:d} ns UTC, tau {:d} ns: grid {:d} ns past "
         "the even GPS seconds",
         unique_name, _fids.size(), _frame0_unix_ns, tau_ns, g.offset_ns());
}

double GnssMirrorRecv::gps_now_s() const {
    const double unix_s =
        std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    return unix_s - (double)mir::GPS_EPOCH_UNIX_S + _leap_s;
}

int GnssMirrorRecv::try_connect(int port) {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0)
        return -1;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, _relay_host.c_str(), &addr.sin_addr);
    // Non-blocking, so an unreachable relay holds the thread for at most the timeout.
    const int flags = fcntl(fd, F_GETFL, 0);
    fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    int rc = connect(fd, (sockaddr*)&addr, sizeof(addr));
    if (rc < 0 && errno == EINPROGRESS) {
        pollfd pfd{fd, POLLOUT, 0};
        int err = ETIMEDOUT;
        socklen_t len = sizeof(err);
        if (poll(&pfd, 1, (int)(_timeout_s * 1000.0)) == 1)
            getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len);
        rc = err == 0 ? 0 : -1;
    }
    if (rc < 0) {
        close(fd);
        return -1;
    }
    return fd; // left non-blocking: read_all polls
}

bool GnssMirrorRecv::read_all(int fd, uint8_t* p, size_t n) {
    size_t got = 0;
    while (got < n) {
        if (stop_thread)
            return false;
        pollfd pfd{fd, POLLIN, 0};
        const int pr = poll(&pfd, 1, (int)(_timeout_s * 1000.0));
        if (pr == 0)
            return false; // silent too long
        if (pr < 0) {
            if (errno == EINTR)
                continue;
            return false;
        }
        const ssize_t r = recv(fd, p + got, n - got, 0);
        if (r == 0)
            return false;
        if (r < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)
                continue;
            return false;
        }
        got += (size_t)r;
    }
    return true;
}

void GnssMirrorRecv::run_stream(int port, bool mirr) {
    const char* what = mirr ? "MIRR" : "MPHS";
    std::vector<uint8_t> rec;
    while (!stop_thread) {
        const int fd = try_connect(port);
        if (fd < 0) {
            std::this_thread::sleep_for(std::chrono::duration<double>(_reconnect_s));
            continue;
        }
        {
            std::lock_guard<std::mutex> lk(_m);
            Stream& s = mirr ? _mirr : _mphs;
            s.connected = true;
            ++s.connects;
        }
        INFO("GnssMirrorRecv[{:s}]: {:s} connected to {:s}:{:d}", unique_name, what, _relay_host,
             port);
        std::string why;
        while (!stop_thread) {
            uint8_t lp[4];
            if (!read_all(fd, lp, 4)) {
                why = "read";
                break;
            }
            const uint32_t len = mir::rd<uint32_t>(lp);
            if (len < 8 || len > MAX_RECORD) {
                why = "length " + std::to_string(len);
                break;
            }
            rec.resize(4 + (size_t)len);
            std::copy(lp, lp + 4, rec.begin());
            if (!read_all(fd, rec.data() + 4, len)) {
                why = "read";
                break;
            }
            int64_t resid = 0;
            std::string bad;
            double lag = -1;
            if (mirr) {
                mir::MirrHead h;
                bad = mir::parse_mirr(rec.data(), rec.size(), h);
                if (bad.empty()) {
                    if (mir::Board::instance().insert(rec.data(), h, _tol_ns, &bad, &resid) < 0
                        && bad.empty())
                        bad = "refused";
                    lag = gps_now_s()
                          - (double)(h.gpst_ns() + (int64_t)h.n_samp * mir::HOP_NS) * 1e-9;
                    std::lock_guard<std::mutex> lk(_m);
                    _last_resid = resid;
                    _last_offset_ns = h.offset_ns;
                }
            } else {
                mir::Model m;
                bad = mir::parse_mphs(rec.data(), rec.size(), m);
                if (bad.empty() && m.prn != 0) {
                    mir::Board::instance().set_model(m);
                    lag = gps_now_s() - (double)m.t_ns() * 1e-9;
                    std::lock_guard<std::mutex> lk(_m);
                    _model_t[m.prn] = m.t_ns();
                }
            }
            std::lock_guard<std::mutex> lk(_m);
            Stream& s = mirr ? _mirr : _mphs;
            s.bytes += (long long)rec.size();
            if (!bad.empty()) {
                // "off grid by N ns" counts under one reason
                ++s.refused[bad.rfind("off grid", 0) == 0 ? std::string("off grid") : bad];
                // a malformed record means the byte stream is lost
                if (bad == "magic" || bad.rfind("version", 0) == 0 || bad.rfind("length", 0) == 0
                    || bad.rfind("short", 0) == 0) {
                    why = bad;
                    break;
                }
            } else {
                ++s.records;
                if (lag >= 0)
                    s.lag_s = lag;
            }
        }
        close(fd);
        {
            std::lock_guard<std::mutex> lk(_m);
            (mirr ? _mirr : _mphs).connected = false;
        }
        if (!stop_thread) {
            WARN("GnssMirrorRecv[{:s}]: {:s} connection closed ({:s}); retrying", unique_name, what,
                 why);
            std::this_thread::sleep_for(std::chrono::duration<double>(_reconnect_s));
        }
    }
}

void GnssMirrorRecv::main_thread() {
    std::thread a(&GnssMirrorRecv::run_stream, this, _mirr_port, true);
    std::thread b(&GnssMirrorRecv::run_stream, this, _mphs_port, false);
    a.join();
    b.join();
}

void GnssMirrorRecv::get_status_callback(kotekan::connectionInstance& conn) {
    const mir::Grid g = mir::Board::instance().grid();
    const int64_t newest = mir::Board::instance().newest_hop();
    const double now = gps_now_s();
    std::lock_guard<std::mutex> lk(_m);
    auto stream = [](const Stream& s) {
        return nlohmann::json{{"connected", s.connected}, {"connects", s.connects},
                              {"records", s.records},     {"bytes", s.bytes},
                              {"refused", s.refused},     {"lag_s", s.lag_s}};
    };
    nlohmann::json sats = nlohmann::json::array();
    for (const auto& kv : _model_t)
        sats.push_back({{"prn", kv.first}, {"age_s", now - (double)kv.second * 1e-9}});
    conn.send_json_reply({{"mirr", stream(_mirr)},
                          {"mphs", stream(_mphs)},
                          {"tau_ns", _tau_ns},
                          {"grid_offset_ns", g.offset_ns()},
                          {"record_offset_ns", _last_offset_ns},
                          {"last_resid_ns", _last_resid},
                          {"newest_hop", newest},
                          {"models", sats}});
}

void GnssMirrorRecv::set_tau_callback(kotekan::connectionInstance& conn, nlohmann::json& request) {
    int64_t tau;
    try {
        tau = request.at("tau_ns").get<int64_t>();
    } catch (std::exception& e) {
        conn.send_error(std::string("set_tau: ") + e.what(), kotekan::HTTP_RESPONSE::BAD_REQUEST);
        return;
    }
    configure_board(tau);
    {
        std::lock_guard<std::mutex> lk(_m);
        _tau_ns = tau;
        _model_t.clear();
    }
    conn.send_json_reply({{"tau_ns", tau}});
}
