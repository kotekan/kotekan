#include "GnssPwRecv.hpp"

#include "StageFactory.hpp"   // for REGISTER_KOTEKAN_STAGE
#include "gnssPwBoard.hpp"    // for Board
#include "gnssPwRecord.hpp"   // for parse_wbit, wbit_dumps
#include "kotekanLogging.hpp" // for FATAL_ERROR, INFO, WARN

#include <arpa/inet.h>  // for inet_pton, htons
#include <cerrno>       // for errno, EINPROGRESS, EINTR, ETIMEDOUT
#include <chrono>       // for system_clock, duration
#include <fcntl.h>      // for fcntl, F_GETFL, F_SETFL, O_NONBLOCK
#include <functional>   // for bind
#include <netinet/in.h> // for sockaddr_in
#include <poll.h>       // for poll, pollfd, POLLIN, POLLOUT
#include <sys/socket.h> // for socket, connect, recv, getsockopt
#include <thread>       // for sleep_for
#include <unistd.h>     // for close
#include <vector>

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;
namespace pw = gnss::pw;

REGISTER_KOTEKAN_STAGE(GnssPwRecv);

namespace {
/// Larger than any record the sender makes (15 ms of dumps is 7 kB).
constexpr uint32_t MAX_RECORD = 1u << 20;
constexpr double GPS_EPOCH_UNIX_S = 315964800.0;
} // namespace

GnssPwRecv::GnssPwRecv(Config& config, const std::string& unique_name,
                       bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&GnssPwRecv::main_thread, this)) {
    _relay_host = config.get<std::string>(unique_name, "relay_host");
    _port = config.get_default<int>(unique_name, "wbit_port", 12095);
    _leap_s = config.get_default<int>(unique_name, "leap_s", 18);
    _reconnect_s = config.get_default<double>(unique_name, "reconnect_time", 5.0);
    _timeout_s = config.get_default<double>(unique_name, "recv_timeout_s", 5.0);
    in_addr probe{};
    if (inet_pton(AF_INET, _relay_host.c_str(), &probe) != 1)
        FATAL_ERROR("GnssPwRecv[{:s}]: relay_host '{:s}' is not an IPv4 address", unique_name,
                    _relay_host);
    kotekan::restServer::instance().register_get_callback(
        unique_name + "/get_status",
        std::bind(&GnssPwRecv::get_status_callback, this, std::placeholders::_1));
}

GnssPwRecv::~GnssPwRecv() {
    kotekan::restServer::instance().remove_get_callback(unique_name + "/get_status");
}

double GnssPwRecv::gps_now_s() const {
    const double unix_s =
        std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    return unix_s - GPS_EPOCH_UNIX_S + _leap_s;
}

int GnssPwRecv::try_connect() {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0)
        return -1;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)_port);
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

bool GnssPwRecv::read_all(int fd, uint8_t* p, size_t n) {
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

void GnssPwRecv::main_thread() {
    std::vector<uint8_t> rec;
    std::vector<int8_t> di, dq;
    while (!stop_thread) {
        const int fd = try_connect();
        if (fd < 0) {
            std::this_thread::sleep_for(std::chrono::duration<double>(_reconnect_s));
            continue;
        }
        {
            std::lock_guard<std::mutex> lk(_m);
            _connected = true;
            ++_connects;
        }
        INFO("GnssPwRecv[{:s}]: connected to {:s}:{:d}", unique_name, _relay_host, _port);
        std::string why = "closed";
        while (!stop_thread) {
            uint8_t lenb[4];
            if (!read_all(fd, lenb, 4))
                break;
            uint32_t len;
            std::memcpy(&len, lenb, 4);
            if (len < 8 || len > MAX_RECORD) {
                why = "length " + std::to_string(len);
                break;
            }
            rec.resize(len);
            if (!read_all(fd, rec.data(), len))
                break;
            pw::WbitHead h;
            std::string bad = pw::parse_wbit(rec.data(), rec.size(), h);
            if (bad.empty()
                && (h.n_chips != pw::W_CHIPS || h.prn < 1 || h.prn > pw::Board::MAX_PRN))
                bad = h.n_chips != pw::W_CHIPS ? "dump length" : "prn";
            if (bad.empty() && (h.j0 < 0 || h.j0 + (int64_t)h.n_samp > pw::W_PER_WEEK))
                bad = "outside the week";
            if (bad.empty()) {
                pw::wbit_dumps(rec.data(), h, di, dq);
                pw::Board::instance().push(h.prn, h.j0, di.data(), dq.data(), di.size(),
                                           h.axis_cycles);
            }
            std::lock_guard<std::mutex> lk(_m);
            _bytes += (long long)rec.size();
            if (!bad.empty()) {
                ++_refused[bad.rfind("length", 0) == 0 ? std::string("length") : bad];
                // a malformed record means the byte stream is lost
                if (bad == "magic" || bad == "short" || bad.rfind("version", 0) == 0
                    || bad.rfind("length", 0) == 0) {
                    why = bad;
                    break;
                }
            } else {
                ++_records;
                _lag_s = gps_now_s() - h.t_out;
                _last_t[h.prn] = h.t_out;
            }
        }
        close(fd);
        {
            std::lock_guard<std::mutex> lk(_m);
            _connected = false;
        }
        if (!stop_thread) {
            WARN("GnssPwRecv[{:s}]: connection closed ({:s}); retrying", unique_name, why);
            std::this_thread::sleep_for(std::chrono::duration<double>(_reconnect_s));
        }
    }
}

void GnssPwRecv::get_status_callback(kotekan::connectionInstance& conn) {
    const double now = gps_now_s();
    std::lock_guard<std::mutex> lk(_m);
    nlohmann::json sats = nlohmann::json::array();
    for (const auto& kv : _last_t) {
        int64_t newest;
        uint64_t records;
        float axis;
        pw::Board::instance().status(kv.first, newest, records, axis);
        sats.push_back({{"prn", kv.first},
                        {"records", records},
                        {"newest_dump", newest},
                        {"axis_cycles", axis},
                        {"age_s", now - kv.second}});
    }
    conn.send_json_reply({{"connected", _connected},
                          {"connects", _connects},
                          {"records", _records},
                          {"bytes", _bytes},
                          {"refused", _refused},
                          {"lag_s", _lag_s},
                          {"satellites", sats}});
}
