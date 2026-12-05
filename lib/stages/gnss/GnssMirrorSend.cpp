#include "GnssMirrorSend.hpp"

#include "GnssChanMetadata.hpp" // for get_gnss_chan_metadata, metadata_is_gnss_chan
#include "StageFactory.hpp"     // for REGISTER_KOTEKAN_STAGE
#include "gnssMirrorRecord.hpp" // for mirr_record, mirr_stamp
#include "kotekanLogging.hpp"   // for FATAL_ERROR, INFO, WARN
#include "visUtil.hpp"          // for current_time

#include "json.hpp" // for json

#include <arpa/inet.h>   // for inet_pton, htons
#include <cerrno>        // for errno, EINPROGRESS, EINTR, ETIMEDOUT
#include <chrono>        // for duration
#include <cmath>         // for llround, fabs
#include <complex>       // for complex
#include <cstring>       // for strerror
#include <fcntl.h>       // for fcntl, F_GETFL, F_SETFL, O_NONBLOCK
#include <functional>    // for bind
#include <netinet/in.h>  // for sockaddr_in, IPPROTO_TCP
#include <netinet/tcp.h> // for TCP_NODELAY
#include <poll.h>        // for poll, pollfd, POLLOUT
#include <sys/socket.h>  // for socket, connect, send, setsockopt
#include <sys/time.h>    // for timeval
#include <thread>        // for thread
#include <unistd.h>      // for close

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;

REGISTER_KOTEKAN_STAGE(GnssMirrorSend);

namespace {
// Host UTC (Unix s) to GPS s: the GPS epoch, and GPS - UTC since 2017.
constexpr double GPS_EPOCH_UNIX_S = 315964800.0;
constexpr double GPS_UTC_S = 18.0;
} // namespace

GnssMirrorSend::GnssMirrorSend(Config& config, const std::string& unique_name,
                               bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&GnssMirrorSend::main_thread, this)) {
    _in_buf = get_buffer("in_buf");
    _in_buf->register_consumer(unique_name);
    if (!metadata_is_gnss_chan(_in_buf)) {
        FATAL_ERROR("GnssMirrorSend[{:s}]: in_buf needs a GnssChanMetadata pool", unique_name);
        return;
    }
    _min_freq_id = config.get<int>(unique_name, "min_freq_id");
    const int max_freq_id = config.get<int>(unique_name, "max_freq_id");
    const double channel_hz = config.get<double>(unique_name, "channel_hz");
    _period_ns = std::llround(1e9 / channel_hz);
    if (max_freq_id < _min_freq_id || _min_freq_id < 0 || max_freq_id > 65535
        || std::fabs(1e9 / channel_hz - (double)_period_ns) > 1e-6
        || 2'000'000'000 % _period_ns != 0) {
        FATAL_ERROR("GnssMirrorSend[{:s}]: the channels must be 16-bit freq_ids, and 2 s whole "
                    "channel samples of whole ns",
                    unique_name);
        return;
    }
    _n_chan = (size_t)(max_freq_id - _min_freq_id + 1);
    if (_in_buf->frame_size % (_n_chan * sizeof(std::complex<float>)) != 0) {
        FATAL_ERROR("GnssMirrorSend[{:s}]: in_buf frames are not whole samples of {:d} channels",
                    unique_name, _n_chan);
        return;
    }
    _server_ip = config.get_default<std::string>(unique_name, "server_ip", "127.0.0.1");
    _server_port = config.get_default<int>(unique_name, "server_port", 12090);
    _reconnect_s = config.get_default<double>(unique_name, "reconnect_time", 5.0);
    _send_timeout_s = config.get_default<double>(unique_name, "send_timeout_s", 0.25);
    _queue_max = (size_t)config.get_default<int>(unique_name, "queue_max", 16);

    kotekan::restServer::instance().register_get_callback(
        unique_name + "/get_status",
        std::bind(&GnssMirrorSend::get_status_callback, this, std::placeholders::_1));
}

GnssMirrorSend::~GnssMirrorSend() {
    kotekan::restServer::instance().remove_get_callback(unique_name + "/get_status");
    close_connection();
}

void GnssMirrorSend::read_input() {
    const size_t n_samp = _in_buf->frame_size / (_n_chan * sizeof(std::complex<float>));
    int id = 0;
    while (!stop_thread) {
        const auto* frame =
            (const std::complex<float>*)_in_buf->wait_for_full_frame(unique_name, id);
        if (frame == nullptr)
            break;
        const int64_t gpst = get_gnss_chan_metadata(_in_buf, id)->sample_seq;
        if (gpst < 0) {
            std::lock_guard<std::mutex> lk(_m);
            ++_n_no_clock;
        } else {
            Pending p{gnss::mirr_record(gpst, _period_ns, (uint16_t)_min_freq_id,
                                        (uint16_t)_n_chan, (uint32_t)n_samp, frame),
                      (double)(gpst + (int64_t)(n_samp - 1) * _period_ns) * 1e-9};
            std::lock_guard<std::mutex> lk(_m);
            if (_queue.size() >= _queue_max) {
                _queue.pop_front();
                ++_n_dropped_queue;
            }
            _queue.push_back(std::move(p));
        }
        _cv.notify_one();
        _in_buf->mark_frame_empty(unique_name, id);
        id = (id + 1) % _in_buf->num_frames;
    }
}

bool GnssMirrorSend::try_connect() {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0)
        return false;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)_server_port);
    if (inet_pton(AF_INET, _server_ip.c_str(), &addr.sin_addr) != 1)
        FATAL_ERROR("GnssMirrorSend[{:s}]: server_ip '{:s}' is not an IPv4 address", unique_name,
                    _server_ip);
    // A non-blocking connect, so that an unreachable server holds the writer for at most the
    // send timeout.
    const int flags = fcntl(fd, F_GETFL, 0);
    fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    int rc = connect(fd, (sockaddr*)&addr, sizeof(addr));
    if (rc < 0 && errno == EINPROGRESS) {
        pollfd pfd{fd, POLLOUT, 0};
        int err = ETIMEDOUT;
        socklen_t len = sizeof(err);
        if (poll(&pfd, 1, (int)(_send_timeout_s * 1000.0)) == 1)
            getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len);
        rc = err == 0 ? 0 : -1;
        errno = err; // the connect's own error, for the caller's log
    }
    if (rc < 0) {
        close(fd);
        return false;
    }
    fcntl(fd, F_SETFL, flags);
    timeval tv{(time_t)_send_timeout_s,
               (suseconds_t)((_send_timeout_s - (double)(time_t)_send_timeout_s) * 1e6)};
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    _fd = fd;
    _seq = 0;
    return true;
}

bool GnssMirrorSend::send_all(const std::vector<uint8_t>& bytes) {
    size_t sent = 0;
    while (sent < bytes.size()) {
        const ssize_t n = send(_fd, bytes.data() + sent, bytes.size() - sent, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            return false;
        sent += (size_t)n;
    }
    return true;
}

void GnssMirrorSend::close_connection() {
    if (_fd >= 0)
        close(_fd);
    _fd = -1;
}

void GnssMirrorSend::main_thread() {
    std::thread reader(&GnssMirrorSend::read_input, this);

    double t_retry = 0.0;
    long long n_fail = 0;
    while (!stop_thread) {
        if (_fd < 0 && current_time() >= t_retry) {
            if (try_connect()) {
                INFO("GnssMirrorSend[{:s}]: connected to {:s}:{:d}", unique_name, _server_ip,
                     _server_port);
                std::lock_guard<std::mutex> lk(_m);
                ++_n_connects;
                n_fail = 0;
            } else {
                if (n_fail++ % 60 == 0)
                    WARN("GnssMirrorSend[{:s}]: {:s}:{:d} unreachable ({:s}); dropping records "
                         "until it answers",
                         unique_name, _server_ip, _server_port, std::strerror(errno));
                t_retry = current_time() + _reconnect_s;
            }
        }
        std::deque<Pending> batch;
        {
            std::unique_lock<std::mutex> lk(_m);
            _cv.wait_for(lk, std::chrono::duration<double>(0.1),
                         [this] { return !_queue.empty() || stop_thread; });
            batch.swap(_queue);
        }
        bool ok = true;
        for (Pending& p : batch) {
            if (_fd < 0 || !ok) {
                std::lock_guard<std::mutex> lk(_m);
                ++_n_dropped_down;
                continue;
            }
            const double t_out = current_time();
            gnss::mirr_stamp(p.record, _seq, t_out);
            ok = send_all(p.record);
            if (ok) {
                std::lock_guard<std::mutex> lk(_m);
                ++_seq;
                ++_n_records;
                _n_bytes += (long long)p.record.size();
                _lag_s = t_out - GPS_EPOCH_UNIX_S + GPS_UTC_S - p.t_last_gps;
            }
        }
        if (_fd >= 0 && !ok) {
            WARN("GnssMirrorSend[{:s}]: send to {:s}:{:d} failed ({:s}); reconnecting",
                 unique_name, _server_ip, _server_port, std::strerror(errno));
            std::lock_guard<std::mutex> lk(_m);
            close_connection();
            t_retry = current_time() + _reconnect_s;
        }
    }
    reader.join();
}

void GnssMirrorSend::get_status_callback(kotekan::connectionInstance& conn) {
    nlohmann::json out;
    {
        std::lock_guard<std::mutex> lk(_m);
        out["server"] = _server_ip + ":" + std::to_string(_server_port);
        out["connected"] = _fd >= 0;
        out["connects"] = _n_connects;
        out["seq"] = _seq;
        out["records"] = _n_records;
        out["bytes"] = _n_bytes;
        out["no_clock"] = _n_no_clock;
        out["dropped_queue"] = _n_dropped_queue;
        out["dropped_down"] = _n_dropped_down;
        out["lag_s"] = _lag_s;
    }
    conn.send_json_reply(out);
}
