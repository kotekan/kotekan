#include "GnssTelemGather.hpp"

#include "StageFactory.hpp"
#include "gnssTelem.hpp"
#include "kotekanLogging.hpp"
#include "visUtil.hpp" // for frameID, current_time

#include "json.hpp"

#include <algorithm> // for std::remove
#include <arpa/inet.h>
#include <cerrno>
#include <cstring>
#include <functional>
#include <linux/sockios.h> // for SIOCOUTQ
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>
#include <utility> // for std::pair

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;

REGISTER_KOTEKAN_STAGE(GnssTelemGather);

GnssTelemGather::GnssTelemGather(Config& config, const std::string& unique_name,
                                 bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&GnssTelemGather::main_thread, this)) {
    in_buf = get_buffer("in_buf");
    in_buf->register_consumer(unique_name);

    _serve_host = config.get_default<std::string>(unique_name, "serve_host", "127.0.0.1");
    _serve_port = config.get_default<int>(unique_name, "serve_port", 11061);
    _stale_after_s = config.get_default<double>(unique_name, "stale_after_s", 5.0);
    if (_stale_after_s <= 0.0) {
        FATAL_ERROR("GnssTelemGather[{:s}]: stale_after_s {:g} must be > 0", unique_name,
                    _stale_after_s);
        return;
    }
    _send_deadline_ms = config.get_default<int>(unique_name, "send_deadline_ms", 200);
    if (_send_deadline_ms <= 0) {
        FATAL_ERROR("GnssTelemGather[{:s}]: send_deadline_ms {:d} must be > 0", unique_name,
                    _send_deadline_ms);
        return;
    }

    kotekan::restServer::instance().register_get_callback(
        unique_name + "/get_stats",
        std::bind(&GnssTelemGather::stats_callback, this, std::placeholders::_1));
}

GnssTelemGather::~GnssTelemGather() {
    // The accept thread polls _listen_fd: shutdown() wakes that poll, and the fd is closed
    // only after the join, so the thread never sees a closed or reused descriptor.
    _accepting = false;
    if (_listen_fd >= 0)
        ::shutdown(_listen_fd, SHUT_RDWR);
    if (_accept_thread.joinable())
        _accept_thread.join();
    if (_listen_fd >= 0) {
        ::close(_listen_fd);
        _listen_fd = -1;
    }
    std::lock_guard<std::mutex> lk(_client_mtx);
    for (int fd : _clients)
        ::close(fd);
    _clients.clear();
}

void GnssTelemGather::accept_loop() {
    while (_accepting && !stop_thread) {
        struct pollfd pfd = {_listen_fd, POLLIN, 0};
        const int r = ::poll(&pfd, 1, 500);
        if (r <= 0)
            continue;
        struct sockaddr_in peer;
        socklen_t len = sizeof(peer);
        const int fd = ::accept(_listen_fd, (struct sockaddr*)&peer, &len);
        if (fd < 0)
            continue;
        int one = 1;
        // Each frame should go out as soon as it is written; Nagle would only add latency.
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        {
            std::lock_guard<std::mutex> lk(_client_mtx);
            _clients.push_back(fd);
        }
        INFO("GnssTelemGather[{:s}]: client connected from {:s} (fd {:d})", unique_name,
             inet_ntoa(peer.sin_addr), fd);
    }
}

/// The kernel's view of a connection, for the log line of a dropped client. Segments in flight mean
/// that the peer's kernel has not acknowledged data (a TCP stall); none, with bytes queued, that
/// the peer's window is closed (the client stopped reading). The timer backs off in both cases.
static std::string tcp_state(int fd) {
    struct tcp_info ti;
    std::memset(&ti, 0, sizeof(ti));
    socklen_t len = sizeof(ti);
    int queued = -1;
    if (::getsockopt(fd, IPPROTO_TCP, TCP_INFO, &ti, &len) != 0 || ::ioctl(fd, SIOCOUTQ, &queued))
        return "unknown";
    return fmt::format(
        "state {:d}, {:d} B queued, {:d} segment(s) in flight, {:d} lost, {:d} window "
        "probe(s), backoff {:d}, rto {:d} us, last ack {:d} ms ago",
        (int)ti.tcpi_state, queued, ti.tcpi_unacked, ti.tcpi_lost, (int)ti.tcpi_probes,
        (int)ti.tcpi_backoff, ti.tcpi_rto, ti.tcpi_last_ack_recv);
}

bool GnssTelemGather::send_all(int fd, const uint8_t* p, size_t n, double deadline) {
    size_t sent = 0;
    while (sent < n) {
        const ssize_t w = ::send(fd, p + sent, n - sent, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (w > 0) {
            sent += (size_t)w;
            continue;
        }
        if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            const double left = deadline - current_time();
            if (left <= 0.0)
                return false; // too slow: the caller drops the client rather than half-write
            struct pollfd pfd = {fd, POLLOUT, 0};
            if (::poll(&pfd, 1, (int)(1e3 * left) + 1) <= 0)
                return false;
            continue;
        }
        return false; // peer closed, or a real error
    }
    return true;
}

void GnssTelemGather::broadcast(const uint8_t* frame, size_t n) {
    std::vector<std::pair<int, std::string>> dead;
    {
        std::lock_guard<std::mutex> lk(_client_mtx);
        if (_clients.empty())
            return;
        const uint32_t len = (uint32_t)n;
        double t0 = current_time();
        for (int fd : _clients) {
            const double deadline = t0 + 1e-3 * _send_deadline_ms;
            if (!send_all(fd, (const uint8_t*)&len, sizeof(len), deadline)
                || !send_all(fd, frame, n, deadline))
                dead.push_back({fd, tcp_state(fd)});
            const double t1 = current_time();
            const double ms = 1e3 * (t1 - t0);
            _max_send_ms = std::max(_max_send_ms, ms);
            _slow_sends += ms > 0.5 * _send_deadline_ms;
            t0 = t1;
        }
        if (!dead.empty()) {
            for (const auto& [fd, state] : dead) {
                _clients.erase(std::remove(_clients.begin(), _clients.end(), fd), _clients.end());
                ::close(fd);
                _client_drops++;
            }
        }
    }
    for (const auto& [fd, state] : dead)
        WARN("GnssTelemGather[{:s}]: dropped client fd {:d} -- it could not take a frame within "
             "{:d} ms, or it closed. A frame is delivered whole or not at all; a partial write "
             "would desynchronise the stream silently. Connection: {:s}.",
             unique_name, fd, _send_deadline_ms, state);
}

void GnssTelemGather::main_thread() {
    _listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (_listen_fd < 0) {
        FATAL_ERROR("GnssTelemGather[{:s}]: socket(): {:s}", unique_name, strerror(errno));
        return;
    }
    int one = 1;
    ::setsockopt(_listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in addr;
    std::memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)_serve_port);
    addr.sin_addr.s_addr = inet_addr(_serve_host.c_str());
    if (::bind(_listen_fd, (struct sockaddr*)&addr, sizeof(addr)) < 0
        || ::listen(_listen_fd, 8) < 0) {
        FATAL_ERROR("GnssTelemGather[{:s}]: cannot listen on {:s}:{:d}: {:s}", unique_name,
                    _serve_host, _serve_port, strerror(errno));
        return;
    }
    _accepting = true;
    _accept_thread = std::thread(&GnssTelemGather::accept_loop, this);
    INFO("GnssTelemGather[{:s}]: serving telemetry frames on {:s}:{:d}", unique_name, _serve_host,
         _serve_port);

    frameID in_id(in_buf);
    while (!stop_thread) {
        // Timed wait: a fleet that goes silent delivers no frames, and the timeout is the
        // heartbeat that lets sweep_stale() report it and reap_clients() run.
        struct timespec deadline;
        clock_gettime(CLOCK_REALTIME, &deadline);
        deadline.tv_sec += 1;
        const int rc = in_buf->wait_for_full_frame_timeout(unique_name, in_id, deadline);
        if (rc < 0)
            break; // shutting down
        if (rc > 0) {
            sweep_stale();
            reap_clients();
            continue;
        }
        uint8_t* frame = in_buf->frames[in_id];
        if (frame == nullptr)
            break;

        const auto* h = (const gnss::TelemHeader*)frame;
        // Reject anything that is not a frame of this record layout: the broker would read its
        // rows at the wrong stride. Senders' frame sizes differ (their own PRN rows and comb
        // columns), so the buffer is sized to the widest and the header gives this frame's
        // size; check that the shape is self-consistent and fits the buffer.
        const size_t wire_bytes = gnss::telem_frame_bytes(*h);
        const bool ok = h->magic == gnss::TELEM_MAGIC && h->version == gnss::TELEM_VERSION
                        && gnss::telem_shape_ok(*h, wire_bytes)
                        && wire_bytes <= (size_t)in_buf->frame_size;
        if (!ok) {
            const uint64_t n_bad = ++_bad_frames;
            if ((n_bad - 1) % 100 == 0)
                ERROR("GnssTelemGather[{:s}]: rejecting frame (magic {:#x} v{:d} n_rec {:d} "
                      "n_prn {:d} n_row {:d}/{:d} max_chan {:d} vs RECORD_FLOATS {:d}, wire {:d} B "
                      "> buffer {:d} B) -- {:d} so far. A sender is on a different build, or one "
                      "whose shape the gather's buffer was not sized for.",
                      unique_name, h->magic, h->version, h->n_rec, h->n_prn, h->n_row,
                      h->n_row_total, h->max_chan, gnss::RECORD_FLOATS, wire_bytes,
                      (size_t)in_buf->frame_size, n_bad);
            in_buf->mark_frame_empty(unique_name, in_id++);
            continue;
        }

        {
            const std::string chain(h->chain, strnlen(h->chain, gnss::TELEM_NAME));
            const std::string inst(h->inst, strnlen(h->inst, gnss::TELEM_NAME));
            std::lock_guard<std::mutex> lk(_stat_mtx);
            Sender& s = _senders[chain + "/" + inst];
            // Loss is counted from the sender's own sequence counter; a rate can look healthy
            // while frames are missing.
            if (s.frames > 0 && h->seq > s.last_seq + 1)
                s.gaps += h->seq - s.last_seq - 1;
            s.frames++;
            s.last_seq = h->seq;
            s.last_win = (int64_t)h->win;
            s.last_utc = h->utc0;
            s.last_rx = current_time();
            s.n_present = h->present;
            if (s.stale) {
                s.stale = false;
                INFO("GnssTelemGather[{:s}]: {:s} is back (window {:d})", unique_name,
                     chain + "/" + inst, (int64_t)h->win);
            }
        }

        // Forward the frame's own size, not the buffer's: a narrower sender's frame is followed
        // by padding here, and the length prefix must match the header's shape.
        broadcast(frame, gnss::telem_frame_bytes(*h));
        in_buf->mark_frame_empty(unique_name, in_id++);
        sweep_stale();
        reap_clients();
    }
}

void GnssTelemGather::reap_clients() {
    const double now = current_time();
    if (now - _last_reap < 1.0)
        return; // polls every client fd, and the frame path calls this at frame rate
    _last_reap = now;

    std::vector<int> gone;
    int left = 0;
    uint64_t reaped = 0;
    {
        std::lock_guard<std::mutex> lk(_client_mtx);
        if (_clients.empty())
            return;
        std::vector<struct pollfd> pfds;
        pfds.reserve(_clients.size());
        for (int fd : _clients)
            pfds.push_back({fd, (short)(POLLIN | POLLRDHUP), (short)0});
        if (::poll(pfds.data(), pfds.size(), 0) <= 0)
            return; // every client is alive and quiet
        for (const auto& pfd : pfds) {
            if (pfd.revents == 0)
                continue;
            if (pfd.revents & (POLLRDHUP | POLLHUP | POLLERR | POLLNVAL)) {
                gone.push_back(pfd.fd);
                continue;
            }
            // Readable. The stream is one-way, so peek to tell an orderly close (0) or an error
            // from stray bytes a client sent; a client that has sent data is kept.
            char b;
            const ssize_t r = ::recv(pfd.fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
            if (r == 0 || (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK))
                gone.push_back(pfd.fd);
        }
        for (int fd : gone) {
            _clients.erase(std::remove(_clients.begin(), _clients.end(), fd), _clients.end());
            ::close(fd);
            _client_hangups++;
        }
        left = (int)_clients.size();
        reaped = _client_hangups;
    }
    // Logged outside the lock, with the counts read under it.
    for (int fd : gone)
        INFO("GnssTelemGather[{:s}]: reaped client fd {:d} -- its peer closed. {:d} reaped so "
             "far; {:d} client(s) remain.",
             unique_name, fd, reaped, left);
}

void GnssTelemGather::sweep_stale() {
    const double now = current_time();
    std::vector<std::string> went;
    {
        std::lock_guard<std::mutex> lk(_stat_mtx);
        for (auto& kv : _senders) {
            Sender& s = kv.second;
            if (!s.stale && (now - s.last_rx) > _stale_after_s) {
                s.stale = true;
                s.stalls++;
                went.push_back(kv.first);
            }
        }
    }
    // Logged outside the lock, once per transition rather than once per sweep.
    for (const auto& k : went)
        WARN("GnssTelemGather[{:s}]: {:s} has sent nothing for {:.1f} s -- excluding it from the "
             "alignment verdict. Nothing blocks on it: this stage has no barrier, so the rest of "
             "the fleet is unaffected and it rejoins on its own. If it does not, that instance's "
             "chain has stopped upstream of the record buffer.",
             unique_name, k, _stale_after_s);
}

void GnssTelemGather::stats_callback(kotekan::connectionInstance& conn) {
    nlohmann::json reply;
    const double now = current_time();
    {
        std::lock_guard<std::mutex> lk(_stat_mtx);
        nlohmann::json senders = nlohmann::json::array();
        // Per-chain alignment: the spread of the latest window index across the chain's live
        // senders, 0 or 1 when the transport is healthy. Stale senders are left out, since a
        // stopped sender keeps its last window and would inflate the spread by the time since
        // it stopped; they are listed by name instead.
        std::map<std::string, std::vector<const Sender*>> live, dead;
        for (const auto& kv : _senders) {
            const std::string chain = kv.first.substr(0, kv.first.find('/'));
            (kv.second.stale ? dead : live)[chain].push_back(&kv.second);
            senders.push_back({{"key", kv.first},
                               {"frames", kv.second.frames},
                               {"gaps", kv.second.gaps},
                               {"last_seq", kv.second.last_seq},
                               {"last_win", kv.second.last_win},
                               {"last_utc", kv.second.last_utc},
                               {"age_s", now - kv.second.last_rx},
                               {"stale", kv.second.stale},
                               {"stalls", kv.second.stalls},
                               {"present", kv.second.n_present}});
        }
        nlohmann::json chains = nlohmann::json::object();
        for (const auto& kv : live) {
            int64_t lo = INT64_MAX, hi = INT64_MIN;
            uint64_t gaps = 0;
            uint32_t all_present = 0xffffffffu;
            for (const Sender* s : kv.second) {
                lo = std::min(lo, s->last_win);
                hi = std::max(hi, s->last_win);
                gaps += s->gaps;
                all_present &= s->n_present;
            }
            nlohmann::json stale_keys = nlohmann::json::array();
            for (const auto& d : _senders)
                if (d.second.stale && d.first.rfind(kv.first + "/", 0) == 0)
                    stale_keys.push_back(d.first);
            chains[kv.first] = {{"live", kv.second.size()},
                                {"win_min", lo},
                                {"win_max", hi},
                                {"spread", hi - lo},
                                {"gaps", gaps},
                                {"all_slots_present", all_present == 0xfu || all_present == 0xffu},
                                {"stale", stale_keys}};
        }
        // A chain whose senders are all stale has no entry above; report it with live 0.
        for (const auto& kv : dead)
            if (!live.count(kv.first)) {
                nlohmann::json stale_keys = nlohmann::json::array();
                for (const auto& d : _senders)
                    if (d.second.stale && d.first.rfind(kv.first + "/", 0) == 0)
                        stale_keys.push_back(d.first);
                chains[kv.first] = {{"live", 0}, {"stale", stale_keys}};
            }
        reply["chains"] = chains;
        reply["senders"] = senders;
        reply["bad_frames"] = _bad_frames.load();
        reply["stale_after_s"] = _stale_after_s;
    }
    {
        std::lock_guard<std::mutex> lk(_client_mtx);
        reply["clients"] = _clients.size();
        reply["client_drops"] = _client_drops;
        reply["client_hangups"] = _client_hangups;
        reply["max_send_ms"] = _max_send_ms;
        reply["slow_sends"] = _slow_sends;
    }
    reply["send_deadline_ms"] = _send_deadline_ms;
    reply["frame_bytes"] = (size_t)in_buf->frame_size;
    reply["serve"] = _serve_host + ":" + std::to_string(_serve_port);
    conn.send_json_reply(reply);
}
