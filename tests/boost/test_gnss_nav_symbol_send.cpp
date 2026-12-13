#define BOOST_TEST_MODULE "test_gnss_nav_symbol_send"

#include "Config.hpp"                // for Config
#include "GnssNavSymbolSend.hpp"     // for GnssNavSymbolSend
#include "buffer.hpp"                // for Buffer
#include "bufferContainer.hpp"       // for bufferContainer
#include "gnssNavSym.hpp"            // for NavSymRow, nav_sym_frame_bytes, NSYM_HEADER_BYTES
#include "kotekanLoggingFixture.hpp" // for kotekan_logging_fixture
#include "visUtil.hpp"               // for current_time

#include "json.hpp" // for json

#include <arpa/inet.h> // for htonl
#include <boost/test/included/unit_test.hpp>
#include <chrono>       // for milliseconds
#include <cstdint>      // for int64_t, uint8_t, uint16_t, uint32_t
#include <cstring>      // for memcpy
#include <netinet/in.h> // for sockaddr_in, INADDR_LOOPBACK
#include <poll.h>       // for poll, pollfd, POLLIN
#include <string>       // for string
#include <sys/socket.h> // for socket, bind, listen, accept, recv
#include <thread>       // for sleep_for
#include <unistd.h>     // for close
#include <vector>       // for vector

using json = nlohmann::json;
using kotekan::bufferContainer;
using kotekan::Config;

BOOST_GLOBAL_FIXTURE(kotekan_logging_fixture);

namespace {

template<typename T>
T at(const std::vector<uint8_t>& b, size_t off) {
    T v;
    std::memcpy(&v, b.data() + off, sizeof(T));
    return v;
}

/// A listening socket on 127.0.0.1 at a free port, standing in for CHORD's relay.
struct Relay {
    int lfd = -1, fd = -1;
    int port = 0;
    Relay() {
        lfd = socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        socklen_t len = sizeof(addr);
        BOOST_REQUIRE(bind(lfd, (sockaddr*)&addr, sizeof(addr)) == 0);
        BOOST_REQUIRE(listen(lfd, 1) == 0);
        BOOST_REQUIRE(getsockname(lfd, (sockaddr*)&addr, &len) == 0);
        port = ntohs(addr.sin_port);
    }
    ~Relay() {
        if (fd >= 0)
            close(fd);
        close(lfd);
    }
    bool accept_within(double s) {
        pollfd p{lfd, POLLIN, 0};
        if (poll(&p, 1, (int)(s * 1000.0)) != 1)
            return false;
        fd = accept(lfd, nullptr, nullptr);
        return fd >= 0;
    }
    bool read_exact(uint8_t* dst, size_t n, double s) {
        const double t_end = current_time() + s;
        size_t got = 0;
        while (got < n) {
            pollfd p{fd, POLLIN, 0};
            const int ms = (int)((t_end - current_time()) * 1000.0);
            if (ms <= 0 || poll(&p, 1, ms) != 1)
                return false;
            const ssize_t r = recv(fd, dst + got, n - got, 0);
            if (r <= 0)
                return false;
            got += (size_t)r;
        }
        return true;
    }
    /// The next record that is not a heartbeat, with its length prefix; empty if none comes
    /// within @p s seconds.
    std::vector<uint8_t> next_record(double s) {
        const double t_end = current_time() + s;
        while (current_time() < t_end) {
            std::vector<uint8_t> r(4);
            if (!read_exact(r.data(), 4, t_end - current_time()))
                break;
            r.resize(4 + at<uint32_t>(r, 0));
            if (!read_exact(r.data() + 4, r.size() - 4, t_end - current_time()))
                break;
            if (at<uint16_t>(r, 24) > 0)
                return r;
        }
        return {};
    }
};

/// One QZSS L6D values row, as GnssL6CskDespread writes them, symbol i's conf 40 + i.
gnss::NavSymRow l6_row(int64_t first, const std::vector<uint8_t>& values, double t_dec) {
    gnss::NavSymRow r{};
    r.prn = 201;
    r.n = (int32_t)values.size();
    r.first = first;
    r.stream_id = 7;
    r.t0 = 1.0e9 - (double)first * 0.004;
    r.sym_dt = 0.004;
    r.t_dec = t_dec;
    for (size_t i = 0; i < values.size(); ++i) {
        r.value[i] = values[i];
        r.conf[i] = (uint8_t)(40 + i);
    }
    return r;
}

void put_frame(Buffer& buf, int& id, const gnss::NavSymRow& row) {
    uint8_t* dst = buf.wait_for_empty_frame("l6", id);
    BOOST_REQUIRE(dst != nullptr);
    const int32_t n_rows = 1;
    std::memset(dst, 0, 8);
    std::memcpy(dst, &n_rows, sizeof(n_rows));
    std::memcpy(dst + 8, &row, sizeof(row));
    buf.mark_frame_full("l6", id);
    id = (id + 1) % buf.num_frames;
}

/// Stops the stage on every exit, so a failed check does not leave its readers waiting.
struct Stopper {
    GnssNavSymbolSend& s;
    Buffer& buf;
    ~Stopper() {
        s.stop();
        buf.send_shutdown_signal();
        s.join();
    }
};

json stage_config(const std::string& name, const std::string& buf_name, int port, double batch_s) {
    json cfg;
    cfg["log_level"] = "warn";
    cfg[name] = {{"kotekan_stage", "GnssNavSymbolSend"},
                 {"log_level", "warn"},
                 {"cpu_affinity", std::vector<int>{0}},
                 {"in_bufs", std::vector<std::string>{buf_name}},
                 {"sys", std::vector<std::string>{"J"}},
                 {"sig", std::vector<int>{11}},
                 {"values", std::vector<bool>{true}},
                 {"server_port", port},
                 {"heartbeat_s", 10.0},
                 {"batch_s", batch_s}};
    return cfg;
}

} // namespace

// A batch still open when its input stops producing frames goes out once its first symbol is
// batch_s old, with no further frame to carry it.
BOOST_AUTO_TEST_CASE(open_batch_goes_out_with_no_further_frame) {
    const double batch_s = 0.02;
    Relay relay;
    Buffer buf(4, gnss::nav_sym_frame_bytes(1), nullptr, "nsym_l6d_a", "standard", 0, false, false,
               std::vector<int>{}, true);
    buf.register_producer("l6");
    bufferContainer bc;
    bc.add_buffer("nsym_l6d_a", &buf);
    Config config;
    config.update_config(stage_config("nsym_send_a", "nsym_l6d_a", relay.port, batch_s));
    GnssNavSymbolSend send(config, "/nsym_send_a", bc);
    Stopper stopper{send, buf};
    send.start();
    BOOST_REQUIRE(relay.accept_within(5.0));

    // Two 4 ms symbols: 8 ms, under batch_s, so only the age rule sends them.
    int id = 0;
    const double t_dec = current_time();
    put_frame(buf, id, l6_row(448000000000LL, {26, 207}, t_dec));
    const auto r = relay.next_record(2.0);
    const double t_arr = current_time();
    BOOST_REQUIRE_MESSAGE(!r.empty(), "the open batch never went out");
    BOOST_CHECK_EQUAL(at<uint8_t>(r, 14), 'J');
    BOOST_CHECK_EQUAL(at<uint8_t>(r, 15), 11);
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 16), 201);
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 22), 1 | 2 | 4); // resolved, conf, values
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 24), 2);
    BOOST_CHECK_EQUAL(at<int64_t>(r, 26), 448000000000LL);
    BOOST_REQUIRE_EQUAL(r.size(), 4 + gnss::NSYM_HEADER_BYTES + 1 + 2 + 2);
    // One zero sign byte, the conf, then the values.
    BOOST_CHECK_EQUAL(r[4 + gnss::NSYM_HEADER_BYTES + 1], 40);
    BOOST_CHECK_EQUAL(r[4 + gnss::NSYM_HEADER_BYTES + 2], 41);
    BOOST_CHECK_EQUAL(r[4 + gnss::NSYM_HEADER_BYTES + 3], 26);
    BOOST_CHECK_EQUAL(r[4 + gnss::NSYM_HEADER_BYTES + 4], 207);
    // Not before batch_s (t_out is the writer's send time), and within batch_s and a margin
    // for a loaded host.
    BOOST_CHECK_GE(at<double>(r, 42) - t_dec, batch_s - 1e-6);
    BOOST_CHECK_LT(t_arr - t_dec, batch_s + 0.25);
}

// The age rule counts from the batch's first symbol, and does not split contiguous symbols that
// arrive within batch_s.
BOOST_AUTO_TEST_CASE(contiguous_frames_within_batch_s_share_a_record) {
    const double batch_s = 0.2;
    Relay relay;
    Buffer buf(4, gnss::nav_sym_frame_bytes(1), nullptr, "nsym_l6d_b", "standard", 0, false, false,
               std::vector<int>{}, true);
    buf.register_producer("l6");
    bufferContainer bc;
    bc.add_buffer("nsym_l6d_b", &buf);
    Config config;
    config.update_config(stage_config("nsym_send_b", "nsym_l6d_b", relay.port, batch_s));
    GnssNavSymbolSend send(config, "/nsym_send_b", bc);
    Stopper stopper{send, buf};
    send.start();
    BOOST_REQUIRE(relay.accept_within(5.0));

    int id = 0;
    const double t_dec = current_time();
    put_frame(buf, id, l6_row(1000, {1, 2}, t_dec));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    put_frame(buf, id, l6_row(1002, {3, 4}, current_time()));
    const auto r = relay.next_record(2.0);
    BOOST_REQUIRE_MESSAGE(!r.empty(), "the batch never went out");
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 24), 4);
    BOOST_CHECK_EQUAL(at<int64_t>(r, 26), 1000);
    // Each row's conf stays with its values.
    BOOST_REQUIRE_EQUAL(r.size(), 4 + gnss::NSYM_HEADER_BYTES + 1 + 4 + 4);
    const std::vector<uint8_t> conf_vals(r.begin() + 4 + gnss::NSYM_HEADER_BYTES + 1, r.end());
    BOOST_CHECK(conf_vals == (std::vector<uint8_t>{40, 41, 40, 41, 1, 2, 3, 4}));
    BOOST_CHECK_GE(at<double>(r, 42) - t_dec, batch_s - 1e-6);
    BOOST_CHECK_LT(at<double>(r, 42) - t_dec, batch_s + 0.25);
    // Nothing else is sent.
    BOOST_CHECK(relay.next_record(0.5).empty());
}
