#define BOOST_TEST_MODULE "test_bufferSend"

#include "Config.hpp"          // for Config
#include "buffer.hpp"          // for Buffer
#include "bufferContainer.hpp" // for bufferContainer
#include "bufferSend.hpp"      // for bufferSend
#include "chordMetadata.hpp"   // for chordMetadata
#include "errors.h"            // for get_exit_code, ReturnCode
#include "kotekanLogging.hpp"  // for kotekanLogging, FatalError, log_event_hook, logLevel
#include "metadata.hpp"        // for metadataPool

#include "json.hpp" // for json

#include <algorithm>                         // for fill
#include <arpa/inet.h>                       // for htonl, htons, ntohs
#include <boost/test/included/unit_test.hpp> // for BOOST_CHECK, BOOST_REQUIRE
#include <cerrno>                            // for errno, EINPROGRESS, ETIMEDOUT
#include <chrono>                            // for steady_clock, duration, milliseconds
#include <csignal>                           // for signal, SIGTERM, SIG_IGN
#include <cstring>                           // for strerror
#include <memory>                            // for shared_ptr
#include <mutex>                             // for mutex, lock_guard
#include <netinet/in.h>                      // for sockaddr_in, INADDR_LOOPBACK
#include <poll.h>                            // for poll, pollfd, POLLIN, POLLOUT
#include <stdint.h>                          // for uint16_t, uint8_t
#include <string>                            // for string
#include <sys/socket.h> // for socket, bind, listen, accept, recv, connect, shutdown
#include <sys/time.h>   // for timeval
#include <thread>       // for sleep_for
#include <unistd.h>     // for close
#include <vector>       // for vector

using kotekan::bufferContainer;
using kotekan::Config;
using json = nlohmann::json;

// No kotekan_logging_fixture: it fails the test on an ERROR logged from another thread, and the
// stage is expected to log one with its FATAL_ERROR.

// FATAL_ERROR raises SIGTERM (exit_kotekan) before it throws. The tests check the exit code it
// sets, so the signal is ignored for the life of the module.
struct ignore_sigterm {
    ignore_sigterm() {
        std::signal(SIGTERM, SIG_IGN);
    }
};
BOOST_GLOBAL_FIXTURE(ignore_sigterm);

// A TCP socket bound to an ephemeral localhost port, which listens if `listening` and otherwise
// refuses connections.
static int bind_localhost(uint16_t& port, bool listening) {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    BOOST_REQUIRE(fd >= 0);
    sockaddr_in addr = {};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    BOOST_REQUIRE(bind(fd, (sockaddr*)&addr, sizeof(addr)) == 0);
    socklen_t len = sizeof(addr);
    BOOST_REQUIRE(getsockname(fd, (sockaddr*)&addr, &len) == 0);
    port = ntohs(addr.sin_port);
    if (listening)
        BOOST_REQUIRE(listen(fd, 1) == 0);
    return fd;
}

// A localhost listener that never accepts, with its accept queue filled by client connections, so
// that the kernel drops the SYNs of any further connection attempt, as a peer that silently drops
// packets would. The clients go in @p fillers, for the caller to close.
static int black_hole(uint16_t& port, std::vector<int>& fillers) {
    const int fd = bind_localhost(port, false);
    BOOST_REQUIRE(listen(fd, 0) == 0);
    sockaddr_in addr = {};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(port);
    // Connect until an attempt goes unanswered: the queue is then full.
    for (int i = 0; i < 8; ++i) {
        const int c = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK, 0);
        BOOST_REQUIRE(c >= 0);
        fillers.push_back(c);
        if (connect(c, (sockaddr*)&addr, sizeof(addr)) == 0)
            continue;
        BOOST_REQUIRE(errno == EINPROGRESS);
        pollfd pfd = {c, POLLOUT, 0};
        if (poll(&pfd, 1, 200) == 0)
            return fd;
    }
    BOOST_FAIL("Connection attempts to a full accept queue were answered");
    return -1;
}

// Records the WARN messages logged from any thread while it is in scope.
struct record_warnings {
    static std::mutex mutex;
    static std::vector<std::string> messages;
    static void handle(kotekan::logLevel level, const char*, int, const std::string& message) {
        if (level != kotekan::logLevel::WARN)
            return;
        std::lock_guard<std::mutex> lock(mutex);
        messages.push_back(message);
    }
    static bool any_contains(const std::string& text) {
        std::lock_guard<std::mutex> lock(mutex);
        for (const std::string& m : messages)
            if (m.find(text) != std::string::npos)
                return true;
        return false;
    }
    record_warnings() {
        kotekan::log_event_hook.store(&handle);
    }
    ~record_warnings() {
        kotekan::log_event_hook.store(nullptr);
    }
};
std::mutex record_warnings::mutex;
std::vector<std::string> record_warnings::messages;

static json sender_config(const std::string& name, uint16_t port) {
    json cfg;
    cfg["type"] = "config";
    cfg["log_level"] = "WARN";
    cfg["cpu_affinity"] = std::vector<int>{0};
    cfg[name] = {{"kotekan_stage", "bufferSend"},
                 {"buf", "send_buf"},
                 {"server_ip", "127.0.0.1"},
                 {"server_port", port}};
    return cfg;
}

// A pool for the send buffer.
static std::shared_ptr<metadataPool> send_pool() {
    return metadataPool::create(4, sizeof(chordMetadata), "send_pool", "chordMetadata");
}

BOOST_AUTO_TEST_CASE(test_frame_without_metadata, *boost::unit_test::timeout(10)) {
    uint16_t port = 0;
    const int listener = bind_localhost(port, true);

    json cfg = sender_config("send_no_metadata", port);
    // Wait for the connection instead of dropping the frame while it is down.
    cfg["send_no_metadata"]["drop_frames"] = false;
    Config config;
    config.update_config(cfg);

    Buffer buf(4, 1024, send_pool(), "send_buf", "standard", 0, false, false, std::vector<int>{},
               true);
    buf.register_producer("test");
    bufferContainer bc;
    bc.add_buffer("send_buf", &buf);
    bufferSend send(config, "/send_no_metadata", bc);
    send.start();

    const int conn = accept(listener, nullptr, nullptr);
    BOOST_REQUIRE(conn >= 0);

    // The producer marks the frame full without allocating a metadata object.
    BOOST_REQUIRE(buf.wait_for_empty_frame("test", 0) != nullptr);
    buf.mark_frame_full("test", 0);

    // The stage stops kotekan with a FATAL_ERROR and closes the connection without sending.
    for (int i = 0; i < 50 && get_exit_code() != ReturnCode::FATAL_ERROR; i++)
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    BOOST_CHECK(get_exit_code() == ReturnCode::FATAL_ERROR);
    BOOST_CHECK_EQUAL(
        kotekan::kotekanLogging::get_error_message(),
        "Frame send_buf[0] has no metadata object: its producer did not allocate one");
    uint8_t byte;
    BOOST_CHECK_EQUAL(recv(conn, &byte, 1, MSG_DONTWAIT), 0);

    send.stop();
    buf.send_shutdown_signal();
    send.join();
    close(conn);
    close(listener);
}

// Reads exactly @p n bytes from @p fd into @p p; false on EOF or error.
static bool recv_all(int fd, void* p, size_t n) {
    uint8_t* b = (uint8_t*)p;
    while (n > 0) {
        const ssize_t r = recv(fd, b, n, 0);
        if (r <= 0)
            return false;
        b += r;
        n -= (size_t)r;
    }
    return true;
}

/// A bufferSend that sends the first SHORT_BYTES of each frame.
struct ShortSend : bufferSend {
    using bufferSend::bufferSend;
    static constexpr size_t SHORT_BYTES = 100;
    size_t frame_send_bytes(int) override {
        return SHORT_BYTES;
    }
};

BOOST_AUTO_TEST_CASE(test_send_part_of_each_frame, *boost::unit_test::timeout(10)) {
    uint16_t port = 0;
    const int listener = bind_localhost(port, true);

    json cfg = sender_config("send_short", port);
    cfg["send_short"]["drop_frames"] = false;
    cfg["send_short"]["use_config_tracker"] = false;
    Config config;
    config.update_config(cfg);

    Buffer buf(4, 1024, send_pool(), "send_buf", "standard", 0, false, false, std::vector<int>{},
               true);
    buf.register_producer("test");
    bufferContainer bc;
    bc.add_buffer("send_buf", &buf);
    ShortSend send(config, "/send_short", bc);
    send.start();

    const int conn = accept(listener, nullptr, nullptr);
    BOOST_REQUIRE(conn >= 0);

    // Each frame is sent as its leading SHORT_BYTES, and the next frame's header follows them.
    for (int id = 0; id < 2; ++id) {
        uint8_t* frame = buf.wait_for_empty_frame("test", id);
        BOOST_REQUIRE(frame != nullptr);
        for (size_t i = 0; i < buf.frame_size; ++i)
            frame[i] = (uint8_t)(i + 7 * id);
        buf.allocate_new_metadata_object(id);
        buf.mark_frame_full("test", id);
    }
    for (int id = 0; id < 2; ++id) {
        bufferFrameHeaderNoConfigTracker header;
        BOOST_REQUIRE(recv_all(conn, &header, sizeof(header)));
        BOOST_CHECK_EQUAL(header.frame_size, ShortSend::SHORT_BYTES);
        std::vector<uint8_t> metadata(header.metadata_size), data(ShortSend::SHORT_BYTES);
        BOOST_REQUIRE(recv_all(conn, metadata.data(), metadata.size()));
        BOOST_REQUIRE(recv_all(conn, data.data(), data.size()));
        for (size_t i = 0; i < data.size(); ++i)
            BOOST_REQUIRE_EQUAL(data[i], (uint8_t)(i + 7 * id));
    }

    send.stop();
    buf.send_shutdown_signal();
    send.join();
    // Nothing follows the second frame.
    uint8_t byte;
    BOOST_CHECK_EQUAL(recv(conn, &byte, 1, 0), 0);
    close(conn);
    close(listener);
}

BOOST_AUTO_TEST_CASE(test_stop_during_reconnect_wait, *boost::unit_test::timeout(10)) {
    // Bound but not listening, so every connection attempt is refused.
    uint16_t port = 0;
    const int refusing = bind_localhost(port, false);

    json cfg = sender_config("send_refused", port);
    cfg["send_refused"]["reconnect_time"] = 30;
    Config config;
    config.update_config(cfg);

    Buffer buf(4, 1024, send_pool(), "send_buf", "standard", 0, false, false, std::vector<int>{},
               true);
    buf.register_producer("test");
    bufferContainer bc;
    bc.add_buffer("send_buf", &buf);
    bufferSend send(config, "/send_refused", bc);
    send.start();

    // Let the first attempt fail and the reconnect wait begin.
    std::this_thread::sleep_for(std::chrono::milliseconds(500));

    const auto stop_start = std::chrono::steady_clock::now();
    send.stop();
    buf.send_shutdown_signal();
    send.join();
    const double stop_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - stop_start).count();
    BOOST_CHECK_LT(stop_seconds, 3.0);

    close(refusing);
}

BOOST_AUTO_TEST_CASE(test_stop_during_connect, *boost::unit_test::timeout(10)) {
    uint16_t port = 0;
    std::vector<int> fillers;
    const int listener = black_hole(port, fillers);

    json cfg = sender_config("send_black_hole", port);
    // Longer than the test, so the stop comes while the connection attempt is in flight.
    cfg["send_black_hole"]["connect_timeout"] = 30;
    Config config;
    config.update_config(cfg);

    Buffer buf(4, 1024, send_pool(), "send_buf", "standard", 0, false, false, std::vector<int>{},
               true);
    buf.register_producer("test");
    bufferContainer bc;
    bc.add_buffer("send_buf", &buf);
    bufferSend send(config, "/send_black_hole", bc);
    send.start();

    std::this_thread::sleep_for(std::chrono::milliseconds(500));

    const auto stop_start = std::chrono::steady_clock::now();
    send.stop();
    buf.send_shutdown_signal();
    send.join();
    const double stop_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - stop_start).count();
    BOOST_CHECK_LT(stop_seconds, 2.0);

    for (int c : fillers)
        close(c);
    close(listener);
}

BOOST_AUTO_TEST_CASE(test_connect_after_timeout, *boost::unit_test::timeout(10)) {
    uint16_t port = 0;
    std::vector<int> fillers;
    const int listener = black_hole(port, fillers);

    json cfg = sender_config("send_retry", port);
    cfg["send_retry"]["connect_timeout"] = 1;
    cfg["send_retry"]["reconnect_time"] = 1;
    cfg["send_retry"]["drop_frames"] = false;
    cfg["send_retry"]["use_config_tracker"] = false;
    Config config;
    config.update_config(cfg);

    Buffer buf(4, 1024, send_pool(), "send_buf", "standard", 0, false, false, std::vector<int>{},
               true);
    buf.register_producer("test");
    bufferContainer bc;
    bc.add_buffer("send_buf", &buf);
    bufferSend send(config, "/send_retry", bc);
    record_warnings warnings;
    send.start();

    // The first attempt fails when connect_timeout runs out, well before the kernel gives up.
    const std::string timed_out = std::strerror(ETIMEDOUT);
    for (int i = 0; i < 30 && !warnings.any_contains(timed_out); i++)
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    BOOST_CHECK(warnings.any_contains(timed_out));

    // Empty the accept queue, so that the next attempt is answered.
    for (int c : fillers)
        close(c);
    pollfd pfd = {listener, POLLIN, 0};
    while (poll(&pfd, 1, 0) == 1)
        close(accept(listener, nullptr, nullptr));
    const int conn = accept(listener, nullptr, nullptr);
    BOOST_REQUIRE(conn >= 0);

    BOOST_REQUIRE(buf.wait_for_empty_frame("test", 0) != nullptr);
    buf.allocate_new_metadata_object(0);
    buf.mark_frame_full("test", 0);
    bufferFrameHeaderNoConfigTracker header;
    BOOST_REQUIRE(recv_all(conn, &header, sizeof(header)));
    BOOST_CHECK_EQUAL(header.frame_size, buf.frame_size);

    send.stop();
    buf.send_shutdown_signal();
    send.join();
    close(conn);
    close(listener);
}

// The server closes the connection while the sender has nothing to send, as a receiver that
// restarts between two dumps does. The next frame must reach the new connection.
BOOST_AUTO_TEST_CASE(test_server_restart_while_idle, *boost::unit_test::timeout(20)) {
    uint16_t port = 0;
    const int listener = bind_localhost(port, true);

    json cfg = sender_config("send_restart", port);
    cfg["send_restart"]["drop_frames"] = false;
    Config config;
    config.update_config(cfg);

    const size_t frame_size = 1024;
    auto pool = send_pool();
    Buffer buf(4, frame_size, pool, "send_buf", "standard", 0, false, false, std::vector<int>{},
               true);
    buf.register_producer("test");
    bufferContainer bc;
    bc.add_buffer("send_buf", &buf);
    bufferSend send(config, "/send_restart", bc);
    send.start();

    const int first_conn = accept(listener, nullptr, nullptr);
    BOOST_REQUIRE(first_conn >= 0);
    // Let the sender see the connection before it is closed
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    // End the stream without a reset: over a network a whole frame can be sent before the reset
    // of a closed connection comes back, while on localhost it comes back at once.
    BOOST_REQUIRE(shutdown(first_conn, SHUT_WR) == 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));

    for (int i = 0; i < 2; i++) {
        uint8_t* frame = buf.wait_for_empty_frame("test", i);
        BOOST_REQUIRE(frame != nullptr);
        std::fill(frame, frame + frame_size, uint8_t(i + 1));
        buf.allocate_new_metadata_object(i);
        get_chord_metadata(&buf, i)->set_fpga_seq_num(i);
        buf.mark_frame_full("test", i);
    }

    const timeval accept_timeout = {5, 0};
    setsockopt(listener, SOL_SOCKET, SO_RCVTIMEO, &accept_timeout, sizeof(accept_timeout));
    const int conn = accept(listener, nullptr, nullptr);
    BOOST_CHECK_MESSAGE(conn >= 0, "the sender did not connect again");
    for (int i = 0; conn >= 0 && i < 2; i++) {
        bufferFrameHeaderNoConfigTracker header;
        BOOST_REQUIRE_EQUAL(recv(conn, &header, sizeof(header), MSG_WAITALL), sizeof(header));
        BOOST_REQUIRE_EQUAL(header.frame_size, frame_size);
        std::vector<uint8_t> data(header.metadata_size + header.frame_size);
        BOOST_REQUIRE_EQUAL(recv(conn, data.data(), data.size(), MSG_WAITALL), data.size());
        BOOST_CHECK_EQUAL(int(data[header.metadata_size]), i + 1);
        BOOST_CHECK_EQUAL(int(data.back()), i + 1);
    }

    send.stop();
    buf.send_shutdown_signal();
    send.join();
    if (conn >= 0)
        close(conn);
    close(first_conn);
    close(listener);
}


// test_frame_without_metadata has already set the FATAL_ERROR exit code, so this case checks the
// thrown FatalError and its message.
BOOST_AUTO_TEST_CASE(test_buffer_without_metadata_pool, *boost::unit_test::timeout(10)) {
    Config config;
    config.update_config(sender_config("send_no_pool", 11024));

    Buffer buf(4, 1024, nullptr, "send_buf", "standard", 0, false, false, std::vector<int>{}, true);
    bufferContainer bc;
    bc.add_buffer("send_buf", &buf);
    BOOST_CHECK_THROW(bufferSend(config, "/send_no_pool", bc), FatalError);
    BOOST_CHECK_EQUAL(
        kotekan::kotekanLogging::get_error_message(),
        "Buffer send_buf has no metadata_pool: every frame sent needs a metadata object");
}
