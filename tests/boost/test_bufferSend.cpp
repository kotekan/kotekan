#define BOOST_TEST_MODULE "test_bufferSend"

#include "Config.hpp"                // for Config
#include "buffer.hpp"                // for Buffer
#include "bufferContainer.hpp"       // for bufferContainer
#include "bufferSend.hpp"            // for bufferSend, bufferFrameHeaderNoConfigTracker
#include "chordMetadata.hpp"         // for chordMetadata
#include "errors.h"                  // for get_exit_code, ReturnCode
#include "kotekanLogging.hpp"        // for kotekanLogging, FatalError
#include "kotekanLoggingFixture.hpp" // for kotekan_logging_fixture
#include "metadata.hpp"              // for metadataPool

#include "fmt.hpp"  // for fmt
#include "json.hpp" // for json

#include <algorithm>                         // for fill
#include <arpa/inet.h>                       // for htonl, htons, ntohs
#include <atomic>                            // for atomic
#include <boost/test/included/unit_test.hpp> // for BOOST_CHECK, BOOST_REQUIRE
#include <cerrno>                            // for errno, EINPROGRESS, EMFILE, ENOPROTOOPT, ...
#include <chrono>                            // for steady_clock, duration, milliseconds
#include <csignal>                           // for signal, sigaction, SIGTERM, SIG_IGN
#include <cstring>                           // for strerror
#include <dlfcn.h>                           // for dlsym, RTLD_NEXT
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

// No global kotekan_logging_fixture: it fails the test on an ERROR logged from another thread, and
// the stage is expected to log one with its FATAL_ERROR. test_pacing_rate takes the fixture itself.

// FATAL_ERROR raises SIGTERM (exit_kotekan) before it throws. The tests check the exit code it
// sets, so the signal is ignored for the life of the module.
struct ignore_sigterm {
    ignore_sigterm() {
        std::signal(SIGTERM, SIG_IGN);
    }
};
BOOST_GLOBAL_FIXTURE(ignore_sigterm);

// While set, socket() fails as in a process that has no file descriptor left.
static std::atomic<bool> refuse_sockets{false};
extern "C" int socket(int domain, int type, int protocol) noexcept {
    using socket_t = int (*)(int, int, int);
    static const socket_t real = reinterpret_cast<socket_t>(dlsym(RTLD_NEXT, "socket"));
    if (refuse_sockets) {
        errno = EMFILE;
        return -1;
    }
    return real(domain, type, protocol);
}

#ifdef SO_MAX_PACING_RATE
// While set, setsockopt() refuses SO_MAX_PACING_RATE, as a kernel without the option does.
static std::atomic<bool> refuse_pacing{false};

// Sets refuse_pacing for its lifetime.
struct refusing_pacing {
    refusing_pacing() {
        refuse_pacing = true;
    }
    ~refusing_pacing() {
        refuse_pacing = false;
    }
};

// Interposing the function in the executable catches bufferSend's calls too.
extern "C" int setsockopt(int fd, int level, int name, const void* value, socklen_t len) noexcept {
    using setsockopt_t = int (*)(int, int, int, const void*, socklen_t);
    static const setsockopt_t real = reinterpret_cast<setsockopt_t>(dlsym(RTLD_NEXT, "setsockopt"));
    if (refuse_pacing && level == SOL_SOCKET && name == SO_MAX_PACING_RATE) {
        errno = ENOPROTOOPT;
        return -1;
    }
    return real(fd, level, name, value, len);
}

// Records a SIGTERM, which exit_kotekan() raises, for its lifetime.
static volatile sig_atomic_t got_sigterm = 0;
struct catch_sigterm {
    struct sigaction old_sigterm;
    catch_sigterm() {
        got_sigterm = 0;
        struct sigaction record = {};
        record.sa_handler = [](int) { got_sigterm = 1; };
        sigemptyset(&record.sa_mask);
        sigaction(SIGTERM, &record, &old_sigterm);
    }
    ~catch_sigterm() {
        sigaction(SIGTERM, &old_sigterm, nullptr);
    }
};
#endif

// Bounds accept() and recv() on a socket, so that a stage that never connects or never sends fails
// the test.
static void set_receive_timeout(int fd) {
    const timeval timeout = {10, 0};
    BOOST_REQUIRE(setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) == 0);
}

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
    if (listening) {
        BOOST_REQUIRE(listen(fd, 1) == 0);
        set_receive_timeout(fd);
    }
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
    static int count(const std::string& text) {
        std::lock_guard<std::mutex> lock(mutex);
        int n = 0;
        for (const std::string& m : messages)
            n += m.find(text) != std::string::npos;
        return n;
    }
    static bool any_contains(const std::string& text) {
        return count(text) > 0;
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

// A sender that waits for its connection rather than dropping frames, with frames sent under
// bufferFrameHeaderNoConfigTracker.
static json paced_config(const std::string& name, uint16_t port, double max_pacing_rate_mbps) {
    json cfg = sender_config(name, port);
    cfg[name]["use_config_tracker"] = false;
    cfg[name]["drop_frames"] = false;
    cfg[name]["max_pacing_rate_mbps"] = max_pacing_rate_mbps;
    return cfg;
}

// A pool for the send buffer. Only test_pacing_rate allocates from it, which needs the
// chordMetadata type registered.
static std::shared_ptr<metadataPool> send_pool() {
    return metadataPool::create(4, sizeof(chordMetadata), "send_pool", "chordMetadata");
}

// Stops the stage at the end of the test case. A failed BOOST_REQUIRE throws, and the stage's
// destructor hangs if its threads are still running.
struct stop_at_exit {
    bufferSend& stage;
    Buffer& buf;
    ~stop_at_exit() {
        stage.stop();
        buf.send_shutdown_signal();
        stage.join();
    }
};

static bool names_max_pacing_rate(const FatalError& e) {
    return std::string(e.what()).find("max_pacing_rate_mbps") != std::string::npos;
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

// An attempt that gets no socket is a failed one: the stage tries again, and kotekan goes on.
BOOST_AUTO_TEST_CASE(test_no_file_descriptor, *boost::unit_test::timeout(20)) {
    uint16_t port = 0;
    const int listener = bind_localhost(port, true);

    json cfg = sender_config("send_no_fd", port);
    cfg["send_no_fd"]["reconnect_time"] = 1;
    cfg["send_no_fd"]["drop_frames"] = false;
    cfg["send_no_fd"]["use_config_tracker"] = false;
    Config config;
    config.update_config(cfg);

    Buffer buf(4, 1024, send_pool(), "send_buf", "standard", 0, false, false, std::vector<int>{},
               true);
    buf.register_producer("test");
    bufferContainer bc;
    bc.add_buffer("send_buf", &buf);
    bufferSend send(config, "/send_no_fd", bc);
    record_warnings warnings;
    refuse_sockets = true;
    send.start();
    const std::string no_fd = std::strerror(EMFILE);
    for (int i = 0; i < 50 && !warnings.any_contains(no_fd); i++)
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    BOOST_CHECK(warnings.any_contains(no_fd));
    refuse_sockets = false;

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

// A bufferSend that may distrust its server, on a buffer of its own.
struct OwnSend : bufferSend {
    OwnSend(Config& config, const std::string& name, bufferContainer& bc, bool distrust) :
        bufferSend(config, name, bc) {
        distrust_server = distrust;
    }
};
struct Sending {
    Config config;
    Buffer buf;
    bufferContainer bc;
    std::unique_ptr<OwnSend> stage;
    int frame_id = 0;

    Sending(const std::string& name, uint16_t port, size_t frame_size, const json& keys,
            bool distrust) :
        buf(4, frame_size, send_pool(), "send_buf", "standard", 0, false, false, std::vector<int>{},
            true) {
        json cfg = sender_config(name, port);
        cfg[name]["use_config_tracker"] = false;
        cfg[name].update(keys);
        config.update_config(cfg);
        buf.register_producer("test");
        bc.add_buffer("send_buf", &buf);
        stage = std::make_unique<OwnSend>(config, "/" + name, bc, distrust);
        stage->start();
    }
    void offer() {
        if (!buf.wait_for_empty_frame("test", frame_id))
            return;
        buf.allocate_new_metadata_object(frame_id);
        buf.mark_frame_full("test", frame_id);
        frame_id = (frame_id + 1) % buf.num_frames;
    }
    // Seconds that the stop takes.
    double stop() {
        const auto t0 = std::chrono::steady_clock::now();
        stage->stop();
        buf.send_shutdown_signal();
        stage->join();
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
};

// A server that reads slowly but steadily lets no send() call time out. bufferSend goes on until
// the frame is out, which holds up a stop as long; with distrust_server the frame is given up after
// send_timeout.
BOOST_AUTO_TEST_CASE(test_stop_with_slow_server, *boost::unit_test::timeout(60)) {
    const size_t frame_size = 64 << 20; // over 5 s at the server's pace
    for (const bool distrust : {false, true}) {
        uint16_t port = 0;
        const int listener = bind_localhost(port, false);
        const int small = 1 << 17; // little of the frame waits in the kernel
        BOOST_REQUIRE(setsockopt(listener, SOL_SOCKET, SO_RCVBUF, &small, sizeof(small)) == 0);
        BOOST_REQUIRE(listen(listener, 1) == 0);
        set_receive_timeout(listener);
        Sending sending(distrust ? "send_slow_distrust" : "send_slow", port, frame_size,
                        {{"drop_frames", false}, {"send_timeout", 1}}, distrust);
        const int conn = accept(listener, nullptr, nullptr);
        BOOST_REQUIRE(conn >= 0);
        size_t received = 0;
        std::thread server([&]() {
            std::vector<uint8_t> chunk(1 << 16);
            ssize_t n;
            while ((n = recv(conn, chunk.data(), chunk.size(), 0)) > 0) {
                received += n;
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        });
        sending.offer();
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        const double seconds = sending.stop();
        server.join();
        BOOST_TEST_MESSAGE((distrust ? "distrusting: " : "bufferSend: ")
                           << seconds << " s to stop, " << received << " of " << frame_size
                           << " bytes sent");
        if (distrust) {
            BOOST_CHECK_LT(seconds, 3.0);
            BOOST_CHECK_LT(received, frame_size);
        } else {
            BOOST_CHECK_GT(seconds, 3.0);
            BOOST_CHECK_GT(received, frame_size);
        }
        close(conn);
        close(listener);
    }
}

// A server that accepts and closes the connection after a header, as bufferRecv does when the frame
// size is not its own. bufferSend connects again at once; with distrust_server only every
// reconnect_time.
BOOST_AUTO_TEST_CASE(test_refusing_server, *boost::unit_test::timeout(60)) {
    for (const bool distrust : {false, true}) {
        uint16_t port = 0;
        const int listener = bind_localhost(port, true);
        const timeval timeout = {0, 100000};
        setsockopt(listener, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
        Sending sending(distrust ? "send_refusing_distrust" : "send_refusing", port, 8 << 20,
                        {{"reconnect_time", 1}}, distrust);
        std::atomic<bool> end{false};
        std::thread producer([&]() {
            while (!end) {
                sending.offer();
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        });
        int n_conn = 0;
        const auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(2500)) {
            const int conn = accept(listener, nullptr, nullptr);
            if (conn < 0)
                continue;
            ++n_conn;
            bufferFrameHeaderNoConfigTracker header;
            BOOST_CHECK(recv_all(conn, &header, sizeof(header)));
            close(conn);
        }
        end = true;
        sending.stop();
        producer.join();
        BOOST_TEST_MESSAGE((distrust ? "distrusting: " : "bufferSend: ")
                           << n_conn << " connections in 2.5 s");
        if (distrust) {
            BOOST_CHECK_GE(n_conn, 2);
            BOOST_CHECK_LE(n_conn, 3);
        } else
            BOOST_CHECK_GT(n_conn, 10);
        close(listener);
    }
}

// While the server is away bufferSend logs every failed attempt; with distrust_server the first one
// only, and the first one after each connection.
BOOST_AUTO_TEST_CASE(test_warnings_while_server_is_away, *boost::unit_test::timeout(60)) {
    for (const bool distrust : {false, true}) {
        uint16_t port = 0;
        const int listener = bind_localhost(port, false);
        record_warnings warnings;
        Sending sending(distrust ? "send_away_distrust" : "send_away", port, 1024,
                        {{"reconnect_time", 0}}, distrust);
        const std::string text = "127.0.0.1:" + std::to_string(port);
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        const int n = warnings.count(text);
        if (!distrust)
            BOOST_CHECK_GT(n, 10);
        else {
            BOOST_CHECK_EQUAL(n, 1);
            BOOST_REQUIRE(listen(listener, 1) == 0);
            set_receive_timeout(listener);
            const int conn = accept(listener, nullptr, nullptr);
            BOOST_REQUIRE(conn >= 0);
            close(listener);
            close(conn);
            // The sender sees at its next frame that the connection is gone.
            for (int i = 0; i < 50 && warnings.count(text) < 2; ++i) {
                sending.offer();
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            BOOST_CHECK_EQUAL(warnings.count(text), 2);
        }
        sending.stop();
        if (!distrust)
            close(listener);
    }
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

// test_frame_without_metadata has already set the FATAL_ERROR exit code, so this case and the
// pacing cases below check the thrown FatalError, the error message or the SIGTERM instead.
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

#ifdef SO_MAX_PACING_RATE
// An ERROR from the stage fails this case.
BOOST_FIXTURE_TEST_CASE(test_pacing_rate, kotekan_logging_fixture) {
    // 16 Mbit/s is 2e6 bytes/s, so the frame takes about 2 s; unpaced, localhost takes a few ms.
    const double rate_mbps = 16;
    const double rate_bytes = rate_mbps * 1e6 / 8;
    const size_t frame_size = 4 << 20;

    uint16_t port;
    const int listener = bind_localhost(port, true);

    Config config;
    config.update_config(paced_config("send_paced", port, rate_mbps));
    Buffer buf(2, frame_size, send_pool(), "send_buf", "standard", 0, false, false,
               std::vector<int>{}, true);
    buf.register_producer("test");
    bufferContainer bc;
    bc.add_buffer("send_buf", &buf);
    bufferSend send(config, "/send_paced", bc);
    send.start();
    stop_at_exit stop_send{send, buf};

    const int conn = accept(listener, nullptr, nullptr);
    BOOST_REQUIRE(conn >= 0);
    set_receive_timeout(conn);

    BOOST_REQUIRE(buf.wait_for_empty_frame("test", 0) != nullptr);
    buf.allocate_new_metadata_object(0);
    const size_t message_size = sizeof(bufferFrameHeaderNoConfigTracker)
                                + buf.get_metadata(0)->get_serialized_size() + frame_size;
    buf.mark_frame_full("test", 0);

    // Time the middle of the frame. Linux sends a connection's first ten segments unpaced.
    const size_t start_bytes = 1 << 20;
    const size_t end_bytes = 3 << 20;
    size_t received = 0;
    size_t timed_start = 0, timed_end = 0;
    std::chrono::steady_clock::time_point t_start, t_end;
    std::vector<uint8_t> chunk(1 << 16);
    while (received < message_size) {
        const ssize_t n = recv(conn, chunk.data(), chunk.size(), 0);
        BOOST_REQUIRE(n > 0);
        received += n;
        if (timed_start == 0 && received >= start_bytes) {
            timed_start = received;
            t_start = std::chrono::steady_clock::now();
        }
        if (timed_end == 0 && received >= end_bytes) {
            timed_end = received;
            t_end = std::chrono::steady_clock::now();
        }
    }
    BOOST_CHECK_EQUAL(received, message_size);

    const double seconds = std::chrono::duration<double>(t_end - t_start).count();
    const double measured_bytes = (timed_end - timed_start) / seconds;
    BOOST_TEST_MESSAGE("received at " << measured_bytes << " bytes/s, paced at " << rate_bytes);
    BOOST_CHECK_GT(measured_bytes, 0.7 * rate_bytes);
    BOOST_CHECK_LT(measured_bytes, 1.3 * rate_bytes);

    close(conn);
    close(listener);
}

BOOST_AUTO_TEST_CASE(test_pacing_rate_refused) {
    Config config;
    config.update_config(paced_config("send_pacing_refused", 11024, 16));
    Buffer buf(2, 1024, send_pool(), "send_buf", "standard", 0, false, false, std::vector<int>{},
               true);
    bufferContainer bc;
    bc.add_buffer("send_buf", &buf);
    refusing_pacing refusing;
    BOOST_CHECK_EXCEPTION(bufferSend(config, "/send_pacing_refused", bc), FatalError,
                          names_max_pacing_rate);
}

BOOST_AUTO_TEST_CASE(test_pacing_rate_refused_on_connect) {
    uint16_t port;
    const int listener = bind_localhost(port, true);

    Config config;
    config.update_config(paced_config("send_conn_refused", port, 16));
    Buffer buf(2, 1024, send_pool(), "send_buf", "standard", 0, false, false, std::vector<int>{},
               true);
    buf.register_producer("test");
    bufferContainer bc;
    bc.add_buffer("send_buf", &buf);
    // The option is refused only after construction, so the check at startup passes.
    bufferSend send(config, "/send_conn_refused", bc);
    // Declared before stop_send, so these last until the stage has stopped.
    refusing_pacing refusing;
    catch_sigterm sigterm;
    kotekan::kotekanLogging::set_error_message(fmt("{:s}"), "");
    send.start();
    stop_at_exit stop_send{send, buf};

    const int conn = accept(listener, nullptr, nullptr);
    BOOST_REQUIRE(conn >= 0);
    set_receive_timeout(conn);
    // The stage closes the connection rather than send unpaced, then stops kotekan.
    char c;
    BOOST_CHECK_EQUAL(recv(conn, &c, 1, 0), 0);
    for (int i = 0; i < 1000 && !got_sigterm; i++)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    BOOST_CHECK(got_sigterm);
    BOOST_CHECK(kotekan::kotekanLogging::get_error_message().find(
                    "bufferSend: setsockopt() SO_MAX_PACING_RATE failed")
                != std::string::npos);

    close(conn);
    close(listener);
}
#endif

BOOST_AUTO_TEST_CASE(test_pacing_rate_out_of_range) {
    int attempt = 0;
    // 4e-6 Mbit/s is 0.5 bytes/s, which truncates to 0, the value that leaves the socket unpaced.
    for (double rate_mbps : {-1.0, 4e-6, 40000.0}) {
        // Each stage needs its own name, since its constructor registers a metric under it.
        const std::string name = "send_bad_rate_" + std::to_string(attempt++);
        Config config;
        config.update_config(paced_config(name, 11024, rate_mbps));
        Buffer buf(2, 1024, send_pool(), "send_buf", "standard", 0, false, false,
                   std::vector<int>{}, true);
        bufferContainer bc;
        bc.add_buffer("send_buf", &buf);
        BOOST_CHECK_EXCEPTION(bufferSend(config, "/" + name, bc), FatalError,
                              names_max_pacing_rate);
    }
}
