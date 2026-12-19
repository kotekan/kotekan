// Boost tests for configUpdater: subscribers' validators refuse an update before any callback.

#define BOOST_TEST_MODULE "test_configUpdater"

#include "Config.hpp"                // for Config
#include "configUpdater.hpp"         // for configUpdater
#include "kotekanLoggingFixture.hpp" // for kotekan_logging_fixture
#include "restServer.hpp"            // for restServer

#include "json.hpp" // for json

#include <arpa/inet.h>                       // for htons, htonl
#include <boost/test/included/unit_test.hpp> // for BOOST_CHECK, BOOST_AUTO_TEST_CASE
#include <functional>                        // for bind, _1
#include <netinet/in.h>                      // for sockaddr_in, INADDR_LOOPBACK
#include <stdexcept>                         // for runtime_error
#include <string>                            // for string
#include <sys/socket.h>                      // for socket, connect, send, recv
#include <unistd.h>                          // for close
#include <utility>                           // for pair
#include <vector>                            // for vector

using kotekan::Config;
using kotekan::configUpdater;
using kotekan::restServer;
using nlohmann::json;
using namespace std::placeholders;

BOOST_GLOBAL_FIXTURE(kotekan_logging_fixture);

namespace {

/// The status and body of the reply to a POST of @p body to @p path on the test's REST server.
std::pair<int, std::string> post(const std::string& path, const json& body) {
    static bool started = false;
    if (!started)
        restServer::instance().start("127.0.0.1", 0);
    started = true;
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(restServer::instance().port());
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (fd < 0 || connect(fd, (sockaddr*)&addr, sizeof(addr)) != 0)
        throw std::runtime_error("cannot connect to the REST server");
    const std::string data = body.dump();
    const std::string req = "POST " + path
                            + " HTTP/1.0\r\nContent-Type: application/json\r\nContent-Length: "
                            + std::to_string(data.size()) + "\r\n\r\n" + data;
    if (send(fd, req.data(), req.size(), 0) != (ssize_t)req.size())
        throw std::runtime_error("cannot send " + path);
    std::string all;
    char b[4096];
    ssize_t n;
    while ((n = recv(fd, b, sizeof(b), 0)) > 0)
        all.append(b, (size_t)n);
    close(fd);
    const size_t head = all.find("\r\n\r\n");
    if (all.compare(0, 5, "HTTP/") != 0 || head == std::string::npos)
        throw std::runtime_error("no HTTP reply to " + path + ": " + all);
    return {std::stoi(all.substr(all.find(' ') + 1, 3)), all.substr(head + 4)};
}

/// One subscriber to /block: records the values it is given, and refuses those below its floor.
struct Subscriber {
    int floor;
    std::vector<int> seen;
    bool callback(json& update) {
        seen.push_back(update.at("value").get<int>());
        return true;
    }
    std::string validator(const json& update) {
        const int v = update.at("value").get<int>();
        return v < floor ? "value " + std::to_string(v) + " is below " + std::to_string(floor) : "";
    }
};

/// A config with one updatable block, /block {value: 20}, applied to the configUpdater.
struct Block {
    Config config;
    Block() {
        config.update_config(json{{"block", {{"kotekan_update_endpoint", "json"}, {"value", 20}}}});
        configUpdater::instance().apply_config(config);
    }
    ~Block() {
        configUpdater::instance().reset();
    }
    void subscribe(Subscriber& s) {
        configUpdater::instance().subscribe("/block", std::bind(&Subscriber::callback, &s, _1),
                                            std::bind(&Subscriber::validator, &s, _1));
    }
    int value() {
        return config.get<int>("/block", "value");
    }
};

} // namespace

BOOST_AUTO_TEST_CASE(valid_update_is_applied) {
    Block b;
    Subscriber s{0, {}};
    b.subscribe(s);
    BOOST_CHECK(s.seen == std::vector<int>{20});

    const auto reply = post("/block", {{"value", 5}});
    BOOST_CHECK_EQUAL(reply.first, 200);
    BOOST_CHECK((s.seen == std::vector<int>{20, 5}));
    BOOST_CHECK_EQUAL(b.value(), 5);
}

BOOST_AUTO_TEST_CASE(refused_update_reaches_no_callback) {
    Block b;
    Subscriber s{0, {}};
    b.subscribe(s);

    const auto reply = post("/block", {{"value", -3}});
    BOOST_CHECK_EQUAL(reply.first, 400);
    BOOST_CHECK_MESSAGE(reply.second.find("value -3 is below 0") != std::string::npos,
                        reply.second);
    BOOST_CHECK(s.seen == std::vector<int>{20});
    BOOST_CHECK_EQUAL(b.value(), 20);

    // The endpoint still takes a valid update after a refusal.
    BOOST_CHECK_EQUAL(post("/block", {{"value", 2}}).first, 200);
    BOOST_CHECK((s.seen == std::vector<int>{20, 2}));
    BOOST_CHECK_EQUAL(b.value(), 2);
}

// Every validator runs before the first callback, so a later subscriber's refusal keeps the
// update from an earlier one too.
BOOST_AUTO_TEST_CASE(second_validator_refuses_for_both) {
    Block b;
    Subscriber first{0, {}}, second{10, {}};
    b.subscribe(first);
    b.subscribe(second);

    const auto reply = post("/block", {{"value", 5}});
    BOOST_CHECK_EQUAL(reply.first, 400);
    BOOST_CHECK_MESSAGE(reply.second.find("value 5 is below 10") != std::string::npos,
                        reply.second);
    BOOST_CHECK(first.seen == std::vector<int>{20});
    BOOST_CHECK(second.seen == std::vector<int>{20});
    BOOST_CHECK_EQUAL(b.value(), 20);

    BOOST_CHECK_EQUAL(post("/block", {{"value", 12}}).first, 200);
    BOOST_CHECK((first.seen == std::vector<int>{20, 12}));
    BOOST_CHECK((second.seen == std::vector<int>{20, 12}));
}

// A refused initial value is a config error, and the refused subscriber is never called.
BOOST_AUTO_TEST_CASE(refused_initial_value_throws) {
    Block b;
    Subscriber s{30, {}};
    BOOST_CHECK_EXCEPTION(b.subscribe(s), std::runtime_error, [](const std::runtime_error& e) {
        return std::string(e.what()).find("value 20 is below 30") != std::string::npos;
    });
    BOOST_CHECK(s.seen.empty());
}

BOOST_AUTO_TEST_CASE(validated_subscription_needs_a_block) {
    Block b;
    Subscriber s{0, {}};
    BOOST_CHECK_EXCEPTION(
        configUpdater::instance().subscribe("/no_block", std::bind(&Subscriber::callback, &s, _1),
                                            std::bind(&Subscriber::validator, &s, _1)),
        std::runtime_error, [](const std::runtime_error& e) {
            return std::string(e.what()).find("no updatable config block at '/no_block'")
                   != std::string::npos;
        });
    BOOST_CHECK(s.seen.empty());
}
