// Boost tests for a GNSS record chain following the node's bad-input list: the update queue
// (gnssBadInputs.hpp), and a RecordChain taking updates POSTed to /updatable_config/bad_inputs
// at frame boundaries into its channel-noise inputs and its fleet reference.

#define BOOST_TEST_MODULE "test_gnss_bad_inputs"

#include "Config.hpp"                // for Config
#include "configUpdater.hpp"         // for configUpdater
#include "gnssBadInputs.hpp"         // for BadInputs, BadInputsQueue, parse_bad_inputs
#include "gnssChanPower.hpp"         // for ChanPower
#include "gnssGpuChain.hpp"          // for FrameHdr, PrnCtl, frame_bytes, off_prnctl
#include "gnssProjSubspace.hpp"      // for ProjBoard
#include "gnssRecordChain.hpp"       // for RecordChain
#include "kotekanLoggingFixture.hpp" // for kotekan_logging_fixture
#include "restServer.hpp"            // for restServer

#include "json.hpp" // for json

#include <arpa/inet.h>                       // for htons, htonl
#include <boost/test/included/unit_test.hpp> // for BOOST_CHECK, BOOST_AUTO_TEST_CASE
#include <cstdint>                           // for uint8_t, int64_t
#include <netinet/in.h>                      // for sockaddr_in, INADDR_LOOPBACK
#include <stdexcept>                         // for runtime_error
#include <string>                            // for string
#include <sys/socket.h>                      // for socket, connect, send, recv
#include <unistd.h>                          // for close
#include <vector>                            // for vector

using nlohmann::json;

BOOST_GLOBAL_FIXTURE(kotekan_logging_fixture);

namespace {

constexpr double UTC0 = 1.7e9;
constexpr double RATE = 1.0e6; // one frame per second below

/// The HTTP status of a POST of @p body to @p path on the test's REST server.
int post(const std::string& path, const json& body) {
    static bool started = false;
    if (!started)
        kotekan::restServer::instance().start("127.0.0.1", 0);
    started = true;
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(kotekan::restServer::instance().port());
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
    return std::stoi(all.substr(all.find(' ') + 1, 3));
}

json update(const std::vector<int>& bad, double start_time, const std::string& id) {
    return {{"bad_inputs", bad}, {"start_time", start_time}, {"update_id", id}};
}

/// A one-PRN, two-channel, four-element chain following /updatable_config/bad_inputs, with
/// input 3 out for hardware reasons and the block initially flagging input 1.
json chain_config() {
    json c;
    c["log_level"] = "WARN";
    c["updatable_config"]["bad_inputs"] = {{"kotekan_update_endpoint", "json"},
                                           {"bad_inputs", {1}},
                                           {"start_time", 0.0},
                                           {"update_id", "initial"}};
    c["chain"] = {{"prns", {7}},
                  {"sample_rate", RATE},
                  {"n_elements", 4},
                  {"channel_ids", {10, 11}},
                  {"spectrum_window_samples", 4.0 * RATE},
                  {"elem_sum", true},
                  {"elem_sum_shared", true},
                  {"elem_sum_shared_ref", {1.0, 0.0, 0.5, 0.5, 0.0, 1.0, 1.0, 0.0}},
                  {"elem_sum_shared_ref_mode", "live"},
                  {"chan_noise_norm", true},
                  {"chan_noise_norm_elems", {0, 1, 2, 3}},
                  {"manual_bad_inputs", {3}},
                  {"updatable_config", {{"bad_inputs", "/updatable_config/bad_inputs"}}}};
    return c;
}

/// Frame @p k of the chain: no records, starting @p k seconds after UTC0.
std::vector<uint8_t> frame(int64_t k) {
    using namespace gnss_gpu;
    std::vector<uint8_t> f(frame_bytes(1, 2, ROWS_PLAIN, 4), 0);
    auto* hdr = (FrameHdr*)f.data();
    hdr->n_prn = 1;
    hdr->n_chan = 2;
    hdr->n_rows_spec = ROWS_PLAIN;
    hdr->seq0 = k * (int64_t)RATE;
    hdr->utc0 = UTC0;
    ((PrnCtl*)(f.data() + off_prnctl()))[0].prn = 7;
    return f;
}

double now_s() {
    return 0.0;
}

json elem_cal(gnss::RecordChain& c) {
    for (const auto& v : c.rest_verbs())
        if (v.verb == "get_elem_cal")
            return v.get(gnss::RestQuery());
    throw std::runtime_error("no get_elem_cal");
}

} // namespace

BOOST_AUTO_TEST_CASE(queue_takes_the_newest_due) {
    gnss::BadInputs u;
    BOOST_CHECK(gnss::parse_bad_inputs(update({5, 2, 5}, 10.0, "a"), u).empty());
    BOOST_CHECK((u.inputs == std::vector<int>{2, 5}));
    BOOST_CHECK(!gnss::parse_bad_inputs(json{{"bad_inputs", "x"}}, u).empty());
    BOOST_CHECK(!gnss::parse_bad_inputs(json(nullptr), u).empty());

    gnss::BadInputsQueue q;
    gnss::BadInputs a, b, c;
    gnss::parse_bad_inputs(update({1}, 10.0, "a"), a);
    gnss::parse_bad_inputs(update({2}, 20.0, "b"), b);
    gnss::parse_bad_inputs(update({3}, 15.0, "c"), c);
    BOOST_CHECK(q.stage(a));
    BOOST_CHECK(q.stage(b));
    BOOST_CHECK(!q.stage(c)); // starts before b, still queued
    BOOST_CHECK(!q.take_due(9.0, u));
    BOOST_CHECK(q.take_due(25.0, u));
    BOOST_CHECK_EQUAL(u.update_id, "b");
    BOOST_CHECK(!q.take_due(30.0, u));
}

BOOST_AUTO_TEST_CASE(chain_follows_updates_at_frame_boundaries) {
    kotekan::Config config;
    config.update_config(chain_config());
    kotekan::configUpdater::instance().apply_config(config);
    // Channel 10's power on input 1 is high, so the channel weights tell whether it is averaged.
    gnss::ChanPower& pw = gnss::ChanPower::instance();
    pw.publish({10, 11}, {1.0, 9.0, 1.0, 50.0, 1.0, 1.0, 1.0, 50.0}, 4, 1.0);
    gnss::RecordChain chain(config, "/chain", "chain", gnss::ProjBoard::instance(), pw, &now_s);

    // The initial block (input 1) and manual_bad_inputs (input 3) apply at the first frame.
    chain.begin_frame(frame(0).data());
    json j = elem_cal(chain);
    BOOST_CHECK_EQUAL(j["bad_inputs"]["update_id"], "initial");
    BOOST_CHECK((j["bad_inputs"]["inputs"] == json{1, 3}));
    BOOST_CHECK_EQUAL(j["bad_inputs"]["chan_norm_elems"], 2);
    BOOST_CHECK_EQUAL(j["bad_inputs"]["ref_zero"], 2);
    std::vector<double> w = j["chan_norm"]["w"];
    BOOST_CHECK_CLOSE(w[0], w[1], 1e-9);

    // Unflag input 1 from UTC0 + 2.5 s: frame 2 still has it out, frame 3 has it back.
    BOOST_CHECK_EQUAL(post("/updatable_config/bad_inputs", update({}, UTC0 + 2.5, "u1")), 200);
    chain.begin_frame(frame(2).data());
    BOOST_CHECK_EQUAL(elem_cal(chain)["bad_inputs"]["update_id"], "initial");
    chain.begin_frame(frame(3).data());
    j = elem_cal(chain);
    BOOST_CHECK_EQUAL(j["bad_inputs"]["update_id"], "u1");
    BOOST_CHECK((j["bad_inputs"]["inputs"] == json{3}));
    BOOST_CHECK_EQUAL(j["bad_inputs"]["chan_norm_elems"], 3);
    BOOST_CHECK_EQUAL(j["bad_inputs"]["ref_zero"], 1);
    w = j["chan_norm"]["w"].get<std::vector<double>>();
    BOOST_CHECK_LT(w[0], w[1]);

    // An update flagging most elements is accepted by the endpoint and ignored by the chain.
    BOOST_CHECK_EQUAL(post("/updatable_config/bad_inputs", update({0, 1, 2}, 0.0, "outage")), 200);
    chain.begin_frame(frame(4).data());
    j = elem_cal(chain);
    BOOST_CHECK_EQUAL(j["bad_inputs"]["update_id"], "u1");
    BOOST_CHECK_EQUAL(j["bad_inputs"]["ref_zero"], 1);

    kotekan::configUpdater::instance().reset();
}
