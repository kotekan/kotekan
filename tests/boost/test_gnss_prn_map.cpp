// The slot -> PRN map the tracker and the search take on POST set_prns and from a slots_config
// block, and the search taking its block.

#define BOOST_TEST_MODULE "test_gnss_prn_map"

#include "Config.hpp"                // for Config
#include "GnssChanMetadata.hpp"      // for GnssChanMetadata
#include "Stage.hpp"                 // for Stage
#include "StageFactory.hpp"          // for StageFactoryRegistry
#include "buffer.hpp"                // for Buffer
#include "bufferContainer.hpp"       // for bufferContainer
#include "configUpdater.hpp"         // for configUpdater
#include "gnssPrnMap.hpp"            // for parse_track_prn_map, parse_search_prn_map
#include "gnssSignal.hpp"            // for signal_by_name
#include "kotekanLoggingFixture.hpp" // for kotekan_logging_fixture
#include "metadata.hpp"              // for metadataPool
#include "restClient.hpp"            // for restClient
#include "restServer.hpp"            // for restServer

#include "json.hpp" // for json

#include <boost/test/included/unit_test.hpp> // for BOOST_CHECK, BOOST_AUTO_TEST_CASE
#include <cstdint>                           // for int64_t
#include <memory>                            // for unique_ptr, shared_ptr
#include <stdexcept>                         // for runtime_error
#include <string>                            // for string
#include <vector>                            // for vector

using nlohmann::json;

BOOST_GLOBAL_FIXTURE(kotekan_logging_fixture);

namespace {

/// Whether parse_track_prn_map refuses @p request for 3 GPS L1 C/A slots with a reason holding
/// @p why; with an empty @p why, whether it takes it.
bool track_reason(const json& request, const std::string& why) {
    std::vector<int> want;
    int64_t at_hop = 0;
    const std::string err =
        gnss::parse_track_prn_map(request, 3, *gnss::signal_by_name("GPS_L1CA"), want, at_hop);
    BOOST_TEST_MESSAGE(request.dump() + ": " + err);
    return why.empty() ? err.empty() : err.find(why) != std::string::npos;
}

bool search_reason(const json& request, const std::string& why) {
    std::vector<int> want;
    const std::string err = gnss::parse_search_prn_map(request, 3, want);
    BOOST_TEST_MESSAGE(request.dump() + ": " + err);
    return why.empty() ? err.empty() : err.find(why) != std::string::npos;
}

/// POST @p body to @p path on the test's REST server; true for a 200.
bool post(const std::string& path, const json& body) {
    static bool started = false;
    if (!started)
        kotekan::restServer::instance().start("127.0.0.1", 0);
    started = true;
    return restClient::instance()
        .make_request_blocking(path, body, "127.0.0.1", kotekan::restServer::instance().port())
        .first;
}

/// A GPS L1 C/A search of three slots on three channels, with slots_config /slots holding
/// @p block_prns. Made by the stage factory: GnssChannelizedSearch's layout depends on how
/// kotekan_stages was compiled (GNSS_CUDA).
struct Search {
    kotekan::Config config;
    std::shared_ptr<metadataPool> pool;
    Buffer in;
    kotekan::bufferContainer buffers;
    std::unique_ptr<kotekan::Stage> search;

    explicit Search(const std::vector<int>& block_prns) :
        pool(metadataPool::create(4, sizeof(GnssChanMetadata), "pool", "GnssChanMetadata")),
        in(4, 3 * 16 * sizeof(float) * 2, pool, "in", "standard", 0, false, false,
           std::vector<int>{}, true) {
        config.update_config(json{
            {"log_level", "warn"},
            {"slots", {{"kotekan_update_endpoint", "json"}, {"prns", block_prns}, {"at_hop", -1}}},
            {"search",
             {{"in_buf", "in"},
              {"cpu_affinity", json::array()},
              {"signal", "GPS_L1CA"},
              {"sample_rate", 40e6},
              {"spectrum_length", 10},
              {"f_offset", 10e6},
              {"channel_ids", {4, 5, 6}},
              {"n_channels", 3},
              {"prns", {1, 2, 3}},
              {"acquire_windows", 1},
              {"slots_config", "/slots"}}}});
        kotekan::configUpdater::instance().apply_config(config);
        in.register_producer("test");
        buffers.add_buffer("in", &in);
        search.reset(kotekan::StageFactoryRegistry::get_registered_stages()
                         .at("GnssChannelizedSearch")
                         ->create(config, "/search", buffers));
    }
    ~Search() {
        kotekan::configUpdater::instance().reset();
    }
    std::vector<int> block_prns() {
        return config.get<std::vector<int>>("/slots", "prns");
    }
};

} // namespace

BOOST_AUTO_TEST_CASE(track_prn_map) {
    std::vector<int> want;
    int64_t at_hop = 0;
    const gnss::SignalDescriptor& l1 = *gnss::signal_by_name("GPS_L1CA");
    BOOST_CHECK(
        gnss::parse_track_prn_map({{"prns", {3, 5, 7}}, {"at_hop", 1000}}, 3, l1, want, at_hop)
            .empty());
    BOOST_CHECK((want == std::vector<int>{3, 5, 7}));
    BOOST_CHECK_EQUAL(at_hop, 1000);
    // A missing or null at_hop is the next frame boundary, -1.
    for (const json& r : {json{{"prns", {3, 5, 7}}}, json{{"prns", {3, 5, 7}}, {"at_hop", nullptr}},
                          json{{"prns", {3, 5, 7}}, {"at_hop", -1}}}) {
        at_hop = 0;
        BOOST_CHECK(gnss::parse_track_prn_map(r, 3, l1, want, at_hop).empty());
        BOOST_CHECK_EQUAL(at_hop, -1);
    }
    // An updatable block's initial value carries kotekan_update_endpoint too.
    BOOST_CHECK(track_reason(
        {{"kotekan_update_endpoint", "json"}, {"prns", {3, 5, 7}}, {"at_hop", -1}}, ""));

    BOOST_CHECK(track_reason(json::array({3, 5, 7}), "bad prns payload: expected {\"prns\""));
    BOOST_CHECK(track_reason({{"prns", 3}}, "bad prns payload: expected {\"prns\""));
    BOOST_CHECK(track_reason({{"at_hop", 3}}, "bad prns payload"));
    BOOST_CHECK(track_reason({{"prns", {3, "x", 7}}}, "bad prns payload"));
    BOOST_CHECK(track_reason({{"prns", {3, 5, 7}}, {"at_hop", "soon"}}, "bad prns payload"));
    BOOST_CHECK(track_reason({{"prns", {3, 5}}}, "prns has 2 entries but this chain has 3 slots"));
    BOOST_CHECK(track_reason({{"prns", {3, 5, 3}}}, "PRN 3 appears in slots 0 and 2"));
    BOOST_CHECK(track_reason({{"prns", {3, 5, 64}}}, "PRN 64 at slot 2 is outside 1..63"));
}

BOOST_AUTO_TEST_CASE(search_prn_map) {
    std::vector<int> want = {9};
    BOOST_CHECK(
        gnss::parse_search_prn_map({{"prns", {3, 5, 7}}, {"at_hop", 1000}}, 3, want).empty());
    BOOST_CHECK((want == std::vector<int>{3, 5, 7}));
    BOOST_CHECK(gnss::parse_search_prn_map(json::array({4, 5, 7}), 3, want).empty());
    BOOST_CHECK((want == std::vector<int>{4, 5, 7}));
    BOOST_CHECK(search_reason(
        {{"kotekan_update_endpoint", "json"}, {"prns", {3, 5, 7}}, {"at_hop", -1}}, ""));

    BOOST_CHECK(search_reason({{"prns", 3}}, "bad prns payload: expected an array of PRNs"));
    BOOST_CHECK(search_reason({{"prns", {3, "x", 7}}}, "bad prns payload"));
    BOOST_CHECK(search_reason({{"prns", {3, 5}}},
                              "prns has 2 entries but this search has 3 slots; the count is not "
                              "live"));
    BOOST_CHECK(search_reason({{"prns", {3, 5, 3}}}, "PRN 3 appears twice"));
}

// The search checks an update of its block as set_prns does: a refused one is answered with an
// error and the block keeps its value.
BOOST_AUTO_TEST_CASE(search_takes_its_block) {
    Search s({1, 2, 3});
    BOOST_CHECK(!post("/slots", {{"prns", {1, 1, 3}}, {"at_hop", -1}}));
    BOOST_CHECK(!post("/slots", {{"prns", {1, 2}}, {"at_hop", -1}}));
    BOOST_CHECK((s.block_prns() == std::vector<int>{1, 2, 3}));
    BOOST_CHECK(post("/slots", {{"prns", {4, 2, 3}}, {"at_hop", 5000}}));
    BOOST_CHECK((s.block_prns() == std::vector<int>{4, 2, 3}));
}

// A block whose initial map the search refuses is a config error.
BOOST_AUTO_TEST_CASE(search_refuses_a_bad_initial_block) {
    BOOST_CHECK_EXCEPTION(Search({1, 2}), std::runtime_error, [](const std::runtime_error& e) {
        return std::string(e.what()).find("this search has 3 slots") != std::string::npos;
    });
    kotekan::configUpdater::instance().reset();
}
