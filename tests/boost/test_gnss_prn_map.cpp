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
#include "gnssRecord.hpp"            // for record_stride
#include "gnssSignal.hpp"            // for signal_by_name
#include "kotekanLoggingFixture.hpp" // for kotekan_logging_fixture
#include "metadata.hpp"              // for metadataPool
#include "restClient.hpp"            // for restClient
#include "restServer.hpp"            // for restServer

#include "json.hpp" // for json

#include <boost/test/included/unit_test.hpp> // for BOOST_CHECK, BOOST_AUTO_TEST_CASE
#include <chrono>                            // for milliseconds
#include <cstdint>                           // for int64_t
#include <cstring>                           // for memcpy, memset
#include <filesystem>                        // for create_directories, file_size, remove_all
#include <memory>                            // for unique_ptr, shared_ptr
#include <stdexcept>                         // for runtime_error
#include <string>                            // for string
#include <thread>                            // for sleep_for
#include <unistd.h>                          // for getpid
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

/// The port of the test's REST server, started on the first call.
unsigned short port() {
    static bool started = false;
    if (!started)
        kotekan::restServer::instance().start("127.0.0.1", 0);
    started = true;
    return kotekan::restServer::instance().port();
}

/// POST @p body to @p path on the test's REST server; true for a 200.
bool post(const std::string& path, const json& body) {
    return restClient::instance().make_request_blocking(path, body, "127.0.0.1", port()).first;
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

/// A CentiSpace GnssHalfSymbols on three tracker slots (PRNs 1, 2, 3) at 40 MS/s, records of 16
/// hops of 20 samples, with slots_config /cs_slots holding @p block_pairs.
struct Halves {
    static constexpr int REC_HOPS = 16, CHAN_HOPS = 512;
    const std::string out_dir = "/tmp/test_gnss_prn_map_" + std::to_string(getpid());
    kotekan::Config config;
    std::shared_ptr<metadataPool> pool;
    Buffer rec, chan;
    kotekan::bufferContainer buffers;
    std::unique_ptr<kotekan::Stage> halves;
    bool started = false;
    long long n_rec = 0, chan_hops = 0;
    int rec_i = 0, chan_i = 0;

    explicit Halves(const std::vector<std::vector<int>>& block_pairs) :
        pool(metadataPool::create(16, sizeof(GnssChanMetadata), "pool", "GnssChanMetadata")),
        rec(4, 3 * gnss::record_stride(0) * sizeof(float), pool, "rec", "standard", 0, false, false,
            std::vector<int>{}, true),
        chan(4, CHAN_HOPS * 3 * sizeof(float) * 2, pool, "chan", "standard", 0, false, false,
             std::vector<int>{}, true) {
        std::filesystem::create_directories(out_dir);
        const std::vector<std::vector<int>> pairs = {{1, 100}, {2, 200}};
        config.update_config(json{{"log_level", "warn"},
                                  {"cs_slots",
                                   {{"kotekan_update_endpoint", "json"},
                                    {"prns", {1, 2, 3}},
                                    {"at_hop", -1},
                                    {"pairs", block_pairs}}},
                                  {"halves",
                                   {{"cpu_affinity", {0}},
                                    {"rec_buf", "rec"},
                                    {"chan_buf", "chan"},
                                    {"signal", "CS_1176"},
                                    {"prns", {1, 2, 3}},
                                    {"pairs", pairs},
                                    {"f_offset", 10e6},
                                    {"channel_ids", {4, 5, 6}},
                                    {"despread_channels", {4, 5}},
                                    {"out_dir", out_dir},
                                    {"fft_length", 20},
                                    {"sample_rate", 40e6},
                                    {"spectrum_length", 10},
                                    {"hops_per_record", REC_HOPS},
                                    {"slots_config", "/cs_slots"}}}});
        kotekan::configUpdater::instance().apply_config(config);
        rec.register_producer("test");
        chan.register_producer("test");
        buffers.add_buffer("rec", &rec);
        buffers.add_buffer("chan", &chan);
        halves.reset(kotekan::StageFactoryRegistry::get_registered_stages()
                         .at("GnssHalfSymbols")
                         ->create(config, "/halves", buffers));
    }
    ~Halves() {
        if (started) {
            rec.send_shutdown_signal();
            chan.send_shutdown_signal();
            halves->stop();
            halves->join();
        }
        kotekan::configUpdater::instance().reset();
        std::filesystem::remove_all(out_dir);
    }
    std::vector<std::vector<int>> block_pairs() {
        return config.get<std::vector<std::vector<int>>>("/cs_slots", "pairs");
    }

    /// Feed @p n records whose slot @p loud has a prompt power 100 times the others', so only a
    /// pair whose pilot is in that slot is despread, with zero-valued channels 4000 hops ahead.
    void feed(int n, int loud) {
        const int stride = gnss::record_stride(0);
        for (int k = 0; k < n; ++k, ++n_rec) {
            for (; chan_hops < n_rec * REC_HOPS + 4000; chan_hops += CHAN_HOPS) {
                BOOST_REQUIRE(chan.wait_for_empty_frame("test", chan_i));
                chan.allocate_new_metadata_object(chan_i);
                get_gnss_chan_metadata(&chan, chan_i)->sample_seq = chan_hops * 20;
                chan.mark_frame_full("test", chan_i);
                chan_i = (chan_i + 1) % chan.num_frames;
            }
            BOOST_REQUIRE(rec.wait_for_empty_frame("test", rec_i));
            rec.allocate_new_metadata_object(rec_i);
            get_gnss_chan_metadata(&rec, rec_i)->sample_seq = n_rec * REC_HOPS * 20;
            float* r = (float*)rec.frames[rec_i];
            std::memset(r, 0, rec.frame_size);
            // A second apart, so a file opened again for a pair has another name.
            const double utc = 1.8e9 + n_rec;
            for (int p = 0; p < 3; ++p) {
                float* slot = r + p * stride;
                slot[gnss::REC_PRN] = (float)(p + 1);
                slot[gnss::REC_P_RE] = p == loud ? 10.0f : 1.0f;
                slot[gnss::REC_P_ENERGY] = 1.0f;
                slot[gnss::REC_NCHAN] = 2.0f;
                std::memcpy(&slot[gnss::RECORD_UTC_SLOT], &utc, sizeof(utc));
            }
            rec.mark_frame_full("test", rec_i);
            rec_i = (rec_i + 1) % rec.num_frames;
        }
    }

    /// get_status's row for pilot @p prn, once there is one with at least @p n periods (within
    /// 20 s), or null.
    json row(int prn, long long n) {
        for (int i = 0; i < 200; ++i) {
            const auto reply = restClient::instance().make_request_blocking(
                "/halves/get_status", {}, "127.0.0.1", port());
            if (reply.first)
                for (const json& r : json::parse(reply.second))
                    if (r.at("prn") == prn && r.at("n_period").get<long long>() >= n)
                        return r;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        return json();
    }

    /// Whether get_status has no row for pilot @p prn within 20 s.
    bool no_row(int prn) {
        for (int i = 0; i < 200; ++i) {
            const auto reply = restClient::instance().make_request_blocking(
                "/halves/get_status", {}, "127.0.0.1", port());
            bool found = false;
            if (reply.first)
                for (const json& r : json::parse(reply.second))
                    found = found || r.at("prn") == prn;
            if (reply.first && !found)
                return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        return false;
    }
};

/// An update of Halves' block: its prns with @p pairs.
json halves_update(const std::vector<std::vector<int>>& pairs) {
    return {{"prns", {1, 2, 3}}, {"at_hop", -1}, {"pairs", pairs}};
}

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

// GnssHalfSymbols refuses a block update whose pairs it cannot despread: a pilot not in prns, a
// pair that is not two PRNs, or a data PRN with no CentiSpace code (G2 shifts 0..2046).
BOOST_AUTO_TEST_CASE(halves_take_their_block) {
    const std::vector<std::vector<int>> pairs = {{1, 100}, {2, 200}};
    Halves h(pairs);
    BOOST_CHECK(!post("/cs_slots", halves_update({{7, 100}})));
    BOOST_CHECK(!post("/cs_slots", halves_update({{1}})));
    BOOST_CHECK(!post("/cs_slots", halves_update({{1, 3000}})));
    BOOST_CHECK(!post("/cs_slots", {{"prns", {1, 1, 3}}, {"at_hop", -1}, {"pairs", pairs}}));
    BOOST_CHECK(h.block_pairs() == pairs);
    const std::vector<std::vector<int>> next = {{3, 300}, {1, 100}};
    BOOST_CHECK(post("/cs_slots", halves_update(next)));
    BOOST_CHECK(h.block_pairs() == next);
}

BOOST_AUTO_TEST_CASE(halves_refuse_a_bad_initial_block) {
    BOOST_CHECK_EXCEPTION(Halves({{9, 100}}), std::runtime_error, [](const std::runtime_error& e) {
        return std::string(e.what()).find("pilot 9 is not in prns") != std::string::npos;
    });
    kotekan::configUpdater::instance().reset();
}

// The workers change over to a new set between two records: a pair in both sets keeps its file
// and its periods, and a pair dropped leaves get_status.
BOOST_AUTO_TEST_CASE(halves_change_over) {
    Halves h({{1, 100}, {2, 200}});
    h.halves->start();
    h.started = true;
    // Pilot 1's periods have their middle chips 125 records apart, from record 187.
    h.feed(260, 0);
    const json a = h.row(1, 1);
    BOOST_REQUIRE_MESSAGE(!a.is_null(), "pilot 1 recorded no period");

    BOOST_REQUIRE(post("/cs_slots", halves_update({{1, 100}, {3, 300}})));
    h.feed(260, 0);
    const json b = h.row(1, a.at("n_period").get<long long>() + 1);
    BOOST_REQUIRE_MESSAGE(!b.is_null(), "pilot 1 recorded no period after the update");
    BOOST_CHECK_EQUAL(b.at("path"), a.at("path"));
    BOOST_CHECK_EQUAL(b.at("data_prn"), 100);

    // No pair is loud now, so one record in 256 goes to the workers.
    BOOST_REQUIRE(post("/cs_slots", halves_update({{2, 200}})));
    h.feed(300, 0);
    BOOST_CHECK(h.no_row(1));
    BOOST_CHECK_EQUAL(std::filesystem::file_size(b.at("path").get<std::string>()),
                      56 * b.at("n_period").get<std::uintmax_t>());
}
