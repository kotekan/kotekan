#define BOOST_TEST_MODULE "test_bufferGains"

#include "Config.hpp"                // for Config
#include "NDArray.hpp"               // for NDArray
#include "Telescope.hpp"             // for Telescope
#include "buffer.hpp"                // for Buffer
#include "bufferContainer.hpp"       // for bufferContainer
#include "bufferGains.hpp"           // for bufferGains
#include "chordMetadata.hpp"         // for get_chord_metadata, chordMetadata
#include "configUpdater.hpp"         // for configUpdater
#include "kotekanLoggingFixture.hpp" // for kotekan_logging_fixture
#include "metadataFactory.hpp"       // for metadataFactory
#include "modp_b64.hpp"              // for modp_b64_encode, modp_b64_encode_len
#include "prometheusMetrics.hpp"     // for Metrics
#include "restClient.hpp"
#include "restServer.hpp"
#include "test_utils.hpp" // for add_test_telescope_config
#include "visUtil.hpp"    // for current_time, double_to_ts

#include "json.hpp" // for json

#include <algorithm>                         // for fill
#include <boost/test/included/unit_test.hpp> // for BOOST_CHECK_EQUAL, BOOST_REQUIRE
#include <cmath>                             // for nanf
#include <complex>                           // for complex
#include <memory>                            // for unique_ptr, make_unique, shared_ptr
#include <stdexcept>                         // for runtime_error
#include <string>                            // for string
#include <vector>                            // for vector

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::configUpdater;
using kotekan::metadataFactory;
using kotekan::restServer;
using kotekan::prometheus::Metrics;
using json = nlohmann::json;
using cfloat = std::complex<float>;

BOOST_GLOBAL_FIXTURE(kotekan_logging_fixture);

struct server {
    server() {
        restServer::instance().start(std::vector<std::string>{"127.0.0.1"}, 0);
    }
};
BOOST_GLOBAL_FIXTURE(server);

// The test telescope has 2 dishes.
static const int num_polarizations = 2;
static const int num_dishes = 2;
static const int num_elements = num_polarizations * num_dishes;
static const std::vector<int> local_freq = {5, 7, 9};
static const int num_local_freq = 3;
static const cfloat unit = {1.0f, 0.0f};

// A gains array as the calibration service posts it: base64 of the complex64 values.
static json gain_json(const std::vector<cfloat>& gains, const std::vector<size_t>& shape) {
    const size_t len = gains.size() * sizeof(cfloat);
    std::string encoded(modp_b64_encode_len(len), '\0');
    encoded.resize(modp_b64_encode(&encoded[0], reinterpret_cast<const char*>(gains.data()), len));
    return {{"shape", shape}, {"dtype", "complex64"}, {"encoding", "base64"}, {"data", encoded}};
}

// An update with gains[f * num_elements + e] for freq_id[f].
static json update(const std::string& id, const std::vector<int>& freq_id,
                   const std::vector<cfloat>& gains) {
    return {{"update_id", id},
            {"freq_id", freq_id},
            {"gain", gain_json(gains, {freq_id.size(), size_t(num_elements)})}};
}

// gains[f * num_elements + e] = freq_id[f] + i e, so a frame shows where each row came from.
static std::vector<cfloat> labelled(const std::vector<int>& freq_id) {
    std::vector<cfloat> gains;
    for (int f : freq_id)
        for (int e = 0; e < num_elements; ++e)
            gains.emplace_back(float(f), float(e));
    return gains;
}

static bool metric_has(const std::string& line) {
    return Metrics::instance().serialize().find(line) != std::string::npos;
}

// The gains buffer, read as a consumer would.
struct gainStream {
    std::unique_ptr<Buffer> buf;
    int num_consumed = 0;

    gainStream(const std::shared_ptr<metadataPool>& pool, const std::string& name, int num_frames,
               bool raw = true) {
        buf = std::make_unique<Buffer>(num_frames, num_local_freq * num_elements * sizeof(cfloat),
                                       pool, name, "ndarray", 0, false, false, std::vector<int>{},
                                       true);
        buf->ensure_frame_desc(gains_frame_desc(num_local_freq, num_polarizations, num_dishes));
        if (raw)
            buf->register_consumer("test");
    }

    // Consume the next frame and check it holds `expected`, [F][E] in local frequency order.
    void consume(const std::vector<cfloat>& expected) {
        const int frame_id = num_consumed % buf->num_frames;
        BOOST_REQUIRE_EQUAL(
            buf->wait_for_full_frame_timeout("test", frame_id, double_to_ts(current_time() + 2.0)),
            0);
        const cfloat* frame = reinterpret_cast<const cfloat*>(buf->frames[frame_id]);
        BOOST_CHECK(get_chord_metadata(buf.get(), frame_id)->get_coarse_freq() == local_freq);
        const std::vector<cfloat> got(frame, frame + num_local_freq * num_elements);
        BOOST_CHECK_MESSAGE(got == expected,
                            buf->buffer_name << ": wrong gains in frame " << num_consumed);
        buf->mark_frame_empty("test", frame_id);
        ++num_consumed;
    }

    // True if no frame arrives within `seconds`.
    bool quiet(double seconds) {
        return buf->wait_for_full_frame_timeout("test", num_consumed % buf->num_frames,
                                                double_to_ts(current_time() + seconds))
               == 1;
    }
};

// The config of one bufferGains stage `name`, fed by the updatable block of the same name and
// the clock buffer "clock". Each test uses its own name: metrics and endpoints are global.
static json make_config(const std::string& name, const json& initial_block) {
    json cfg;
    cfg["type"] = "config";
    cfg["log_level"] = "WARN";
    cfg["cpu_affinity"] = std::vector<int>{0};
    add_test_telescope_config(cfg);
    cfg["gps_time"]["frame0_nano"] = 1760000000000000000LL;
    cfg["chord_pool"] = {{"kotekan_metadata_pool", "chordMetadata"}, {"num_metadata_objects", 32}};
    cfg["updatable_config"][name] = initial_block;
    cfg["updatable_config"][name]["kotekan_update_endpoint"] = "json";
    cfg["num_local_freq"] = num_local_freq;
    cfg["num_polarizations"] = num_polarizations;
    cfg["num_dishes"] = num_dishes;
    cfg[name]["kotekan_stage"] = "bufferGains";
    cfg[name]["updatable_config"]["gains"] = "/updatable_config/" + name;
    cfg[name]["metadata_source"] = "clock";
    cfg[name]["out_buf"] = "gains_out";
    return cfg;
}

// Everything a test needs to run the stage: the clock, the output stream and the stage itself.
struct harness {
    Config config;
    std::shared_ptr<metadataPool> pool;
    std::unique_ptr<Buffer> clock;
    std::unique_ptr<gainStream> out;
    bufferContainer bc;
    std::unique_ptr<bufferGains> stage;
    const std::string path;

    harness(const std::string& name, const json& cfg, bool raw = true) :
        path("/updatable_config/" + name) {
        config.update_config(cfg);
        configUpdater::instance().apply_config(config);
        Telescope::instance(config);
        metadataFactory mfac(config);
        pool = mfac.build_pools()["chord_pool"];
        clock = std::make_unique<Buffer>(1, 1, pool, "clock", "standard", 0, false, false,
                                         std::vector<int>{}, true);
        clock->register_producer("test");
        out = std::make_unique<gainStream>(pool, "gains_out", raw ? 4 : 3, raw);
        bc.add_buffer("clock", clock.get());
        bc.add_buffer("gains_out", out->buf.get());
        stage = std::make_unique<bufferGains>(config, "/" + name, bc);
    }

    // restClient reports true only for HTTP 200. Deferred requests are
    // distinguished from rejected ones by their entry in /status.
    bool post(const json& data) {
        return restClient::instance()
            .make_request_blocking(path, data, "127.0.0.1", restServer::instance().port())
            .first;
    }

    json status() {
        const auto reply = restClient::instance().make_request_blocking(
            path + "/status", {}, "127.0.0.1", restServer::instance().port());
        BOOST_REQUIRE(reply.first);
        return json::parse(reply.second);
    }

    json accepted() {
        return configUpdater::instance().snapshot(config).at(json::json_pointer(path));
    }

    // Start the stage and give it its frequencies.
    void start() {
        stage->start();
        BOOST_REQUIRE(clock->wait_for_empty_frame("test", 0) != nullptr);
        clock->allocate_new_metadata_object(0);
        get_chord_metadata(clock.get(), 0)->set_fpga_seq_num(1);
        get_chord_metadata(clock.get(), 0)->set_coarse_freq(local_freq);
        clock->mark_frame_full("test", 0);
    }

    ~harness() {
        out->buf->send_shutdown_signal();
        stage->stop();
        stage->join();
        configUpdater::instance().reset();
    }
};

BOOST_AUTO_TEST_CASE(test_default_then_updates) {
    auto cfg = make_config(
        "gains", {{"update_id", "initial"}, {"freq_id", json::array()}, {"gain", json::object()}});
    cfg["gain_queue_size"] = 1;
    harness h("gains", cfg);
    h.start();

    // The initial block has no gains, so the first frame holds the default unit gains.
    h.out->consume(std::vector<cfloat>(num_local_freq * num_elements, unit));

    // An update with the frequency ids in another order, and one that is not in coarse_freq.
    json u1 = update("u1", {9, 100, 5, 7}, labelled({9, 100, 5, 7}));
    BOOST_CHECK(h.post(u1));
    h.out->consume(labelled(local_freq));

    // Updates missing a frequency, with the wrong element count, with another dtype, or
    // holding a NaN are ignored and counted, not fatal, and produce no frame.
    json u2 = update("u2", {5, 9}, labelled({5, 9}));
    BOOST_CHECK(!h.post(u2));
    json u3 = {{"update_id", "u3"},
               {"freq_id", local_freq},
               {"gain", gain_json(std::vector<cfloat>(num_local_freq * 3, unit),
                                  {size_t(num_local_freq), 3})}};
    BOOST_CHECK(!h.post(u3));
    json u4 = update("u4", local_freq, labelled(local_freq));
    u4["gain"]["dtype"] = "complex128";
    BOOST_CHECK(!h.post(u4));
    std::vector<cfloat> nan_gains = labelled(local_freq);
    nan_gains[1] = {std::nanf(""), 0.0f};
    json u6 = update("u6", local_freq, nan_gains);
    BOOST_CHECK(!h.post(u6));
    BOOST_CHECK(h.out->quiet(0.3));
    BOOST_CHECK(metric_has("kotekan_buffergains_invalid_update_count{stage_name=\"/gains\"} 4"));
    BOOST_CHECK(metric_has("kotekan_buffergains_update_count{stage_name=\"/gains\"} 2"));

    // An empty gain object goes back to the default gains.
    json u5 = {{"update_id", "u5"}, {"freq_id", json::array()}, {"gain", json::object()}};
    BOOST_CHECK(h.post(u5));
    h.out->consume(std::vector<cfloat>(num_local_freq * num_elements, unit));
}

BOOST_AUTO_TEST_CASE(test_bad_array) {
    harness h("arrays", make_config("arrays", update("startup", local_freq, labelled(local_freq))));
    h.start();
    h.out->consume(labelled(local_freq));

    // Only gain {} resets to the default. A zero-row array has no local frequencies.
    json empty = update("empty", {}, {});
    BOOST_CHECK(!h.post(empty));
    const std::vector<int> repeated{5, 7, 9, 5};
    BOOST_CHECK(!h.post(update("duplicate", repeated, labelled(repeated))));

    // Each invalid id narrows to 5 and each invalid shape to [3, 4].
    for (const auto& id : json::array({5.75, 4294967301ULL, -4294967291LL})) {
        json u = update("bad_id", local_freq, labelled(local_freq));
        u["freq_id"][0] = id;
        BOOST_CHECK(!h.post(u));
    }
    for (const auto& shape : json::array({{3.25, 4}, {3, 4294967300ULL}})) {
        json u = update("bad_shape", local_freq, labelled(local_freq));
        u["gain"]["shape"] = shape;
        BOOST_CHECK(!h.post(u));
    }
    BOOST_CHECK(h.out->quiet(0.3));
    BOOST_CHECK(metric_has("kotekan_buffergains_invalid_update_count{stage_name=\"/arrays\"} 7"));
}

BOOST_AUTO_TEST_CASE(test_early_update_missing_frequency) {
    harness h("early", make_config("early", update("startup", local_freq, labelled(local_freq))));
    json u = update("incomplete", {5, 9}, labelled({5, 9}));
    BOOST_CHECK(!h.post(u));
    BOOST_CHECK_EQUAL(h.status()["requests"][0]["state"], "pending");
    h.start();
    h.out->consume(labelled(local_freq));
    BOOST_CHECK_EQUAL(h.status()["requests"][0]["state"], "rejected");
    BOOST_CHECK_EQUAL(h.accepted()["update_id"], "startup");
    BOOST_CHECK(metric_has("kotekan_buffergains_invalid_update_count{stage_name=\"/early\"} 1"));
}

BOOST_AUTO_TEST_CASE(test_early_update_with_all_frequencies) {
    harness h("complete", make_config("complete", {{"update_id", "startup"},
                                                   {"freq_id", json::array()},
                                                   {"gain", json::object()}}));
    json u = update("early", local_freq, labelled(local_freq));
    BOOST_CHECK(!h.post(u));
    h.start();
    h.out->consume(labelled(local_freq));
    BOOST_CHECK_EQUAL(h.status()["requests"][0]["state"], "accepted");
    BOOST_CHECK_EQUAL(h.accepted()["update_id"], "early");
}

BOOST_AUTO_TEST_CASE(test_initial_block_with_gains) {
    // Gains in the config block, as choco can provide at startup, are the first frame.
    const std::vector<int> freq_id = {7, 9, 5};
    harness h("gains_init",
              make_config("gains_init", update("startup", freq_id, labelled(freq_id))));
    h.start();
    h.out->consume(labelled(local_freq));
}

BOOST_AUTO_TEST_CASE(test_bad_initial_block) {
    // A malformed initial block is a config error and fails construction.
    json block = update("startup", local_freq, labelled(local_freq));
    block["gain"]["dtype"] = "complex128";
    const json cfg = make_config("gains_bad", block);
    BOOST_CHECK_THROW(harness h("gains_bad", cfg), std::runtime_error);
    configUpdater::instance().reset();
}

BOOST_AUTO_TEST_CASE(test_gains_reader) {
    // A stage polling the gains takes every frame produced since it last looked and keeps the
    // newest; with no new frame it keeps what it has.
    chordMetadata metadata; // register the metadata type from the static library
    auto pool = metadataPool::create(8, sizeof(chordMetadata), "reader_pool", "chordMetadata");
    Buffer buf(4, num_local_freq * num_elements * sizeof(cfloat), pool, "reader_gains", "standard",
               0, false, false, std::vector<int>{}, true);
    buf.register_producer("producer");
    gainsReader reader(&buf, "reader");

    auto produce = [&](int frame_id, float value) {
        cfloat* frame = (cfloat*)buf.wait_for_empty_frame("producer", frame_id);
        BOOST_REQUIRE(frame != nullptr);
        std::fill(frame, frame + num_local_freq * num_elements, cfloat(value, -value));
        buf.allocate_new_metadata_object(frame_id);
        get_chord_metadata(&buf, frame_id)->set_coarse_freq(local_freq);
        buf.mark_frame_full("producer", frame_id);
    };

    std::vector<cfloat> gains(num_local_freq * num_elements);
    produce(0, 1);
    produce(1, 2);
    BOOST_CHECK_EQUAL(reader.update(local_freq, gains, 0), 2);
    BOOST_CHECK_EQUAL(reader.frame_id(), 1);
    BOOST_CHECK(gains == std::vector<cfloat>(gains.size(), cfloat(2, -2)));

    BOOST_CHECK_EQUAL(reader.update(local_freq, gains, 0), 0);
    BOOST_CHECK(gains == std::vector<cfloat>(gains.size(), cfloat(2, -2)));

    produce(2, 3);
    BOOST_CHECK_EQUAL(reader.update(local_freq, gains, 0), 1);
    BOOST_CHECK_EQUAL(reader.frame_id(), 2);
    BOOST_CHECK(gains == std::vector<cfloat>(gains.size(), cfloat(3, -3)));
    buf.send_shutdown_signal();
    BOOST_CHECK_EQUAL(reader.update(local_freq, gains, 1), 0);
    BOOST_CHECK(gains == std::vector<cfloat>(gains.size(), cfloat(3, -3)));
}

static json timed(const std::string& id, uint64_t seq, const std::vector<int>& frequencies,
                  float value) {
    auto data = update(id, frequencies,
                       std::vector<cfloat>(frequencies.size() * num_elements, cfloat(value, 0)));
    data["start_time"] = ts_to_double(Telescope::instance().to_time(seq));
    return data;
}

static json initial() {
    return {{"update_id", "initial"},
            {"start_time", 0.0},
            {"freq_id", json::array()},
            {"gain", json::object()}};
}

BOOST_AUTO_TEST_CASE(test_scheduled_gains) {
    auto cfg = make_config("timed", initial());
    harness h("timed", cfg, false);
    // The initial frame and both switches must fit before the slower reader starts.
    BOOST_REQUIRE_EQUAL(h.status()["capacity"], 2);
    gainsReader n2(h.out->buf.get(), "n2");
    gainsReader phase(h.out->buf.get(), "phase");
    h.start();
    std::vector<cfloat> gain(num_elements * num_local_freq);
    BOOST_REQUIRE_EQUAL(n2.update(local_freq, gain, 90), 1);
    BOOST_CHECK(gain.front() == unit);

    // Accept both, in reverse time order, while sample 90 is being processed.
    BOOST_REQUIRE(h.post(timed("B", 200, local_freq, 3)));
    BOOST_CHECK(!h.post(timed("conflict", 200, local_freq, 5)));
    BOOST_REQUIRE(h.post(timed("A", 100, local_freq, 2)));
    BOOST_CHECK(!h.post(timed("C", 150, local_freq, 4)));
    BOOST_CHECK_EQUAL(h.accepted()["update_id"], "initial");
    const auto future = h.status()["scheduled"];
    BOOST_REQUIRE_EQUAL(future.size(), 2);
    BOOST_CHECK_EQUAL(future[0]["fpga_seq_num"], 100);
    BOOST_CHECK_EQUAL(future[1]["fpga_seq_num"], 200);

    for (auto* reader : {&n2, &phase}) {
        reader->update(local_freq, gain, 99);
        BOOST_CHECK(gain.front() == unit);
        BOOST_CHECK_EQUAL(reader->update(local_freq, gain, 100), 1);
        BOOST_CHECK(gain.front() == cfloat(2, 0));
        BOOST_CHECK_EQUAL(reader->update(local_freq, gain, 199), 0);
        BOOST_CHECK(gain.front() == cfloat(2, 0));
        BOOST_CHECK_EQUAL(reader->update(local_freq, gain, 200), 1);
        BOOST_CHECK(gain.front() == cfloat(3, 0));
        if (reader == &n2)
            BOOST_CHECK(!h.post(timed("C", 300, local_freq, 4)));
    }
    BOOST_CHECK_EQUAL(h.accepted()["update_id"], "B");
    BOOST_CHECK(!h.post(timed("late", 150, local_freq, 4)));
    BOOST_CHECK(h.post(timed("C", 300, local_freq, 4)));
    for (auto* reader : {&phase, &n2}) {
        BOOST_CHECK_EQUAL(reader->update(local_freq, gain, 301), 1);
        BOOST_CHECK(gain.front() == cfloat(4, 0));
    }
}

BOOST_AUTO_TEST_CASE(test_shared_gains) {
    auto cfg = make_config("shared", initial());
    cfg["peer"] = cfg["shared"];
    cfg["peer"]["out_buf"] = "other";
    cfg["peer"]["metadata_source"] = "other_clock";
    harness h("shared", cfg, false);
    Buffer clock(1, 1, h.pool, "other_clock", "standard", 0, false, false, std::vector<int>{},
                 true);
    clock.register_producer("test");
    gainStream out(h.pool, "other", 3, false);
    h.bc.add_buffer("other_clock", &clock);
    h.bc.add_buffer("other", out.buf.get());
    bufferGains stage(h.config, "/peer", h.bc);
    gainsReader a(h.out->buf.get(), "a"), b(out.buf.get(), "b");
    std::vector<cfloat> gain(num_local_freq * num_elements);
    const std::vector<int> other{2, 4, 6};
    const std::vector<int> all{6, 9, 4, 7, 2, 5};

    BOOST_CHECK(!h.post(timed("A", 100, all, 2)));
    BOOST_CHECK(!h.post(timed("B", 200, all, 3)));
    h.start();
    BOOST_REQUIRE_EQUAL(a.update(local_freq, gain, 90), 1);
    BOOST_CHECK(gain.front() == unit);
    BOOST_CHECK_EQUAL(h.status()["requests"].size(), 2);
    stage.start();
    BOOST_REQUIRE(clock.wait_for_empty_frame("test", 0));
    clock.allocate_new_metadata_object(0);
    get_chord_metadata(&clock, 0)->set_coarse_freq(other);
    clock.mark_frame_full("test", 0);
    BOOST_REQUIRE_EQUAL(b.update(other, gain, 90), 1);
    BOOST_REQUIRE_EQUAL(h.status()["scheduled"].size(), 2);
    const auto before = h.accepted();
    BOOST_CHECK(!h.post(timed("partial", 150, local_freq, 8)));
    BOOST_CHECK(h.accepted() == before);
    for (auto seq : {100, 200}) {
        BOOST_CHECK_EQUAL(a.update(local_freq, gain, seq), 1);
        BOOST_CHECK(gain.front() == cfloat(seq / 100 + 1, 0));
        BOOST_CHECK_EQUAL(b.update(other, gain, seq), 1);
        BOOST_CHECK(gain.front() == cfloat(seq / 100 + 1, 0));
    }
    auto next = update("labelled", all, labelled(all));
    next["start_time"] = 0.0;
    BOOST_CHECK(h.post(next));
    BOOST_CHECK_EQUAL(b.update(other, gain, 201), 1);
    BOOST_CHECK(gain == labelled(other));
    BOOST_CHECK_EQUAL(a.update(local_freq, gain, 201), 1);
    BOOST_CHECK(gain == labelled(local_freq));
    BOOST_CHECK_EQUAL(h.accepted()["update_id"], "labelled");
    out.buf->send_shutdown_signal();
    stage.stop();
    stage.join();
}
