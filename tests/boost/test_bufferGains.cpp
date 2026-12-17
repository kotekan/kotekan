#define BOOST_TEST_MODULE "test_bufferGains"

#include "Config.hpp"                // for Config
#include "Telescope.hpp"             // for Telescope
#include "buffer.hpp"                // for Buffer
#include "bufferContainer.hpp"       // for bufferContainer
#include "bufferGains.hpp"           // for bufferGains, gainsReader, gains_frame_desc
#include "chordMetadata.hpp"         // for get_chord_metadata, chordMetadata
#include "configUpdater.hpp"         // for configUpdater
#include "kotekanLoggingFixture.hpp" // for kotekan_logging_fixture
#include "metadataFactory.hpp"       // for metadataFactory
#include "modp_b64.hpp"              // for modp_b64_encode, modp_b64_encode_len
#include "prometheusMetrics.hpp"     // for Metrics
#include "restClient.hpp"            // for restClient
#include "restServer.hpp"            // for restServer
#include "test_utils.hpp"            // for add_test_telescope_config
#include "visUtil.hpp"               // for ts_to_double

#include "json.hpp" // for json

#include <algorithm>                         // for fill
#include <boost/test/included/unit_test.hpp> // for BOOST_CHECK_EQUAL, BOOST_REQUIRE
#include <cmath>                             // for nanf
#include <complex>                           // for complex
#include <memory>                            // for unique_ptr, make_unique, shared_ptr
#include <stdexcept>                         // for runtime_error
#include <stdint.h>                          // for int64_t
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
static const int num_local_freq = 3;
static const std::vector<int> local_freq = {5, 7, 9};
static const cfloat unit = {1.0f, 0.0f};
// FPGA samples per gains frame, and the seq of the first frame
static const int64_t T = 100;
static const int64_t seq0 = 1000;
// Frames in each gains buffer
static const int num_frames = 3;

// A gains array as the calibration service posts it: base64 of the complex64 values.
static json gain_json(const std::vector<cfloat>& gains, const std::vector<size_t>& shape) {
    const size_t len = gains.size() * sizeof(cfloat);
    std::string encoded(modp_b64_encode_len(len), '\0');
    encoded.resize(modp_b64_encode(&encoded[0], reinterpret_cast<const char*>(gains.data()), len));
    return {{"shape", shape}, {"dtype", "complex64"}, {"encoding", "base64"}, {"data", encoded}};
}

// An update with gains[f * num_elements + e] for freq_id[f], applying at the next frame.
static json update(const std::string& id, const std::vector<int>& freq_id,
                   const std::vector<cfloat>& gains) {
    return {{"update_id", id},
            {"start_time", 0.},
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

static std::vector<cfloat> unit_gains() {
    return std::vector<cfloat>(num_local_freq * num_elements, unit);
}

// The Unix time of FPGA sample `seq`.
static double time_of(int64_t seq) {
    return ts_to_double(Telescope::instance().to_time(seq));
}

static bool metric_has(const std::string& line) {
    return Metrics::instance().serialize().find(line) != std::string::npos;
}

// A gains buffer, read as a consumer would.
struct gainStream {
    std::unique_ptr<Buffer> buf;
    std::vector<int> freq;
    int num_consumed = 0;

    gainStream(const std::shared_ptr<metadataPool>& pool, const std::string& name,
               const std::vector<int>& freq) : freq(freq) {
        buf = std::make_unique<Buffer>(num_frames, num_local_freq * num_elements * sizeof(cfloat),
                                       pool, name, "ndarray", 0, false, false, std::vector<int>{},
                                       true);
        buf->ensure_frame_desc(gains_frame_desc(T, num_local_freq, num_polarizations, num_dishes));
        buf->register_consumer("test");
    }

    // Consume the next frame and check it holds `expected`, [F][E] in local frequency order.
    void consume(const std::vector<cfloat>& expected, const std::string& id) {
        const int frame_id = num_consumed % buf->num_frames;
        BOOST_REQUIRE(buf->wait_for_full_frame("test", frame_id) != nullptr);
        const auto meta = get_chord_metadata(buf.get(), frame_id);
        BOOST_CHECK_EQUAL(meta->get_fpga_seq_num(), seq0 + num_consumed * T);
        BOOST_CHECK_EQUAL(meta->get_time_downsampling_fpga(), T);
        BOOST_CHECK(meta->get_coarse_freq() == freq);
        BOOST_CHECK_EQUAL(meta->get_update_id(), id);
        const cfloat* frame = reinterpret_cast<const cfloat*>(buf->frames[frame_id]);
        const std::vector<cfloat> got(frame, frame + num_local_freq * num_elements);
        BOOST_CHECK_MESSAGE(got == expected,
                            buf->buffer_name << ": wrong gains in frame " << num_consumed);
        buf->mark_frame_empty("test", frame_id);
        ++num_consumed;
    }

    // Consume frames up to (excluding) frame `n`.
    void consume_until(int n, const std::vector<cfloat>& expected, const std::string& id) {
        while (num_consumed < n)
            consume(expected, id);
    }

    // Wait until the producer has filled the buffer, so that exactly num_frames frames past the
    // consumed ones have been produced.
    void wait_until_full() {
        const int frame_id = (num_consumed + buf->num_frames - 1) % buf->num_frames;
        BOOST_REQUIRE(buf->wait_for_full_frame("test", frame_id) != nullptr);
    }
};

// The config shared by all stages, with a telescope that has GPS time.
static json base_config() {
    json cfg;
    cfg["type"] = "config";
    cfg["log_level"] = "WARN";
    cfg["cpu_affinity"] = std::vector<int>{0};
    add_test_telescope_config(cfg);
    cfg["gps_time"] = {{"frame0_nano", 1767225600000000000}};
    cfg["chord_pool"] = {{"kotekan_metadata_pool", "chordMetadata"}, {"num_metadata_objects", 32}};
    cfg["num_local_freq"] = num_local_freq;
    cfg["num_polarizations"] = num_polarizations;
    cfg["num_dishes"] = num_dishes;
    cfg["gains_lifetime_in_samples"] = T;
    return cfg;
}

// One bufferGains stage with its clock buffers and output buffer.
struct numaHalf {
    std::vector<std::unique_ptr<Buffer>> clocks;
    std::unique_ptr<gainStream> out;
    std::unique_ptr<bufferGains> stage;

    // Start the stage and give it its frequencies, split evenly over the clocks, and first seq.
    void start() {
        stage->start();
        const size_t num_freq = out->freq.size() / clocks.size();
        for (size_t c = 0; c < clocks.size(); ++c) {
            Buffer* const clock = clocks[c].get();
            BOOST_REQUIRE(clock->wait_for_empty_frame("test", 0) != nullptr);
            clock->allocate_new_metadata_object(0);
            get_chord_metadata(clock, 0)->set_fpga_seq_num(seq0);
            get_chord_metadata(clock, 0)->set_coarse_freq(std::vector<int>(
                out->freq.begin() + c * num_freq, out->freq.begin() + (c + 1) * num_freq));
            clock->mark_frame_full("test", 0);
        }
    }
};

// Config and stages sharing the updatable block `/updatable_config/<name>`, one stage per entry
// of `freqs`, named <name>_<i>, each with `num_clocks` metadata sources. Each test uses its own
// name: metrics and endpoints are global.
struct harness {
    const std::string name;
    const std::string path;
    Config config;
    std::shared_ptr<metadataPool> pool;
    bufferContainer bc;
    std::vector<numaHalf> halves;

    harness(const std::string& name, const json& initial_block,
            const std::vector<std::vector<int>>& freqs = {local_freq}, size_t num_clocks = 1) :
        name(name), path("/updatable_config/" + name), halves(freqs.size()) {
        json cfg = base_config();
        cfg["updatable_config"][name] = initial_block;
        cfg["updatable_config"][name]["kotekan_update_endpoint"] = "json";
        for (size_t i = 0; i < freqs.size(); ++i) {
            const std::string stage = stage_name(i);
            cfg[stage]["kotekan_stage"] = "bufferGains";
            cfg[stage]["updatable_config"]["gains"] = path;
            if (num_clocks == 1) {
                cfg[stage]["metadata_source"] = clock_name(i, 0);
            } else {
                for (size_t c = 0; c < num_clocks; ++c)
                    cfg[stage]["metadata_source"].push_back(clock_name(i, c));
            }
            cfg[stage]["out_buf"] = stage + "_out";
        }
        config.update_config(cfg);
        configUpdater::instance().apply_config(config);
        Telescope::instance(config);
        metadataFactory mfac(config);
        pool = mfac.build_pools()["chord_pool"];
        for (size_t i = 0; i < freqs.size(); ++i) {
            const std::string stage = stage_name(i);
            for (size_t c = 0; c < num_clocks; ++c) {
                halves[i].clocks.push_back(std::make_unique<Buffer>(1, 1, pool, clock_name(i, c),
                                                                    "standard", 0, false, false,
                                                                    std::vector<int>{}, true));
                halves[i].clocks.back()->register_producer("test");
                bc.add_buffer(clock_name(i, c), halves[i].clocks.back().get());
            }
            halves[i].out = std::make_unique<gainStream>(pool, stage + "_out", freqs[i]);
            bc.add_buffer(stage + "_out", halves[i].out->buf.get());
        }
        for (size_t i = 0; i < freqs.size(); ++i)
            halves[i].stage = std::make_unique<bufferGains>(config, "/" + stage_name(i), bc);
    }

    std::string stage_name(size_t i) const {
        return name + "_" + std::to_string(i);
    }

    std::string clock_name(size_t i, size_t c) const {
        return stage_name(i) + "_clock" + (c == 0 ? "" : std::to_string(c));
    }

    gainStream& out(size_t i = 0) {
        return *halves[i].out;
    }

    // POST an update; true for HTTP 200.
    bool post(const json& data) {
        return restClient::instance()
            .make_request_blocking(path, data, "127.0.0.1", restServer::instance().port())
            .first;
    }

    // The update_id of the block in the config, as /config reports it.
    std::string config_update_id() {
        return config.get_full_config_json().at(json::json_pointer(path + "/update_id"));
    }

    std::string invalid_count(size_t i, int n) {
        return "kotekan_buffergains_invalid_update_count{stage_name=\"/" + stage_name(i) + "\"} "
               + std::to_string(n);
    }

    ~harness() {
        for (auto& h : halves) {
            h.out->buf->send_shutdown_signal();
            for (auto& clock : h.clocks)
                clock->send_shutdown_signal();
            h.stage->stop();
        }
        for (auto& h : halves)
            h.stage->join();
        configUpdater::instance().reset();
    }
};

static const json default_block = {{"update_id", "initial"},
                                   {"start_time", 0.},
                                   {"freq_id", json::array()},
                                   {"gain", json::object()}};

BOOST_AUTO_TEST_CASE(test_metadata_source_list) {
    // One metadata source per frequency, as CHIME's voltage buffers: the frequencies are theirs,
    // in list order
    harness h("listed", default_block, {local_freq}, local_freq.size());
    h.halves[0].start();
    h.out().consume(unit_gains(), "initial");
    h.out().wait_until_full();
    BOOST_CHECK(h.post(update("u1", local_freq, labelled(local_freq))));
    h.out().consume_until(1 + num_frames, unit_gains(), "initial");
    h.out().consume(labelled(local_freq), "u1");
}

BOOST_AUTO_TEST_CASE(test_untimed_updates) {
    harness h("untimed", default_block);

    // Before the stage knows its frequencies, POSTs are refused (503) without counting them as
    // invalid.
    BOOST_CHECK(!h.post(update("early", local_freq, labelled(local_freq))));
    BOOST_CHECK(!metric_has(h.invalid_count(0, 1)));

    h.halves[0].start();
    h.out().consume(unit_gains(), "initial");

    // An update with the frequency ids in another order and one that is not local applies from
    // the next frame not yet produced.
    h.out().wait_until_full();
    BOOST_CHECK(h.post(update("u1", {9, 100, 5, 7}, labelled({9, 100, 5, 7}))));
    BOOST_CHECK_EQUAL(h.config_update_id(), "u1");
    h.out().consume_until(1 + num_frames, unit_gains(), "initial");
    h.out().consume(labelled(local_freq), "u1");

    // Malformed updates are rejected (400), counted, and do not reach the config or the frames.
    std::vector<json> bad;
    bad.push_back(update("missing_freq", {5, 9}, labelled({5, 9})));
    bad.push_back(update("dup_freq", {5, 7, 9, 5}, labelled({5, 7, 9, 5})));
    bad.push_back(update("empty_rows", {}, {}));
    bad.push_back({{"update_id", "elements"},
                   {"start_time", 0.},
                   {"freq_id", local_freq},
                   {"gain", gain_json(std::vector<cfloat>(num_local_freq * 3, unit),
                                      {size_t(num_local_freq), 3})}});
    bad.push_back(update("dtype", local_freq, labelled(local_freq)));
    bad.back()["gain"]["dtype"] = "complex128";
    std::vector<cfloat> nan_gains = labelled(local_freq);
    nan_gains[1] = {std::nanf(""), 0.0f};
    bad.push_back(update("nan", local_freq, nan_gains));
    bad.push_back(update("", local_freq, labelled(local_freq)));
    bad.push_back(
        update(std::string(gains_update_id_length + 1, 'x'), local_freq, labelled(local_freq)));
    for (const auto& id : json::array({5.75, 4294967301ULL, -4294967291LL})) {
        bad.push_back(update("bad_id", local_freq, labelled(local_freq)));
        bad.back()["freq_id"][0] = id;
    }
    bad.push_back(update("bad_shape", local_freq, labelled(local_freq)));
    bad.back()["gain"]["shape"] = {3.25, 4};
    for (const json& u : bad)
        BOOST_CHECK_MESSAGE(!h.post(u), "accepted " << u.at("update_id"));
    BOOST_CHECK(metric_has(h.invalid_count(0, int(bad.size()))));
    BOOST_CHECK_EQUAL(h.config_update_id(), "u1");

    // An empty gain object goes back to the default gains.
    h.out().wait_until_full();
    json u2 = default_block;
    u2["update_id"] = "u2";
    BOOST_CHECK(h.post(u2));
    h.out().consume_until(h.out().num_consumed + num_frames, labelled(local_freq), "u1");
    h.out().consume(unit_gains(), "u2");
    BOOST_CHECK(metric_has("kotekan_buffergains_update_count{stage_name=\"/untimed_0\"} 3"));
}

BOOST_AUTO_TEST_CASE(test_timed_updates) {
    harness h("timed", default_block);
    h.halves[0].start();
    h.out().consume(unit_gains(), "initial");

    // A start time within frame 5 applies from frame 6.
    json u1 = update("u1", local_freq, labelled(local_freq));
    u1["start_time"] = time_of(seq0 + 5 * T + 50);
    BOOST_CHECK(h.post(u1));
    // An update starting before a queued one is rejected, and so is one without a start time,
    // which would start now.
    json u0 = update("u0", local_freq, labelled(local_freq));
    u0["start_time"] = time_of(seq0 + 4 * T);
    BOOST_CHECK(!h.post(u0));
    BOOST_CHECK(!h.post(update("now", local_freq, labelled(local_freq))));
    BOOST_CHECK(metric_has(h.invalid_count(0, 2)));
    h.out().consume_until(6, unit_gains(), "initial");
    h.out().consume_until(10, labelled(local_freq), "u1");

    // A late update, for a frame already produced, applies from the next frame.
    h.out().wait_until_full();
    json u2 = default_block;
    u2["update_id"] = "u2";
    u2["start_time"] = time_of(seq0 + 10 * T);
    BOOST_CHECK(h.post(u2));
    h.out().consume_until(10 + num_frames, labelled(local_freq), "u1");
    h.out().consume(unit_gains(), "u2");
    BOOST_CHECK(metric_has("kotekan_buffergains_late_update_count{stage_name=\"/timed_0\"} 1"));
}

BOOST_AUTO_TEST_CASE(test_both_halves) {
    const std::vector<int> other_freq = {2, 4, 6};
    const std::vector<int> all_freq = {6, 9, 4, 7, 2, 5};
    harness h("halves", default_block, {local_freq, other_freq});
    h.halves[0].start();
    h.out(0).consume(unit_gains(), "initial");

    // Refused while the second half does not know its frequencies. (A start time inside frame
    // 7, so that rounding cannot move it across a frame boundary, applies from frame 8.)
    json u1 = update("u1", all_freq, labelled(all_freq));
    u1["start_time"] = time_of(seq0 + 7 * T + 50);
    BOOST_CHECK(!h.post(u1));

    h.halves[1].start();
    h.out(1).consume(unit_gains(), "initial");

    // An update lacking a frequency of either half is rejected by both.
    json partial = update("partial", local_freq, labelled(local_freq));
    partial["start_time"] = time_of(seq0 + 4 * T);
    BOOST_CHECK(!h.post(partial));
    BOOST_CHECK(metric_has(h.invalid_count(1, 1)));
    BOOST_CHECK_EQUAL(h.config_update_id(), "initial");

    // A complete update switches both halves at the same sample.
    BOOST_CHECK(h.post(u1));
    h.out(0).consume_until(8, unit_gains(), "initial");
    h.out(1).consume_until(8, unit_gains(), "initial");
    h.out(0).consume(labelled(local_freq), "u1");
    h.out(1).consume(labelled(other_freq), "u1");
}

BOOST_AUTO_TEST_CASE(test_initial_block_with_gains) {
    // Gains in the config block, as after a restart from /config, are the first frame.
    const std::vector<int> freq_id = {7, 9, 5};
    harness h("gains_init", update("startup", freq_id, labelled(freq_id)));
    h.halves[0].start();
    h.out().consume(labelled(local_freq), "startup");
}

BOOST_AUTO_TEST_CASE(test_initial_block_in_future) {
    // An initial block with a future start time applies from then; the default gains until then.
    {
        Config config;
        config.update_config(base_config());
        Telescope::instance(config);
    }
    json block = update("startup", local_freq, labelled(local_freq));
    block["start_time"] = time_of(seq0 + 3 * T);
    harness h("future_init", block);
    h.halves[0].start();
    h.out().consume_until(3, unit_gains(), "default");
    h.out().consume(labelled(local_freq), "startup");
}

BOOST_AUTO_TEST_CASE(test_bad_initial_block) {
    // A malformed initial block is a config error and fails construction.
    json block = update("startup", local_freq, labelled(local_freq));
    block["gain"]["dtype"] = "complex128";
    BOOST_CHECK_THROW(harness h("gains_bad", block), std::runtime_error);
    configUpdater::instance().reset();
}

BOOST_AUTO_TEST_CASE(test_gains_reader) {
    // A consumer reads one gains frame per frame of its own.
    chordMetadata metadata; // register the metadata type from the static library
    auto pool = metadataPool::create(8, sizeof(chordMetadata), "reader_pool", "chordMetadata");
    Buffer buf(2, num_local_freq * num_elements * sizeof(cfloat), pool, "reader_gains", "standard",
               0, false, false, std::vector<int>{}, true);
    buf.register_producer("producer");
    gainsReader reader(&buf, "reader");

    auto produce = [&](int frame_id, int64_t seq, float value, const std::string& id) {
        cfloat* frame = (cfloat*)buf.wait_for_empty_frame("producer", frame_id);
        BOOST_REQUIRE(frame != nullptr);
        std::fill(frame, frame + num_local_freq * num_elements, cfloat(value, -value));
        buf.allocate_new_metadata_object(frame_id);
        const auto meta = get_chord_metadata(&buf, frame_id);
        meta->set_coarse_freq(local_freq);
        meta->set_fpga_seq_num(seq);
        if (!id.empty())
            meta->set_update_id(id);
        buf.mark_frame_full("producer", frame_id);
    };

    std::vector<cfloat> gains(num_local_freq * num_elements);
    produce(0, seq0, 1, "a");
    produce(1, seq0 + T, 2, "");
    BOOST_REQUIRE(reader.read(local_freq, seq0, gains));
    BOOST_CHECK_EQUAL(reader.update_id(), "a");
    BOOST_CHECK_EQUAL(reader.frame_id(), 0);
    BOOST_CHECK(gains == std::vector<cfloat>(gains.size(), cfloat(1, -1)));
    // A frame without an update_id, as read from a file
    BOOST_REQUIRE(reader.read(local_freq, seq0 + T, gains));
    BOOST_CHECK_EQUAL(reader.update_id(), "");
    BOOST_CHECK_EQUAL(reader.frame_id(), 1);
    BOOST_CHECK(gains == std::vector<cfloat>(gains.size(), cfloat(2, -2)));

    buf.send_shutdown_signal();
    BOOST_CHECK(!reader.read(local_freq, seq0 + 2 * T, gains));
}
