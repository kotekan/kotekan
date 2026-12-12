#define BOOST_TEST_MODULE "test_basebandBeamReadout"

#include "BasebandMetadata.hpp"      // for BasebandMetadata
#include "Config.hpp"                // for Config
#include "Telescope.hpp"             // for Telescope
#include "basebandApiManager.hpp"    // for basebandApiManager
#include "basebandBeamReadout.hpp"   // for basebandBeamReadout
#include "buffer.hpp"                // for Buffer
#include "bufferContainer.hpp"       // for bufferContainer
#include "chordMetadata.hpp"         // for get_chord_metadata, chordMetadata
#include "configUpdater.hpp"         // for configUpdater
#include "kotekanLoggingFixture.hpp" // for kotekan_logging_fixture
#include "metadataFactory.hpp"       // for metadataFactory
#include "restClient.hpp"            // for restClient
#include "restServer.hpp"            // for restServer
#include "test_utils.hpp"            // for add_test_telescope_config

#include "json.hpp" // for json

#include <algorithm>                         // for min
#include <boost/test/included/unit_test.hpp> // for BOOST_CHECK_EQUAL, BOOST_REQUIRE
#include <chrono>                            // for milliseconds
#include <map>                               // for map
#include <memory>                            // for shared_ptr, static_pointer_cast
#include <stdint.h>                          // for int64_t, int8_t, uint64_t
#include <string>                            // for string, to_string
#include <thread>                            // for sleep_for
#include <time.h>                            // for timespec, clock_gettime
#include <tuple>                             // for tuple
#include <utility>                           // for pair
#include <vector>                            // for vector

using kotekan::basebandApiManager;
using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::configUpdater;
using kotekan::metadataFactory;
using kotekan::restServer;
using json = nlohmann::json;

BOOST_GLOBAL_FIXTURE(kotekan_logging_fixture);

// Frames laid out as the GPU beamformer makes them: [beam, frequency, polarization, time,
// (real, imaginary)], with the frequencies on both sides of the 400 MHz reference of the
// trigger.
static const std::vector<int> freq_ids = {1600, 2048, 4096, 7168}; // 312.5, 400, 800, 1400 MHz
static const int num_freq = 4;
static const int num_beams = 3;
static const int64_t samples_per_frame = 64;
static const int ring_frames = 16;
static const int64_t seq0 = 1000000;

static int8_t sample(int64_t seq, int beam, int freq_idx, int pol, int c) {
    return int8_t(uint8_t(3 * seq + 7 * beam + 41 * freq_idx + 13 * pol + 5 * c));
}

// The first sample of a frame
static int64_t frame_seq(int64_t frame_index) {
    return seq0 + frame_index * samples_per_frame;
}

static void feed_frame(Buffer& in, int64_t frame_index) {
    const int frame_id = frame_index % in.num_frames;
    int8_t* frame = (int8_t*)in.wait_for_empty_frame("test", frame_id);
    BOOST_REQUIRE(frame != nullptr);
    const int64_t seq = frame_seq(frame_index);
    for (int b = 0; b < num_beams; ++b)
        for (int f = 0; f < num_freq; ++f)
            for (int p = 0; p < 2; ++p)
                for (int64_t t = 0; t < samples_per_frame; ++t)
                    for (int c = 0; c < 2; ++c)
                        *frame++ = sample(seq + t, b, f, p, c);
    in.allocate_new_metadata_object(frame_id);
    auto meta = get_chord_metadata(&in, frame_id);
    meta->set_fpga_seq_num(seq);
    meta->set_coarse_freq(freq_ids);
    meta->dims = 6;
    meta->set_array_dimension(0, 1, "Thi", samples_per_frame);
    meta->set_array_dimension(1, num_beams, "B", 1);
    meta->set_array_dimension(2, num_freq, "F", 1);
    meta->set_array_dimension(3, 2, "P", 1);
    meta->set_array_dimension(4, samples_per_frame, "T", 1);
    meta->set_array_dimension(5, 2, "C", 1);
    in.mark_frame_full("test", frame_id);
}

// POST a dump of the beams for `length` samples arriving at seq `start` at the reference
// frequency, or from the earliest sample of the ring if `start` is negative. Returns
// whether the API took the request, and its reply.
static std::pair<bool, std::string> post_dump(uint64_t event_id, int64_t start, int64_t length,
                                              double dm, double dm_error,
                                              const std::vector<int>& beams,
                                              bool beamformed = true) {
    const timespec ts = Telescope::instance().to_time(std::max<int64_t>(start, 0));
    json request = {{"event_id", event_id},
                    {"start_unix_seconds", start < 0 ? -1 : ts.tv_sec},
                    {"start_unix_nano", ts.tv_nsec},
                    {"duration_nano", length * int64_t(Telescope::instance().seq_length_nsec())},
                    {"dm", dm},
                    {"dm_error", dm_error},
                    {"file_path", "dumps"}};
    if (beamformed)
        request["beamformed"] = true;
    if (!beams.empty())
        request["beams"] = beams;
    return restClient::instance().make_request_blocking("/baseband", request, "127.0.0.1",
                                                        restServer::instance().port());
}

// Request a dump as `post_dump` does and return the start and length the API assigned to
// each frequency.
static std::map<int, std::pair<int64_t, int64_t>> request_dump(uint64_t event_id, int64_t start,
                                                               int64_t length, double dm,
                                                               double dm_error,
                                                               const std::vector<int>& beams) {
    const auto reply = post_dump(event_id, start, length, dm, dm_error, beams);
    BOOST_REQUIRE(reply.first);
    const json slices = json::parse(reply.second);
    BOOST_REQUIRE_EQUAL(slices.size(), freq_ids.size());
    std::map<int, std::pair<int64_t, int64_t>> dumps;
    for (int freq_id : freq_ids) {
        const json& slice = slices.at(std::to_string(freq_id));
        dumps[freq_id] = {slice.at("start_fpga"), slice.at("length_fpga")};
    }
    return dumps;
}

// The dump of one beam and frequency of an event, as the test expects it
struct expected_dump {
    // The samples of the dump, [start, end)
    int64_t start;
    int64_t end;
    // The first sample that the ring had
    int64_t time0;
    // The samples to read now, [next, until)
    int64_t next;
    int64_t until;
};

// event, in-frame frequency index, beam
using dump_key = std::tuple<uint64_t, int, int>;

// Take the next output frame, check its samples against its metadata and return the metadata.
// The caller marks the frame empty.
static std::shared_ptr<BasebandMetadata> check_frame(Buffer& out, int out_frame_id) {
    timespec timeout;
    clock_gettime(CLOCK_REALTIME, &timeout);
    timeout.tv_sec += 5;
    BOOST_REQUIRE_EQUAL(out.wait_for_full_frame_timeout("test", out_frame_id, timeout), 0);
    const int8_t* frame = (const int8_t*)out.wait_for_full_frame("test", out_frame_id);
    auto meta = std::static_pointer_cast<BasebandMetadata>(out.get_metadata(out_frame_id));
    int freq_idx = 0;
    while (freq_idx < num_freq && freq_ids[freq_idx] != int64_t(meta->freq_id))
        ++freq_idx;
    BOOST_REQUIRE_LT(freq_idx, num_freq);
    BOOST_REQUIRE_GE(meta->beam, 0);
    BOOST_REQUIRE_LT(meta->beam, num_beams);
    BOOST_CHECK_EQUAL(meta->num_elements, 4);
    BOOST_CHECK_EQUAL(meta->first_packet_recv_time, 0.);
    // A frame has the samples of the dump in one input frame
    const int64_t in_frame_end = frame_seq((meta->frame_fpga_seq - seq0) / samples_per_frame + 1);
    BOOST_REQUIRE_EQUAL(meta->valid_to, std::min(int64_t(meta->event_end_fpga), in_frame_end)
                                            - meta->frame_fpga_seq);

    bool data_ok = true;
    for (int p = 0; p < 2; ++p)
        for (int64_t t = 0; t < samples_per_frame; ++t)
            for (int c = 0; c < 2; ++c)
                data_ok &= frame[(p * samples_per_frame + t) * 2 + c]
                           == (t < meta->valid_to
                                   ? sample(meta->frame_fpga_seq + t, meta->beam, freq_idx, p, c)
                                   : 0);
    BOOST_CHECK_MESSAGE(data_ok, "wrong samples for freq_id "
                                     << meta->freq_id << ", beam " << meta->beam
                                     << " in the frame at seq " << meta->frame_fpga_seq);
    return meta;
}

// Read output frames until each of the `expected` dumps has the samples up to its `until`.
// Each frame must be the next one of one of the dumps.
static void check_dumps(Buffer& out, int& out_frame_id,
                        std::map<dump_key, expected_dump> expected) {
    size_t num_left = expected.size();
    while (num_left > 0) {
        const auto meta = check_frame(out, out_frame_id);
        int freq_idx = 0;
        while (freq_ids[freq_idx] != int64_t(meta->freq_id))
            ++freq_idx;
        const auto dump = expected.find({meta->event_id, freq_idx, meta->beam});
        BOOST_REQUIRE_MESSAGE(dump != expected.end(), "unexpected frame of event "
                                                          << meta->event_id << ", freq_id "
                                                          << meta->freq_id << ", beam "
                                                          << meta->beam);
        expected_dump& e = dump->second;
        BOOST_REQUIRE_LT(e.next, e.until);
        BOOST_CHECK_EQUAL(meta->frame_fpga_seq, e.next);
        BOOST_CHECK_EQUAL(int64_t(meta->event_start_fpga), e.start);
        BOOST_CHECK_EQUAL(int64_t(meta->event_end_fpga), e.end);
        BOOST_CHECK_EQUAL(int64_t(meta->time0_fpga), e.time0);
        e.next += meta->valid_to;
        if (e.next >= e.until)
            --num_left;
        out.mark_frame_empty("test", out_frame_id);
        out_frame_id = (out_frame_id + 1) % out.num_frames;
    }
}

// Expect the samples [start, start + length) of the `beams` of a frequency, all of them
static void expect(std::map<dump_key, expected_dump>& expected, uint64_t event_id, int freq_idx,
                   const std::vector<int>& beams, int64_t start, int64_t length) {
    for (int beam : beams)
        expected[{event_id, freq_idx, beam}] = {start, start + length, start, start,
                                                start + length};
}

// The status of each frequency of an event
static json get_status(uint64_t event_id) {
    const auto reply = restClient::instance().make_request_blocking(
        "/baseband?event_id=" + std::to_string(event_id), {}, "127.0.0.1",
        restServer::instance().port());
    BOOST_REQUIRE(reply.first);
    const json status = json::parse(reply.second);
    BOOST_REQUIRE_EQUAL(status.size(), freq_ids.size());
    return status;
}

// Whether the dump of every frequency of an event has ended
static bool ended(const json& status) {
    for (const json& dump : status)
        if (dump.at("status") != "done" && dump.at("status") != "error")
            return false;
    return true;
}

// Wait until the dump of every frequency of an event has ended, and check its `reason`. The
// dump must end with an error if it has a reason, unless `done` is set: it is then done, and
// the reason says what it does not have.
static void check_status(uint64_t event_id, const std::string& reason, bool done = false) {
    json status = get_status(event_id);
    for (int i = 0; !ended(status) && i < 500; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        status = get_status(event_id);
    }
    for (const json& dump : status) {
        BOOST_CHECK_EQUAL(dump.at("status").get<std::string>(),
                          reason.empty() || done ? "done" : "error");
        BOOST_CHECK_EQUAL(dump.value("reason", ""), reason);
        BOOST_CHECK(dump.value("beamformed", false));
    }
}

// Shuts the test's buffers down when it ends, also on a failed requirement, and waits for the
// stage's threads, which use its members, before the stage is destroyed.
struct shutdown_stage {
    Buffer& in;
    Buffer& out;
    kotekan::Stage& stage;
    ~shutdown_stage() {
        in.send_shutdown_signal();
        out.send_shutdown_signal();
        stage.join();
    }
};

BOOST_AUTO_TEST_CASE(test_beam_dumps) {
    json cfg;
    cfg["type"] = "config";
    cfg["log_level"] = "WARN";
    cfg["cpu_affinity"] = std::vector<int>{0};
    add_test_telescope_config(cfg);
    cfg["gps_time"] = {{"frame0_nano", 1767225600000000000}};
    cfg["chord_pool"] = {{"kotekan_metadata_pool", "chordMetadata"}, {"num_metadata_objects", 64}};
    cfg["baseband_pool"] = {{"kotekan_metadata_pool", "BasebandMetadata"},
                            {"num_metadata_objects", 128}};
    cfg["num_polarizations"] = 2;
    cfg["num_elements"] = 128;
    cfg["beam_readout"] = {{"kotekan_stage", "basebandBeamReadout"},
                           {"in_buf", "beams"},
                           {"out_buf", "dump"},
                           {"bb_num_beams", num_beams},
                           {"num_local_freq", num_freq},
                           {"num_frames_buffer", ring_frames},
                           {"max_dump_samples", 700}};

    Config config;
    config.update_config(cfg);
    configUpdater::instance().apply_config(config);
    Telescope::instance(config);

    restServer::instance().start(std::vector<std::string>{"127.0.0.1"}, 0);
    basebandApiManager::instance().register_with_server(&restServer::instance());

    metadataFactory mfac(config);
    auto pools = mfac.build_pools();
    Buffer in(ring_frames + 4, num_beams * num_freq * 2 * samples_per_frame * 2,
              pools["chord_pool"], "beams", "standard", 0, false, false, std::vector<int>{}, true);
    Buffer out(64, 2 * samples_per_frame * 2, pools["baseband_pool"], "dump", "standard", 0, false,
               false, std::vector<int>{}, true);
    in.register_producer("test");
    out.register_consumer("test");

    bufferContainer bc;
    bc.add_buffer("beams", &in);
    bc.add_buffer("dump", &out);
    basebandBeamReadout stage(config, "/beam_readout", bc);
    stage.start();
    shutdown_stage shutdown{in, out, stage};

    const std::vector<int> all_beams = {0, 1, 2};
    std::map<dump_key, expected_dump> expected;
    int out_frame_id = 0;

    int64_t num_fed = 0;
    while (num_fed < 12)
        feed_frame(in, num_fed++);

    // The stage registers its frequencies with the API on its first frame, so a request
    // before then queues nothing. Wait for it with a request that ends with an error.
    for (int i = 0; json::parse(post_dump(90, seq0, 10, 0., 0., {num_beams}).second).empty(); ++i) {
        BOOST_REQUIRE_LT(i, 500);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    check_status(90, "Beams not in the stage: 3.");

    // A dispersed event arriving at 400 MHz in frame 9. Each frequency is dumped at its own
    // delay: the 312.5 MHz samples have not arrived, the others are in the ring.
    const int64_t start1 = frame_seq(9) + 37;
    auto dumps1 = request_dump(1, start1, 100, 0.1, 0.02, {});
    BOOST_CHECK_LT(dumps1[7168].first, dumps1[4096].first);
    BOOST_CHECK_LT(dumps1[4096].first, start1);
    BOOST_REQUIRE_GE(dumps1[7168].first, seq0);
    BOOST_REQUIRE_LE(start1 + 100, frame_seq(num_fed));
    BOOST_REQUIRE_GE(dumps1[1600].first, frame_seq(num_fed));
    // A second event while the first is open, with some of the same samples of beams 0 and 2
    const int64_t start2 = frame_seq(9) + 5;
    request_dump(2, start2, 2 * samples_per_frame, 0., 0., {2, 0, 2});
    for (int freq_idx : {3, 2, 1})
        expect(expected, 1, freq_idx, all_beams, dumps1[freq_ids[freq_idx]].first,
               dumps1[freq_ids[freq_idx]].second);
    for (int freq_idx : {3, 2, 1, 0})
        expect(expected, 2, freq_idx, {0, 2}, start2, 2 * samples_per_frame);
    check_dumps(out, out_frame_id, expected);
    check_status(2, "");
    BOOST_CHECK(!ended(get_status(1)));

    // A second beamformed request with an event's identifier is refused, as are one with a
    // negative beam and one with beams that is not beamformed. A request that is not
    // beamformed is not for this stage.
    BOOST_CHECK(!post_dump(1, start2, 10, 0., 0., {}).first);
    BOOST_CHECK(!post_dump(91, start2, 10, 0., 0., {-1}).first);
    BOOST_CHECK(!post_dump(91, start2, 10, 0., 0., {0}, false).first);
    BOOST_CHECK(json::parse(post_dump(91, start2, 10, 0., 0., {}, false).second).empty());

    // The 312.5 MHz samples of the first event arrive
    while (num_fed < 24)
        feed_frame(in, num_fed++);
    BOOST_REQUIRE_LE(dumps1[1600].first + dumps1[1600].second, frame_seq(num_fed));
    expected.clear();
    expect(expected, 1, 0, all_beams, dumps1[1600].first, dumps1[1600].second);
    check_dumps(out, out_frame_id, expected);
    check_status(1, "");

    // Once the stage has read frame 39, the ring holds the frames 24 to 39
    while (num_fed < 40)
        feed_frame(in, num_fed++);
    request_dump(3, frame_seq(39), samples_per_frame, 0., 0., {1});
    expected.clear();
    for (int freq_idx : {3, 2, 1, 0})
        expect(expected, 3, freq_idx, {1}, frame_seq(39), samples_per_frame);
    check_dumps(out, out_frame_id, expected);

    // A request whose first samples have left the ring starts at the ring's first sample
    const int64_t start4 = frame_seq(22) + 5;
    request_dump(4, start4, 4 * samples_per_frame, 0., 0., {});
    expected.clear();
    for (int freq_idx : {3, 2, 1, 0})
        expect(expected, 4, freq_idx, all_beams, start4, 4 * samples_per_frame);
    for (auto& dump : expected)
        dump.second.time0 = dump.second.next = frame_seq(24);
    check_dumps(out, out_frame_id, expected);
    check_status(4, "Samples of the dump were not in the ring.", true);

    // A request without a start time is for the first samples of the ring
    request_dump(5, -1, samples_per_frame + 10, 0., 0., {0});
    expected.clear();
    for (int freq_idx : {3, 2, 1, 0})
        expect(expected, 5, freq_idx, {0}, frame_seq(24), samples_per_frame + 10);
    check_dumps(out, out_frame_id, expected);
    check_status(5, "");

    // A request longer than max_dump_samples is cut down to its middle
    request_dump(6, frame_seq(25), 900, 0., 0., {2});
    expected.clear();
    for (int freq_idx : {3, 2, 1, 0})
        expect(expected, 6, freq_idx, {2}, frame_seq(25) + 100, 700);
    check_dumps(out, out_frame_id, expected);
    check_status(6, "");

    // Requests for samples that have left the ring, and for samples further ahead of the
    // newest frame than max_request_ahead_s, end with an error
    request_dump(7, frame_seq(10), samples_per_frame, 0., 0., {});
    check_status(7, "No data captured.");
    const int64_t ahead8 = 61e9 / Telescope::instance().seq_length_nsec();
    request_dump(8, frame_seq(num_fed) + ahead8, 10, 0., 0., {});
    check_status(8, "Requested data is further ahead than max_request_ahead_s.");
    BOOST_CHECK(out.is_frame_empty(out_frame_id));

    // A dump of more frames than the output buffer has, which the test does not read. The
    // readout waits and the ring moves on: all the frames here are fed while it waits.
    const int64_t start9 = frame_seq(num_fed);
    request_dump(9, start9, 10 * samples_per_frame, 0., 0., {});
    while (num_fed < 76)
        feed_frame(in, num_fed++);
    // The frames that were copied are intact. A frequency that lost samples to the ring is
    // done if it has some of them, and ends with an error if it has none.
    json status9 = get_status(9);
    for (int i = 0; !ended(status9) || !out.is_frame_empty(out_frame_id); ++i) {
        BOOST_REQUIRE_LT(i, 1000);
        if (out.is_frame_empty(out_frame_id)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        } else {
            const auto meta = check_frame(out, out_frame_id);
            BOOST_CHECK_EQUAL(meta->event_id, uint64_t(9));
            BOOST_CHECK_EQUAL(int64_t(meta->event_start_fpga), start9);
            out.mark_frame_empty("test", out_frame_id);
            out_frame_id = (out_frame_id + 1) % out.num_frames;
        }
        status9 = get_status(9);
    }
    int num_partial = 0;
    for (const json& dump : status9) {
        if (dump.at("status") == "error") {
            BOOST_CHECK_EQUAL(dump.at("reason").get<std::string>(), "No data captured.");
            ++num_partial;
        } else if (dump.contains("reason")) {
            BOOST_CHECK_EQUAL(dump.at("reason").get<std::string>(),
                              "Samples of the dump were not in the ring.");
            ++num_partial;
        }
    }
    BOOST_CHECK_GT(num_partial, 0);

    // The readout goes on with the requests after it
    request_dump(10, frame_seq(num_fed - 1), samples_per_frame, 0., 0., {0});
    expected.clear();
    for (int freq_idx : {3, 2, 1, 0})
        expect(expected, 10, freq_idx, {0}, frame_seq(num_fed - 1), samples_per_frame);
    check_dumps(out, out_frame_id, expected);
    check_status(10, "");

    // The readout waits for samples that are further ahead than the ring is long. A beam
    // that the stage does not have is left out and named in the status.
    const int64_t start11 = frame_seq(num_fed + ring_frames + 4);
    request_dump(11, start11, samples_per_frame, 0., 0., {1, num_beams});
    while (frame_seq(num_fed) < start11 + samples_per_frame)
        feed_frame(in, num_fed++);
    expected.clear();
    for (int freq_idx : {3, 2, 1, 0})
        expect(expected, 11, freq_idx, {1}, start11, samples_per_frame);
    check_dumps(out, out_frame_id, expected);
    check_status(11, "Beams not in the stage: 3.", true);
}
