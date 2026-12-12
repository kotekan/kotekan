#define BOOST_TEST_MODULE "test_basebandReadout"

#include "BasebandMetadata.hpp"      // for BasebandMetadata
#include "Config.hpp"                // for Config
#include "Telescope.hpp"             // for Telescope
#include "basebandApiManager.hpp"    // for basebandApiManager
#include "basebandReadout.hpp"       // for basebandReadout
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

#include <algorithm>                         // for max, min
#include <boost/test/included/unit_test.hpp> // for BOOST_CHECK_EQUAL, BOOST_REQUIRE
#include <chrono>                            // for milliseconds
#include <cmath>                             // for abs, round
#include <map>                               // for map
#include <memory>                            // for shared_ptr, static_pointer_cast
#include <stdint.h>                          // for int64_t, uint8_t, uint32_t
#include <string>                            // for string, to_string
#include <thread>                            // for sleep_for
#include <time.h>                            // for timespec, clock_gettime
#include <vector>                            // for vector

using kotekan::basebandApiManager;
using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::configUpdater;
using kotekan::metadataFactory;
using kotekan::restServer;
using json = nlohmann::json;

BOOST_GLOBAL_FIXTURE(kotekan_logging_fixture);

// Frames laid out as the CRS capture makes them: [time, frequency, element], with the
// frequencies ascending and on both sides of the 400 MHz reference of the trigger.
static const std::vector<int> freq_ids = {1600, 2048, 4096, 7168}; // 312.5, 400, 800, 1400 MHz
static const int num_freq = 4;
static const int num_elements = 128;
static const int64_t samples_per_frame = 256;
static const int64_t dump_frame_samples = 64;
static const int64_t seq0 = 1000000;
static const double sample_period_s = 5.12e-6;

static uint8_t sample(int64_t seq, int freq_idx, int element) {
    return uint8_t(3 * seq + 41 * freq_idx + 7 * element);
}

static void feed_frame(Buffer& in, int64_t frame_index, const std::vector<int>& ids = freq_ids) {
    const int frame_id = frame_index % in.num_frames;
    uint8_t* frame = in.wait_for_empty_frame("test", frame_id);
    BOOST_REQUIRE(frame != nullptr);
    const int64_t seq = seq0 + frame_index * samples_per_frame;
    for (int64_t t = 0; t < samples_per_frame; ++t)
        for (int f = 0; f < num_freq; ++f)
            for (int e = 0; e < num_elements; ++e)
                frame[(t * num_freq + f) * num_elements + e] = sample(seq + t, f, e);
    // No first_packet_recv_time: the CRS capture does not record one.
    in.allocate_new_metadata_object(frame_id);
    auto meta = get_chord_metadata(&in, frame_id);
    meta->set_fpga_seq_num(seq);
    meta->set_coarse_freq(ids);
    in.mark_frame_full("test", frame_id);
}

// POST a dump of `length` samples arriving at seq `start` at the reference frequency, and
// return the reply: the slice the API assigned to each frequency it queued the dump for.
static json post_dump(uint64_t event_id, int64_t start, int64_t length, double dm, double dm_error,
                      bool beamformed = false) {
    const timespec ts = Telescope::instance().to_time(start);
    json request = {{"event_id", event_id},
                    {"start_unix_seconds", ts.tv_sec},
                    {"start_unix_nano", ts.tv_nsec},
                    {"duration_nano", length * int64_t(Telescope::instance().seq_length_nsec())},
                    {"dm", dm},
                    {"dm_error", dm_error},
                    {"file_path", "dumps"}};
    if (beamformed)
        request["beamformed"] = true;
    const auto reply = restClient::instance().make_request_blocking(
        "/baseband", request, "127.0.0.1", restServer::instance().port());
    BOOST_REQUIRE(reply.first);
    return json::parse(reply.second);
}

// Request a dump as `post_dump` does, retrying until the stage has registered its
// frequencies, and return the start and length the API assigned to each frequency.
static std::map<int, std::pair<int64_t, int64_t>> request_dump(uint64_t event_id, int64_t start,
                                                               int64_t length, double dm,
                                                               double dm_error,
                                                               bool beamformed = false) {
    json slices = post_dump(event_id, start, length, dm, dm_error, beamformed);
    for (int i = 0; slices.empty() && i < 500; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        slices = post_dump(event_id, start, length, dm, dm_error, beamformed);
    }
    BOOST_REQUIRE_EQUAL(slices.size(), freq_ids.size());
    std::map<int, std::pair<int64_t, int64_t>> dumps;
    for (int freq_id : freq_ids) {
        const json& slice = slices.at(std::to_string(freq_id));
        dumps[freq_id] = {slice.at("start_fpga"), slice.at("length_fpga")};
    }
    return dumps;
}

// Dispersion delay relative to 400 MHz, in samples
static double delay(int freq_id, double dm) {
    const double freq_MHz = Telescope::instance().to_freq_MHz(freq_id_t(freq_id));
    return 4.148808e3 * dm * (1. / (freq_MHz * freq_MHz) - 1. / (400. * 400.)) / sample_period_s;
}

// Read the next dump from `out` and check that it is the one of `freq_idx`, complete and in
// order, with the samples of [start, start + length).
static void check_dump(Buffer& out, int& out_frame_id, uint64_t event_id, int freq_idx,
                       int64_t start, int64_t length) {
    int64_t seq = start;
    while (seq < start + length) {
        timespec timeout;
        clock_gettime(CLOCK_REALTIME, &timeout);
        timeout.tv_sec += 5;
        BOOST_REQUIRE_EQUAL(out.wait_for_full_frame_timeout("test", out_frame_id, timeout), 0);
        const uint8_t* frame = out.wait_for_full_frame("test", out_frame_id);
        auto meta = std::static_pointer_cast<BasebandMetadata>(out.get_metadata(out_frame_id));
        BOOST_REQUIRE_EQUAL(int64_t(meta->freq_id), freq_ids[freq_idx]);
        BOOST_CHECK_EQUAL(meta->event_id, event_id);
        BOOST_CHECK_EQUAL(int64_t(meta->event_start_fpga), start);
        BOOST_CHECK_EQUAL(int64_t(meta->event_end_fpga), start + length);
        BOOST_CHECK_EQUAL(int64_t(meta->time0_fpga), start);
        BOOST_CHECK_EQUAL(meta->frame_fpga_seq, seq);
        BOOST_CHECK_EQUAL(meta->num_elements, num_elements);
        BOOST_CHECK_EQUAL(meta->first_packet_recv_time, 0.);
        const int64_t valid = std::min(dump_frame_samples, start + length - seq);
        BOOST_REQUIRE_EQUAL(meta->valid_to, valid);

        bool data_ok = true;
        for (int64_t t = 0; t < dump_frame_samples; ++t)
            for (int e = 0; e < num_elements; ++e)
                data_ok &= frame[t * num_elements + e]
                           == (t < valid ? sample(seq + t, freq_idx, e) : 0x88);
        BOOST_CHECK_MESSAGE(data_ok, "wrong samples for freq_id "
                                         << freq_ids[freq_idx] << " in the frame at seq " << seq);

        out.mark_frame_empty("test", out_frame_id);
        out_frame_id = (out_frame_id + 1) % out.num_frames;
        seq += valid;
    }
}

// Wait until the dump of every frequency of an event has ended in an error, and check the
// reason it gives.
static void check_error(uint64_t event_id, const std::string& reason) {
    json status;
    for (int i = 0; i < 500; ++i) {
        const auto reply = restClient::instance().make_request_blocking(
            "/baseband?event_id=" + std::to_string(event_id), {}, "127.0.0.1",
            restServer::instance().port());
        BOOST_REQUIRE(reply.first);
        status = json::parse(reply.second);
        bool ended = true;
        for (const json& dump : status)
            ended &= dump.at("status") == "error";
        if (ended)
            break;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    BOOST_REQUIRE_EQUAL(status.size(), freq_ids.size());
    for (const json& dump : status) {
        BOOST_CHECK_EQUAL(dump.at("status").get<std::string>(), "error");
        BOOST_CHECK_EQUAL(dump.value("reason", ""), reason);
    }
}

// Wait until the readout of an event at a frequency has ended, and return its status
static kotekan::basebandDumpStatus wait_read_out(int freq_id, uint64_t event_id) {
    using State = kotekan::basebandDumpStatus::State;
    auto* readout = basebandApiManager::instance().find_readout_manager(freq_id);
    BOOST_REQUIRE(readout != nullptr);
    for (int i = 0; i < 500; ++i) {
        const auto status = readout->find(event_id);
        if (status && (status->captured || status->state == State::ERROR))
            break;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    BOOST_REQUIRE(readout->find(event_id));
    return *readout->find(event_id);
}

// Shuts the test's buffers down when it ends, also on a failed requirement, so the stage's
// destructor does not wait on them forever.
struct shutdown_buffers {
    Buffer& in;
    Buffer& out;
    Buffer& beam;
    ~shutdown_buffers() {
        in.send_shutdown_signal();
        out.send_shutdown_signal();
        beam.send_shutdown_signal();
    }
};

BOOST_AUTO_TEST_CASE(test_dispersed_multifreq_dump) {
    json cfg;
    cfg["type"] = "config";
    cfg["log_level"] = "WARN";
    cfg["cpu_affinity"] = std::vector<int>{0};
    add_test_telescope_config(cfg);
    cfg["gps_time"] = {{"frame0_nano", 1767225600000000000}};
    cfg["chord_pool"] = {{"kotekan_metadata_pool", "chordMetadata"}, {"num_metadata_objects", 64}};
    cfg["baseband_pool"] = {{"kotekan_metadata_pool", "BasebandMetadata"},
                            {"num_metadata_objects", 64}};
    cfg["num_polarizations"] = 2;
    cfg["num_elements"] = num_elements;
    cfg["baseband"] = {{"kotekan_stage", "basebandReadout"},
                       {"in_buf", "voltage"},
                       {"out_buf", "dump"},
                       {"beam_buf", "beam_dump"},
                       {"num_local_freq", num_freq},
                       {"samples_per_data_set", samples_per_frame},
                       {"num_frames_buffer", 32},
                       {"max_dump_samples", 1000}};

    Config config;
    config.update_config(cfg);
    configUpdater::instance().apply_config(config);
    Telescope::instance(config);

    restServer::instance().start(std::vector<std::string>{"127.0.0.1"}, 0);
    basebandApiManager::instance().register_with_server(&restServer::instance());

    metadataFactory mfac(config);
    auto pools = mfac.build_pools();
    Buffer in(40, samples_per_frame * num_freq * num_elements, pools["chord_pool"], "voltage",
              "standard", 0, false, false, std::vector<int>{}, true);
    Buffer out(64, dump_frame_samples * num_elements, pools["baseband_pool"], "dump", "standard", 0,
               false, false, std::vector<int>{}, true);
    Buffer beam(8, dump_frame_samples * num_elements, pools["baseband_pool"], "beam_dump",
                "standard", 0, false, false, std::vector<int>{}, true);
    in.register_producer("test");
    out.register_consumer("test");
    beam.register_consumer("test");

    bufferContainer bc;
    bc.add_buffer("voltage", &in);
    bc.add_buffer("dump", &out);
    bc.add_buffer("beam_dump", &beam);
    basebandReadout stage(config, "/baseband", bc);
    stage.start();
    shutdown_buffers shutdown{in, out, beam};

    // The stage registers its frequencies with the API on its first frame, so a request
    // before then queues nothing.
    BOOST_CHECK(post_dump(0, seq0, 100, 0., 0.).empty());
    int64_t num_fed = 0;
    while (num_fed < 12)
        feed_frame(in, num_fed++);

    // A dispersed event arriving at 400 MHz in frame 10. Each frequency is dumped at its own
    // delay, widened by the DM error: before the reference time above 400 MHz, after it below.
    const int64_t start = seq0 + 10 * samples_per_frame + 37;
    const int64_t length = 300;
    const double dm = 0.1;
    const double dm_error = 0.02;
    auto dumps = request_dump(1, start, length, dm, dm_error);
    for (int freq_id : freq_ids) {
        const double first = std::min(delay(freq_id, dm - dm_error), delay(freq_id, dm + dm_error));
        const double last = std::max(delay(freq_id, dm - dm_error), delay(freq_id, dm + dm_error));
        BOOST_CHECK_LE(std::abs(dumps[freq_id].first - (start + std::round(first))), 1);
        BOOST_CHECK_LE(std::abs(dumps[freq_id].second - (length + std::round(last - first))), 1);
    }
    BOOST_CHECK_LT(dumps[7168].first, dumps[4096].first);
    BOOST_CHECK_LT(dumps[4096].first, start);
    BOOST_CHECK_EQUAL(dumps[2048].first, start);
    BOOST_CHECK_EQUAL(dumps[2048].second, length);
    BOOST_CHECK_GT(dumps[1600].first, start + 200);
    BOOST_CHECK_GT(dumps[1600].second, length + 100);

    // The dumps come out highest frequency first, which is the order the data arrived in.
    int out_frame_id = 0;
    for (int freq_idx : {3, 2, 1})
        check_dump(out, out_frame_id, 1, freq_idx, dumps[freq_ids[freq_idx]].first,
                   dumps[freq_ids[freq_idx]].second);

    // The end of the 312.5 MHz dump is in frame 12, which has not arrived: the readout waits.
    BOOST_REQUIRE_GE(dumps[1600].first + dumps[1600].second, seq0 + 12 * samples_per_frame);
    while (num_fed < 20)
        feed_frame(in, num_fed++);
    check_dump(out, out_frame_id, 1, 0, dumps[1600].first, dumps[1600].second);
    using State = kotekan::basebandDumpStatus::State;
    const auto status1 = wait_read_out(1600, 1);
    BOOST_CHECK(status1.state == State::DONE);
    BOOST_CHECK_EQUAL(status1.bytes_total, dumps[1600].second * num_elements);
    BOOST_CHECK_EQUAL(status1.bytes_remaining, 0);
    BOOST_CHECK_EQUAL(status1.warning, "");

    // An undispersed event after the input ring has wrapped around, ending with the last frame
    // fed: the readout has all of it and does not wait for the next frame.
    while (num_fed < 60)
        feed_frame(in, num_fed++);
    const int64_t start2 = seq0 + 57 * samples_per_frame + 11;
    const int64_t length2 = seq0 + num_fed * samples_per_frame - start2;
    dumps = request_dump(2, start2, length2, 0., 0.);
    for (int freq_idx : {3, 2, 1, 0}) {
        BOOST_CHECK_EQUAL(dumps[freq_ids[freq_idx]].first, start2);
        BOOST_CHECK_EQUAL(dumps[freq_ids[freq_idx]].second, length2);
        check_dump(out, out_frame_id, 2, freq_idx, start2, length2);
    }

    // A request longer than max_dump_samples is cut down to its middle.
    const int64_t start3 = seq0 + 45 * samples_per_frame;
    dumps = request_dump(3, start3, 1400, 0., 0.);
    for (int freq_idx : {3, 2, 1, 0})
        check_dump(out, out_frame_id, 3, freq_idx, start3 + 200, 1000);

    // A request that names beams and is not `beamformed` is refused
    const json with_beams = {{"event_id", 6}, {"start_unix_seconds", -1}, {"duration_nano", 0},
                             {"dm", 0.},      {"dm_error", 0.},           {"file_path", "dumps"},
                             {"beams", {0}}};
    BOOST_CHECK(!restClient::instance()
                     .make_request_blocking("/baseband", with_beams, "127.0.0.1",
                                            restServer::instance().port())
                     .first);

    // A request for beams goes to the other buffer
    request_dump(7, start3, 100, 0., 0., true);
    int beam_frame_id = 0;
    for (int freq_idx : {3, 2, 1, 0})
        check_dump(beam, beam_frame_id, 7, freq_idx, start3, 100);
    BOOST_CHECK(out.is_frame_empty(out_frame_id));
    // The dump is in progress until the stage that forms the beams has formed them
    const auto status7 = wait_read_out(1600, 7);
    BOOST_CHECK(status7.state == State::INPROGRESS);
    BOOST_CHECK(status7.finished == nullptr);
    BOOST_CHECK_EQUAL(status7.bytes_remaining, 100 * num_elements);

    // A request further ahead of the newest frame than the ring is long (32 frames) ends in an
    // error, and the readout goes on to the requests after it.
    request_dump(4, seq0 + (num_fed + 40) * samples_per_frame, 100, 0., 0.);
    check_error(4, "Requested data is further ahead than the buffer is long.");

    // The dumps of event 5 fill the output buffer (4 frequencies of 16 frames), so event 6
    // finds no room and ends in an error. Event 5 is intact.
    const int64_t start5 = seq0 + 50 * samples_per_frame;
    request_dump(5, start5, 1000, 0., 0.);
    request_dump(6, start5, 100, 0., 0.);
    check_error(6, "No free space in the baseband buffer");
    for (int freq_idx : {3, 2, 1, 0})
        check_dump(out, out_frame_id, 5, freq_idx, start5, 1000);
}

// Runs after the test above, with its telescope, and with other frequencies: the API keeps
// the ones of a stage that has ended.
BOOST_AUTO_TEST_CASE(test_no_beams_and_late_request) {
    const std::vector<int> ids = {1700, 2100, 4200, 7000};
    json cfg;
    cfg["type"] = "config";
    cfg["log_level"] = "ERROR";
    cfg["cpu_affinity"] = std::vector<int>{0};
    cfg["chord_pool"] = {{"kotekan_metadata_pool", "chordMetadata"}, {"num_metadata_objects", 64}};
    cfg["baseband_pool"] = {{"kotekan_metadata_pool", "BasebandMetadata"},
                            {"num_metadata_objects", 64}};
    cfg["num_polarizations"] = 2;
    cfg["num_elements"] = num_elements;
    cfg["baseband_no_beams"] = {{"kotekan_stage", "basebandReadout"},
                                {"in_buf", "voltage"},
                                {"out_buf", "dump"},
                                {"num_local_freq", num_freq},
                                {"samples_per_data_set", samples_per_frame},
                                {"num_frames_buffer", 32},
                                {"max_dump_samples", 2000}};
    Config config;
    config.update_config(cfg);

    metadataFactory mfac(config);
    auto pools = mfac.build_pools();
    Buffer in(40, samples_per_frame * num_freq * num_elements, pools["chord_pool"], "voltage",
              "standard", 0, false, false, std::vector<int>{}, true);
    Buffer out(64, dump_frame_samples * num_elements, pools["baseband_pool"], "dump", "standard", 0,
               false, false, std::vector<int>{}, true);
    in.register_producer("test");
    out.register_consumer("test");
    bufferContainer bc;
    bc.add_buffer("voltage", &in);
    bc.add_buffer("dump", &out);
    basebandReadout stage(config, "/baseband_no_beams", bc);
    stage.start();
    shutdown_buffers shutdown{in, out, out};

    // The ring keeps 32 frames: wait until the stage has given up frame 7
    for (int64_t i = 0; i < 40; ++i)
        feed_frame(in, i, ids);
    for (int i = 0; i < 500 && !in.is_frame_empty(7); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    BOOST_REQUIRE(in.is_frame_empty(7));

    // The readout takes a request from each frequency in turn
    auto request = [&](uint64_t event_id, int64_t start, int64_t length, bool beamformed) {
        for (int freq_id : ids)
            basebandApiManager::instance().find_readout_manager(freq_id)->add(
                {event_id, start, length, "", "", beamformed});
    };
    using State = kotekan::basebandDumpStatus::State;

    // A request for beams, which this stage has no buffer for
    request(20, seq0 + 30 * samples_per_frame, 100, true);
    for (int freq_id : ids) {
        const auto status = wait_read_out(freq_id, 20);
        BOOST_CHECK(status.state == State::ERROR);
        BOOST_CHECK_EQUAL(status.reason, "This kotekan forms no beams from dumps.");
        BOOST_CHECK_EQUAL(status.bytes_remaining, 100 * num_elements);
    }
    BOOST_CHECK(out.is_frame_empty(0));

    // A request that starts before the oldest frame of the ring gets the samples that are
    // left, and says so
    const int64_t length = 4 * samples_per_frame;
    request(21, seq0 + 6 * samples_per_frame, length, false);
    for (int freq_id : ids) {
        const auto status = wait_read_out(freq_id, 21);
        BOOST_CHECK(status.state == State::DONE);
        BOOST_CHECK_EQUAL(status.bytes_total, length * num_elements);
        BOOST_CHECK_EQUAL(status.bytes_remaining, 2 * samples_per_frame * num_elements);
        BOOST_CHECK_EQUAL(status.warning,
                          "512 of 1024 samples captured: the others had left the baseband buffer.");
    }
}
