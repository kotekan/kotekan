#define BOOST_TEST_MODULE "test_setBBBeams"

#include "Config.hpp"                // for Config
#include "Telescope.hpp"             // for Telescope
#include "buffer.hpp"                // for Buffer
#include "bufferContainer.hpp"       // for bufferContainer
#include "chordMetadata.hpp"         // for chordMetadata, get_chord_metadata
#include "configUpdater.hpp"         // for configUpdater
#include "kotekanLoggingFixture.hpp" // for kotekan_logging_fixture
#include "metadata.hpp"              // for metadataPool
#include "setBBBeams.hpp"            // for setBBBeams
#include "test_utils.hpp"            // for add_test_telescope_config

#include "json.hpp" // for json

#include <boost/test/included/unit_test.hpp> // for BOOST_CHECK, BOOST_REQUIRE
#include <cmath>                             // for isfinite, isnan
#include <cstdint>                           // for uint64_t
#include <memory>                            // for unique_ptr, make_unique
#include <stdexcept>                         // for runtime_error
#include <string>                            // for string
#include <vector>                            // for vector

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::configUpdater;
using json = nlohmann::json;

BOOST_GLOBAL_FIXTURE(kotekan_logging_fixture);

// One fixed beam and one tracking beam, from an updatable block
static const std::uint64_t lifetime = 64;
static const std::uint64_t seq0 = 1000;

static json tracking(double ra, double dec, bool active = true) {
    return {{"tracking_beams",
             {{{"id", 1}, {"ra_cirs_deg", ra}, {"dec_cirs_deg", dec}, {"active", active}}}}};
}

struct harness {
    Config config;
    std::shared_ptr<metadataPool> pool;
    std::unique_ptr<Buffer> clock, pos, ids, pointing;
    bufferContainer bc;
    std::unique_ptr<setBBBeams> stage;
    int pos_frames = 0, pointing_frames = 0;

    explicit harness(const json& initial_block) :
        pool(metadataPool::create(64, sizeof(chordMetadata), "pool", "chordMetadata")) {
        chordMetadata metadata; // register the metadata type from the static library
        json cfg = {{"cpu_affinity", {0}},
                    {"log_level", "WARN"},
                    {"num_polarizations", 2},
                    {"num_dishes", 2}};
        add_test_telescope_config(cfg);
        cfg["updatable_config"]["bb_tracking"] = initial_block;
        cfg["updatable_config"]["bb_tracking"]["kotekan_update_endpoint"] = "json";
        cfg["beams"] = {{"metadata_source", "clock"},
                        {"out_pos_buf", "pos"},
                        {"out_id_buf", "ids"},
                        {"out_pointing_buf", "pointing"},
                        {"fixed_mode", "manual"},
                        {"fixed_beams", {{{"id", 0}, {"x_dir_grid", 0.0}, {"y_dir_grid", 0.0}}}},
                        {"updatable_config", {{"tracking_beams", "/updatable_config/bb_tracking"}}},
                        {"num_beams", 2},
                        {"time_downsampling_fpga", lifetime}};
        config.update_config(cfg);
        configUpdater::instance().apply_config(config);
        Telescope::instance(config);

        clock = std::make_unique<Buffer>(1, 1, pool, "clock", "standard", 0, false, false,
                                         std::vector<int>{}, true);
        pos = std::make_unique<Buffer>(2, 2 * 2 * sizeof(float), pool, "pos", "standard", 0, false,
                                       false, std::vector<int>{}, true);
        ids = std::make_unique<Buffer>(2, 2 * sizeof(std::uint64_t), pool, "ids", "standard", 0,
                                       false, false, std::vector<int>{}, true);
        pointing = std::make_unique<Buffer>(4, 2 * 2 * sizeof(float), pool, "pointing", "standard",
                                            0, false, false, std::vector<int>{}, true);
        pos->ensure_frame_desc(kotekan::NDArray<float, 2>::describe("bb_beam_positions", {2, 2},
                                                                    {"B", "X/Y"}, {1, 1}));
        ids->ensure_frame_desc(
            kotekan::NDArray<std::uint64_t, 1>::describe("bb_beam_ids", {2}, {"B"}, {1}));
        pointing->ensure_frame_desc(
            kotekan::NDArray<float, 2>::describe("bb_pointing", {2, 2}, {"B", "RA/Dec"}, {1, 1}));
        for (Buffer* b : {clock.get(), pos.get(), ids.get(), pointing.get()})
            bc.add_buffer(b->buffer_name, b);
        clock->register_producer("test");
        for (Buffer* b : {pos.get(), ids.get(), pointing.get()})
            b->register_consumer("test");

        stage = std::make_unique<setBBBeams>(config, "/beams", bc);
    }

    void start() {
        stage->start();
        BOOST_REQUIRE(clock->wait_for_empty_frame("test", 0) != nullptr);
        clock->allocate_new_metadata_object(0);
        get_chord_metadata(clock.get(), 0)->set_fpga_seq_num(seq0);
        clock->mark_frame_full("test", 0);
    }

    ~harness() {
        for (Buffer* b : {clock.get(), pos.get(), ids.get(), pointing.get()})
            b->send_shutdown_signal();
        if (stage) {
            stage->stop();
            stage->join();
        }
        configUpdater::instance().reset();
    }

    // Whether the tracking beam's position in the last frame taken was finite
    bool tracking_on = false;

    // Consume the next position and id frames; returns the position frame's sequence number
    std::uint64_t next_position() {
        const int id = pos_frames % pos->num_frames;
        const float* p = (const float*)pos->wait_for_full_frame("test", id);
        BOOST_REQUIRE(p != nullptr);
        BOOST_REQUIRE(ids->wait_for_full_frame("test", id) != nullptr);
        BOOST_CHECK(p[0] == 0 && p[1] == 0); // the fixed beam
        tracking_on = std::isfinite(p[2]) && std::isfinite(p[3]);
        BOOST_CHECK(tracking_on || (std::isnan(p[2]) && std::isnan(p[3])));
        const std::uint64_t seq = get_chord_metadata(pos.get(), id)->get_fpga_seq_num();
        pos->mark_frame_empty("test", id);
        ids->mark_frame_empty("test", id);
        ++pos_frames;
        return seq;
    }

    // Take the next pointing frame if there is one: {seq, ra, dec} of the tracking beam
    bool next_pointing(std::uint64_t& seq, float& ra, float& dec) {
        const int id = pointing_frames % pointing->num_frames;
        if (pointing->wait_for_full_frame_timeout("test", id, {0, 0}) != 0)
            return false;
        const float* p = (const float*)pointing->frames[id];
        BOOST_CHECK(std::isnan(p[0]) && std::isnan(p[1])); // the fixed beam
        ra = p[2];
        dec = p[3];
        seq = get_chord_metadata(pointing.get(), id)->get_fpga_seq_num();
        pointing->mark_frame_empty("test", id);
        ++pointing_frames;
        return true;
    }
};

BOOST_AUTO_TEST_CASE(test_update_pointing) {
    harness h(tracking(10, 20));
    h.start();

    // The first position frame comes with a record of the initial pointing
    BOOST_CHECK_EQUAL(h.next_position(), seq0);
    std::uint64_t seq;
    float ra, dec;
    BOOST_REQUIRE(h.next_pointing(seq, ra, dec));
    BOOST_CHECK_EQUAL(seq, seq0);
    BOOST_CHECK_EQUAL(ra, 10);
    BOOST_CHECK_EQUAL(dec, 20);

    // Invalid updates are ignored, not fatal
    json wrong_count = tracking(30, -5);
    wrong_count["tracking_beams"].push_back(
        {{"id", 2}, {"ra_cirs_deg", 0.0}, {"dec_cirs_deg", 0.0}});
    BOOST_CHECK(h.stage->update_tracking_beams(wrong_count));
    json not_finite = tracking(NAN, 0);
    BOOST_CHECK(h.stage->update_tracking_beams(not_finite));
    json bad_dec = tracking(30, 95);
    BOOST_CHECK(h.stage->update_tracking_beams(bad_dec));
    json missing = {{"tracking_beams", {{{"id", 1}, {"ra_cirs_deg", 30.0}}}}};
    BOOST_CHECK(h.stage->update_tracking_beams(missing));

    // A valid update re-points the beam from a later frame, which the record names. The stage
    // may be a frame or two ahead of this loop, so the record can name a frame not yet taken.
    json update = tracking(30, -5);
    BOOST_CHECK(h.stage->update_tracking_beams(update));
    bool found = false;
    for (int i = 0; i < 4 && !found; ++i) {
        const std::uint64_t pos_seq = h.next_position();
        if (h.next_pointing(seq, ra, dec)) {
            found = true;
            BOOST_CHECK(seq >= pos_seq && (seq - seq0) % lifetime == 0);
            BOOST_CHECK_EQUAL(ra, 30);
            BOOST_CHECK_EQUAL(dec, -5);
        }
    }
    BOOST_CHECK(found);

    // No record without an update
    for (int i = 0; i < 3; ++i) {
        h.next_position();
        BOOST_CHECK(h.tracking_on);
        BOOST_CHECK(!h.next_pointing(seq, ra, dec));
    }

    // A beam that is switched off has a NaN position and a NaN record, from the same frame
    json off = tracking(30, -5, false);
    BOOST_CHECK(h.stage->update_tracking_beams(off));
    found = false;
    std::uint64_t off_seq = 0;
    for (int i = 0; i < 8 && !found; ++i) {
        const std::uint64_t pos_seq = h.next_position();
        if (off_seq == 0 && !h.tracking_on)
            off_seq = pos_seq;
        if (h.next_pointing(seq, ra, dec)) {
            found = true;
            BOOST_CHECK(std::isnan(ra) && std::isnan(dec));
        }
    }
    BOOST_REQUIRE(found);
    // The stage may be ahead of this loop: take frames up to the one the record names
    while (off_seq == 0) {
        const std::uint64_t pos_seq = h.next_position();
        if (!h.tracking_on)
            off_seq = pos_seq;
    }
    BOOST_CHECK_EQUAL(off_seq, seq);
}

BOOST_AUTO_TEST_CASE(test_bad_initial_block) {
    // An invalid initial block is a config error and fails construction
    BOOST_CHECK_THROW(harness h(tracking(10, 120)), std::runtime_error);
    configUpdater::instance().reset();
}
