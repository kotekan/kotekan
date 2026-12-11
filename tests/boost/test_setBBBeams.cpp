#define BOOST_TEST_MODULE "test_setBBBeams"

#include "CHORDTelescope.hpp"        // for CHORDTelescope
#include "Config.hpp"                // for Config
#include "Telescope.hpp"             // for Telescope
#include "buffer.hpp"                // for Buffer
#include "bufferContainer.hpp"       // for bufferContainer
#include "chordMetadata.hpp"         // for chordMetadata, get_chord_metadata
#include "configUpdater.hpp"         // for configUpdater
#include "kotekanLoggingFixture.hpp" // for kotekan_logging_fixture
#include "metadata.hpp"              // for metadataPool
#include "restClient.hpp"            // for restClient
#include "restServer.hpp"            // for restServer
#include "setBBBeams.hpp"            // for setBBBeams
#include "test_utils.hpp"            // for add_test_telescope_config

#include "json.hpp" // for json

#include <boost/test/included/unit_test.hpp> // for BOOST_CHECK, BOOST_REQUIRE
#include <cmath>                             // for isnan, NAN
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
static const std::vector<int> coarse_freq = {900, 901};

// Where the tracking beam is told to point: at RA and Dec, or at a fixed azimuth (`ra`) and
// elevation (`dec`)
struct target {
    double ra, dec;
    bool active = true;
    bool fixed = false;
};

static json tracking(const target& t) {
    return {{"tracking_beams",
             {{{"id", 1},
               {t.fixed ? "az_deg" : "ra_cirs_deg", t.ra},
               {t.fixed ? "el_deg" : "dec_cirs_deg", t.dec},
               {"active", t.active}}}}};
}

// The pointing vector of a target in the GRID frame, for the output frame that starts at `seq`
static vec3d_t grid_vector(const target& t, std::uint64_t seq) {
    // The cast also links CHORDTelescope's registration from the static library
    const auto& tel = Telescope::instance().cast<CHORDTelescope>();
    if (t.fixed) {
        const double az = t.ra * M_PI / 180, el = t.dec * M_PI / 180;
        return tel.vec_topo_to_grid({sin(az) * cos(el), cos(az) * cos(el), sin(el)});
    }
    return tel.vec_cirs_ra_dec_to_grid(t.ra, t.dec,
                                       tel.get_EOP_at_time_ns(tel.to_time_ns(seq + lifetime / 2)));
}

static bool same(float a, float b) {
    return a == b || (std::isnan(a) && std::isnan(b));
}

// The tracking beam in one position frame
struct position {
    std::uint64_t seq;
    float x, y;
};

// The tracking beam in one pointing record
struct pointing_record {
    std::uint64_t seq;
    float ra, dec, on;
};

struct harness {
    Config config;
    std::shared_ptr<metadataPool> pool;
    std::unique_ptr<Buffer> clock, pos, ids, pointing;
    bufferContainer bc;
    std::unique_ptr<setBBBeams> stage;
    int pos_frames = 0, pointing_frames = 0;

    explicit harness(const json& initial_block, std::uint64_t pointing_record_period = 0) :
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
                        {"pointing_record_period", pointing_record_period},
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
        pointing = std::make_unique<Buffer>(4, 2 * 3 * sizeof(float), pool, "pointing", "standard",
                                            0, false, false, std::vector<int>{}, true);
        pos->ensure_frame_desc(kotekan::NDArray<float, 2>::describe("bb_beam_positions", {2, 2},
                                                                    {"B", "X/Y"}, {1, 1}));
        ids->ensure_frame_desc(
            kotekan::NDArray<std::uint64_t, 1>::describe("bb_beam_ids", {2}, {"B"}, {1}));
        pointing->ensure_frame_desc(kotekan::NDArray<float, 2>::describe(
            "bb_pointing", {2, 3}, {"B", "RA/Dec/on"}, {1, 1}));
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
        get_chord_metadata(clock.get(), 0)->set_coarse_freq(coarse_freq);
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

    // Consume the next position and id frames
    position next_position() {
        const int id = pos_frames % pos->num_frames;
        const float* p = (const float*)pos->wait_for_full_frame("test", id);
        BOOST_REQUIRE(p != nullptr);
        BOOST_REQUIRE(ids->wait_for_full_frame("test", id) != nullptr);
        BOOST_CHECK(p[0] == 0 && p[1] == 0); // the fixed beam
        const position taken = {
            std::uint64_t(get_chord_metadata(pos.get(), id)->get_fpga_seq_num()), p[2], p[3]};
        BOOST_CHECK_EQUAL(taken.seq, seq0 + pos_frames * lifetime);
        // The clock frame's frequencies are copied
        BOOST_CHECK(get_chord_metadata(pos.get(), id)->get_coarse_freq() == coarse_freq);
        pos->mark_frame_empty("test", id);
        ids->mark_frame_empty("test", id);
        ++pos_frames;
        return taken;
    }

    // Take the next pointing record if there is one
    bool next_pointing(pointing_record& record) {
        const int id = pointing_frames % pointing->num_frames;
        if (pointing->wait_for_full_frame_timeout("test", id, {0, 0}) != 0)
            return false;
        const float* p = (const float*)pointing->frames[id];
        // The fixed beam has no RA and Dec and is on
        BOOST_CHECK(std::isnan(p[0]) && std::isnan(p[1]) && p[2] == 1);
        record = {std::uint64_t(get_chord_metadata(pointing.get(), id)->get_fpga_seq_num()), p[3],
                  p[4], p[5]};
        pointing->mark_frame_empty("test", id);
        ++pointing_frames;
        return true;
    }

    // The tracking beam of a position frame points at `t`, or is off if `t` is not active or
    // below the horizon
    static void check_position(const position& p, const target& t) {
        const vec3d_t n = grid_vector(t, p.seq);
        const bool on = t.active && n[2] > 0;
        BOOST_CHECK_MESSAGE(same(p.x, on ? float(n[0]) : NAN) && same(p.y, on ? float(n[1]) : NAN),
                            "seq " << p.seq << ": the tracking beam is at (" << p.x << ", " << p.y
                                   << "), but RA " << t.ra << ", Dec " << t.dec << ", active "
                                   << t.active << " is at (" << n[0] << ", " << n[1] << ", " << n[2]
                                   << ")");
    }

    // Take position frames until a pointing record arrives and the frame it names is taken.
    // The frames before that one must point at `before`, the others at `after`. The stage may
    // be a frame or two ahead, so the record can name a frame not yet taken.
    pointing_record await_record(const target& before, const target& after) {
        std::vector<position> taken;
        pointing_record record;
        bool found = false;
        for (int i = 0; i < 16 && !found; ++i) {
            taken.push_back(next_position());
            found = next_pointing(record);
        }
        BOOST_REQUIRE(found);
        while (taken.back().seq < record.seq)
            taken.push_back(next_position());
        for (const position& p : taken)
            check_position(p, p.seq < record.seq ? before : after);
        BOOST_CHECK_EQUAL((record.seq - seq0) % lifetime, 0);
        BOOST_CHECK(same(record.ra, float(after.ra)) && same(record.dec, float(after.dec)));
        return record;
    }

    // The next frames point at `t`, and there is no new record
    void check_unchanged(const target& t) {
        pointing_record record;
        for (int i = 0; i < 3; ++i) {
            check_position(next_position(), t);
            BOOST_CHECK(!next_pointing(record));
        }
    }
};

// Two targets that are up at the time of the test, and one that is below the horizon
struct targets {
    target first{0, 0}, second, set;

    targets() {
        // The tracking beam points somewhere, so the Telescope exists for grid_vector
        harness h(tracking(first));
        for (int ra = 0; ra < 360; ra += 30)
            for (int dec = -60; dec <= 60; dec += 30)
                if (grid_vector({double(ra), double(dec)}, seq0)[2] > grid_vector(first, seq0)[2])
                    first = {double(ra), double(dec)};
        second = {first.ra + 5, first.dec - 5};
        set = {first.ra + 180, -first.dec};
        BOOST_REQUIRE(grid_vector(first, seq0)[2] > 0.8);
        BOOST_REQUIRE(grid_vector(second, seq0)[2] > 0.5);
        BOOST_REQUIRE(grid_vector(set, seq0)[2] < -0.8);
    }
};

BOOST_AUTO_TEST_CASE(test_update_pointing) {
    const targets t;
    harness h(tracking(t.first));
    h.start();

    // The first position frame comes with a record of the initial pointing
    pointing_record record = h.await_record(t.first, t.first);
    BOOST_CHECK_EQUAL(record.seq, seq0);
    BOOST_CHECK_EQUAL(record.on, 1);

    // An invalid update is rejected, which stops kotekan when it comes through configUpdater,
    // and the beam stays where it is
    json wrong_count = tracking(t.second);
    wrong_count["tracking_beams"].push_back(
        {{"id", 2}, {"ra_cirs_deg", 0.0}, {"dec_cirs_deg", 0.0}});
    BOOST_CHECK(!h.stage->update_tracking_beams(wrong_count));
    json not_finite = tracking({NAN, 0});
    BOOST_CHECK(!h.stage->update_tracking_beams(not_finite));
    json bad_dec = tracking({30, 95});
    BOOST_CHECK(!h.stage->update_tracking_beams(bad_dec));
    json missing = {{"tracking_beams", {{{"id", 1}, {"ra_cirs_deg", 30.0}}}}};
    BOOST_CHECK(!h.stage->update_tracking_beams(missing));
    h.check_unchanged(t.first);

    // A POST re-points the beam from the frame that the record names, and the config keeps it
    kotekan::restServer::instance().start("127.0.0.1", 0);
    const auto reply = restClient::instance().make_request_blocking(
        "/updatable_config/bb_tracking", tracking(t.second), "127.0.0.1",
        kotekan::restServer::instance().port());
    BOOST_REQUIRE_MESSAGE(reply.first, reply.second);
    BOOST_CHECK(h.config.get<json>("/updatable_config/bb_tracking", "tracking_beams")
                == tracking(t.second)["tracking_beams"]);
    record = h.await_record(t.first, t.second);
    BOOST_CHECK_EQUAL(record.on, 1);
    h.check_unchanged(t.second);

    // An update that changes nothing is not recorded
    json again = tracking(t.second);
    BOOST_CHECK(h.stage->update_tracking_beams(again));
    h.check_unchanged(t.second);

    // A beam that is switched off has a NaN position from the frame that the record names.
    // The record keeps the target and marks the beam off.
    target off = t.second;
    off.active = false;
    json update = tracking(off);
    BOOST_CHECK(h.stage->update_tracking_beams(update));
    record = h.await_record(t.second, off);
    BOOST_CHECK_EQUAL(record.on, 0);

    // So does a beam whose target is below the horizon
    update = tracking(t.set);
    BOOST_CHECK(h.stage->update_tracking_beams(update));
    record = h.await_record(off, t.set);
    BOOST_CHECK_EQUAL(record.on, 0);
    update = tracking(t.first);
    BOOST_CHECK(h.stage->update_tracking_beams(update));
    record = h.await_record(t.set, t.first);
    BOOST_CHECK_EQUAL(record.on, 1);

    // A fixed pointing: the record has the azimuth and the elevation and marks the beam 2, and
    // the position does not move with time
    const target south{180, 60, true, true};
    update = tracking(south);
    BOOST_CHECK(h.stage->update_tracking_beams(update));
    record = h.await_record(t.first, south);
    BOOST_CHECK_EQUAL(record.on, 2);
    h.check_unchanged(south);
    const vec3d_t n = grid_vector(south, seq0);
    BOOST_CHECK(n == grid_vector(south, seq0 + 1000000 * lifetime));
    // It is where a target at the RA and Dec of that direction is at that time: due south, 30
    // degrees from the zenith
    {
        const auto& tel = Telescope::instance().cast<CHORDTelescope>();
        const EOP eop = tel.get_EOP_at_time_ns(tel.to_time_ns(seq0 + lifetime / 2));
        const double c = cos(60 * M_PI / 180), sn = sin(60 * M_PI / 180);
        double ra, dec;
        tel.vec_cirs_to_ra_dec(tel.vec_itrs_to_cirs(tel.vec_topo_to_itrs({0, -c, sn}), eop), ra,
                               dec);
        const vec3d_t m = grid_vector({ra, dec}, seq0);
        for (int i = 0; i < 3; ++i)
            BOOST_CHECK_SMALL(n[i] - m[i], 1e-9);
    }
    BOOST_CHECK(h.stage->update_tracking_beams(update = tracking({0, 90, true, true})));
    record = h.await_record(south, {0, 90, true, true});
    BOOST_CHECK_EQUAL(record.on, 2);

    // A fixed pointing at or below the horizon is rejected, as is an entry with both kinds of
    // position
    json below = tracking({0, 0, true, true});
    BOOST_CHECK(!h.stage->update_tracking_beams(below));
    json both = tracking(south);
    both["tracking_beams"][0]["ra_cirs_deg"] = 10.0;
    BOOST_CHECK(!h.stage->update_tracking_beams(both));
    json half = {{"tracking_beams", {{{"id", 1}, {"az_deg", 30.0}}}}};
    BOOST_CHECK(!h.stage->update_tracking_beams(half));

    // And back to a target
    BOOST_CHECK(h.stage->update_tracking_beams(update = tracking(t.second)));
    record = h.await_record({0, 90, true, true}, t.second);
    BOOST_CHECK_EQUAL(record.on, 1);
}

BOOST_AUTO_TEST_CASE(test_record_period) {
    const targets t;
    harness h(tracking(t.first), 3);
    h.start();

    // The record is repeated every 3 frames. While the test takes none, the 4 frames of the
    // pointing buffer fill and the positions keep coming.
    for (int i = 0; i < 20; ++i)
        harness::check_position(h.next_position(), t.first);
    pointing_record record;
    for (int i = 0; i < 4; ++i) {
        BOOST_REQUIRE(h.next_pointing(record));
        BOOST_CHECK_EQUAL(record.seq, seq0 + 3 * i * lifetime);
        BOOST_CHECK(same(record.ra, float(t.first.ra)) && record.on == 1);
    }
    // The record that found the buffer full waited, and still names its frame
    for (int i = 0; i < 8; ++i)
        h.next_position();
    BOOST_REQUIRE(h.next_pointing(record));
    BOOST_CHECK_EQUAL(record.seq, seq0 + 3 * 4 * lifetime);
}

BOOST_AUTO_TEST_CASE(test_bad_initial_block) {
    // An invalid initial block is a config error and fails construction
    BOOST_CHECK_THROW(harness h(tracking({10, 120})), std::runtime_error);
    configUpdater::instance().reset();
}
