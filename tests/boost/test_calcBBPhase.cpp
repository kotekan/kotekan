#define BOOST_TEST_MODULE "test_calcBBPhase"

#include "CHORDTelescope.hpp"        // for CHORDTelescope
#include "Config.hpp"                // for Config
#include "NDArray.hpp"               // for NDArray
#include "StageFactory.hpp"          // for StageFactoryRegistry
#include "Telescope.hpp"             // for Telescope
#include "buffer.hpp"                // for Buffer
#include "bufferContainer.hpp"       // for bufferContainer
#include "bufferGains.hpp"           // for gains_frame_desc, gains_update_id_frame_desc
#include "chordMetadata.hpp"         // for chordMetadata, get_chord_metadata
#include "kotekanLogging.hpp"        // for FatalError
#include "kotekanLoggingFixture.hpp" // for kotekan_logging_fixture
#include "metadata.hpp"              // for metadataPool
#include "test_utils.hpp"            // for add_test_telescope_config

#include "json.hpp" // for json

#include <algorithm>                         // for clamp
#include <boost/test/included/unit_test.hpp> // for BOOST_CHECK_EQUAL, BOOST_REQUIRE
#include <cmath>                             // for cos, exp2, sin, lrint, sqrt, NAN, M_PI
#include <complex>                           // for complex, norm, polar
#include <cstdint>                           // for int8_t, int32_t, uint8_t
#include <cstring>                           // for strnlen
#include <memory>                            // for unique_ptr
#include <string>                            // for string
#include <vector>                            // for vector

using kotekan::bufferContainer;
using kotekan::Config;
using json = nlohmann::json;

BOOST_GLOBAL_FIXTURE(kotekan_logging_fixture);

// Four dishes on a 2 x 2 grid, 6.3 m apart in x and 8.5 m in y, and two beams: one at the grid
// zenith, where every dish has phase 0, and one off it. A phase matrix entry is
// 127.5 w exp(2 pi i f n.x / c), rounded and clamped to 127, with the gain weight w. The scale
// of a beam is bb_gain 2^24 / sqrt(Σ |A|^2), or with bb_voltage_scale the scale that gives a
// source of unit calibrated voltage the beam voltage bb_voltage_scale.
static const int num_dishes = 4;
static const int num_polarizations = 2;
static const int num_elements = num_dishes * num_polarizations;
static const int num_frequencies = 2;
static const int num_beams = 2;
static const std::vector<int> coarse_freq = {900, 901};
static const std::int64_t lifetime = 64;
static const double beam_x = 0.3, beam_y = -0.2; // the second beam

// The gains of element e = dish + polarization * num_dishes: |g| from one of two tables, at
// the phase gain_angle(f, e). The weights are worked by hand from the definition in
// calcBBPhase's class comment: the phase is that of g, and |w| is the smallest |g| of the good
// inputs of the polarization over |g|.
//   Table 0, X: |g| = 1, 1.5, 2, 0.25. Smallest 0.25. Weights 1/4, 1/6, 1/8, 1.
//            With dish 3 a bad feed, the smallest is 1. Weights 1, 2/3, 1/2, 0.
//            Y: |g| = 2, NaN, 0, 3. Dishes 1 and 2 do not contribute. Smallest 2.
//            Weights 1, 0, 0, 2/3.
//   Table 1, X: |g| = 1, 1, 1, 1. Weights 1.
//            Y: |g| = 1, 1, 4, 1. Weights 1, 1, 1/4, 1.
static const double gain_abs[2][num_elements] = {{1, 1.5, 2, 0.25, 2, NAN, 0, 3},
                                                 {1, 1, 1, 1, 1, 1, 4, 1}};
// The weights of table 0, of table 0 with dish 3 in X a bad feed, and of table 1
static const double weight_abs[3][num_elements] = {{1.0 / 4, 1.0 / 6, 1.0 / 8, 1, 1, 0, 0, 2.0 / 3},
                                                   {1, 2.0 / 3, 1.0 / 2, 0, 1, 0, 0, 2.0 / 3},
                                                   {1, 1, 1, 1, 1, 1, 1.0 / 4, 1}};
static const double bb_gain = 0.125;

static double gain_angle(int f, int e) {
    return 0.3 + 0.7 * f + 1.1 * e;
}

// 127.5 `value`, as the stage rounds and clamps it
static std::complex<int> quantize(std::complex<double> value) {
    return {std::clamp(int(std::lrint(127.5 * value.real())), -127, 127),
            std::clamp(int(std::lrint(127.5 * value.imag())), -127, 127)};
}

struct harness {
    Config config;
    std::shared_ptr<metadataPool> pool;
    std::unique_ptr<Buffer> positions, mask, gains, record, phase, scale;
    bufferContainer bc;
    std::unique_ptr<kotekan::Stage> stage;

    // The phase of an input is -2π ν n·r / c in the first Nyquist zone, +2π ν n·r / c in the second
    const double phase_sign;
    // Given to the stage in place of bb_gain if not 0
    const double voltage_scale;

    // `frequency_channels` is given to the stage if not empty. Without `start`, the test calls
    // the stage's main_thread itself. With `with_record`, the stage writes a gains record.
    explicit harness(bool with_gains, const std::vector<int>& frequency_channels = {},
                     bool start = true, int nyquist_zone = 1, double voltage_scale = 0,
                     bool with_record = false) :
        pool(metadataPool::create(32, sizeof(chordMetadata), "pool", "chordMetadata")),
        phase_sign(nyquist_zone == 1 ? -1 : +1), voltage_scale(voltage_scale) {
        chordMetadata metadata; // register the metadata type from the static library
        json cfg = {{"cpu_affinity", {0}},
                    {"log_level", "WARN"},
                    {"num_components", 2},
                    {"num_dishes", num_dishes},
                    {"num_polarizations", num_polarizations},
                    {"num_frequencies", num_frequencies},
                    {"num_times", lifetime},
                    {"bb_num_beams", num_beams},
                    {"bb_phase_lifetime_in_samples", lifetime}};
        if (voltage_scale != 0)
            cfg["bb_voltage_scale"] = voltage_scale;
        else
            cfg["bb_gain"] = bb_gain;
        add_test_telescope_config(cfg);
        for (const char* key : {"telescope", "/telescope"}) {
            cfg[key]["num_dishes"] = num_dishes;
            cfg[key]["nyquist_zone"] = nyquist_zone;
            // A zone is 1600 MHz wide
            cfg[key]["min_science_freq_MHz"] = 1600.0 * (nyquist_zone - 1) + 300;
            cfg[key]["max_science_freq_MHz"] = 1600.0 * (nyquist_zone - 1) + 1500;
            cfg[key]["dish_inputs"] = json::array();
            for (int d = 0; d < num_dishes; ++d)
                cfg[key]["dish_inputs"].push_back({{"dish_idx", d},
                                                   {"grid_x_idx", d % 2},
                                                   {"grid_y_idx", d / 2},
                                                   {"feed_pos_disp_m", {0.0, 0.0, 0.0}},
                                                   {"coelev_disp_deg", 0.0},
                                                   {"type", "ArrayDish"},
                                                   {"label", "D0" + std::to_string(d)}});
        }
        cfg["phase"] = {{"bb_beam_positions", "positions"},
                        {"bf_mask", "mask"},
                        {"bb_phase", "phase"},
                        {"bb_scale", "scale"}};
        if (with_gains)
            cfg["phase"]["gains"] = "gains";
        if (with_record)
            cfg["phase"]["gains_record"] = "record";
        if (!frequency_channels.empty())
            cfg["phase"]["frequency_channels"] = frequency_channels;
        config.update_config(cfg);
        Telescope::instance(config);

        auto make = [&](const std::string& name, std::size_t size,
                        const std::shared_ptr<const kotekan::FrameDesc>& desc) {
            auto buf = std::make_unique<Buffer>(2, size, pool, name, "standard", 0, false, false,
                                                std::vector<int>{}, true);
            buf->ensure_frame_desc(desc);
            bc.add_buffer(name, buf.get());
            return buf;
        };
        positions = make("positions", num_beams * 2 * sizeof(float),
                         kotekan::NDArray<float, 2>::describe("bb_beam_positions", {num_beams, 2},
                                                              {"B", "X/Y"}, {1, 1}));
        mask = make("mask", num_elements,
                    kotekan::NDArray<std::int8_t, 3>::describe(
                        "bf_mask", {1, num_polarizations, num_dishes}, {"Tbf", "P", "D"},
                        {lifetime, 1, 1}));
        record = make("record", gains_update_id_length, gains_update_id_frame_desc());
        gains = make("gains", num_frequencies * num_elements * 2 * sizeof(float),
                     gains_frame_desc(lifetime, num_frequencies, num_polarizations, num_dishes));
        phase = make("phase", num_frequencies * num_beams * num_elements * 2,
                     kotekan::NDArray<std::int8_t, 6>::describe(
                         "A", {1, num_frequencies, num_polarizations, num_beams, num_dishes, 2},
                         {"Tbb", "F", "P", "B", "D", "C"}, {lifetime, 1, 1, 1, 1, 1}));
        scale =
            make("scale", num_frequencies * num_polarizations * num_beams * sizeof(std::int32_t),
                 kotekan::NDArray<std::int32_t, 4>::describe(
                     "S", {1, num_frequencies, num_polarizations, num_beams},
                     {"Tbb", "F", "P", "B"}, {lifetime, 1, 1, 1}));
        positions->register_producer("test");
        mask->register_producer("test");
        gains->register_producer("test");
        record->register_consumer("test");
        phase->register_consumer("test");
        scale->register_consumer("test");

        auto makers = kotekan::StageFactoryRegistry::get_registered_stages();
        stage.reset(makers.at("calcBBPhase")->create(config, "/phase", bc));
        if (start)
            stage->start();
    }

    ~harness() {
        for (Buffer* b :
             {positions.get(), mask.get(), gains.get(), record.get(), phase.get(), scale.get()})
            b->send_shutdown_signal();
        stage->stop();
        stage->join();
    }

    // The first beam at the grid zenith and the second at (beam_x, beam_y), or off
    void put_position(int frame, bool second_beam_on = true,
                      const std::vector<int>& freq = coarse_freq) {
        const int id = frame % 2;
        float* p = (float*)positions->wait_for_empty_frame("test", id);
        BOOST_REQUIRE(p != nullptr);
        p[0] = p[1] = 0;
        p[2] = second_beam_on ? beam_x : NAN;
        p[3] = second_beam_on ? beam_y : NAN;
        positions->allocate_new_metadata_object(id);
        auto meta = get_chord_metadata(positions.get(), id);
        meta->set_fpga_seq_num(frame * lifetime);
        meta->set_time_downsampling_fpga(lifetime);
        meta->set_coarse_freq(freq);
        positions->mark_frame_full("test", id);
    }

    // All feeds good except `bad`
    void put_mask(int frame, int bad) {
        const int id = frame % 2;
        std::int8_t* m = (std::int8_t*)mask->wait_for_empty_frame("test", id);
        BOOST_REQUIRE(m != nullptr);
        for (int e = 0; e < num_elements; ++e)
            m[e] = e != bad;
        mask->allocate_new_metadata_object(id);
        get_chord_metadata(mask.get(), id)->set_fpga_seq_num(frame * lifetime);
        mask->mark_frame_full("test", id);
    }

    // The gains of gain_abs[table], for the phase frame `frame` or starting at `seq` if given
    void put_gains(int frame, int table, const std::vector<int>& freq = coarse_freq,
                   std::int64_t seq = -1) {
        const int id = frame % 2;
        float* g = (float*)gains->wait_for_empty_frame("test", id);
        BOOST_REQUIRE(g != nullptr);
        for (int f = 0; f < num_frequencies; ++f)
            for (int e = 0; e < num_elements; ++e) {
                const int i = f * num_elements + e;
                const double a = gain_abs[table][e];
                g[2 * i] = float(a * std::cos(gain_angle(f, e)));
                g[2 * i + 1] = float(a * std::sin(gain_angle(f, e)));
            }
        gains->allocate_new_metadata_object(id);
        auto meta = get_chord_metadata(gains.get(), id);
        meta->set_coarse_freq(freq);
        meta->set_fpga_seq_num(seq >= 0 ? seq : frame * lifetime);
        meta->set_time_downsampling_fpga(lifetime);
        meta->set_update_id("table" + std::to_string(table));
        gains->mark_frame_full("test", id);
    }

    // Consume phase and scale frame `frame` and compare them with the geometric phases times the
    // weights `weight_abs[weights]` (no gains if negative), for the bad feed `bad`
    void check_phase(int frame, int weights, int bad, bool second_beam_on = true) {
        // The cast also links CHORDTelescope's registration from the static library
        const auto& telescope = Telescope::instance().cast<CHORDTelescope>();
        const std::vector<vec3d_t> feed_pos_m =
            telescope.get_feed_positions_m(num_elements, telescope.fiducial_element_order());
        // The geometry is that of the grid: without it the second beam would test nothing
        BOOST_REQUIRE_CLOSE(feed_pos_m.at(1)[0] - feed_pos_m.at(0)[0], 6.3, 1e-6);
        BOOST_REQUIRE_CLOSE(feed_pos_m.at(2)[1] - feed_pos_m.at(0)[1], 8.5, 1e-6);

        const int id = frame % 2;
        const std::int8_t* A = (const std::int8_t*)phase->wait_for_full_frame("test", id);
        BOOST_REQUIRE(A != nullptr);
        BOOST_CHECK(get_chord_metadata(phase.get(), id)->get_coarse_freq() == coarse_freq);
        const std::int32_t* S = (const std::int32_t*)scale->wait_for_full_frame("test", id);
        BOOST_REQUIRE(S != nullptr);
        BOOST_CHECK_EQUAL(get_chord_metadata(scale.get(), id)->get_fpga_seq_num(),
                          frame * lifetime);
        for (int f = 0; f < num_frequencies; ++f)
            for (int polr = 0; polr < num_polarizations; ++polr)
                for (int beam = 0; beam < num_beams; ++beam) {
                    // Σ |A|^2 of the phases the stage wrote, and Σ |w|^2
                    std::int64_t sum_abs2_A = 0;
                    double sum_abs2_w = 0;
                    // Σ A E for a source at the beam with calibrated voltage g E = 1 in every
                    // input
                    std::complex<double> response = 0;
                    for (int dish = 0; dish < num_dishes; ++dish) {
                        const int e = dish + polr * num_dishes;
                        // [F][P][B][D][C]
                        const int idx =
                            ((f * num_polarizations + polr) * num_beams + beam) * num_dishes + dish;
                        const double n_x = beam == 0 ? 0 : beam_x, n_y = beam == 0 ? 0 : beam_y;
                        const double n_z = std::sqrt(1 - n_x * n_x - n_y * n_y);
                        const double delay = (n_x * feed_pos_m.at(e)[0] + n_y * feed_pos_m.at(e)[1]
                                              + n_z * feed_pos_m.at(e)[2])
                                             / 299792458.0;
                        const double freq_hz =
                            telescope.to_freq_MHz(static_cast<freq_id_t>(coarse_freq.at(f))) * 1e6;
                        std::complex<double> entry =
                            std::polar(1.0, phase_sign * 2 * M_PI * freq_hz * delay);
                        const std::complex<double> g =
                            weights < 0 ? 1.0
                                        : std::polar(gain_abs[weights == 2][e], gain_angle(f, e));
                        if (std::abs(g) > 0)
                            response += std::complex<double>(A[2 * idx], A[2 * idx + 1])
                                        * std::conj(entry) / g;
                        if (weights >= 0)
                            entry *= std::polar(weight_abs[weights][e], gain_angle(f, e));
                        if (e == bad || (beam == 1 && !second_beam_on))
                            entry = 0;
                        sum_abs2_w += std::norm(entry);
                        const std::complex<int> want = quantize(entry);
                        // The stage computes in float, this test in double: allow 1 in the last
                        // place
                        BOOST_CHECK_MESSAGE(std::abs(int(A[2 * idx]) - want.real()) <= 1
                                                && std::abs(int(A[2 * idx + 1]) - want.imag()) <= 1,
                                            "f=" << f << " e=" << e << " beam=" << beam << ": got ("
                                                 << int(A[2 * idx]) << ", " << int(A[2 * idx + 1])
                                                 << "), want " << want);
                        sum_abs2_A += A[2 * idx] * A[2 * idx] + A[2 * idx + 1] * A[2 * idx + 1];
                    }
                    // [F][P][B]
                    const std::int32_t got = S[(f * num_polarizations + polr) * num_beams + beam];
                    if (sum_abs2_w == 0) {
                        BOOST_CHECK_EQUAL(got, 0);
                        continue;
                    }
                    if (voltage_scale != 0) {
                        const std::complex<double> J = double(got) / std::exp2(24) * response;
                        BOOST_CHECK_CLOSE(J.real(), voltage_scale, 1.0);
                        BOOST_CHECK_SMALL(J.imag(), 0.01 * voltage_scale);
                        continue;
                    }
                    // Exactly from the phases, and within their rounding from the weights
                    BOOST_CHECK_EQUAL(
                        got, std::lrint(bb_gain * std::exp2(24) / std::sqrt(double(sum_abs2_A))));
                    BOOST_CHECK_CLOSE(double(got),
                                      bb_gain * std::exp2(24) / (127.5 * std::sqrt(sum_abs2_w)),
                                      1.0);
                }
        phase->mark_frame_empty("test", id);
        scale->mark_frame_empty("test", id);
    }

    // Consume the next gains record and check it
    void check_record(int record_index, int frame, const std::string& update_id) {
        const int id = record_index % 2;
        const std::uint8_t* r = record->wait_for_full_frame("test", id);
        BOOST_REQUIRE(r != nullptr);
        const char* c = reinterpret_cast<const char*>(r);
        BOOST_CHECK_EQUAL(std::string(c, strnlen(c, gains_update_id_length)), update_id);
        const auto meta = get_chord_metadata(record.get(), id);
        BOOST_CHECK_EQUAL(meta->get_fpga_seq_num(), frame * lifetime);
        BOOST_CHECK(meta->get_coarse_freq() == coarse_freq);
        record->mark_frame_empty("test", id);
    }
};

BOOST_AUTO_TEST_CASE(test_without_gains) {
    // A given frequency_channels is used, whatever the positions' coarse_freq
    harness h(false, coarse_freq);
    h.put_position(0, true, {900});
    h.put_mask(0, 3);
    h.check_phase(0, -1, 3);
    // A beam that is off has no phases
    h.put_position(1, false);
    h.put_mask(1, -1);
    h.check_phase(1, -1, -1, false);
}

BOOST_AUTO_TEST_CASE(test_second_nyquist_zone) {
    harness h(false, {}, true, 2);
    h.put_position(0);
    h.put_mask(0, -1);
    h.check_phase(0, -1, -1);
}

BOOST_AUTO_TEST_CASE(test_gain_weights) {
    harness h(true);
    // Each phase matrix uses the gains frame of its own FPGA samples. Dish 3 in X has the
    // smallest gain by far and the largest weight.
    h.put_position(0);
    h.put_gains(0, 0);
    h.put_mask(0, -1);
    h.check_phase(0, 0, -1);
    // When that dish is a bad feed, the next smallest gain has the largest weight
    h.put_position(1);
    h.put_gains(1, 0);
    h.put_mask(1, 3);
    h.check_phase(1, 1, 3);
    // New gains reach the phase matrix of the same frame
    h.put_gains(2, 1);
    h.put_position(2);
    h.put_mask(2, -1);
    h.check_phase(2, 2, -1);
    // A beam that is off has scale 0
    h.put_position(3, false);
    h.put_gains(3, 1);
    h.put_mask(3, -1);
    h.check_phase(3, 2, -1, false);
}

BOOST_AUTO_TEST_CASE(test_voltage_scale) {
    harness h(true, {}, true, 1, 8.0);
    h.put_position(0);
    h.put_gains(0, 0);
    h.put_mask(0, -1);
    h.check_phase(0, 0, -1);
    // The beam voltage of a source does not depend on the bad feeds or on the gains
    h.put_position(1);
    h.put_gains(1, 0);
    h.put_mask(1, 3);
    h.check_phase(1, 1, 3);
    h.put_gains(2, 1);
    h.put_position(2, false);
    h.put_mask(2, -1);
    h.check_phase(2, 2, -1, false);
}

BOOST_AUTO_TEST_CASE(test_voltage_scale_out_of_range) {
    // Gains that put the scale out of its range turn the beams off
    harness h(true, {}, true, 1, 1e12);
    h.put_position(0);
    h.put_gains(0, 0);
    h.put_mask(0, -1);
    const std::int32_t* S = (const std::int32_t*)h.scale->wait_for_full_frame("test", 0);
    BOOST_REQUIRE(S != nullptr);
    for (int i = 0; i < num_frequencies * num_polarizations * num_beams; ++i)
        BOOST_CHECK_EQUAL(S[i], 0);
}

BOOST_AUTO_TEST_CASE(test_scale_not_positive) {
    BOOST_CHECK_THROW(harness(false, {}, false, 1, -8.0), FatalError);
}

BOOST_AUTO_TEST_CASE(test_frequency_mismatch) {
    // Gains of other frequencies
    harness h(true, {}, false);
    h.put_position(0);
    h.put_gains(0, 0, {900, 902});
    BOOST_CHECK_THROW(h.stage->main_thread(), FatalError);
}

BOOST_AUTO_TEST_CASE(test_gains_seq_mismatch) {
    // Gains for other FPGA samples than the phase matrix
    harness h(true, {}, false);
    h.put_position(0);
    h.put_gains(0, 0, coarse_freq, lifetime);
    BOOST_CHECK_THROW(h.stage->main_thread(), FatalError);
}

BOOST_AUTO_TEST_CASE(test_gains_record) {
    harness h(true, {}, true, 1, 0, true);
    // The first phase matrix is recorded with its gains
    h.put_position(0);
    h.put_gains(0, 0);
    h.put_mask(0, -1);
    h.check_phase(0, 0, -1);
    h.check_record(0, 0, "table0");
    // The same gains and a bad feed are not recorded again
    h.put_position(1);
    h.put_gains(1, 0);
    h.put_mask(1, 3);
    h.check_phase(1, 1, 3);
    // Other gains are recorded from the phase matrix they apply to
    h.put_position(2);
    h.put_gains(2, 1);
    h.put_mask(2, -1);
    h.check_phase(2, 2, -1);
    h.check_record(1, 2, "table1");
}

BOOST_AUTO_TEST_CASE(test_record_needs_gains) {
    BOOST_CHECK_THROW(harness(false, {}, false, 1, 0, true), FatalError);
}
