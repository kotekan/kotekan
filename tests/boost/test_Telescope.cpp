#define BOOST_TEST_MODULE "test_Telescope"

#include "CHORDTelescope.hpp"
#include "Config.hpp"
#include "Telescope.hpp"
#include "configUpdater.hpp"
#include "errors.h"                  // _global_log_level
#include "kotekanLoggingFixture.hpp" // for kotekan_logging_fixture
#include "restServer.hpp"
#include "testSkySignal.hpp"
#include "test_logging.hpp"
#include "timeUtil.hpp"

#include "fmt.hpp"
#include "json.hpp"

#include <boost/test/included/unit_test.hpp>
#include <boost/test/tools/output_test_stream.hpp>
#include <complex>
#include <filesystem>
#include <inttypes.h>
#include <iostream>
#include <sys/wait.h>
#include <time.h>
#include <vector>

#define ERA_TOL 2e-12 // <~ 0.5 nanoseconds of rotation in degrees
#define NS_TOL 0
#define DUT1_TOL 1.0e-10 // 0.5 ns
#define XP_TOL 7.5e-9    // 0.5 nanoseconds of rotation in arcseconds

using kotekan::Config;
using json = nlohmann::json;
using kotekan::configUpdater;
using kotekan::restServer;
using namespace std::complex_literals;

const std::string default_tel_config_str = R"tel_config_str({
"type": "config",
"log_level": "debug",
"telescope": {
    "name": "TestTelescope",
    "require_eop": false,
    "eop_updatable_config": "",
    "inst_lat": 50.123,
    "inst_long": -120.456
    }
})tel_config_str";

// Just a hollow Telescope for testing
class TestTelescope : public Telescope {
public:
    TestTelescope(const Config& config, const std::string& path) :
        Telescope(path, config.get<std::string>(path, "log_level"),
                  config.get<bool>(path, "require_eop"),
                  config.get_default<bool>(path, "fatal_eop_out_of_range", false),
                  config.get<std::string>(path, "eop_updatable_config"),
                  GeoFrame(config.get<std::string>(path, "log_level"), "grid",
                           config.get_default<double>(path, "inst_lat", 0.0),
                           config.get_default<double>(path, "inst_long", 0.0), {0, 0, 0}, {1, 0, 0},
                           {0, 1, 0}, {0, 0, 1})) {}

    // These functions don't have to do anything, they're not being tested.
    freq_id_t to_freq_id([[maybe_unused]] stream_t stream,
                         [[maybe_unused]] uint32_t ind) const override {
        return 0;
    }
    double to_freq_MHz([[maybe_unused]] freq_id_t freq_id) const override {
        return 0.0;
    }
    size_t num_freq_per_stream() const override {
        return 0;
    }
    size_t num_freq() const override {
        return 0;
    }
    double freq_width_MHz([[maybe_unused]] freq_id_t freq_id) const override {
        return 0.0;
    };
    uint8_t nyquist_zone() const override {
        return 0;
    }
    bool gps_time_enabled() const override {
        return false;
    }
    timespec to_time([[maybe_unused]] uint64_t seq) const override {
        return {.tv_sec = 0, .tv_nsec = 0};
    };
    int64_t to_time_ns([[maybe_unused]] uint64_t seq) const override {
        return 0;
    }
    uint64_t to_seq([[maybe_unused]] timespec time) const override {
        return 0;
    }
    uint64_t seq_length_nsec() const override {
        return 0;
    }
    ElementOrder fiducial_element_order() const override {
        return ElementOrder::CHIMEBeamformer;
    }
    station_id_t element_index_to_station_id(uint64_t el_idx,
                                             [[maybe_unused]] ElementOrder ord) const override {
        return el_idx;
    }
    uint64_t station_id_to_element_index(station_id_t st_id,
                                         [[maybe_unused]] ElementOrder ord) const override {
        return st_id;
    }
    grid_idx_2d_t
    station_id_to_main_array_grid_indices([[maybe_unused]] station_id_t st_id) const override {
        return grid_idx_2d_t{-1, -1};
    }
    vec3d_t station_id_to_feed_position_m([[maybe_unused]] station_id_t st_id) const override {
        return vec3d_t{0.0, 0.0, 0.0};
    }
    double get_feed_separation_x_m() const override {
        return 20.0;
    }
    double get_feed_separation_y_m() const override {
        return 10.0;
    }
    uint64_t get_grid_size_x() const override {
        return 2;
    }
    uint64_t get_grid_size_y() const override {
        return 16;
    }
    vec3d_t get_phase_center_in_grid_frame() const override {
        return {0.0, 0.0, 1.0};
    }
};

REGISTER_TELESCOPE(TestTelescope, "TestTelescope");

/******************
 *
 * Comparison functions
 *
 ******************/


void check_ns_close(int64_t t1, int64_t t2, const std::string& name) {
    BOOST_CHECK_MESSAGE(abs(t1 - t2) <= NS_TOL,
                        fmt::format("|{0:s}1 - {0:s}2| = |{1:d} - {2:d}| = {3:d} < {4:d} failed",
                                    name, t1, t2, abs(t1 - t2), NS_TOL));
}

void check_double_close(double x, double y, double tol, const std::string& name) {
    BOOST_CHECK_MESSAGE(
        fabs(x - y) < tol,
        fmt::format("|{0:s}1 - {0:s}2| = |{1:.14f} - {2:.14f}| = {3:.3e} < {4:.3e} failed", name, x,
                    y, fabs(x - y), tol));
}

void check_eop_close(const EOP& eop1, const EOP& eop2) {
    check_ns_close(eop1.t_inst_ns, eop2.t_inst_ns, "inst");
    check_ns_close(eop1.t_ut1_ns, eop2.t_ut1_ns, "ut1");
    check_double_close(eop1.delta_UT1_inst, eop2.delta_UT1_inst, DUT1_TOL, "dut1");
    check_double_close(eop1.ERA_deg, eop2.ERA_deg, ERA_TOL, "era");
    check_double_close(eop1.xp_as, eop2.xp_as, XP_TOL, "xp");
    check_double_close(eop1.yp_as, eop2.yp_as, XP_TOL, "yp");
}


/******************
 *
 * Fixtures: Logging, RestServer, and Telescope(s)
 *
 ******************/


struct LoggingFixture {
    LoggingFixture() {
        kotekan_test_logging::configure();
    }
};

struct RestServerFixture {
    RestServerFixture() {
        try {
            kotekan::restServer::instance().start("127.0.0.1", 0);
        } catch (...) {
        }
    }
};

struct TelescopeFixture {
    TelescopeFixture() {
        json json_config = json::parse(default_tel_config_str);
        Config conf;
        conf.update_config(json_config);
        configUpdater::instance().apply_config(conf);
        Telescope::instance(conf);
    }
};

struct TelescopeEOPFixture {
    TelescopeEOPFixture(bool fatal_eop_out_of_range = false) {
        json json_config = json::parse(default_tel_config_str);

        N = 5;

        int64_t giga = 1'000'000'000;
        // When we test interpolation later, we test it at 1/4
        // the distance between table entries. So the smallest
        // separation in our test table is 4 nanoseconds.
        //
        // Deliberately out of order to test Telescope's reordering.
        t = {4, 0, giga, giga * giga, giga * giga + 100'000 * giga};
        dut1 = {0.0, -1.5, 9.8765e-3, 18, 0.123456};
        x = {0.0, 0.1, -1.0, -987, 1.234e-5};
        y = {0.0, 0.2, -0.5, 2.345e-5, 123};

        BOOST_REQUIRE(t.size() == N);
        BOOST_REQUIRE(dut1.size() == N);
        BOOST_REQUIRE(x.size() == N);
        BOOST_REQUIRE(y.size() == N);

        for (size_t i = 0; i < N; i++) {
            BareEOP beop = {
                .t_inst_ns = t[i], .delta_UT1_inst = dut1[i], .xp_as = x[i], .yp_as = y[i]};
            fix_bare_eop_table.push_back(beop);
            fix_eop_table.push_back(beop.to_EOP());
        }

        json_config["telescope"]["require_eop"] = true;
        json_config["telescope"]["fatal_eop_out_of_range"] = fatal_eop_out_of_range;
        json_config["telescope"]["eop_updatable_config"] = "/eop_update";
        json_config["eop_update"] = {{"kotekan_update_endpoint", "json"},
                                     {"earth_orientation_parameter_table", fix_bare_eop_table}};

        Config conf;
        conf.update_config(json_config);
        configUpdater::instance().apply_config(conf);
        Telescope::instance(conf);
    }

    size_t N;
    std::vector<int64_t> t;
    std::vector<double> dut1;
    std::vector<double> x;
    std::vector<double> y;

    std::vector<EOP> fix_eop_table;
    std::vector<BareEOP> fix_bare_eop_table;
};

// The same EOP table, but out-of-range requests are fatal.
struct TelescopeFatalEOPFixture : public TelescopeEOPFixture {
    TelescopeFatalEOPFixture() : TelescopeEOPFixture(true) {}
};

// Uncomment to show kotekan logs to stdout during test run.
// BOOST_TEST_GLOBAL_FIXTURE(LoggingFixture);
BOOST_TEST_GLOBAL_FIXTURE(RestServerFixture);

/******************
 *
 * TESTS
 *
 ******************/


BOOST_GLOBAL_FIXTURE(kotekan_logging_fixture);

BOOST_FIXTURE_TEST_CASE(_name_tel, TelescopeFixture) {
    const Telescope& tel = Telescope::instance();

    BOOST_CHECK_EQUAL(tel.get_name(), "TestTelescope");
}

/*
 * @brief   Test position getters.
 */
BOOST_FIXTURE_TEST_CASE(_instrument_position, TelescopeFixture) {
    BOOST_TEST_MESSAGE(fmt::format("Testing telescope position."));

    const Telescope& tel = Telescope::instance();

    BOOST_CHECK_EQUAL(tel.get_itrs_lat_deg(), 50.123);
    BOOST_CHECK_EQUAL(tel.get_itrs_lon_deg(), -120.456);
}

BOOST_FIXTURE_TEST_CASE(_get_eop_table, TelescopeEOPFixture) {
    const Telescope& tel = Telescope::instance();

    std::vector<EOP> eop_table = tel.get_current_EOP_table();

    // Check table is right size
    BOOST_CHECK_EQUAL(eop_table.size(), N);

    // Check table is ordered in instrument time
    for (size_t i = 0; i < N - 1; i++)
        BOOST_CHECK_LT(eop_table[i].t_inst_ns, eop_table[i + 1].t_inst_ns);

    // Check table is also ordered in UT1
    for (size_t i = 0; i < N - 1; i++)
        BOOST_CHECK_LT(eop_table[i].t_ut1_ns, eop_table[i + 1].t_ut1_ns);

    // Check table entries are identical to what we sent, they might not be in same order though!
    std::set<size_t> found_indices;
    for (size_t i = 0; i < N; i++) {
        const auto it = std::find(fix_eop_table.begin(), fix_eop_table.end(), eop_table[i]);
        BOOST_CHECK_MESSAGE(it != fix_eop_table.end(),
                            fmt::format("EOP entry {:d} {} not found", i, eop_table[i]));

        size_t index = std::distance(fix_eop_table.begin(), it);

        BOOST_CHECK_MESSAGE(found_indices.count(index) == 0,
                            fmt::format("EOP entry {:d} {} occured again!", i, eop_table[i]));
        found_indices.insert(index);
    }
}

BOOST_FIXTURE_TEST_CASE(_get_eop_at_t, TelescopeEOPFixture) {
    const Telescope& tel = Telescope::instance();

    int64_t giga = 1'000'000'000;

    std::vector<EOP> eop_table = tel.get_current_EOP_table();

    // Loop over intervals between times in tables (include times before/after
    for (size_t i = 0; i <= N; i++) {

        // For each interval, grab the left and right values (just copy for before/after)
        int64_t ta, tb;
        double dut1a, dut1b, xa, xb, ya, yb;
        if (i > 0) {
            ta = eop_table[i - 1].t_inst_ns;
            dut1a = eop_table[i - 1].delta_UT1_inst;
            xa = eop_table[i - 1].xp_as;
            ya = eop_table[i - 1].yp_as;
        } else {
            ta = eop_table[0].t_inst_ns - giga;
            dut1a = eop_table[0].delta_UT1_inst;
            xa = eop_table[0].xp_as;
            ya = eop_table[0].yp_as;
        }

        if (i < N) {
            tb = eop_table[i].t_inst_ns;
            dut1b = eop_table[i].delta_UT1_inst;
            xb = eop_table[i].xp_as;
            yb = eop_table[i].yp_as;
        } else {
            tb = eop_table[N - 1].t_inst_ns + giga;
            dut1b = eop_table[N - 1].delta_UT1_inst;
            xb = eop_table[N - 1].xp_as;
            yb = eop_table[N - 1].yp_as;
        }

        BOOST_TEST_MESSAGE(fmt::format("eop_a - t: {} dut1: {} x: {} y: {}", ta, dut1a, xa, ya));
        BOOST_TEST_MESSAGE(fmt::format("eop_b - t: {} dut1: {} x: {} y: {}", tb, dut1b, xb, yb));

        // Test a few points on this interval.
        for (double w : {0.0, 0.25, 0.5, 0.75, 1.0}) {

            BOOST_TEST_MESSAGE(fmt::format("w: {}", w));

            // Make  the target EOP
            BareEOP test_beop = {.t_inst_ns = ta + static_cast<int64_t>(w * (tb - ta)),
                                 .delta_UT1_inst = (1 - w) * dut1a + w * dut1b,
                                 .xp_as = (1 - w) * xa + w * xb,
                                 .yp_as = (1 - w) * ya + w * yb};
            EOP test_eop = test_beop.to_EOP();

            // Check the _at_time_ns function.
            EOP tel_eop = tel.get_EOP_at_time_ns(test_eop.t_inst_ns);

            check_eop_close(tel_eop, test_eop);

            // Check the _at_function while we're here.
            EOP tel_eop2 = tel.get_EOP_at_time(nanosec_i64_to_timespec(test_eop.t_inst_ns));

            check_eop_close(tel_eop2, test_eop);
        }
    }
}

BOOST_FIXTURE_TEST_CASE(_get_eop_at_ut1, TelescopeEOPFixture) {
    const Telescope& tel = Telescope::instance();

    int64_t giga = 1'000'000'000;

    std::vector<EOP> eop_table = tel.get_current_EOP_table();

    // Loop over intervals between times in tables (include times before/after
    for (size_t i = 0; i <= N; i++) {

        // For each interval, grab the left and right values (just copy for before/after)
        int64_t ut1a, ut1b;
        double dut1a, dut1b, xa, xb, ya, yb;
        if (i > 0) {
            ut1a = eop_table[i - 1].t_ut1_ns;
            dut1a = eop_table[i - 1].delta_UT1_inst;
            xa = eop_table[i - 1].xp_as;
            ya = eop_table[i - 1].yp_as;
        } else {
            ut1a = eop_table[0].t_ut1_ns - giga;
            dut1a = eop_table[0].delta_UT1_inst;
            xa = eop_table[0].xp_as;
            ya = eop_table[0].yp_as;
        }

        if (i < N) {
            ut1b = eop_table[i].t_ut1_ns;
            dut1b = eop_table[i].delta_UT1_inst;
            xb = eop_table[i].xp_as;
            yb = eop_table[i].yp_as;
        } else {
            ut1b = eop_table[N - 1].t_ut1_ns + giga;
            dut1b = eop_table[N - 1].delta_UT1_inst;
            xb = eop_table[N - 1].xp_as;
            yb = eop_table[N - 1].yp_as;
        }

        BOOST_TEST_MESSAGE(
            fmt::format("eop_a - ut1: {} dut1: {} x: {} y: {}", ut1a, dut1a, xa, ya));
        BOOST_TEST_MESSAGE(
            fmt::format("eop_b - ut1: {} dut1: {} x: {} y: {}", ut1b, dut1b, xb, yb));

        // Test a few points on this interval.
        for (double w : {0.0, 0.25, 0.5, 0.75, 1.0}) {

            BOOST_TEST_MESSAGE(fmt::format("w: {}", w));

            // Make  the target EOP
            EOP test_eop = {.t_inst_ns = 0,
                            .t_ut1_ns = ut1a + static_cast<int64_t>(w * (ut1b - ut1a)),
                            .delta_UT1_inst = (1 - w) * dut1a + w * dut1b,
                            .ERA_deg = 0.0,
                            .xp_as = (1 - w) * xa + w * xb,
                            .yp_as = (1 - w) * ya + w * yb};
            test_eop.t_inst_ns = get_time_ns_from_UT1(test_eop.t_ut1_ns, test_eop.delta_UT1_inst);
            test_eop.ERA_deg = get_ERA_from_UT1(test_eop.t_ut1_ns, nullptr);

            // Check the _at_UT1 function.
            EOP tel_eop = tel.get_EOP_at_UT1(test_eop.t_ut1_ns);

            check_eop_close(tel_eop, test_eop);
        }
    }
}

/*
 * @brief   With `fatal_eop_out_of_range` set, requests off the ends of the EOP
 *          table are fatal, while requests within it behave as usual.
 */
BOOST_FIXTURE_TEST_CASE(_get_eop_out_of_range_fatal, TelescopeFatalEOPFixture) {
    const Telescope& tel = Telescope::instance();

    int64_t giga = 1'000'000'000;

    std::vector<EOP> eop_table = tel.get_current_EOP_table();

    const EOP& eop_first = eop_table.front();
    const EOP& eop_last = eop_table.back();

    // Times within the table, including both end points, are fine.
    BOOST_CHECK_NO_THROW(tel.get_EOP_at_time_ns(eop_first.t_inst_ns));
    BOOST_CHECK_NO_THROW(tel.get_EOP_at_time_ns(eop_last.t_inst_ns));
    BOOST_CHECK_NO_THROW(tel.get_EOP_at_time(nanosec_i64_to_timespec(eop_first.t_inst_ns + giga)));
    BOOST_CHECK_NO_THROW(tel.get_EOP_at_UT1(eop_first.t_ut1_ns));
    BOOST_CHECK_NO_THROW(tel.get_EOP_at_UT1(eop_last.t_ut1_ns));

    // Times off either end of the table are not.
    BOOST_CHECK_THROW(tel.get_EOP_at_time_ns(eop_first.t_inst_ns - giga), FatalError);
    BOOST_CHECK_THROW(tel.get_EOP_at_time_ns(eop_last.t_inst_ns + giga), FatalError);
    BOOST_CHECK_THROW(tel.get_EOP_at_time(nanosec_i64_to_timespec(eop_first.t_inst_ns - giga)),
                      FatalError);
    BOOST_CHECK_THROW(tel.get_EOP_at_UT1(eop_first.t_ut1_ns - giga), FatalError);
    BOOST_CHECK_THROW(tel.get_EOP_at_UT1(eop_last.t_ut1_ns + giga), FatalError);
}


// A quarter wavelength of projected separation gives opposite quadratures in the two zones.
BOOST_AUTO_TEST_CASE(sky_tone_phase) {
    for (const int zone : {1, 2}) {
        for (const int direction : {-1, 1}) {
            json data = json::parse(default_tel_config_str);
            data["adc_frequency"] = 4 * 299792458.0;
            data["num_samples_per_frame"] = 4;
            data["sources"] = json::array({{{"amplitude", 4},
                                            {"direction", {0.5 * direction, 0.0}},
                                            {"tone_cycles_per_frame", 1}}});
            auto& tel = data["telescope"];
            tel["nyquist_zone"] = zone;
            tel["dish_separation_x_m"] = 0.5 / (zone == 1 ? 1.25 : 2.75);
            tel["dish_separation_y_m"] = 1.0;
            for (int d : {0, 1})
                tel["dish_inputs"].push_back({{"dish_idx", d},
                                              {"grid_x_idx", d},
                                              {"grid_y_idx", 0},
                                              {"type", "ArrayDish"},
                                              {"feed_pos_disp_m", {0., 0., 0.}}});
            Config config;
            config.update_config(data);
            testSkySignal sky(config, "/", 4, {1}, 1, 2);
            kotekan::int4x2_swapped_withoffset_t voltage[8];
            sky.fill(voltage, 0, 0, 4, false);
            BOOST_CHECK_EQUAL(int(voltage[0][1]), 4);
            BOOST_CHECK_EQUAL(int(voltage[0][0]), 0);
            BOOST_CHECK_EQUAL(int(voltage[1][1]), 0);
            BOOST_CHECK_EQUAL(int(voltage[1][0]), direction * (zone == 1 ? 4 : -4));
            // Time advances in baseband coordinates in either zone.
            BOOST_CHECK_EQUAL(int(voltage[2][1]), 0);
            BOOST_CHECK_EQUAL(int(voltage[2][0]), 4);
        }
    }
}

#ifdef WITH_FFTW
namespace {
constexpr int pulse_num_times = 8192, pulse_num_frames = 6, pulse_num_dishes = 2,
              pulse_num_pols = 2;
const std::vector<int> pulse_channels = {768, 769};
constexpr std::ptrdiff_t pulse_num_elements = 2 * pulse_num_pols * pulse_num_dishes;
// 1024 channels of the pathfinder width, so that the channel response is cheap
constexpr int pulse_num_chan = 1024;
constexpr double pulse_width = 3.2e9 / 16384; // channel width [Hz]
constexpr std::int64_t pulse_peak = 24000;

// The voltages of all frames, with a pulse of `snr` and the overlap-save block `block` (0: the
// default); with `split`, frame 2 is filled in two parts
std::vector<kotekan::int4x2_swapped_withoffset_t> pulse_voltages(const double snr, const int block,
                                                                 const bool split) {
    json data = json::parse(default_tel_config_str);
    data["adc_frequency"] = pulse_num_chan * pulse_width;
    data["num_samples_per_frame"] = pulse_num_chan;
    data["noise_rms"] = 2.0;
    data["noise_period_frames"] = 0;
    data["fengine_num_taps"] = 4;
    if (block > 0)
        data["pulse_block_size"] = block;
    data["pulses"] = json::array({{{"snr", snr},
                                   {"direction", {0.2, 0.1}},
                                   {"peak_seq", pulse_peak},
                                   {"fwhm_samples", 781},
                                   {"dm", 100},
                                   {"reference_frequency", 768 * pulse_width}}});
    auto& tel = data["telescope"];
    tel["dish_separation_x_m"] = 6.3;
    tel["dish_separation_y_m"] = 8.5;
    for (int d = 0; d < pulse_num_dishes; ++d)
        tel["dish_inputs"].push_back({{"dish_idx", d},
                                      {"grid_x_idx", d},
                                      {"grid_y_idx", 0},
                                      {"type", "ArrayDish"},
                                      {"feed_pos_disp_m", {0., 0., 0.}}});
    Config config;
    config.update_config(data);
    testSkySignal sky(config, "/", pulse_num_times, pulse_channels, pulse_num_pols,
                      pulse_num_dishes);
    std::vector<kotekan::int4x2_swapped_withoffset_t> voltage(
        std::size_t(pulse_num_frames) * pulse_num_times * pulse_num_elements);
    for (int n = 0; n < pulse_num_frames; ++n) {
        auto* const frame = &voltage[std::size_t(n) * pulse_num_times * pulse_num_elements];
        if (split && n == 2) {
            sky.fill(frame, n * pulse_num_times, 0, 3000, false);
            sky.fill(frame, n * pulse_num_times, 3000, pulse_num_times, false);
        } else {
            sky.fill(frame, n * pulse_num_times, 0, pulse_num_times, false);
        }
    }
    return voltage;
}

std::complex<double> voltage_value(const kotekan::int4x2_swapped_withoffset_t v) {
    return std::complex<double>(v[1], v[0]); // the arguments are (imaginary, real)
}
} // namespace

// A dispersed pulse does not depend on the overlap-save blocks or on how the rows of a frame are
// filled, and arrives at the dispersion delay of each channel.
BOOST_AUTO_TEST_CASE(sky_pulse_blocks) {
    BOOST_CHECK_CLOSE(testSkySignal::K_DM, 4.148808e15, 1e-4); // [Hz^2 s / (pc cm^-3)]
    const auto pulse = pulse_voltages(1.0, 0, false);
    const auto other = pulse_voltages(1.0, 65536, true);
    const auto noise = pulse_voltages(0.0, 0, false);
    double diff = 0, signal = 0;
    std::vector<double> sum_t(pulse_channels.size(), 0), sum(pulse_channels.size(), 0);
    for (std::size_t i = 0; i < pulse.size(); ++i) {
        diff += std::norm(voltage_value(pulse[i]) - voltage_value(other[i]));
        const double p = std::norm(voltage_value(pulse[i]) - voltage_value(noise[i]));
        signal += p;
        const std::size_t f = i % pulse_num_elements / (pulse_num_pols * pulse_num_dishes);
        sum_t[f] += p * double(i / pulse_num_elements);
        sum[f] += p;
    }
    BOOST_TEST_MESSAGE(fmt::format("pulse rms {:.3f}, block difference rms {:.3f}",
                                   std::sqrt(signal / pulse.size()),
                                   std::sqrt(diff / pulse.size())));
    // The blocks differ only in the truncated tails of the band edges (about 1e-4 of the power),
    // which change the rounding of a few samples; a wrong block boundary differs by about the
    // pulse itself
    BOOST_CHECK(diff < 0.1 * signal);

    // The arrival time in each channel: the reference channel at the peak, the next one earlier
    // by the delay between the channel centres (to a fraction of the width)
    for (std::size_t f = 0; f < pulse_channels.size(); ++f) {
        const double nu = pulse_channels[f] * pulse_width, nu_ref = pulse_channels[0] * pulse_width;
        const double expected =
            pulse_peak
            + testSkySignal::K_DM * 100 * (1 / (nu * nu) - 1 / (nu_ref * nu_ref)) * pulse_width;
        BOOST_TEST_MESSAGE(fmt::format("channel {:d}: arrival {:.1f}, expected {:.1f}",
                                       pulse_channels[f], sum_t[f] / sum[f], expected));
        BOOST_CHECK(std::abs(sum_t[f] / sum[f] - expected) < 100);
    }
}

namespace {
constexpr int sky_num_times = 4096, sky_num_frames = 8;
const std::vector<int> sky_channels = {100, 300};

// The voltages [frame][T][F][P][D=1] of one dish at the origin with `noise_sources`, receiver
// noise of 1 LSB and no channel shape (the channel width is 195312.5 Hz)
std::vector<std::complex<double>> sky_voltages(const json& noise_sources, const int zone) {
    json data = json::parse(default_tel_config_str);
    data["adc_frequency"] = 1024 * 195312.5;
    data["num_samples_per_frame"] = 1024;
    data["noise_rms"] = 1.0;
    data["noise_period_frames"] = 0;
    data["noise_sources"] = noise_sources;
    auto& tel = data["telescope"];
    tel["nyquist_zone"] = zone;
    tel["dish_separation_x_m"] = 6.3;
    tel["dish_separation_y_m"] = 8.5;
    tel["dish_inputs"].push_back({{"dish_idx", 0},
                                  {"grid_x_idx", 0},
                                  {"grid_y_idx", 0},
                                  {"type", "ArrayDish"},
                                  {"feed_pos_disp_m", {0., 0., 0.}}});
    Config config;
    config.update_config(data);
    testSkySignal sky(config, "/", sky_num_times, sky_channels, 2, 1);
    const std::size_t frame_size = sky_num_times * sky_channels.size() * 2;
    std::vector<kotekan::int4x2_swapped_withoffset_t> frame(frame_size);
    std::vector<std::complex<double>> voltage;
    for (int n = 0; n < sky_num_frames; ++n) {
        sky.fill(frame.data(), n * sky_num_times, 0, sky_num_times, false);
        for (const auto v : frame)
            voltage.push_back(voltage_value(v));
    }
    return voltage;
}

// E[x_a[t + lag] conj(x_b[t])] of channel slot f, polarizations a and b
std::complex<double> sky_correlation(const std::vector<std::complex<double>>& voltage, const int f,
                                     const int a, const int b, const int lag) {
    const std::size_t row = sky_channels.size() * 2, num_rows = voltage.size() / row;
    std::complex<double> sum = 0;
    for (std::size_t t = 0; t + lag < num_rows; ++t)
        sum += voltage[(t + lag) * row + 2 * f + a] * std::conj(voltage[t * row + 2 * f + b]);
    return sum / double(num_rows - lag);
}
} // namespace

// Noise sources follow their spectrum, unpolarized ones have no cross-polarization, `pol_phase`
// is the phase on the sky in either zone, and a constant track is the fixed direction.
BOOST_AUTO_TEST_CASE(sky_noise_spectrum) {
    // Rounding to integers adds 1/12 per component
    const double floor = 2 * (1.0 + 1.0 / 12);

    // A power law S_0 (ν / ν_0)^-2 with ν_0 at channel 300, and in channel 300 an unpolarized
    // line at δ = 0.2 of width 0.05 channel widths (correlation exp(2πi δ m - 2π² σ² m²) at lag m)
    const double width = 195312.5;
    const json spectral =
        json::array({{{"snr", 0.25},
                      {"direction", {0.0, 0.0}},
                      {"spectrum", {{"continuum", {1.0, 300 * width, -2.0}}}},
                      {"channels", {100, 300}}},
                     {{"snr", 4.0},
                      {"direction", {0.0, 0.0}},
                      {"spectrum", {{"lines", {{1.0, 300.2 * width, 0.05 * width}}}}},
                      {"channels", {300}},
                      {"unpolarized", true}}});
    const auto voltage = sky_voltages(spectral, 1);
    const double p100 = sky_correlation(voltage, 0, 0, 0, 0).real() - floor;
    const double p300 = sky_correlation(voltage, 1, 0, 0, 0).real() - floor;
    // Channel 100 holds 9 times the continuum; channel 300 also the line, whose mean over the
    // channel is sqrt(2π) σ
    const double continuum = 2 * 0.25, line = 2 * 4.0 * std::sqrt(2 * M_PI) * 0.05;
    BOOST_TEST_MESSAGE(fmt::format("channel 100 {:.4f}, channel 300 {:.4f}", p100, p300));
    BOOST_CHECK_CLOSE(p100, 9 * continuum, 5);
    BOOST_CHECK_CLOSE(p300, continuum + line, 5);
    // The line in the lag-1 correlation of channel 300 (the continuum is nearly white there)
    const std::complex<double> r1 = sky_correlation(voltage, 1, 1, 1, 1);
    const std::complex<double> expected =
        line * std::polar(std::exp(-2 * M_PI * M_PI * 0.05 * 0.05), 2 * M_PI * 0.2);
    BOOST_TEST_MESSAGE(fmt::format("lag 1: ({:.4f}, {:.4f}), expected ({:.4f}, {:.4f})", r1.real(),
                                   r1.imag(), expected.real(), expected.imag()));
    BOOST_CHECK(std::abs(r1 - expected) < 0.05 * std::abs(expected));
    // The unpolarized line adds nothing to the cross-polarization, the continuum all of it
    const std::complex<double> cross = sky_correlation(voltage, 1, 0, 1, 0);
    BOOST_TEST_MESSAGE(fmt::format("channel 300 X conj(Y) ({:.4f}, {:.4f}), expected {:.4f}",
                                   cross.real(), cross.imag(), continuum));
    BOOST_CHECK(std::abs(cross - continuum) < 0.1 * line);

    for (const int zone : {1, 2}) {
        const json polarized = json::array(
            {{{"snr", 2.0}, {"direction", {0.0, 0.0}}, {"pol", {1.0, 0.5}}, {"pol_phase", 0.7}}});
        const auto pol = sky_voltages(polarized, zone);
        // E[x_0 conj(x_1)] = 2 snr w_0 w_1 exp(-i z_s pol_phase)
        const std::complex<double> c01 = sky_correlation(pol, 0, 0, 1, 0);
        BOOST_TEST_MESSAGE(
            fmt::format("zone {:d}: X conj(Y) ({:.4f}, {:.4f})", zone, c01.real(), c01.imag()));
        BOOST_CHECK(std::abs(c01 - std::polar(2.0, (zone == 1 ? -0.7 : 0.7))) < 0.05 * 2);
    }

    // A constant track is the fixed direction
    const json fixed = json::array({{{"snr", 1.0}, {"direction", {0.3, -0.2}}}});
    const json tracked =
        json::array({{{"snr", 1.0}, {"track", {{0, 0.3, -0.2}, {1e9, 0.3, -0.2}}}}});
    BOOST_CHECK(sky_voltages(fixed, 1) == sky_voltages(tracked, 1));
}
#endif
