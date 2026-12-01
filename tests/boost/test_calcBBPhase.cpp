#define BOOST_TEST_MODULE "test_calcBBPhase"

#include "Config.hpp"                // for Config
#include "NDArray.hpp"               // for NDArray
#include "StageFactory.hpp"          // for StageFactoryRegistry
#include "Telescope.hpp"             // for Telescope
#include "buffer.hpp"                // for Buffer
#include "bufferContainer.hpp"       // for bufferContainer
#include "chordMetadata.hpp"         // for chordMetadata, get_chord_metadata
#include "kotekanLoggingFixture.hpp" // for kotekan_logging_fixture
#include "metadata.hpp"              // for metadataPool
#include "test_utils.hpp"            // for add_test_telescope_config

#include "json.hpp" // for json

#include <algorithm>                         // for clamp
#include <boost/test/included/unit_test.hpp> // for BOOST_CHECK_EQUAL, BOOST_REQUIRE
#include <cmath>                             // for cos, sin, lrint
#include <complex>                           // for complex
#include <cstdint>                           // for int8_t, int32_t
#include <memory>                            // for unique_ptr
#include <string>                            // for string
#include <vector>                            // for vector

using kotekan::bufferContainer;
using kotekan::Config;
using json = nlohmann::json;

BOOST_GLOBAL_FIXTURE(kotekan_logging_fixture);

// The test telescope has 2 dishes. One beam at the grid zenith, where every dish has phase 0,
// so a phase matrix entry is 127.5 w, rounded and clamped to 127, with w = 1/conj(g) scaled so
// that the largest weight of each frequency and polarization is 1.
static const int num_dishes = 2;
static const int num_polarizations = 2;
static const int num_elements = num_dishes * num_polarizations;
static const int num_frequencies = 2;
static const std::vector<int> coarse_freq = {900, 901};
static const std::int64_t lifetime = 64;

// The gain phase of element e at frequency f
static double gain_angle(int f, int e) {
    return 0.3 + 0.7 * f + 1.1 * e;
}

// |g| of element e (e = dish + polarization * num_dishes), 0 for the element `zero`
static double gain_abs(int e, int zero) {
    return e == zero ? 0 : 1 + e;
}

// The entry of element e at frequency f: g/|g|^2 times the smallest nonzero |g| of e's
// polarization, as 127.5 times that, rounded and clamped
static std::complex<int> expected_entry(int f, int e, int zero) {
    if (gain_abs(e, zero) == 0)
        return {0, 0};
    const int first = e / num_dishes * num_dishes;
    double min_abs = INFINITY;
    for (int d = first; d < first + num_dishes; ++d)
        if (gain_abs(d, zero) > 0)
            min_abs = std::min(min_abs, gain_abs(d, zero));
    const double w = min_abs / gain_abs(e, zero);
    auto quantize = [](double x) { return std::clamp(int(std::lrint(127.5 * x)), -127, 127); };
    return {quantize(w * std::cos(gain_angle(f, e))), quantize(w * std::sin(gain_angle(f, e)))};
}

struct harness {
    Config config;
    std::shared_ptr<metadataPool> pool;
    std::unique_ptr<Buffer> positions, mask, gains, phase, scale;
    bufferContainer bc;
    std::unique_ptr<kotekan::Stage> stage;

    explicit harness(bool with_gains) :
        pool(metadataPool::create(32, sizeof(chordMetadata), "pool", "chordMetadata")) {
        chordMetadata metadata; // register the metadata type from the static library
        json cfg = {{"cpu_affinity", {0}},
                    {"log_level", "WARN"},
                    {"num_components", 2},
                    {"num_dishes", num_dishes},
                    {"num_polarizations", num_polarizations},
                    {"num_frequencies", num_frequencies},
                    {"num_times", lifetime},
                    {"bb_num_beams", 1},
                    {"bb_gain", 0.125},
                    {"bb_phase_lifetime_in_samples", lifetime}};
        add_test_telescope_config(cfg);
        cfg["phase"] = {{"bb_beam_positions", "positions"},
                        {"bf_mask", "mask"},
                        {"bb_phase", "phase"},
                        {"bb_scale", "scale"}};
        if (with_gains)
            cfg["phase"]["gains"] = "gains";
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
        positions = make("positions", 2 * sizeof(float),
                         kotekan::NDArray<float, 2>::describe("bb_beam_positions", {1, 2},
                                                              {"B", "X/Y"}, {1, 1}));
        mask = make("mask", num_elements,
                    kotekan::NDArray<std::int8_t, 3>::describe(
                        "bf_mask", {1, num_polarizations, num_dishes}, {"Tbf", "P", "D"},
                        {lifetime, 1, 1}));
        gains = make("gains", num_frequencies * num_elements * 2 * sizeof(float),
                     kotekan::NDArray<float, 4>::describe(
                         "gain", {num_frequencies, num_polarizations, num_dishes, 2},
                         {"F", "P", "D", "C"}, {1, 1, 1, 1}));
        phase = make("phase", num_frequencies * num_polarizations * num_elements,
                     kotekan::NDArray<std::int8_t, 6>::describe(
                         "A", {1, num_frequencies, num_polarizations, 1, num_dishes, 2},
                         {"Tbb", "F", "P", "B", "D", "C"}, {lifetime, 1, 1, 1, 1, 1}));
        scale = make("scale", num_frequencies * num_polarizations * sizeof(std::int32_t),
                     kotekan::NDArray<std::int32_t, 3>::describe(
                         "S", {num_frequencies, num_polarizations, 1}, {"F", "P", "B"}, {1, 1, 1}));
        positions->register_producer("test");
        mask->register_producer("test");
        gains->register_producer("test");
        phase->register_consumer("test");
        scale->register_consumer("test");

        auto makers = kotekan::StageFactoryRegistry::get_registered_stages();
        stage.reset(makers.at("calcBBPhase")->create(config, "/phase", bc));
        stage->start();
    }

    ~harness() {
        for (Buffer* b : {positions.get(), mask.get(), gains.get(), phase.get(), scale.get()})
            b->send_shutdown_signal();
        stage->stop();
        stage->join();
    }

    // The beam at the grid zenith, or switched off
    void put_position(int frame, bool beam_on = true) {
        const int id = frame % 2;
        float* p = (float*)positions->wait_for_empty_frame("test", id);
        BOOST_REQUIRE(p != nullptr);
        p[0] = p[1] = beam_on ? 0 : NAN;
        positions->allocate_new_metadata_object(id);
        auto meta = get_chord_metadata(positions.get(), id);
        meta->set_fpga_seq_num(frame * lifetime);
        meta->set_time_downsampling_fpga(lifetime);
        meta->set_coarse_freq(coarse_freq);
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

    // |g| = gain_abs(e, zero) at gain_angle(f, e)
    void put_gains(int frame, int zero) {
        const int id = frame % 2;
        float* g = (float*)gains->wait_for_empty_frame("test", id);
        BOOST_REQUIRE(g != nullptr);
        for (int f = 0; f < num_frequencies; ++f)
            for (int e = 0; e < num_elements; ++e) {
                const int i = f * num_elements + e;
                const double a = gain_abs(e, zero);
                g[2 * i] = float(a * std::cos(gain_angle(f, e)));
                g[2 * i + 1] = float(a * std::sin(gain_angle(f, e)));
            }
        gains->allocate_new_metadata_object(id);
        get_chord_metadata(gains.get(), id)->set_coarse_freq(coarse_freq);
        gains->mark_frame_full("test", id);
    }

    // Consume phase frame `frame` and compare with entry(f, e)
    template<typename F>
    void check_phase(int frame, F entry) {
        const int id = frame % 2;
        const std::int8_t* A = (const std::int8_t*)phase->wait_for_full_frame("test", id);
        BOOST_REQUIRE(A != nullptr);
        BOOST_CHECK(get_chord_metadata(phase.get(), id)->get_coarse_freq() == coarse_freq);
        for (int f = 0; f < num_frequencies; ++f)
            for (int e = 0; e < num_elements; ++e) {
                // [F][P][B=1][D][C] with e = dish + polr * num_dishes
                const int idx = f * num_elements + e;
                const std::complex<int> want = entry(f, e);
                // The stage rounds a float, this test a double: allow 1 in the last place
                BOOST_CHECK_MESSAGE(std::abs(int(A[2 * idx]) - want.real()) <= 1
                                        && std::abs(int(A[2 * idx + 1]) - want.imag()) <= 1,
                                    "f=" << f << " e=" << e << ": got (" << int(A[2 * idx]) << ", "
                                         << int(A[2 * idx + 1]) << "), want " << want);
            }
        phase->mark_frame_empty("test", id);
    }
};

BOOST_AUTO_TEST_CASE(test_without_gains) {
    harness h(false);
    h.put_position(0);
    h.put_mask(0, 3);
    h.check_phase(
        0, [](int, int e) { return e == 3 ? std::complex<int>(0, 0) : std::complex<int>(127, 0); });
    // A beam that is off has no phases
    h.put_position(1, false);
    h.put_mask(1, -1);
    h.check_phase(1, [](int, int) { return std::complex<int>(0, 0); });
}

BOOST_AUTO_TEST_CASE(test_gain_weights) {
    harness h(true);
    // The first phase matrix waits for the first gains. Element 1 has gain 0 and element 3 is
    // a bad feed, whose weight still counts in the scaling of its polarization.
    h.put_position(0);
    h.put_gains(0, 1);
    h.put_mask(0, 3);
    h.check_phase(
        0, [](int f, int e) { return e == 3 ? std::complex<int>(0, 0) : expected_entry(f, e, 1); });
    // New gains reach the next phase matrix
    h.put_gains(1, 2);
    h.put_position(1);
    h.put_mask(1, -1);
    h.check_phase(1, [](int f, int e) { return expected_entry(f, e, 2); });
}
