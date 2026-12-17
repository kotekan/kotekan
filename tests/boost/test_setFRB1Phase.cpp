#define BOOST_TEST_MODULE "test_setFRB1Phase"

#include "CHORDTelescope.hpp"        // for CHORDTelescope
#include "Config.hpp"                // for Config
#include "DataType.hpp"              // for float16_t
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

#include <boost/test/included/unit_test.hpp> // for BOOST_CHECK_EQUAL, BOOST_REQUIRE
#include <cmath>                             // for abs, cos, isnan, sin, sqrt, NAN
#include <complex>                           // for complex, conj, norm, polar
#include <cstdint>                           // for int8_t, int64_t, uint8_t
#include <cstring>                           // for strnlen
#include <memory>                            // for unique_ptr
#include <string>                            // for string
#include <vector>                            // for vector

using kotekan::bufferContainer;
using kotekan::Config;
using json = nlohmann::json;

BOOST_GLOBAL_FIXTURE(kotekan_logging_fixture);

// Three dishes on a 2 x 2 grid: dish d at cell d, and a padding dish at cell 3. Three coarse
// frequencies, of which the weights use channels 1 and 2, upchannelized by 2, in a buffer with
// room for three channels: fine channels 4 and 5 are unused.
static const int num_dishes = 3;
static const int num_cells = 4;
static const int num_polarizations = 2;
static const int num_elements = num_dishes * num_polarizations;
static const std::vector<int> frequency_channels = {900, 901, 902};
static const int num_frequencies = 3;
static const int upchan_factor = 2;
static const int upchan_min_channel = 1;
static const int upchan_num_channels = 2;
static const int upchan_max_num_channels = 3;
static const int num_fine = upchan_max_num_channels * upchan_factor;
static const std::int64_t lifetime = 64;
// The voltages begin at FPGA sample seq0
static const std::int64_t seq0 = 1000;
static const double input_scale = 0.5;

// |g| of element e = dish + polarization * num_dishes, from one of two tables, at the phase
// gain_angle(f, e). A gain of 0 gives weight 0.
static const double gain_abs[2][num_elements] = {{1, 2, 0.5, 4, 0, 1}, {1, 1, 1, 1, 1, 1}};

static double gain_angle(int f, int e) {
    return 0.3 + 0.7 * f + 1.1 * e;
}

struct harness {
    Config config;
    std::shared_ptr<metadataPool> pool;
    std::unique_ptr<Buffer> voltage, mask, gains, record, phase;
    bufferContainer bc;
    std::unique_ptr<kotekan::Stage> stage;

    // The FRB1 output begins (taps - 1) * max_upchannelization_factor / 2 samples after the
    // voltages, and weight frame `k` uses mask and gains frame `k + num_skipped`
    const std::int64_t output_offset;
    const int num_skipped;

    // Gains table of each gains frame; empty without gains
    std::vector<int> table;

    // The stage reads the buffers it is given. Without `start`, it is only constructed.
    explicit harness(bool with_gains, bool with_record = false, bool start = true,
                     int max_upchannelization_factor = 2) :
        pool(metadataPool::create(32, sizeof(chordMetadata), "pool", "chordMetadata")),
        output_offset(3 * max_upchannelization_factor / 2),
        num_skipped(int(output_offset / lifetime)) {
        chordMetadata metadata; // register the metadata type from the static library
        json cfg = {{"cpu_affinity", {0}},
                    {"log_level", "WARN"},
                    {"num_components", 2},
                    {"num_dishes", num_dishes},
                    {"num_polarizations", num_polarizations},
                    {"frequency_channels", frequency_channels},
                    {"upchan_factor", upchan_factor},
                    {"upchan_min_channel", upchan_min_channel},
                    {"upchan_max_channel", upchan_min_channel + upchan_num_channels},
                    {"upchan_max_num_channels", upchan_max_num_channels},
                    {"frb1_input_scale", input_scale},
                    {"frb1_phase_lifetime_in_samples", lifetime},
                    {"max_upchannelization_factor", max_upchannelization_factor}};
        add_test_telescope_config(cfg);
        for (const char* key : {"telescope", "/telescope"}) {
            cfg[key]["num_dishes"] = num_dishes;
            cfg[key]["dish_grid_size_x"] = 2;
            cfg[key]["dish_grid_size_y"] = 2;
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
        cfg["phase"] = {
            {"frb1_phase", "phase"}, {"bf_mask", "mask"}, {"metadata_source", "voltage"}};
        if (with_gains)
            cfg["phase"]["gains"] = "gains";
        if (with_record)
            cfg["phase"]["gains_record"] = "record";
        config.update_config(cfg);
        Telescope::instance(config);

        auto make = [&](const std::string& name, int num_frames, std::size_t size,
                        const std::shared_ptr<const kotekan::FrameDesc>& desc) {
            auto buf = std::make_unique<Buffer>(num_frames, size, pool, name, "standard", 0, false,
                                                false, std::vector<int>{}, true);
            if (desc)
                buf->ensure_frame_desc(desc);
            bc.add_buffer(name, buf.get());
            return buf;
        };
        voltage = make("voltage", 1, 1, nullptr);
        mask = make("mask", 2, num_elements,
                    kotekan::NDArray<std::int8_t, 3>::describe(
                        "bf_mask", {1, num_polarizations, num_dishes}, {"Tbf", "P", "D"},
                        {lifetime, 1, 1}));
        gains = make("gains", 2, num_frequencies * num_elements * 2 * sizeof(float),
                     gains_frame_desc(lifetime, num_frequencies, num_polarizations, num_dishes));
        record = make("record", 2, gains_update_id_length, gains_update_id_frame_desc());
        phase = make("phase", 2, num_fine * num_polarizations * num_cells * 2 * sizeof(float16_t),
                     kotekan::NDArray<float16_t, 6>::describe(
                         "W", {1, num_fine, num_polarizations, 2, 2, 2},
                         {"TW", "Fbar", "P", "dishN", "dishM", "C"}, {lifetime, 1, 1, 1, 1, 1}));
        voltage->register_producer("test");
        mask->register_producer("test");
        gains->register_producer("test");
        record->register_consumer("test");
        phase->register_consumer("test");

        auto makers = kotekan::StageFactoryRegistry::get_registered_stages();
        stage.reset(makers.at("setFRB1Phase")->create(config, "/phase", bc));
        if (!start)
            return;
        stage->start();
        put_voltage();
    }

    // The first voltage frame, which starts the weight sequence numbers
    void put_voltage() {
        BOOST_REQUIRE(voltage->wait_for_empty_frame("test", 0) != nullptr);
        voltage->allocate_new_metadata_object(0);
        get_chord_metadata(voltage.get(), 0)->set_fpga_seq_num(seq0);
        get_chord_metadata(voltage.get(), 0)->set_time_downsampling_fpga(1);
        voltage->mark_frame_full("test", 0);
    }

    ~harness() {
        for (Buffer* b : {voltage.get(), mask.get(), gains.get(), record.get(), phase.get()})
            b->send_shutdown_signal();
        stage->stop();
        stage->join();
    }

    // All feeds good except element `bad`
    void put_mask(int frame, int bad) {
        const int id = frame % 2;
        std::int8_t* m = (std::int8_t*)mask->wait_for_empty_frame("test", id);
        BOOST_REQUIRE(m != nullptr);
        for (int e = 0; e < num_elements; ++e)
            m[e] = e != bad;
        mask->allocate_new_metadata_object(id);
        get_chord_metadata(mask.get(), id)->set_fpga_seq_num(seq0 + frame * lifetime);
        mask->mark_frame_full("test", id);
    }

    // Gains frame `frame` with the gains of gain_abs[t], for the FPGA samples of mask frame
    // `frame` or starting at `seq` if given
    void put_gains(int frame, int t, const std::string& update_id, std::int64_t seq = -1) {
        const int id = frame % 2;
        float* g = (float*)gains->wait_for_empty_frame("test", id);
        BOOST_REQUIRE(g != nullptr);
        for (int f = 0; f < num_frequencies; ++f)
            for (int e = 0; e < num_elements; ++e) {
                const int i = f * num_elements + e;
                g[2 * i] = float(gain_abs[t][e] * std::cos(gain_angle(f, e)));
                g[2 * i + 1] = float(gain_abs[t][e] * std::sin(gain_angle(f, e)));
            }
        gains->allocate_new_metadata_object(id);
        const auto meta = get_chord_metadata(gains.get(), id);
        meta->set_coarse_freq(frequency_channels);
        meta->set_fpga_seq_num(seq >= 0 ? seq : seq0 + frame * lifetime);
        meta->set_time_downsampling_fpga(lifetime);
        meta->set_update_id(update_id);
        gains->mark_frame_full("test", id);
        table.push_back(t);
    }

    // The weight of element e at coarse channel index f in weight frame `frame`, before
    // normalization: 1/conj(g), and 0 for the bad feed and a zero gain
    std::complex<double> inverse_gain(int frame, int f, int e, int bad) const {
        if (e == bad)
            return 0;
        if (table.empty())
            return 1;
        const int t = table.at(frame + num_skipped);
        const double a = gain_abs[t][e];
        if (a == 0)
            return 0;
        return 1.0 / std::conj(std::polar(a, gain_angle(f, e)));
    }

    // Consume weight frame `frame` and compare it with the class comment's definition
    void check_phase(int frame, int bad) {
        const int id = frame % 2;
        const std::complex<float16_t>* W =
            (const std::complex<float16_t>*)phase->wait_for_full_frame("test", id);
        BOOST_REQUIRE(W != nullptr);
        const auto meta = get_chord_metadata(phase.get(), id);
        BOOST_CHECK_EQUAL(meta->get_fpga_seq_num(), seq0 + output_offset + frame * lifetime);
        for (int fine = 0; fine < num_fine; ++fine)
            for (int polr = 0; polr < num_polarizations; ++polr) {
                const int f = upchan_min_channel + fine / upchan_factor;
                double sum_abs2 = 0;
                for (int dish = 0; dish < num_dishes; ++dish)
                    sum_abs2 += std::norm(inverse_gain(frame, f, dish + polr * num_dishes, bad));
                for (int cell = 0; cell < num_cells; ++cell) {
                    // [Fbar][P][dishN][dishM]
                    const std::complex<float16_t> got =
                        W[(fine * num_polarizations + polr) * 4 + cell];
                    const std::complex<double> W_got(double(got.real()), double(got.imag()));
                    if (fine >= upchan_num_channels * upchan_factor) {
                        BOOST_CHECK(std::isnan(W_got.real()));
                        continue;
                    }
                    const std::complex<double> want =
                        cell >= num_dishes
                            ? input_scale
                            : input_scale * std::sqrt(num_dishes / sum_abs2)
                                  * inverse_gain(frame, f, cell + polr * num_dishes, bad);
                    BOOST_CHECK_MESSAGE(std::abs(W_got - want) <= 2e-3 * std::abs(want) + 1e-6,
                                        "frame=" << frame << " fine=" << fine << " polr=" << polr
                                                 << " cell=" << cell << ": got " << W_got
                                                 << ", want " << want);
                }
            }
        phase->mark_frame_empty("test", id);
    }

    // Consume the next gains record and check it
    void check_record(int record_index, int frame, const std::string& update_id) {
        const int id = record_index % 2;
        const std::uint8_t* r = record->wait_for_full_frame("test", id);
        BOOST_REQUIRE(r != nullptr);
        const char* c = reinterpret_cast<const char*>(r);
        BOOST_CHECK_EQUAL(std::string(c, strnlen(c, gains_update_id_length)), update_id);
        const auto meta = get_chord_metadata(record.get(), id);
        BOOST_CHECK_EQUAL(meta->get_fpga_seq_num(), seq0 + output_offset + frame * lifetime);
        record->mark_frame_empty("test", id);
    }
};

BOOST_AUTO_TEST_CASE(test_without_gains) {
    harness h(false);
    h.put_mask(0, -1);
    h.check_phase(0, -1);
    // The other dishes of the bad feed's polarization make up for its noise
    h.put_mask(1, 4);
    h.check_phase(1, 4);
}

BOOST_AUTO_TEST_CASE(test_gains_and_record) {
    harness h(true, true);
    // Each weight frame uses the gains frame of its mask frame. The first is recorded.
    h.put_gains(0, 0, "first");
    h.put_mask(0, -1);
    h.check_phase(0, -1);
    h.check_record(0, 0, "first");
    // A bad feed changes the weights, but not the record
    h.put_gains(1, 0, "first");
    h.put_mask(1, 1);
    h.check_phase(1, 1);
    // New gains reach the weight frame of the same mask frame, and its record
    h.put_gains(2, 1, "second");
    h.put_mask(2, -1);
    h.check_phase(2, -1);
    h.check_record(1, 2, "second");
}

BOOST_AUTO_TEST_CASE(test_skipped_frames) {
    // The output begins 96 samples after the voltages, more than a lifetime: weight frame `k`
    // uses mask and gains frame `k + 1`, and the first of each is skipped
    harness h(true, true, true, 64);
    BOOST_REQUIRE_EQUAL(h.num_skipped, 1);
    h.put_gains(0, 1, "skipped");
    h.put_mask(0, 2);
    h.put_gains(1, 0, "first");
    h.put_mask(1, -1);
    h.check_phase(0, -1);
    h.check_record(0, 0, "first");
    h.put_gains(2, 1, "second");
    h.put_mask(2, 1);
    h.check_phase(1, 1);
    h.check_record(1, 1, "second");
}

BOOST_AUTO_TEST_CASE(test_record_needs_gains) {
    BOOST_CHECK_THROW(harness(false, true, false), FatalError);
}

BOOST_AUTO_TEST_CASE(test_gains_seq_mismatch) {
    // Gains for other FPGA samples than the mask frame
    harness h(true, false, false);
    h.put_gains(0, 0, "first", seq0 + lifetime);
    h.put_mask(0, -1);
    h.put_voltage();
    BOOST_CHECK_THROW(h.stage->main_thread(), FatalError);
}
