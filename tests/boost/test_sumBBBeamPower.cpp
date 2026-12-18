#define BOOST_TEST_MODULE "test_sumBBBeamPower"

#include "Config.hpp"                // for Config
#include "NDArray.hpp"               // for GenericNDArray
#include "buffer.hpp"                // for Buffer
#include "bufferContainer.hpp"       // for bufferContainer
#include "chordMetadata.hpp"         // for get_chord_metadata
#include "configUpdater.hpp"         // for configUpdater
#include "kotekanLoggingFixture.hpp" // for kotekan_logging_fixture
#include "metadataFactory.hpp"       // for metadataFactory
#include "restClient.hpp"            // for restClient
#include "restServer.hpp"            // for restServer
#include "sumBBBeamPower.hpp"        // for sumBBBeamPower

#include "json.hpp" // for json

#include <algorithm>                         // for copy, fill, max
#include <boost/test/included/unit_test.hpp> // for BOOST_CHECK_EQUAL, BOOST_REQUIRE
#include <cmath>                             // for llround, sqrt
#include <map>                               // for map
#include <memory>                            // for shared_ptr
#include <random>                            // for mt19937
#include <stdint.h>                          // for int16_t, int32_t, int64_t, uint8_t
#include <string>                            // for string
#include <time.h>                            // for timespec, clock_gettime
#include <unistd.h>                          // for usleep
#include <vector>                            // for vector

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::metadataFactory;
using json = nlohmann::json;

BOOST_GLOBAL_FIXTURE(kotekan_logging_fixture);

static const int num_times = 4;
static const int num_beams = 3;
static const int num_freq = 3;
static const int64_t in_downsampling = 256;
static const int64_t frame_length = num_times * in_downsampling;
// The frames do not start at a multiple of their length
static const int64_t seq_offset = 100;
static const std::vector<int> freq_ids = {1600, 2048, 2049};

static std::mt19937 rng(1);

static int random_int(int low, int high) {
    return std::uniform_int_distribution<int>(low, high)(rng);
}

static json beam_outputs(const std::vector<json>& beams) {
    json block;
    block["beam_outputs"] = beams;
    return block;
}

static json beam(bool write, int64_t num_times_per_output, double truncation = 0) {
    return {{"write", write},
            {"num_times_per_output", num_times_per_output},
            {"truncation", truncation}};
}

struct Harness {
    Config config;
    metadataFactory mfac;
    std::map<std::string, std::shared_ptr<metadataPool>> pools;
    Buffer in, out;
    bufferContainer bc;
    int in_id = 0, out_id = 0;
    // The input frames [Tbp][B][F][4] by frame number
    std::map<int64_t, std::vector<int16_t>> frames;

    // With `updatable`, the stage takes its outputs from an updatable block
    static Config make_config(const json& outputs, bool updatable) {
        json cfg;
        cfg["type"] = "config";
        cfg["log_level"] = "ERROR";
        cfg["cpu_affinity"] = std::vector<int>{0};
        cfg["chord_pool"] = {{"kotekan_metadata_pool", "chordMetadata"},
                             {"num_metadata_objects", 64}};
        cfg["sum"] = {
            {"kotekan_stage", "sumBBBeamPower"}, {"in_buf", "power"}, {"out_buf", "beam_power"}};
        if (updatable) {
            cfg["updatable_config"]["bb_beam_outputs"] = outputs;
            cfg["updatable_config"]["bb_beam_outputs"]["kotekan_update_endpoint"] = "json";
            cfg["sum"]["updatable_config"]["beam_outputs"] = "/updatable_config/bb_beam_outputs";
        } else {
            cfg["sum"]["beam_outputs"] = outputs.at("beam_outputs");
        }
        Config config;
        config.update_config(cfg);
        return config;
    }

    Harness(const json& outputs, bool updatable = false) :
        config(make_config(outputs, updatable)), mfac(config), pools(mfac.build_pools()),
        in(8, num_times * num_beams * num_freq * 4 * 2, pools["chord_pool"], "power", "standard", 0,
           false, false, std::vector<int>{}, true),
        out(16, num_times * num_freq * 4 * 4, pools["chord_pool"], "beam_power", "standard", 0,
            false, false, std::vector<int>{}, true) {
        in.ensure_frame_desc(kotekan::GenericNDArray::describe(
            kotekan::int16, "bb_power", {num_times, num_beams, num_freq, 4},
            {"Tbp", "B", "F", "PP"}, {in_downsampling, 1, 1, 1}));
        in.register_producer("test");
        out.register_consumer("test");
        bc.add_buffer("power", &in);
        bc.add_buffer("beam_power", &out);
    }

    // Feed input frame `frame_number`. About one bin in `empty_one_in` has no valid sample.
    // With `largest`, every value is the largest the input can have.
    void feed(int64_t frame_number, int empty_one_in = 0, bool largest = false) {
        std::vector<int16_t> values(num_times * num_beams * num_freq * 4);
        for (std::size_t i = 0; i < values.size(); i += 4) {
            const bool empty = empty_one_in && random_int(1, empty_one_in) == 1;
            values[i] = empty ? -1 : random_int(2000, 4000);
            values[i + 1] = empty ? -1 : random_int(2000, 4000);
            values[i + 2] = empty ? 0 : random_int(-3000, 3000);
            values[i + 3] = empty ? 0 : random_int(-3000, 3000);
            if (largest) {
                values[i] = values[i + 1] = values[i + 2] = 32767;
                values[i + 3] = -32767;
            }
        }
        feed_values(frame_number, values);
    }

    void feed_values(int64_t frame_number, const std::vector<int16_t>& values) {
        frames[frame_number] = values;
        const int id = in_id++ % in.num_frames;
        uint8_t* frame = in.wait_for_empty_frame("test", id);
        BOOST_REQUIRE(frame != nullptr);
        std::copy(values.begin(), values.end(), (int16_t*)frame);
        in.allocate_new_metadata_object(id);
        auto meta = get_chord_metadata(&in, id);
        meta->set_fpga_seq_num(frame_number * frame_length + seq_offset);
        meta->set_time_downsampling_fpga(in_downsampling);
        meta->set_coarse_freq(freq_ids);
        in.mark_frame_full("test", id);
    }

    // Wait until the stage has taken every frame fed, so that an update applies after them
    void wait_taken() {
        for (int id = 0; id < in.num_frames; ++id)
            while (!in.is_frame_empty(id))
                usleep(1000);
    }

    // The sum and the number of input bins of an output value, from the frames fed
    void expected(int b, int64_t k, int64_t output_frame, int t_out, int f, int64_t sum[4],
                  int& count) const {
        count = 0;
        std::fill(sum, sum + 4, 0);
        for (int64_t bin = t_out * k; bin < (t_out + 1) * k; ++bin) {
            const auto it = frames.find(output_frame * k + bin / num_times);
            if (it == frames.end())
                continue;
            const int16_t* v =
                it->second.data() + (((bin % num_times) * num_beams + b) * num_freq + f) * 4;
            if (v[0] == -1 && v[1] == -1)
                continue;
            for (int p = 0; p < 4; ++p)
                sum[p] += v[p];
            ++count;
        }
    }

    const int32_t* wait_for_output(int b, int64_t k, int64_t output_frame) {
        timespec timeout;
        clock_gettime(CLOCK_REALTIME, &timeout);
        timeout.tv_sec += 5;
        const int id = out_id % out.num_frames;
        BOOST_REQUIRE_EQUAL(out.wait_for_full_frame_timeout("test", id, timeout), 0);
        const int32_t* v = (const int32_t*)out.wait_for_full_frame("test", id);
        const auto meta = get_chord_metadata(&out, id);
        BOOST_CHECK_EQUAL(meta->get_beam_id(), b);
        BOOST_CHECK_EQUAL(meta->get_fpga_seq_num(), output_frame * k * frame_length + seq_offset);
        BOOST_CHECK_EQUAL(meta->get_time_downsampling_fpga(), k * in_downsampling);
        BOOST_CHECK(meta->get_coarse_freq() == freq_ids);
        const auto desc = out.get_frame_desc<kotekan::GenericNDArray>();
        BOOST_REQUIRE(desc);
        BOOST_CHECK_EQUAL(desc->get_quantity_name().get_string(), "bb_beam_power");
        BOOST_CHECK_EQUAL(desc->get_rank(), 3);
        return v;
    }

    // Check the samples in [begin, end) but `empty`, and require the empty marker elsewhere.
    // Return the largest error over the noise.
    double check(int b, int64_t k, int64_t output_frame, double truncation = 0, int begin = 0,
                 int end = num_times, int empty = -1) {
        const int32_t* v = wait_for_output(b, k, output_frame);
        double max_error = 0;
        for (int t = 0; t < num_times; ++t)
            for (int f = 0; f < num_freq; ++f) {
                int64_t sum[4];
                int count = 0;
                if (begin <= t && t < end && t != empty)
                    expected(b, k, output_frame, t, f, sum, count);
                double exact[4] = {-1, -1, 0, 0};
                for (int p = 0; p < 4 && count; ++p)
                    exact[p] = std::llround(double(sum[p]) * k / count);
                const double num_samples = double(std::max(count, 1)) * in_downsampling;
                const double cross = std::sqrt(exact[0] * exact[1] / (2 * num_samples));
                const double noise[4] = {exact[0] / std::sqrt(num_samples),
                                         exact[1] / std::sqrt(num_samples), cross, cross};
                for (int p = 0; p < 4; ++p) {
                    const double error = std::abs(v[(t * num_freq + f) * 4 + p] - exact[p]);
                    if (truncation == 0 || count == 0 || noise[p] == 0)
                        BOOST_CHECK_EQUAL(error, 0);
                    else
                        max_error = std::max(max_error, error / noise[p]);
                }
            }
        out.mark_frame_empty("test", out_id++ % out.num_frames);
        return max_error;
    }

    // True if no output frame comes within 0.2 s
    bool no_output() {
        timespec timeout;
        clock_gettime(CLOCK_REALTIME, &timeout);
        timeout.tv_nsec += 200000000;
        timeout.tv_sec += timeout.tv_nsec / 1000000000;
        timeout.tv_nsec %= 1000000000;
        return out.wait_for_full_frame_timeout("test", out_id % out.num_frames, timeout) != 0;
    }
};

// Stops the stage's thread before the stage is destroyed
struct shutdown_buffers {
    Harness& h;
    ~shutdown_buffers() {
        h.in.send_shutdown_signal();
        h.out.send_shutdown_signal();
    }
};

BOOST_AUTO_TEST_CASE(test_sum) {
    // Beam 0 at the input's cadence, beam 1 sums 2 bins, beam 2 is not written
    Harness h(beam_outputs({beam(true, 1), beam(true, 2), beam(false, 1)}));
    sumBBBeamPower stage(h.config, "/sum", h.bc);
    stage.start();
    shutdown_buffers shutdown{h};

    h.feed(10);
    h.check(0, 1, 10);
    h.feed(11, 4);
    h.check(0, 1, 11);
    h.check(1, 2, 5);
    BOOST_CHECK(h.no_output());

    // Input frame 13 is missing: beam 1's frame of 12 and 13 comes when 14 does
    h.feed(12);
    h.check(0, 1, 12);
    BOOST_CHECK(h.no_output());
    h.feed(14);
    h.check(0, 1, 14);
    h.check(1, 2, 6);
    h.feed(15);
    h.check(0, 1, 15);
    h.check(1, 2, 7);

    // Beam 2 goes on with 3 bins per sample and beam 0 off. Beam 1 gets a truncation.
    h.wait_taken();
    json update = beam_outputs({beam(false, 1), beam(true, 2, 0.5), beam(true, 3)});
    BOOST_REQUIRE(stage.update_beam_outputs(update));
    h.feed(16);
    h.feed(17);
    const double max_error = h.check(1, 2, 8, 0.5);
    BOOST_CHECK_LE(max_error, 0.5);
    // The truncation changed the values
    BOOST_CHECK_GT(max_error, 0.1);
    // Beam 2 starts at bin 66, two bins into input frame 16.
    h.check(2, 3, 5, 0, 2);

    // A change of the output ends the frame in the making
    h.feed(18);
    h.wait_taken();
    update = beam_outputs({beam(false, 1), beam(false, 2), beam(true, 3)});
    BOOST_REQUIRE(stage.update_beam_outputs(update));
    h.feed(19);
    h.check(1, 2, 9, 0.5, 0, 2);
    BOOST_CHECK(h.no_output());

    json wrong_count = beam_outputs({beam(true, 1)});
    BOOST_CHECK(!stage.update_beam_outputs(wrong_count));
    json zero = beam_outputs({beam(true, 0), beam(true, 1), beam(true, 1)});
    BOOST_CHECK(!stage.update_beam_outputs(zero));
    for (const auto& value : json::array({1.5, 2.0, true, "2"})) {
        json invalid = update;
        invalid["beam_outputs"][2]["num_times_per_output"] = value;
        BOOST_CHECK(!stage.update_beam_outputs(invalid));
    }
    json too_long = beam_outputs({beam(true, 32769, 0.5), beam(true, 1), beam(true, 1)});
    BOOST_CHECK(!stage.update_beam_outputs(too_long));
    json negative = beam_outputs({beam(true, 1, -1), beam(true, 1), beam(true, 1)});
    BOOST_CHECK(!stage.update_beam_outputs(negative));
    json missing = beam_outputs({{{"write", true}}, beam(true, 1), beam(true, 1)});
    BOOST_CHECK(!stage.update_beam_outputs(missing));
}

BOOST_AUTO_TEST_CASE(test_reject_fractional_cadence_at_startup) {
    json outputs = beam_outputs({beam(true, 1), beam(false, 1), beam(false, 1)});
    outputs["beam_outputs"][0]["num_times_per_output"] = 1.5;
    Harness h(outputs);
    BOOST_CHECK_THROW(sumBBBeamPower(h.config, "/sum", h.bc), FatalError);
}

BOOST_AUTO_TEST_CASE(test_change_inside_input_frame) {
    Harness h(beam_outputs({beam(true, 3), beam(true, 3), beam(false, 1)}));
    sumBBBeamPower stage(h.config, "/sum", h.bc);
    stage.start();
    shutdown_buffers shutdown{h};

    h.feed(0);
    h.wait_taken();
    json update = beam_outputs({beam(true, 2), beam(false, 1), beam(false, 1)});
    BOOST_REQUIRE(stage.update_beam_outputs(update));
    h.feed(1);
    // The update arrives at bin 4. Both beams finish [3, 6) before changing.
    h.check(0, 3, 0, 0, 0, 2);
    h.check(0, 2, 0, 0, 3);
    // Beam 1, switched off, sends its frame when the frame's input frames end.
    BOOST_CHECK(h.no_output());
    h.feed(2);
    h.check(1, 3, 0, 0, 0, 2);
    h.feed(3);
    h.check(0, 2, 1);
    BOOST_CHECK(h.no_output());
}

BOOST_AUTO_TEST_CASE(test_off_and_on_in_one_frame) {
    Harness h(beam_outputs({beam(true, 3), beam(true, 3), beam(false, 1)}));
    sumBBBeamPower stage(h.config, "/sum", h.bc);
    stage.start();
    shutdown_buffers shutdown{h};

    h.feed(0);
    h.wait_taken();
    json update = beam_outputs({beam(false, 1), beam(false, 1), beam(false, 1)});
    BOOST_REQUIRE(stage.update_beam_outputs(update));
    // Both beams go off at bin 6.
    h.feed(1);
    h.wait_taken();
    BOOST_CHECK(h.no_output());
    // Beam 0 comes back at bin 9 at the same cadence and continues its frame.
    // Beam 1 comes back at bin 8 at another cadence, which ends its frame.
    update = beam_outputs({beam(true, 3), beam(true, 2), beam(false, 1)});
    BOOST_REQUIRE(stage.update_beam_outputs(update));
    h.feed(2);
    h.check(0, 3, 0, 0, 0, num_times, 2);
    h.check(1, 3, 0, 0, 0, 2);
    BOOST_CHECK(h.no_output());
    h.feed(3);
    h.check(1, 2, 1);
    BOOST_CHECK(h.no_output());
}

BOOST_AUTO_TEST_CASE(test_change_across_gap) {
    Harness h(beam_outputs({beam(true, 6), beam(true, 6), beam(false, 1)}));
    sumBBBeamPower stage(h.config, "/sum", h.bc);
    stage.start();
    shutdown_buffers shutdown{h};

    h.feed(0);
    h.wait_taken();
    json update = beam_outputs({beam(true, 4), beam(true, 4), beam(false, 1)});
    BOOST_REQUIRE(stage.update_beam_outputs(update));
    h.feed(1);
    h.wait_taken();
    BOOST_CHECK(h.no_output());
    // Cancel the pending change for beam 1 before the boundary.
    update = beam_outputs({beam(true, 4), beam(true, 6), beam(false, 1)});
    BOOST_REQUIRE(stage.update_beam_outputs(update));
    h.feed(2);
    // The first common boundary is bin 12, in a missing frame.
    h.feed(4);
    h.check(0, 6, 0, 0, 0, 2);
    h.feed(5);
    h.check(1, 6, 0);
    h.feed(6);
    h.feed(7);
    h.check(0, 4, 1);
}

BOOST_AUTO_TEST_CASE(test_truncation_per_sample) {
    Harness h(beam_outputs({beam(true, 3), beam(false, 1), beam(false, 1)}));
    sumBBBeamPower stage(h.config, "/sum", h.bc);
    stage.start();
    shutdown_buffers shutdown{h};

    std::vector<int16_t> values(num_times * num_beams * num_freq * 4, 2049);
    h.feed_values(0, values);
    h.wait_taken();
    json update = beam_outputs({beam(true, 3, 1), beam(false, 1), beam(false, 1)});
    BOOST_REQUIRE(stage.update_beam_outputs(update));
    h.feed_values(1, values);
    h.feed_values(2, values);
    // The sample spanning bins [3, 6) keeps all its bits. Only [6, 12) is rounded.
    const int32_t* v = h.wait_for_output(0, 3, 0);
    for (int i = 0; i < num_times * num_freq * 4; ++i)
        BOOST_CHECK_EQUAL(v[i], i < 2 * num_freq * 4 ? 6147 : 6144);
    h.out.mark_frame_empty("test", h.out_id++ % h.out.num_frames);
    BOOST_CHECK(h.no_output());
}

BOOST_AUTO_TEST_CASE(test_empty_and_zero_bins) {
    Harness h(beam_outputs({beam(true, 2), beam(false, 1), beam(false, 1)}));
    sumBBBeamPower stage(h.config, "/sum", h.bc);
    stage.start();
    shutdown_buffers shutdown{h};

    // The first frequency sums a valid zero and 1. The second scales 1 up to 2.
    // Both bins of the third frequency are empty.
    std::vector<int16_t> values = {0, 0, 0, 0, -1, -1, 0, 0, -1, -1, 0, 0};
    values.resize(num_beams * num_freq * 4);
    values.insert(values.end(), {1, 1, -1, 0, 1, 1, -1, 0, -1, -1, 0, 0});
    values.resize(num_times * num_beams * num_freq * 4);
    h.feed_values(0, values);
    h.feed_values(1, values);
    h.check(0, 2, 0);
}

BOOST_AUTO_TEST_CASE(test_longest_sum) {
    const int64_t k = 32768;
    Harness h(beam_outputs({beam(true, k), beam(true, k, 0.5), beam(false, 1)}));
    sumBBBeamPower stage(h.config, "/sum", h.bc);
    stage.start();
    shutdown_buffers shutdown{h};

    // Scale one frame of maximum values to a full output sample, with and without rounding.
    h.feed(k);
    h.feed(k + k / num_times, 0, true);
    BOOST_CHECK(h.no_output());
    h.feed(2 * k - 1);
    h.check(0, k, 1);
    BOOST_CHECK_LE(h.check(1, k, 1, 0.5), 0.5);
}

BOOST_AUTO_TEST_CASE(test_reject_long_sum_at_startup) {
    Harness h(beam_outputs({beam(true, 65536, 0.5), beam(false, 1), beam(false, 1)}));
    BOOST_CHECK_THROW(sumBBBeamPower(h.config, "/sum", h.bc), FatalError);
}

BOOST_AUTO_TEST_CASE(test_invalid_inputs) {
    for (int fault = 0; fault < 5; ++fault) {
        Harness h(beam_outputs({beam(true, 2), beam(false, 1), beam(false, 1)}));
        sumBBBeamPower stage(h.config, "/sum", h.bc);
        h.feed(0);
        h.feed(1);
        auto meta = get_chord_metadata(&h.in, 1);
        switch (fault) {
            case 0:
                get_chord_metadata(&h.in, 0)->set_coarse_freq({1600, 2048});
                break;
            case 1:
                meta->set_coarse_freq({1600, 2049, 2048});
                break;
            case 2:
                meta->set_time_downsampling_fpga(2 * in_downsampling);
                break;
            case 3:
                meta->set_fpga_seq_num(seq_offset + frame_length + 1);
                break;
            case 4:
                meta->set_fpga_seq_num(seq_offset);
                break;
        }
        // Stop at the first output if the stage accepts the bad input.
        h.feed(2);
        h.out.send_shutdown_signal();
        BOOST_CHECK_THROW(stage.main_thread(), FatalError);
    }
}

BOOST_AUTO_TEST_CASE(test_updatable_config) {
    Harness h(beam_outputs({beam(true, 1), beam(false, 1), beam(false, 1)}), true);
    kotekan::configUpdater::instance().apply_config(h.config);
    sumBBBeamPower stage(h.config, "/sum", h.bc);
    stage.start();
    shutdown_buffers shutdown{h};

    // The outputs of the config
    h.feed(10);
    h.check(0, 1, 10);
    BOOST_CHECK(h.no_output());

    // A POST changes them, and the config keeps it
    h.wait_taken();
    const json update = beam_outputs({beam(false, 1), beam(true, 1), beam(false, 1)});
    kotekan::restServer::instance().start("127.0.0.1", 0);
    const auto reply = restClient::instance().make_request_blocking(
        "/updatable_config/bb_beam_outputs", update, "127.0.0.1",
        kotekan::restServer::instance().port());
    BOOST_REQUIRE_MESSAGE(reply.first, reply.second);
    BOOST_CHECK(h.config.get<json>("/updatable_config/bb_beam_outputs", "beam_outputs")
                == update["beam_outputs"]);
    h.feed(11);
    h.check(1, 1, 11);
    BOOST_CHECK(h.no_output());
}
