#define BOOST_TEST_MODULE "test_basebandDumpBeamformer"

#include "BasebandMetadata.hpp"       // for BasebandMetadata
#include "Config.hpp"                 // for Config
#include "basebandDumpBeamformer.hpp" // for basebandDumpBeamformer
#include "buffer.hpp"                 // for Buffer
#include "bufferContainer.hpp"        // for bufferContainer
#include "chordMetadata.hpp"          // for get_chord_metadata
#include "kotekanLoggingFixture.hpp"  // for kotekan_logging_fixture
#include "metadataFactory.hpp"        // for metadataFactory

#include "json.hpp" // for json

#include <algorithm>                         // for clamp
#include <boost/test/included/unit_test.hpp> // for BOOST_CHECK_EQUAL, BOOST_REQUIRE
#include <cmath>                             // for floor
#include <complex>                           // for complex
#include <memory>                            // for static_pointer_cast
#include <random>                            // for mt19937
#include <stdint.h>                          // for int64_t, int8_t, uint8_t, int32_t
#include <string>                            // for string
#include <time.h>                            // for timespec, clock_gettime
#include <vector>                            // for vector

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::metadataFactory;
using json = nlohmann::json;

BOOST_GLOBAL_FIXTURE(kotekan_logging_fixture);

static const int num_dishes = 4;
static const int num_freq = 2;
static const int num_beams = 3;
static const std::vector<int> freq_ids = {1600, 2048};
// The beams the stage forms, out of order
static const std::vector<int> beams = {2, 0};
static const int64_t lifetime = 64;
static const int64_t frame_samples = 96;
// Not a multiple of the lifetime
static const int64_t seq0 = 1000;

static std::mt19937 rng(1);

static int random_int(int low, int high) {
    return std::uniform_int_distribution<int>(low, high)(rng);
}

// The phases [F][P][B][D][C] and scales [F][P][B] of each phase matrix fed
static std::vector<std::vector<int8_t>> all_A;
static std::vector<std::vector<int32_t>> all_S;

static void feed_phases(Buffer& A_buf, Buffer& S_buf, int index) {
    std::vector<int8_t> A(num_freq * 2 * num_beams * num_dishes * 2);
    std::vector<int32_t> S(num_freq * 2 * num_beams);
    for (auto& a : A)
        a = random_int(-128, 127);
    // Some scales are large enough to saturate the beams
    for (auto& s : S)
        s = random_int(0, 3) ? random_int(1 << 13, 1 << 18) : random_int(1 << 20, 1 << 23);
    all_A.push_back(A);
    all_S.push_back(S);

    const int id = index % A_buf.num_frames;
    uint8_t* A_frame = A_buf.wait_for_empty_frame("test", id);
    uint8_t* S_frame = S_buf.wait_for_empty_frame("test", id);
    BOOST_REQUIRE(A_frame != nullptr && S_frame != nullptr);
    std::copy(A.begin(), A.end(), (int8_t*)A_frame);
    std::copy(S.begin(), S.end(), (int32_t*)S_frame);
    for (Buffer* buf : {&A_buf, &S_buf}) {
        buf->allocate_new_metadata_object(id);
        auto meta = get_chord_metadata(buf, id);
        meta->set_fpga_seq_num(seq0 + index * lifetime);
        meta->set_coarse_freq(freq_ids);
        buf->mark_frame_full("test", id);
    }
}

// Feed a dump frame of `freq_idx` starting at `seq`, and return its samples [T][P][D]
static std::vector<uint8_t> feed_dump(Buffer& in, int id, int freq_idx, int64_t seq,
                                      int64_t valid_to) {
    std::vector<uint8_t> E(frame_samples * 2 * num_dishes, 0x88);
    for (int64_t i = 0; i < valid_to * 2 * num_dishes; ++i)
        E[i] = ((random_int(-8, 7) + 8) << 4) | (random_int(-8, 7) + 8);
    uint8_t* frame = in.wait_for_empty_frame("test", id);
    BOOST_REQUIRE(frame != nullptr);
    std::copy(E.begin(), E.end(), frame);
    in.allocate_new_metadata_object(id);
    auto meta = std::static_pointer_cast<BasebandMetadata>(in.get_metadata(id));
    meta->event_id = 7;
    meta->freq_id = freq_ids[freq_idx];
    meta->frame_fpga_seq = seq;
    meta->valid_to = valid_to;
    meta->num_elements = 2 * num_dishes;
    in.mark_frame_full("test", id);
    return E;
}

// Wait for the next output frame and compare it with the beams of `E`, worked out sample by
// sample with complex numbers
static void check_beams(Buffer& out, int id, const std::vector<uint8_t>& E, int freq_idx,
                        int64_t seq, int64_t valid_to) {
    timespec timeout;
    clock_gettime(CLOCK_REALTIME, &timeout);
    timeout.tv_sec += 5;
    BOOST_REQUIRE_EQUAL(out.wait_for_full_frame_timeout("test", id, timeout), 0);
    const int8_t* J = (const int8_t*)out.wait_for_full_frame("test", id);
    auto meta = std::static_pointer_cast<BasebandMetadata>(out.get_metadata(id));
    BOOST_CHECK_EQUAL(meta->event_id, 7);
    BOOST_CHECK_EQUAL(int(meta->freq_id), freq_ids[freq_idx]);
    BOOST_CHECK_EQUAL(meta->frame_fpga_seq, seq);
    BOOST_CHECK_EQUAL(meta->valid_to, valid_to);

    int num_wrong = 0, num_saturated = 0, num_nonzero = 0;
    for (int b = 0; b < int(beams.size()); ++b) {
        for (int p = 0; p < 2; ++p) {
            for (int64_t t = 0; t < frame_samples; ++t) {
                const int phase_index = (seq + t - seq0) / lifetime;
                const auto& A = all_A.at(phase_index);
                const int fpb = (freq_idx * 2 + p) * num_beams + beams[b];
                std::complex<double> sum = 0;
                for (int d = 0; d < num_dishes; ++d) {
                    const uint8_t e = E[(t * 2 + p) * num_dishes + d];
                    sum += std::complex<double>(A[(fpb * num_dishes + d) * 2],
                                                A[(fpb * num_dishes + d) * 2 + 1])
                           * std::complex<double>((e >> 4) - 8, (e & 0xf) - 8);
                }
                // These integers are exact in a double
                const double scale = all_S.at(phase_index)[fpb] / 16777216.;
                const double re = std::clamp(std::floor(sum.real() * scale + 0.5), -127., 127.);
                const double im = std::clamp(std::floor(sum.imag() * scale + 0.5), -127., 127.);
                const int8_t* j = J + ((b * 2 + p) * frame_samples + t) * 2;
                num_wrong += j[0] != re || j[1] != im;
                num_saturated += std::abs(re) == 127;
                num_nonzero += re != 0;
                if (t >= valid_to)
                    BOOST_CHECK(j[0] == 0 && j[1] == 0);
            }
        }
    }
    BOOST_CHECK_EQUAL(num_wrong, 0);
    // The comparison covers saturated and unsaturated samples
    BOOST_CHECK_GT(num_saturated, 0);
    BOOST_CHECK_GT(num_nonzero, 2 * num_saturated);
    out.mark_frame_empty("test", id);
}

struct shutdown_buffers {
    std::vector<Buffer*> buffers;
    ~shutdown_buffers() {
        for (Buffer* buf : buffers)
            buf->send_shutdown_signal();
    }
};

BOOST_AUTO_TEST_CASE(test_dump_beams) {
    json cfg;
    cfg["type"] = "config";
    cfg["log_level"] = "ERROR";
    cfg["cpu_affinity"] = std::vector<int>{0};
    cfg["chord_pool"] = {{"kotekan_metadata_pool", "chordMetadata"}, {"num_metadata_objects", 64}};
    cfg["baseband_pool"] = {{"kotekan_metadata_pool", "BasebandMetadata"},
                            {"num_metadata_objects", 64}};
    cfg["beamform"] = {{"kotekan_stage", "basebandDumpBeamformer"},
                       {"in_buf", "dump"},
                       {"bb_phase", "phase"},
                       {"bb_scale", "scale"},
                       {"out_buf", "beams"},
                       {"num_elements", 2 * num_dishes},
                       {"num_local_freq", num_freq},
                       {"bb_num_beams", num_beams},
                       {"bb_phase_lifetime_in_samples", lifetime},
                       {"num_phase_frames", 4},
                       {"beams", beams},
                       {"phase_wait_s", 2.0}};
    Config config;
    config.update_config(cfg);

    metadataFactory mfac(config);
    auto pools = mfac.build_pools();
    Buffer in(4, frame_samples * 2 * num_dishes, pools["baseband_pool"], "dump", "standard", 0,
              false, false, std::vector<int>{}, true);
    Buffer A_buf(2, num_freq * 2 * num_beams * num_dishes * 2, pools["chord_pool"], "phase",
                 "standard", 0, false, false, std::vector<int>{}, true);
    Buffer S_buf(2, num_freq * 2 * num_beams * 4, pools["chord_pool"], "scale", "standard", 0,
                 false, false, std::vector<int>{}, true);
    Buffer out(4, frame_samples * beams.size() * 4, pools["baseband_pool"], "beams", "standard", 0,
               false, false, std::vector<int>{}, true);
    in.register_producer("test");
    A_buf.register_producer("test");
    S_buf.register_producer("test");
    out.register_consumer("test");

    bufferContainer bc;
    bc.add_buffer("dump", &in);
    bc.add_buffer("phase", &A_buf);
    bc.add_buffer("scale", &S_buf);
    bc.add_buffer("beams", &out);
    basebandDumpBeamformer stage(config, "/beamform", bc);
    stage.start();
    shutdown_buffers shutdown{{&in, &A_buf, &S_buf, &out}};

    int num_phases = 0;
    while (num_phases < 3)
        feed_phases(A_buf, S_buf, num_phases++);

    // A frame over three phase matrices, with padding at its end
    const int64_t seq1 = seq0 + 40;
    auto E = feed_dump(in, 0, 1, seq1, 90);
    check_beams(out, 0, E, 1, seq1, 90);

    // A frame that ends past the newest phases waits for them
    const int64_t seq2 = seq0 + 3 * lifetime - 10;
    E = feed_dump(in, 1, 0, seq2, frame_samples);
    timespec timeout;
    clock_gettime(CLOCK_REALTIME, &timeout);
    timeout.tv_nsec += 200000000;
    timeout.tv_sec += timeout.tv_nsec / 1000000000;
    timeout.tv_nsec %= 1000000000;
    BOOST_CHECK_NE(out.wait_for_full_frame_timeout("test", 1, timeout), 0);
    while (num_phases < 5)
        feed_phases(A_buf, S_buf, num_phases++);
    check_beams(out, 1, E, 0, seq2, frame_samples);

    // The stage keeps four phase matrices: a frame from before them is dropped. The frame
    // after it comes out.
    feed_dump(in, 2, 0, seq0, frame_samples);
    const int64_t seq3 = seq0 + 2 * lifetime;
    E = feed_dump(in, 3, 0, seq3, frame_samples);
    check_beams(out, 2, E, 0, seq3, frame_samples);
}
