#define BOOST_TEST_MODULE "test_gnss_mirror_lanes"

// GnssMirrorLanes on a GPU half's shared tiles and control arrays: a satellite's mirror row frames
// (as cudaGnssMirrorInject and the correlator would leave them) and its line of sight on the
// board from an L1 C/A lane, in; its lane on the row's channels, out.

#include "Config.hpp"           // for Config
#include "GnssMirrorLanes.hpp"  // for GnssMirrorLanes
#include "buffer.hpp"           // for Buffer
#include "bufferContainer.hpp"  // for bufferContainer
#include "chordMetadata.hpp"    // for chordMetadata, get_chord_metadata
#include "gnssGpuChain.hpp"     // for ctl_bytes, FrameHdr
#include "gnssGpuRows.hpp"      // for row_tag
#include "gnssMirrorPack.hpp"   // for plan_frame, write_ctl, pack_at
#include "gnssMirrorRecord.hpp" // for mirr_quantize
#include "gnssProjSubspace.hpp" // for ProjBoard, ProjEntry
#include "gnssRecordChain.hpp"  // for steady_now_s

#include "json.hpp" // for json

#include <boost/test/included/unit_test.hpp>
#include <chrono>  // for seconds, steady_clock
#include <complex> // for complex, polar, conj, norm
#include <memory>  // for unique_ptr
#include <random>  // for mt19937
#include <thread>  // for sleep_for
#include <vector>  // for vector

using json = nlohmann::json;
using cd = std::complex<double>;
using cf = std::complex<float>;
using namespace gnss::mirror;

namespace {

constexpr int64_t FRAME0_UNIX_NS = 1796334003000003890LL;
constexpr int N_REC = 4, HPR = 512, N_CHAN = 3, N_EL = 32, LANES = 64, PRN = 7;
constexpr int N_HOPS = N_REC * HPR;
constexpr int N_TILE = (LANES / 16) * (N_EL / 16);

cd unpack(uint8_t b) {
    return {(double)((b >> 4) - 8), (double)((b & 15) - 8)};
}

/// Feeds GnssMirrorLanes a satellite's mirror row frames and checks its lane on the row's channels.
/// With @p band the row names its band, and the frames' coarse_freq carries its channels.
void mirror_row(bool band) {
    const Grid g = Grid::from_unix(FRAME0_UNIX_NS, 18, 14820);
    const json row = {
        {"name", "gnss0_gps_l2py"}, {"chain", "gps_l2py"},
        {"chain_id", 21},           {"row", 0},
        {"channels", {10, 11, 12}}, {"lane_base", 0},
        {"lanes", LANES},           {"fg_offset", 0},
        {"ctl_offset", 0},          {"ctl_bytes", gnss_gpu::ctl_bytes(MIRROR_N_PRN, N_CHAN)},
        {"n_prn", MIRROR_N_PRN}};
    std::mt19937 rng(11);
    std::normal_distribution<double> n01(0.0, 1.0);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<double> pos;
    for (int e = 0; e < N_EL; ++e)
        for (double v : {20.0 * n01(rng), 20.0 * n01(rng), 0.0})
            pos.push_back(v);
    json cfg = {{"log_level", "warn"},
                {"cpu_affinity", {0}},
                {"lanes",
                 {{"gnss_row", row},
                  {"fg_total", N_CHAN},
                  {"num_elements", N_EL},
                  {"num_live_elements", N_EL},
                  {"hops_per_record", HPR},
                  {"samples_per_data_set", N_HOPS},
                  {"fft_len", 16384},
                  {"frame0_unix_ns", FRAME0_UNIX_NS},
                  {"channel_ids", {6230, 6231, 6232}},
                  {"elem_positions_enu", pos},
                  {"elem_dir_tau_s", 0.01},
                  {"geo_every_s", 0.0},
                  {"tiles_buf", "tiles"},
                  {"ctl_buf", "ctl"}}}};
    if (band) {
        cfg["lanes"].erase("channel_ids");
        cfg["lanes"]["band_freq_ids"] = {6230, 6231, 6232, 6400};
        cfg["lanes"]["gnss_row"]["channels"] = {6230, 6231, 6232, 6400};
        cfg["lanes"]["gnss_row"]["max_chan"] = N_CHAN;
    }
    // The comb the frames carry: the row's three channels after another.
    const std::vector<int> coarse_freq = {6000, 6230, 6231, 6232};
    gnss::ProjBoard::instance().retire("/gnss0", "/gnss0_gps_l2py_n2assemble/lane/7");
    kotekan::Config config;
    config.update_config(cfg);
    kotekan::bufferContainer bc;
    auto pool = metadataPool::create(4, sizeof(chordMetadata), "tiles_pool", "chordMetadata");
    Buffer tiles_buf(2, (size_t)N_REC * N_CHAN * N_TILE * 512 * 4, band ? pool : nullptr, "tiles",
                     "standard", 0, false, false, std::vector<int>{}, false);
    Buffer ctl_buf(2, gnss_gpu::ctl_bytes(MIRROR_N_PRN, N_CHAN), nullptr, "ctl", "standard", 0,
                   false, false, std::vector<int>{}, false);
    bc.add_buffer("tiles", &tiles_buf);
    bc.add_buffer("ctl", &ctl_buf);
    tiles_buf.register_producer("feeder");
    ctl_buf.register_producer("feeder");

    // The satellite's line of sight, as the L1 C/A chain's lane on gnss1 carries it.
    const int64_t hop_start = 30'000'000;
    gnss::ProjEntry geo;
    geo.owner = "/gnss1_gps_l1ca_n2assemble/lane/" + std::to_string(PRN);
    geo.src = 2;
    geo.t_pub = gnss::steady_now_s();
    geo.n = N_EL;
    geo.k = 1;
    geo.q.assign(N_EL, cf(1, 0));
    geo.t_utc = (double)(FRAME0_UNIX_NS + hop_start * HOP_NS) * 1e-9;
    const double el = 0.7, az = 1.1;
    geo.los[0] = std::cos(el) * std::sin(az);
    geo.los[1] = std::cos(el) * std::cos(az);
    geo.los[2] = std::sin(el);
    gnss::ProjBoard::instance().publish("/gnss1", 9999, geo);

    GnssMirrorLanes stage(config, "/lanes", bc);
    stage.start();

    // The satellite's element response per channel, and its signal through the mirror path.
    std::vector<cd> resp((size_t)N_CHAN * N_EL);
    for (auto& a : resp)
        a = std::polar(1.0, 6.283185307179586 * u01(rng));
    const double hz = 1234.5;
    const int n_frames = 12;
    for (int f = 0; f < n_frames; ++f) {
        const int64_t hop0 = hop_start + (int64_t)f * N_HOPS;
        std::vector<uint8_t> codes((size_t)N_CHAN * N_HOPS);
        std::vector<cd> x((size_t)N_CHAN * N_EL * N_HOPS);
        for (int c = 0; c < N_CHAN; ++c) {
            std::vector<cf> mirr(N_HOPS);
            for (int k = 0; k < N_HOPS; ++k) {
                const cd s(n01(rng), n01(rng));
                const double rot = hz * (double)((hop0 - hop_start) + k) * 5.12e-6;
                mirr[k] = cf(s * std::polar(1.0, -6.283185307179586 * rot));
                for (int e = 0; e < N_EL; ++e)
                    x[((size_t)c * N_EL + e) * N_HOPS + k] =
                        0.5 * resp[(size_t)c * N_EL + e] * s + cd(n01(rng), n01(rng));
            }
            std::vector<uint8_t> b((N_HOPS + 1) / 2);
            gnss::mirr_quantize(mirr.data(), N_HOPS, b.data());
            for (int k = 0; k < N_HOPS; ++k)
                codes[(size_t)c * N_HOPS + k] = (uint8_t)((b[k / 2] >> (4 * (k % 2))) & 15);
        }
        Model m;
        m.prn = PRN;
        const int64_t t = g.gpst_of_hop(hop_start);
        m.gpst_s = t / 2'000'000'000 * 2;
        m.sample0 = (t - m.gpst_s * 1'000'000'000) / HOP_NS;
        m.offset_ns = (int32_t)((t - m.gpst_s * 1'000'000'000) % HOP_NS);
        m.hz = hz;
        const auto p = plan_frame(codes.data(), N_CHAN, N_REC, HPR, {m}, g, hop0, 1.0);

        uint8_t* ctl = ctl_buf.wait_for_empty_frame("feeder", f % 2);
        write_ctl(p, hop0, 16384, 0.0, gnss_gpu::row_tag(21, 0, 0), ctl);
        auto* tiles = (int32_t*)tiles_buf.wait_for_empty_frame("feeder", f % 2);
        std::fill(tiles, tiles + (size_t)N_REC * N_CHAN * N_TILE * 512, 0);
        for (int r = 0; r < N_REC; ++r)
            for (int c = 0; c < N_CHAN; ++c)
                for (int lane : {2 * (PRN - 1), 2 * (PRN - 1) + 1})
                    for (int e = 0; e < N_EL; ++e) {
                        cd v(0, 0);
                        for (int k = r * HPR; k < (r + 1) * HPR; ++k) {
                            const cd xe = x[((size_t)c * N_EL + e) * N_HOPS + k];
                            const cd d(std::max(-7.0, std::min(7.0, std::round(2 * xe.real()))),
                                       std::max(-7.0, std::min(7.0, std::round(-2 * xe.imag()))));
                            v += unpack(pack_at(p, codes.data(), k, c, lane)) * std::conj(d);
                        }
                        int32_t* tv =
                            tiles
                            + (((size_t)r * N_CHAN + c) * N_TILE + (lane / 16) * 2 + e / 16) * 512
                            + 32 * (lane % 16) + 2 * (e % 16);
                        tv[0] = (int32_t)std::lround(v.real());
                        tv[1] = (int32_t)std::lround(v.imag());
                    }
        if (band) {
            tiles_buf.allocate_new_metadata_object(f % 2);
            get_chord_metadata(&tiles_buf, f % 2)->set_coarse_freq(coarse_freq);
        }
        ctl_buf.mark_frame_full("feeder", f % 2);
        tiles_buf.mark_frame_full("feeder", f % 2);
    }

    // Its lane, in the row's board group on each channel: the element response, raw frame.
    int found = 0;
    const auto t0 = std::chrono::steady_clock::now();
    while (found < N_CHAN && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(10)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        found = 0;
        for (const auto& kv : gnss::ProjBoard::instance().snapshot())
            found += std::get<0>(kv.first) == "/gnss0"
                     && kv.second.owner == "/gnss0_gps_l2py_n2assemble/lane/7";
    }
    stage.stop();
    tiles_buf.send_shutdown_signal();
    ctl_buf.send_shutdown_signal();
    stage.join();
    BOOST_REQUIRE_EQUAL(found, N_CHAN);
    for (const auto& kv : gnss::ProjBoard::instance().snapshot()) {
        const gnss::ProjEntry& e = kv.second;
        if (e.owner != "/gnss0_gps_l2py_n2assemble/lane/7")
            continue;
        const int c = std::get<1>(kv.first) - 6230;
        BOOST_REQUIRE(c >= 0 && c < N_CHAN);
        cd dot(0, 0);
        double nn = 0;
        for (int i = 0; i < N_EL; ++i) {
            dot += cd(e.q[(size_t)i]) * std::conj(resp[(size_t)c * N_EL + i]);
            nn += std::norm(e.q[(size_t)i]);
        }
        BOOST_CHECK_GT(std::norm(dot) / (nn * N_EL), 0.95);
        BOOST_CHECK_GT(e.coh, 0.5);
        BOOST_CHECK_EQUAL(e.src, 2);
        BOOST_CHECK_CLOSE(e.los[2], std::sin(el), 1e-6);
    }
}

} // namespace

BOOST_AUTO_TEST_CASE(lane_from_mirror_row) {
    mirror_row(false);
}

// The row plans its channels from the frames' comb.
BOOST_AUTO_TEST_CASE(lane_from_mirror_row_of_a_band) {
    mirror_row(true);
}
