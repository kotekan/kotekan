#define BOOST_TEST_MODULE "test_gnss_track_chain"

// A gnss::TrackChain given by its band (cudaGnssInject's rows given by their bands): its
// channels learned from the frames' coarse_freq. A comb without the band leaves the chain idle,
// with no despread, while its slot map still follows /set_prns; a comb carrying more than
// n_channels of the band is FATAL. A seed no satellite can have leaves its own slot dark and
// stops nothing. The cases that make a despread need a GPU and are skipped
// without one.

#include "Config.hpp"         // for Config
#include "Telescope.hpp"      // for Telescope
#include "gnssCombPlan.hpp"   // for plan_real_comb, ChainComb
#include "gnssGpuChain.hpp"   // for PrnCtl
#include "gnssGpuRows.hpp"    // for gpu_row, plan_row
#include "gnssTrackChain.hpp" // for TrackChain
#include "kotekanLogging.hpp" // for FatalError
#include "restClient.hpp"     // for restClient
#include "restServer.hpp"     // for restServer

#include "json.hpp" // for json

#include <algorithm>
#include <boost/test/included/unit_test.hpp>
#include <csignal>
#include <cuda_runtime_api.h>
#include <functional>
#include <mutex>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

using json = nlohmann::json;

namespace {

/// Runs @p fn in a forked child. Returns "" if it threw no FatalError, else the FatalError's
/// message; "<exception>" for any other exception.
std::string fatal_of(const std::function<void()>& fn) {
    int fd[2];
    BOOST_REQUIRE(pipe(fd) == 0);
    const pid_t pid = fork();
    BOOST_REQUIRE(pid >= 0);
    if (pid == 0) {
        close(fd[0]);
        std::signal(SIGTERM, SIG_IGN); // FATAL_ERROR raises it before it throws
        std::string msg;
        try {
            fn();
        } catch (const FatalError& e) {
            msg = e.what();
        } catch (const std::exception& e) {
            msg = "<exception>";
        }
        if (write(fd[1], msg.data(), msg.size()) != (ssize_t)msg.size())
            _exit(2);
        _exit(0);
    }
    close(fd[1]);
    std::string msg;
    char buf[512];
    ssize_t n;
    while ((n = read(fd[0], buf, sizeof(buf))) > 0)
        msg.append(buf, (size_t)n);
    close(fd[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    BOOST_REQUIRE(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    return msg;
}

/// The chain at /chain: @p signal on the band @p channel_ids, at most @p max_chan of it on a
/// comb.
kotekan::Config chain_config(const std::string& signal, double f_offset_hz,
                             const std::vector<int>& prns, const std::vector<int>& channel_ids,
                             int max_chan, bool psi_synth) {
    const json chain = {{"prns", prns},
                        {"signal", signal},
                        {"n_channels", max_chan},
                        {"channel_ids", channel_ids},
                        {"n_elements", 1},
                        {"samples_per_data_set", 8192},
                        {"hops_per_record", 2048},
                        {"fft_length", 16384},
                        {"sample_rate", 3.2e9},
                        {"f_offset_hz", f_offset_hz},
                        {"dll_spacing", 0.5},
                        {"psi_synth", psi_synth},
                        {"seed_endpoint", "/chain/set_seeds"},
                        {"set_trim_endpoint", "/chain/set_trim"},
                        {"get_prns_endpoint", "/chain/get_prns"},
                        {"set_prns_endpoint", "/chain/set_prns"}};
    kotekan::Config config;
    config.update_config(json{{"log_level", "warn"},
                              {"telescope", {{"num_polarizations", 2}, {"num_dishes", 2}}},
                              {"chain", chain}});
    Telescope::instance(config);
    return config;
}

std::vector<int> range(int first, int last) {
    std::vector<int> v;
    for (int f = first; f <= last; ++f)
        v.push_back(f);
    return v;
}

/// GPS L1 C/A's band: none of it on combs 8 to 12.
const std::vector<int> L1CA_BAND = range(8061, 8071);

bool have_gpu() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

} // namespace

BOOST_AUTO_TEST_CASE(band_chain_waits_for_its_comb) {
    kotekan::Config config = chain_config("GPS_L1CA", 1575.42e6, {1, 2, 3}, L1CA_BAND, 1, true);
    gnss::TrackChain chain(config, "/chain", true);
    BOOST_CHECK_EQUAL(chain.n_chan, 1);
    BOOST_CHECK(chain.despread == nullptr);
    BOOST_CHECK(chain.covering.empty());
}

BOOST_AUTO_TEST_CASE(band_chain_idle_off_its_comb) {
    kotekan::Config config = chain_config("GPS_L1CA", 1575.42e6, {1, 2, 3}, L1CA_BAND, 1, true);
    gnss::TrackChain chain(config, "/chain", true);
    // Comb 9: 8057 and 8073 straddle the band.
    const gnss::ChainComb c = chain.plan_comb({8041, 8057, 8073});
    BOOST_CHECK(c.empty());
    BOOST_CHECK_EQUAL(c.max_chan, 1);
    BOOST_CHECK_EQUAL(chain.n_chan, 0);
    BOOST_CHECK(chain.covering.empty());
    BOOST_CHECK(chain.despread == nullptr);

    // The slot map still follows /set_prns, with no code table to upload.
    chain.stage_prns({4, 2, 3}, -1);
    chain.begin_frame(0, nullptr);
    BOOST_CHECK_EQUAL(chain.prns[0], 4);
    BOOST_CHECK(chain.get_prns().at("pending") == false);
    BOOST_CHECK_EQUAL(chain.get_prns().at("last_hop").get<int64_t>(), 0);
}

// A seed posted with at_hop waits for the first frame at or after it, so every instance
// switches on the same frame. One without at_hop is live at once, as is one whose deadline
// cannot be on this node's hop axis.
BOOST_AUTO_TEST_CASE(scheduled_seed_goes_live_on_its_frame) {
    kotekan::Config config = chain_config("GPS_L1CA", 1575.42e6, {1, 2, 3}, L1CA_BAND, 1, true);
    gnss::TrackChain chain(config, "/chain", true);
    const long long F = chain.n_hops_frame;
    std::vector<int> expired;
    const auto stage = [&chain](int slot, double doppler_hz, long long at_hop) {
        gnss::TrackChain::Seed sd;
        sd.have = true;
        sd.doppler_hz = doppler_hz;
        sd.at_hop = at_hop;
        std::lock_guard<std::mutex> lk(chain.prn_mtx);
        chain.stage_seed(slot, sd);
    };
    const auto late = [&chain] { return chain.get_prns().at("seeds_late").get<int>(); };

    // No frame seen yet, so no deadline clock: live at once.
    stage(0, 1.0, 10 * F);
    BOOST_CHECK_EQUAL(chain.snapshot_seeds(0, expired)[0].doppler_hz, 1.0);

    chain.note_frame_hop(10 * F);
    stage(0, 2.0, 12 * F);
    stage(1, 5.0, -1);
    BOOST_CHECK_EQUAL(chain.get_prns().at("seeds_staged").get<int>(), 1);
    std::vector<gnss::TrackChain::Seed> s = chain.snapshot_seeds(11 * F, expired);
    BOOST_CHECK_EQUAL(s[0].doppler_hz, 1.0);
    BOOST_CHECK_EQUAL(s[1].doppler_hz, 5.0);
    BOOST_CHECK_EQUAL(chain.snapshot_seeds(12 * F, expired)[0].doppler_hz, 2.0);
    BOOST_CHECK_EQUAL(chain.get_prns().at("seeds_staged").get<int>(), 0);

    // A deadline inside a frame is met by the next one; a seed that arrives after the frame
    // it was due on is late.
    chain.note_frame_hop(12 * F);
    stage(0, 3.0, 12 * F + 100);
    BOOST_CHECK_EQUAL(chain.snapshot_seeds(13 * F, expired)[0].doppler_hz, 3.0);
    BOOST_CHECK_EQUAL(late(), 0);
    chain.note_frame_hop(13 * F);
    stage(0, 4.0, 13 * F);
    BOOST_CHECK_EQUAL(chain.snapshot_seeds(14 * F, expired)[0].doppler_hz, 4.0);
    BOOST_CHECK_EQUAL(late(), 1);

    // A post without at_hop also drops the staged seed.
    chain.note_frame_hop(14 * F);
    stage(0, 6.0, 20 * F);
    stage(0, 7.0, -1);
    BOOST_CHECK_EQUAL(chain.snapshot_seeds(20 * F, expired)[0].doppler_hz, 7.0);

    // Further ahead than a seed lives: another hop axis.
    chain.note_frame_hop(20 * F);
    const double hops_per_s = chain.sample_rate / chain.fft_len;
    stage(0, 8.0, 20 * F + (long long)(2.0 * gnss::TrackChain::seed_ttl_s * hops_per_s));
    BOOST_CHECK_EQUAL(chain.snapshot_seeds(21 * F, expired)[0].doppler_hz, 8.0);
    BOOST_CHECK_EQUAL(late(), 1);
    BOOST_CHECK(expired.empty());
}

// A post that arrives while an earlier seed still waits does not take that seed's turn: each
// goes live on its own frame. So an instance whose frames run later than the time between two
// posts still gets every seed, on the frames the others switch on.
BOOST_AUTO_TEST_CASE(scheduled_seeds_wait_in_order) {
    kotekan::Config config = chain_config("GPS_L1CA", 1575.42e6, {1, 2, 3}, L1CA_BAND, 1, true);
    gnss::TrackChain chain(config, "/chain", true);
    const long long F = chain.n_hops_frame;
    std::vector<int> expired;
    const auto stage = [&chain](int slot, double doppler_hz, long long at_hop) {
        gnss::TrackChain::Seed sd;
        sd.have = true;
        sd.doppler_hz = doppler_hz;
        sd.at_hop = at_hop;
        std::lock_guard<std::mutex> lk(chain.prn_mtx);
        chain.stage_seed(slot, sd);
    };
    const auto count = [&chain](const char* key) { return chain.get_prns().at(key).get<int>(); };
    const auto frame = [&](long long n) {
        chain.note_frame_hop(n * F);
        return chain.snapshot_seeds(n * F, expired)[0];
    };

    // A post every 10 frames, 5 frames ahead of the sender's clock, on an instance @p lag
    // frames behind it.
    long long base = 1000;
    for (const long long lag : {0LL, 8LL, 100LL}) {
        for (long long n = 0; n < 400; ++n) {
            if (n % 10 == 0)
                stage(0, (double)(base + n + 5), (base + n + 5) * F);
            const long long here = n - lag;
            const gnss::TrackChain::Seed sd = frame(base + here);
            if (here >= 5) // the newest seed due at this frame
                BOOST_REQUIRE_EQUAL(sd.doppler_hz, (double)(base + (here - 5) / 10 * 10 + 5));
        }
        stage(0, 0.0, -1);
        BOOST_CHECK_EQUAL(count("seeds_staged"), 0);
        base += 1000;
    }
    BOOST_CHECK_EQUAL(count("seeds_late"), 0);

    // A post for an earlier frame than waiting ones (the sender's hop axis moved back)
    // replaces them; one for the same frame replaces that one.
    frame(base);
    stage(0, 1.0, (base + 5) * F);
    stage(0, 2.0, (base + 8) * F);
    stage(0, 3.0, (base + 8) * F);
    BOOST_CHECK_EQUAL(count("seeds_staged"), 2);
    stage(0, 4.0, (base + 4) * F);
    BOOST_CHECK_EQUAL(count("seeds_staged"), 1);
    BOOST_CHECK_EQUAL(frame(base + 4).doppler_hz, 4.0);
    BOOST_CHECK_EQUAL(frame(base + 8).doppler_hz, 4.0);

    // A stalled instance under a fast sender: the queue is bounded, and the first in it keep
    // their turn.
    base += 1000;
    frame(base);
    const int n_max = (int)gnss::TrackChain::max_seeds_staged;
    for (int k = 0; k < 2 * n_max; ++k)
        stage(0, (double)k, (base + 1 + k) * F);
    BOOST_CHECK_EQUAL(count("seeds_staged"), n_max);
    BOOST_CHECK_EQUAL(frame(base + 1).doppler_hz, 0.0);
    BOOST_CHECK_EQUAL(frame(base + 2 * n_max).doppler_hz, (double)(2 * n_max - 1));

    // A swap empties the slot's queue with its seed.
    base += 1000;
    frame(base);
    stage(0, 1.0, (base + 2) * F);
    chain.stage_prns({4, 2, 3}, -1);
    chain.begin_frame((base + 1) * F, nullptr);
    BOOST_CHECK_EQUAL(count("seeds_staged"), 0);
    BOOST_CHECK(!frame(base + 2).have);
    BOOST_CHECK(expired.empty());
}

// The fields of a /set_seeds post that schedule it: at_hop absent or null is unscheduled, as in
// /set_prns, and a post with one of the wrong type is refused whole.
BOOST_AUTO_TEST_CASE(posted_at_hop) {
    kotekan::Config config = chain_config("GPS_L1CA", 1575.42e6, {1, 2, 3}, L1CA_BAND, 1, true);
    gnss::TrackChain chain(config, "/chain", true);
    const long long F = chain.n_hops_frame;
    kotekan::restServer& rest = kotekan::restServer::instance();
    rest.start("127.0.0.1", 0);
    rest.register_post_callback("/chain/set_seeds",
                                [&chain](kotekan::connectionInstance& conn, json& request) {
                                    chain.set_seeds_callback(conn, request);
                                });
    const auto post = [&rest](double doppler_hz, const json& at_hop) {
        json seed = {{"prn", 1}, {"doppler_hz", doppler_hz}, {"code_phase_chips", 0.0}};
        if (!at_hop.is_discarded())
            seed["at_hop"] = at_hop;
        return restClient::instance()
            .make_request_blocking("/chain/set_seeds", json::array({seed}), "127.0.0.1",
                                   rest.port())
            .first;
    };
    std::vector<int> expired;
    const auto live = [&](long long n) { return chain.snapshot_seeds(n * F, expired)[0]; };

    chain.note_frame_hop(10 * F);
    BOOST_CHECK(post(1.0, json(json::value_t::discarded)));
    BOOST_CHECK_EQUAL(live(11).doppler_hz, 1.0);
    BOOST_CHECK(post(2.0, 13 * F));
    BOOST_CHECK_EQUAL(live(12).doppler_hz, 1.0);
    BOOST_CHECK_EQUAL(live(13).doppler_hz, 2.0);
    BOOST_CHECK(post(3.0, nullptr));
    BOOST_CHECK_EQUAL(live(14).doppler_hz, 3.0);
    BOOST_CHECK(!post(4.0, "15"));
    BOOST_CHECK_EQUAL(live(15).doppler_hz, 3.0);
    rest.remove_json_callback("/chain/set_seeds");
}

BOOST_AUTO_TEST_CASE(band_chain_over_max_chan_is_fatal) {
    const std::string msg = fatal_of([] {
        kotekan::Config config = chain_config("GPS_L1CA", 1575.42e6, {1, 2, 3}, L1CA_BAND, 1, true);
        gnss::TrackChain chain(config, "/chain", true);
        chain.plan_comb({8061, 8062});
    });
    BOOST_CHECK_MESSAGE(msg.find("more than max_chan 1") != std::string::npos, msg);
}

BOOST_AUTO_TEST_CASE(old_config_needs_one_channel_id_per_channel) {
    const std::string msg = fatal_of([] {
        kotekan::Config config = chain_config("GPS_L1CA", 1575.42e6, {1, 2, 3}, L1CA_BAND, 1, true);
        gnss::TrackChain chain(config, "/chain");
    });
    BOOST_CHECK_MESSAGE(
        msg.find("channel_ids has 11 entries but n_channels is 1") != std::string::npos, msg);
}

// GLONASS L1OF names its band by second-zone ids; the frames carry frame channel
// fft_length - id, and gnss_rows lists those. The chain's channels are in the row's order.
BOOST_AUTO_TEST_CASE(glonass_l1of_band_in_the_rows_order) {
    const std::vector<int> band = range(8194, 8228);
    std::vector<int> frame_ids;
    for (int f : band)
        frame_ids.push_back(16384 - f);
    // Comb 14: frame channels 8158, 8174 and 8190 are second-zone ids 8226, 8210 and 8194.
    const std::vector<int> cf = {8142, 8158, 8174, 8190};
    gnss_gpu::GpuRow row = gnss_gpu::gpu_row(json{{"name", "gnss0_glo_l1of"},
                                                  {"chain", "glo_l1of"},
                                                  {"chain_id", 27},
                                                  {"row", 0},
                                                  {"channels", frame_ids},
                                                  {"max_chan", 3},
                                                  {"lane_base", 0},
                                                  {"lanes", 64},
                                                  {"fg_offset", 0},
                                                  {"ctl_offset", 0},
                                                  {"ctl_bytes", 0},
                                                  {"n_prn", 1}});
    gnss_gpu::plan_row(row, cf);
    BOOST_CHECK(row.channels == std::vector<int32_t>({1, 2, 3}));

    std::string err;
    const gnss::ChainComb ref = gnss::plan_real_comb(band, cf, err, 3, 16384);
    BOOST_REQUIRE(err.empty());
    BOOST_CHECK(ref.freq_ids == std::vector<int>({8226, 8210, 8194}));
    BOOST_CHECK(ref.local == std::vector<int>({1, 2, 3}));
    if (!have_gpu()) {
        BOOST_TEST_MESSAGE("no GPU: the despread of the planned chain is not made");
        return;
    }
    kotekan::Config config = chain_config("GLO_L1OF_MC", 1602e6, {1}, band, 3, false);
    gnss::TrackChain chain(config, "/chain", true);
    const gnss::ChainComb c = chain.plan_comb(cf);
    BOOST_CHECK(c.freq_ids == ref.freq_ids);
    BOOST_CHECK(c.local == ref.local);
    BOOST_CHECK_EQUAL(chain.n_chan, 3);
    BOOST_CHECK(chain.despread != nullptr);
}

// On 2026-12-23 one seed whose Doppler rate had run up 173 MHz threw on the GPU thread of all
// eight nodes and stopped them. It must cost its own slot only, on either table path.
BOOST_AUTO_TEST_CASE(impossible_seed_leaves_its_slot_dark) {
    if (!have_gpu()) {
        BOOST_TEST_MESSAGE("no GPU: no despread to seed");
        return;
    }
    for (const bool psi : {true, false}) {
        kotekan::Config config = chain_config("GPS_L1CA", 1575.42e6, {1, 2}, L1CA_BAND, 1, psi);
        gnss::TrackChain chain(config, "/chain", true);
        BOOST_REQUIRE(!chain.plan_comb({8048, 8064, 8080}).empty());
        BOOST_REQUIRE(chain.despread != nullptr);
        if (psi)
            chain.despread->set_psi_sync_build();

        const long long hop0 = (long long)(204914.0 * chain.sample_rate / chain.fft_len);
        std::vector<gnss::TrackChain::Seed> seeds(2);
        seeds[0].have = seeds[1].have = true;
        seeds[0].doppler_hz = seeds[1].doppler_hz = -157.0;
        seeds[0].ref_hop = hop0;
        seeds[1].ref_hop = 0;
        seeds[1].dop_rate = 845.25;
        const std::vector<double> trim(2, 0.0);
        std::vector<gnss_gpu::PrnCtl> pctl(2);
        int slot2spec[2] = {0, 0};
        const auto record = [&](int r) {
            std::fill(pctl.begin(), pctl.end(), gnss_gpu::PrnCtl{});
            int n_psi_dark = 0;
            return chain.record_specs(hop0 + (long long)r * chain.hops_per_record, seeds, trim, 0,
                                      pctl.data(), slot2spec, nullptr, n_psi_dark);
        };
        std::vector<GnssCudaDespread::Spec> specs;
        for (int r = 0; r < 4; ++r) // the first records wait for slot 0's Psi table
            BOOST_REQUIRE_NO_THROW(specs = record(r));
        BOOST_REQUIRE_EQUAL(specs.size(), 1u);
        BOOST_CHECK_EQUAL(specs[0].p, 0);
        BOOST_CHECK_EQUAL(slot2spec[0], 0);
        BOOST_CHECK_EQUAL(slot2spec[1], -1);
        BOOST_CHECK_EQUAL((int)pctl[0].run != 0, true);
        BOOST_CHECK_EQUAL((int)pctl[1].run, 0);

        if (psi) {
            // A build that fails, should one still be asked for: dark, not a throw.
            for (int k = 0; k < 4; ++k) {
                bool ready = true;
                BOOST_REQUIRE_NO_THROW(ready = chain.despread->psi_ready(1, 173.2e6, nullptr));
                BOOST_CHECK(!ready);
            }
        }
        // The slot takes the next plausible seed. The engine uploads one Psi table per pack and
        // this test packs nothing, so on that path a second chain, with this slot alone, is asked.
        seeds[1].dop_rate = 0.0;
        if (!psi) {
            BOOST_REQUIRE_NO_THROW(specs = record(4));
            BOOST_CHECK_EQUAL(specs.size(), 2u);
            continue;
        }
        gnss::TrackChain alone(config, "/chain", true);
        BOOST_REQUIRE(!alone.plan_comb({8048, 8064, 8080}).empty());
        alone.despread->set_psi_sync_build();
        seeds[0].have = false;
        const auto record_alone = [&](int r) {
            int n_psi_dark = 0;
            return alone.record_specs(hop0 + (long long)r * alone.hops_per_record, seeds, trim, 0,
                                      pctl.data(), slot2spec, nullptr, n_psi_dark);
        };
        bool ready = true;
        BOOST_REQUIRE_NO_THROW(ready = alone.despread->psi_ready(1, 173.2e6, nullptr));
        seeds[1].dop_rate = 845.25;
        BOOST_REQUIRE_NO_THROW(specs = record_alone(0));
        BOOST_CHECK(!ready && specs.empty());
        seeds[1].dop_rate = 0.0;
        for (int r = 1; r < 4; ++r) // one record sees the failed build, one queues the next
            BOOST_REQUIRE_NO_THROW(specs = record_alone(r));
        BOOST_REQUIRE_EQUAL(specs.size(), 1u);
        BOOST_CHECK_EQUAL(specs[0].p, 1);
    }
}
