#define BOOST_TEST_MODULE "test_gnss_fleet_plan"
#include "gnssFleetPlan.hpp" // for PlanReport, LanePlan, fleet_plan::choose, pack, unpack

#include <boost/test/included/unit_test.hpp>
#include <cmath>   // for sqrt
#include <complex> // for complex, polar
#include <random>  // for mt19937, normal_distribution
#include <string>
#include <vector>
using cd = std::complex<double>;
using gnss::ElemSteer;
using gnss::LanePlan;
using gnss::PlanEntry;
using gnss::PlanLane;
using gnss::PlanReport;
namespace fp = gnss::fleet_plan;

namespace {
const int N = 32;
const double CH = 195312.5;

// An array, one satellite's line of sight and its instrument response: a lane measured on
// freq_id is conj(D(f, e)) m exp(i 2 pi f tau), tau a few ns per element.
struct Sky {
    ElemSteer geo;
    std::vector<cd> m;
    std::vector<double> tau;
    double e[3] = {0.3, -0.4, 0.0};
    std::mt19937 rng{7};
    Sky() {
        std::normal_distribution<double> g(0.0, 1.0);
        std::vector<double> pos((size_t)N * 3);
        for (double& x : pos)
            x = 30.0 * g(rng);
        geo = ElemSteer(pos, {}, 0, 1.0, 60.0);
        e[2] = std::sqrt(1.0 - e[0] * e[0] - e[1] * e[1]);
        for (int i = 0; i < N; ++i) {
            m.push_back(cd(g(rng), g(rng)));
            tau.push_back(2e-9 * g(rng));
        }
    }
    PlanEntry lane(const std::string& chain, int prn, int fid, double coh) {
        PlanEntry en;
        en.chain = chain;
        en.prn = prn;
        en.freq_id = fid;
        en.coh = coh;
        en.t_utc = 1000.0;
        for (int i = 0; i < 3; ++i)
            en.los[i] = e[i];
        std::vector<ElemSteer::cf> D((size_t)N);
        geo.shift(e, fid * CH, D.data());
        double norm = 0.0;
        std::vector<cd> q((size_t)N);
        for (int i = 0; i < N; ++i) {
            q[(size_t)i] = std::conj(cd(D[(size_t)i])) * m[(size_t)i]
                           * std::polar(1.0, 2.0 * M_PI * fid * CH * tau[(size_t)i]);
            norm += std::norm(q[(size_t)i]);
        }
        for (const cd& x : q)
            en.q.emplace_back(x / std::sqrt(norm));
        return en;
    }
    // A lane that points nowhere: what a channel with no signal of its own publishes.
    PlanEntry junk(const std::string& chain, int prn, int fid, double coh) {
        PlanEntry en = lane(chain, prn, fid, coh);
        std::normal_distribution<double> g(0.0, 1.0);
        for (auto& x : en.q)
            x = std::complex<float>((float)g(rng), (float)g(rng)) / (float)std::sqrt(2.0 * N);
        return en;
    }
};

PlanReport report(const std::string& node, int gpu, double t) {
    PlanReport r;
    r.node = node;
    r.gpu = gpu;
    r.n_elem = N;
    r.seq = 8192 * 1000;
    r.t_utc = t;
    return r;
}

const PlanLane* find(const LanePlan& pl, int prn, int fid) {
    for (const PlanLane& l : pl.lanes)
        if (l.prn == prn && l.freq_id == fid)
            return &l;
    return nullptr;
}

// Three GPUs measure PRN 10 across the E5b lobe. cx43 GPU 0's lowest own channel, 6129, holds
// a lane that points nowhere.
struct Fleet {
    Sky sky;
    std::vector<PlanReport> reports;
    Fleet() {
        PlanReport a = report("cx43", 0, 1000.0), b = report("cx43", 1, 1000.0),
                   c = report("cx44", 0, 1000.0);
        a.entries = {sky.junk("gal_e5b", 10, 6129, 0.2), sky.lane("gal_e5b", 10, 6145, 0.9),
                     sky.lane("gal_e5b", 10, 6161, 0.9)};
        b.entries = {sky.lane("gal_e5b", 10, 6142, 0.6), sky.lane("gal_e5b", 10, 6158, 0.9)};
        c.entries = {sky.lane("gal_e5b", 10, 6150, 0.8), sky.lane("gal_e5b", 10, 6166, 0.9)};
        for (int fid : {6097, 6113, 6129, 6145, 6153, 6161, 6020})
            a.wants.push_back({"gal_e5b", fid});
        a.wants.push_back({"gal_e5a", 6017});
        reports = {a, b, c};
    }
};
} // namespace

BOOST_AUTO_TEST_CASE(nearest_good_channel_from_any_gpu) {
    Fleet f;
    fp::Stats st;
    const LanePlan pl = fp::choose(f.reports, f.reports[0], f.sky.geo, fp::Params(), 1001.0, &st);
    BOOST_TEST(st.candidates == 7);
    BOOST_TEST(st.rejected == 1); // 6129
    BOOST_TEST(st.wanted == 7);   // the gal_e5b wants; gal_e5a has no lane anywhere
    BOOST_TEST(st.unfilled == 1); // 6020
    // A channel the GPU measures the satellite on needs no lane: its board has it.
    BOOST_TEST(find(pl, 10, 6145) == nullptr);
    BOOST_TEST(find(pl, 10, 6161) == nullptr);
    const PlanLane* l = nullptr;
    // 6129's own lane matches no neighbour: the channel takes the other GPU's 6142, and so do
    // the gap channels below it, which the local carry would have filled from 6129.
    for (int fid : {6129, 6113, 6097}) {
        l = find(pl, 10, fid);
        BOOST_REQUIRE(l);
        BOOST_TEST(l->n_src == 1);
        BOOST_TEST(l->src[0].node == "cx43");
        BOOST_TEST(l->src[0].gpu == 1);
        BOOST_TEST(l->src[0].freq_id == 6142);
        BOOST_TEST(l->src[0].remote >= 0);
    }
    // Between two measured channels: the nearest below and the nearest above.
    l = find(pl, 10, 6153);
    BOOST_REQUIRE(l);
    BOOST_TEST(l->n_src == 2);
    BOOST_TEST(l->src[0].freq_id == 6150);
    BOOST_TEST(l->src[0].node == "cx44");
    BOOST_TEST(l->src[1].freq_id == 6158);
    BOOST_TEST(pl.remote[(size_t)l->src[0].remote].freq_id == 6150);
    // Nothing within reach, or no lane of that chain anywhere: no lane.
    BOOST_TEST(find(pl, 10, 6020) == nullptr);
    BOOST_TEST(find(pl, 10, 6017) == nullptr);
    // 6142 goes out once, whatever number of lanes names it.
    int n6142 = 0;
    for (const PlanEntry& e : pl.remote)
        n6142 += e.freq_id == 6142;
    BOOST_TEST(n6142 == 1);
}

// The nearest channel that passes can be the weakest one that does: a lobe's edge channel
// of low coherence. A channel further in that misses less of the satellite is the source.
BOOST_AUTO_TEST_CASE(a_coherent_source_further_in_beats_a_weak_nearer_one) {
    Sky sky;
    PlanReport a = report("cx43", 0, 1000.0), b = report("cx43", 1, 1000.0),
               c = report("cx44", 0, 1000.0);
    b.entries = {sky.lane("gal_e5b", 10, 6142, 0.6), sky.lane("gal_e5b", 10, 6158, 0.9)};
    c.entries = {sky.lane("gal_e5b", 10, 6131, 0.09), sky.lane("gal_e5b", 10, 6147, 0.9)};
    a.wants = {{"gal_e5b", 6113}, {"gal_e5b", 6129}};
    const std::vector<PlanReport> reports = {a, b, c};
    const LanePlan pl = fp::choose(reports, a, sky.geo, fp::Params(), 1001.0);
    for (int fid : {6113, 6129}) {
        const PlanLane* l = find(pl, 10, fid);
        BOOST_REQUIRE(l);
        BOOST_TEST(l->n_src == 1);
        BOOST_TEST(l->src[0].freq_id == 6142);
    }
    // With nothing better in reach the weak one still serves.
    b.entries.clear();
    c.entries.pop_back();
    const std::vector<PlanReport> weak = {a, b, c};
    const PlanLane* l = find(fp::choose(weak, a, sky.geo, fp::Params(), 1001.0), 10, 6113);
    BOOST_REQUIRE(l);
    BOOST_TEST(l->src[0].freq_id == 6131);
}

// A channel between two lobes of the same satellites takes a source on each side when the
// chains are named siblings; a sibling's lane travels even from the receiving GPU itself.
BOOST_AUTO_TEST_CASE(a_sibling_chain_gives_the_other_side_of_a_gap) {
    Sky sky;
    PlanReport a = report("cx43", 0, 1000.0), b = report("cx43", 1, 1000.0);
    a.entries = {sky.lane("gal_e5a", 10, 6060, 0.9), sky.lane("gal_e5a", 10, 6076, 0.9),
                 sky.lane("gal_e5a", 11, 6076, 0.9)};
    b.entries = {sky.lane("gal_e5b", 10, 6142, 0.9), sky.lane("gal_e5b", 10, 6158, 0.9)};
    a.wants = {{"gal_e5b", 6100}};
    const std::vector<PlanReport> reports = {a, b};
    fp::Params par;
    const PlanLane* l = find(fp::choose(reports, a, sky.geo, par, 1001.0), 10, 6100);
    BOOST_REQUIRE(l);
    BOOST_TEST(l->n_src == 1);
    BOOST_TEST(l->src[0].freq_id == 6142);
    par.siblings["gal_e5b"] = {"gal_e5a"};
    const LanePlan pl = fp::choose(reports, a, sky.geo, par, 1001.0);
    l = find(pl, 10, 6100);
    BOOST_REQUIRE(l);
    BOOST_TEST(l->chain == "gal_e5b");
    BOOST_TEST(l->n_src == 2);
    BOOST_TEST(l->src[0].freq_id == 6076);
    BOOST_REQUIRE(l->src[0].remote >= 0);
    BOOST_TEST(pl.remote[(size_t)l->src[0].remote].chain == "gal_e5a");
    BOOST_TEST(l->src[1].freq_id == 6142);
    // A satellite only the sibling measures gets its lane from that side alone.
    l = find(pl, 11, 6100);
    BOOST_REQUIRE(l);
    BOOST_TEST(l->n_src == 1);
    BOOST_TEST(l->src[0].freq_id == 6076);
}

// Two sources are named only when the lane between them is expected to miss less than the
// better one alone: a weak source on the far side would add more than its side takes off.
BOOST_AUTO_TEST_CASE(one_source_when_the_other_side_is_weak) {
    Sky sky;
    PlanReport a = report("cx43", 0, 1000.0), b = report("cx43", 1, 1000.0);
    b.entries = {sky.lane("gal_e5b", 10, 6140, 0.9), sky.lane("gal_e5b", 10, 6160, 0.1)};
    a.wants = {{"gal_e5b", 6150}};
    const std::vector<PlanReport> reports = {a, b};
    fp::Params par;
    par.neighbour_mhz = 2.0; // each stands alone
    const PlanLane* l = find(fp::choose(reports, a, sky.geo, par, 1001.0), 10, 6150);
    BOOST_REQUIRE(l);
    BOOST_TEST(l->n_src == 1);
    BOOST_TEST(l->src[0].freq_id == 6140);
}

// The gather keeps each lane with its channel's geometric phase put in; the neighbour test is
// then a plain product and gives the same number.
BOOST_AUTO_TEST_CASE(the_neighbour_test_with_and_without_desteer) {
    Sky sky;
    PlanEntry a = sky.lane("gal_e5b", 10, 6145, 0.9), b = sky.lane("gal_e5b", 10, 6158, 0.9),
              j = sky.junk("gal_e5b", 10, 6150, 0.2);
    std::vector<ElemSteer::cf> sh;
    const double ab = fp::neighbour_overlap(a, b, sky.geo, sh),
                 aj = fp::neighbour_overlap(a, j, sky.geo, sh);
    BOOST_TEST(ab > 0.8);
    BOOST_TEST(aj < 0.2);
    fp::desteer(a, sky.geo, sh);
    fp::desteer(b, sky.geo, sh);
    fp::desteer(j, sky.geo, sh);
    BOOST_TEST(std::abs(fp::neighbour_overlap(a, b, sky.geo, sh) - ab) < 1e-4);
    BOOST_TEST(std::abs(fp::neighbour_overlap(a, j, sky.geo, sh) - aj) < 1e-4);
    // The cache does not travel: a packed plan's sources carry q only.
    BOOST_TEST(fp::entry_bytes(N) == fp::ENTRY_FIXED + 8u * N);
}

BOOST_AUTO_TEST_CASE(a_stale_report_gives_no_source) {
    Fleet f;
    f.reports[2].t_utc = 900.0; // cx44's last report is 101 s old
    const LanePlan pl = fp::choose(f.reports, f.reports[0], f.sky.geo, fp::Params(), 1001.0);
    const PlanLane* l = find(pl, 10, 6153);
    BOOST_REQUIRE(l);
    BOOST_TEST(l->n_src == 2);
    BOOST_TEST(l->src[0].freq_id == 6145);
    BOOST_TEST(l->src[0].remote == -1);
    BOOST_TEST(l->src[1].freq_id == 6158);
}

BOOST_AUTO_TEST_CASE(a_lane_with_no_neighbour_is_kept) {
    Sky sky;
    PlanReport a = report("cx43", 0, 1000.0);
    a.entries = {sky.lane("gps_l2c", 5, 6286, 0.9)};
    a.wants = {{"gps_l2c", 6270}};
    const LanePlan pl = fp::choose({a}, a, sky.geo, fp::Params(), 1000.5);
    const PlanLane* l = find(pl, 5, 6270);
    BOOST_REQUIRE(l);
    BOOST_TEST(l->src[0].freq_id == 6286);
    BOOST_TEST(l->src[0].remote == -1);
}

// A bright pass held on two adjacent channels at the lobe's edge (both pointing at the same
// wrong source) does not vouch for itself: held lanes are no witnesses, and a held lane with no
// live neighbour that agrees is no source.
BOOST_AUTO_TEST_CASE(held_leakage_on_adjacent_channels_is_no_source) {
    Sky sky;
    PlanReport a = report("cx43", 0, 1000.0), b = report("cx51", 0, 1000.0);
    PlanEntry h1 = sky.junk("gal_e5b", 10, 6129, 0.6);
    PlanEntry h2 = h1;
    h2.freq_id = 6131;
    h1.held = h2.held = true;
    a.entries = {h1, sky.lane("gal_e5a", 10, 6060, 0.8)};
    b.entries = {h2};
    a.wants = {{"gal_e5b", 6110}};
    fp::Params par;
    par.siblings["gal_e5b"] = {"gal_e5a"};
    par.reach_mhz = 20.0;
    fp::Stats st;
    const LanePlan pl = fp::choose({a, b}, a, sky.geo, par, 1000.5, &st);
    BOOST_TEST(st.rejected == 2);
    const PlanLane* l = find(pl, 10, 6110);
    BOOST_REQUIRE(l);
    BOOST_TEST(l->n_src == 1);
    BOOST_TEST(l->src[0].freq_id == 6060);
}

// A live source goes before a held one on its side, though the held one is nearer and its kept
// coherence as high: the held lane agrees with the live one beside it, so it passes the
// neighbour test, and loses on being held alone.
BOOST_AUTO_TEST_CASE(a_live_source_before_a_held_one) {
    Sky sky;
    PlanReport a = report("cx43", 0, 1000.0), b = report("cx43", 1, 1000.0);
    PlanEntry h = sky.lane("gal_e5b", 10, 6146, 0.9);
    h.held = true;
    b.entries = {h, sky.lane("gal_e5b", 10, 6154, 0.9)};
    a.wants = {{"gal_e5b", 6140}};
    fp::Stats st;
    const PlanLane* l = find(fp::choose({a, b}, a, sky.geo, fp::Params(), 1000.5, &st), 10, 6140);
    BOOST_TEST(st.rejected == 0);
    BOOST_REQUIRE(l);
    BOOST_TEST(l->n_src == 1);
    BOOST_TEST(l->src[0].freq_id == 6154);
}

// L1 C/A's lanes reach L2 with a reach of their own, and only for a satellite with no L2C lane
// there: PRN 5 has both, PRN 16 (a Block IIR) only L1 C/A's.
BOOST_AUTO_TEST_CASE(a_far_chain_gives_way) {
    Sky sky;
    PlanReport a = report("cx43", 0, 1000.0), b = report("cx44", 0, 1000.0);
    a.entries = {sky.lane("gps_l1ca", 5, 8065, 0.9), sky.lane("gps_l1ca", 16, 8065, 0.9)};
    b.entries = {sky.lane("gps_l2c", 5, 6286, 0.9)};
    a.wants = {{"gps_l2c", 6270}, {"gps_l1ca", 6270}};
    fp::Params par;
    // Within the common reach L1 is no source at all.
    LanePlan pl = fp::choose({a, b}, a, sky.geo, par, 1000.5);
    BOOST_TEST(pl.lanes.size() == 1u);
    par.chain_reach_mhz["gps_l1ca"] = 400.0;
    pl = fp::choose({a, b}, a, sky.geo, par, 1000.5);
    BOOST_TEST(pl.lanes.size() == 3u);
    par.gives_way["gps_l1ca"] = {"gps_l2c"};
    pl = fp::choose({a, b}, a, sky.geo, par, 1000.5);
    BOOST_REQUIRE(pl.lanes.size() == 2u);
    for (const PlanLane& l : pl.lanes) {
        BOOST_TEST(l.freq_id == 6270);
        BOOST_TEST(l.n_src == 1);
        if (l.prn == 5) {
            BOOST_TEST(l.chain == "gps_l2c");
            BOOST_TEST(pl.remote[(size_t)l.src[0].remote].freq_id == 6286);
        } else {
            BOOST_TEST(l.prn == 16);
            BOOST_TEST(l.chain == "gps_l1ca");
            BOOST_TEST(l.src[0].freq_id == 8065);
            BOOST_TEST(l.src[0].remote == -1); // on the receiving GPU: named, not sent
        }
    }
    // The L1 lane that gave way is not carried either.
    BOOST_TEST(pl.remote.size() == 1u);
    // It gives way to an L2C lane the GPU measures on the channel itself, too.
    a.entries.push_back(sky.lane("gps_l2c", 16, 6270, 0.9));
    pl = fp::choose({a, b}, a, sky.geo, par, 1000.5);
    BOOST_REQUIRE(pl.lanes.size() == 1u);
    BOOST_TEST(pl.lanes[0].prn == 5);
}

// A target range limited to some PRNs: E14 and E18 send no E6 pilot, so their E5b lanes go
// over E6's channels, and no other satellite's do.
BOOST_AUTO_TEST_CASE(a_range_for_some_prns_only) {
    Sky sky;
    PlanReport a = report("cx43", 0, 1000.0);
    a.entries = {sky.lane("gal_e5b", 14, 6177, 0.9), sky.lane("gal_e5b", 10, 6177, 0.9)};
    a.wants = {{"gal_e5b", 6145}, {"gal_e5b", 6545}};
    fp::Params par;
    par.chain_reach_mhz["gal_e5b"] = 100.0;
    par.prn_only.push_back({"gal_e5b", 6392, 6681, {14, 18}});
    const LanePlan pl = fp::choose({a}, a, sky.geo, par, 1000.5);
    BOOST_TEST(find(pl, 14, 6145) != nullptr);
    BOOST_TEST(find(pl, 10, 6145) != nullptr);
    BOOST_TEST(find(pl, 14, 6545) != nullptr);
    BOOST_TEST(find(pl, 10, 6545) == nullptr);
}

BOOST_AUTO_TEST_CASE(frames_round_trip) {
    Fleet f;
    std::vector<uint8_t> buf(fp::report_bytes(N, 3, 8));
    size_t dropped = 0;
    const size_t used = fp::pack_report(f.reports[0], buf.data(), buf.size(), dropped);
    BOOST_TEST(used == buf.size());
    BOOST_TEST(dropped == 0u);
    PlanReport r;
    BOOST_REQUIRE(fp::unpack_report(buf.data(), used, r));
    BOOST_TEST(r.node == "cx43");
    BOOST_TEST(r.seq == f.reports[0].seq);
    BOOST_TEST(r.entries.size() == 3u);
    BOOST_TEST(r.wants.size() == 8u);
    BOOST_TEST(r.wants[7].chain == "gal_e5a");
    // by coherence: the two 0.9 lanes, then the 0.2 one
    BOOST_TEST(r.entries[2].freq_id == 6129);
    BOOST_TEST(r.entries[0].q[5] == f.reports[0].entries[1].q[5]);
    BOOST_TEST(r.entries[0].los[2] == f.reports[0].entries[1].los[2]);
    // A sender reads the length off the header, whatever the buffer holds beyond it.
    std::vector<uint8_t> wide(used + 1000, 0);
    std::copy(buf.begin(), buf.end(), wide.begin());
    BOOST_TEST(fp::frame_bytes(wide.data(), wide.size()) == used);
    BOOST_TEST(fp::frame_bytes(wide.data() + used, 1000) == 1000u);
    // A frame one entry short keeps the most coherent and says what it left out.
    const size_t small = fp::report_bytes(N, 2, 8);
    BOOST_TEST(fp::pack_report(f.reports[0], buf.data(), small, dropped) == small);
    BOOST_TEST(dropped == 1u);
    BOOST_REQUIRE(fp::unpack_report(buf.data(), small, r));
    BOOST_TEST(r.entries.size() == 2u);
    BOOST_TEST(!fp::unpack_report(buf.data(), small - 1, r));

    const LanePlan pl = fp::choose(f.reports, f.reports[0], f.sky.geo, fp::Params(), 1001.0);
    std::vector<uint8_t> pb(fp::plan_bytes(N, pl.lanes.size(), pl.remote.size()));
    const size_t pu = fp::pack_plan(pl, pb.data(), pb.size(), 100, 100, dropped);
    BOOST_TEST(pu == pb.size());
    BOOST_TEST(dropped == 0u);
    LanePlan back;
    BOOST_REQUIRE(fp::unpack_plan(pb.data(), pu, back));
    BOOST_TEST(back.lanes.size() == pl.lanes.size());
    BOOST_TEST(back.remote.size() == pl.remote.size());
    const PlanLane* l = find(back, 10, 6153);
    BOOST_REQUIRE(l);
    BOOST_TEST(l->n_src == 2);
    BOOST_TEST(back.remote[(size_t)l->src[0].remote].freq_id == 6150);
    BOOST_TEST(back.remote[(size_t)l->src[1].remote].freq_id == 6158);
    // Room for one remote source: the lanes that need another are left out and counted.
    const size_t pu1 = fp::pack_plan(pl, pb.data(), pb.size(), 100, 1, dropped);
    BOOST_TEST(pu1 > 0u);
    BOOST_TEST(fp::frame_bytes(pb.data(), pb.size()) == pu1);
    BOOST_TEST(dropped > 0u);
    BOOST_REQUIRE(fp::unpack_plan(pb.data(), pu1, back));
    BOOST_TEST(back.remote.size() == 1u);
    for (const PlanLane& x : back.lanes)
        for (int s = 0; s < x.n_src; ++s)
            BOOST_TEST(x.src[s].remote < 1);
}

BOOST_AUTO_TEST_CASE(owner_names) {
    std::string chain;
    int prn = 0;
    BOOST_TEST(fp::owner_chain_prn("/gnss0_gal_e5b_n2assemble/lane/10", chain, prn));
    BOOST_TEST(chain == "gal_e5b");
    BOOST_TEST(prn == 10);
    BOOST_TEST(fp::owner_chain_prn("/gnss1_gw_1202_n2assemble/lane/1941", chain, prn));
    BOOST_TEST(chain == "gw_1202");
    BOOST_TEST(prn == 1941);
    BOOST_TEST(!fp::owner_chain_prn("/gnss0_gal_e5b_n2assemble/probe", chain, prn));
    BOOST_TEST(!fp::owner_chain_prn("/gnss0_gal_e5b_n2assemble", chain, prn));
    BOOST_TEST(!fp::owner_chain_prn("cx27//gnss0_gal_e5b_n2assemble/lane/10x", chain, prn));
}

BOOST_AUTO_TEST_CASE(a_source_on_another_channel) {
    Sky sky;
    // The response here has delays of a few ns, so a carry over 16 channels (3.1 MHz) is good
    // to a few degrees per element, and the two sources either side meet in the middle.
    const PlanEntry lo = sky.lane("gal_e5b", 10, 6150, 0.9),
                    hi = sky.lane("gal_e5b", 10, 6182, 0.9),
                    truth = sky.lane("gal_e5b", 10, 6166, 0.9);
    std::vector<ElemSteer::cf> sh;
    std::vector<cd> a((size_t)N), b((size_t)N), t((size_t)N), mix((size_t)N);
    double e[3];
    BOOST_REQUIRE(fp::source_on_channel(lo.freq_id, lo.t_utc, lo.los, lo.los_rate, lo.q.data(),
                                        sky.geo, 6166, 1000.0, sh, a.data(), e));
    BOOST_REQUIRE(fp::source_on_channel(hi.freq_id, hi.t_utc, hi.los, hi.los_rate, hi.q.data(),
                                        sky.geo, 6166, 1000.0, sh, b.data(), e));
    BOOST_REQUIRE(fp::source_on_channel(truth.freq_id, truth.t_utc, truth.los, truth.los_rate,
                                        truth.q.data(), sky.geo, 6166, 1000.0, sh, t.data(), e));
    auto ov2 = [&](const std::vector<cd>& x) {
        cd d(0.0, 0.0);
        double nx = 0.0, nt = 0.0;
        for (int i = 0; i < N; ++i) {
            d += std::conj(x[(size_t)i]) * t[(size_t)i];
            nx += std::norm(x[(size_t)i]);
            nt += std::norm(t[(size_t)i]);
        }
        return std::norm(d) / (nx * nt);
    };
    // On its own channel and at its own time a lane is itself.
    for (int i = 0; i < N; ++i)
        BOOST_TEST(std::abs(t[(size_t)i] - cd(truth.q[(size_t)i])) < 1e-6);
    BOOST_TEST(ov2(a) > 0.99);
    BOOST_TEST(ov2(b) > 0.99);
    // The carried sources miss by the element delays over 3.1 MHz, in opposite senses; their
    // mean is nearer the lane measured there than either.
    fp::mix_sources(N, a.data(), b.data(), 16, 16, mix.data());
    BOOST_TEST(ov2(mix) > ov2(a));
    BOOST_TEST(ov2(mix) > ov2(b));
    BOOST_TEST(ov2(mix) > 0.9999);
    // Without the geometric turn the carry fails: the array is tens of metres across.
    std::vector<cd> raw((size_t)N);
    for (int i = 0; i < N; ++i)
        raw[(size_t)i] = cd(lo.q[(size_t)i]);
    BOOST_TEST(ov2(raw) < 0.5);
}
