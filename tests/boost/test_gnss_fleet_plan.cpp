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
    const LanePlan pl = fp::choose(f.reports, f.reports[0], f.sky.geo, fp::Params(), 1001.0);
    // An own channel with a good lane is named, not sent.
    const PlanLane* l = find(pl, 10, 6145);
    BOOST_REQUIRE(l);
    BOOST_TEST(l->n_src == 1);
    BOOST_TEST(l->src[0].freq_id == 6145);
    BOOST_TEST(l->src[0].remote == -1);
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
    BOOST_TEST(dropped > 0u);
    BOOST_REQUIRE(fp::unpack_plan(pb.data(), pu1, back));
    BOOST_TEST(back.remote.size() == 1u);
    for (const PlanLane& x : back.lanes)
        for (int s = 0; s < x.n_src; ++s)
            BOOST_TEST(x.src[s].remote < 1);
}
