// Boost tests for a GNSS record chain through a satellite's transit of the beam centre: which
// slots' inter-polarisation weights learn while the shared element model is frozen
// (RecordChain's elem_sum_pol_freeze and POST set_elem_pol_freeze), and what shows it.
//
// One chain, one record a frame, 0.1 s a record, 800 s. Slot 0 is the satellite that transits,
// slot 1 a weaker one far from it, slot 2 a code nobody sends and the broker posts no direction
// for. Both satellites' polarisations turn, and slots 1 and 2 carry the transiting satellite's
// leakage, a random phase per record.
//
// GNSS_POL_FREEZE_TRACE=<file>: the case `trace` writes every record and weight of a run in the
// default mode there, to compare two builds of the chain byte for byte.

#define BOOST_TEST_MODULE "test_gnss_pol_freeze"

#include "Config.hpp"                // for Config
#include "gnssChanPower.hpp"         // for ChanPower
#include "gnssElemSteer.hpp"         // for ElemSteer
#include "gnssGpuChain.hpp"          // for FrameHdr, PrnCtl, frame_bytes, off_*
#include "gnssProjSubspace.hpp"      // for ProjBoard
#include "gnssRecord.hpp"            // for record_stride, REC_P_RE, REC_P_IM
#include "gnssRecordChain.hpp"       // for RecordChain
#include "kotekanLogging.hpp"        // for FatalError
#include "kotekanLoggingFixture.hpp" // for kotekan_logging_fixture
#include "prometheusMetrics.hpp"     // for Metrics
#include "restServer.hpp"            // for restServer

#include "json.hpp" // for json

#include <algorithm>                         // for all_of, max, min
#include <arpa/inet.h>                       // for htons, htonl
#include <boost/test/included/unit_test.hpp> // for BOOST_CHECK, BOOST_AUTO_TEST_CASE
#include <chrono>                            // for milliseconds
#include <cmath>                             // for acos, cos, polar, remainder
#include <complex>                           // for complex
#include <cstdint>                           // for uint8_t, int64_t
#include <cstdlib>                           // for getenv
#include <cstring>                           // for memcpy
#include <fstream>                           // for ofstream
#include <map>                               // for map
#include <memory>                            // for unique_ptr, make_unique
#include <netinet/in.h>                      // for sockaddr_in, INADDR_LOOPBACK
#include <random>                            // for mt19937, normal_distribution
#include <set>                               // for set
#include <stdexcept>                         // for runtime_error
#include <string>                            // for string
#include <sys/socket.h>                      // for socket, connect, send, recv
#include <thread>                            // for sleep_for
#include <unistd.h>                          // for close
#include <vector>                            // for vector

using nlohmann::json;
using cd = std::complex<double>;

BOOST_GLOBAL_FIXTURE(kotekan_logging_fixture);

namespace {

constexpr double UTC0 = 1.7e9;
constexpr double RATE = 1.0e6, DT = 0.1;
constexpr int N_SLOT = 3, N_CHAN = 2, N_ELEM = 32, H = N_ELEM / 2;
constexpr double COELEV = -27.3, BEAM_EL = 90.0 + COELEV; // due south
constexpr double FREEZE_DEG = 2.0, DEG = M_PI / 180.0;
constexpr double T_MID = 520.0, T_END = 800.0; // the transit's closest approach, the run's end
constexpr double POST_S = 30.0;                // the broker's geometry cadence
/// The PRNs: slot 0's, slot 1's, slot 2's, with Run::swap_at the ones slots 0 and 1 swap to, and
/// with Run::side slot 1's.
constexpr int PRN_T = 1, PRN_W = 2, PRN_D = 3, PRN_FAR = 101, PRN_NEAR = 102, PRN_SIDE = 103;
constexpr double SIDE_SEP = 2.5; // deg, PRN_SIDE's separation from the beam centre at T_MID

double g_now = 0.0;
double now_s() {
    return 1000.0 + g_now;
}

// ---- the sky ----

/// The transiting satellite climbs the meridian through the beam centre at 1 deg a minute, so its
/// separation from it is |t - T_MID| / 60 deg: inside FREEZE_DEG from 400 to 640 s.
double el_t(double t) {
    return BEAM_EL + (t - T_MID) / 60.0;
}
double sep_t(double t) {
    return std::abs(t - T_MID) / 60.0;
}
/// PRN_SIDE's azimuth rate, deg/s: it passes the beam centre as fast as PRN_T, to the north.
const double SIDE_AZ_RATE = 1.0 / 60.0 / std::cos((BEAM_EL + SIDE_SEP) * DEG);
void azel(int prn, double t, double* az, double* el) {
    if (prn == PRN_SIDE) {
        *az = 180.0 + SIDE_AZ_RATE * (t - T_MID);
        *el = BEAM_EL + SIDE_SEP;
        return;
    }
    *az = (prn == PRN_T || prn == PRN_NEAR) ? 180.0 : 90.0;
    *el = (prn == PRN_T) ? el_t(t) : (prn == PRN_NEAR) ? BEAM_EL + 0.5 : 45.0;
}

/// The two feeds' responses towards a satellite: its state turns through the transit, slot 1's the
/// other way. Neither feed passes a null.
void jones(int slot, double t, cd* j) {
    const double x = 1.2 * std::tanh((t - T_MID) / 150.0);
    const double a = 0.8 + (slot == 0 ? 0.35 : -0.3) * x, b = (slot == 0 ? 1.2 : -0.9) * x;
    j[0] = std::cos(a);
    j[1] = std::polar(std::sin(a), b);
}

cd gain(int e) {
    return std::polar(0.9 + 0.03 * (e % 7), 0.7 * e * e);
}

/// Two feeds a dish, 4 x 4 dishes.
std::vector<double> positions() {
    std::vector<double> p;
    for (int e = 0; e < N_ELEM; ++e)
        p.insert(p.end(), {6.3 * ((e % H) % 4), 8.5 * ((e % H) / 4), 0.0});
    return p;
}
const std::vector<int> CHANS = {6000, 6010};

// ---- the REST server ----

/// The HTTP status of a POST of @p body to @p path on the test's REST server; @p reply gets the
/// body of the answer.
int post(const std::string& path, const std::string& data, std::string* reply = nullptr) {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(kotekan::restServer::instance().port());
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (fd < 0 || connect(fd, (sockaddr*)&addr, sizeof(addr)) != 0)
        throw std::runtime_error("cannot connect to the REST server");
    const std::string req = "POST " + path
                            + " HTTP/1.0\r\nContent-Type: application/json\r\nContent-Length: "
                            + std::to_string(data.size()) + "\r\n\r\n" + data;
    if (send(fd, req.data(), req.size(), 0) != (ssize_t)req.size())
        throw std::runtime_error("cannot send " + path);
    std::string all;
    char b[4096];
    ssize_t n;
    while ((n = recv(fd, b, sizeof(b), 0)) > 0)
        all.append(b, (size_t)n);
    close(fd);
    if (reply)
        *reply = all.substr(all.find("\r\n\r\n") + 4);
    return std::stoi(all.substr(all.find(' ') + 1, 3));
}

// ---- a run ----

struct Run {
    std::string mode;                               ///< elem_sum_pol_freeze; empty: not set
    double swap_at = -1.0;                          ///< slots 0 and 1 take PRN_FAR and PRN_NEAR
    double t_geom_off = 1.0e9, t_geom_on = 1.0e9;   ///< slot 0's direction is not posted between
    double stop_at = 1.0e9;                         ///< no slot runs from here on
    double noise = 1.0;                             ///< per element and channel
    double weak = 1.0;                              ///< slot 1's amplitude; slot 0's is 4
    double leak = 1.0;                              ///< slot 0's in the others, at the beam centre
    double t_end = T_END;                           ///< the run's end
    double silent_at = 1.0e9;                       ///< the broker posts nothing from here on
    bool side = false;                              ///< slot 1's satellite is PRN_SIDE
    std::vector<std::pair<double, double>> other;   ///< another chain's satellite is 1 deg off then
    std::vector<std::pair<double, std::string>> to; ///< POST set_elem_pol_freeze at these times
};

struct Slot {
    cd w0, w1; ///< the weights after the record
    bool warm, learnt;
    double sep; ///< deg, -1 without geometry
    cd y;       ///< the record's prompt as exported
    double phi0;
};
struct Sample {
    double t;
    bool frozen;
    std::string g_shared;
    cd c[2]; ///< what a unit signal in either feed sums to under the model's weights
    Slot s[N_SLOT];
};

json chain_config(const std::string& mode, bool telescope, const std::string& log_level) {
    json c;
    c["log_level"] = log_level;
    if (telescope)
        c["telescope"] = {{"dish_coelev_deg", COELEV}};
    std::vector<double> ref;
    for (int e = 0; e < N_ELEM; ++e)
        ref.insert(ref.end(), {gain(e).real(), gain(e).imag()});
    c["chain"] = {{"prns", {PRN_T, PRN_W, PRN_D}},
                  {"sample_rate", RATE},
                  {"n_elements", N_ELEM},
                  {"channel_ids", CHANS},
                  {"spectrum_window_samples", 100.0 * RATE},
                  {"elem_positions_enu", positions()},
                  {"elem_sum", true},
                  {"elem_sum_tau_s", 5.0},
                  {"elem_sum_shared", true},
                  {"elem_sum_shared_freeze_deg", FREEZE_DEG},
                  {"elem_sum_shared_ref", ref},
                  {"elem_sum_shared_ref_mode", "live"}};
    if (!mode.empty())
        c["chain"]["elem_sum_pol_freeze"] = mode;
    return c;
}

/// The separation the broker posts: the nearest satellite's of every chain.
double nearest(const Run& run, double t) {
    double s = sep_t(t);
    for (const auto& [t0, t1] : run.other)
        if (t >= t0 && t < t1)
            s = std::min(s, 1.0);
    return s;
}

/// The PRN in @p slot at @p t.
int prn_at(const Run& run, int slot, double t) {
    if (run.side && slot == 1)
        return PRN_SIDE;
    if (run.swap_at >= 0.0 && t >= run.swap_at && slot < 2)
        return slot == 0 ? PRN_FAR : PRN_NEAR;
    return slot == 0 ? PRN_T : slot == 1 ? PRN_W : PRN_D;
}

/// Record @p k as a frame: the same for every mode.
std::vector<uint8_t> frame(const Run& run, int k) {
    using namespace gnss_gpu;
    const double t = k * DT;
    std::vector<uint8_t> f(frame_bytes(N_SLOT, N_CHAN, ROWS_PLAIN, N_ELEM), 0);
    auto* hdr = (FrameHdr*)f.data();
    hdr->n_rec = 1;
    hdr->n_prn = N_SLOT;
    hdr->n_chan = N_CHAN;
    hdr->n_rows_spec = ROWS_PLAIN;
    hdr->n_jobs = N_SLOT * ROWS_PLAIN;
    hdr->utc0 = UTC0;
    const int64_t wstart = (int64_t)std::llround(t * RATE);
    hdr->seq0 = wstart;
    ((int64_t*)(f.data() + off_winstart()))[0] = wstart;
    auto* pc = (PrnCtl*)(f.data() + off_prnctl());
    auto* corr = (double*)(f.data() + off_corr(N_SLOT));
    auto* en = (double*)(f.data() + off_energy(N_SLOT, N_CHAN, ROWS_PLAIN, N_ELEM));
    std::mt19937 rng(20261222u + (unsigned)k);
    std::normal_distribution<double> nd;
    static const gnss::ElemSteer blank(positions(), {CHANS[0] * 0.1953125, CHANS[1] * 0.1953125},
                                       N_SLOT, 1.0, 120.0);
    static gnss::ElemSteer st = blank;
    std::vector<gnss::ElemSteer::cf> D[N_SLOT];
    cd J[N_SLOT][2];
    for (int p = 0; p < N_SLOT; ++p) {
        double az, el;
        azel(prn_at(run, p, t), t, &az, &el);
        st.update(p, az, el, 0.0);
        D[p].resize((size_t)N_CHAN * N_ELEM);
        st.copy_slot(p, D[p].data());
        jones(p, t, J[p]);
    }
    const double x = sep_t(t);
    const double amp[N_SLOT] = {4.0, run.weak, 0.0};
    for (int p = 0; p < N_SLOT; ++p) {
        PrnCtl& c = pc[p];
        c.prn = (uint16_t)prn_at(run, p, t);
        c.run = t < run.stop_at ? 1 : 0;
        c.reanchored = (k == 0 || (p < 2 && prn_at(run, p, t) != prn_at(run, p, t - DT))) ? 1 : 0;
        c.job0 = p * ROWS_PLAIN;
        c.n_owned = N_CHAN;
        c.chan_mask = (1u << N_CHAN) - 1u;
        // The transiting satellite in the others' rows, another code: a random phase per record.
        const cd leak = std::polar(p == 0 ? 0.0 : 4.0 * run.leak * 0.25 / (1.0 + x * x),
                                   2.0 * M_PI * (double)rng() / 4294967296.0);
        for (int ch = 0; ch < N_CHAN; ++ch)
            for (int e = 0; e < N_ELEM; ++e) {
                const size_t i = (size_t)ch * N_ELEM + e;
                const cd own = cd(D[p][i].real(), -D[p][i].imag()) * J[p][e / H];
                const cd oth = cd(D[0][i].real(), -D[0][i].imag()) * J[0][e / H];
                const cd v = gain(e) * (amp[p] * own + leak * oth)
                             + run.noise * cd(nd(rng), nd(rng)) * M_SQRT1_2;
                for (int row = 0; row < ROWS_PLAIN; ++row) {
                    double* o = corr + 2 * (((size_t)(c.job0 + row) * N_CHAN + ch) * N_ELEM + e);
                    o[0] = v.real();
                    o[1] = v.imag();
                }
            }
        for (int row = 0; row < ROWS_PLAIN; ++row)
            for (int ch = 0; ch < N_CHAN; ++ch)
                en[(size_t)(c.job0 + row) * N_CHAN + ch] = 1.0;
    }
    return f;
}

json reply_of(gnss::RecordChain& c, const std::string& verb) {
    for (const auto& v : c.rest_verbs())
        if (v.verb == verb)
            return v.get(gnss::RestQuery());
    throw std::runtime_error("no " + verb);
}

/// A chain on a fresh name, its POSTs served at the test's REST server.
struct Chain {
    std::string name;
    kotekan::Config config;
    std::unique_ptr<gnss::RecordChain> c;
    std::vector<float> out;

    Chain(const std::string& mode, bool telescope = true, const std::string& log_level = "WARN") {
        static bool started = false;
        static int n = 0;
        if (!started)
            kotekan::restServer::instance().start("127.0.0.1", 0);
        started = true;
        name = "/pf" + std::to_string(n++);
        config.update_config(chain_config(mode, telescope, log_level));
        c = std::make_unique<gnss::RecordChain>(config, "/chain", name, gnss::ProjBoard::instance(),
                                                gnss::ChanPower::instance(), &now_s);
        for (const auto& v : c->rest_verbs())
            if (v.post)
                kotekan::restServer::instance().register_post_callback(v.path, v.post);
        // the records, and the comb block should the chain write one
        out.resize((size_t)gnss::frame_floats(N_SLOT, N_ELEM, 64));
    }
    ~Chain() {
        for (const auto& v : c->rest_verbs())
            if (v.post)
                kotekan::restServer::instance().remove_json_callback(v.path);
    }
    int post_mode(const json& body, std::string* reply = nullptr) {
        return post(name + "/set_elem_pol_freeze", body.dump(), reply);
    }
    /// A gauge's line in /metrics: its value, and in @p ms the time it was last set.
    double gauge(const std::string& metric, int64_t* ms = nullptr) {
        const std::string all = kotekan::prometheus::Metrics::instance().serialize();
        const std::string key =
            "kotekan_gnss_record_assemble_" + metric + "{stage_name=\"" + name + "\"} ";
        const size_t i = all.find(key);
        BOOST_REQUIRE_MESSAGE(i != std::string::npos, "no " << key);
        const std::string line = all.substr(i + key.size(), all.find('\n', i) - i - key.size());
        if (ms)
            *ms = std::stoll(line.substr(line.find(' ')));
        return std::stod(line);
    }
    /// Record @p k of @p run: the broker's posts due then, then the frame.
    void step(const Run& run, int k) {
        const double t = k * DT;
        g_now = t;
        if (k % (int)std::lround(POST_S / DT) == 0 && t < run.silent_at) {
            json g = {{"_bore", {nearest(run, t), UTC0 + t}}};
            for (int p = 0; p < 2; ++p) { // slot 2's code has no direction
                if (p == 0 && t >= run.t_geom_off && t < run.t_geom_on)
                    continue;
                double az, el;
                const int prn = prn_at(run, p, t);
                azel(prn, t, &az, &el);
                g[std::to_string(prn)] = {az, el, prn == PRN_SIDE ? SIDE_AZ_RATE : 0.0,
                                          prn == PRN_T ? 1.0 / 60.0 : 0.0, UTC0 + t};
            }
            BOOST_REQUIRE_EQUAL(post(name + "/set_sat_geometry", g.dump()), 200);
        }
        for (const auto& [at, mode] : run.to)
            if (k == (int)std::lround(at / DT))
                BOOST_REQUIRE_EQUAL(post_mode({{"mode", mode}}), 200);
        const std::vector<uint8_t> f = frame(run, k);
        BOOST_REQUIRE_EQUAL(c->begin_frame(f.data()), 1);
        c->assemble_record(0, out.data());
    }
};

Sample sample(Chain& x, double t) {
    const json j = reply_of(*x.c, "get_elem_cal");
    Sample s;
    s.t = t;
    s.frozen = j.at("shared_frozen").get<bool>();
    s.g_shared = j.at("g_shared").dump();
    for (int e = 0; e < N_ELEM; ++e) {
        const json& g = j.at("g_shared").at((size_t)e);
        s.c[e / H] += std::conj(cd(g[0], g[1])) * gain(e);
    }
    for (int p = 0; p < N_SLOT; ++p) {
        const json& r = j.at("prns").at((size_t)p);
        const float* rec = &x.out[(size_t)p * gnss::record_stride(N_ELEM)];
        s.s[p] = {{r.at("pol_w")[0][0], r.at("pol_w")[0][1]},
                  {r.at("pol_w")[1][0], r.at("pol_w")[1][1]},
                  r.at("pol_warm").get<bool>(),
                  r.at("pol_learnt").get<bool>(),
                  r.at("sep_deg").get<double>(),
                  {rec[gnss::REC_P_RE], rec[gnss::REC_P_IM]},
                  rec[gnss::REC_PHI0]};
    }
    return s;
}

std::vector<Sample> play(const Run& run) {
    Chain x(run.mode);
    std::vector<Sample> v;
    for (int k = 0; k < (int)std::lround(run.t_end / DT); ++k) {
        x.step(run, k);
        v.push_back(sample(x, k * DT));
    }
    return v;
}

/// Slot @p p's two sub-beams at sample @p s, without noise and leakage.
void sub_beams(const Sample& s, int p, cd* b) {
    jones(p, s.t, b);
    for (int pol = 0; pol < 2; ++pol)
        b[pol] *= s.c[pol];
}

cd combined(const Slot& w, const cd* b) {
    return std::conj(w.w0) * b[0] + std::conj(w.w1) * b[1];
}

/// The share of slot @p p's power its weights collect at sample @p s.
double share(const Sample& s, int p) {
    cd b[2];
    sub_beams(s, p, b);
    return std::norm(combined(s.s[p], b)) / (std::norm(b[0]) + std::norm(b[1]));
}

double min_share(const std::vector<Sample>& v, int p, double t0, double t1) {
    double m = 1.0;
    for (const Sample& s : v)
        if (s.t >= t0 && s.t < t1)
            m = std::min(m, share(s, p));
    return m;
}

/// Whether slot @p p's weights are the same, bit for bit, at every record of [t0, t1).
bool still(const std::vector<Sample>& v, int p, double t0, double t1) {
    const Sample* a = nullptr;
    for (const Sample& s : v)
        if (s.t >= t0 && s.t < t1) {
            if (a && (s.s[p].w0 != a->s[p].w0 || s.s[p].w1 != a->s[p].w1))
                return false;
            a = a ? a : &s;
        }
    BOOST_REQUIRE(a);
    return true;
}

/// Whether every record of [t0, t1) went into slot @p p's weights (@p learnt) or none did.
bool all_learnt(const std::vector<Sample>& v, int p, double t0, double t1, bool learnt) {
    for (const Sample& s : v)
        if (s.t >= t0 && s.t < t1 && s.s[p].learnt != learnt)
            return false;
    return true;
}

/// The freeze: from the first post inside the cone (420 s) to 60 s after the first outside it
/// (660 s). The transiting satellite itself leaves the cone at 640 s.
constexpr double F0 = 420.0, F1 = 719.9;

const std::vector<Sample>& played(const char* mode) {
    static std::map<std::string, std::vector<Sample>> done;
    if (!done.count(mode)) {
        Run r;
        r.mode = mode;
        done[mode] = play(r);
    }
    return done.at(mode);
}

} // namespace

BOOST_AUTO_TEST_CASE(the_freeze_spans_the_transit) {
    // The cases below read the freeze's ends from here.
    for (const char* mode : {"", "hold", "transit", "all"})
        for (const Sample& s : played(mode))
            BOOST_REQUIRE_MESSAGE(s.frozen == (s.t >= F0 - 1e-6 && s.t < F1 - 1e-6),
                                  mode << ": frozen " << s.frozen << " at " << s.t);
}

BOOST_AUTO_TEST_CASE(hold_is_the_default_and_holds_every_slot) {
    const auto& v = played("");
    const auto& h = played("hold");
    for (size_t k = 0; k < v.size(); ++k)
        for (int p = 0; p < N_SLOT; ++p) {
            const Slot &a = v[k].s[p], &b = h[k].s[p];
            BOOST_REQUIRE(a.w0 == b.w0 && a.w1 == b.w1 && a.y == b.y && a.phi0 == b.phi0);
        }
    for (int p = 0; p < N_SLOT; ++p) {
        BOOST_CHECK_MESSAGE(still(v, p, F0, F1), "slot " << p << "'s weights moved in the freeze");
        BOOST_CHECK(all_learnt(v, p, F0, F1, false));
        BOOST_CHECK_MESSAGE(all_learnt(v, p, 100.0, F0, true) && !still(v, p, 100.0, F0),
                            "slot " << p << "'s weights do not learn before the freeze");
        BOOST_CHECK_MESSAGE(all_learnt(v, p, F1, T_END, true) && !still(v, p, F1, T_END),
                            "slot " << p << "'s weights do not learn after the freeze");
    }
    // What the held weights cost the transiting satellite here.
    BOOST_TEST_MESSAGE("hold: slot 0 collects " << min_share(v, 0, F0, F1) << " at worst, slot 1 "
                                                << min_share(v, 1, F0, F1));
    BOOST_CHECK_LT(min_share(v, 0, F0, F1), 0.7);
}

BOOST_AUTO_TEST_CASE(transit_learns_the_satellite_in_the_cone_alone) {
    const auto& v = played("transit");
    // Slot 0 through the whole freeze, the last 80 s of it outside the cone again.
    BOOST_CHECK(all_learnt(v, 0, 100.0, T_END, true));
    BOOST_TEST_MESSAGE("transit: slot 0 collects " << min_share(v, 0, F0, F1) << " at worst");
    BOOST_CHECK_GT(min_share(v, 0, F0, F1), 0.99);
    for (int p : {1, 2}) {
        BOOST_CHECK_MESSAGE(still(v, p, F0, F1), "slot " << p << "'s weights moved in the freeze");
        BOOST_CHECK(all_learnt(v, p, F0, F1, false));
    }
    // The node's own separation is the sky's.
    for (const Sample& s : v) {
        BOOST_REQUIRE_SMALL(s.s[0].sep - sep_t(s.t), 0.02);
        BOOST_REQUIRE_GT(s.s[1].sep, 40.0);
        BOOST_REQUIRE_EQUAL(s.s[2].sep, -1.0);
    }
}

BOOST_AUTO_TEST_CASE(transit_reads_each_slots_own_cone) {
    // Another chain's satellite arms the freeze at 300 s, before slot 0's satellite comes within
    // 2 deg at 400 s, and a second freeze at 840 s, after it has gone. Slot 1's satellite passes
    // 2.5 deg from the beam centre. Slot 0 learns from 400 s to the end of the first freeze.
    Run r;
    r.mode = "transit";
    r.side = true;
    r.other = {{300.0, 420.0}, {840.0, 900.0}};
    r.t_end = 1000.0;
    const auto v = play(r);
    double learns_from = 0.0, side_sep = 180.0;
    for (const Sample& s : v) {
        const bool on =
            (s.t >= 300.0 - 1e-6 && s.t < F1 - 1e-6) || (s.t >= 840.0 - 1e-6 && s.t < 959.9 - 1e-6);
        BOOST_REQUIRE_MESSAGE(s.frozen == on, "frozen " << s.frozen << " at " << s.t);
        if (learns_from == 0.0 && s.t >= 300.0 && s.s[0].learnt)
            learns_from = s.t;
        if (s.s[1].sep >= 0.0)
            side_sep = std::min(side_sep, s.s[1].sep);
    }
    BOOST_CHECK_SMALL(side_sep - SIDE_SEP, 0.02);
    BOOST_TEST_MESSAGE("transit: slot 0 learns from " << learns_from << " s, " << sep_t(learns_from)
                                                      << " deg from the beam centre");
    BOOST_CHECK_SMALL(sep_t(learns_from) - FREEZE_DEG, 0.02);
    BOOST_CHECK(all_learnt(v, 0, 100.0, 300.0, true));
    BOOST_CHECK(still(v, 0, 300.0, learns_from));
    BOOST_CHECK(all_learnt(v, 0, learns_from, 840.0, true));
    BOOST_CHECK(all_learnt(v, 1, F1, 840.0, true));
    BOOST_CHECK(all_learnt(v, 1, 300.0, F1, false) && still(v, 1, 300.0, F1));
    for (int p : {0, 1}) {
        BOOST_CHECK_MESSAGE(all_learnt(v, p, 840.0, 959.9, false) && still(v, p, 840.0, 959.9),
                            "slot " << p << " learns in the second freeze");
        BOOST_CHECK(all_learnt(v, p, 959.9, r.t_end, true));
    }
}

BOOST_AUTO_TEST_CASE(the_freeze_ends_when_the_broker_falls_silent) {
    // The last post, at 480 s, has a satellite inside the cone. It arms the freeze for 120 s, and
    // the freeze lasts 60 s more. The directions are good for the same 120 s.
    for (const char* mode : {"hold", "transit", "all"}) {
        Run r;
        r.mode = mode;
        r.silent_at = 481.0;
        r.t_end = 700.0;
        const auto v = play(r);
        for (const Sample& s : v)
            if (std::abs(s.t - 660.0) > 0.15)
                BOOST_REQUIRE_MESSAGE(s.frozen == (s.t >= F0 - 1e-6 && s.t < 660.0),
                                      mode << ": frozen " << s.frozen << " at " << s.t);
        BOOST_CHECK_MESSAGE(all_learnt(v, 0, F0, 599.9, mode != std::string("hold")), mode);
        for (int p = 0; p < N_SLOT; ++p) {
            BOOST_CHECK_MESSAGE(all_learnt(v, p, 600.2, 659.8, false), mode << " slot " << p);
            BOOST_CHECK_MESSAGE(all_learnt(v, p, 660.2, r.t_end, true), mode << " slot " << p);
        }
    }
}

BOOST_AUTO_TEST_CASE(no_mode_forms_a_model_in_a_freeze) {
    // The freeze holds from the first record: no model forms, and without one no weights do.
    for (const char* mode : {"hold", "transit", "all"}) {
        Run r;
        r.mode = mode;
        r.other = {{0.0, 1.0e9}};
        r.t_end = 150.0;
        const auto v = play(r);
        for (int p = 0; p < N_SLOT; ++p)
            BOOST_CHECK_MESSAGE(all_learnt(v, p, 0.0, r.t_end, false) && still(v, p, 0.0, r.t_end)
                                    && !v.back().s[p].warm,
                                mode << " slot " << p);
        for (const Sample& s : v)
            BOOST_REQUIRE_MESSAGE(s.frozen && s.g_shared == v.front().g_shared,
                                  mode << " at " << s.t);
    }
}

BOOST_AUTO_TEST_CASE(all_learns_every_slot_with_a_direction) {
    const auto& v = played("all");
    for (int p : {0, 1})
        BOOST_CHECK(all_learnt(v, p, 100.0, T_END, true));
    BOOST_CHECK_GT(min_share(v, 0, F0, F1), 0.99);
    BOOST_TEST_MESSAGE("all: slot 1 collects " << min_share(v, 1, F0, F1) << " at worst, held "
                                               << min_share(played("hold"), 1, F0, F1));
    BOOST_CHECK_GT(min_share(v, 1, F0, F1), min_share(played("hold"), 1, F0, F1));
    BOOST_CHECK_MESSAGE(still(v, 2, F0, F1), "the slot without a direction moved in the freeze");
    BOOST_CHECK(all_learnt(v, 2, F0, F1, false));
}

BOOST_AUTO_TEST_CASE(the_shared_model_does_not_depend_on_the_mode) {
    const auto& h = played("hold");
    for (const char* mode : {"transit", "all"}) {
        const auto& v = played(mode);
        for (size_t k = 0; k < v.size(); ++k)
            BOOST_REQUIRE_MESSAGE(v[k].g_shared == h[k].g_shared,
                                  mode << ": another model at " << v[k].t);
    }
    std::set<std::string> in, before, after;
    for (const Sample& s : h)
        (s.t >= F0 && s.t < F1 ? in : s.t < F0 ? before : after).insert(s.g_shared);
    BOOST_CHECK_EQUAL(in.size(), 1u);
    BOOST_CHECK_GT(before.size(), 100u);
    BOOST_CHECK_GT(after.size(), 10u);
}

BOOST_AUTO_TEST_CASE(a_slot_without_fresh_geometry_holds) {
    // Slot 0's direction is posted last at 450 s, good for 120 s, and again from 600 s; the
    // freeze is armed all along.
    for (const char* mode : {"transit", "all"}) {
        Run r;
        r.mode = mode;
        r.t_geom_off = 451.0;
        r.t_geom_on = 599.0;
        const auto v = play(r);
        BOOST_CHECK_MESSAGE(all_learnt(v, 0, F0, 570.0, true), mode);
        BOOST_CHECK_MESSAGE(all_learnt(v, 0, 570.1, 600.0, false), mode);
        BOOST_CHECK_MESSAGE(still(v, 0, 570.1, 600.0), mode);
        BOOST_CHECK_MESSAGE(all_learnt(v, 0, 600.0, F1, true), mode);
        BOOST_CHECK_MESSAGE(all_learnt(v, 1, 570.1, 600.0, mode == std::string("all")), mode);
    }
}

BOOST_AUTO_TEST_CASE(a_slot_swapped_during_the_freeze_starts_over) {
    // At 520 s slot 0 goes to a satellite far from the beam centre and slot 1 to one inside the
    // cone. Their directions arrive with the post at 540 s. Until its first update a new slot is
    // on pol 0 alone.
    for (const char* mode : {"hold", "transit", "all"}) {
        const std::string m = mode;
        Run r;
        r.mode = mode;
        r.swap_at = 520.0;
        const auto v = play(r);
        for (int p : {0, 1}) {
            BOOST_CHECK_MESSAGE(all_learnt(v, p, 520.0, 540.0, false), m);
            BOOST_CHECK_MESSAGE(still(v, p, 520.0, 540.0), m);
        }
        const Sample& s = v[(size_t)std::lround(521.0 / DT)];
        for (int p : {0, 1})
            BOOST_CHECK_MESSAGE(s.s[p].w0 == cd(1.0, 0.0) && s.s[p].w1 == cd(0.0, 0.0)
                                    && !s.s[p].warm,
                                m << ": slot " << p << " kept the departed satellite's weights");
        BOOST_CHECK_MESSAGE(all_learnt(v, 0, 540.0, F1, m == "all"), m);
        BOOST_CHECK_MESSAGE(all_learnt(v, 1, 540.0, F1, m != "hold"), m);
        BOOST_CHECK_MESSAGE(v[(size_t)std::lround(560.0 / DT)].s[0].warm == (m == "all"), m);
        BOOST_CHECK_MESSAGE(v[(size_t)std::lround(560.0 / DT)].s[1].warm == (m != "hold"), m);
    }
}

BOOST_AUTO_TEST_CASE(the_switch_turns_in_the_middle_of_a_freeze) {
    // hold -> transit -> hold -> all -> hold inside one freeze, with little noise so that a step
    // shows.
    Run r;
    r.noise = 0.05;
    r.leak = 0.0;
    r.to = {{540.0, "transit"}, {570.0, "hold"}, {620.0, "all"}, {660.0, "hold"}, {690.0, "all"}};
    const auto v = play(r);
    const struct {
        double t0, t1;
        bool learn[2];
    } part[] = {{F0, 540.0, {false, false}},    {540.0, 570.0, {true, false}},
                {570.0, 620.0, {false, false}}, {620.0, 660.0, {true, true}},
                {660.0, 690.0, {false, false}}, {690.0, F1, {true, true}}};
    for (const auto& q : part)
        for (int p : {0, 1})
            BOOST_CHECK_MESSAGE(all_learnt(v, p, q.t0, q.t1, q.learn[p])
                                    && (q.learn[p] || still(v, p, q.t0, q.t1)),
                                "slot " << p << " from " << q.t0 << " to " << q.t1);
    // Slot 0's exported phase against a run of the same frames that holds throughout. Record k is
    // combined with the weights record k - 1 left, so the difference is that of the two runs'
    // <w(k - 1), b(k)>: a switch adds nothing to it. The weights take up the state of the sky over
    // elem_sum_pol_tau_s, which bounds the difference's step from one record to the next.
    r.to.clear();
    const auto h = play(r);
    const auto over = [&](size_t k) { return v[k].s[0].y * std::conj(h[k].s[0].y); };
    const auto of_weights = [&](size_t k) {
        cd b[2];
        sub_beams(v[k], 0, b);
        return combined(v[k - 1].s[0], b) * std::conj(combined(h[k - 1].s[0], b));
    };
    double off = 0.0, step = 0.0, most = 0.0;
    for (size_t k = (size_t)std::lround(F0 / DT) + 1; k < (size_t)std::lround(F1 / DT); ++k) {
        off = std::max(off, std::abs(std::arg(over(k) * std::conj(of_weights(k)))));
        step = std::max(step, std::abs(std::arg(over(k) * std::conj(over(k - 1)))));
        most = std::max(most, std::abs(std::arg(over(k))));
    }
    BOOST_TEST_MESSAGE("exported phase of slot 0 against the run that holds: up to "
                       << most / DEG << " deg, at most " << step / DEG << " a record, within "
                       << off / DEG << " of the weights' own");
    BOOST_CHECK_GT(most, 5.0 * DEG);
    BOOST_CHECK_LT(off, 1.0 * DEG);
    BOOST_CHECK_LT(step, 2.0 * DEG);
}

BOOST_AUTO_TEST_CASE(posts_and_config_are_checked) {
    Chain x("");
    const auto mode = [&] {
        const json j = reply_of(*x.c, "get_elem_cal");
        return j.at("pol_freeze").get<std::string>() + "/"
               + j.at("pol_freeze_config").get<std::string>();
    };
    BOOST_CHECK_EQUAL(mode(), "hold/hold");
    std::string reply;
    BOOST_CHECK_EQUAL(x.post_mode({{"mode", "all"}}, &reply), 200);
    BOOST_CHECK(json::parse(reply) == json({{"mode", "all"}, {"config_mode", "hold"}}));
    BOOST_CHECK_EQUAL(mode(), "all/hold");
    BOOST_CHECK_EQUAL(x.gauge("pol_freeze_mode"), 2.0);
    for (const json& bad :
         {json::object(), json{{"mode", 1}}, json{{"mode", "learn"}}, json{{"mode", ""}},
          json{{"mode", "ALL"}}, json{{"mode", nullptr}}, json{{"mode", {"all"}}},
          json{{"modes", "hold"}}, json::array({"hold"}), json("hold"), json(0), json(nullptr)}) {
        BOOST_CHECK_MESSAGE(x.post_mode(bad) == 400, "taken: " << bad);
        BOOST_CHECK_EQUAL(mode(), "all/hold");
    }
    BOOST_CHECK_EQUAL(x.gauge("pol_freeze_mode"), 2.0);
    BOOST_CHECK_EQUAL(x.post_mode({{"mode", "transit"}}), 200);
    BOOST_CHECK_EQUAL(mode(), "transit/hold");
    BOOST_CHECK_EQUAL(x.post_mode({{"mode", "hold"}}), 200);
    BOOST_CHECK_EQUAL(mode(), "hold/hold");

    // Without the telescope's pointing no slot has a separation, so transit is refused.
    Chain y("all", false);
    BOOST_CHECK_EQUAL(reply_of(*y.c, "get_elem_cal").at("pol_freeze_config"), "all");
    BOOST_CHECK_EQUAL(y.post_mode({{"mode", "transit"}}), 400);
    BOOST_CHECK_EQUAL(reply_of(*y.c, "get_elem_cal").at("pol_freeze"), "all");

    BOOST_CHECK_THROW(Chain("learn"), FatalError);
    BOOST_CHECK_THROW(Chain("transit", false), FatalError);
}

BOOST_AUTO_TEST_CASE(the_gauges_follow_the_freeze) {
    // From 500 s on no slot runs: the freeze then ends 60 s after the last record.
    Run r;
    r.stop_at = 500.0;
    Chain x("", true, "INFO"); // the log lines at its ends too
    BOOST_CHECK_EQUAL(x.gauge("shared_frozen"), 0.0);
    BOOST_CHECK_EQUAL(x.gauge("bore_sep_deg"), -1.0);
    for (int k = 0; k < (int)std::lround(600.0 / DT); ++k) {
        x.step(r, k);
        const double t = k * DT;
        if (k % 10 == 5)
            BOOST_REQUIRE_MESSAGE(x.gauge("shared_frozen") == (t >= F0 && t < 559.9 ? 1.0 : 0.0),
                                  "at " << t);
    }
    BOOST_CHECK_CLOSE(x.gauge("bore_sep_deg"), sep_t(570.0), 1e-3);
    const json j = reply_of(*x.c, "get_elem_cal");
    for (const json& row : j.at("prns")) {
        BOOST_CHECK(!row.at("pol_learnt").get<bool>());
        BOOST_CHECK_EQUAL(row.at("sep_deg").get<double>(), -1.0);
    }
}

BOOST_AUTO_TEST_CASE(the_gauges_stay_fresh_while_nothing_changes) {
    // Prometheus takes a series for gone 5 minutes after the time /metrics prints with it, and a
    // freeze lasts longer than that. The gauges are set again within a second of frames, before,
    // in and after a freeze, with slots running (to 500 s) and without.
    Run r;
    r.stop_at = 500.0;
    Chain x("all");
    const std::set<int> at = {2000, 4500, 5300, 5900}; // records; the freeze is from 420 to 560 s
    for (int k = 0; k <= *at.rbegin(); ++k) {
        x.step(r, k);
        if (!at.count(k))
            continue;
        for (const char* metric : {"shared_frozen", "pol_freeze_mode"}) {
            int64_t t0 = 0, t1 = 0;
            const double was = x.gauge(metric, &t0);
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            for (int i = 0; i < 11; ++i)
                x.step(r, ++k);
            BOOST_CHECK_EQUAL(x.gauge(metric, &t1), was);
            BOOST_CHECK_MESSAGE(t1 > t0, metric << " not set again at " << k * DT);
        }
    }
}

BOOST_AUTO_TEST_CASE(trace) {
    const char* path = std::getenv("GNSS_POL_FREEZE_TRACE");
    if (path == nullptr) {
        BOOST_TEST_MESSAGE("GNSS_POL_FREEZE_TRACE not set: no trace");
        return;
    }
    // The default mode through a freeze with a stale direction, a swap, and a second time without.
    std::ofstream o(path, std::ios::binary);
    for (const bool swap : {false, true}) {
        Run r;
        if (swap)
            r.swap_at = 520.0;
        else {
            r.t_geom_off = 451.0;
            r.t_geom_on = 599.0;
        }
        Chain x("");
        for (int k = 0; k < (int)std::lround(T_END / DT); ++k) {
            x.step(r, k);
            o.write((const char*)x.out.data(),
                    (std::streamsize)(sizeof(float) * gnss::record_stride(N_ELEM) * N_SLOT));
            json j = reply_of(*x.c, "get_elem_cal");
            for (const char* key : {"pol_freeze", "pol_freeze_config"})
                j.erase(key);
            for (json& row : j.at("prns"))
                for (const char* key : {"pol_learnt", "sep_deg"})
                    row.erase(key);
            o << j.dump() << "\n";
        }
    }
    BOOST_CHECK(o.good());
}
