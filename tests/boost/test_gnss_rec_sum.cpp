#define BOOST_TEST_MODULE "test_gnss_rec_sum"

// The record stream's sums (gnssRecSum.hpp) and their files (gnssRecFile.hpp) on a made-up sky with
// known answers (gnss_rec_sum_sky.hpp), the GnssRecSum stage, and the power of the sums against the
// node's own beam cube (gnss::RecordChain) from the same tiles.

#include "Config.hpp"                // for Config
#include "GnssChanMetadata.hpp"      // for GnssChanMetadata, get_gnss_chan_metadata
#include "GnssRecStreamSend.hpp"     // for GnssRecStreamSend
#include "GnssRecSum.hpp"            // for GnssRecSum
#include "buffer.hpp"                // for Buffer
#include "bufferContainer.hpp"       // for bufferContainer
#include "bufferRecv.hpp"            // for bufferRecv
#include "configUpdater.hpp"         // for configUpdater
#include "gnssChanPower.hpp"         // for ChanPower
#include "gnssEplAssemble.hpp"       // for EplShape
#include "gnssProjSubspace.hpp"      // for ProjBoard
#include "gnssRecPack.hpp"           // for Packer, PackChain
#include "gnssRecStream.hpp"         // for StreamHeader, cell_values, ...
#include "gnssRecSum.hpp"            // for RecSum, SumConfig, RecFile
#include "gnssRecord.hpp"            // for CUBE_*, cube_frame_bytes
#include "gnssRecordChain.hpp"       // for RecordChain
#include "gnss_rec_frames.hpp"       // for Half, small_chains
#include "gnss_rec_sum_sky.hpp"      // for Sender, Satellite, read_all, ...
#include "kotekanLoggingFixture.hpp" // for kotekan_logging_fixture
#include "prometheusMetrics.hpp"     // for Metrics
#include "restServer.hpp"            // for restServer
#include "visUtil.hpp"               // for current_time

#include "json.hpp" // for json

#include <arpa/inet.h>
#include <boost/test/included/unit_test.hpp>
#include <csignal>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <netinet/in.h>
#include <random>
#include <set>
#include <string>
#include <sys/resource.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace gnss_rec_sky;
using gnss_rec::RecFile;
using gnss_rec::RecSum;
using gnss_rec::SumConfig;
using nlohmann::json;

BOOST_GLOBAL_FIXTURE(kotekan_logging_fixture);

namespace {

constexpr int64_t ID0 = 1797646000123; ///< of the first direction table

/// Two chains, one of them with a second-zone channel, with two satellites each.
std::vector<Chain> two_chains() {
    Chain gw;
    gw.name = "gw_1202";
    gw.model_key = "1202";
    gw.freq_id = {6148, 6164, 6180};
    gw.conj_mask = 0b010;
    gw.carrier = 1202.025e6;
    gw.g = response(11);
    gw.slots.resize(2);
    gw.slots[0].prn = 600;
    gw.slots[0].catnum = 67001;
    gw.slots[0].gain = std::polar(0.8, 1.1);
    gw.slots[1].prn = 512;
    gw.slots[1].catnum = 67002;
    gw.slots[1].az = 3.9;
    gw.slots[1].gain = std::polar(0.5, -2.3);
    Chain cs;
    cs.name = "cs_1176";
    cs.model_key = "cs1176";
    cs.freq_id = {6020, 6036};
    cs.carrier = 1176.45e6;
    cs.g = response(12);
    cs.slots.resize(2);
    cs.slots[0].prn = 3;
    cs.slots[0].sys = 'X';
    cs.slots[0].catnum = 68001;
    cs.slots[0].az = -1.2;
    cs.slots[1].prn = 9;
    cs.slots[1].sys = 'X';
    cs.slots[1].catnum = 68002;
    cs.slots[1].gain = std::polar(0.7, 0.4);
    return {gw, cs};
}

/// The files, config and frames of one run.
struct Lab {
    TempDir dir;
    Sender sender;
    json config;
    std::vector<std::string> warnings;
    std::unique_ptr<RecSum> sum;
    double clock = T_FIRST;
    double lag = 0.5;
    uint64_t next_frame = 0;

    explicit Lab(std::vector<Chain> chains = two_chains()) {
        sender.chains = std::move(chains);
        config = {{"base_dir", dir.path + "/sums"},
                  {"dirs_file", dir.path + "/dirs.bin"},
                  {"model_file", dir.path + "/model.json"},
                  {"positions_file", dir.path + "/positions.json"},
                  {"left_out_inputs", {16, 80}},
                  {"min_free_gb", 0},
                  {"chains",
                   {{"gw_1202", {{"model_key", "1202"}, {"needs_signs", true}}},
                    {"cs_1176", {{"model_key", "cs1176"}}}}}};
        put_table(ID0);
        put_model();
        replace_file(dir.path + "/positions.json", positions().dump());
    }
    /// A table with id @p id, its directions @p off rad beside the true ones.
    void put_table(int64_t id, double off = 0) {
        std::vector<Chain> chains = sender.chains;
        for (Chain& c : chains)
            for (Satellite& s : c.slots)
                s.az += off;
        replace_file(dir.path + "/dirs.bin", direction_table(chains, id));
    }
    void put_model(double turn = 0) {
        replace_file(dir.path + "/model.json", model(sender.chains, turn).dump());
    }
    RecSum& sums() {
        if (!sum)
            sum = std::make_unique<RecSum>(SumConfig::read(config), "testcode",
                                           [this](bool warning, const std::string& what) {
                                               if (warning)
                                                   warnings.push_back(what);
                                           });
        return *sum;
    }
    void give(const std::vector<uint8_t>& f) {
        const auto* h = (const gnss_rec::StreamHeader*)f.data();
        clock = h->utc0 + (double)(h->seq0 + 4 * L) / FS + lag;
        sums().frame(f.data(), f.size(), clock);
    }
    /// The records @p from .. @p to, counted from FIRST, in frames of four. Frame numbers go on.
    void feed(int64_t from, int64_t to) {
        for (int64_t r = from; r < to; r += 4)
            give(sender.frame(next_frame++, r));
    }
    Got finish() {
        sums().stop(clock);
        return read_all(dir.path + "/sums");
    }
    int warned(const std::string& what) const {
        return (int)std::count_if(warnings.begin(), warnings.end(), [&](const std::string& w) {
            return w.find(what) != std::string::npos;
        });
    }
};

/// What a row must hold, from the sky alone; for a reference g turned by @p turn rad.
struct Truth {
    const Chain* chain = nullptr;
    const Satellite* sat = nullptr;
    cd b;                  ///< the array's response in R
    std::vector<cd> d;     ///< [128], one record
    double q = 0;          ///< one record
    std::vector<double> p; ///< [128], one record
};
Truth truth(const std::vector<Chain>& chains, const GotRow& r, double turn = 0) {
    Truth t;
    for (const Chain& c : chains)
        for (const Satellite& s : c.slots)
            if (c.name == r.src.chain && s.prn == r.prn
                && (s.catnum == r.catnum || r.catnum == 0)) {
                t.chain = &c;
                t.sat = &s;
            }
    BOOST_REQUIRE(t.chain);
    const auto in = [](int e) { return e < 64 && e != 16; };
    std::vector<cd> G;
    for (const cd& g : t.chain->g)
        G.push_back(t.sat->gain * g);
    double own = 0;
    for (int e = 0; e < 64; ++e)
        if (in(e)) {
            const cd g = t.chain->g[(size_t)e] / std::abs(t.chain->g[(size_t)e]);
            t.b += std::conj(g) * G[(size_t)e];
            own += std::norm(G[(size_t)e]);
        }
    t.b *= std::polar(1.0, -turn);
    t.q = std::norm(t.b) - own;
    for (int e = 0; e < 128; ++e) {
        const cd g = std::polar(1.0, std::arg(t.chain->g[(size_t)e]) + turn);
        const cd rest = in(e) ? t.b - std::conj(g) * G[(size_t)e] : t.b;
        t.d.push_back(G[(size_t)e] * std::conj(rest));
        t.p.push_back(std::norm(G[(size_t)e]));
    }
    return t;
}

/// How far a complex row is from the truth, relative to the largest value.
double wrong_d(const std::vector<Chain>& chains, const GotRow& r, double turn = 0) {
    const Truth t = truth(chains, r, turn);
    double most = 0, worst = 0;
    for (const cd& d : t.d)
        most = std::max(most, std::abs(d));
    for (size_t c = 0; c < r.src.n_chan; ++c) {
        for (size_t e = 0; e < 128; ++e)
            worst =
                std::max(worst, std::abs(cd(r.d[c * 128 + e]) / (double)r.n[c] - t.d[e]) / most);
        worst = std::max(worst, std::abs(r.q[c] / (double)r.n[c] / t.q - 1));
    }
    return worst;
}

/// The largest error of the array's carrier phase, cycles; of whole cycles or of halves.
double wrong_phase(const std::vector<Chain>& chains, const GotRow& r, double unit = 1) {
    const Truth t = truth(chains, r);
    double worst = 0;
    const int64_t off = ((r.tone_sample - L / 2 - r.start) % L + L) % L;
    size_t seen = 0;
    for (size_t k = 0; k < r.rec.size(); ++k)
        for (size_t c = 0; c < r.src.n_chan; ++c) {
            const cd z = r.z[k * r.src.n_chan + c];
            if (z == cd(0, 0))
                continue;
            ++seen;
            const int64_t n = r.start + (int64_t)k * L + L / 2 + off;
            const double phi = r.tone_phase + r.tone_freq * ((double)(n - r.tone_sample) / FS)
                               + (std::arg(z) + std::arg(t.b)) / (2 * M_PI);
            const double x = (phi - t.sat->phase(t.chain->carrier, n)) / unit;
            worst = std::max(worst, std::abs(x - std::nearbyint(x)) * unit);
        }
    BOOST_CHECK_EQUAL(seen, (size_t)r.n_rec() * r.src.n_chan);
    return worst;
}

GotRow only(const Got& g, const std::function<bool(const GotRow&)>& which) {
    const GotRow* found = nullptr;
    for (const GotRow& r : g.rows)
        if (which(r)) {
            BOOST_REQUIRE_MESSAGE(!found, "two rows where one is wanted");
            found = &r;
        }
    BOOST_REQUIRE_MESSAGE(found, "no such row");
    return *found;
}

/// Equal in all but what depends on the direction, the reference and the flags.
void check_same_power(const GotRow& a, const GotRow& b) {
    BOOST_CHECK(a.start == b.start && a.prn == b.prn && a.src.chain == b.src.chain);
    BOOST_CHECK(a.rec == b.rec && a.n == b.n && a.energy == b.energy);
    BOOST_CHECK(std::memcmp(a.power.data(), b.power.data(), a.power.size() * 4) == 0);
    BOOST_CHECK(a.tone_sample == b.tone_sample && a.tone_phase == b.tone_phase
                && a.tone_freq == b.tone_freq && a.cp_seed == b.cp_seed
                && a.fcar_report == b.fcar_report && a.slot == b.slot);
    BOOST_CHECK(a.n_wiped == b.n_wiped && a.n_unwiped == b.n_unwiped && a.n_fresh == b.n_fresh
                && a.n_repin == b.n_repin);
}
/// Equal in every number.
void check_same(const GotRow& a, const GotRow& b) {
    check_same_power(a, b);
    BOOST_CHECK(a.q == b.q && a.d == b.d && a.z == b.z && a.flags == b.flags);
    BOOST_CHECK(a.table_id == b.table_id && a.ref_id == b.ref_id && a.catnum == b.catnum
                && a.dir_rec == b.dir_rec && std::equal(a.u, a.u + 3, b.u));
}
void check_same(const Got& a, const Got& b) {
    BOOST_REQUIRE_EQUAL(a.rows.size(), b.rows.size());
    for (size_t i = 0; i < a.rows.size(); ++i)
        check_same(a.rows[i], b.rows[i]);
}

/// a + b against c, relative to the largest of c.
template<typename T>
double sum_error(const std::vector<T>& a, const std::vector<T>& b, const std::vector<T>& c) {
    double most = 0, worst = 0;
    BOOST_REQUIRE(a.size() == c.size() && b.size() == c.size());
    for (size_t i = 0; i < c.size(); ++i) {
        most = std::max(most, (double)std::abs(c[i]));
        worst = std::max(worst, (double)std::abs(a[i] + b[i] - c[i]));
    }
    return most > 0 ? worst / most : worst;
}

} // namespace

// Without noise every number of a row is known: D, Q and the phase from the sky, power and energy
// from the frames' integers.
BOOST_AUTO_TEST_CASE(known_answers) {
    Lab lab;
    std::map<std::tuple<std::string, int, int64_t>, std::vector<double>> power, energy;
    for (int64_t rec = 0; rec < 3 * 96; rec += 4) {
        const auto f = lab.sender.frame(lab.next_frame++, rec);
        const auto* h = (const gnss_rec::StreamHeader*)f.data();
        BOOST_REQUIRE(gnss_rec::check_frame(f.data(), f.size()) == nullptr);
        for (uint32_t i = 0; i < h->n_row; ++i) {
            const auto& row = gnss_rec::rows(f.data())[i];
            const Chain& c = lab.sender.chains[row.chain];
            const auto key = std::make_tuple(c.name, (int)row.ctl.prn, FIRST + rec / 96 * W);
            auto& p = power[key];
            auto& en = energy[key];
            p.resize(c.freq_id.size() * 128);
            en.resize(c.freq_id.size());
            for (uint32_t k = row.first_cell; k < row.first_cell + row.n_cell; ++k) {
                const auto& cell = gnss_rec::cells(f.data())[k];
                const int16_t* v = gnss_rec::values(f.data(), k);
                en[(size_t)cell.chan] += cell.energy;
                for (int e = 0; e < 128; ++e)
                    p[(size_t)cell.chan * 128 + e] +=
                        std::norm(cd(v[2 * e], v[2 * e + 1]) * (double)(1 << cell.shift)
                                  / (cell.scale * cell.energy));
            }
        }
        lab.give(f);
    }
    const Got g = lab.finish();
    BOOST_CHECK(!g.cut);
    BOOST_CHECK_EQUAL(lab.warnings.size(), 0);
    BOOST_REQUIRE_EQUAL(g.rows.size(), 2 * 2 * 3);
    double worst_d = 0, worst_phase = 0, worst_p = 0, worst_u = 0;
    for (const GotRow& r : g.rows) {
        BOOST_CHECK_EQUAL(r.parts, 3);
        BOOST_CHECK_EQUAL(r.flags, 0);
        BOOST_CHECK_EQUAL(r.sign_state, 0);
        BOOST_CHECK(r.n_wiped == 96 && r.n_unwiped == 0);
        BOOST_CHECK_EQUAL(r.table_id, ID0);
        BOOST_CHECK_EQUAL(r.dir_src, 4);
        BOOST_CHECK_EQUAL(r.dir_rec, 47);
        BOOST_CHECK_EQUAL(r.tone_sample, r.start + L / 2);
        BOOST_CHECK(r.tone_phase >= 0 && r.tone_phase < 1);
        BOOST_CHECK_EQUAL(r.pos_id, g.pos_id);
        const Truth t = truth(lab.sender.chains, r);
        BOOST_CHECK_EQUAL(r.catnum, t.sat->catnum);
        BOOST_CHECK_EQUAL(&t.chain->slots[(size_t)r.slot], t.sat);
        BOOST_CHECK(r.src.freq_id == t.chain->freq_id);
        BOOST_CHECK_EQUAL(r.src.n_win, 1);
        BOOST_CHECK_EQUAL(r.src.flags, r.src.chain == "gw_1202" ? 1 : 0);
        BOOST_CHECK(r.src.node == "cx19" && r.src.code == "testcode" && r.src.half == 0);
        BOOST_CHECK_EQUAL(r.src.chain_id, r.src.chain == "gw_1202" ? 5 : 6);
        BOOST_CHECK_EQUAL(r.src.first_sample, FIRST);
        BOOST_CHECK(r.src.utc0 == UTC0 && r.src.start_utc == lab.sender.start_utc);
        int fresh = 0, repin = 0;
        const int64_t k0 = (r.start - FIRST) / L;
        for (int k = 0; k < 96; ++k) {
            const bool a = (k0 + k) % 50 == 0, b = !a && (k0 + k) % 2;
            fresh += a;
            repin += b;
            BOOST_CHECK_EQUAL((int)r.rec[(size_t)k], 3 + 4 * a + 8 * b);
        }
        BOOST_CHECK(r.n_fresh == fresh && r.n_repin == repin);
        BOOST_CHECK_EQUAL(r.cp_seed, 1234.5 + (double)k0);
        BOOST_CHECK_EQUAL(r.fcar_report, (float)(1000 + k0 % 7));
        double u[3], du[3];
        t.sat->direction(UTC0 + (double)(r.start + 47 * L + L / 2) / FS, u, du);
        for (int k = 0; k < 3; ++k) {
            worst_u = std::max(worst_u, std::abs(u[k] - r.u[k]));
            BOOST_CHECK_SMALL(r.u_rate[k] - du[k], 1e-6);
        }
        worst_d = std::max(worst_d, wrong_d(lab.sender.chains, r));
        worst_phase = std::max(worst_phase, wrong_phase(lab.sender.chains, r));
        const auto key = std::make_tuple(r.src.chain, (int)r.prn, r.start);
        for (size_t i = 0; i < r.power.size(); ++i)
            worst_p = std::max(worst_p, std::abs(r.power[i] / power[key][i] - 1));
        for (size_t c = 0; c < r.src.n_chan; ++c) {
            BOOST_CHECK_CLOSE(r.energy[c], energy[key][c], 1e-10);
            BOOST_CHECK_EQUAL(r.n[c], 96);
            double most = 0;
            for (size_t k = 0; k < 96; ++k) {
                const cd z = r.z[k * r.src.n_chan + c];
                most = std::max({most, std::abs(z.real()), std::abs(z.imag())});
            }
            BOOST_CHECK_CLOSE(most / r.z_scale[c], 32767, 1e-9);
        }
    }
    BOOST_TEST_MESSAGE("largest error: D and Q " << worst_d << ", phase " << worst_phase
                                                 << " cycle, power " << worst_p << ", u "
                                                 << worst_u);
    BOOST_CHECK_LT(worst_d, 1e-3);
    BOOST_CHECK_LT(worst_phase, 1e-3);
    BOOST_CHECK_LT(worst_p, 1e-6);
    BOOST_CHECK_LT(worst_u, 1e-6);

    // The references are the unit phasors of the responses, and their id their CRC-32.
    BOOST_REQUIRE_EQUAL(g.refs.size(), 2);
    for (const auto& [id, ref] : g.refs) {
        const Chain& c = lab.sender.chains[ref.key == "1202" ? 0 : 1];
        BOOST_CHECK_EQUAL(ref.key, c.model_key);
        BOOST_CHECK_EQUAL(id, gnss_rec::crc32(ref.g.data(), 1024));
        for (size_t e = 0; e < 128; ++e)
            BOOST_CHECK_SMALL(
                std::abs(cd(ref.g[e]) - (e % 64 == 16 ? 0 : c.g[e] / std::abs(c.g[e]))), 1e-6);
    }
    for (const GotRow& r : g.rows)
        BOOST_CHECK_EQUAL(g.refs.at(r.ref_id).key, r.src.chain == "gw_1202" ? "1202" : "cs1176");
    BOOST_CHECK_EQUAL(gnss_rec::crc32("123456789", 9), 0xCBF43926u);
    BOOST_CHECK_EQUAL(g.pos_id, gnss_rec::crc32(POS, sizeof(POS)));
    BOOST_CHECK_EQUAL(g.text["positions"]["what"], "for the test");
    BOOST_CHECK(!g.text["positions"].contains("positions_by_dish"));
    BOOST_CHECK_EQUAL(g.text["config"]["chains"]["gw_1202"]["needs_signs"], true);

    // One HalfRow per window, with the counters of its last frame.
    BOOST_REQUIRE_EQUAL(g.halves.size(), 3);
    for (size_t i = 0; i < 3; ++i) {
        const GotHalf& h = g.halves[i];
        BOOST_CHECK_EQUAL(h.start, FIRST + (int64_t)i * W);
        BOOST_CHECK(h.frame_first == 24 * i && h.frame_last == 24 * i + 23);
        const uint64_t times[8] = {1, 2, 3, 5, 7, 11, 13, 17};
        for (int k = 0; k < 8; ++k)
            BOOST_CHECK_EQUAL(h.count[k], times[k] * h.frame_last);
        BOOST_CHECK_CLOSE(h.lag_s, 0.5f, 0.01);
        BOOST_CHECK(h.n_expected == 96 && h.n_received == 96 && h.flags == 0);
    }
    const auto& n = lab.sum->counters();
    BOOST_CHECK(n.used == 72 && n.repeated == 0 && n.refused == 0 && n.epochs == 0
                && n.rows_lost == 0);
    BOOST_CHECK_EQUAL(n.chains.at("gw_1202").records[gnss_rec::KIND_COMPLEX], 2 * 288);
    BOOST_CHECK_EQUAL(n.chains.at("gw_1202").rows, 6);
}

// With noise in every input D and Q are right on average, however weak the signal: an input's own
// noise does not come back through the reference sum.
BOOST_AUTO_TEST_CASE(noise_gives_no_bias) {
    for (const double snr : {0.35, 0.7, 1.4}) {
        std::vector<Chain> chains = {two_chains()[0]};
        chains[0].slots.resize(1);
        chains[0].slots[0].gain = std::polar(1.0, 0.9);
        chains[0].slots[0].rate = -20;
        chains[0].freq_id = {6100, 6116, 6132, 6148, 6164, 6180};
        Lab lab(chains);
        double b2 = 0;
        for (int e = 0; e < 64; ++e)
            b2 += e == 16 ? 0 : std::abs(chains[0].g[(size_t)e]);
        // The array sum of one record and channel has the signal b and noise of rms sqrt(63) sigma.
        lab.sender.noise = b2 / std::sqrt(63) / snr;
        lab.sender.count = 25000 / (4 * lab.sender.noise);
        lab.feed(0, 60 * 96);
        const Got g = lab.finish();
        BOOST_REQUIRE_EQUAL(g.rows.size(), 60);
        std::vector<double> x, y, q;
        for (const GotRow& r : g.rows) {
            const Truth t = truth(chains, r);
            cd sx = 0, sy = 0;
            double nx = 0, ny = 0, sq = 0;
            for (size_t c = 0; c < r.src.n_chan; ++c) {
                sq += r.q[c] / (double)r.n[c] / t.q / r.src.n_chan;
                for (size_t e = 0; e < 128; ++e) {
                    if (e == 16)
                        continue;
                    const cd d = cd(r.d[c * 128 + e]) / (double)r.n[c] * std::conj(t.d[e]);
                    (e < 64 ? sx : sy) += d;
                    (e < 64 ? nx : ny) += std::norm(t.d[e]);
                }
            }
            x.push_back(sx.real() / nx);
            y.push_back(sy.real() / ny);
            q.push_back(sq);
        }
        const auto check = [&](const char* what, const std::vector<double>& v) {
            double m = 0, s = 0;
            for (double a : v)
                m += a / (double)v.size();
            for (double a : v)
                s += (a - m) * (a - m);
            const double err = std::sqrt(s / (double)(v.size() - 1) / (double)v.size());
            BOOST_TEST_MESSAGE("signal/noise " << snr << ", " << what << " over the truth: " << m
                                               << " +- " << err);
            BOOST_CHECK_LT(std::abs(m - 1), 4 * err);
            if (snr > 0.5)
                BOOST_CHECK_LT(err, 0.03);
        };
        check("D of X", x);
        check("D of Y", y);
        check("Q", q);
    }
}

// Data signs that were not removed turn whole records by half a cycle: D and Q do not see them,
// the phase is then known to half a cycle.
BOOST_AUTO_TEST_CASE(signs_of_whole_records) {
    Lab lab;
    lab.sender.sign = [](int c, int s, int64_t rec) {
        return Rng(5, (uint64_t)c, (uint64_t)s, (uint64_t)rec).uniform() < 0.5 ? -1.0 : 1.0;
    };
    lab.feed(0, 2 * 96);
    const Got g = lab.finish();
    BOOST_REQUIRE_EQUAL(g.rows.size(), 8);
    for (const GotRow& r : g.rows) {
        BOOST_CHECK_LT(wrong_d(lab.sender.chains, r), 1e-3);
        BOOST_CHECK_LT(wrong_phase(lab.sender.chains, r, 0.5), 1e-3);
        BOOST_CHECK_GT(wrong_phase(lab.sender.chains, r), 0.4);
    }
}

// Records with and without RUN_SIGNS go into rows of their own. Where symbols are shorter than a
// record only the ones with signs are summed.
BOOST_AUTO_TEST_CASE(records_with_and_without_signs) {
    Lab all, some;
    // The signs of 40 records in two stretches.
    const auto wiped = [](int64_t rec) { return (rec >= 10 && rec < 33) || rec >= 79; };
    some.sender.run = [&](int, int, int64_t rec) { return wiped(rec) ? 3 : 1; };
    all.feed(0, 96);
    some.feed(0, 96);
    const Got a = all.finish(), s = some.finish();
    BOOST_REQUIRE_EQUAL(a.rows.size(), 4);
    BOOST_REQUIRE_EQUAL(s.rows.size(), 8);
    for (const GotRow& whole : a.rows) {
        const auto same = [&](const GotRow& r) {
            return r.src.chain == whole.src.chain && r.prn == whole.prn;
        };
        const GotRow w = only(s, [&](const GotRow& r) { return same(r) && r.n_wiped > 0; });
        const GotRow u = only(s, [&](const GotRow& r) { return same(r) && r.n_unwiped > 0; });
        BOOST_CHECK(w.n_wiped == 40 && w.n_unwiped == 0 && u.n_wiped == 0 && u.n_unwiped == 56);
        for (int k = 0; k < 96; ++k) {
            BOOST_CHECK_EQUAL(w.rec[(size_t)k] & 3, wiped(k) ? 3 : 0);
            BOOST_CHECK_EQUAL(u.rec[(size_t)k] & 3, wiped(k) ? 0 : 1);
        }
        BOOST_CHECK_LT(sum_error(w.power, u.power, whole.power), 1e-6);
        BOOST_CHECK_LT(sum_error(w.energy, u.energy, whole.energy), 1e-12);
        BOOST_CHECK_EQUAL(w.flags, 0);
        BOOST_CHECK_EQUAL(w.parts, 3);
        BOOST_CHECK_LT(wrong_d(some.sender.chains, w), 1e-3);
        BOOST_CHECK_LT(wrong_phase(some.sender.chains, w), 1e-3);
        if (whole.src.chain == "gw_1202") {
            BOOST_CHECK(u.flags == 8 && u.parts == 0 && u.ref_id == 0 && u.d.empty());
            // The direction is known all the same.
            BOOST_CHECK(u.table_id == ID0 && u.catnum == w.catnum && u.dir_src == 4);
        } else {
            BOOST_CHECK(u.flags == 0 && u.parts == 3);
            BOOST_CHECK_LT(sum_error(w.d, u.d, whole.d), 1e-6);
            BOOST_CHECK_LT(sum_error(w.q, u.q, whole.q), 1e-6);
        }
    }
    const auto& n = some.sum->counters().chains;
    BOOST_CHECK_EQUAL(n.at("gw_1202").records[gnss_rec::KIND_NO_SIGNS], 2 * 56);
    BOOST_CHECK_EQUAL(n.at("gw_1202").records[gnss_rec::KIND_COMPLEX], 2 * 40);
    BOOST_CHECK_EQUAL(n.at("cs_1176").records[gnss_rec::KIND_COMPLEX], 2 * 96);
}

// Without a direction, a reference or a good time a row has power only, the same to the last bit.
BOOST_AUTO_TEST_CASE(what_leaves_the_power_alone) {
    Lab whole;
    whole.feed(0, 96);
    const Got w = whole.finish();
    const struct {
        const char* what;
        std::function<void(Lab&)> make;
        int flags;       ///< of gw_1202
        int flags_other; ///< of cs_1176
        gnss_rec::RecordKind kind;
    } cases[] = {
        {"no table", [](Lab& l) { unlink((l.dir.path + "/dirs.bin").c_str()); }, 2, 2,
         gnss_rec::KIND_NO_DIRECTION},
        {"a table that ran out",
         [](Lab& l) {
             std::vector<Chain> old = l.sender.chains;
             for (Chain& c : old)
                 for (Satellite& s : c.slots)
                     s.t1 = -10;
             replace_file(l.dir.path + "/dirs.bin", direction_table(old, ID0));
         },
         2, 2, gnss_rec::KIND_NO_DIRECTION},
        {"no model", [](Lab& l) { unlink((l.dir.path + "/model.json").c_str()); }, 4, 4,
         gnss_rec::KIND_NO_REFERENCE},
        {"a damaged model",
         [](Lab& l) { replace_file(l.dir.path + "/model.json", "{\"bands\": {\"1202\": [[1,"); }, 4,
         4, gnss_rec::KIND_NO_REFERENCE},
        {"no key", [](Lab& l) { l.config["chains"]["gw_1202"]["model_key"] = "gw1202"; }, 4, 0,
         gnss_rec::KIND_NO_REFERENCE},
        {"127 pairs",
         [](Lab& l) {
             json m = model(l.sender.chains);
             m["bands"]["1202"].erase(5);
             replace_file(l.dir.path + "/model.json", m.dump());
         },
         4, 0, gnss_rec::KIND_NO_REFERENCE},
        {"a pair without a number",
         [](Lab& l) {
             json m = model(l.sender.chains);
             m["bands"]["1202"][5][1] = nullptr;
             replace_file(l.dir.path + "/model.json", m.dump());
         },
         4, 0, gnss_rec::KIND_NO_REFERENCE},
        {"no X input left",
         [](Lab& l) {
             l.config["left_out_inputs"] = json::array();
             for (int e = 0; e < 64; ++e)
                 l.config["left_out_inputs"].push_back(e);
         },
         4, 4, gnss_rec::KIND_NO_REFERENCE},
        {"a late clock", [](Lab& l) { l.lag = 301; }, 1, 1, gnss_rec::KIND_DOUBTFUL},
        {"nothing at all",
         [](Lab& l) {
             l.lag = 301;
             unlink((l.dir.path + "/dirs.bin").c_str());
             unlink((l.dir.path + "/model.json").c_str());
             l.sender.run = [](int, int, int64_t) { return 1; };
         },
         1 | 4 | 8, 1 | 4, gnss_rec::KIND_DOUBTFUL},
    };
    for (const auto& c : cases) {
        BOOST_TEST_CONTEXT(c.what) {
            Lab lab;
            c.make(lab);
            lab.feed(0, 96);
            const Got g = lab.finish();
            BOOST_REQUIRE_EQUAL(g.rows.size(), w.rows.size());
            for (const GotRow& r : g.rows) {
                const int flags = r.src.chain == "gw_1202" ? c.flags : c.flags_other;
                BOOST_CHECK_EQUAL(r.flags, flags);
                BOOST_CHECK_EQUAL(r.parts, flags ? 0 : 3);
                BOOST_CHECK_EQUAL(r.ref_id != 0, flags == 0);
                const bool directed = !(flags & 3);
                BOOST_CHECK_EQUAL(r.table_id != 0, directed);
                BOOST_CHECK_EQUAL(r.catnum != 0, directed);
                BOOST_CHECK_EQUAL(r.dir_src != 0, directed);
                if (!directed)
                    BOOST_CHECK(r.u[0] == 0 && r.u[1] == 0 && r.u[2] == 0 && r.dir_rec == 0);
                const GotRow same = only(w, [&](const GotRow& a) {
                    return a.src.chain == r.src.chain && a.prn == r.prn;
                });
                if (std::string(c.what) != "nothing at all")
                    check_same_power(r, same);
                else
                    BOOST_CHECK(r.power == same.power);
            }
            BOOST_CHECK_EQUAL(lab.sum->counters().chains.at("gw_1202").records[c.kind], 2 * 96);
        }
    }
}

// New files are taken by the next window, never inside one, and a missing file is looked for again
// at every window.
BOOST_AUTO_TEST_CASE(files_that_change) {
    Lab lab;
    lab.feed(0, 40);
    lab.put_table(ID0 + 10000, 1e-7);
    lab.put_model(0.5);
    lab.feed(40, 96 + 40);
    unlink((lab.dir.path + "/dirs.bin").c_str());
    unlink((lab.dir.path + "/model.json").c_str());
    lab.feed(96 + 40, 2 * 96 + 40);
    replace_file(lab.dir.path + "/dirs.bin", "GNSSDIRS and then nothing");
    replace_file(lab.dir.path + "/model.json", "{}");
    lab.feed(2 * 96 + 40, 3 * 96 + 40);
    lab.put_table(ID0 + 20000, 2e-7);
    lab.put_model(1.0);
    lab.feed(3 * 96 + 40, 5 * 96);
    const Got g = lab.finish();
    BOOST_REQUIRE_EQUAL(g.rows.size(), 5 * 4);
    // What is gone or damaged leaves the last good one in use.
    const int64_t table[5] = {0, 10000, 10000, 10000, 20000};
    std::map<int64_t, uint32_t> ids;
    for (const GotRow& r : g.rows) {
        const size_t i = (size_t)((r.start - FIRST) / W);
        BOOST_CHECK_EQUAL(r.n_rec(), 96);
        BOOST_CHECK_EQUAL(r.flags, 0);
        BOOST_CHECK_EQUAL(r.table_id, ID0 + table[i]);
        Satellite s = *truth(lab.sender.chains, r).sat;
        s.az += (double)table[i] * 1e-11;
        double u[3], du[3];
        s.direction(UTC0 + (double)(r.start + r.dir_rec * L + L / 2) / FS, u, du);
        for (int k = 0; k < 2; ++k)
            BOOST_CHECK_SMALL(r.u[k] - u[k], 8e-9);
        if (r.src.chain == "gw_1202") {
            BOOST_CHECK(ids.emplace(table[i], r.ref_id).first->second == r.ref_id);
            const cd g0 = g.refs.at(r.ref_id).g[0];
            BOOST_CHECK_SMALL(std::arg(g0 / lab.sender.chains[0].g[0]) - (double)table[i] / 20000,
                              1e-6);
        }
        // The array's phase is that of the inputs less that of g.
        BOOST_CHECK_LT(wrong_d(lab.sender.chains, r, (double)table[i] / 20000), 1e-3);
    }
    BOOST_CHECK(ids.size() == 3 && ids[0] != ids[10000] && ids[10000] != ids[20000]);
    // One warning for a thing that is wrong.
    BOOST_CHECK_EQUAL(lab.warned("cannot find " + lab.dir.path + "/model.json"), 1);
    BOOST_CHECK_EQUAL(lab.warned("is damaged"), 1);

    // A model that comes late.
    Lab late;
    unlink((late.dir.path + "/model.json").c_str());
    late.feed(0, 40);
    late.put_model();
    late.feed(40, 2 * 96);
    const Got l = late.finish();
    for (const GotRow& r : l.rows)
        BOOST_CHECK_EQUAL(r.flags, r.start == FIRST ? 4 : 0);
}

// Lost frames only lower the counts, and a start inside a window is no different.
BOOST_AUTO_TEST_CASE(lost_frames) {
    const auto lost = [](int64_t rec) { return rec < 12 || (rec >= 40 && rec < 52) || rec == 92; };
    Lab lab, dark;
    for (int64_t rec = 0; rec < 96; rec += 4) {
        if (!lost(rec))
            lab.give(lab.sender.frame(100 + (uint64_t)rec / 4, rec));
    }
    dark.sender.run = [&](int, int, int64_t rec) { return lost(rec / 4 * 4) ? 0 : 3; };
    dark.feed(0, 96);
    const Got a = lab.finish(), b = dark.finish();
    check_same(a, b);
    BOOST_REQUIRE_EQUAL(a.rows.size(), 4);
    for (const GotRow& r : a.rows) {
        BOOST_CHECK_EQUAL(r.n_wiped, 96 - 12 - 12 - 4);
        BOOST_CHECK_EQUAL(r.tone_sample, FIRST + 12 * L + L / 2);
        // Records 40 to 51 are missing; 52 is nearer to the middle, 47.5, than 39.
        BOOST_CHECK_EQUAL(r.dir_rec, 52);
        for (int k = 0; k < 96; ++k)
            BOOST_CHECK_EQUAL(r.rec[(size_t)k] != 0, !lost(k / 4 * 4));
        BOOST_CHECK_LT(wrong_d(lab.sender.chains, r), 1e-3);
        BOOST_CHECK_LT(wrong_phase(lab.sender.chains, r), 1e-3);
    }
    BOOST_REQUIRE(a.halves.size() == 1 && b.halves.size() == 1);
    BOOST_CHECK(a.halves[0].n_received == 68 && b.halves[0].n_received == 96);
    BOOST_CHECK(a.halves[0].frame_first == 103 && a.halves[0].frame_last == 122);
}

// A row of twelve windows is the sum of twelve rows of one.
BOOST_AUTO_TEST_CASE(twelve_windows) {
    std::vector<Chain> chains = two_chains();
    for (Chain& c : chains)
        c.slots[0].rate = c.slots[1].rate = -5;
    Lab one(chains), twelve(chains);
    for (const char* c : {"gw_1202", "cs_1176"})
        twelve.config["chains"][c]["n_win"] = 12;
    twelve.config["chains"]["cs_1176"]["phase"] = false;
    for (Lab* l : {&one, &twelve}) {
        l->sender.run = [](int c, int s, int64_t rec) {
            return (rec * 7 + c + s) % 11 == 0 ? 0 : 3;
        };
        l->feed(-8, 12 * 96 + 8);
    }
    const Got a = one.finish(), b = twelve.finish();
    for (const GotRow& r : b.rows) {
        if (r.start != FIRST)
            continue;
        BOOST_CHECK_EQUAL(r.src.n_win, 12);
        BOOST_CHECK_EQUAL(r.rec.size(), 12 * 96);
        BOOST_CHECK_EQUAL(r.parts, r.src.chain == "gw_1202" ? 3 : 1);
        std::vector<double> power(r.power.size()), q(r.q.size()), energy(r.energy.size());
        std::vector<cd> d(r.d.size());
        std::vector<int64_t> n(r.n.size());
        int n_rec = 0;
        for (const GotRow& s : a.rows) {
            if (s.src.chain != r.src.chain || s.prn != r.prn || s.start < FIRST
                || s.start >= FIRST + 12 * W)
                continue;
            n_rec += s.n_rec();
            for (size_t i = 0; i < d.size(); ++i) {
                d[i] += cd(s.d[i]);
                power[i] += s.power[i];
            }
            for (size_t i = 0; i < q.size(); ++i) {
                q[i] += s.q[i];
                energy[i] += s.energy[i];
                n[i] += s.n[i];
            }
        }
        BOOST_CHECK_EQUAL(n_rec, r.n_rec());
        BOOST_CHECK(n == r.n);
        const std::vector<double> z(power.size()), z2(q.size());
        const std::vector<cd> z3(d.size());
        BOOST_CHECK_LT(sum_error(power, z, std::vector<double>(r.power.begin(), r.power.end())),
                       1e-6);
        BOOST_CHECK_LT(sum_error(q, z2, r.q), 1e-6);
        BOOST_CHECK_LT(sum_error(energy, z2, r.energy), 1e-6);
        BOOST_CHECK_LT(sum_error(d, z3, std::vector<cd>(r.d.begin(), r.d.end())), 1e-6);
        BOOST_CHECK_LT(wrong_d(chains, r), 1e-3);
        if (r.parts & 2)
            BOOST_CHECK_LT(wrong_phase(chains, r), 1e-3);
    }
    // The windows before and after are there too, and HalfRows are always of one window.
    BOOST_CHECK_EQUAL(b.rows.size(), 4 * 3);
    BOOST_CHECK_EQUAL(b.halves.size(), 14);
    BOOST_CHECK_EQUAL(a.rows.size(), 4 * 14);
}

// What begins a new epoch: open rows are written and later ones have another source.
BOOST_AUTO_TEST_CASE(epochs) {
    const auto sources = [](const Got& g) {
        std::set<std::tuple<double, double, int64_t, uint32_t>> s;
        for (const GotRow& r : g.rows)
            s.insert({r.src.start_utc, r.src.utc0, r.src.first_sample, r.src.flags & 2});
        return s;
    };
    { // The sender starts again.
        Lab lab;
        lab.feed(0, 40);
        lab.sender.start_utc += 30;
        lab.next_frame = 0;
        lab.feed(40, 96);
        const Got g = lab.finish();
        BOOST_CHECK_EQUAL(g.rows.size(), 8);
        BOOST_CHECK_EQUAL(sources(g).size(), 2);
        for (const GotRow& r : g.rows) {
            BOOST_CHECK_EQUAL(r.n_rec(), r.src.first_sample == FIRST ? 40 : 56);
            BOOST_CHECK_EQUAL(r.flags, 0);
        }
        BOOST_CHECK_EQUAL(g.halves.size(), 2);
        BOOST_CHECK_EQUAL(lab.sum->counters().epochs, 1);
        BOOST_CHECK_EQUAL(lab.warned("new epoch"), 1);
    }
    { // The sample count goes back a little and utc0 stays: no check of the clock sees it.
        Lab lab;
        lab.feed(0, 40);
        const int64_t back = 96 * L;
        const auto step = [&] {
            // The same sky, under smaller sample numbers.
            lab.sender.sky_shift = back;
        };
        step();
        lab.feed(40 - 96, 60 - 96);
        lab.feed(60 - 96, 0);
        const auto& c = lab.sum->counters();
        BOOST_CHECK_EQUAL(c.epochs, 1);
        BOOST_CHECK_EQUAL(c.chains.at("gw_1202").records[gnss_rec::KIND_DOUBTFUL], 2 * 56);
        // The sender starts again with the right UTC.
        lab.sender.utc0 = UTC0 + (double)back / FS;
        lab.sender.start_utc += 100;
        lab.next_frame = 0;
        lab.feed(0, 20);
        BOOST_CHECK_EQUAL(c.epochs, 2);
        const Got g = lab.finish();
        BOOST_CHECK_EQUAL(sources(g).size(), 3);
        BOOST_REQUIRE_EQUAL(g.rows.size(), 12);
        for (const GotRow& r : g.rows) {
            const bool stepped = r.src.flags & 2;
            BOOST_CHECK_EQUAL(r.flags, stepped ? 1 : 0);
            BOOST_CHECK_EQUAL(r.n_rec(), stepped ? 56 : r.src.utc0 == UTC0 ? 40 : 20);
            if (!stepped)
                BOOST_CHECK_LT(wrong_d(lab.sender.chains, r), 1e-3);
        }
        BOOST_REQUIRE_EQUAL(g.halves.size(), 3);
        BOOST_CHECK(g.halves[0].flags == 0 && g.halves[1].flags == 1 && g.halves[2].flags == 0);
    }
    { // utc0 alone changes.
        Lab lab;
        lab.feed(0, 40);
        lab.sender.utc0 += 1e-3;
        lab.feed(40, 96);
        const Got g = lab.finish();
        BOOST_CHECK_EQUAL(sources(g).size(), 2);
        BOOST_CHECK_EQUAL(g.rows.size(), 8);
        for (const GotRow& r : g.rows)
            BOOST_CHECK_EQUAL(r.flags, 0);
    }
    { // The channels of a chain change; the doubt of a step back before stays.
        Lab lab;
        lab.feed(0, 8);
        lab.feed(4, 8);
        lab.sender.chains[1].freq_id[0] += 16;
        lab.feed(8, 96);
        const Got g = lab.finish();
        BOOST_CHECK_EQUAL(lab.sum->counters().epochs, 2);
        BOOST_REQUIRE_EQUAL(g.rows.size(), 12);
        for (const GotRow& r : g.rows)
            if (r.n_rec() == 88) {
                BOOST_CHECK_EQUAL(r.flags, 1);
                BOOST_CHECK(r.src.freq_id == lab.sender.chains[r.src.chain == "cs_1176"].freq_id);
            }
    }
    { // A repeated frame changes nothing.
        Lab once, twice;
        once.feed(0, 96);
        for (int64_t rec = 0; rec < 96; rec += 4) {
            twice.give(twice.sender.frame((uint64_t)rec / 4, rec));
            twice.give(twice.sender.frame((uint64_t)rec / 4, rec));
            if (rec >= 8)
                twice.give(twice.sender.frame((uint64_t)rec / 4 - 2, rec - 8));
        }
        const Got a = once.finish(), b = twice.finish();
        check_same(a, b);
        BOOST_CHECK_EQUAL(b.halves[0].n_received, 96);
        BOOST_CHECK_EQUAL(twice.sum->counters().repeated, 24 + 22);
        BOOST_CHECK_EQUAL(twice.sum->counters().epochs, 0);
    }
}

// The time is doubted outside -5 s to 300 s of this host's clock, unless the check is off.
BOOST_AUTO_TEST_CASE(the_clock) {
    const double weeks = 1024 * 7 * 86400.0;
    for (const double lag : {299.0, 301.0, -4.0, -6.0, weeks, -weeks})
        for (const bool check : {true, false}) {
            BOOST_TEST_CONTEXT("lag " << lag << ", check " << check) {
                Lab lab;
                lab.lag = lag;
                lab.config["check_clock"] = check;
                lab.feed(0, 8);
                const Got g = lab.finish();
                BOOST_REQUIRE_EQUAL(g.rows.size(), 4);
                const bool bad = check && lag != 299 && lag != -4;
                for (const GotRow& r : g.rows)
                    BOOST_CHECK_EQUAL(r.flags, bad ? 1 : 0);
                BOOST_REQUIRE_EQUAL(g.halves.size(), 1);
                BOOST_CHECK_EQUAL(g.halves[0].flags, bad ? 1 : 0);
                BOOST_CHECK_CLOSE(g.halves[0].lag_s, (float)lag, 0.01);
                BOOST_CHECK_EQUAL(lab.warned("doubtful"), bad);
            }
        }
    // Without a UTC of sample 0 there is no time, checked or not.
    Lab lab;
    lab.config["check_clock"] = false;
    lab.sender.utc0 = 0;
    lab.feed(0, 4);
    for (const GotRow& r : lab.finish().rows)
        BOOST_CHECK_EQUAL(r.flags, 1);
}

// Two satellites with one code, one after the other: the catalogue number keeps them apart.
BOOST_AUTO_TEST_CASE(two_satellites_with_one_code) {
    std::vector<Chain> chains = {two_chains()[0]};
    Satellite a = chains[0].slots[0], b = a;
    b.catnum = 67099;
    b.az = 2.5;
    // The first is in the table up to 0.6 s, the second from 0.4 s on, as if a had set; between
    // them the higher one counts. Both are 80 deg high at the start and leave it alike.
    a.t1 = 0;
    a.t0 = -400;
    b.t0 = 0;
    chains[0].slots = {a, b};
    Lab lab(chains);
    // The slot follows the first satellite before T_FIRST and the second after it.
    lab.sender.run = [](int, int s, int64_t rec) { return (rec < 0) == (s == 0) ? 3 : 0; };
    lab.feed(-48, 48);
    const Got g = lab.finish();
    BOOST_REQUIRE_EQUAL(g.rows.size(), 2);
    for (const GotRow& r : g.rows) {
        BOOST_CHECK_EQUAL(r.catnum, r.start < FIRST ? 67001 : 67099);
        BOOST_CHECK_LT(wrong_d(chains, r), 1e-3);
    }
    // And inside one window, by a table in which the change comes there.
    chains[0].slots[0].t0 = -399.5;
    chains[0].slots[0].t1 = 40.5;
    chains[0].slots[1].t0 = 41;
    Lab in(chains);
    const auto rec_of = [](double t) { return (int64_t)(t * FS / (double)L); };
    const int64_t window = rec_of(40.5) / 96 * 96;
    in.sender.run = [&](int, int s, int64_t rec) {
        return s == 0 ? (rec < rec_of(40.5) - 1 ? 3 : 0) : (rec > rec_of(41) ? 3 : 0);
    };
    in.feed(window, window + 96);
    const Got h = in.finish();
    BOOST_REQUIRE_EQUAL(h.rows.size(), 2);
    for (size_t i = 0; i < 2; ++i) {
        BOOST_CHECK_EQUAL(h.rows[i].start, FIRST + window * L);
        BOOST_CHECK_EQUAL(h.rows[i].catnum, i ? 67099 : 67001);
        BOOST_CHECK_LT(wrong_d(chains, h.rows[i]), 1e-3);
    }
}

// The same satellite in two slots: the second record for a place is left out, and a row does not
// depend on the slot.
BOOST_AUTO_TEST_CASE(two_slots_with_one_satellite) {
    std::vector<Chain> chains = two_chains();
    chains[0].slots[1] = chains[0].slots[0];
    Lab lab(chains);
    lab.sender.run = [](int c, int s, int64_t rec) {
        return c == 1 ? 0 : s == 0 ? (rec < 60 ? 3 : 0) : (rec >= 50 ? 3 : 0);
    };
    lab.feed(0, 96);
    const Got g = lab.finish();
    BOOST_REQUIRE_EQUAL(g.rows.size(), 1);
    BOOST_CHECK(g.rows[0].n_wiped == 96 && g.rows[0].n[0] == 96);
    BOOST_CHECK_LT(wrong_d(chains, g.rows[0]), 1e-3);
    const auto& n = lab.sum->counters().chains.at("gw_1202").records;
    BOOST_CHECK(n[gnss_rec::KIND_SKIPPED] == 10 && n[gnss_rec::KIND_COMPLEX] == 96);
}

// A record without a carrier phase is left out and counted, and a channel without energy or cover
// leaves zeros.
BOOST_AUTO_TEST_CASE(records_and_channels_left_out) {
    Lab lab;
    lab.sender.touch = [](gnss_gpu::PrnCtl& k, int, int s, int64_t rec) {
        if (s == 0 && rec % 10 == 3)
            k.ang0 = std::numeric_limits<double>::quiet_NaN();
    };
    for (int64_t rec = 0; rec < 96; rec += 4) {
        auto f = lab.sender.frame(lab.next_frame++, rec);
        auto* h = (gnss_rec::StreamHeader*)f.data();
        for (uint32_t k = 0; k < h->n_cell; ++k) {
            auto& cell = ((gnss_rec::StreamCell*)(f.data() + h->off_cell))[k];
            if (cell.chan == 1)
                cell.energy = rec % 8 ? 0 : -1;
        }
        lab.give(f);
    }
    const Got g = lab.finish();
    BOOST_REQUIRE_EQUAL(g.rows.size(), 4);
    for (const GotRow& r : g.rows) {
        const int n = r.slot == 0 ? 86 : 96;
        BOOST_CHECK_EQUAL(r.n_wiped, n);
        BOOST_CHECK(r.n[0] == n && r.n[1] == 0);
        BOOST_CHECK(r.energy[1] == 0 && r.q[1] == 0 && r.z_scale[1] == 0);
        for (size_t e = 0; e < 128; ++e)
            BOOST_CHECK(r.power[128 + e] == 0 && r.d[128 + e] == std::complex<float>(0, 0));
        for (size_t k = 0; k < 96; ++k)
            BOOST_CHECK(r.z[k * r.src.n_chan + 1] == cd(0, 0));
    }
    BOOST_CHECK_EQUAL(lab.sum->counters().chains.at("cs_1176").records[gnss_rec::KIND_SKIPPED], 10);
}

// Halves are kept apart, and one that falls silent has its rows written after close_after_s.
BOOST_AUTO_TEST_CASE(a_half_that_falls_silent) {
    Lab lab;
    Sender other = lab.sender;
    other.half = 1;
    other.chains[0].freq_id = {6150, 6166, 6182};
    for (int64_t rec = 0; rec < 40; rec += 4) {
        lab.give(lab.sender.frame((uint64_t)rec / 4, rec));
        lab.give(other.frame((uint64_t)rec / 4 + 9, rec));
    }
    const double last = lab.clock;
    const std::string out = lab.dir.path + "/sums";
    // The first half goes on for a little.
    for (int64_t rec = 40; rec < 60; rec += 4)
        lab.give(lab.sender.frame((uint64_t)rec / 4, rec));
    lab.sums().tick(last + 119);
    BOOST_CHECK_EQUAL(read_all(out, ".part").rows.size(), 0);
    lab.sums().tick(last + 120);
    Got g = read_all(out, ".part");
    BOOST_CHECK_EQUAL(g.rows.size(), 4);
    BOOST_REQUIRE_EQUAL(g.halves.size(), 1);
    BOOST_CHECK(g.halves[0].src.half == 1 && g.halves[0].n_received == 40);
    for (const GotRow& r : g.rows)
        BOOST_CHECK(r.src.half == 1 && r.n_rec() == 40);
    BOOST_CHECK_EQUAL(lab.warned("cx19/1: silent"), 1);
    // The rows of the half that is still open come at the stop.
    lab.clock = last + 121;
    g = lab.finish();
    BOOST_CHECK_EQUAL(g.rows.size(), 8);
    BOOST_CHECK_EQUAL(g.halves.size(), 2);
    BOOST_CHECK_EQUAL(files(out, ".part").size(), 0);
}

namespace {

/// Files on a disk whose room the test sets.
struct SmallDisk : RecFile {
    SmallDisk(RecFile::Setup s, const double* gb) : RecFile(std::move(s)), _gb(gb) {}
    double free_gb() const override {
        return *_gb;
    }
    const double* _gb;
};

} // namespace

BOOST_AUTO_TEST_CASE(the_files) {
    // A new file at every multiple of file_s, here 2 s; each stands on its own.
    Lab lab;
    lab.config["file_s"] = 2;
    lab.feed(0, 5 * 96);
    Got g = lab.finish();
    const std::string out = lab.dir.path + "/sums";
    const std::vector<std::string> names = files(out);
    BOOST_CHECK_EQUAL(names.size(), 3);
    BOOST_CHECK_EQUAL(files(out, ".part").size(), 0);
    BOOST_CHECK_EQUAL(g.rows.size(), 20);
    BOOST_CHECK_EQUAL(lab.sum->counters().chains.at("gw_1202").rows, 10);
    uint64_t bytes = 0;
    for (const std::string& name : names) {
        const std::vector<uint8_t> b = file_bytes(name);
        bytes += b.size();
        Got one;
        read_blocks(b.data(), b.size(), one);
        BOOST_CHECK(!one.cut && one.rows.size() > 0 && one.refs.size() == 2);
        // The name is the time it was opened.
        const time_t t = (time_t)std::floor(one.t_open);
        char want[64];
        std::strftime(want, sizeof(want), "/%Y%m%d/rec_%Y%m%dT%H%M%SZ.grd", gmtime(&t));
        BOOST_CHECK_EQUAL(name, out + want);
        BOOST_CHECK_CLOSE(std::floor(one.t_open / 2) * 2, one.t_open, 1e-6);
        // Cut anywhere, the whole blocks before the cut can be read.
        for (size_t n = 0; n < b.size(); n += n < 6000 ? 1 : 997) {
            Got part;
            read_blocks(b.data(), n, part);
            const size_t whole = (size_t)std::count_if(one.ends.begin(), one.ends.end(),
                                                       [&](size_t e) { return e <= n; });
            BOOST_REQUIRE_EQUAL(part.ends.size(), whole);
            BOOST_REQUIRE_EQUAL(part.cut, n != one.head_bytes && !(whole && part.ends.back() == n));
        }
    }
    BOOST_CHECK_EQUAL(bytes, lab.sum->file().bytes());

    // A name that is taken: the next second.
    Lab again;
    again.lag = lab.lag;
    std::filesystem::create_directories(again.dir.path + "/sums");
    std::filesystem::copy(out, again.dir.path + "/sums", std::filesystem::copy_options::recursive);
    // And a file left behind by a process that died.
    std::filesystem::rename(files(again.dir.path + "/sums")[2],
                            files(again.dir.path + "/sums")[2] + ".part");
    BOOST_CHECK_EQUAL(files(again.dir.path + "/sums", ".part").size(), 1);
    again.sums();
    BOOST_CHECK_EQUAL(files(again.dir.path + "/sums", ".part").size(), 0);
    BOOST_CHECK_EQUAL(files(again.dir.path + "/sums").size(), 3);
    BOOST_CHECK_EQUAL(again.warned("left open"), 1);
    again.feed(0, 96);
    g = again.finish();
    BOOST_CHECK_EQUAL(files(again.dir.path + "/sums").size(), 4);
    BOOST_CHECK_EQUAL(g.rows.size(), 24);
}

// The files below a base_dir belong to one process at a time: the open file of one that lives looks
// like one that was left behind.
BOOST_AUTO_TEST_CASE(a_second_process) {
    Lab lab;
    lab.feed(0, 96 + 4);
    const std::string out = lab.dir.path + "/sums";
    const std::vector<std::string> open = files(out, ".part");
    BOOST_REQUIRE_EQUAL(open.size(), 1);
    const auto second = [&] {
        return RecSum(SumConfig::read(lab.config), "testcode", [](bool, const std::string&) {});
    };
    BOOST_CHECK_EXCEPTION(second(), std::invalid_argument, [](const std::invalid_argument& e) {
        return std::string(e.what()).find("another process") == 0;
    });
    BOOST_CHECK(files(out, ".part") == open);
    lab.feed(96 + 4, 2 * 96);
    BOOST_CHECK_EQUAL(lab.finish().rows.size(), 8);
    // When the first one is gone, the next may start.
    lab.sum.reset();
    BOOST_CHECK_NO_THROW(second());
}

BOOST_AUTO_TEST_CASE(a_disk_that_is_full) {
    Lab lab;
    lab.config["min_free_gb"] = 1000;
    double gb = 1001;
    lab.sum = std::make_unique<RecSum>(
        SumConfig::read(lab.config), "testcode",
        [&](bool warning, const std::string& what) {
            if (warning)
                lab.warnings.push_back(what);
        },
        [&](RecFile::Setup s) { return std::make_unique<SmallDisk>(std::move(s), &gb); });
    const std::string out = lab.dir.path + "/sums";
    lab.feed(0, 2 * 96 + 4);
    BOOST_CHECK_EQUAL(read_all(out, ".part").rows.size(), 8);
    gb = 999;
    // Looked at once a minute.
    lab.sum->tick(lab.clock + 50);
    BOOST_CHECK_EQUAL(files(out, ".part").size(), 1);
    lab.sum->tick(lab.clock + 62);
    BOOST_CHECK_EQUAL(files(out, ".part").size(), 0);
    BOOST_CHECK_EQUAL(files(out).size(), 1);
    BOOST_CHECK(!lab.sum->file().problem().empty());
    BOOST_CHECK_EQUAL(lab.warned("less than 1000 GB free"), 1);
    const int64_t later = (int64_t)(62 / (L / FS)) / 96 * 96;
    lab.feed(later, later + 96 + 4);
    BOOST_CHECK_EQUAL(lab.sum->counters().rows_lost, 2 * 5);
    gb = 2000;
    lab.feed(later + 100, later + 2 * 96 + 4);
    BOOST_CHECK_EQUAL(lab.sum->counters().rows_lost, 3 * 5);
    const int64_t end = later + (int64_t)(62 / (L / FS)) / 96 * 96;
    lab.feed(end, end + 96 + 4);
    BOOST_CHECK_EQUAL(lab.sum->counters().rows_lost, 3 * 5);
    BOOST_CHECK(lab.sum->file().problem().empty());
    lab.finish();
    BOOST_CHECK_EQUAL(files(out).size(), 2);
}

BOOST_AUTO_TEST_CASE(a_write_that_fails) {
    Lab lab;
    std::signal(SIGXFSZ, SIG_IGN);
    const std::string out = lab.dir.path + "/sums";
    lab.feed(0, 96 + 4);
    const size_t before = file_bytes(files(out, ".part").at(0)).size();
    rlimit old;
    getrlimit(RLIMIT_FSIZE, &old);
    rlimit tight = old;
    tight.rlim_cur = before + 5000;
    setrlimit(RLIMIT_FSIZE, &tight);
    lab.feed(100, 2 * 96 + 4);
    setrlimit(RLIMIT_FSIZE, &old);
    BOOST_CHECK_GT(lab.sum->counters().rows_lost, 0);
    BOOST_CHECK_EQUAL(lab.warned("cannot write"), 1);
    BOOST_CHECK_EQUAL(files(out, ".part").size(), 0);
    // What was written before can be read; the file ends inside a block.
    Got g = read_all(out);
    BOOST_CHECK_EQUAL(g.rows.size(), 4);
    BOOST_CHECK(g.cut);
    BOOST_CHECK_EQUAL(file_bytes(files(out)[0]).size(), before + 5000);
    const int64_t later = 2 * 96 + (int64_t)(62 / (L / FS)) / 96 * 96;
    lab.feed(later, later + 96);
    g = lab.finish();
    BOOST_CHECK_EQUAL(files(out).size(), 2);
    // The rows open at the failure closed after the new file was opened.
    BOOST_CHECK_EQUAL(g.rows.size(), 4 + 4 + 4);
}

// A bad config or no positions: the constructor says so. Nothing else is fatal.
BOOST_AUTO_TEST_CASE(a_bad_config) {
    const auto refused = [](const std::function<void(json&)>& spoil) {
        Lab lab;
        spoil(lab.config);
        try {
            lab.sums();
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    BOOST_CHECK(!refused([](json&) {}));
    BOOST_CHECK(refused([](json& j) { j.erase("chains"); }));
    BOOST_CHECK(refused([](json& j) { j.erase("model_file"); }));
    BOOST_CHECK(refused([](json& j) { j["chains"]["gw_1202"].erase("model_key"); }));
    BOOST_CHECK(refused([](json& j) { j["chains"]["gw_1202"]["need_signs"] = true; }));
    BOOST_CHECK(refused([](json& j) { j["chains"]["gw_1202"]["n_win"] = 0; }));
    BOOST_CHECK(refused([](json& j) { j["left_out_inputs"] = {128}; }));
    BOOST_CHECK(refused([](json& j) { j["positions_file"] = "/nowhere"; }));
    BOOST_CHECK(refused([](json& j) { j["positions_file"] = j["model_file"]; }));
    BOOST_CHECK(!refused([](json& j) { j["model_file"] = "/nowhere"; }));
    BOOST_CHECK(!refused([](json& j) { j["base_dir"] = "/proc/nowhere"; }));
}

// Damaged frames are refused and counted, and leave no trace in the rows.
BOOST_AUTO_TEST_CASE(damaged_frames) {
    using gnss_rec::StreamHeader;
    const std::function<void(std::vector<uint8_t>&, StreamHeader&)> spoil[] = {
        [](auto&, StreamHeader& h) { h.magic = 0; },
        [](auto&, StreamHeader& h) { h.version = 2; },
        [](auto&, StreamHeader& h) { h.bytes += 1; },
        [](auto&, StreamHeader& h) { h.n_row += 1; },
        [](auto&, StreamHeader& h) { h.off_cell += 8; },
        [](auto&, StreamHeader& h) { h.fft_len = 8192; },
        [](auto&, StreamHeader& h) { h.hops_per_record = 1024; },
        [](auto&, StreamHeader& h) { h.sample_rate = 1.6e9; },
        [](auto&, StreamHeader& h) { h.n_rec = 0; },
        [](auto&, StreamHeader& h) { h.n_rec = 1000; },
        [](auto&, StreamHeader& h) { h.lanes = 0; },
        [](auto&, StreamHeader& h) { h.utc0 = std::numeric_limits<double>::quiet_NaN(); },
        [](auto&, StreamHeader& h) { h.start_utc = std::numeric_limits<double>::infinity(); },
        [](auto&, StreamHeader& h) { h.seq0 = -L; },
        [](auto&, StreamHeader& h) { h.seq0 += L; },
        [](auto&, StreamHeader& h) { h.node[1] = '\n'; },
        [](auto&, StreamHeader& h) { h.node[0] = 0; },
        [](auto& f, StreamHeader& h) {
            ((gnss_rec::StreamRow*)(f.data() + h.off_row))[3].window_start += 1;
        },
        [](auto& f, StreamHeader& h) {
            ((gnss_rec::StreamCell*)(f.data() + h.off_cell))[3].chan = 60;
        },
        [](auto& f, StreamHeader& h) {
            ((gnss_rec::StreamChain*)(f.data() + h.off_chain))[1].n_chan = 65;
        },
        // Two chains of one name.
        [](auto& f, StreamHeader& h) {
            auto* c = (gnss_rec::StreamChain*)(f.data() + h.off_chain);
            std::memcpy(c[1].name, c[0].name, sizeof(c[0].name));
        },
        [](auto& f, StreamHeader&) { f.resize(100); },
        [](auto& f, StreamHeader&) { f.resize(f.size() - 1); },
        // What was not sent of a frame is zero.
        [](auto& f, StreamHeader&) { std::fill(f.end() - 512, f.end(), 0); },
        [](auto& f, StreamHeader& h) {
            std::fill(f.begin() + h.off_value + (f.size() - h.off_value) / 2, f.end(), 0);
        },
    };
    Lab good, bad;
    good.feed(0, 96);
    size_t n = 0;
    for (int64_t rec = 0; rec < 96; rec += 4) {
        for (int k = 0; k < 2; ++k, ++n) {
            auto f = bad.sender.frame((uint64_t)rec / 4, rec);
            spoil[n % std::size(spoil)](f, *(StreamHeader*)f.data());
            const std::vector<uint8_t> exact(f.begin(), f.end());
            bad.sums().frame(exact.data(), exact.size(), T_FIRST + 1);
            BOOST_CHECK_EQUAL(bad.sum->counters().refused, n + 1);
        }
        bad.give(bad.sender.frame((uint64_t)rec / 4, rec));
    }
    BOOST_CHECK_GE(n, std::size(spoil));
    BOOST_CHECK_EQUAL(bad.sum->counters().epochs, 0);
    check_same(good.finish(), bad.finish());
}

// A channel without data is not a frame whose end is missing.
BOOST_AUTO_TEST_CASE(a_channel_without_data) {
    Lab lab;
    for (int64_t rec = 0; rec < 96; rec += 4) {
        auto f = lab.sender.frame(lab.next_frame++, rec);
        const auto* h = (const gnss_rec::StreamHeader*)f.data();
        for (uint32_t k = 0; k < h->n_cell; ++k)
            if (gnss_rec::cells(f.data())[k].chan == 1)
                std::memset(f.data() + h->off_value + k * 512, 0, 512);
        lab.give(f);
    }
    const Got g = lab.finish();
    BOOST_CHECK_EQUAL(lab.sum->counters().refused, 0);
    BOOST_CHECK_EQUAL(lab.sum->counters().used, 24);
    BOOST_REQUIRE_EQUAL(g.rows.size(), 4);
    for (const GotRow& r : g.rows)
        for (size_t e = 0; e < 128; ++e)
            BOOST_CHECK(r.power[e] > 0 && r.power[128 + e] == 0);
}

// A slot whose replica was empty in the first record of the frame has the scale 0, and zeros in all
// its records, also where the replica has energy later. That is no frame whose end is missing.
BOOST_AUTO_TEST_CASE(a_slot_without_a_scale) {
    Lab lab, good;
    good.feed(0, 96);
    for (int64_t rec = 0; rec < 96; rec += 4) {
        auto f = lab.sender.frame(lab.next_frame++, rec);
        const auto* h = (const gnss_rec::StreamHeader*)f.data();
        const uint8_t* p = f.data();
        const uint16_t chain = gnss_rec::rows(p)[h->n_row - 1].chain;
        const uint16_t slot = gnss_rec::rows(p)[h->n_row - 1].slot;
        for (uint32_t i = 0; i < h->n_row; ++i) {
            const gnss_rec::StreamRow& r = gnss_rec::rows(p)[i];
            if (r.chain != chain || r.slot != slot)
                continue;
            for (uint32_t k = r.first_cell; k < r.first_cell + r.n_cell; ++k) {
                auto& c = ((gnss_rec::StreamCell*)(f.data() + h->off_cell))[k];
                c.scale = 0;
                if (r.rec == 0)
                    c.energy = 0;
                std::memset(f.data() + h->off_value + k * 512, 0, 512);
            }
        }
        lab.give(f);
    }
    const Got g = lab.finish(), all = good.finish();
    BOOST_CHECK_EQUAL(lab.sum->counters().refused, 0);
    BOOST_CHECK_EQUAL(lab.sum->counters().used, 24);
    const auto last = [](const GotRow& r) { return r.src.chain == "cs_1176" && r.prn == 9; };
    const GotRow r = only(g, last);
    BOOST_CHECK(std::all_of(r.power.begin(), r.power.end(), [](float p) { return p == 0; }));
    BOOST_CHECK(r.n == std::vector<int64_t>(r.src.n_chan, 72));
    BOOST_REQUIRE_EQUAL(g.rows.size(), all.rows.size());
    for (size_t i = 0; i < g.rows.size(); ++i)
        if (!last(g.rows[i]))
            check_same(g.rows[i], all.rows[i]);
}

// Nothing a frame can hold makes the sums leave their arrays, throw or stop (run it with
// -fsanitize=address,undefined).
BOOST_AUTO_TEST_CASE(random_bytes) {
    Lab lab;
    std::mt19937 rng(3);
    std::vector<std::vector<uint8_t>> frames;
    for (int64_t rec = 0; rec < 48; rec += 4)
        frames.push_back(lab.sender.frame((uint64_t)rec / 4, rec));
    RecSum& sum = lab.sums();
    uint64_t n = 0;
    for (int round = 0; round < 200; ++round)
        for (const auto& good : frames) {
            std::vector<uint8_t> f = good;
            auto* h = (gnss_rec::StreamHeader*)f.data();
            h->start_utc += round; // a damaged frame number lasts until the sender starts again
            h->seq0 += round * 48 * L;
            auto* row = (gnss_rec::StreamRow*)(f.data() + h->off_row);
            for (uint32_t i = 0; i < h->n_row; ++i)
                row[i].window_start += round * 48 * L;
            const size_t tables = h->off_value;
            // The tables matter; the values are any integers.
            for (unsigned k = 0; k < rng() % 6; ++k)
                f[rng() % (rng() % 4 ? tables : f.size())] = (uint8_t)rng();
            if (rng() % 16 == 0)
                f.resize(rng() % f.size());
            f.shrink_to_fit();
            sum.frame(f.data(), f.size(), T_FIRST + round * 48 * L / FS);
            ++n;
        }
    const auto& c = sum.counters();
    BOOST_CHECK_EQUAL(c.used + c.repeated + c.refused, n);
    BOOST_TEST_MESSAGE(c.used << " used, " << c.repeated << " repeated, " << c.refused
                              << " refused, " << c.epochs << " epochs");
    BOOST_CHECK_GT(c.used, 1000);
    BOOST_CHECK_GT(c.refused, 100);
    BOOST_CHECK(!sum.state(lab.clock).dump().empty());
    BOOST_CHECK(!lab.finish().cut);
}

// ---------------------------------------------------------------------------------------------
// The node's cube

namespace {

double now_s() {
    return 0.0;
}

/// The node's running phase of one slot, as gnss::RecordChain keeps it.
struct RunningPhase {
    double phi = 0, f_prev = 0;
    int64_t w_prev = 0;
    bool have = false;

    std::complex<double> turn(const gnss_gpu::PrnCtl& c, int64_t w) {
        if (c.reanchored == 1 || (c.reanchored == 3 && !have)) {
            phi = 0;
            have = false;
        } else if (c.reanchored == 3)
            phi = std::remainder(phi + 2.0 * M_PI * c.dcyc, 2.0 * M_PI);
        const double dt = (double)(w - w_prev) / FS;
        if (have && dt > 0) {
            phi += 2.0 * M_PI * 0.5 * (f_prev + c.f_nco) * dt;
            phi = std::remainder(phi, 2.0 * M_PI);
        }
        f_prev = c.f_nco;
        w_prev = w;
        have = true;
        return std::polar(1.0, -phi);
    }
};

} // namespace

// The same tiles through the record assembler with its beam cube on, and through the packer and the
// sums: the same power, energy and counts; and what the node makes of its running phase can be made
// from the frames.
BOOST_AUTO_TEST_CASE(the_nodes_cube) {
    using namespace gnss_rec_test;
    const Half half(small_chains());
    const int64_t hop0 = 96LL * HOPS * 500;
    std::vector<gnss_rec::PackChain> pack;
    for (int i = 0; i < (int)half.chains.size(); ++i) {
        gnss_rec::PackChain c;
        c.name = half.chains[(size_t)i].name;
        c.chain_id = i + 1;
        c.shape = half.shape(i);
        c.tag = half.tag(i);
        c.ctl_offset = half.ctl_offset[(size_t)i];
        c.max_chan = half.chains[(size_t)i].n_chan;
        c.fft_len = gnss_rec_test::FFT_LEN;
        for (int k = 0; k < c.max_chan; ++k)
            c.band.push_back(half.freq_id(i, k));
        pack.push_back(c);
    }
    gnss_rec::Packer packer(pack);
    BOOST_REQUIRE_EQUAL(packer.plan(half.coarse_freq), "");

    // The slots of the bands run always, late, early, never.
    const Runs runs = [](int chain, int slot, int rec) {
        return (chain + slot) % 4 == 0 || ((chain + slot) % 4 == 1 && rec >= 2)
               || ((chain + slot) % 4 == 2 && rec == 0);
    };
    const int n_frame = 25; // one window and the frame after it, which ends the cube's
    std::vector<std::vector<uint8_t>> ctl(n_frame), stream(n_frame);
    std::vector<std::vector<int32_t>> tiles(n_frame);
    Lab lab;
    lab.config["check_clock"] = false;
    lab.config["chains"] = json::object();
    for (const ChainDef& c : half.chains)
        lab.config["chains"][c.name] = {{"model_key", "none"}};
    for (int m = 0; m < n_frame; ++m) {
        const int64_t hop = hop0 + (int64_t)m * N_REC * HOPS;
        ctl[(size_t)m].resize(half.ctl_bytes);
        tiles[(size_t)m].resize(half.n_tile_values);
        half.write_ctl(ctl[(size_t)m].data(), hop, runs, (uint32_t)(100 + m));
        half.write_tiles(tiles[(size_t)m].data(), 300, (uint32_t)(200 + m));
        stream[(size_t)m].resize(packer.max_frame_bytes());
        gnss_rec::StreamHeader h{};
        std::strcpy(h.node, "cx43");
        h.sample_rate = FS;
        h.frame_no = (uint64_t)m;
        BOOST_REQUIRE_EQUAL(packer.pack(ctl[(size_t)m].data(), tiles[(size_t)m].data(),
                                        hop * gnss_rec_test::FFT_LEN, ~0ULL, h,
                                        stream[(size_t)m].data(), stream[(size_t)m].size()),
                            "");
        lab.sums().frame(stream[(size_t)m].data(), stream[(size_t)m].size(), T_FIRST);
    }
    const Got g = lab.finish();

    size_t n_cell = 0, coh_differ = 0;
    double worst = 0;
    for (int i = 0; i < (int)half.chains.size(); ++i) {
        const ChainDef& def = half.chains[(size_t)i];
        std::vector<int> prns, fids;
        for (int p = 0; p < def.n_prn; ++p)
            prns.push_back(p + 1);
        for (int k = 0; k < def.n_chan; ++k)
            fids.push_back(half.freq_id(i, k));
        kotekan::Config config;
        config.update_config(json{{"log_level", "WARN"},
                                  {"chain",
                                   {{"prns", prns},
                                    {"sample_rate", FS},
                                    {"n_elements", N_ELEM},
                                    {"channel_ids", fids},
                                    {"spectrum_window_samples", 4.0 * FS},
                                    {"beam_cube", true}}}});
        gnss::RecordChain chain(config, "/chain", std::string("chain_") + def.name,
                                gnss::ProjBoard::instance(), gnss::ChanPower::instance(), &now_s);
        BOOST_REQUIRE(chain.cube_on());
        std::vector<uint8_t> cube(gnss::cube_frame_bytes(def.n_prn, def.n_chan, N_ELEM));
        std::vector<float> rec((size_t)def.n_prn * gnss::record_stride(N_ELEM));
        bool ready = false;
        for (int m = 0; m < n_frame; ++m) {
            std::vector<uint8_t> epl(
                gnss_gpu::frame_bytes(def.n_prn, def.n_chan, gnss_gpu::ROWS_PLAIN, N_ELEM));
            half.shape(i).assemble("test", ctl[(size_t)m].data() + half.ctl_offset[(size_t)i],
                                   tiles[(size_t)m].data(), epl.data(), epl.size());
            chain.begin_frame(epl.data());
            for (int r = 0; r < N_REC; ++r) {
                chain.assemble_record(r, rec.data());
                if (chain.cube_window_ready() && !ready) {
                    BOOST_CHECK_EQUAL(chain.take_cube_window(cube.data()),
                                      hop0 * gnss_rec_test::FFT_LEN);
                    ready = true;
                }
            }
        }
        BOOST_REQUIRE(ready);

        // The cube frame's arrays (gnssRecord.hpp).
        const size_t mp = (size_t)def.n_prn, mb = (size_t)def.n_chan;
        const uint8_t* q = cube.data() + gnss::CUBE_HEADER_BYTES + mp * 8 + mb * 8;
        const auto* cube_prn = (const int32_t*)q;
        const int32_t* cube_nrec = cube_prn + mp;
        const auto* w = (const float*)(cube_nrec + 2 * mp);
        const float *en = w + mp * mb, *coh_re = en + mp * mb, *coh_im = coh_re + mp * mb * 128,
                    *incoh = coh_im + mp * mb * 128;

        // The node's coherent sum, made from the stream.
        std::vector<cd> coh(mp * mb * 128);
        std::vector<RunningPhase> phase(mp);
        for (int m = 0; m < n_frame - 1; ++m) {
            const uint8_t* f = stream[(size_t)m].data();
            const gnss_rec::StreamChain& c = gnss_rec::chains(f)[i];
            for (int r = 0; r < N_REC; ++r) {
                std::vector<bool> ran(mp);
                for (uint32_t k = c.first_row; k < c.first_row + c.n_row; ++k) {
                    const gnss_rec::StreamRow& row = gnss_rec::rows(f)[k];
                    if (row.rec != r)
                        continue;
                    ran[row.slot] = true;
                    const cd rot = phase[row.slot].turn(row.ctl, row.window_start);
                    for (uint32_t x = row.first_cell; x < row.first_cell + row.n_cell; ++x) {
                        const gnss_rec::StreamCell& cell = gnss_rec::cells(f)[x];
                        double a[256];
                        BOOST_REQUIRE(
                            gnss_rec::cell_values(c, cell, gnss_rec::values(f, x), 128, a));
                        for (size_t e = 0; e < 128; ++e)
                            coh[(row.slot * mb + (size_t)cell.chan) * 128 + e] +=
                                cd(a[2 * e], a[2 * e + 1]) * rot;
                    }
                }
                for (size_t p = 0; p < mp; ++p)
                    if (!ran[p])
                        phase[p].have = false;
            }
        }

        size_t live = 0;
        for (size_t p = 0; p < mp; ++p) {
            if (cube_nrec[p] == 0)
                continue;
            ++live;
            const GotRow row = only(g, [&](const GotRow& a) {
                return a.src.chain == def.name && a.prn == cube_prn[p]
                       && a.start == hop0 * gnss_rec_test::FFT_LEN;
            });
            BOOST_CHECK_EQUAL(row.n_rec(), cube_nrec[p]);
            BOOST_CHECK_EQUAL(row.slot, p);
            for (size_t c = 0; c < mb; ++c) {
                BOOST_CHECK_EQUAL((float)row.n[c], w[p * mb + c]);
                BOOST_CHECK_EQUAL((float)row.energy[c], en[p * mb + c]);
                n_cell += row.n[c] > 0;
                for (size_t e = 0; e < 128; ++e) {
                    const size_t k = (p * mb + c) * 128 + e;
                    const float a = row.power[c * 128 + e], b = incoh[k];
                    worst = std::max(worst, b > 0 ? (double)std::abs(a / b - 1) : (double)a);
                    coh_differ +=
                        (float)coh[k].real() != coh_re[k] || (float)coh[k].imag() != coh_im[k];
                }
            }
        }
        BOOST_CHECK_GT(live, 0);
    }
    BOOST_TEST_MESSAGE(n_cell << " satellites x channels: power within " << worst
                              << " of the cube's, " << coh_differ << " coherent sums that differ");
    BOOST_CHECK_GT(n_cell, 20);
    BOOST_CHECK_LT(worst, 1e-6);
    BOOST_CHECK_EQUAL(coh_differ, 0);
}

// ---------------------------------------------------------------------------------------------
// The stage

namespace {

/// A port that nothing listens on.
int free_port() {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t len = sizeof(addr);
    BOOST_REQUIRE(fd >= 0 && bind(fd, (sockaddr*)&addr, len) == 0
                  && getsockname(fd, (sockaddr*)&addr, &len) == 0);
    close(fd);
    return ntohs(addr.sin_port);
}

std::string http_get(const std::string& path) {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(kotekan::restServer::instance().port());
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    BOOST_REQUIRE(fd >= 0 && connect(fd, (sockaddr*)&addr, sizeof(addr)) == 0);
    const std::string req = "GET " + path + " HTTP/1.0\r\n\r\n";
    BOOST_REQUIRE(send(fd, req.data(), req.size(), 0) == (ssize_t)req.size());
    std::string reply;
    char b[4096];
    ssize_t n;
    while ((n = recv(fd, b, sizeof(b), 0)) > 0)
        reply.append(b, (size_t)n);
    close(fd);
    return reply.substr(reply.find("\r\n\r\n") + 4);
}

} // namespace

// Frames from the node's sender over a connection to bufferRecv and the stage, among them a damaged
// one: the state, the metrics and the file after the stop.
BOOST_AUTO_TEST_CASE(the_stage) {
    Lab lab;
    // The sky of a few seconds ago, for the stage's own clock.
    const double shift = std::floor(current_time() - 4 - T_FIRST);
    lab.sender.utc0 = UTC0 + shift;
    std::vector<Chain> moved = lab.sender.chains;
    std::string table = direction_table(moved, (int64_t)(current_time() * 1000));
    for (size_t i = 0; i < 4; ++i)
        ((gnss::RecDirTrack*)(table.data() + sizeof(gnss::RecDirHead)))[i].t0 += shift;
    replace_file(lab.dir.path + "/dirs.bin", table);

    kotekan::Config config;
    json block = lab.config;
    block["in_buf"] = "in";
    const int port = free_port();
    config.update_config(json{{"log_level", "error"},
                              {"cpu_affinity", {0, 1}},
                              {"rec_sum", block},
                              {"send",
                               {{"buf", "out"},
                                {"server_ip", "127.0.0.1"},
                                {"server_port", port},
                                {"reconnect_time", 1},
                                {"drop_frames", false},
                                {"use_config_tracker", false}}},
                              {"recv",
                               {{"buf", "in"},
                                {"listen_port", port},
                                {"num_threads", 2},
                                {"allow_short_frames", true},
                                {"drop_frames", false},
                                {"use_config_tracker", false}}}});
    kotekan::bufferContainer bc;
    const auto pool =
        metadataPool::create(32, sizeof(GnssChanMetadata), "gnss", "GnssChanMetadata");
    Buffer out(8, 1 << 20, pool, "out", "standard", 0, false, false, std::vector<int>{}, true);
    Buffer in(8, 1 << 20, pool, "in", "standard", 0, false, false, std::vector<int>{}, true);
    bc.add_buffer("out", &out);
    bc.add_buffer("in", &in);
    out.register_producer("test");
    kotekan::restServer::instance().start("127.0.0.1", 0);
    {
        GnssRecSum stage(config, "/rec_sum", bc);
        bufferRecv recv(config, "/recv", bc);
        GnssRecStreamSend send(config, "/send", bc);
        kotekan::Stage* const stages[] = {&stage, &recv, &send};
        for (kotekan::Stage* t : stages)
            t->start();
        int id = 0;
        for (int64_t rec = 0; rec < 96 * 2; rec += 4, id = (id + 1) % 8) {
            const auto f = lab.sender.frame((uint64_t)rec / 4, rec);
            BOOST_REQUIRE_LE(f.size(), out.frame_size);
            uint8_t* to = out.wait_for_empty_frame("test", id);
            BOOST_REQUIRE(to);
            std::memcpy(to, f.data(), f.size());
            if (rec == 40)
                to[0] ^= 1;
            out.allocate_new_metadata_object(id);
            get_gnss_chan_metadata(&out, id)->sample_seq = FIRST + rec * L;
            out.mark_frame_full("test", id);
        }
        for (int k = 0; k < 100; ++k) {
            const json s = json::parse(http_get("/rec_sum/state"));
            if (s["frames"]["used"] == 47)
                break;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        const json s = json::parse(http_get("/rec_sum/state"));
        BOOST_CHECK_EQUAL(s["frames"]["used"], 47);
        BOOST_CHECK_EQUAL(s["frames"]["refused"], 1);
        BOOST_CHECK_EQUAL(s["halves"][0]["node"], "cx19");
        BOOST_CHECK_EQUAL(s["halves"][0]["doubtful"], false);
        BOOST_CHECK_EQUAL(s["chains"]["gw_1202"]["records"]["complex"], 2 * 188);
        BOOST_CHECK_EQUAL(s["chains"]["gw_1202"]["problem"], "");
        BOOST_CHECK_EQUAL(s["table"]["problem"], "");
        BOOST_CHECK_LT(s["table"]["age_s"], 30);
        // A model file of random bytes: the reason is shown, and the stage goes on.
        replace_file(lab.dir.path + "/model.json", "{\"bands\": \xff\xfe\x80");
        json now = json::object();
        for (int k = 0; k < 40 && now.value("model_problem", "").empty(); ++k) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            now = json::parse(http_get("/rec_sum/state"));
        }
        BOOST_CHECK(now.value("model_problem", "").find("is damaged") != std::string::npos);
        const std::string m = kotekan::prometheus::Metrics::instance().serialize();
        for (const char* line :
             {"kotekan_gnss_rec_sum_frames_total{stage_name=\"/rec_sum\",result=\"used\"} 47",
              "kotekan_gnss_rec_sum_frames_total{stage_name=\"/rec_sum\",result=\"refused\"} 1",
              "kotekan_gnss_rec_sum_records_total{stage_name=\"/rec_sum\",chain=\"cs_1176\","
              "kind=\"complex\"} 376",
              "kotekan_gnss_rec_sum_writing{stage_name=\"/rec_sum\"} 1"})
            BOOST_CHECK_MESSAGE(m.find(line) != std::string::npos, line << " in\n" << m);
        BOOST_CHECK(m.find("kotekan_gnss_rec_sum_half_age_seconds{stage_name=\"/rec_sum\","
                           "node=\"cx19\",half=\"0\"}")
                    != std::string::npos);
        for (kotekan::Stage* t : stages)
            t->stop();
        out.send_shutdown_signal();
        in.send_shutdown_signal();
        for (kotekan::Stage* t : stages)
            t->join();
    }
    const Got g = read_all(lab.dir.path + "/sums");
    BOOST_CHECK_EQUAL(files(lab.dir.path + "/sums", ".part").size(), 0);
    BOOST_REQUIRE_EQUAL(g.rows.size(), 8);
    for (const GotRow& r : g.rows) {
        BOOST_CHECK_EQUAL(r.n_wiped, r.start == FIRST ? 92 : 96);
        BOOST_CHECK_LT(wrong_d(lab.sender.chains, r), 1e-3);
    }
}
