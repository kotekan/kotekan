#define BOOST_TEST_MODULE "test_gnss_fleet_coherent"

#include "gnssFleetCoherent.hpp" // for FleetCoherentRing, coherent_source, fleet_coherent, ...
#include "gnssRecord.hpp"        // for REC_PRN, REC_P_RE, REC_P_IM, REC_P_ENERGY
#include "gnssTelem.hpp"         // for TelemHeader, telem_frame_bytes, telem_row_offset

#include "json.hpp" // for json

#include <boost/test/included/unit_test.hpp>
#include <cmath>     // for sin, cos, nan
#include <cstdint>   // for uint32_t, uint64_t, int64_t
#include <map>       // for map
#include <numeric>   // for iota
#include <optional>  // for nullopt
#include <set>       // for set
#include <stdexcept> // for invalid_argument
#include <string>    // for string
#include <utility>   // for pair
#include <vector>    // for vector

using namespace gnss;

namespace {

const std::string CHAIN = "gal_e5a";
constexpr int N_REC = 4;
constexpr int64_t HOPS = 2048;
constexpr uint32_t FFT_LEN = 16384;

/// One row of a frame: a PRN and its prompt replica energy in each record slot.
struct Row {
    int prn;
    std::vector<float> energy = std::vector<float>(N_REC, 40.0f);
};

/// One sender's frame for window `win`, as GnssTelemPack lays it out, without comb columns. A
/// prompt is its energy times (1, 0). `hop_win` names another window's hops.
std::vector<char> make_frame(const std::string& inst, uint64_t win, const std::vector<Row>& rows,
                             uint32_t present = 0xF, int64_t hop_win = -1) {
    std::vector<char> buf(telem_frame_bytes(N_REC, (int)rows.size(), 0), 0);
    auto* h = (TelemHeader*)buf.data();
    h->magic = TELEM_MAGIC;
    h->version = TELEM_VERSION;
    h->n_rec = N_REC;
    h->n_prn = (uint16_t)rows.size();
    h->n_row = RECORD_FLOATS;
    h->hops_per_record = HOPS;
    h->fft_len = FFT_LEN;
    h->win = win;
    h->wstart0 = (hop_win < 0 ? (int64_t)win : hop_win) * N_REC * HOPS * FFT_LEN;
    h->present = present;
    h->n_row_total = telem_row_floats(0);
    telem_set_name(h->chain, CHAIN);
    telem_set_name(h->inst, inst);
    float* out = telem_rows(buf.data());
    for (int r = 0; r < N_REC; ++r)
        for (size_t p = 0; p < rows.size() && (present & (1u << r)); ++p) {
            float* row = out + telem_row_offset(r, (int)p, h->n_prn, h->n_row_total);
            row[REC_PRN] = (float)rows[p].prn;
            row[REC_P_RE] = rows[p].energy[r];
            row[REC_P_ENERGY] = rows[p].energy[r];
        }
    return buf;
}

void fold(FleetCoherentRing& ring, const std::string& inst, uint64_t win,
          const std::vector<Row>& rows = {{7}}, uint32_t present = 0xF, int64_t hop_win = -1) {
    ring.fold(make_frame(inst, win, rows, present, hop_win).data());
}

std::vector<uint64_t> windows(const CohSnapshot& snap) {
    std::vector<uint64_t> out;
    for (const auto& w : snap)
        out.push_back(w.win);
    return out;
}

std::vector<std::string> senders(const CohWindow& w) {
    std::vector<std::string> out;
    for (const auto& f : w.frames)
        out.push_back(f->inst);
    return out;
}

std::vector<uint64_t> held(const FleetCoherentRing& ring) {
    std::vector<uint64_t> out;
    for (const auto& w : ring.chains().at(CHAIN).ring)
        out.push_back(w.first);
    return out;
}

/// `n` windows from `first`.
std::vector<uint64_t> range(uint64_t first, size_t n) {
    std::vector<uint64_t> out(n);
    std::iota(out.begin(), out.end(), first);
    return out;
}

/// A sender that holds PRN 7 at each of `hops`, with a common phase that changes per hop, and a
/// small quadrature of its own.
CohInst sender(const std::string& inst, const std::vector<int64_t>& hops, double own = 0.1,
               double energy = 40.0) {
    CohInst u{inst, {{7, {}}}};
    CohSeries& s = u.series[0];
    for (int64_t hop : hops) {
        const double common = std::sin(3.0 * (double)hop), q = own * std::cos(5.0 * (double)hop);
        s.rec.push_back({hop, std::cos(common) - q * std::sin(common),
                         std::sin(common) + q * std::cos(common), energy});
        s.newest = std::max(s.newest, hop);
    }
    return u;
}

CohParams params(int min_instances, int min_records) {
    CohParams p;
    p.min_instances = min_instances;
    p.min_records = min_records;
    return p;
}

using Dropped = std::vector<std::pair<std::string, int>>;

std::map<std::string, std::string> query() {
    return {
        {"chain", CHAIN},  {"n_win", "32"},         {"lag", "1"},   {"min_inst", "3"},
        {"min_rec", "32"}, {"floor_margin", "3.0"}, {"seed", "17"}, {"hop_rate_hz", "195312.5"}};
}

/// The error text of a query, "" if it is taken.
std::string refusal(const std::map<std::string, std::string>& q) {
    try {
        parse_coh_request(q, 128);
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return "";
}

} // namespace

#define CHECK_SEQ(got, want)                                                                       \
    do {                                                                                           \
        const auto g_ = (got);                                                                     \
        const auto w_ = (want);                                                                    \
        BOOST_CHECK_EQUAL_COLLECTIONS(g_.begin(), g_.end(), w_.begin(), w_.end());                 \
    } while (0)

// ---- the ring ----

BOOST_AUTO_TEST_CASE(late_frame_is_stored) {
    FleetCoherentRing ring(65);
    for (uint64_t w = 100; w < 105; ++w)
        fold(ring, "cx19.0", w);
    fold(ring, "cx27.0", 101);
    const CohSnapshot s = ring.snapshot(CHAIN, 32, 1);
    CHECK_SEQ(windows(s), range(100, 4));
    CHECK_SEQ(senders(s[1]), (std::vector<std::string>{"cx19.0", "cx27.0"}));
    CHECK_SEQ(senders(s[2]), (std::vector<std::string>{"cx19.0"}));
}

// An idle chain's frame opens no window, and its sender is no instance, but it is counted.
BOOST_AUTO_TEST_CASE(idle_frame_opens_no_window) {
    FleetCoherentRing ring(65);
    fold(ring, "cx19.0", 100);
    fold(ring, "cx27.0", 101, {{7}}, 0);
    fold(ring, "cx27.0", 100, {{7}}, 0);
    CHECK_SEQ(held(ring), range(100, 1));
    CHECK_SEQ(senders(ring.snapshot(CHAIN, 8, 0)[0]), (std::vector<std::string>{"cx19.0"}));
    const auto& c = ring.chains().at(CHAIN);
    BOOST_CHECK_EQUAL(c.n_frames, 3u);
    BOOST_CHECK_EQUAL(c.frames_by_inst.at("cx27.0"), 2u);
}

BOOST_AUTO_TEST_CASE(second_frame_replaces_the_first_in_place) {
    FleetCoherentRing ring(65);
    fold(ring, "cx42.0", 100, {{7}});
    fold(ring, "cx19.0", 100, {{7}});
    fold(ring, "cx42.0", 100, {{9}});
    const CohSnapshot s = ring.snapshot(CHAIN, 8, 0);
    CHECK_SEQ(senders(s[0]), (std::vector<std::string>{"cx42.0", "cx19.0"}));
    CHECK_SEQ(s[0].frames[0]->prns, (std::vector<int>{9}));
}

BOOST_AUTO_TEST_CASE(oldest_window_is_evicted) {
    BOOST_CHECK_THROW(FleetCoherentRing(64), std::invalid_argument);
    FleetCoherentRing ring(65);
    for (uint64_t w = 100; w < 170; ++w)
        fold(ring, "cx19.0", w);
    CHECK_SEQ(held(ring), range(105, 65));
    fold(ring, "cx27.0", 104); // older than all of a full ring: opened and evicted
    CHECK_SEQ(held(ring), range(105, 65));
    fold(ring, "cx27.0", 105); // 64 behind the newest: still held
    BOOST_CHECK_EQUAL(ring.chains().at(CHAIN).ring.at(105).frames.size(), 2u);
}

// `win` is unsigned: a window opened ahead of the newest is not a huge distance behind it.
BOOST_AUTO_TEST_CASE(forward_progress_is_never_a_strike) {
    FleetCoherentRing ring(65);
    for (uint64_t w = 100; w < 140; ++w) {
        fold(ring, "cx19.0", w);
        BOOST_CHECK_EQUAL(ring.chains().at(CHAIN).n_backwards, 0);
    }
    fold(ring, "cx19.0", 5000000);
    BOOST_CHECK_EQUAL(ring.chains().at(CHAIN).n_backwards, 0);
    BOOST_CHECK_EQUAL(ring.chains().at(CHAIN).n_epoch_reset, 0u);
    BOOST_CHECK_EQUAL(held(ring).size(), 41u);
}

// Eight windows opened far behind the newest clear the ring; a frame for a window that is
// already open does not count, and one opened near the newest ends the run.
BOOST_AUTO_TEST_CASE(re_based_stream_clears_the_ring) {
    FleetCoherentRing ring(65);
    const auto& c = ring.chains();
    fold(ring, "cx19.0", 100000);
    for (uint64_t w = 10; w < 17; ++w) {
        fold(ring, "cx19.0", w);
        fold(ring, "cx27.0", w);
    }
    BOOST_CHECK_EQUAL(c.at(CHAIN).n_backwards, 7);
    fold(ring, "cx19.0", 100001);
    BOOST_CHECK_EQUAL(c.at(CHAIN).n_backwards, 0);
    for (uint64_t w = 20; w < 27; ++w)
        fold(ring, "cx19.0", w);
    BOOST_CHECK_EQUAL(c.at(CHAIN).n_epoch_reset, 0u);
    fold(ring, "cx19.0", 27);
    BOOST_CHECK_EQUAL(c.at(CHAIN).n_epoch_reset, 1u);
    CHECK_SEQ(held(ring), range(27, 1));
}

// 64 windows behind is a laggard, 65 is a strike.
BOOST_AUTO_TEST_CASE(epoch_margin_is_64_windows) {
    FleetCoherentRing ring(128);
    fold(ring, "cx19.0", 1000);
    fold(ring, "cx19.0", 936);
    BOOST_CHECK_EQUAL(ring.chains().at(CHAIN).n_backwards, 0);
    fold(ring, "cx19.0", 935);
    BOOST_CHECK_EQUAL(ring.chains().at(CHAIN).n_backwards, 1);
}

// A fenced sender two windows ahead of the rest: without it the newest window is the others'.
BOOST_AUTO_TEST_CASE(excluded_leader_opens_no_window) {
    FleetCoherentRing ring(65);
    for (uint64_t w = 100; w < 110; ++w) {
        fold(ring, "cx43.0", w + 2);
        fold(ring, "cx43.1", w + 2);
        fold(ring, "cx19.0", w);
    }
    const CohSnapshot all = ring.snapshot(CHAIN, 4, 1);
    CHECK_SEQ(windows(all), range(107, 4));
    const CohSnapshot kept = ring.snapshot(CHAIN, 4, 1, {"cx43"});
    CHECK_SEQ(windows(kept), range(105, 4));
    for (const auto& w : kept)
        CHECK_SEQ(senders(w), (std::vector<std::string>{"cx19.0"}));
    BOOST_CHECK_EQUAL(coherent_source(kept, std::nullopt).fleet_now, (108 * N_REC + 3) * HOPS);
    BOOST_CHECK(ring.snapshot(CHAIN, 4, 1, {"cx43", "cx19"}).empty());
    // A node is matched whole: cx4 is not cx43.
    CHECK_SEQ(windows(ring.snapshot(CHAIN, 4, 1, {"cx4"})), range(107, 4));
}

BOOST_AUTO_TEST_CASE(win_hi_picks_the_windows_and_lag_does_not) {
    FleetCoherentRing ring(65);
    for (uint64_t w = 100; w < 120; ++w)
        if (w != 112)
            fold(ring, "cx19.0", w);
    CHECK_SEQ(windows(ring.snapshot(CHAIN, 3, 1, {}, 111)), range(109, 3));
    CHECK_SEQ(windows(ring.snapshot(CHAIN, 3, 5, {}, 112)), range(109, 3)); // not held
    CHECK_SEQ(windows(ring.snapshot(CHAIN, 3, 1, {}, UINT64_MAX)), range(117, 3));
    CHECK_SEQ(windows(ring.snapshot(CHAIN, 64, 1, {}, 101)), range(100, 2));
    BOOST_CHECK(ring.snapshot(CHAIN, 3, 1, {}, 99).empty());
    CHECK_SEQ(windows(ring.snapshot(CHAIN, 3, 0)), range(117, 3));
    BOOST_CHECK(ring.snapshot("no_such_chain", 3, 1).empty());
}

// ---- the source ----

// A PRN enters at its first record with energy, so the null does not draw in PRN order.
BOOST_AUTO_TEST_CASE(prn_order_is_first_energy_not_ascending) {
    FleetCoherentRing ring(65);
    fold(ring, "cx19.0", 100, {{3, {0.0f, 40.0f, 40.0f, 40.0f}}, {5}, {4, {-1.0f, -1.0f, 0, 0}}});
    fold(ring, "cx19.0", 101, {{4}, {3}, {5}});
    const CohSource src = coherent_source(ring.snapshot(CHAIN, 8, 0), std::nullopt);
    std::vector<int> prns, n_rec;
    for (const auto& s : src.got.at(0).series) {
        prns.push_back(s.prn);
        n_rec.push_back((int)s.rec.size());
    }
    CHECK_SEQ(prns, (std::vector<int>{5, 3, 4}));
    CHECK_SEQ(n_rec, (std::vector<int>{8, 7, 4}));
}

// Window 102 names window 100's hops: the later values take the earlier places.
BOOST_AUTO_TEST_CASE(repeated_hop_overwrites_in_place) {
    FleetCoherentRing ring(65);
    fold(ring, "cx19.0", 100);
    fold(ring, "cx19.0", 101);
    fold(ring, "cx19.0", 102, {{7, {50.0f, 51.0f, 52.0f, 53.0f}}}, 0xF, 100);
    fold(ring, "cx19.0", 103, {{7, {60.0f, 61.0f, 62.0f, 63.0f}}}, 0xF, 101);
    const CohSource src = coherent_source(ring.snapshot(CHAIN, 8, 0), std::nullopt);
    std::vector<int64_t> hops;
    std::vector<double> energy;
    for (const auto& r : src.got.at(0).series.at(0).rec) {
        hops.push_back(r.hop / HOPS);
        energy.push_back(r.energy);
    }
    CHECK_SEQ(hops, range(400, 8));
    CHECK_SEQ(energy, (std::vector<double>{50, 51, 52, 53, 60, 61, 62, 63}));
}

// The PRN map: the first filled slot's, the last row of a PRN two rows name, no row for PRN 0. A
// sender without a wanted PRN is still an instance, and its hops still set the fleet's clock.
BOOST_AUTO_TEST_CASE(source_rows_and_unwanted_prns) {
    FleetCoherentRing ring(65);
    fold(ring, "cx19.0", 100, {{7}, {0}, {9}, {7, {41.0f, 42.0f, 43.0f, 44.0f}}}, 0xE);
    fold(ring, "cx27.0", 101, {{9}}, 0x3);
    const CohSource src =
        coherent_source(ring.snapshot(CHAIN, 8, 0), std::optional<std::set<int>>({7}));
    BOOST_REQUIRE_EQUAL(src.got.size(), 2u);
    BOOST_REQUIRE_EQUAL(src.got[0].series.size(), 1u);
    BOOST_CHECK_EQUAL(src.got[0].series[0].rec.size(), 3u);
    BOOST_CHECK_EQUAL(src.got[0].series[0].rec[0].energy, 42.0);
    BOOST_CHECK_EQUAL(src.got[1].inst, "cx27.0");
    BOOST_CHECK(src.got[1].series.empty());
    BOOST_CHECK_EQUAL(src.fleet_now, (101 * N_REC + 1) * HOPS);
}

// ---- the arithmetic ----

// random.Random(seed): shuffle(range(10)), then shuffle(range(17)) on the same generator. The
// third seed is wider than 32 bits. A series of one or none draws nothing.
BOOST_AUTO_TEST_CASE(shuffle_is_cpythons) {
    const std::map<uint64_t, std::pair<std::vector<int>, std::vector<int>>> golden{
        {1766371200u,
         {{0, 3, 5, 2, 7, 6, 9, 8, 1, 4},
          {15, 13, 9, 5, 8, 11, 7, 10, 0, 6, 14, 4, 1, 2, 16, 12, 3}}},
        {0u,
         {{7, 8, 1, 5, 3, 4, 2, 0, 9, 6},
          {3, 14, 10, 15, 5, 0, 7, 16, 12, 9, 1, 13, 4, 2, 8, 6, 11}}},
        {4294967301u,
         {{5, 3, 6, 1, 9, 0, 8, 4, 7, 2},
          {14, 0, 9, 15, 1, 4, 13, 6, 2, 8, 3, 12, 10, 16, 5, 7, 11}}}};
    for (const auto& g : golden) {
        PyRandom rng(g.first);
        std::vector<int> none, one{0}, a(10), b(17);
        std::iota(a.begin(), a.end(), 0);
        std::iota(b.begin(), b.end(), 0);
        rng.shuffle(none);
        rng.shuffle(a);
        rng.shuffle(one);
        rng.shuffle(b);
        CHECK_SEQ(a, g.second.first);
        CHECK_SEQ(b, g.second.second);
    }
}

BOOST_AUTO_TEST_CASE(fft_is_the_dft) {
    constexpr size_t N = 64;
    CohVec x(N);
    for (size_t t = 0; t < N; ++t) {
        x.re[t] = std::sin(1.7 * (double)(t * t));
        x.im[t] = std::cos(2.3 * (double)(t * t));
    }
    CohVec z = x;
    CohFft(N).run(z);
    for (size_t k = 0; k < N; ++k) {
        double re = 0.0, im = 0.0;
        for (size_t t = 0; t < N; ++t) {
            const double c = std::cos(2.0 * M_PI * (double)(k * t % N) / N);
            const double s = -std::sin(2.0 * M_PI * (double)(k * t % N) / N);
            re += x.re[t] * c - x.im[t] * s;
            im += x.re[t] * s + x.im[t] * c;
        }
        BOOST_CHECK_SMALL(z.re[k] - re, 1e-12);
        BOOST_CHECK_SMALL(z.im[k] - im, 1e-12);
    }
}

// numpy.fft.fftfreq(4096, 2048 / 195312.5)
BOOST_AUTO_TEST_CASE(frequency_grid_is_numpys) {
    const double dt = 2048 / 195312.5;
    BOOST_CHECK_EQUAL(coh_grid_hz(-2048, 4096, dt), -47.6837158203125);
    BOOST_CHECK_EQUAL(coh_grid_hz(1, 4096, dt), 0.023283064365386963);
    BOOST_CHECK_EQUAL(coh_grid_hz(0, 4096, dt), 0.0);
    BOOST_CHECK_EQUAL(coh_grid_hz(2047, 4096, dt), 47.66043275594711);
}

BOOST_AUTO_TEST_CASE(aligned_series_has_no_snr) {
    CohVec a(32);
    for (size_t t = 0; t < 32; ++t) {
        a.re[t] = 0.6 * (double)(t + 1);
        a.im[t] = 0.8 * (double)(t + 1);
    }
    const CohSum s = coherent_series_sum(a);
    BOOST_CHECK_EQUAL(s.snr, 0.0);
    BOOST_CHECK_CLOSE(s.amplitude, 16.5, 1e-10);
    BOOST_CHECK_CLOSE(s.coh_frac, 1.0, 1e-10);
    a.re[0] += 0.1;
    BOOST_CHECK_GT(coherent_series_sum(a).snr, 100.0);
    BOOST_CHECK_EQUAL(coherent_series_sum(CohVec(1)).amplitude, 0.0);
    BOOST_CHECK_EQUAL(coherent_series_sum(CohVec(8)).snr, 0.0);
}

// The rate of a ramp, with records missing; and the series the fit declines.
BOOST_AUTO_TEST_CASE(record_rate) {
    const double rate = 195312.5;
    std::vector<int64_t> hops;
    CohVec z(100);
    for (int64_t t = 0; hops.size() < 100; ++t)
        if (t % 9 != 4) {
            const double a = 2.0 * M_PI * 3.21 * (double)(t * HOPS) / rate;
            z.re[hops.size()] = std::cos(a);
            z.im[hops.size()] = std::sin(a);
            hops.push_back(5000 * HOPS + t * HOPS);
        }
    const auto fit = fit_record_rate(hops, z, rate);
    BOOST_REQUIRE(fit);
    BOOST_CHECK_SMALL(fit->hz - 3.21, 1e-3);
    BOOST_CHECK_LE(fit->sigma_hz, 0.0233 / 4 + 1e-9); // the halves are a grid bin apart at most
    BOOST_CHECK(!fit_record_rate(hops, z, 0.0));
    std::vector<int64_t> off = hops;
    off[50] += 1;
    BOOST_CHECK(!fit_record_rate(off, z, rate));
    // The same records after a year's gap: the band is then the few bins it can resolve.
    std::vector<int64_t> gap = hops;
    for (size_t i = 50; i < 100; ++i)
        gap[i] += (int64_t)(3.15e7 * rate / HOPS) * HOPS;
    const auto far = fit_record_rate(gap, z, rate);
    BOOST_REQUIRE(far);
    BOOST_CHECK_LE(std::abs(far->hz), 0.5 * 99 / 3.15e7 * 1.001);
}

// The broker's _fit_record_rate on ramps whose peak is the last bin of a band narrowed by a gap:
// the higher bins outside it are not searched, and the refinement takes the one beside the peak as
// 0.
BOOST_AUTO_TEST_CASE(record_rate_at_the_band_edge) {
    const double rate = 195312.5;
    for (const double sign : {1.0, -1.0}) {
        std::vector<int64_t> hops;
        CohVec z(100);
        for (int64_t i = 0; i < 100; ++i) {
            const int64_t t = i + (i < 50 ? 0 : 3000);
            const double a = 2.0 * M_PI * sign * 1.52 * (double)(t * HOPS) / rate;
            z.re[i] = std::cos(a);
            z.im[i] = std::sin(a);
            hops.push_back((5000 + t) * HOPS);
        }
        const auto fit = fit_record_rate(hops, z, rate);
        BOOST_REQUIRE(fit);
        BOOST_CHECK_SMALL(fit->hz - sign * 1.5173180535430746, 1e-9);
        BOOST_CHECK_EQUAL(fit->sigma_hz, 0.0);
    }
}

// The bins summed directly are the transform's.
BOOST_AUTO_TEST_CASE(long_lattice_periodogram) {
    constexpr int64_t NFFT = 16384;
    std::vector<int64_t> idx;
    CohVec tot(96), z(NFFT);
    for (int64_t t = 0; t < 96; ++t) {
        idx.push_back(7 + t + (t < 40 ? 0 : 3000));
        tot.re[t] = z.re[idx[t] - 7] = std::sin(1.7 * (double)(t * t));
        tot.im[t] = z.im[idx[t] - 7] = std::cos(2.3 * (double)(t * t));
    }
    CohFft(NFFT).run(z);
    const std::vector<double> p2 = coh_periodogram(idx, tot, 0, 96, NFFT, -500, 499);
    BOOST_REQUIRE_EQUAL(p2.size(), 1000u);
    for (int64_t k = -500; k < 500; ++k) {
        const size_t b = (size_t)((k + NFFT) % NFFT);
        BOOST_CHECK_SMALL(p2[k + 500] - (z.re[b] * z.re[b] + z.im[b] * z.im[b]), 1e-9);
    }
}

// ---- the estimator ----

// The broker's fleet.py fleet_coherent on the same numbers: three senders, each missing its own
// record, with one PRN of signal and one of noise. PRN 9 comes first, so the null draws it first.
BOOST_AUTO_TEST_CASE(golden_against_the_broker) {
    uint32_t x = 1;
    const auto u = [&x]() {
        x = (x * 1103515245u + 12345u) % (1u << 31);
        return (double)x / (double)(1u << 31) - 0.5;
    };
    CohSource src;
    const std::vector<std::string> tags{"cx27.0", "cx19.1", "cx19.0"};
    for (int i = 0; i < 3; ++i) {
        src.got.push_back({tags[i], {}});
        for (const auto& pa : std::vector<std::pair<int, double>>{{9, 1.0}, {4, 0.0}}) {
            CohSeries s{pa.first, {}};
            for (int t = 0; t < 48; ++t) {
                if (t == 10 + i)
                    continue;
                const double ph = 0.1 * t + 0.9 * std::sin(7.0 * t) + 2.0 * i;
                const double re = pa.second * std::cos(ph) + u();
                const double im = pa.second * std::sin(ph) + u();
                s.rec.push_back({HOPS * (100 + t), re, im, 40.0 + 3 * i});
                s.newest = s.rec.back().hop;
            }
            src.got.back().series.push_back(s);
        }
    }
    src.fleet_now = HOPS * 147;
    CohParams p = params(3, 32);
    p.floor_margin = 1.5;
    p.seed = 1766371200;
    p.hop_rate_hz = 195312.5;
    const auto out = fleet_coherent(src, p);
    BOOST_REQUIRE_EQUAL(out.size(), 2u);
    constexpr double PCT = 1e-7; // 1e-9 relative
    const CohResult& s = out.at(9);
    BOOST_CHECK_CLOSE(s.deep_snr, 17.530060570342826, PCT);
    BOOST_CHECK_CLOSE(s.deep_amplitude, 84.713244549648, PCT);
    BOOST_CHECK_CLOSE(s.coh_frac, 0.931127619968371, PCT);
    BOOST_CHECK_CLOSE(s.align, 0.9202380797874292, PCT);
    BOOST_CHECK_CLOSE(s.best_inst_snr, 22.016857922376044, PCT);
    BOOST_CHECK_CLOSE(s.per_inst.at("cx19.0"), 17.83855880758573, PCT);
    BOOST_CHECK_CLOSE(s.per_inst.at("cx19.1"), 16.97702778883346, PCT);
    BOOST_CHECK_CLOSE(s.per_inst.at("cx27.0"), 22.016857922376044, PCT);
    BOOST_REQUIRE(s.rate);
    BOOST_CHECK_SMALL(s.rate->hz - 1.6183167826260787, 1e-9);
    BOOST_CHECK_SMALL(s.rate->sigma_hz - 0.13969838619232178, 1e-9);
    BOOST_CHECK_CLOSE(s.floor, 2.620854222023893, PCT);
    BOOST_CHECK_EQUAL(s.n_src, 3);
    BOOST_CHECK_EQUAL(s.n_rec, 45);
    BOOST_CHECK(s.present);
    BOOST_CHECK(s.dropped.empty());
    const CohResult& v = out.at(4);
    BOOST_CHECK_CLOSE(v.deep_snr, 1.5664412463486255, PCT);
    BOOST_CHECK_CLOSE(v.floor, 2.620854222023893, PCT);
    BOOST_CHECK_SMALL(v.rate->hz - -21.269434563150075, 1e-9);
    BOOST_CHECK(!v.present);
}

// A satellite whose newest record trails the fleet's by more than max_age_hops is dropped, even
// when all its senders agree.
BOOST_AUTO_TEST_CASE(stale_satellite_is_dropped) {
    std::vector<int64_t> hops;
    for (int t = 0; t < 32; ++t)
        hops.push_back(t * HOPS);
    CohSource src;
    src.got = {sender("a.0", hops), sender("a.1", hops)};
    const CohParams p = params(2, 16);
    src.fleet_now = hops.back() + p.max_age_hops;
    BOOST_CHECK_EQUAL(fleet_coherent(src, p).size(), 1u);
    src.fleet_now++;
    BOOST_CHECK(fleet_coherent(src, p).empty());
}

// Two anchors reach the same newest hop and admit different cohorts: the first in source order
// decides.
BOOST_AUTO_TEST_CASE(anchor_tie_keeps_source_order) {
    const CohInst a = sender("a.0", {1, 2, 3, 4, 10}), b = sender("b.0", {5, 6, 7, 8, 10});
    const CohInst c = sender("c.0", {1, 2, 3, 4}), d = sender("d.0", {5, 6, 7, 8});
    CohSource src;
    src.got = {d, a, c, b};
    auto row = fleet_coherent(src, params(2, 4)).at(7);
    BOOST_CHECK(row.dropped == (Dropped{{"d.0", 0}, {"b.0", 1}}));
    BOOST_CHECK(row.per_inst.count("a.0") && row.per_inst.count("c.0"));
    src.got = {b, c, a, d};
    row = fleet_coherent(src, params(2, 4)).at(7);
    BOOST_CHECK(row.dropped == (Dropped{{"c.0", 0}, {"a.0", 1}}));
    BOOST_CHECK(row.per_inst.count("b.0") && row.per_inst.count("d.0"));
}

// An anchor more than its own span behind the freshest sender is declined, and the search ends.
BOOST_AUTO_TEST_CASE(stale_anchor_is_declined) {
    CohSource src;
    src.got = {sender("a.0", {1, 2, 3, 4}), sender("b.0", {1, 2, 3, 4}), sender("c.0", {100})};
    BOOST_CHECK(fleet_coherent(src, params(2, 4)).empty());
    src.got[2] = sender("c.0", {7}); // 3 behind it, which is the others' span
    BOOST_CHECK_EQUAL(fleet_coherent(src, params(2, 4)).size(), 1u);
}

// While the senders share too few hops, the one with the fewest of the anchor's goes, and of
// equals the first.
BOOST_AUTO_TEST_CASE(cohort_sheds_the_least_overlapping) {
    CohSource src;
    src.got = {sender("a.0", {1, 2, 3, 4, 5, 6, 7, 8}), sender("b.0", {1, 2, 3, 4, 5}),
               sender("c.0", {4, 5, 6, 7, 8}), sender("d.0", {2, 3, 4, 5, 6, 7, 8})};
    const auto row = fleet_coherent(src, params(2, 5)).at(7);
    BOOST_CHECK(row.dropped == (Dropped{{"b.0", 5}}));
    BOOST_CHECK_EQUAL(row.n_src, 3);
    BOOST_CHECK_EQUAL(row.n_rec, 5);
}

// One sender is its own whole fleet: nothing is left to derotate it by, and nothing to split.
BOOST_AUTO_TEST_CASE(lone_sender_is_not_derotated) {
    std::vector<int64_t> hops;
    for (int t = 0; t < 40; ++t)
        hops.push_back(t * HOPS);
    CohSource src;
    src.got = {sender("a.0", hops)};
    const auto out = fleet_coherent(src, params(1, 32));
    CohVec raw(40);
    for (int t = 0; t < 40; ++t) {
        raw.re[t] = src.got[0].series[0].rec[t].re;
        raw.im[t] = src.got[0].series[0].rec[t].im;
    }
    BOOST_CHECK_CLOSE(out.at(7).per_inst.at("a.0"), coherent_series_sum(raw).snr, 1e-7);
    BOOST_CHECK_EQUAL(out.at(7).deep_snr, 0.0);
    BOOST_CHECK_EQUAL(out.at(7).align, 0.0);
}

// numpy's rule for the reference sender and the periodogram's peak.
BOOST_AUTO_TEST_CASE(argmax_takes_the_first_of_equals) {
    BOOST_CHECK_EQUAL(coh_argmax({1.0, 3.0, 3.0, 2.0}), 1u);
    BOOST_CHECK_EQUAL(coh_argmax({1.0, std::nan(""), 3.0, std::nan("")}), 1u);
    BOOST_CHECK_EQUAL(coh_argmax({0.0, 0.0}), 0u);
}

// ---- the request and the reply ----

BOOST_AUTO_TEST_CASE(request_is_read_whole) {
    auto s = query();
    s["prns"] = "10,7";
    s["exclude"] = "cx43,cx47";
    s["floor_margin"] = "2.5";
    s["seed"] = "18446744073709551615";
    CohRequest q = parse_coh_request(s, 128);
    BOOST_CHECK_EQUAL(q.chain, CHAIN);
    BOOST_CHECK_EQUAL(q.n_win, 32);
    BOOST_CHECK_EQUAL(q.lag, 1);
    BOOST_CHECK(!q.win_hi);
    BOOST_CHECK(q.exclude == (std::set<std::string>{"cx43", "cx47"}));
    BOOST_CHECK(*q.params.prns == (std::set<int>{7, 10}));
    BOOST_CHECK_EQUAL(q.params.min_instances, 3);
    BOOST_CHECK_EQUAL(q.params.min_records, 32);
    BOOST_CHECK_EQUAL(q.params.floor_margin, 2.5);
    BOOST_CHECK_EQUAL(q.params.seed, UINT64_MAX);
    BOOST_CHECK_EQUAL(q.params.hop_rate_hz, 195312.5);
    s = query();
    s["exclude"] = "";
    s["win_hi"] = "2632620";
    s.erase("lag");
    q = parse_coh_request(s, 128);
    BOOST_CHECK(q.exclude.empty() && !q.params.prns);
    BOOST_CHECK_EQUAL(*q.win_hi, 2632620u);
}

BOOST_AUTO_TEST_CASE(bad_request_is_refused_by_name) {
    BOOST_CHECK_EQUAL(refusal(query()), "");
    for (const auto& kv : query()) {
        auto s = query();
        s.erase(kv.first);
        BOOST_CHECK_EQUAL(refusal(s), kv.first == "hop_rate_hz" ? "" : kv.first + " is missing");
    }
    const std::vector<std::pair<std::string, std::string>> bad{
        {"chain", ""},           {"chain", "gal e5a"},   {"chain", "gal\xff"},
        {"n_win", "0"},          {"n_win", "129"},       {"n_win", "32x"},
        {"n_win", ""},           {"n_win", " 32"},       {"lag", "-1"},
        {"min_inst", "0"},       {"min_rec", "0"},       {"min_rec", "1e3"},
        {"floor_margin", "nan"}, {"floor_margin", "-1"}, {"floor_margin", ""},
        {"floor_margin", "3 "},  {"seed", "-1"},         {"seed", "18446744073709551616"},
        {"seed", "1.5"},         {"hop_rate_hz", "inf"}, {"prns", ""},
        {"prns", "7,,8"},        {"prns", "7,"},         {"prns", "0"},
        {"exclude", "cx43,"},    {"win_hi", "-5"},       {"win_hi", ""}};
    for (const auto& kv : bad) {
        auto s = query();
        s[kv.first] = kv.second;
        BOOST_CHECK_MESSAGE(refusal(s).rfind(kv.first, 0) == 0,
                            kv.first << "='" << kv.second << "': " << refusal(s));
    }
    auto s = query();
    s["exlude"] = "cx43";
    BOOST_CHECK_EQUAL(refusal(s), "exlude is not a parameter of get_coherent");
    s = query();
    s["n_win"] = "128"; // the lag windows are not held
    BOOST_CHECK_EQUAL(refusal(s), "n_win + lag is more than the 128 windows held");
}

BOOST_AUTO_TEST_CASE(reply_without_windows) {
    const nlohmann::json r = coh_reply(parse_coh_request(query(), 128), {});
    BOOST_CHECK_EQUAL(r.at("chain").get<std::string>(), CHAIN);
    BOOST_CHECK_EQUAL(r.at("n_win").get<int>(), 32);
    BOOST_CHECK(r.at("win_lo").is_null() && r.at("win_hi").is_null());
    BOOST_CHECK(r.at("prns").is_object() && r.at("prns").empty());
    BOOST_CHECK(r.at("insts").is_array() && r.at("insts").empty());
}

// Sixteen windows of three senders in phase, then a record that is not a number: JSON would turn
// a field formed from it into null, so the satellite it belongs to is left out.
BOOST_AUTO_TEST_CASE(reply_holds_only_finite_numbers) {
    FleetCoherentRing ring(65);
    for (uint64_t w = 100; w < 117; ++w)
        for (const char* inst : {"cx19.0", "cx19.1", "cx27.0"}) {
            auto f = make_frame(inst, w, {{7}, {9}});
            float* rows = telem_rows(f.data());
            for (int r = 0; r < N_REC; ++r)
                for (int p = 0; p < 2; ++p)
                    rows[telem_row_offset(r, p, 2, telem_row_floats(0)) + REC_P_IM] =
                        (float)std::sin(3.0 * (double)(w * N_REC + r) + inst[3] + inst[5]);
            if (w == 110 && std::string(inst) == "cx27.0")
                rows[telem_row_offset(1, 1, 2, telem_row_floats(0)) + REC_P_RE] = INFINITY;
            ring.fold(f.data());
        }
    auto s = query();
    s["n_win"] = "16";
    const CohRequest q = parse_coh_request(s, 65);
    const nlohmann::json r =
        nlohmann::json::parse(coh_reply(q, ring.snapshot(CHAIN, q.n_win, q.lag)).dump());
    BOOST_CHECK_EQUAL(r.at("win_lo").get<uint64_t>(), 100u);
    BOOST_CHECK_EQUAL(r.at("win_hi").get<uint64_t>(), 115u);
    BOOST_CHECK_EQUAL(r.at("fleet_now").get<int64_t>(), (115 * N_REC + 3) * HOPS);
    BOOST_CHECK_EQUAL(r.at("prns").size(), 1u);
    const nlohmann::json& row = r.at("prns").at("7");
    BOOST_CHECK_EQUAL(row.size(), 13u);
    for (const auto& kv : row.items())
        BOOST_CHECK_MESSAGE(!kv.value().is_null(), kv.key() << " is null");
    BOOST_CHECK_EQUAL(row.at("n_src").get<int>(), 3);
    BOOST_CHECK_EQUAL(row.at("n_rec").get<int>(), 64);
    BOOST_CHECK_EQUAL(row.at("per_inst").size(), 3u);
    BOOST_CHECK(row.at("dropped").is_array());
}
