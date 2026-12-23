#define BOOST_TEST_MODULE "test_gnss_nav_symbols"

#include "gnssNavSym.hpp"     // for nav_conf
#include "gnssNavSymbols.hpp" // for NavSymbolTrack

#include <algorithm> // for nth_element
#include <boost/test/included/unit_test.hpp>
#include <cmath>   // for sqrt, abs, pow
#include <complex> // for complex, polar
#include <random>  // for mt19937, normal_distribution
#include <vector>  // for vector

using cd = std::complex<double>;
using gnss::NavSymbolTrack;

namespace {

constexpr int SYM_REC = 10;          // records per symbol (L5: 10 ms symbols, 1 ms records)
constexpr long long REC_SAMP = 1000; // samples per record
constexpr double REC_DT = 1e-3;
constexpr double OFFSET = M_PI / 2; // data carrier ahead of the pilot's

// Records of one satellite: unit pilot and data amplitude per record, a residual carrier common
// to both, symbol boundaries at boundary0 + k * SYM_REC records, and complex noise of rms sigma
// per record and component.
struct Sky {
    double boundary0 = 3.37;  // records
    double resid_hz = 7.0;    // carrier left after the tracker, common to both components
    double sigma = 0.0;       // noise per record
    std::vector<int> symbols; // sign of symbol k, which starts at boundary0 + (k - 1) * SYM_REC
    std::mt19937 rng{1};

    int sign_at(double rec) const {
        const int k = (int)std::floor((rec - boundary0) / SYM_REC) + 1;
        return symbols[(size_t)k];
    }
    cd noise(double var) {
        std::normal_distribution<double> n(0.0, std::sqrt(var / 2));
        return {n(rng), n(rng)};
    }
    NavSymbolTrack::Rec record(long long r) {
        NavSymbolTrack::Rec out;
        out.seq = r * REC_SAMP;
        out.utc = 1000.0 + r * REC_DT;
        const cd carrier = std::polar(1.0, 0.4 + 2 * M_PI * resid_hz * (r + 0.5) * REC_DT);
        out.pilot = carrier + noise(sigma * sigma);
        // The boundary in this record, if any, at fraction f of it.
        const double b = boundary0 + std::ceil((r - boundary0) / SYM_REC) * SYM_REC;
        const double f = (b >= r && b < r + 1) ? b - r : 1.0;
        const cd turn = carrier * std::polar(1.0, OFFSET);
        const cd head = turn * (double)sign_at(r) * f + noise(sigma * sigma * f);
        const cd tail =
            f < 1.0 ? turn * (double)sign_at(b) * (1.0 - f) + noise(sigma * sigma * (1.0 - f))
                    : cd(0.0, 0.0);
        out.head = head;
        out.data = head + tail;
        out.head_frac = f;
        return out;
    }
};

std::vector<int> random_symbols(int n, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<int> s((size_t)n);
    for (int& v : s)
        v = (rng() & 1) ? 1 : -1;
    return s;
}

// The decisions against the sky's symbols, symbol 0 of the stream being the sky's symbol
// first_k: the count of disagreements after the overall sign that fits best.
int errors(const NavSymbolTrack& t, const std::vector<int>& sky, int first_k) {
    int agree = 0, n = 0;
    long long k = t.n_sym - (long long)t.sym.size();
    for (int8_t s : t.sym) {
        agree += (s == sky[(size_t)(first_k + k)]) ? 1 : 0;
        ++k;
        ++n;
    }
    return std::min(agree, n - agree);
}

} // namespace

// Noiseless: every whole symbol is decided, in order, from the second whole one (the first leads
// its reference), and the stream starts at its boundary.
BOOST_AUTO_TEST_CASE(noiseless_symbols_in_order) {
    Sky sky;
    sky.symbols = random_symbols(200, 2);
    NavSymbolTrack t(SYM_REC, 1, REC_SAMP, REC_DT, true, OFFSET, 1000);
    const int n_rec = 1500;
    for (long long r = 0; r < n_rec; ++r)
        t.push(sky.record(r));
    // Symbol 1 (from boundary0) is the first whole one. Symbols 2 to the next-to-last whole one
    // are decided: each waits for the next to end.
    const int whole = (int)std::floor((n_rec - sky.boundary0) / SYM_REC);
    BOOST_CHECK_EQUAL(t.n_sym, whole - 2);
    BOOST_CHECK_EQUAL(errors(t, sky.symbols, 2), 0);
    BOOST_CHECK_CLOSE(t.t0, 1000.0 + (sky.boundary0 + SYM_REC) * REC_DT, 1e-9);
    // The reference is centred on each symbol, so the carrier left over turns it as it turns the
    // data, and only shortens it: 7 Hz over 30 ms keeps 93% of its length.
    BOOST_CHECK_SMALL(t.residual_rad, 1e-9);
    BOOST_CHECK_EQUAL(t.n_restart, 0);
    for (float v : t.soft)
        BOOST_CHECK_CLOSE(std::abs(v), 1.0 / 0.93, 1.0);
}

// The decisions keep their sign convention whatever carrier is left over and wherever the
// boundary falls, including at a record's start (head 0).
BOOST_AUTO_TEST_CASE(residual_carrier_and_boundary_positions) {
    for (double b0 : {0.0, 0.5, 0.999}) {
        for (double resid : {-20.0, 3.0, 20.0}) {
            Sky sky;
            sky.boundary0 = b0;
            sky.resid_hz = resid;
            sky.symbols = random_symbols(120, 3);
            NavSymbolTrack t(SYM_REC, 1, REC_SAMP, REC_DT, true, OFFSET, 1000);
            for (long long r = 0; r < 1000; ++r)
                t.push(sky.record(r));
            BOOST_TEST_CONTEXT("boundary0 " << b0 << " resid " << resid) {
                BOOST_CHECK_GT(t.n_sym, 90);
                BOOST_CHECK_EQUAL(errors(t, sky.symbols, 2), 0);
            }
        }
    }
}

// Per-symbol SNR of ~13 dB (10 records of unit amplitude in noise of 1 per record): few errors,
// and the SNR estimate is in the right range.
BOOST_AUTO_TEST_CASE(noisy_symbols) {
    Sky sky;
    sky.sigma = 1.0;
    sky.symbols = random_symbols(1100, 4);
    NavSymbolTrack t(SYM_REC, 1, REC_SAMP, REC_DT, true, OFFSET, 2000);
    for (long long r = 0; r < 10000; ++r)
        t.push(sky.record(r));
    BOOST_CHECK_GT(t.n_sym, 990);
    BOOST_CHECK_LT(errors(t, sky.symbols, 2), 10);
    BOOST_CHECK_GT(t.snr_db(), 5.0);
    BOOST_CHECK_LT(t.snr_db(), 20.0);
}

// A missing record (a dropped frame) starts a new stream, at the next whole symbol.
BOOST_AUTO_TEST_CASE(gap_restarts) {
    Sky sky;
    sky.symbols = random_symbols(200, 5);
    NavSymbolTrack t(SYM_REC, 1, REC_SAMP, REC_DT, true, OFFSET, 1000);
    for (long long r = 0; r < 500; ++r)
        t.push(sky.record(r));
    BOOST_CHECK_GT(t.n_sym, 40);
    for (long long r = 505; r < 1000; ++r)
        t.push(sky.record(r));
    BOOST_CHECK_EQUAL(t.n_restart, 1);
    BOOST_CHECK_EQUAL(t.n_end[NavSymbolTrack::END_GAP], 1);
    // The first boundary after the gap, at boundary0 + 510, starts symbol 52; symbol 53 is the
    // new stream's symbol 0.
    BOOST_CHECK_CLOSE(t.t0, 1000.0 + (sky.boundary0 + 520) * REC_DT, 1e-9);
    BOOST_CHECK_EQUAL(errors(t, sky.symbols, 53), 0);
}

// A boundary the records do not show makes a 20-record symbol, which restarts the stream.
BOOST_AUTO_TEST_CASE(missed_boundary_restarts) {
    Sky sky;
    sky.symbols = random_symbols(200, 6);
    NavSymbolTrack t(SYM_REC, 1, REC_SAMP, REC_DT, true, OFFSET, 1000);
    for (long long r = 0; r < 1000; ++r) {
        NavSymbolTrack::Rec rec = sky.record(r);
        if (r == 403) // the boundary at 403.37
            rec.head_frac = 1.0;
        t.push(rec);
    }
    // Symbols 40 and 41 run together; the stream restarts with symbol 42, so 43 is its first.
    BOOST_CHECK_EQUAL(t.n_restart, 1);
    BOOST_CHECK_EQUAL(t.n_end[NavSymbolTrack::END_PERIOD], 1);
    BOOST_CHECK_EQUAL(errors(t, sky.symbols, 43), 0);
}

// The caller's resets count by the reason it gives, and only for a stream with decisions.
BOOST_AUTO_TEST_CASE(resets_count_by_reason) {
    Sky sky;
    sky.symbols = random_symbols(200, 7);
    NavSymbolTrack t(SYM_REC, 1, REC_SAMP, REC_DT, true, OFFSET, 1000);
    t.reset(NavSymbolTrack::END_INPUT); // nothing decided yet
    for (long long r = 0; r < 300; ++r)
        t.push(sky.record(r));
    BOOST_REQUIRE_GT(t.n_sym, 0);
    t.reset(NavSymbolTrack::END_SLOT);
    t.reset(NavSymbolTrack::END_INPUT); // again nothing decided since
    BOOST_CHECK_EQUAL(t.n_restart, 1);
    BOOST_CHECK_EQUAL(t.n_end[NavSymbolTrack::END_SLOT], 1);
    BOOST_CHECK_EQUAL(t.n_end[NavSymbolTrack::END_INPUT], 0);
}

namespace {

// GW_1202-like records without a pilot: code periods of `period` records (2, a little off it with
// the code Doppler) whose first half (the ranging code) carries the data sign and whose second
// (the CSK code, zero in the replica) carries nothing, so a record holding a boundary has no
// head energy. A symbol is two periods, starting at period pair0, and a residual carrier turns
// every record.
//
// head_frac is as the head energy gives it, except for a boundary within `dead` of the record's
// start, which the tracker's head split does not see (its first hop); or, with `exact`, the
// boundary's place from the record's code model, as GnssNavSymbols' period_chips gives it, each
// record's model off the true one by up to `jitter` records.
struct GwSky {
    double boundary0 = 0.37; // first period boundary, records; period j starts at boundary0 + 2j
    double period = 2.0;     // records per code period
    int pair0 = 1;           // symbols start at periods pair0, pair0 + 2, ...
    int shift_at = -1;       // from this period on, the symbols start one period later
    double resid_hz = 40.0;
    double sigma = 0.0;
    double dead = 0.0;
    bool exact = false;
    double jitter = 0.0;
    int n_twice = 0; // with exact: boundaries that two records placed
    int last_j = -1;
    std::vector<int> symbols; // symbols[i + 1] covers periods pair0 + 2i and pair0 + 2i + 1
    std::mt19937 rng{7};

    cd noise(double var) {
        std::normal_distribution<double> n(0.0, std::sqrt(var / 2));
        return {n(rng), n(rng)};
    }
    int sign_of_period(int j) const {
        if (shift_at >= 0 && j >= shift_at)
            ++j;
        return symbols[(size_t)((j - pair0 + 2) / 2)];
    }
    NavSymbolTrack::Rec record(long long r) {
        NavSymbolTrack::Rec out;
        out.seq = r * REC_SAMP;
        out.utc = 1000.0 + r * REC_DT;
        const cd carrier = std::polar(1.0, 0.4 + 2 * M_PI * resid_hz * (r + 0.5) * REC_DT);
        double model = 0.0;
        if (jitter > 0.0)
            model = std::uniform_real_distribution<double>(-jitter, jitter)(rng);
        // The ranging halves [b, b + period / 2) of the periods that can overlap record [r, r + 1).
        out.head_frac = 1.0;
        const int jc = (int)std::floor((r - boundary0) / period);
        for (int j = jc - 1; j <= jc + 1; ++j) {
            const double b = boundary0 + period * j;
            if (j < 0)
                continue;
            const double len = std::min(b + 0.5 * period, r + 1.0) - std::max(b, (double)r);
            if (len > 0.0)
                out.data += carrier * (double)sign_of_period(j) * len + noise(sigma * sigma * len);
            const double bm = b + model;
            if (exact && bm >= r - NavSymbolTrack::PERIOD_LEAD && bm < r + 1) {
                out.head_frac = bm - r;
                n_twice += j == last_j;
                last_j = j;
            } else if (!exact && bm >= r + dead && bm < r + 1) {
                out.head_frac = 0.0; // the head is the previous period's CSK half
            }
        }
        return out;
    }
};

// The sky symbol a stream's symbol 0 is, from t0: its first period starts in the record t0
// labels, and that period's parity must be the symbols' own.
int gw_first_symbol(const NavSymbolTrack& t, const GwSky& sky) {
    const double r = std::round((t.t0 - 1000.0) / REC_DT);
    const int j = (int)std::lround((r - sky.boundary0) / sky.period);
    BOOST_CHECK_EQUAL((j - sky.pair0) % 2, 0);
    return (j - sky.pair0) / 2 + 1;
}

} // namespace

// Without a pilot: the pairing is found, the loop measures the carrier, and every symbol is
// decided, up to the stream's overall sign.
BOOST_AUTO_TEST_CASE(no_pilot_pairs_and_tracks_the_carrier) {
    for (double b0 : {0.37, 0.0, 0.93}) {
        for (int pair0 : {0, 1}) {
            GwSky sky;
            sky.boundary0 = b0;
            sky.pair0 = pair0;
            sky.symbols = random_symbols(1100, 8);
            NavSymbolTrack t(4, 2, REC_SAMP, REC_DT, false, 0.0, 2000);
            for (long long r = 0; r < 4000; ++r)
                t.push(sky.record(r));
            BOOST_TEST_CONTEXT("boundary0 " << b0 << " pair0 " << pair0) {
                BOOST_CHECK_GT(t.n_sym, 900);
                BOOST_CHECK_EQUAL(errors(t, sky.symbols, gw_first_symbol(t, sky)), 0);
                BOOST_CHECK_CLOSE(t.carrier_hz, 40.0, 1.0);
            }
        }
    }
}

// B3I's 20 ms periods: the carrier drifts 13 to 20 Hz off in a second, the loop with it, and comes
// back at once, as when a stale tracker is seeded anew. That can leave the loop half a cycle a
// period off. Seven seconds after each no decision may be inverted against its neighbour.
BOOST_AUTO_TEST_CASE(no_pilot_carrier_transients_leave_no_alternation) {
    const std::vector<int> sym = random_symbols(8000, 21);
    std::mt19937 rng(5);
    std::normal_distribution<double> g(0.0, 0.05);
    NavSymbolTrack t(20, 1, REC_SAMP, REC_DT, false, 0.0, 6000);
    double ph = 0.4;
    std::vector<bool> settled(sym.size(), false);
    for (long long r = 0; r < 20 * 6000; ++r) {
        const long long c = r % 12000, push = r / 12000;
        const double hz = 0.3 + (c < 1000 ? (13.0 + push % 8) * (double)c / 1000 : 0.0);
        ph += 2 * M_PI * hz * REC_DT;
        NavSymbolTrack::Rec rec;
        rec.seq = r * REC_SAMP;
        rec.utc = 1000.0 + r * REC_DT;
        rec.head_frac = r % 20 == 0 ? 0.0 : 1.0;
        rec.data = std::polar(1.0, ph) * (double)sym[(size_t)(r / 20)] + cd(g(rng), g(rng));
        settled[(size_t)(r / 20)] = c >= 8000;
        t.push(rec);
        BOOST_REQUIRE_LE(std::abs(t.carrier_hz), 12.5 + 1e-6);
    }
    BOOST_CHECK_EQUAL(t.n_restart, 0);
    const long long k0 = std::llround((t.t0 - 1000.0) / (20 * REC_DT));
    int inverted = 0, n = 0;
    const long long first = t.n_sym - (long long)t.sym.size();
    for (size_t i = 1; i < t.sym.size(); ++i) {
        const size_t k = (size_t)(k0 + first + (long long)i);
        if (!settled[k] || !settled[k - 1])
            continue;
        ++n;
        inverted += t.sym[i] * sym[k] != t.sym[i - 1] * sym[k - 1];
    }
    BOOST_CHECK_GT(n, 1900);
    BOOST_CHECK_EQUAL(inverted, 0);
}

// A loss of signal ends a pilot-less stream (end_if_lost, as GnssNavSymbols calls it after each
// record): the decisions after the loss belong to a new stream, decided without error once the
// satellite is back, instead of carrying on with a reference the loss may have turned.
BOOST_AUTO_TEST_CASE(no_pilot_loss_of_signal_ends_the_stream) {
    GwSky sky;
    sky.sigma = 0.1;
    sky.symbols = random_symbols(2500, 10);
    NavSymbolTrack t(4, 2, REC_SAMP, REC_DT, false, 0.0, 600);
    int ended = 0;
    for (long long r = 0; r < 9000; ++r) {
        NavSymbolTrack::Rec rec = sky.record(r);
        if (r >= 4000 && r < 6000) // 2 s without the satellite: noise alone
            rec.data = sky.noise(sky.sigma * sky.sigma);
        t.push(rec);
        if (t.end_if_lost(8.0))
            ++ended;
        if (r == 3999)
            BOOST_CHECK_EQUAL(t.n_restart, 0);
    }
    BOOST_CHECK_EQUAL(ended, 1);
    BOOST_CHECK_GE(t.n_restart, 1);
    // One end for the loss; the noise before the level is reached again may end others.
    BOOST_CHECK_EQUAL(t.n_end[NavSymbolTrack::END_LOST], 1);
    long long ends = 0;
    for (long long n : t.n_end)
        ends += n;
    BOOST_CHECK_EQUAL(ends, t.n_restart);
    BOOST_CHECK_GT(t.t0, 1000.0 + 4000 * REC_DT);
    // The 600 decisions held are all after the satellite came back (750 symbols ago).
    BOOST_CHECK_EQUAL(errors(t, sky.symbols, gw_first_symbol(t, sky)), 0);
}

// A stream that never reaches the level is not ended by it: noise alone carries on as one stream.
BOOST_AUTO_TEST_CASE(no_pilot_below_the_level_from_the_start_is_kept) {
    GwSky sky;
    sky.sigma = 0.1;
    sky.symbols = random_symbols(1000, 11);
    NavSymbolTrack t(4, 2, REC_SAMP, REC_DT, false, 0.0, 600);
    int ended = 0;
    for (long long r = 0; r < 3000; ++r) {
        NavSymbolTrack::Rec rec = sky.record(r);
        rec.data = sky.noise(sky.sigma * sky.sigma);
        t.push(rec);
        if (t.end_if_lost(8.0))
            ++ended;
    }
    BOOST_CHECK_EQUAL(ended, 0);
}

// Without a pilot, ~12 dB per symbol and a carrier of -55 Hz: few errors.
BOOST_AUTO_TEST_CASE(no_pilot_noisy) {
    GwSky sky;
    sky.sigma = 0.35;
    sky.resid_hz = -55.0;
    sky.symbols = random_symbols(3000, 9);
    NavSymbolTrack t(4, 2, REC_SAMP, REC_DT, false, 0.0, 3000);
    for (long long r = 0; r < 11000; ++r)
        t.push(sky.record(r));
    BOOST_CHECK_GT(t.n_sym, 2500);
    BOOST_CHECK_LT(errors(t, sky.symbols, gw_first_symbol(t, sky)), 0.01 * t.n_sym);
    BOOST_CHECK_CLOSE(t.carrier_hz, -55.0, 2.0);
}

namespace {

// A message with a run of one sign, run_len symbols long, every `every` symbols from symbol
// `first` (GuoWang's 3 s subframes hold runs of 40-50 symbols, and some satellites runs of
// hundreds), and random symbols between.
std::vector<int> runs_message(int n, unsigned seed, int every, int run_len, int first) {
    std::vector<int> s = random_symbols(n, seed);
    for (int i = first; i < n; i += every)
        for (int k = i + 1; k < std::min(n, i + run_len); ++k)
            s[(size_t)k] = s[(size_t)i];
    return s;
}

// GuoWang on the bladeRF: 4092-chip, 2 ms code periods at 2.046 Mcps, 1 ms records of 122880
// samples at 122.88 MHz.
constexpr double GW_CHIPS = 4092.0, GW_CHIP_RATE = 2.046e6, GW_FS = 122.88e6;
constexpr double GW_CARRIER = 1202.025e6;
constexpr long long GW_REC = 122880;

// The code argument a record carries for physical phase @p ph at sample @p seq, by the
// generators' C(n) = arg + n * cps.
double gw_arg(long double ph, long long seq, double dop) {
    const long double cps = (long double)(GW_CHIP_RATE / GW_FS * (1.0 + dop / GW_CARRIER));
    long double a = std::fmod(ph - (long double)seq * cps, (long double)GW_CHIPS);
    if (a < 0.0L)
        a += GW_CHIPS;
    return (double)a;
}

// BDS B2b: a 10230-chip, 1 ms code period, one symbol, per 1 ms record.
constexpr double B2B_CHIPS = 10230.0, B2B_CHIP_RATE = 10.23e6, B2B_CARRIER = 1207.14e6;

// Records of one B2b satellite, without a pilot, on the GW_FS record grid. Nearly every record
// holds a boundary, and the code Doppler carries the boundaries across the record edges, one
// crossing per carrier / |dop| records. The head is the tracker's (the data before the record's
// first boundary past its first hop, `dead`; all of it where there is none), split_frac where
// that is, and head_frac the code model's, each record's model off by up to `jitter` chips.
struct OneRecSky {
    double dop = 0.0;
    double arg = 1234.5; // the code model's C(n) = arg + n * cps
    double dead = 0.01;
    double jitter = 2.0; // ~8 records' drift at 30 kHz: the lead decision flips at a crossing
    double resid_hz = 7.0;
    double sigma = 0.05;
    long long seq0 = 251206892912640LL;
    long long n0 = -1;        // the code period at record 0's start, less one
    std::vector<int> symbols; // symbols[n - n0]: the sign of code period n
    std::mt19937 rng{5};

    cd noise(double var) {
        std::normal_distribution<double> n(0.0, std::sqrt(var / 2));
        return {n(rng), n(rng)};
    }
    NavSymbolTrack::Rec record(long long r) {
        const long double cps = (long double)(B2B_CHIP_RATE / GW_FS * (1.0 + dop / B2B_CARRIER));
        const long long seq = seq0 + r * GW_REC;
        const long double c0 = (long double)arg + (long double)seq * cps; // the record's start
        long long n = (long long)std::floor(c0 / (long double)B2B_CHIPS);
        if (n0 < 0)
            n0 = n - 1;
        const cd carrier = std::polar(1.0, 0.4 + 2 * M_PI * resid_hz * (r + 0.5) * REC_DT);
        NavSymbolTrack::Rec out;
        out.seq = seq;
        out.utc = 1000.0 + r * REC_DT;
        for (double from = 0.0; from < 1.0; ++n) {
            const double edge = (double)(((long double)(n + 1) * B2B_CHIPS - c0) / (cps * GW_REC));
            const double to = std::min(edge, 1.0);
            const cd part = carrier * (double)symbols[(size_t)(n - n0)] * (to - from)
                            + noise(sigma * sigma * (to - from));
            out.data += part;
            if (out.split_frac >= 1.0)
                out.head += part;
            if (out.split_frac >= 1.0 && edge >= dead && edge < 1.0)
                out.split_frac = edge;
            from = to;
        }
        const double a = arg + std::uniform_real_distribution<double>(-jitter, jitter)(rng);
        out.head_frac =
            gnss::period_edge_frac(a, dop, seq, GW_REC, B2B_CHIP_RATE, GW_FS, B2B_CARRIER, 1.0,
                                   B2B_CHIPS, NavSymbolTrack::PERIOD_LEAD);
        return out;
    }
};

} // namespace

// GuoWang's 2 ms, 4092-chip periods on 1 ms records: the code phase places a boundary in the
// record it falls in, and one just before a record's start in that record too, negative; and
// successive boundaries are one period, L / cps samples, apart.
BOOST_AUTO_TEST_CASE(period_edge_frac_places_gw_boundaries) {
    constexpr double L = GW_CHIPS, CHIP = GW_CHIP_RATE, FS = GW_FS, FC = GW_CARRIER;
    constexpr long long REC = GW_REC;
    constexpr double LEAD = NavSymbolTrack::PERIOD_LEAD;
    const long long seq0 = 251206892912640LL; // ~24 days after sample 0
    for (double dop : {-30000.0, 0.0, 21234.5}) {
        BOOST_TEST_CONTEXT("doppler " << dop) {
            const double cps = CHIP / FS * (1.0 + dop / FC);
            // A boundary LEAD / 2 before record 1's start, then one 2 LEAD before it.
            const double a1 = gw_arg(L - (1.0L - 0.5 * LEAD) * REC * (long double)cps, seq0, dop);
            BOOST_CHECK_CLOSE(
                gnss::period_edge_frac(a1, dop, seq0, REC, CHIP, FS, FC, 1.0, L, LEAD),
                1.0 - 0.5 * LEAD, 1e-6);
            BOOST_CHECK_CLOSE(
                gnss::period_edge_frac(a1, dop, seq0 + REC, REC, CHIP, FS, FC, 1.0, L, LEAD),
                -0.5 * LEAD, 1e-3);
            const double a2 = gw_arg(L - (1.0L - 2.0 * LEAD) * REC * (long double)cps, seq0, dop);
            BOOST_CHECK_EQUAL(
                gnss::period_edge_frac(a2, dop, seq0 + REC, REC, CHIP, FS, FC, 1.0, L, LEAD), 1.0);

            double last = -1.0;
            int n = 0;
            for (int r = 0; r < 4000; ++r) {
                const double f = gnss::period_edge_frac(1234.5, dop, seq0 + r * REC, REC, CHIP, FS,
                                                        FC, 1.0, L, LEAD);
                BOOST_REQUIRE(f >= -LEAD && f <= 1.0);
                if (f >= 1.0)
                    continue;
                const double edge = ((double)r + f) * REC; // samples after seq0
                if (last >= 0.0 && edge - last < 1.0)
                    continue; // the previous record's boundary, placed again
                if (last >= 0.0)
                    BOOST_CHECK_SMALL(edge - last - L / cps, 1e-3);
                last = edge;
                ++n;
            }
            BOOST_CHECK(n >= 1999 && n <= 2001);
        }
    }
}

// The code Doppler moves GuoWang's boundaries across the record edges (every second here). From
// the head energy a boundary is lost while it sits in a record's first hop (dead), and the
// stream restarts at each crossing. Placed from the code phase, by record models that differ by
// up to 2e-3 records, so that some boundaries are placed by two records, the stream is kept, its
// symbols start on the boundaries, and every symbol is decided.
BOOST_AUTO_TEST_CASE(exact_edges_keep_the_gw_stream) {
    for (double period : {2.0 - 2e-3, 2.0 + 2e-3}) {
        GwSky energy, code;
        for (GwSky* sky : {&energy, &code}) {
            sky->period = period;
            sky->sigma = 0.1;
            sky->symbols = random_symbols(3000, 13);
        }
        energy.dead = 0.01;
        code.exact = true;
        code.jitter = 2e-3;
        NavSymbolTrack te(4, 2, REC_SAMP, REC_DT, false, 0.0, 3000);
        NavSymbolTrack tc(4, 2, REC_SAMP, REC_DT, false, 0.0, 3000, false, true);
        for (long long r = 0; r < 10000; ++r) {
            te.push(energy.record(r));
            tc.push(code.record(r));
        }
        BOOST_TEST_CONTEXT("period " << period) {
            BOOST_CHECK_GE(te.n_end[NavSymbolTrack::END_PERIOD], 5);
            BOOST_CHECK_EQUAL(tc.n_restart, 0);
            BOOST_CHECK_GT(code.n_twice, 0);
            BOOST_CHECK_GT(tc.n_sym, 2300);
            BOOST_CHECK_EQUAL(errors(tc, code.symbols, gw_first_symbol(tc, code)), 0);
            const double j = ((tc.t0 - 1000.0) / REC_DT - code.boundary0) / period;
            BOOST_CHECK_SMALL(j - std::round(j), 2e-3);
        }
    }
}

// B2b's one-record periods, the boundaries placed from the code phase, at a code Doppler that
// carries them across a record edge twice in the run. Either way the stream is kept and every
// symbol is decided in order: none holds the next one's data while its boundary sits just
// before a record's start, and none is lost where the records' models disagree on which side of
// PERIOD_LEAD it is.
BOOST_AUTO_TEST_CASE(exact_edges_keep_one_record_periods) {
    for (double dop : {-30000.0, 30000.0}) {
        OneRecSky sky;
        sky.dop = dop;
        sky.symbols = random_symbols(90100, 17);
        NavSymbolTrack t(1, 1, GW_REC, REC_DT, false, 0.0, 90100, false, true);
        for (long long r = 0; r < 90000; ++r)
            t.push(sky.record(r));
        BOOST_TEST_CONTEXT("doppler " << dop) {
            BOOST_CHECK_EQUAL(t.n_restart, 0);
            BOOST_CHECK_GT(t.n_sym, 89900);
            // The code period stream symbol 0 starts, from t0.
            const long double s =
                (long double)sky.seq0 + (long double)((t.t0 - 1000.0) / REC_DT) * GW_REC;
            const long double cps =
                (long double)(B2B_CHIP_RATE / GW_FS * (1.0 + dop / B2B_CARRIER));
            const long long n = std::llround(((long double)sky.arg + s * cps) / B2B_CHIPS);
            BOOST_CHECK_EQUAL(errors(t, sky.symbols, (int)(n - sky.n0)), 0);
        }
    }
}

// Without a pilot, 1 ms symbols at 6 dB (36 dB-Hz): over a minute the stream's sign never turns,
// and the errors stay near the 0.24% of a known carrier phase.
BOOST_AUTO_TEST_CASE(no_pilot_weak_symbols_keep_their_sign) {
    OneRecSky sky;
    sky.sigma = 0.5;
    sky.symbols = random_symbols(60100, 19);
    NavSymbolTrack t(1, 1, GW_REC, REC_DT, false, 0.0, 59000, false, true);
    for (long long r = 0; r < 60000; ++r)
        t.push(sky.record(r));
    BOOST_CHECK_EQUAL(t.n_restart, 0);
    BOOST_CHECK_CLOSE(t.carrier_hz, sky.resid_hz, 10.0);
    const long double s = (long double)sky.seq0 + (long double)((t.t0 - 1000.0) / REC_DT) * GW_REC;
    const long double cps = (long double)(B2B_CHIP_RATE / GW_FS);
    const long long n = std::llround(((long double)sky.arg + s * cps) / B2B_CHIPS);
    BOOST_CHECK_LT(errors(t, sky.symbols, (int)(n - sky.n0)), 0.0035 * t.sym.size());
}

// Where the message holds one sign for a while, both pairings give the same symbols. At ~11 dB
// a pairing changed at the first crossing of the two running means flips there; with the
// hysteresis it holds, and the stream is kept on the right pairing.
BOOST_AUTO_TEST_CASE(no_pilot_long_runs_keep_the_pairing) {
    GwSky sky;
    sky.sigma = 0.6;
    sky.exact = true;
    sky.symbols = runs_message(8000, 14, 750, 300, 450);
    NavSymbolTrack loose(4, 2, REC_SAMP, REC_DT, false, 0.0, 8000, false, true, 0);
    NavSymbolTrack held(4, 2, REC_SAMP, REC_DT, false, 0.0, 8000, false, true);
    for (long long r = 0; r < 30000; ++r) {
        const NavSymbolTrack::Rec rec = sky.record(r);
        loose.push(rec);
        held.push(rec);
    }
    BOOST_CHECK_GT(loose.n_end[NavSymbolTrack::END_PAIRING], 0);
    BOOST_CHECK_EQUAL(held.n_restart, 0);
    BOOST_CHECK_GT(held.n_sym, 7300);
    BOOST_CHECK_LT(errors(held, sky.symbols, gw_first_symbol(held, sky)), 0.01 * held.n_sym);
}

// A pairing that has become wrong (the symbols start one period later from 10 s on) is
// changed within ~2 s, once, and the new stream is paired the new way.
BOOST_AUTO_TEST_CASE(no_pilot_pairing_change_is_followed) {
    GwSky sky;
    sky.sigma = 0.5;
    sky.exact = true;
    sky.shift_at = 5000;
    sky.symbols = random_symbols(6000, 15);
    NavSymbolTrack t(4, 2, REC_SAMP, REC_DT, false, 0.0, 3000, false, true);
    for (long long r = 0; r < 20000; ++r)
        t.push(sky.record(r));
    BOOST_CHECK_EQUAL(t.n_restart, 1);
    BOOST_CHECK_EQUAL(t.n_end[NavSymbolTrack::END_PAIRING], 1);
    const double shift_rec = sky.boundary0 + sky.period * sky.shift_at;
    const double start = (t.t0 - 1000.0) / REC_DT;
    BOOST_CHECK_GT(start, shift_rec);
    BOOST_CHECK_LT(start, shift_rec + 2000.0);
    const int j = (int)std::lround((start - sky.boundary0) / sky.period);
    BOOST_CHECK_EQUAL((j + 1 - sky.pair0) % 2, 0);
    BOOST_CHECK_LT(errors(t, sky.symbols, (j + 1 - sky.pair0) / 2 + 1), 0.01 * t.n_sym);
}

namespace {

// GLONASS P on the bladeRF: 4 ms symbols of a 1 s code (20440 chips at 5.11 Mcps), 1 ms
// records of 122880 samples at 122.88 MHz, on the nominal L2 carrier.
constexpr double P_SYM_CHIPS = 20440.0;
constexpr double P_CHIP_RATE = 5.11e6;
constexpr double P_FS = 122.88e6;
constexpr double P_CARRIER = 1246.0e6;
constexpr long long P_REC = 122880;

// The code argument a record carries for physical phase @p ph at sample @p seq, reduced mod
// the symbol (as record_cp_mod_chips does), by the generators' C(n) = arg + n * cps.
double p_arg(double ph, long long seq, double dop) {
    const long double cps = (long double)(P_CHIP_RATE / P_FS * (1.0 + dop / P_CARRIER));
    long double a = std::fmod((long double)ph - (long double)seq * cps, (long double)P_SYM_CHIPS);
    if (a < 0.0L)
        a += P_SYM_CHIPS;
    return (double)a;
}

} // namespace

// The edges a record stream finds sit one symbol apart on the code's own clock, L / cps samples,
// however far from sample 0 the records are, and a record without one says so.
BOOST_AUTO_TEST_CASE(symbol_edge_frac_spacing) {
    for (double dop : {-4321.0, 0.0, 3150.5}) {
        const double cps = P_CHIP_RATE / P_FS * (1.0 + dop / P_CARRIER);
        const long long seq0 = 151234567890123LL; // ~14 days after sample 0
        const double arg = p_arg(1234.5, seq0, dop);
        double last_edge = -1.0;
        int n_edges = 0;
        for (int r = 0; r < 4000; ++r) {
            const long long seq = seq0 + (long long)r * P_REC;
            const double f = gnss::symbol_edge_frac(arg, dop, seq, P_REC, P_CHIP_RATE, P_FS,
                                                    P_CARRIER, 1.0, P_SYM_CHIPS);
            BOOST_REQUIRE(f >= 0.0 && f <= 1.0);
            if (f >= 1.0)
                continue;
            const double edge = (double)(r * P_REC) + f * (double)P_REC; // samples after seq0
            if (last_edge >= 0.0)
                BOOST_CHECK_SMALL(edge - last_edge - P_SYM_CHIPS / cps, 1e-3);
            last_edge = edge;
            ++n_edges;
        }
        BOOST_TEST_CONTEXT("doppler " << dop) {
            BOOST_CHECK_EQUAL(n_edges, 1000);
            // The first edge: the phase starts 1234.5 chips into a symbol.
            const double f0 = gnss::symbol_edge_frac(arg, dop, seq0 + 3 * P_REC, P_REC, P_CHIP_RATE,
                                                     P_FS, P_CARRIER, 1.0, P_SYM_CHIPS);
            BOOST_CHECK_CLOSE(f0, ((P_SYM_CHIPS - 1234.5) / cps - 3.0 * P_REC) / P_REC, 1e-6);
        }
    }
}

namespace {

// Records of a data-modulated long-code signal, as GnssNavSymbols feeds them under
// symbol_chips: symbols of sym_rec records (a little off 4, so the edges drift across the
// record grid), a residual carrier, and the record holding an edge dropped, its edge position
// kept.
struct LongSky {
    double edge0 = 0.6;      // the first symbol edge, records
    double sym_rec = 4.0003; // records per symbol
    double resid_hz = 25.0;
    double sigma = 0.0;
    std::vector<int> symbols; // symbols[k + 1] starts at edge0 + k * sym_rec
    std::mt19937 rng{11};

    cd noise(double var) {
        std::normal_distribution<double> n(0.0, std::sqrt(var / 2));
        return {n(rng), n(rng)};
    }
    NavSymbolTrack::Rec record(long long r) {
        NavSymbolTrack::Rec out;
        out.seq = r * REC_SAMP;
        out.utc = 1000.0 + r * REC_DT;
        const double k = std::ceil((r - edge0) / sym_rec); // the next edge's symbol count
        const double e = edge0 + k * sym_rec;
        if (e < r + 1.0) {
            out.head_frac = e - r;
            return out; // dropped: no data
        }
        const cd carrier = std::polar(1.0, 0.4 + 2 * M_PI * resid_hz * (r + 0.5) * REC_DT);
        out.data = carrier * (double)symbols[(size_t)k] + noise(sigma * sigma);
        return out;
    }
};

} // namespace

// With the edge records dropped, the edge crossing the record grid shortens or lengthens one
// symbol by a record: short_ok keeps the stream through either, and without it a short one
// restarts the stream.
BOOST_AUTO_TEST_CASE(dropped_edges_keep_the_stream) {
    for (double sym_rec : {4.0003, 3.9997}) {
        LongSky sky;
        sky.sym_rec = sym_rec;
        sky.symbols = random_symbols(6000, 12);
        // It holds the decisions after the loop has found the carrier (~130 symbols).
        NavSymbolTrack keep(4, 1, REC_SAMP, REC_DT, false, 0.0, 4700, true);
        NavSymbolTrack strict(4, 1, REC_SAMP, REC_DT, false, 0.0, 6000);
        for (long long r = 0; r < 20000; ++r) {
            keep.push(sky.record(r));
            strict.push(sky.record(r));
        }
        BOOST_TEST_CONTEXT("records per symbol " << sym_rec) {
            BOOST_CHECK_EQUAL(keep.n_restart, 0);
            BOOST_CHECK_GT(keep.n_sym, 4900);
            // Symbol 0 of the stream starts at the edge t0 labels, edge j, which starts sky
            // symbol j + 1.
            const int j = (int)std::lround(((keep.t0 - 1000.0) / REC_DT - sky.edge0) / sym_rec);
            BOOST_CHECK_EQUAL(errors(keep, sky.symbols, j + 1), 0);
            // The newest decision's start is the edge n_sym - 1 symbols after symbol 0's.
            BOOST_CHECK_SMALL((keep.t_last - 1000.0) / REC_DT - sky.edge0
                                  - (double)(j + keep.n_sym - 1) * sym_rec,
                              1e-6);
            BOOST_CHECK_CLOSE(keep.carrier_hz, 25.0, 1.0);
            if (sym_rec < 4.0)
                BOOST_CHECK_GT(strict.n_restart, 0);
        }
    }
}

namespace {

// Each decision's conf as GnssNavSymbols gives it (from the track's state as it is decided), and
// whether it is wrong, for a stream of the sky's symbols with sky symbol 2 its symbol 0.
struct Graded {
    std::vector<int> conf;
    std::vector<float> soft;
    std::vector<bool> wrong;
};
Graded grade(Sky& sky, int n_rec) {
    NavSymbolTrack t(SYM_REC, 1, REC_SAMP, REC_DT, true, OFFSET, 10);
    Graded g;
    std::vector<int8_t> dec;
    for (long long r = 0; r < n_rec; ++r) {
        const long long n = t.n_sym;
        t.push(sky.record(r));
        if (t.n_sym == n + 1) {
            g.conf.push_back(gnss::nav_conf(t.llr.back()));
            g.soft.push_back(std::abs(t.soft.back()));
            dec.push_back(t.sym.back());
        }
    }
    BOOST_REQUIRE_EQUAL(t.n_restart, 0);
    // The stream's sign is open: take the one that agrees more.
    long long agree = 0;
    for (size_t k = 0; k < dec.size(); ++k)
        agree += dec[k] == sky.symbols[2 + k] ? 1 : -1;
    for (size_t k = 0; k < dec.size(); ++k)
        g.wrong.push_back((agree >= 0) != (dec[k] == sky.symbols[2 + k]));
    return g;
}

double mean_conf(const Graded& g) {
    double m = 0.0;
    for (int c : g.conf)
        m += (double)c / (double)g.conf.size();
    return m;
}

} // namespace

// A decision's conf (GnssNavSymbols' rows): it rises with the soft value and with the stream's
// SNR, its p is never far below the errors, and noise alone gives ~0. Its p runs high by up to
// ~5 here: the pilot's phase noise turns some of the signal across the axis, which counts it as
// noise.
BOOST_AUTO_TEST_CASE(conf_from_the_soft_value) {
    // ~5 dB per symbol: 10 records of unit amplitude in noise of 2.5 per record.
    Sky weak;
    weak.sigma = 2.5;
    weak.symbols = random_symbols(31000, 21);
    const Graded g = grade(weak, 300000);
    BOOST_REQUIRE_GT(g.conf.size(), 29000u);

    // Rises with the soft value.
    std::vector<float> sorted = g.soft;
    std::nth_element(sorted.begin(), sorted.begin() + sorted.size() / 2, sorted.end());
    const float median = sorted[sorted.size() / 2];
    double lo = 0.0, hi = 0.0;
    int n_lo = 0, n_hi = 0;
    for (size_t k = 0; k < g.conf.size(); ++k) {
        if (g.soft[k] < median) {
            lo += g.conf[k];
            ++n_lo;
        } else {
            hi += g.conf[k];
            ++n_hi;
        }
    }
    BOOST_CHECK_GT(hi / n_hi, 2.0 * lo / n_lo);

    // Its p against the errors, per conf band.
    const int edges[4] = {4, 16, 32, 64};
    for (int b = 0; b < 3; ++b) {
        int n = 0, err = 0;
        double p = 0.0;
        for (size_t k = 0; k < g.conf.size(); ++k) {
            if (g.conf[k] < edges[b] || g.conf[k] >= edges[b + 1])
                continue;
            ++n;
            err += g.wrong[k];
            p += 1.0 / (1.0 + std::pow(10.0, g.conf[k] / 16.0));
        }
        BOOST_TEST_CONTEXT("conf " << edges[b] << " to " << edges[b + 1] << ": " << n
                                   << " decisions, " << err << " wrong, " << p << " predicted") {
            BOOST_REQUIRE_GT(p, 10.0);
            BOOST_CHECK_GT(err, p / 8.0);
            BOOST_CHECK_LT(err, 1.5 * p);
        }
    }

    // Rises with the SNR (~9 dB).
    Sky strong;
    strong.sigma = 1.6;
    strong.symbols = random_symbols(3100, 22);
    BOOST_CHECK_GT(mean_conf(grade(strong, 30000)), 1.5 * mean_conf(g));

    // Noise alone: the pilot is noise as well, and conf stays near 0.
    Sky none;
    none.sigma = 30.0;
    none.symbols = random_symbols(3100, 23);
    NavSymbolTrack t(SYM_REC, 1, REC_SAMP, REC_DT, true, OFFSET, 10);
    std::vector<int> conf;
    for (long long r = 0; r < 30000; ++r) {
        const long long n = t.n_sym;
        t.push(none.record(r));
        if (t.n_sym == n + 1)
            conf.push_back(gnss::nav_conf(t.llr.back()));
    }
    BOOST_REQUIRE_GT(conf.size(), 2000u);
    std::nth_element(conf.begin(), conf.begin() + conf.size() / 2, conf.end());
    BOOST_CHECK_LE(conf[conf.size() / 2], 4);
}
