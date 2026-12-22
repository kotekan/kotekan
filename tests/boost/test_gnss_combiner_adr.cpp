#define BOOST_TEST_MODULE "test_gnss_combiner_adr"

#include "Config.hpp"            // for Config
#include "gnssCombinerChain.hpp" // for CombinerChain
#include "gnssHostRows.hpp"      // for RestGet
#include "gnssInputGap.hpp"      // for note_input_gap
#include "gnssRecord.hpp"        // for record_stride, REC_*, RECORD_UTC_SLOT

#include "json.hpp" // for json

#include <algorithm> // for nth_element
#include <boost/test/included/unit_test.hpp>
#include <chrono>     // for milliseconds
#include <cmath>      // for sin, lround, abs
#include <complex>    // for complex, polar
#include <cstdlib>    // for mkdtemp
#include <cstring>    // for memcpy
#include <filesystem> // for remove_all
#include <fstream>    // for ifstream
#include <iterator>   // for istreambuf_iterator
#include <random>     // for mt19937, normal_distribution
#include <string>     // for string, to_string
#include <thread>     // for sleep_for
#include <vector>     // for vector

using json = nlohmann::json;
using cd = std::complex<double>;

namespace {

constexpr double DT = 1e-3;   // record spacing (s)
constexpr double T0 = 1.8e9;  // capture UTC of record 0
constexpr double DCMD = 0.25; // commanded carrier-phase increment per record (cycles)

// The prompt's phase at record k (cycles): a 2 Hz residual under a slow 0.3-cycle swing.
double phase(int k) {
    const double t = k * DT;
    return 0.3 * std::sin(2.0 * M_PI * t / 3.0) + 2.0 * t;
}

struct Result {
    double err_max = 0.0; // largest |adr_cycles - truth| once the arc has its first increment
    int slips = 0;        // whole-cycle steps in that error
    int emits = 0;        // emits checked
    int arcs = 0;         // arc ids seen
    int lag_min = 1 << 30, lag_max = 0; // the emit's record less adr_records
};

// Zero records (bladeRFInput's fill for lost samples): @p len of every BLANK_EVERY after record
// 100, at phases that cover every quadrant.
constexpr int BLANK_EVERY = 300;
bool blank(int k, int len) {
    return len > 0 && k > 100 && k % BLANK_EVERY < len;
}

// One pilot PRN through a full-cycle combiner: unit prompt at phase(k) plus complex noise of
// @p sigma per component. The ADR is the commanded sum less the prompt's phase change since the
// arc's first record (record 1: record 0 has no predecessor). @p blank_len zero records per
// BLANK_EVERY (see blank()); the error is not checked over a zero run and the blocks after it.
Result run(int sum_records, double sigma, int n, int blank_len = 0) {
    kotekan::Config config;
    config.update_config(json{{"log_level", "warn"},
                              {"c",
                               {{"n_elements", 1},
                                {"n_prn", 1},
                                {"fft_len", 64},
                                {"integration_length", 20},
                                {"adr_full_cycle", true},
                                {"adr_sum_records", sum_records}}}});
    // Each chain registers its metrics under its name, which a later one must not reuse.
    static int runs = 0;
    gnss::CombinerChain chain(config, "/c", "c" + std::to_string(runs++));
    // get_status, as the REST server calls it.
    const gnss::RestGet status = chain.rest_verbs().at(0).get;
    const int stride = gnss::record_stride(1);
    std::vector<float> rec(stride), out(stride);
    std::mt19937 rng(7);
    std::normal_distribution<double> g;
    Result r;
    long prev_cycles = 0;
    int last_arc = -1;
    for (int k = 0; k < n; ++k) {
        std::fill(rec.begin(), rec.end(), 0.0f);
        cd a = std::polar(1.0, 2.0 * M_PI * phase(k)) + sigma * cd(g(rng), g(rng));
        if (blank(k, blank_len))
            a = 0.0;
        rec[gnss::REC_PRN] = 5.0f;
        rec[gnss::REC_P_RE] = (float)a.real();
        rec[gnss::REC_P_IM] = (float)a.imag();
        rec[gnss::REC_P_ENERGY] = 1.0f;
        rec[gnss::REC_NCHAN] = 1.0f;
        rec[gnss::REC_CPHASE] = (float)DCMD;
        const double utc = T0 + k * DT;
        std::memcpy(&rec[gnss::RECORD_UTC_SLOT], &utc, sizeof(utc));
        if (!chain.ingest(rec.data(), k))
            continue;
        chain.emit(out.data());
        const json row = status({}).at(0);
        const int ke = (int)std::lround((row.at("utc").get<double>() - T0) / DT);
        const int arc = row.at("adr_arc").get<int>();
        if (arc != last_arc && arc > 0)
            r.arcs++;
        last_arc = arc;
        if (ke < 1 + 2 * sum_records)
            continue; // the arc's first block has not closed
        if (blank_len > 0 && ke > 100 && ke % BLANK_EVERY < blank_len + 2 * sum_records)
            continue; // the residual across the zero run is not measured yet
        const int lag = ke - row.at("adr_records").get<int>();
        r.lag_min = std::min(r.lag_min, lag);
        r.lag_max = std::max(r.lag_max, lag);
        const double truth = DCMD * (ke - 1) - (phase(ke) - phase(1));
        const double err = row.at("adr_cycles").get<double>() - truth;
        const long cycles = std::lround(err);
        if (r.emits > 0)
            r.slips += (int)std::abs(cycles - prev_cycles);
        prev_cycles = cycles;
        r.err_max = std::max(r.err_max, std::abs(err));
        r.emits++;
    }
    return r;
}

// adr_absolute: the tracker's commanded phase Phi_cmd(k) = 0.3 + k * DBIG cycles, shipped as
// float32 increments (slot 15, rounded by 0.0015 cycles: 6 cycles over 4000 records if summed
// as shipped) and as the replica phase psi = (ang0 - phi0)/2pi, with an arbitrary NCO share
// phi0. The received phase is Phi_cmd(k) - phase(k). From record @p jump_at on, psi is moved
// a third of a cycle, as a carrier trim would.
struct AbsResult {
    double dist_max = 0.0; // largest distance of adr_cycles - truth from a multiple of mod
    int slips = 0;         // changes of that multiple
    int abs_emits = 0;     // emits with adr_abs
    int rel_emits = 0;     // emits on an arc without it
};

AbsResult run_abs(int sum_records, bool full_cycle, int n, int jump_at = -1) {
    constexpr double DBIG = 48549.123456;
    kotekan::Config config;
    config.update_config(json{{"log_level", "error"},
                              {"c",
                               {{"n_elements", 1},
                                {"n_prn", 1},
                                {"fft_len", 64},
                                {"integration_length", 20},
                                {"adr_full_cycle", full_cycle},
                                {"adr_sum_records", sum_records},
                                {"adr_absolute", true}}}});
    static int runs = 0;
    gnss::CombinerChain chain(config, "/c", "abs" + std::to_string(runs++));
    const gnss::RestGet status = chain.rest_verbs().at(0).get;
    const int stride = gnss::record_stride(1);
    std::vector<float> rec(stride), out(stride);
    const double mod = full_cycle ? 1.0 : 0.5;
    const auto phi_cmd = [](int k) { return 0.3 + k * DBIG; };
    AbsResult r;
    long prev_m = 0;
    for (int k = 0; k < n; ++k) {
        std::fill(rec.begin(), rec.end(), 0.0f);
        const cd a = std::polar(1.0, 2.0 * M_PI * phase(k));
        rec[gnss::REC_PRN] = 5.0f;
        rec[gnss::REC_P_RE] = (float)a.real();
        rec[gnss::REC_P_IM] = (float)a.imag();
        rec[gnss::REC_P_ENERGY] = 1.0f;
        rec[gnss::REC_NCHAN] = 1.0f;
        rec[gnss::REC_CPHASE] = (float)DBIG;
        const double nco = std::remainder(0.37 * k * k / 1000.0, 1.0); // cycles
        double psi = std::fmod(phi_cmd(k), 1.0) + (jump_at >= 0 && k >= jump_at ? 0.33 : 0.0);
        rec[gnss::REC_PHI0] = (float)(2.0 * M_PI * nco);
        rec[gnss::REC_ANG0] = (float)(2.0 * M_PI * (psi + nco - std::floor(psi + nco)));
        const double utc = T0 + k * DT;
        std::memcpy(&rec[gnss::RECORD_UTC_SLOT], &utc, sizeof(utc));
        if (!chain.ingest(rec.data(), k))
            continue;
        chain.emit(out.data());
        const json row = status({}).at(0);
        if (!row.at("adr_abs").get<bool>()) {
            r.rel_emits += row.at("adr_arc").get<int>() > 0;
            continue;
        }
        BOOST_CHECK_EQUAL(row.at("adr_abs_mod").get<double>(), mod);
        BOOST_CHECK_EQUAL(row.at("adr_origin_hop").get<long long>(), 0);
        const int ke = (int)std::lround((row.at("utc").get<double>() - T0) / DT);
        const double err = (row.at("adr_cycles").get<double>() - (phi_cmd(ke) - phase(ke))) / mod;
        const long m = std::lround(err);
        if (r.abs_emits > 0)
            r.slips += (int)std::abs(m - prev_m);
        prev_m = m;
        r.dist_max = std::max(r.dist_max, mod * std::abs(err - m));
        r.abs_emits++;
    }
    return r;
}

// A data signal: a nav bit, random, that may flip at the code-period boundary every @p period
// records, at fraction @p f into the record holding it (whose head segment is exported, as the
// tracker does). The residual is @p hz under a slow swing, and @p sigma the noise per axis of a
// record. Counts, from record 500 on, the half-cycle steps of adr_cycles less the prompt's phase,
// from its level over the first emits (the arc's own constant).
struct BitResult {
    int slips = 0;
    int emits = 0;
    double lock = 0.0;
    double loop_hz = 0.0;
    double rate_rms = 0.0;  // of carrier_hz_resid less the prompt's rate, Hz
    double sigma_phi = 0.0; // median
};

BitResult run_bits(bool wipe, int period, double f, double sigma, double hz, int n) {
    kotekan::Config config;
    config.update_config(json{{"log_level", "warn"},
                              {"c",
                               {{"n_elements", 1},
                                {"n_prn", 1},
                                {"fft_len", 64},
                                {"integration_length", 20},
                                {"adr_sum_records", wipe ? 4 : 1},
                                {"adr_wipe_signs", wipe}}}});
    static int runs = 0;
    gnss::CombinerChain chain(config, "/c", "bits" + std::to_string(runs++));
    const gnss::RestGet status = chain.rest_verbs().at(0).get;
    const int stride = gnss::record_stride(1);
    std::vector<float> rec(stride), out(stride);
    std::mt19937 rng(11);
    std::normal_distribution<double> g;
    std::bernoulli_distribution flip(0.5);
    const auto phase = [hz](double t) { return 0.3 * std::sin(2.0 * M_PI * t / 3.0) + hz * t; };
    const auto at = [&](double t) { return std::polar(1.0, 2.0 * M_PI * phase(t)); };
    BitResult r;
    double bit = 1.0;
    std::vector<double> err, jitter;
    for (int k = 0; k < n; ++k) {
        std::fill(rec.begin(), rec.end(), 0.0f);
        cd a, head = 0.0;
        if (k % period == period - 1) {
            const double next = flip(rng) ? -bit : bit;
            head = f * bit * at((k + f / 2) * DT) + sigma * std::sqrt(f) * cd(g(rng), g(rng));
            a = head + (1.0 - f) * next * at((k + (1.0 + f) / 2) * DT)
                + sigma * std::sqrt(1.0 - f) * cd(g(rng), g(rng));
            bit = next;
            rec[gnss::REC_PH_RE] = (float)head.real();
            rec[gnss::REC_PH_IM] = (float)head.imag();
            rec[gnss::REC_PH_ENERGY] = (float)f;
        } else {
            a = bit * at((k + 0.5) * DT) + sigma * cd(g(rng), g(rng));
        }
        rec[gnss::REC_PRN] = 5.0f;
        rec[gnss::REC_P_RE] = (float)a.real();
        rec[gnss::REC_P_IM] = (float)a.imag();
        rec[gnss::REC_P_ENERGY] = 1.0f;
        rec[gnss::REC_NCHAN] = 1.0f;
        rec[gnss::REC_CPHASE] = (float)DCMD;
        const double utc = T0 + k * DT;
        std::memcpy(&rec[gnss::RECORD_UTC_SLOT], &utc, sizeof(utc));
        if (!chain.ingest(rec.data(), k))
            continue;
        chain.emit(out.data());
        if (k < 500)
            continue;
        const json row = status({}).at(0);
        const int ke = (int)std::lround((row.at("utc").get<double>() - T0) / DT);
        const double truth = DCMD * ke - phase((ke + 0.5) * DT);
        err.push_back(row.at("adr_cycles").get<double>() - truth);
        // The fit's window is the integration_length records up to this one.
        const double t0 = (ke - 19) * DT, t1 = (ke + 1) * DT;
        const double rate = (phase(t1) - phase(t0)) / (t1 - t0);
        r.rate_rms += std::pow(row.at("carrier_hz_resid").get<double>() - rate, 2);
        jitter.push_back(row.at("sigma_phi").get<double>());
        r.lock = row.at("adr_loop_lock").get<double>();
        r.loop_hz = row.at("adr_loop_hz").get<double>();
    }
    std::vector<double> first(err.begin(), err.begin() + 101);
    std::nth_element(first.begin(), first.begin() + 50, first.end());
    long prev = 0;
    for (const double e : err) {
        const long m = std::lround((e - first[50]) / 0.5);
        r.slips += (int)std::abs(m - prev);
        prev = m;
    }
    r.emits = (int)err.size();
    r.rate_rms = std::sqrt(r.rate_rms / r.emits);
    std::nth_element(jitter.begin(), jitter.begin() + jitter.size() / 2, jitter.end());
    r.sigma_phi = jitter[jitter.size() / 2];
    return r;
}

// adr_end_lost: a signal at @p snr (power over noise power, per record), a pilot or a data signal
// with its sign free every 20 records, that is absent from record LOST_FROM to LOST_TO.
constexpr int LOST_FROM = 5000, LOST_TO = 7000;
struct LostResult {
    int arcs = 0;             // arc ids seen
    double held = 0.0;        // share of the emits outside the loss, and 1 s after it, held
    double held_lost = 0.0;   // and inside it, from 1 s in
    int slips_held = 0;       // steps of adr_cycles less the phase, within an arc with adr_held
    double shift = 0.0;       // its change across the loss, if one arc spans it
    bool judged_null = false; // adr_held is null in the first emit
};

LostResult run_lost(bool wipe, double snr, bool end_lost, int n, bool lose = true) {
    kotekan::Config config;
    config.update_config(json{{"log_level", "warn"},
                              {"c",
                               {{"n_elements", 1},
                                {"n_prn", 1},
                                {"fft_len", 64},
                                {"integration_length", 20},
                                {"adr_sum_records", 4},
                                {"adr_full_cycle", !wipe},
                                {"adr_wipe_signs", wipe},
                                {"adr_end_lost", end_lost}}}});
    static int runs = 0;
    gnss::CombinerChain chain(config, "/c", "lost" + std::to_string(runs++));
    const gnss::RestGet status = chain.rest_verbs().at(0).get;
    const int stride = gnss::record_stride(1);
    std::vector<float> rec(stride), out(stride);
    std::mt19937 rng(23);
    std::normal_distribution<double> g;
    std::bernoulli_distribution flip(0.5);
    const double sigma = std::sqrt(0.5 / snr), mod = wipe ? 0.5 : 1.0;
    LostResult r;
    double bit = 1.0, level = 0.0, before = 0.0;
    int last_arc = -1, first_arc = -1, up = 0, up_held = 0, down = 0, down_held = 0;
    bool first = true, was_held = false;
    for (int k = 0; k < n; ++k) {
        std::fill(rec.begin(), rec.end(), 0.0f);
        if (wipe && k % 20 == 0 && flip(rng))
            bit = -bit;
        const bool gone = lose && k >= LOST_FROM && k < LOST_TO;
        const cd a = (gone ? 0.0 : bit) * std::polar(1.0, 2.0 * M_PI * phase(k))
                     + sigma * cd(g(rng), g(rng));
        rec[gnss::REC_PRN] = 5.0f;
        rec[gnss::REC_P_RE] = (float)a.real();
        rec[gnss::REC_P_IM] = (float)a.imag();
        rec[gnss::REC_P_ENERGY] = 1.0f;
        rec[gnss::REC_NCHAN] = 1.0f;
        rec[gnss::REC_CPHASE] = (float)DCMD;
        const double utc = T0 + k * DT;
        std::memcpy(&rec[gnss::RECORD_UTC_SLOT], &utc, sizeof(utc));
        if (!chain.ingest(rec.data(), k))
            continue;
        chain.emit(out.data());
        const json row = status({}).at(0);
        const int ke = (int)std::lround((row.at("utc").get<double>() - T0) / DT);
        const int arc = row.at("adr_arc").get<int>();
        const bool held = row.at("adr_held").is_boolean() && row.at("adr_held").get<bool>();
        if (first)
            r.judged_null = row.at("adr_held").is_null();
        first = false;
        const double err = row.at("adr_cycles").get<double>() - (DCMD * ke - phase(ke));
        if (arc != last_arc)
            r.arcs++;
        if (arc != last_arc || !was_held)
            level = err;
        else if (held && std::abs(err - level) > 0.8 * mod
                 && (!lose || ke < LOST_FROM || ke > LOST_TO)) {
            r.slips_held++;
            level = err;
        }
        last_arc = arc;
        was_held = held;
        if (first_arc < 0 && ke > 2000)
            first_arc = arc;
        if (ke < LOST_FROM && arc == first_arc)
            before = err;
        if (ke > LOST_TO + 1000 && arc == first_arc)
            r.shift = err - before;
        if (ke > 1000 && (!lose || ke < LOST_FROM || ke > LOST_TO + 1000)) {
            up++;
            up_held += held;
        } else if (lose && ke > LOST_FROM + 1000 && ke < LOST_TO) {
            down++;
            down_held += held;
        }
    }
    r.held = (double)up_held / up;
    r.held_lost = down > 0 ? (double)down_held / down : 0.0;
    return r;
}

} // namespace

BOOST_AUTO_TEST_CASE(per_record_adr_follows_the_phase) {
    const Result r = run(1, 0.0, 4000);
    BOOST_CHECK_GT(r.emits, 1000);
    BOOST_CHECK_LT(r.err_max, 1e-4);
}

// The residual steps once per block, from the blocks' centres: it lags the emit by up to 1.5
// blocks, under 0.03 cycles at this phase's ~2.6 Hz peak rate.
BOOST_AUTO_TEST_CASE(block_adr_follows_the_phase) {
    const Result r = run(4, 0.0, 4000);
    BOOST_CHECK_GT(r.emits, 1000);
    BOOST_CHECK_LT(r.err_max, 0.03);
    // adr_records counts to the emit's record, inside a block too.
    BOOST_CHECK_EQUAL(r.lag_min, r.lag_max);
}

// At a per-record SNR near 0 dB the per-record product winds around the origin and the ADR slips
// whole cycles; a 4-record sum (+6 dB) holds.
BOOST_AUTO_TEST_CASE(block_sum_holds_where_single_records_slip) {
    const Result one = run(1, 0.5, 20000);
    const Result four = run(4, 0.5, 20000);
    BOOST_TEST_MESSAGE("slips: 1 record " << one.slips << ", 4 records " << four.slips);
    BOOST_CHECK_GE(one.slips, 10);
    BOOST_CHECK_EQUAL(four.slips, 0);
}

// 24 zero records (a 25 ms dropout) every 300: the arc spans each run without a slip. arg() of a
// product with a zero record reads its zeros' signs, half a cycle for a phasor in the third
// quadrant, which slipped some arcs by half a cycle at every dropout.
BOOST_AUTO_TEST_CASE(adr_spans_zero_records) {
    for (int sum_records : {1, 4}) {
        const Result r = run(sum_records, 0.0, 4000, 24);
        BOOST_TEST_MESSAGE("sum_records " << sum_records << ": err_max " << r.err_max);
        BOOST_CHECK_GT(r.emits, 500);
        BOOST_CHECK_EQUAL(r.arcs, 1);
        BOOST_CHECK_LT(r.err_max, sum_records > 1 ? 0.03 : 1e-4);
    }
}

// 60 zero records outlast ADR_MAX_GAP_S: the arc breaks at each run.
BOOST_AUTO_TEST_CASE(adr_breaks_on_a_long_zero_run) {
    for (int sum_records : {1, 4}) {
        const Result r = run(sum_records, 0.0, 1000, 60);
        BOOST_CHECK_EQUAL(r.arcs, 1 + 3); // runs at 300, 600, 900
    }
}

// The input stage notes a zero-filled run at record 100's first sample: the chain writes its ring
// (the 50 records up to and including that one) and the 50 after it to one file.
BOOST_AUTO_TEST_CASE(adr_capture_around_an_input_gap) {
    constexpr int N = 50, K_GAP = 100, FFT = 64;
    char tmpl[] = "/tmp/test_gnss_combiner_adr_XXXXXX";
    BOOST_REQUIRE(mkdtemp(tmpl) != nullptr);
    const std::string dir = tmpl;
    kotekan::Config config;
    config.update_config(json{{"log_level", "warn"},
                              {"c",
                               {{"n_elements", 1},
                                {"n_prn", 1},
                                {"fft_len", FFT},
                                {"integration_length", 20},
                                {"adr_full_cycle", true},
                                {"adr_capture_dir", dir},
                                {"adr_capture_records", N}}}});
    gnss::CombinerChain chain(config, "/c", "/capture");
    const int stride = gnss::record_stride(1);
    std::vector<float> rec(stride), out(stride);
    for (int k = 0; k < 300; ++k) {
        if (k == K_GAP)
            gnss::note_input_gap((long long)K_GAP * FFT, 9 * FFT);
        std::fill(rec.begin(), rec.end(), 0.0f);
        const cd a = std::polar(1.0, 2.0 * M_PI * phase(k));
        rec[gnss::REC_PRN] = 5.0f;
        rec[gnss::REC_P_RE] = (float)a.real();
        rec[gnss::REC_P_IM] = (float)a.imag();
        rec[gnss::REC_P_ENERGY] = 1.0f;
        rec[gnss::REC_NCHAN] = 1.0f;
        rec[gnss::REC_CPHASE] = (float)DCMD;
        const double utc = T0 + k * DT;
        std::memcpy(&rec[gnss::RECORD_UTC_SLOT], &utc, sizeof(utc));
        if (chain.ingest(rec.data(), k))
            chain.emit(out.data());
    }

    // The file is written on its own thread: wait until it holds the header's records.
    const std::string path = dir + "/adrcap_capture_" + std::to_string(K_GAP * FFT) + ".bin";
    const size_t nf = (size_t)stride, nd = 1 + 4;
    std::string data;
    json h;
    for (int i = 0; i < 250; ++i) {
        std::ifstream f(path, std::ios::binary);
        data.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
        const size_t eol = data.find('\n');
        if (eol != std::string::npos) {
            h = json::parse(data.substr(0, eol));
            const size_t n = h.at("records").get<size_t>();
            if (data.size() == eol + 1 + n * (nf * sizeof(float) + nd * sizeof(double))) {
                data.erase(0, eol + 1);
                break;
            }
        }
        h = json();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    BOOST_REQUIRE(!h.is_null());
    const int n = h.at("records").get<int>();
    BOOST_CHECK_EQUAL(n, 2 * N);
    BOOST_CHECK_EQUAL(h.at("gap_start_sample").get<long long>(), (long long)K_GAP * FFT);
    BOOST_CHECK_EQUAL(h.at("rec_stride").get<int>(), stride);
    const float* fv = reinterpret_cast<const float*>(data.data());
    const double* dv = reinterpret_cast<const double*>(data.data() + n * nf * sizeof(float));
    BOOST_CHECK_EQUAL(fv[gnss::REC_PRN], 5.0f);
    BOOST_CHECK_EQUAL(dv[0], K_GAP - N + 1);        // the first record's hop
    BOOST_CHECK_EQUAL(dv[(n - 1) * nd], K_GAP + N); // the last record's hop
    BOOST_CHECK_EQUAL(dv[(n - 1) * nd + 4], 1.0);   // the arc held through the capture
    std::filesystem::remove_all(dir);
}

// adr_absolute: adr_cycles is the received phase up to whole cycles (half cycles squared), with
// no drift from slot 15's rounding. Block sums take the residual as the block's mean (0.03).
BOOST_AUTO_TEST_CASE(adr_absolute_is_the_received_phase) {
    for (int sum_records : {1, 4}) {
        const AbsResult r = run_abs(sum_records, true, 4000);
        BOOST_TEST_MESSAGE("full, sum_records " << sum_records << ": dist_max " << r.dist_max);
        BOOST_CHECK_GT(r.abs_emits, 1900);
        BOOST_CHECK_EQUAL(r.slips, 0);
        BOOST_CHECK_LT(r.dist_max, sum_records > 1 ? 0.03 : 1e-3);
    }
    const AbsResult sq = run_abs(1, false, 4000);
    BOOST_TEST_MESSAGE("squared: dist_max " << sq.dist_max);
    BOOST_CHECK_GT(sq.abs_emits, 1900);
    BOOST_CHECK_EQUAL(sq.slips, 0);
    BOOST_CHECK_LT(sq.dist_max, 1e-3);
}

// A replica phase that stops agreeing with slot 15 ends the arc's absolute status; the ADR goes
// on, relative.
BOOST_AUTO_TEST_CASE(adr_absolute_ends_on_a_disagreement) {
    const AbsResult r = run_abs(1, true, 4000, 2000);
    BOOST_CHECK_GT(r.abs_emits, 900);
    BOOST_CHECK_LT(r.abs_emits, 1100);
    BOOST_CHECK_GT(r.rel_emits, 900);
    BOOST_CHECK_LT(r.dist_max, 1e-3);
}

// A bit that flips half way into a record nulls its whole prompt; squared, that record's phase is
// noise and the ADR slips half cycles. Wiped, its head and tail each keep their phase.
BOOST_AUTO_TEST_CASE(wiped_signs_hold_across_a_mid_record_bit_flip) {
    const BitResult squared = run_bits(false, 20, 0.5, 0.05, 2.0, 40000);
    const BitResult wiped = run_bits(true, 20, 0.5, 0.05, 2.0, 40000);
    BOOST_TEST_MESSAGE("half-cycle slips: squared " << squared.slips << ", wiped " << wiped.slips);
    BOOST_CHECK_GT(wiped.emits, 19000);
    BOOST_CHECK_GE(squared.slips, 5);
    BOOST_CHECK_EQUAL(wiped.slips, 0);
    BOOST_CHECK_GT(wiped.lock, 0.9);
}

// Symbols of one record (BDS_B2B_I) at 34 dB-Hz: the squared 1 ms steps pass a quarter cycle
// several times a second, and the loop holds.
BOOST_AUTO_TEST_CASE(wiped_signs_hold_a_weak_signal) {
    const double sigma = std::sqrt(0.5 / std::pow(10.0, 0.4));
    const BitResult squared = run_bits(false, 1, 0.3, sigma, 0.5, 40000);
    const BitResult wiped = run_bits(true, 1, 0.3, sigma, 0.5, 40000);
    BOOST_TEST_MESSAGE("half-cycle slips at 34 dB-Hz: squared " << squared.slips << ", wiped "
                                                                << wiped.slips);
    BOOST_CHECK_GE(squared.slips, 50);
    BOOST_CHECK_EQUAL(wiped.slips, 0);
}

// The residual rate and the phase jitter of a locked signal are fitted to its wiped records: at
// 34 dB-Hz the jitter is the records' own phase noise, 0.45 rad, less what the two-parameter fit of
// 20 records and its |A|^2 weights take out.
BOOST_AUTO_TEST_CASE(wiped_records_carry_the_rate_and_jitter) {
    const double sigma = std::sqrt(0.5 / std::pow(10.0, 0.4));
    const BitResult squared = run_bits(false, 20, 0.3, sigma, 0.5, 20000);
    const BitResult wiped = run_bits(true, 20, 0.3, sigma, 0.5, 20000);
    BOOST_TEST_MESSAGE("rate rms (Hz), jitter (rad): squared "
                       << squared.rate_rms << ", " << squared.sigma_phi << "; wiped "
                       << wiped.rate_rms << ", " << wiped.sigma_phi);
    BOOST_CHECK_LT(wiped.rate_rms, 0.5 * squared.rate_rms);
    BOOST_CHECK_LT(wiped.sigma_phi, sigma);
    BOOST_CHECK_GT(wiped.sigma_phi, 0.75 * sigma);
}

// A carrier well outside the loop's own pull-in, as GW_1202's satellites off a poor orbit have.
BOOST_AUTO_TEST_CASE(wiped_signs_pull_in_a_large_residual) {
    for (const double hz : {31.0, -45.0}) {
        const BitResult wiped = run_bits(true, 2, 0.3, 0.2, hz, 20000);
        BOOST_CHECK_EQUAL(wiped.slips, 0);
        BOOST_CHECK_SMALL(wiped.loop_hz - hz, 1.5);
    }
}

// Two seconds without the signal: the ADR runs on over noise and comes back cycles away. Without
// adr_end_lost nothing says so. With it the loss and the return each start an arc.
BOOST_AUTO_TEST_CASE(a_lost_signal_ends_the_arc) {
    for (bool wipe : {false, true}) {
        const LostResult off = run_lost(wipe, 30.0, false, 12000);
        const LostResult on = run_lost(wipe, 30.0, true, 12000);
        BOOST_TEST_CONTEXT("wiped signs " << wipe << ", shift with one arc " << off.shift) {
            BOOST_CHECK_EQUAL(off.arcs, 1);
            BOOST_CHECK(off.judged_null);
            BOOST_CHECK_EQUAL(off.held, 0.0);
            BOOST_CHECK_GT(std::abs(off.shift), 0.4);
            BOOST_CHECK_EQUAL(on.arcs, 3);
            BOOST_CHECK(on.judged_null);
            BOOST_CHECK_EQUAL(on.held, 1.0);
            BOOST_CHECK_EQUAL(on.held_lost, 0.0);
            BOOST_CHECK_EQUAL(on.slips_held, 0);
        }
    }
}

// A weak signal that holds its phase keeps its arc: ten minutes at 32 dB-Hz (a pilot) and 31
// dB-Hz (a data signal).
BOOST_AUTO_TEST_CASE(a_weak_signal_keeps_its_arc) {
    for (bool wipe : {false, true}) {
        const LostResult r = run_lost(wipe, wipe ? 1.26 : 1.58, true, 600000, false);
        BOOST_TEST_CONTEXT("wiped signs " << wipe) {
            BOOST_CHECK_EQUAL(r.arcs, 1);
            BOOST_CHECK_EQUAL(r.held, 1.0);
            BOOST_CHECK_LE(r.slips_held, wipe ? 0 : 4);
        }
    }
}
