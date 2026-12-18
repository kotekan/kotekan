#define BOOST_TEST_MODULE "test_gnss_combiner_adr"

#include "Config.hpp"            // for Config
#include "gnssCombinerChain.hpp" // for CombinerChain
#include "gnssHostRows.hpp"      // for RestGet
#include "gnssRecord.hpp"        // for record_stride, REC_*, RECORD_UTC_SLOT

#include "json.hpp" // for json

#include <boost/test/included/unit_test.hpp>
#include <cmath>   // for sin, lround, abs
#include <complex> // for complex, polar
#include <cstring> // for memcpy
#include <string>  // for string, to_string
#include <vector>  // for vector

// The combiner's per-record ADR across records of zeros (samples lost upstream and filled with
// zeros). Adapted for the fleet's GnssCoherentCombiner from the site's test of the same fix
// (kv/standalone-site ca0388d00), without the site's adr_sum_records and input-gap capture.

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
    int emits = 0;        // emits checked
    int arcs = 0;         // arc ids seen
};

// Zero records: @p len of every BLANK_EVERY after record 100, at phases that cover every
// quadrant.
constexpr int BLANK_EVERY = 300;
bool blank(int k, int len) {
    return len > 0 && k > 100 && k % BLANK_EVERY < len;
}

// One PRN through a combiner (full-cycle when @p full_cycle): a unit prompt at phase(k). The ADR
// is the commanded sum less the prompt's phase change since the arc's first record (record 1:
// record 0 has no predecessor). @p blank_len zero records per BLANK_EVERY (see blank()); the
// error is not checked over a zero run and the record after it. With @p unwiped_every, a data
// chain under adr_full_cycle_signs: every such record lacked its data sign (REC_SIGNS 0) and its
// prompt is negated, the rest carry REC_SIGNS 1; the error is not checked on those records.
Result run(bool full_cycle, int n, int blank_len = 0, int unwiped_every = 0) {
    kotekan::Config config;
    config.update_config(json{{"log_level", "warn"},
                              {"c",
                               {{"n_elements", 1},
                                {"n_prn", 1},
                                {"fft_len", 64},
                                {"integration_length", 20},
                                {"adr_full_cycle", full_cycle && unwiped_every == 0},
                                {"adr_full_cycle_signs", full_cycle && unwiped_every > 0}}}});
    // Each chain registers its metrics under its name, which a later one must not reuse.
    static int runs = 0;
    gnss::CombinerChain chain(config, "/c", "c" + std::to_string(runs++));
    // get_status, as the REST server calls it.
    const gnss::RestGet status = chain.rest_verbs().at(0).get;
    const int stride = gnss::record_stride(1);
    std::vector<float> rec(stride), out(stride);
    Result r;
    int last_arc = -1;
    for (int k = 0; k < n; ++k) {
        std::fill(rec.begin(), rec.end(), 0.0f);
        cd a = std::polar(1.0, 2.0 * M_PI * phase(k));
        if (blank(k, blank_len))
            a = 0.0;
        const bool unwiped = unwiped_every > 0 && k % unwiped_every == 0;
        if (unwiped)
            a = -a;
        rec[gnss::REC_PRN] = 5.0f;
        rec[gnss::REC_P_RE] = (float)a.real();
        rec[gnss::REC_P_IM] = (float)a.imag();
        rec[gnss::REC_P_ENERGY] = 1.0f; // the replica's energy: not zero on a record of zeros
        rec[gnss::REC_NCHAN] = 1.0f;
        rec[gnss::REC_CPHASE] = (float)DCMD;
        rec[gnss::REC_SIGNS] = unwiped ? 0.0f : 1.0f;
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
        if (ke < 3)
            continue; // the arc has no increment yet
        if (blank_len > 0 && ke > 100 && ke % BLANK_EVERY < blank_len + 2)
            continue; // the residual across the zero run is not measured yet
        if (unwiped_every > 0 && ke % unwiped_every == 0)
            continue; // a record without its data sign carries the commanded increment only
        const double truth = DCMD * (ke - 1) - (phase(ke) - phase(1));
        const double err = row.at("adr_cycles").get<double>() - truth;
        r.err_max = std::max(r.err_max, std::abs(err));
        r.emits++;
    }
    return r;
}

} // namespace

BOOST_AUTO_TEST_CASE(per_record_adr_follows_the_phase) {
    for (bool full_cycle : {true, false}) {
        const Result r = run(full_cycle, 4000);
        BOOST_CHECK_GT(r.emits, 100);
        BOOST_CHECK_EQUAL(r.arcs, 1);
        BOOST_CHECK_LT(r.err_max, 1e-4);
    }
}

// 24 zero records (a 25 ms dropout) every 300: the arc spans each run without a slip. arg() of a
// product with a zero record reads its zeros' signs, half a cycle for a phasor in the third
// quadrant on a full-cycle chain, which slipped some arcs by half a cycle at every dropout.
BOOST_AUTO_TEST_CASE(adr_spans_zero_records) {
    for (bool full_cycle : {true, false}) {
        const Result r = run(full_cycle, 4000, 24);
        BOOST_TEST_MESSAGE("full_cycle " << full_cycle << ": err_max " << r.err_max);
        BOOST_CHECK_GT(r.emits, 50);
        BOOST_CHECK_EQUAL(r.arcs, 1);
        BOOST_CHECK_LT(r.err_max, 1e-4);
    }
}

// 60 zero records outlast ADR_MAX_GAP_S (50 ms): the arc breaks at each run.
BOOST_AUTO_TEST_CASE(adr_breaks_on_a_long_zero_run) {
    const Result r = run(true, 1000, 60);
    BOOST_CHECK_EQUAL(r.arcs, 1 + 3); // runs at 300, 600, 900
}

// A data chain whose replica lacked the data sign on every 7th record, prompt negated there: under
// adr_full_cycle_signs the arc spans those records without a slip. The plain product taken across
// such a record can slip the arc by a whole cycle.
BOOST_AUTO_TEST_CASE(adr_signs_spans_unwiped_records) {
    const Result r = run(true, 4000, 0, 7);
    BOOST_TEST_MESSAGE("signs: err_max " << r.err_max);
    BOOST_CHECK_GT(r.emits, 100);
    BOOST_CHECK_EQUAL(r.arcs, 1);
    BOOST_CHECK_LT(r.err_max, 1e-4);
}

// A PRN that is no longer despread (replica energy 0: it set, or left the plan) gives up its
// deep window after a whole window of such records, so the emits stop working on it.
BOOST_AUTO_TEST_CASE(deep_window_expires_when_the_prn_stops) {
    const int win = 20;
    kotekan::Config config;
    config.update_config(json{
        {"log_level", "warn"},
        {"c", {{"n_elements", 1}, {"n_prn", 1}, {"fft_len", 64}, {"integration_length", win}}}});
    gnss::CombinerChain chain(config, "/c", "c_expire");
    const gnss::RestGet status = chain.rest_verbs().at(0).get;
    const int stride = gnss::record_stride(1);
    std::vector<float> rec(stride), out(stride);
    // @p n records from record @p k0, despread or not; the deep window's length at the last emit.
    auto feed = [&](int k0, int n, bool despread) {
        int deep = -1;
        for (int k = k0; k < k0 + n; ++k) {
            std::fill(rec.begin(), rec.end(), 0.0f);
            rec[gnss::REC_PRN] = 5.0f;
            if (despread) {
                const cd a = std::polar(1.0, 2.0 * M_PI * phase(k));
                rec[gnss::REC_P_RE] = (float)a.real();
                rec[gnss::REC_P_IM] = (float)a.imag();
                rec[gnss::REC_P_ENERGY] = 1.0f;
                rec[gnss::REC_NCHAN] = 1.0f;
            }
            const double utc = T0 + k * DT;
            std::memcpy(&rec[gnss::RECORD_UTC_SLOT], &utc, sizeof(utc));
            if (!chain.ingest(rec.data(), k))
                continue;
            chain.emit(out.data());
            deep = status({}).at(0).at("deep_records").get<int>();
        }
        return deep;
    };
    BOOST_CHECK_EQUAL(feed(0, 5 * win, true), win);
    // A gap shorter than the window keeps it: the PRN is despread again before it expires.
    BOOST_CHECK_EQUAL(feed(5 * win, win / 2, false), win);
    BOOST_CHECK_EQUAL(feed(6 * win, win, true), win);
    BOOST_CHECK_EQUAL(feed(7 * win, 2 * win, false), 0);
    // The PRN returns: the window starts again from nothing.
    BOOST_CHECK_EQUAL(feed(9 * win, 5 * win, true), win);
}
