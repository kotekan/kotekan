#define BOOST_TEST_MODULE "test_gnss_nav_sym"

#include "gnssNavSym.hpp" // for nsym_record, nav_conf, csk_log_odds, nav_out_gate, NSYM_*

#include <algorithm> // for max_element
#include <boost/test/included/unit_test.hpp>
#include <cmath>   // for log, log10, pow, exp
#include <complex> // for complex, norm
#include <cstdint> // for int64_t, uint8_t, uint16_t, uint32_t
#include <cstring> // for memcpy
#include <random>  // for mt19937, normal_distribution
#include <utility> // for pair
#include <vector>  // for vector

namespace {

template<typename T>
T at(const std::vector<uint8_t>& b, size_t off) {
    T v;
    std::memcpy(&v, b.data() + off, sizeof(T));
    return v;
}

} // namespace

// The layout CHORD's relay parses (NSYM v1): a u32 length, then the header fields in order,
// then the signs, bit 1 for -1, least significant bit first.
BOOST_AUTO_TEST_CASE(record_layout) {
    const std::vector<int8_t> signs = {1, -1, -1, 1, 1, 1, 1, 1, -1, 1};
    const auto r =
        gnss::nsym_record(7, 'C', 2, 45, 0xDEADBEEF, true, 1234567890123LL, signs, 1.5, 2.5, 3.5);
    BOOST_CHECK_EQUAL(gnss::NSYM_HEADER_BYTES, 54u);
    BOOST_REQUIRE_EQUAL(r.size(), 4 + 54 + 2);
    BOOST_CHECK_EQUAL(at<uint32_t>(r, 0), 54u + 2u);
    BOOST_CHECK_EQUAL(at<uint32_t>(r, 4), gnss::NSYM_MAGIC);
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 8), 1);
    BOOST_CHECK_EQUAL(at<uint32_t>(r, 10), 7u);
    BOOST_CHECK_EQUAL(at<uint8_t>(r, 14), 'C');
    BOOST_CHECK_EQUAL(at<uint8_t>(r, 15), 2);
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 16), 45);
    BOOST_CHECK_EQUAL(at<uint32_t>(r, 18), 0xDEADBEEFu);
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 22), 1); // resolved
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 24), 10);
    BOOST_CHECK_EQUAL(at<int64_t>(r, 26), 1234567890123LL);
    BOOST_CHECK_EQUAL(at<double>(r, 34), 1.5);
    BOOST_CHECK_EQUAL(at<double>(r, 42), 2.5);
    BOOST_CHECK_EQUAL(at<double>(r, 50), 3.5);
    BOOST_CHECK_EQUAL(r[58], 0x06); // symbols 1 and 2 are -1
    BOOST_CHECK_EQUAL(r[59], 0x01); // symbol 8 is -1
}

BOOST_AUTO_TEST_CASE(heartbeat) {
    const auto r = gnss::nsym_record(3, 0, 0, 0, 0, false, 0, {}, 0.0, 9.0, 0.0);
    BOOST_REQUIRE_EQUAL(r.size(), 4 + 54);
    BOOST_CHECK_EQUAL(at<uint32_t>(r, 0), 54u);
    BOOST_CHECK_EQUAL(at<uint8_t>(r, 14), 0);
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 22), 0);
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 24), 0);
}

// A stream whose sign is open (GLONASS P: anchored in time, no decoder) goes out unflagged.
BOOST_AUTO_TEST_CASE(open_sign_unflagged) {
    const std::vector<int8_t> signs{1, -1, -1, 1};
    const auto r = gnss::nsym_record(8, 'R', 10, 12, 77, false, 456LL, signs, 1.0, 2.0, 3.0);
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 22), 0); // flags: not resolved
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 24), 4); // n
}

// A code shift keyed stream (QZSS L6D, sig 11): flag bit 2, zero sign bytes, then n u8 values.
BOOST_AUTO_TEST_CASE(values_after_zero_signs) {
    const std::vector<uint8_t> values{26, 207, 252, 29, 0, 3, 255, 9, 100};
    const auto r =
        gnss::nsym_record(9, 'J', 11, 201, 5, true, 448000000000LL, {}, 1.0, 2.0, 3.0, values);
    BOOST_REQUIRE_EQUAL(r.size(), 4 + 54 + 2 + 9);
    BOOST_CHECK_EQUAL(at<uint32_t>(r, 0), 54u + 2u + 9u);
    BOOST_CHECK_EQUAL(at<uint8_t>(r, 14), 'J');
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 22), 1 | 4); // resolved, values
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 24), 9);
    BOOST_CHECK_EQUAL(r[58], 0);
    BOOST_CHECK_EQUAL(r[59], 0);
    for (size_t i = 0; i < values.size(); ++i)
        BOOST_CHECK_EQUAL(r[60 + i], values[i]);
}

// The producers' output gate (GnssL6CskDespread min_out_db, min_out_hyst_db): on at 10 dB, held
// down to 9.5 dB, off below it, and on again only at 10 dB.
BOOST_AUTO_TEST_CASE(out_gate_hysteresis) {
    const double on_db = 10.0, hyst_db = 0.5;
    const std::vector<std::pair<double, bool>> steps = {
        {9.8, false},  {9.99, false}, {10.0, true},  {9.8, true},  {9.6, true},  {9.5, true},
        {9.49, false}, {9.8, false},  {9.99, false}, {10.2, true}, {8.3, false}, {10.0, true}};
    bool on = false;
    for (const auto& [db, want] : steps) {
        on = gnss::nav_out_gate(on, db, on_db, hyst_db);
        BOOST_CHECK_MESSAGE(on == want, "at " << db << " dB the gate is " << on);
    }
    // No hysteresis is the plain threshold.
    BOOST_CHECK(!gnss::nav_out_gate(true, 9.99, on_db, 0.0));
    BOOST_CHECK(gnss::nav_out_gate(false, 10.0, on_db, 0.0));
}

// With conf (flag bit 1), the n conf bytes sit between the sign bytes and the values, the order
// CHORD's relay parses (nav_symbol_relay.py parse()).
BOOST_AUTO_TEST_CASE(conf_after_signs) {
    const std::vector<int8_t> signs = {1, -1, -1, 1, 1, 1, 1, 1, -1, 1};
    const std::vector<uint8_t> conf = {0, 16, 255, 3, 4, 5, 6, 7, 8, 9};
    const auto r = gnss::nsym_record(7, 'C', 2, 45, 0xDEADBEEF, false, 1234567890123LL, signs, 1.5,
                                     2.5, 3.5, {}, conf);
    BOOST_REQUIRE_EQUAL(r.size(), 4 + 54 + 2 + 10);
    BOOST_CHECK_EQUAL(at<uint32_t>(r, 0), 54u + 2u + 10u);
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 22), 2); // conf, not resolved
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 24), 10);
    BOOST_CHECK_EQUAL(r[58], 0x06);
    BOOST_CHECK_EQUAL(r[59], 0x01);
    for (size_t i = 0; i < conf.size(); ++i)
        BOOST_CHECK_EQUAL(r[60 + i], conf[i]);
}

BOOST_AUTO_TEST_CASE(conf_then_values) {
    const std::vector<uint8_t> values{26, 207, 252, 29, 0, 3, 255, 9, 100};
    const std::vector<uint8_t> conf{40, 41, 42, 43, 44, 45, 46, 47, 48};
    const auto r = gnss::nsym_record(9, 'J', 11, 201, 5, true, 448000000000LL, {}, 1.0, 2.0, 3.0,
                                     values, conf);
    BOOST_REQUIRE_EQUAL(r.size(), 4 + 54 + 2 + 9 + 9);
    BOOST_CHECK_EQUAL(at<uint32_t>(r, 0), 54u + 2u + 9u + 9u);
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 22), 1 | 2 | 4); // resolved, conf, values
    BOOST_CHECK_EQUAL(r[58], 0);
    BOOST_CHECK_EQUAL(r[59], 0);
    for (size_t i = 0; i < conf.size(); ++i) {
        BOOST_CHECK_EQUAL(r[60 + i], conf[i]);
        BOOST_CHECK_EQUAL(r[69 + i], values[i]);
    }
    // conf of the wrong length is left out, as is conf on a heartbeat.
    const auto short_conf = gnss::nsym_record(9, 'J', 11, 201, 5, true, 448000000000LL, {}, 1.0,
                                              2.0, 3.0, values, {1, 2});
    BOOST_CHECK_EQUAL(at<uint16_t>(short_conf, 22), 1 | 4);
    BOOST_CHECK_EQUAL(short_conf.size(), 4 + 54 + 2 + 9);
    const auto hb = gnss::nsym_record(3, 0, 0, 0, 0, false, 0, {}, 0.0, 9.0, 0.0, {}, {});
    BOOST_CHECK_EQUAL(at<uint16_t>(hb, 22), 0);
    BOOST_CHECK_EQUAL(hb.size(), 4 + 54);
}

namespace {

double lo(double p) {
    return std::log((1.0 - p) / p);
}

} // namespace

// conf = round(16 log10((1 - p) / p)), 0..255: p = 0.5 and worse is 0, p ~ 0.09 is 16, and a
// consumer's p = 1 / (1 + 10^(conf / 16)) gives p back.
BOOST_AUTO_TEST_CASE(conf_scale) {
    BOOST_CHECK_EQUAL(gnss::nav_conf(lo(0.5)), 0);
    BOOST_CHECK_EQUAL(gnss::nav_conf(lo(0.9)), 0);
    BOOST_CHECK_EQUAL(gnss::nav_conf(lo(0.0909)), 16);
    BOOST_CHECK_EQUAL(gnss::nav_conf(lo(1e-17)), 255);
    BOOST_CHECK_EQUAL(gnss::nav_conf(1e9), 255);
    BOOST_CHECK_EQUAL(gnss::nav_conf(std::nan("")), 0);
    for (double p : {0.3, 0.1, 0.01, 1e-4, 1e-8}) {
        const double back = 1.0 / (1.0 + std::pow(10.0, gnss::nav_conf(lo(p)) / 16.0));
        BOOST_CHECK_CLOSE(std::log10(back), std::log10(p), 5.0);
    }
}

namespace {

// QZSS L6's detector as GnssL6CskDespread::correlate builds it: per parity, 256 complex
// correlations of unit noise power, the sent rotation at parity 0 with signal power s; each
// parity's peak over the mean of its other 255, and the parity with the higher ratio taken.
struct CskSymbol {
    double x;
    bool right;
};
CskSymbol csk_symbol(std::mt19937& rng, double s) {
    std::normal_distribution<double> n(0.0, std::sqrt(0.5));
    std::uniform_int_distribution<int> rot(0, 255);
    const int sent = rot(rng);
    double best_x = -1.0;
    bool right = false;
    for (int par = 0; par < 2; ++par) {
        double total = 0.0, best = -1.0;
        int at_best = 0;
        for (int k = 0; k < 256; ++k) {
            std::complex<double> z(n(rng), n(rng));
            if (par == 0 && k == sent)
                z += std::sqrt(s);
            const double v = std::norm(z);
            total += v;
            if (v > best) {
                best = v;
                at_best = k;
            }
        }
        const double x = best / ((total - best) / 255.0);
        if (x > best_x) {
            best_x = x;
            right = par == 0 && at_best == sent;
        }
    }
    return {best_x, right};
}

} // namespace

// L6's conf (GnssL6CskDespread): from the symbol's peak and the stream's mean signal power, which
// the stage takes from the mean peak in dB. It rises with the peak, is 0 on a stream of noise,
// and its p matches the detector's errors on a 10 dB stream.
BOOST_AUTO_TEST_CASE(csk_conf_from_the_peak) {
    const int rivals = 511;
    // A 10 dB stream: conf rises with the peak.
    int last = -1;
    for (double db : {8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0}) {
        const int c = gnss::nav_conf(gnss::csk_log_odds(std::pow(10.0, db / 10.0), 10.0, rivals));
        BOOST_CHECK_GE(c, last);
        last = c;
    }
    BOOST_CHECK_GT(last, 30);
    // A stream with no signal: whatever its peak, a rival is as likely as any rotation.
    for (double db : {8.0, 12.0, 16.0})
        BOOST_CHECK_EQUAL(
            gnss::nav_conf(gnss::csk_log_odds(std::pow(10.0, db / 10.0), 0.0, rivals)), 0);

    std::mt19937 rng(11);
    for (double s_db : {10.0, -99.0}) {
        const double s = s_db < -50.0 ? 0.0 : std::pow(10.0, s_db / 10.0);
        std::vector<CskSymbol> sym;
        double mean_db = 0.0;
        for (int i = 0; i < 12000; ++i) {
            sym.push_back(csk_symbol(rng, s));
            mean_db += 10.0 * std::log10(sym.back().x) / 12000.0;
        }
        const double s_est = std::max(0.0, std::pow(10.0, mean_db / 10.0) - 1.0);
        // Per conf band: the errors against the mean predicted p.
        int n_band[3] = {0, 0, 0}, err_band[3] = {0, 0, 0}, n_high = 0;
        double p_band[3] = {0.0, 0.0, 0.0};
        for (const CskSymbol& y : sym) {
            const int c = gnss::nav_conf(gnss::csk_log_odds(y.x, s_est, rivals));
            n_high += c >= 16;
            const int b = c < 8 ? -1 : c < 16 ? 0 : c < 32 ? 1 : c < 64 ? 2 : -1;
            if (b < 0)
                continue;
            ++n_band[b];
            err_band[b] += !y.right;
            p_band[b] += 1.0 / (1.0 + std::pow(10.0, c / 16.0));
        }
        BOOST_TEST_CONTEXT("stream " << s_db << " dB (estimated " << 10.0 * std::log10(s_est)
                                     << " dB)") {
            if (s > 0.0) {
                for (int b = 0; b < 3; ++b) {
                    BOOST_TEST_CONTEXT("band " << b << ": " << n_band[b] << " symbols, "
                                               << err_band[b] << " wrong, " << p_band[b]
                                               << " predicted") {
                        BOOST_REQUIRE_GT(n_band[b], 500);
                        BOOST_CHECK_GT(err_band[b], 0.5 * p_band[b]);
                        BOOST_CHECK_LT(err_band[b], 2.0 * p_band[b]);
                    }
                }
            } else {
                // Noise alone, its signal power read high from the noise peaks: few symbols
                // claim p under 0.09.
                BOOST_CHECK_LT(n_high, (int)sym.size() / 50);
            }
        }
    }
}
