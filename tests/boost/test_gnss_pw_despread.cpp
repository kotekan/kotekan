#define BOOST_TEST_MODULE "test_gnss_pw_despread"

#include "gnssMirrorRecord.hpp" // for wbit_record, wbit_stamp, WBIT_HEADER_BYTES, WBIT_MAGIC
#include "gnssPwDespread.hpp"   // for PwDespread, PwModel, PwParams, PwRecord
#include "gpsPCode.hpp"         // for Tables

#include <algorithm> // for max, min
#include <boost/test/included/unit_test.hpp>
#include <cmath>   // for cos, sin, floor, sqrt, pow, round, fabs
#include <complex> // for complex
#include <cstdint> // for int64_t, int8_t, uint8_t
#include <cstring> // for memcpy
#include <random>  // for mt19937_64, normal_distribution
#include <string>  // for string
#include <vector>  // for vector

using cf = std::complex<float>;

namespace {

template<typename T>
T at(const std::vector<uint8_t>& b, size_t off) {
    T v;
    std::memcpy(&v, b.data() + off, sizeof(T));
    return v;
}

const gps_p::Tables& tables() {
    static const gps_p::Tables t;
    return t;
}

// The bladeRF's band: 122.88 MSPS about 1225 MHz, so L2 is 2.6 MHz up.
constexpr double FS = 122.88e6, LO = 1225e6, FC = 1227.6e6;
constexpr int PRN = 5, WEEK = 2400;

// One satellite's P(Y) at a set C/N0: P x W (random W bits on 22-chip blocks of the week) at
// a carrier whose phase is the model's plus `axis` cycles, in noise of rms 20 per component.
struct Sky {
    int64_t s0 = 211863146864640LL; // a model's sample
    int64_t chip0 = 361818LL * gps_p::X1_CHIPS + 7000003;
    double fd = 1234.5, fdd = -0.4, carr0 = 0.37, axis = 0.15, cn0 = 55.0;
    std::vector<int> w; // W per dump from dump jw0
    int64_t jw0 = 0;
    std::mt19937_64 rng{42};

    void frame(int64_t seq, size_t n, std::vector<int8_t>& iq) {
        std::normal_distribution<double> g(0.0, 20.0);
        const double a0 = std::sqrt(std::pow(10.0, cn0 / 10.0) / FS * 800.0);
        if (w.empty())
            jw0 = chip0 / 22 - 10;
        iq.resize(2 * n);
        for (size_t i = 0; i < n; ++i) {
            const double dn = (double)(seq + (int64_t)i - s0), dt = dn / FS;
            const double adv = 10.23e6 / FS * dn + 10.23e6 / FC * dt * (fd + 0.5 * fdd * dt);
            const int64_t k = chip0 + (int64_t)std::floor(adv);
            while ((int64_t)w.size() <= k / 22 - jw0)
                w.push_back(rng() & 1 ? 1 : -1);
            const double mix = (double)(((seq + (int64_t)i) % 3072) * 65 % 3072) / 3072.0;
            const double th = 6.283185307179586 * (mix + carr0 + dt * (fd + 0.5 * fdd * dt));
            const double a = a0 * (1 - 2 * tables().chip(PRN, k)) * w[k / 22 - jw0];
            iq[2 * i] =
                (int8_t)std::max(-127.0, std::min(127.0, std::round(a * std::cos(th) + g(rng))));
            iq[2 * i + 1] =
                (int8_t)std::max(-127.0, std::min(127.0, std::round(a * std::sin(th) + g(rng))));
        }
    }
};

} // namespace

// The WBIT layout the relay and the nodes parse: a u32 length, a 52-byte header, a byte a dump.
BOOST_AUTO_TEST_CASE(wbit_layout) {
    std::vector<cf> d = {cf(1, -1), cf(-3, 0.2f), cf(0.1f, 2), cf(-0.4f, -0.4f)};
    auto r = gnss::wbit_record(7, 5, 2400, 22, 252368843175LL, 4, -5.25f, 0.125f, d.data());
    BOOST_CHECK_EQUAL(gnss::WBIT_HEADER_BYTES, 52u);
    BOOST_REQUIRE_EQUAL(r.size(), 4 + 52 + 4);
    BOOST_CHECK_EQUAL(at<uint32_t>(r, 0), r.size() - 4);
    BOOST_CHECK_EQUAL(std::string((const char*)r.data() + 4, 4), "WBIT");
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 8), 1);
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 10), 0);
    BOOST_CHECK_EQUAL(at<uint32_t>(r, 12), 7u);
    BOOST_CHECK_EQUAL(r[16], 'G');
    BOOST_CHECK_EQUAL(r[17], 1);
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 18), 5);
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 20), 2400);
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 22), 22);
    BOOST_CHECK_EQUAL(at<int64_t>(r, 24), 252368843175LL);
    BOOST_CHECK_EQUAL(at<uint32_t>(r, 32), 4u);
    const float scale = at<float>(r, 36);
    BOOST_CHECK_CLOSE(scale, 0.5 * std::sqrt((2 + 9.04 + 4.01 + 0.32) / 8.0), 1e-3);
    BOOST_CHECK_EQUAL(at<float>(r, 40), -5.25f);
    BOOST_CHECK_EQUAL(at<float>(r, 44), 0.125f);
    gnss::wbit_stamp(r, 1480369221.5);
    BOOST_CHECK_EQUAL(at<double>(r, 48), 1480369221.5);
    // Codes 0..3 stand for -3, -1, +1, +3 scales; thresholds at 0 and +-rms (~1.39).
    BOOST_CHECK_EQUAL(r[56], 2 | 1 << 2);
    BOOST_CHECK_EQUAL(r[57], 0 | 2 << 2);
    BOOST_CHECK_EQUAL(r[58], 2 | 3 << 2);
    BOOST_CHECK_EQUAL(r[59], 1 | 1 << 2);
}

// A satellite whose P(Y) is 1.3 chips after its model: the search finds it, tracking holds it,
// and the records carry W along the axis.
BOOST_AUTO_TEST_CASE(despread_finds_and_tracks) {
    gnss::PwParams p;
    p.search_s = 0.05;
    p.dll_s = 0.05;
    p.axis_s = 0.05;
    gnss::PwDespread d(FS, LO, FC, p, tables());
    Sky sky;
    const double true_off = 1.3;
    gnss::PwModel m;
    m.prn = PRN;
    m.sample = sky.s0;
    m.week = WEEK;
    m.chip_int = sky.chip0;
    m.chip_frac = -true_off;
    m.carrier_cycles = sky.carr0 - sky.axis;
    m.doppler_hz = sky.fd;
    m.doppler_hz_per_s = sky.fdd;
    m.arc = 1;
    d.set_models({m});

    const size_t n = 245760; // 2 ms
    std::vector<int8_t> iq;
    std::vector<gnss::PwRecord> out;
    for (int f = 0; f < 120; ++f) {
        sky.frame(sky.s0 + (int64_t)f * (int64_t)n, n, iq);
        d.process(iq.data(), n, sky.s0 + (int64_t)f * (int64_t)n, out);
    }
    const auto st = d.status();
    BOOST_REQUIRE_EQUAL(st.size(), 1u);
    BOOST_CHECK_EQUAL(std::string(st[0].state), "track");
    BOOST_CHECK_SMALL(st[0].offset_chips - true_off, 0.15);
    BOOST_CHECK_EQUAL(st[0].broken, 0);
    BOOST_REQUIRE_GE(out.size(), 5u);
    for (const auto& r : out) {
        BOOST_CHECK_EQUAL(r.j0 % 6975, 0);
        BOOST_CHECK_EQUAL(r.week, WEEK);
        BOOST_REQUIRE_EQUAL(r.dumps.size(), 6975u);
        // The axis, up to the W sign's half cycle.
        double da = r.axis_cycles - sky.axis;
        da -= 0.5 * std::round(da / 0.5);
        BOOST_CHECK_SMALL(da, 0.02);
        const double c = std::cos(6.283185307179586 * r.axis_cycles),
                     s = std::sin(6.283185307179586 * r.axis_cycles);
        double agree = 0;
        for (size_t i = 0; i < r.dumps.size(); ++i) {
            const double proj = r.dumps[i].real() * c + r.dumps[i].imag() * s;
            agree += (proj > 0 ? 1 : -1) * sky.w[r.j0 + (int64_t)i - sky.jw0];
        }
        // At 55 dB-Hz a dump's SNR is ~0.7, so most signs agree (up to the axis's sign).
        BOOST_CHECK_GT(std::fabs(agree) / r.dumps.size(), 0.6);
    }
}

// A gap in the input breaks the record it falls in and no other.
BOOST_AUTO_TEST_CASE(gap_breaks_one_record) {
    gnss::PwParams p;
    p.search_s = 0.05;
    p.dll_s = 0.05;
    gnss::PwDespread d(FS, LO, FC, p, tables());
    Sky sky;
    gnss::PwModel m;
    m.prn = PRN;
    m.sample = sky.s0;
    m.week = WEEK;
    m.chip_int = sky.chip0;
    m.carrier_cycles = sky.carr0;
    m.doppler_hz = sky.fd;
    m.doppler_hz_per_s = sky.fdd;
    d.set_models({m});
    const size_t n = 245760;
    std::vector<int8_t> iq;
    std::vector<gnss::PwRecord> out;
    for (int f = 0; f < 80; ++f) {
        if (f == 50)
            continue; // a dropped frame
        sky.frame(sky.s0 + (int64_t)f * (int64_t)n, n, iq);
        d.process(iq.data(), n, sky.s0 + (int64_t)f * (int64_t)n, out);
    }
    BOOST_CHECK_EQUAL(std::string(d.status()[0].state), "track");
    BOOST_CHECK_GT(d.status()[0].broken, 0);
    for (size_t i = 1; i < out.size(); ++i) {
        const int64_t step = out[i].j0 - out[i - 1].j0;
        BOOST_CHECK(step == 6975 || step == 2 * 6975 || step == 3 * 6975);
    }
}

// A satellite with nothing to find searches once and then waits retry_s before the next search.
BOOST_AUTO_TEST_CASE(missed_search_backs_off) {
    gnss::PwParams p;
    p.search_s = 0.01;
    p.retry_s = 1.0;
    p.detect_sigma = 6.0; // so that the noise never passes
    gnss::PwDespread d(FS, LO, FC, p, tables());
    Sky sky;
    sky.cn0 = 0.0; // noise only, to the despread
    gnss::PwModel m;
    m.prn = PRN;
    m.sample = sky.s0;
    m.week = WEEK;
    m.chip_int = sky.chip0;
    m.doppler_hz = sky.fd;
    d.set_models({m});
    const size_t n = 245760;
    std::vector<int8_t> iq;
    std::vector<gnss::PwRecord> out;
    for (int f = 0; f < 50; ++f) { // 0.1 s: ten searches' worth without the back-off
        sky.frame(sky.s0 + (int64_t)f * (int64_t)n, n, iq);
        d.process(iq.data(), n, sky.s0 + (int64_t)f * (int64_t)n, out);
    }
    BOOST_CHECK_EQUAL(std::string(d.status()[0].state), "wait");
    BOOST_CHECK_EQUAL(d.status()[0].searches, 1);
    BOOST_CHECK(out.empty());
}

// A model whose Doppler is off by enough that the axis turns over a third of a cycle in ten
// records, inside the loop's pull-in (+-1 / (4 axis_s)): the carrier loop stops the turn, so the
// axis holds and the W sign stays put from record to record.
BOOST_AUTO_TEST_CASE(carrier_loop_holds_the_axis) {
    gnss::PwParams p;
    p.search_s = 0.05;
    p.dll_s = 0.05;
    p.axis_s = 0.045;
    gnss::PwDespread d(FS, LO, FC, p, tables());
    Sky sky;
    gnss::PwModel m;
    m.prn = PRN;
    m.sample = sky.s0;
    m.week = WEEK;
    m.chip_int = sky.chip0;
    m.carrier_cycles = sky.carr0 - sky.axis;
    m.doppler_hz = sky.fd - 2.5; // pull-in +-5.6 Hz at 45 ms
    m.doppler_hz_per_s = sky.fdd;
    d.set_models({m});
    const size_t n = 245760;
    std::vector<int8_t> iq;
    std::vector<gnss::PwRecord> out;
    for (int f = 0; f < 300; ++f) {
        sky.frame(sky.s0 + (int64_t)f * (int64_t)n, n, iq);
        d.process(iq.data(), n, sky.s0 + (int64_t)f * (int64_t)n, out);
    }
    BOOST_REQUIRE_GE(out.size(), 20u);
    BOOST_CHECK_SMALL(d.status()[0].carrier_corr_hz - 2.5, 0.2);
    // The last ten records: the axis holds (unheld, it turns 0.0375 cycles a record), and the W
    // sign along it agrees with W, all the same way.
    int sign = 0;
    for (size_t k = out.size() - 10; k < out.size(); ++k) {
        const auto& r = out[k];
        double da = r.axis_cycles - out[out.size() - 10].axis_cycles;
        da -= 0.5 * std::round(da / 0.5);
        BOOST_CHECK_SMALL(da, 0.02);
        const double c = std::cos(6.283185307179586 * r.axis_cycles),
                     s = std::sin(6.283185307179586 * r.axis_cycles);
        double agree = 0;
        for (size_t i = 0; i < r.dumps.size(); ++i)
            agree += ((r.dumps[i].real() * c + r.dumps[i].imag() * s) > 0 ? 1 : -1)
                     * sky.w[r.j0 + (int64_t)i - sky.jw0];
        agree /= (double)r.dumps.size();
        BOOST_CHECK_GT(std::fabs(agree), 0.6);
        if (sign == 0)
            sign = agree > 0 ? 1 : -1;
        BOOST_CHECK_EQUAL(agree > 0 ? 1 : -1, sign);
    }
}

// While a tracked satellite's signal is gone the carrier loop steps on noise; it must stay where
// the signal, once back, pulls it in again. Unbounded, this run's loop ends a whole alias
// (33.3 Hz) off, where the signal holds it (live: PRN 1 sat 12 aliases, ~400 Hz, off).
BOOST_AUTO_TEST_CASE(carrier_loop_survives_noise) {
    gnss::PwParams p;
    p.search_s = 0.05;
    p.dll_s = 0.05;
    p.axis_s = 0.045;
    p.lose_windows = 1000; // the code loop holds through the gap
    gnss::PwDespread d(FS, LO, FC, p, tables());
    Sky sky;
    gnss::PwModel m;
    m.prn = PRN;
    m.sample = sky.s0;
    m.week = WEEK;
    m.chip_int = sky.chip0;
    m.carrier_cycles = sky.carr0 - sky.axis;
    m.doppler_hz = sky.fd;
    m.doppler_hz_per_s = sky.fdd;
    d.set_models({m});
    const size_t n = 245760;
    std::vector<int8_t> iq;
    std::vector<gnss::PwRecord> out;
    double worst = 0.0;
    for (int f = 0; f < 1250; ++f) {
        sky.cn0 = f >= 100 && f < 850 ? -100.0 : 55.0; // 1.5 s without signal
        sky.frame(sky.s0 + (int64_t)f * (int64_t)n, n, iq);
        d.process(iq.data(), n, sky.s0 + (int64_t)f * (int64_t)n, out);
        worst = std::max(worst, std::fabs(d.status()[0].carrier_corr_hz));
    }
    BOOST_CHECK_LE(worst, 1.0 / (8.0 * 0.015) + 1e-9); // half the loop's range, 15 ms records
    BOOST_CHECK_EQUAL(std::string(d.status()[0].state), "track");
    BOOST_CHECK_SMALL(d.status()[0].carrier_corr_hz, 0.25);
    BOOST_REQUIRE_GE(out.size(), 10u);
    int sign = 0;
    for (size_t k = out.size() - 10; k < out.size(); ++k) {
        const auto& r = out[k];
        const double c = std::cos(6.283185307179586 * r.axis_cycles),
                     s = std::sin(6.283185307179586 * r.axis_cycles);
        double agree = 0;
        for (size_t i = 0; i < r.dumps.size(); ++i)
            agree += ((r.dumps[i].real() * c + r.dumps[i].imag() * s) > 0 ? 1 : -1)
                     * sky.w[r.j0 + (int64_t)i - sky.jw0];
        agree /= (double)r.dumps.size();
        BOOST_CHECK_GT(std::fabs(agree), 0.6);
        if (sign == 0)
            sign = agree > 0 ? 1 : -1;
        BOOST_CHECK_EQUAL(agree > 0 ? 1 : -1, sign);
    }
}

// A satellite under the loop's per-window bar but clear over the loss test's windows keeps
// tracking with its loop held; once its signal stops it is dropped.
BOOST_AUTO_TEST_CASE(weak_holds_and_silence_drops) {
    gnss::PwParams p;
    p.search_s = 0.2;
    p.dll_s = 0.05;
    p.lose_windows = 10;
    gnss::PwDespread d(FS, LO, FC, p, tables());
    Sky sky;
    sky.cn0 = 40.0; // under 3 sigma per 0.05 s window (~42.6 dB-Hz), over it in ten (~37.6)
    gnss::PwModel m;
    m.prn = PRN;
    m.sample = sky.s0;
    m.week = WEEK;
    m.chip_int = sky.chip0;
    m.carrier_cycles = sky.carr0;
    m.doppler_hz = sky.fd;
    m.doppler_hz_per_s = sky.fdd;
    d.set_models({m});
    const size_t n = 245760;
    std::vector<int8_t> iq;
    std::vector<gnss::PwRecord> out;
    int f = 0;
    bool held = false;
    for (; f < 500; ++f) { // 1 s
        sky.frame(sky.s0 + (int64_t)f * (int64_t)n, n, iq);
        d.process(iq.data(), n, sky.s0 + (int64_t)f * (int64_t)n, out);
        held |= d.status()[0].holding;
    }
    BOOST_CHECK_EQUAL(std::string(d.status()[0].state), "track");
    BOOST_CHECK_EQUAL(d.status()[0].losses, 0);
    BOOST_CHECK(held);
    BOOST_CHECK_GT(out.size(), 0u);
    sky.cn0 = -100.0; // the signal stops
    for (; f < 900; ++f) {
        sky.frame(sky.s0 + (int64_t)f * (int64_t)n, n, iq);
        d.process(iq.data(), n, sky.s0 + (int64_t)f * (int64_t)n, out);
    }
    BOOST_CHECK_EQUAL(d.status()[0].losses, 1);
    BOOST_CHECK(std::string(d.status()[0].state) != "track");
}
