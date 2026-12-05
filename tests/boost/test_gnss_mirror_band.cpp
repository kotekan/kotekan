#define BOOST_TEST_MODULE "test_gnss_mirror_band"

#include "gnssMirrorBand.hpp" // for MirrorBand

#include <algorithm>                         // for clamp
#include <boost/test/included/unit_test.hpp> // for BOOST_CHECK, BOOST_AUTO_TEST_CASE
#include <cmath>                             // for floor, llround, remainder, sqrt
#include <complex>                           // for complex, polar, abs, conj
#include <random>                            // for mt19937, normal_distribution
#include <stdexcept>                         // for invalid_argument
#include <vector>                            // for vector

using cf = std::complex<float>;
using cd = std::complex<double>;
using gnss::MirrorBand;

namespace {

// 15.36 MSPS about 1225 MHz: blocks of 49152 samples, 625 bins per 195.3125 kHz channel (as at
// 122.88 MSPS, with blocks 8 times shorter). Channels 6260-6310 span 1222.7-1232.4 MHz, about
// the GPS L2 carrier at 1227.6 MHz (channel 6285.3).
constexpr double FS = 15.36e6, LO = 1225e6, L2 = 1227.6e6, CH = 195312.5;
constexpr int ID0 = 6260, ID1 = 6310, NEAR = 6285;
constexpr int BLOCKS = 16;
constexpr double DOPPLER = 3000.0, PHASE0 = 0.3; // Hz, cycles
constexpr double CHIP_RATE = 1.023e6;

double carrier_cycles(double t, double doppler) {
    return (L2 - LO + doppler) * t + PHASE0;
}

// int8 I/Q: a satellite on L2 with an in-phase and a quadrature BPSK code of amplitudes a_i and
// a_q, plus white noise of rms sigma per component.
std::vector<int8_t> sky(size_t n, double a_i, double a_q, double sigma, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> noise(0.0, sigma);
    std::vector<int8_t> iq(2 * n);
    double chip_i = 1, chip_q = 1;
    long last = -1;
    for (size_t s = 0; s < n; ++s) {
        const double t = s / FS;
        const long k = (long)std::floor(t * CHIP_RATE);
        if (k != last) {
            chip_i = (rng() & 1) ? 1.0 : -1.0;
            chip_q = (rng() & 1) ? 1.0 : -1.0;
            last = k;
        }
        const cd v =
            cd(a_i * chip_i, a_q * chip_q) * std::polar(1.0, 2 * M_PI * carrier_cycles(t, DOPPLER));
        iq[2 * s] = (int8_t)std::clamp(std::llround(v.real() + noise(rng)), -127LL, 127LL);
        iq[2 * s + 1] = (int8_t)std::clamp(std::llround(v.imag() + noise(rng)), -127LL, 127LL);
    }
    return iq;
}

struct Channels {
    std::vector<cf> mirror, direct;
    size_t stride;
};

Channels run(MirrorBand& band, const std::vector<int8_t>& iq) {
    const size_t n = band.block_samples(), m = band.out_per_block();
    Channels c;
    c.stride = BLOCKS * m;
    c.mirror.resize(band.num_channels() * c.stride);
    c.direct.resize(band.num_channels() * c.stride);
    for (size_t b = 0; b < BLOCKS; ++b)
        band.process(iq.data() + 2 * b * n, c.mirror.data() + b * m, c.direct.data() + b * m,
                     c.stride);
    return c;
}

// Channel freq_id's direct samples against its mirror samples rotated for a satellite of the
// given Doppler, over the direct power.
cd rho(const MirrorBand& band, const Channels& c, int freq_id, double doppler) {
    const size_t n = band.block_samples(), m = band.out_per_block();
    const size_t i = (size_t)(freq_id - ID0);
    cd sum = 0;
    double pow = 0;
    for (size_t b = 0; b < BLOCKS; ++b)
        for (size_t j = 0; j < m; ++j) {
            const double t = (b * n + band.shift() + j * (double)n / m) / FS;
            const double rot =
                band.rotation_cycles((int64_t)(b * n), j, carrier_cycles(t, doppler));
            const cd d = c.direct[i * c.stride + b * m + j];
            const cd r = cd(c.mirror[i * c.stride + b * m + j]) * std::polar(1.0, 2 * M_PI * rot);
            sum += d * std::conj(r);
            pow += std::norm(d);
        }
    return sum / pow;
}

cd rho_near(const MirrorBand& band, const Channels& c, double doppler) {
    return (rho(band, c, NEAR - 1, doppler) + rho(band, c, NEAR, doppler)
            + rho(band, c, NEAR + 1, doppler))
           / 3.0;
}

} // namespace

BOOST_AUTO_TEST_CASE(geometry) {
    MirrorBand band(FS, LO, L2, CH, ID0, ID1, "");
    BOOST_CHECK_EQUAL(band.block_samples(), 49152u);
    BOOST_CHECK_EQUAL(band.out_per_block(), 625u);
    BOOST_CHECK_EQUAL(band.num_channels(), (size_t)(ID1 - ID0 + 1));
    // The live geometry: 122.88 MSPS gives 3.2 ms blocks, five to a 1966080-sample frame.
    MirrorBand live(122.88e6, LO, L2, CH, 6180, 6390, "");
    BOOST_CHECK_EQUAL(live.block_samples(), 393216u);
    BOOST_CHECK_EQUAL(live.out_per_block(), 625u);
}

BOOST_AUTO_TEST_CASE(geometry_must_be_exact) {
    BOOST_CHECK_THROW(MirrorBand(FS, LO + 100, L2, CH, ID0, ID1, ""), std::invalid_argument);
    BOOST_CHECK_THROW(MirrorBand(FS, LO, L2 + 100, CH, ID0, ID1, ""), std::invalid_argument);
    // 6320 is 9.4 MHz above the LO, outside the 15.36 MHz band.
    BOOST_CHECK_THROW(MirrorBand(FS, LO, L2, CH, ID0, 6320, ""), std::invalid_argument);
    BOOST_CHECK_THROW(MirrorBand(FS, LO, L2, CH, ID1, ID0, ""), std::invalid_argument);
}

BOOST_AUTO_TEST_CASE(rotation_is_exact) {
    MirrorBand band(FS, LO, L2, CH, ID0, ID1, "");
    // The reflection is 16640 bins: 16640 * 3 / 625 = 79.872 cycles at output sample 3.
    BOOST_CHECK_CLOSE(band.rotation_cycles(7 * 49152, 3, 0.25), 0.5 - 0.872 + 1.0, 1e-9);
    // A block start that is not a whole number of blocks adds 16640 * 1000 / 49152 cycles.
    BOOST_CHECK_CLOSE(band.rotation_cycles(1000, 0, 0.0),
                      1.0 - (16640.0 * 1000 / 49152 - std::floor(16640.0 * 1000 / 49152)), 1e-9);
}

BOOST_AUTO_TEST_CASE(white_noise_keeps_its_rms) {
    MirrorBand band(FS, LO, L2, CH, ID0, ID1, "");
    const auto c = run(band, sky(BLOCKS * band.block_samples(), 0, 0, 20.0, 1));
    double pd = 0, pm = 0;
    for (size_t k = 0; k < c.direct.size(); ++k) {
        pd += std::norm(c.direct[k]);
        pm += std::norm(c.mirror[k]);
    }
    const double expect = 2 * 20.0 * 20.0;
    BOOST_CHECK_CLOSE(pd / c.direct.size(), expect, 3.0);
    BOOST_CHECK_CLOSE(pm / c.mirror.size(), expect, 3.0);
}

// A real code's mirror correlates with its own channel at +|C|^2: rho is the in-phase code's
// share of the channel power, about 0.14 here, less 3% for the Doppler. The quadrature code
// gives the same with the sign reversed. Noise in rho is ~0.01 per channel.
BOOST_AUTO_TEST_CASE(in_phase_code_correlates) {
    MirrorBand band(FS, LO, L2, CH, ID0, ID1, "");
    const auto c = run(band, sky(BLOCKS * band.block_samples(), 3.0, 0, 20.0, 2));
    const cd near = rho_near(band, c, DOPPLER);
    BOOST_TEST_MESSAGE("in phase: rho near the carrier " << near);
    BOOST_CHECK(near.real() > 0.10 && near.real() < 0.18);
    BOOST_CHECK(std::abs(near.imag()) < 0.03);
    // Far from the carrier the code has no power, and the wrong Doppler finds none.
    BOOST_CHECK(std::abs(rho(band, c, ID1, DOPPLER)) < 0.04);
    BOOST_CHECK(std::abs(rho_near(band, c, DOPPLER + 50)) < 0.03);
}

BOOST_AUTO_TEST_CASE(quadrature_code_correlates_negative) {
    MirrorBand band(FS, LO, L2, CH, ID0, ID1, "");
    const auto c = run(band, sky(BLOCKS * band.block_samples(), 0, 3.0, 20.0, 3));
    const cd near = rho_near(band, c, DOPPLER);
    BOOST_TEST_MESSAGE("quadrature: rho near the carrier " << near);
    BOOST_CHECK(near.real() < -0.10 && near.real() > -0.18);
    BOOST_CHECK(std::abs(near.imag()) < 0.03);
}

BOOST_AUTO_TEST_CASE(balanced_pair_cancels) {
    MirrorBand band(FS, LO, L2, CH, ID0, ID1, "");
    const auto c = run(band, sky(BLOCKS * band.block_samples(), 3.0, 3.0, 20.0, 4));
    BOOST_CHECK(std::abs(rho_near(band, c, DOPPLER)) < 0.03);
}

// A shift of d input samples takes each output sample d samples later, still mixed down from
// the channel centre at its own time: a tone j bins from the centre turns by j d / n cycles.
BOOST_AUTO_TEST_CASE(shift_delays_a_tone) {
    MirrorBand band(FS, LO, L2, CH, ID0, ID1, "");
    const size_t n = band.block_samples(), m = band.out_per_block();
    const int64_t j0 = 7, k0 = std::llround((NEAR * CH - LO) / (FS / n)) + j0;
    std::vector<int8_t> iq(2 * BLOCKS * n);
    for (size_t s = 0; s < BLOCKS * n; ++s) {
        const cd v = std::polar(50.0, 2 * M_PI * (double)((k0 * (int64_t)s) % (int64_t)n) / n);
        iq[2 * s] = (int8_t)std::llround(v.real());
        iq[2 * s + 1] = (int8_t)std::llround(v.imag());
    }
    const auto c0 = run(band, iq);
    const double d = 40.25;
    band.set_shift(d);
    const auto c1 = run(band, iq);
    const size_t i = (size_t)(NEAR - ID0);
    cd turn = 0;
    for (size_t k = 0; k < c0.stride; ++k)
        turn += cd(c1.direct[i * c0.stride + k]) * std::conj(cd(c0.direct[i * c0.stride + k]));
    const double want = 2 * M_PI * (double)j0 * d / (double)n;
    BOOST_CHECK_SMALL(std::remainder(std::arg(turn) - want, 2 * M_PI), 1e-3);
    BOOST_CHECK_THROW(band.set_shift((double)n / m), std::invalid_argument);
}

// Shifted, the mirror still correlates once the rotation counts the shift.
BOOST_AUTO_TEST_CASE(shifted_code_correlates) {
    MirrorBand band(FS, LO, L2, CH, ID0, ID1, "");
    band.set_shift(60.5);
    const auto c = run(band, sky(BLOCKS * band.block_samples(), 3.0, 0, 20.0, 2));
    const cd near = rho_near(band, c, DOPPLER);
    BOOST_TEST_MESSAGE("shifted, in phase: rho near the carrier " << near);
    BOOST_CHECK(near.real() > 0.10 && near.real() < 0.18);
    BOOST_CHECK(std::abs(near.imag()) < 0.03);
}
