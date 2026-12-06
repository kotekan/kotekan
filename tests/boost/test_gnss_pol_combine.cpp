#define BOOST_TEST_MODULE "test_gnss_pol_combine"

#include "gnssPolCombine.hpp" // for PolCombine

#include <boost/test/included/unit_test.hpp>
#include <cmath>   // for abs, exp, sqrt
#include <complex> // for complex, polar, arg, conj, norm
#include <random>  // for mt19937, normal_distribution

using cd = std::complex<double>;
using gnss::PolCombine;

namespace {

constexpr double DT = 0.02; // one record, s
constexpr double TAU = 3.0; // elem_sum_pol_tau_s
const double ALPHA = 1.0 - std::exp(-DT / TAU);
const cd J1 = std::polar(0.8, 1.0); // the pol-1 sub-beam's response, held

// The pol-0 sub-beam's response through a near null: its real part runs from +1 to -1 between
// t = 20 s and 40 s and the imaginary part stays at eps, so arg J0 swings by nearly half a turn
// where |J0| is smallest.
cd j0_at(double t, double eps) {
    const double x = (t < 20.0) ? 1.0 : (t > 40.0) ? -1.0 : 1.0 - (t - 20.0) / 10.0;
    return cd(x, eps);
}

cd combine(const PolCombine& pc, cd b0, cd b1) {
    return std::conj(pc.w0) * b0 + std::conj(pc.w1) * b1;
}

// The combine with the phase tied to pol 0: weights (1, c), c = <B1 conj B0> / <|B0|^2>.
cd combine_on_pol0(const PolCombine& pc, cd b0, cd b1) {
    return b0 + std::conj(pc.r10 / pc.r00) * b1;
}

} // namespace

BOOST_AUTO_TEST_CASE(pol0_alone_until_warm) {
    PolCombine pc;
    const cd j0 = std::polar(1.0, 0.3);
    for (int k = 0; k < 100; ++k) // 2 s of a 3 s EMA
        pc.update(j0, J1, ALPHA);
    BOOST_CHECK(!pc.warm());
    BOOST_CHECK_EQUAL(pc.w0, cd(1.0, 0.0));
    BOOST_CHECK_EQUAL(pc.w1, cd(0.0, 0.0));
}

BOOST_AUTO_TEST_CASE(converges_to_max_ratio_weights) {
    // On a steady signal the weights are J / |J| with pol 0's weight real: the first step is
    // taken from (1, 0), so the combined phase starts as B0's and the amplitude is |J|.
    PolCombine pc;
    const cd j0 = std::polar(0.6, 0.3);
    const cd s = std::polar(1.0, -1.1); // the carrier
    for (int k = 0; k < 1000; ++k)
        pc.update(s * j0, s * J1, ALPHA);
    BOOST_CHECK(pc.warm());
    const double nj = std::sqrt(std::norm(j0) + std::norm(J1));
    BOOST_CHECK_SMALL(std::abs(pc.w0 - std::abs(j0) / nj), 1e-9);
    BOOST_CHECK_SMALL(std::abs(pc.w1 - J1 * std::conj(j0) / (std::abs(j0) * nj)), 1e-9);
    const cd y = combine(pc, s * j0, s * J1);
    BOOST_CHECK_CLOSE(std::abs(y), nj, 1e-6);
    BOOST_CHECK_SMALL(std::arg(y * std::conj(s * j0)), 1e-9);
}

BOOST_AUTO_TEST_CASE(carrier_holds_through_a_pol0_null) {
    // Pol 0 passes within 0.05 of a null over 20 s while pol 1 holds the signal. The combined
    // carrier moves by the power-weighted share of pol 0's swing, ~0.1 rad; tied to pol 0 it
    // swings by nearly half a turn.
    PolCombine pc;
    double worst = 0.0, worst_pol0 = 0.0, min_overlap = 1.0;
    cd y_ref(0.0, 0.0), y0_ref(0.0, 0.0);
    for (int k = 0; k < 3000; ++k) {
        const double t = k * DT;
        const cd b0 = j0_at(t, 0.05), b1 = J1;
        const cd w0 = pc.w0, w1 = pc.w1;
        pc.update(b0, b1, ALPHA);
        if (t < 15.0)
            continue;
        // each step keeps <w_old, w_new> real and positive
        const cd ov = std::conj(w0) * pc.w0 + std::conj(w1) * pc.w1;
        BOOST_REQUIRE_SMALL(ov.imag(), 1e-12);
        min_overlap = std::min(min_overlap, ov.real());
        const cd y = combine(pc, b0, b1), y0 = combine_on_pol0(pc, b0, b1);
        if (y_ref == cd(0.0, 0.0)) {
            y_ref = y;
            y0_ref = y0;
        }
        worst = std::max(worst, std::abs(std::arg(y * std::conj(y_ref))));
        worst_pol0 = std::max(worst_pol0, std::abs(std::arg(y0 * std::conj(y0_ref))));
        // and never loses the signal: pol 1 alone gives 0.8, less what the EMA's lag costs
        BOOST_REQUIRE_GT(std::abs(y), 0.7);
    }
    BOOST_CHECK_GT(min_overlap, 0.999);
    BOOST_CHECK_LT(worst, 0.2);
    BOOST_CHECK_GT(worst_pol0, 2.8);
}

BOOST_AUTO_TEST_CASE(carrier_holds_through_a_pol0_null_in_noise) {
    // The same pass with each sub-beam at an amplitude SNR of 3 per record.
    std::mt19937 rng(7);
    std::normal_distribution<double> g(0.0, 0.3 / std::sqrt(2.0));
    PolCombine pc;
    cd acc_before(0.0, 0.0), acc_after(0.0, 0.0);
    for (int k = 0; k < 3000; ++k) {
        const double t = k * DT;
        const cd b0 = j0_at(t, 0.05) + cd(g(rng), g(rng));
        const cd b1 = J1 + cd(g(rng), g(rng));
        pc.update(b0, b1, ALPHA);
        const cd y = combine(pc, b0, b1);
        if (t >= 10.0 && t < 20.0)
            acc_before += y;
        if (t >= 50.0)
            acc_after += y;
    }
    BOOST_CHECK_LT(std::abs(std::arg(acc_after * std::conj(acc_before))), 0.25);
}

BOOST_AUTO_TEST_CASE(gauge_relates_the_two_conventions) {
    // What the chain exports: the combine on the pol-0 convention's weights (|w0|, w1
    // conj(gauge)), rotated by conj(gauge), is the continuous combine; rotated back by the
    // published gauge it is the pol-0 convention's, whose phase is B0's wherever pol 0 holds
    // the signal. Checked through the null pass, where the gauge itself swings.
    PolCombine pc;
    double swing = 0.0;
    for (int k = 0; k < 3000; ++k) {
        const double t = k * DT;
        const cd b0 = j0_at(t, 0.05), b1 = J1;
        pc.update(b0, b1, ALPHA);
        const cd u = pc.gauge();
        BOOST_REQUIRE_CLOSE(std::abs(u), 1.0, 1e-9);
        const cd y_pol0 = std::abs(pc.w0) * b0 + std::conj(pc.w1 * std::conj(u)) * b1;
        BOOST_REQUIRE_SMALL(std::abs(y_pol0 * std::conj(u) - combine(pc, b0, b1)), 1e-12);
        if (t > 15.0 && (t < 25.0 || t > 45.0)) // pol 0 strong: either side of the null
            BOOST_REQUIRE_SMALL(std::arg(y_pol0 * std::conj(b0)), 0.05);
        if (t > 15.0)
            swing = std::max(swing, std::abs(std::arg(u)));
    }
    BOOST_CHECK_GT(swing, 2.8); // the gauge takes the half turn the carrier no longer does
    PolCombine none;
    none.w0 = cd(0.0, 0.0);
    none.w1 = cd(0.0, 1.0);
    BOOST_CHECK_EQUAL(none.gauge(), cd(1.0, 0.0));
}

BOOST_AUTO_TEST_CASE(no_signal_keeps_the_weights) {
    PolCombine pc;
    for (int k = 0; k < 1000; ++k)
        pc.update(cd(1.0, 0.0), J1, ALPHA);
    const cd w0 = pc.w0, w1 = pc.w1;
    for (int k = 0; k < 100000; ++k) // the EMAs decay to exactly zero power
        pc.update(cd(0.0, 0.0), cd(0.0, 0.0), 0.25);
    BOOST_CHECK(std::isfinite(pc.w0.real()) && std::isfinite(pc.w1.real()));
    BOOST_CHECK_SMALL(std::abs(pc.w0 - w0), 1e-9);
    BOOST_CHECK_SMALL(std::abs(pc.w1 - w1), 1e-9);
}
