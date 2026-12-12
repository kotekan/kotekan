#define BOOST_TEST_MODULE "test_gnss_shared_pin"

#include "gnssSharedPin.hpp" // for ref_offset, pin_rotation, RefOffset, formation_frozen, reseed_due

#include <boost/test/included/unit_test.hpp>
#include <cmath>   // for abs, sqrt, cos, sin
#include <complex> // for complex, polar, arg
#include <random>  // for mt19937, normal_distribution
#include <vector>

using cd = std::complex<double>;
using gnss::pin_rotation;
using gnss::ref_offset;

namespace {

constexpr double DEG = M_PI / 180.0;

// A random instrument: n elements with distinct amplitudes and phases (16 is one pol half).
std::vector<cd> instrument(int n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> ph(-M_PI, M_PI), amp(0.5, 1.5);
    std::vector<cd> v((size_t)n);
    for (auto& x : v)
        x = std::polar(amp(rng), ph(rng));
    return v;
}

std::vector<cd> rotated(const std::vector<cd>& v, double a) {
    std::vector<cd> out(v);
    for (auto& x : out)
        x *= std::polar(1.0, a);
    return out;
}

double wrap(double a) {
    return std::arg(std::polar(1.0, a));
}

} // namespace

BOOST_AUTO_TEST_CASE(offset_of_a_rotated_copy_is_the_rotation) {
    const auto F = instrument(16, 1);
    const auto G = rotated(F, 139.0 * DEG);
    const auto o = ref_offset(F.data(), G.data(), 0, 16);
    BOOST_REQUIRE(o.ok);
    BOOST_CHECK_SMALL(wrap(o.err_rad - 139.0 * DEG), 1e-12);
    BOOST_CHECK_CLOSE(o.sim, 1.0, 1e-9);
}

BOOST_AUTO_TEST_CASE(a_first_model_is_pinned_in_full) {
    const auto F = instrument(16, 2);
    auto G = rotated(F, -100.0 * DEG);
    const cd rot = pin_rotation(ref_offset(F.data(), G.data(), 0, 16), false, 1.0 * DEG);
    for (auto& x : G)
        x *= rot;
    const auto o = ref_offset(F.data(), G.data(), 0, 16);
    BOOST_CHECK_SMALL(o.err_rad, 1e-12);
}

BOOST_AUTO_TEST_CASE(a_warm_model_slews_and_never_steps) {
    // 139 deg off F at 1 deg per consensus update: it must arrive in 139 updates, each step at
    // most 1 deg, the offset falling monotonically.
    const auto F = instrument(16, 3);
    auto G = rotated(F, 139.0 * DEG);
    double prev = 139.0 * DEG;
    int n = 0;
    for (; n < 400; ++n) {
        const auto o = ref_offset(F.data(), G.data(), 0, 16);
        if (std::abs(o.err_rad) < 1e-9)
            break;
        const cd rot = pin_rotation(o, true, 1.0 * DEG);
        BOOST_REQUIRE_LE(std::abs(std::arg(rot)), 1.0 * DEG + 1e-12);
        for (auto& x : G)
            x *= rot;
        const double now = std::abs(ref_offset(F.data(), G.data(), 0, 16).err_rad);
        BOOST_REQUIRE_LT(now, prev + 1e-12);
        prev = now;
    }
    BOOST_CHECK_EQUAL(n, 139);
}

BOOST_AUTO_TEST_CASE(the_slew_takes_the_short_way_round) {
    const auto F = instrument(16, 4);
    auto G = rotated(F, -170.0 * DEG);
    const cd rot = pin_rotation(ref_offset(F.data(), G.data(), 0, 16), true, 1.0 * DEG);
    BOOST_CHECK_CLOSE(std::arg(rot), 1.0 * DEG, 1e-9); // -170 is corrected upward, not by -190
}

BOOST_AUTO_TEST_CASE(no_projection_means_no_pin) {
    const std::vector<cd> zero(16, cd(0.0, 0.0));
    const auto F = instrument(16, 5);
    BOOST_CHECK(!ref_offset(zero.data(), F.data(), 0, 16).ok);
    BOOST_CHECK(!ref_offset(F.data(), zero.data(), 0, 16).ok);
    // A zero step limit leaves a warm model where it is.
    const auto o = ref_offset(F.data(), rotated(F, 0.5).data(), 0, 16);
    BOOST_CHECK_EQUAL(pin_rotation(o, true, 0.0), cd(1.0, 0.0));
}

BOOST_AUTO_TEST_CASE(only_the_named_half_is_read) {
    // Pol 1's half is the other polarisation: its phases must not move pol 0's pin.
    auto F = instrument(32, 6);
    auto G = rotated(F, 40.0 * DEG);
    for (int e = 16; e < 32; ++e)
        G[(size_t)e] = std::polar(1.0, -2.0); // pol 1 unrelated
    const auto o0 = ref_offset(F.data(), G.data(), 0, 16);
    BOOST_CHECK_SMALL(wrap(o0.err_rad - 40.0 * DEG), 1e-12);
}

BOOST_AUTO_TEST_CASE(instances_that_started_apart_end_together) {
    // Two instances of one band: different noise, first models pinned 139 deg apart (one good
    // shadow, one poor). Pinned to the same F they converge to within the noise of their
    // shapes, not to within their starting offset.
    const auto F = instrument(16, 7);
    std::mt19937 rng(8);
    std::normal_distribution<double> nz(0.0, 0.15);
    auto noisy = [&](double a) {
        auto v = rotated(F, a);
        for (auto& x : v)
            x += cd(nz(rng), nz(rng));
        return v;
    };
    auto A = noisy(0.0), B = noisy(139.0 * DEG);
    BOOST_REQUIRE_GT(ref_offset(F.data(), B.data(), 0, 16).sim, 0.9);
    for (int n = 0; n < 300; ++n)
        for (auto* G : {&A, &B}) {
            const cd rot = pin_rotation(ref_offset(F.data(), G->data(), 0, 16), true, 1.0 * DEG);
            for (auto& x : *G)
                x *= rot;
        }
    const auto ab = ref_offset(A.data(), B.data(), 0, 16);
    BOOST_CHECK_LT(std::abs(ab.err_rad), 3.0 * DEG);
}

BOOST_AUTO_TEST_CASE(no_first_model_inside_the_formation_cone) {
    // A fresh post at 4.9 deg forbids forming in an 8 deg cone; outside the cone, on a post
    // older than 120 s, or with the cone at 0, it does not.
    using gnss::formation_frozen;
    BOOST_CHECK(formation_frozen(1000.0, 990.0, 4.9, 8.0));
    BOOST_CHECK(!formation_frozen(1000.0, 990.0, 8.5, 8.0));
    BOOST_CHECK(!formation_frozen(1000.0, 800.0, 4.9, 8.0)); // stale post: no evidence
    BOOST_CHECK(!formation_frozen(1000.0, 990.0, 4.9, 0.0)); // disabled
}

BOOST_AUTO_TEST_CASE(a_half_below_the_floor_is_reseeded_once_after_reseed_s) {
    // Warm, sim 0.2 against a 0.5 floor: nothing for 599 s, a re-seed at 600 s, then nothing
    // again until the next full interval.
    using gnss::reseed_due;
    gnss::ReseedState s;
    bool fired = false;
    for (int t = 0; t < 600; ++t)
        fired = fired || reseed_due(s, true, 0.2, 0.5, true, 1000.0 + t, 600.0);
    BOOST_CHECK(!fired);
    BOOST_CHECK(reseed_due(s, true, 0.2, 0.5, true, 1600.0, 600.0));
    BOOST_CHECK_EQUAL(s.n, 1);
    // Still below the floor afterwards (adaptation has not caught up): a new episode starts
    // on the next call and the next re-seed comes one full interval later, not sooner.
    fired = false;
    for (int t = 1; t <= 600; ++t)
        fired = fired || reseed_due(s, true, 0.2, 0.5, true, 1600.0 + t, 600.0);
    BOOST_CHECK(!fired);
    BOOST_CHECK(reseed_due(s, true, 0.2, 0.5, true, 2201.0, 600.0));
    BOOST_CHECK_EQUAL(s.n, 2);
}

BOOST_AUTO_TEST_CASE(a_recovering_or_unmeasurable_half_is_not_reseeded) {
    using gnss::reseed_due;
    gnss::ReseedState s;
    for (int t = 0; t < 500; ++t)
        reseed_due(s, true, 0.2, 0.5, true, 1000.0 + t, 600.0);
    // Back above the floor at 500 s: the episode ends and the clock restarts.
    BOOST_CHECK(!reseed_due(s, true, 0.6, 0.5, true, 1500.0, 600.0));
    BOOST_CHECK_LT(s.low_since, 0.0);
    for (int t = 0; t < 599; ++t)
        BOOST_REQUIRE(!reseed_due(s, true, 0.2, 0.5, true, 1501.0 + t, 600.0));
    // An unmeasurable similarity (F has no projection on this half) is not "below".
    gnss::ReseedState u;
    for (int t = 0; t < 2000; ++t)
        BOOST_REQUIRE(!reseed_due(u, false, 0.0, 0.5, true, 1000.0 + t, 600.0));
    BOOST_CHECK_EQUAL(u.n, 0);
    // reseed_s 0 disables it.
    gnss::ReseedState d;
    for (int t = 0; t < 2000; ++t)
        BOOST_REQUIRE(!reseed_due(d, true, 0.1, 0.5, true, 1000.0 + t, 0.0));
}

BOOST_AUTO_TEST_CASE(a_reseeded_half_is_the_reference_in_phase_and_shape) {
    // What the stage does on a re-seed: the half takes F verbatim, so the offset and the
    // similarity against F are exact and the normal pin has nothing left to do.
    const auto F = instrument(16, 9);
    auto G = instrument(16, 10); // unrelated shape: sim ~0.2
    BOOST_REQUIRE_LT(ref_offset(F.data(), G.data(), 0, 16).sim, 0.5);
    G = F;
    const auto o = ref_offset(F.data(), G.data(), 0, 16);
    BOOST_CHECK_CLOSE(o.sim, 1.0, 1e-9);
    BOOST_CHECK_SMALL(o.err_rad, 1e-12);
    const cd r = pin_rotation(o, true, 1.0 * DEG);
    BOOST_CHECK_CLOSE(r.real(), 1.0, 1e-9);
    BOOST_CHECK_SMALL(r.imag(), 1e-12);
}

BOOST_AUTO_TEST_CASE(the_sibling_pol_decides_whether_f_or_the_model_is_wrong) {
    // The stage's condition: sib_ok = the same assembler's other pol matches F at
    // reseed_sib_sim (0.8) or better. One pol off F with the other on it re-seeds; both off F
    // at once (new F-engine gains) must leave the re-seed inert, so F is re-taken instead.
    using gnss::reseed_due;
    const double sib_floor = 0.8;
    gnss::ReseedState one_pol_broken;
    bool fired = false;
    for (int t = 0; t <= 600; ++t)
        fired = fired
                || reseed_due(one_pol_broken, true, 0.2, 0.5, 0.9 >= sib_floor, 1000.0 + t, 600.0);
    BOOST_CHECK(fired);
    BOOST_CHECK_EQUAL(one_pol_broken.n, 1);

    gnss::ReseedState f_is_stale;
    for (int t = 0; t < 7200; ++t)
        BOOST_REQUIRE(!reseed_due(f_is_stale, true, 0.2, 0.5, 0.3 >= sib_floor, 1000.0 + t, 600.0));
    BOOST_CHECK_EQUAL(f_is_stale.n, 0);
    BOOST_CHECK_LT(f_is_stale.low_since, 0.0); // no episode is even open
}

BOOST_AUTO_TEST_CASE(shape_mode_gives_every_instance_the_same_weights) {
    // Two instances whose models differ (independent errors on one instrument): at mix 0 each
    // keeps its own model exactly, at mix 1 both combine with F scaled to sum|w| = 1.
    const auto F = instrument(16, 11);
    double s = 0.0;
    for (const auto& x : F)
        s += std::abs(x);
    std::vector<std::vector<cd>> w;
    for (unsigned seed : {12u, 13u}) {
        auto G = instrument(16, seed);
        for (int e = 0; e < 16; ++e)
            G[e] = F[e] + 0.5 * G[e];
        std::vector<cd> own(16), shape(16);
        gnss::blend_to_ref(G.data(), F.data(), own.data(), 0, 16, 0.0);
        gnss::blend_to_ref(G.data(), F.data(), shape.data(), 0, 16, 1.0);
        for (int e = 0; e < 16; ++e) {
            BOOST_CHECK_EQUAL(own[e], G[e]);
            BOOST_CHECK_SMALL(std::abs(shape[e] - F[e] / s), 1e-12);
        }
        w.push_back(shape);
    }
    for (int e = 0; e < 16; ++e)
        BOOST_CHECK_EQUAL(w[0][e], w[1][e]);
}

BOOST_AUTO_TEST_CASE(the_switch_moves_a_satellite_phase_gradually) {
    // The stage's ramp: mix steps by 1 s / 60 s each consensus pass. The combined phase of a
    // satellite, arg<w, x>, must go from the model's to F's and back with no pass carrying more
    // than a tenth of the change.
    const auto F = instrument(16, 14);
    auto G = instrument(16, 15);
    auto x = instrument(16, 16);
    for (int e = 0; e < 16; ++e) {
        G[e] = F[e] + 1.5 * G[e];
        x[e] = F[e] + 1.5 * x[e];
    }
    // the stage's model: normalised to sum|g| = 1 and pinned on F's phase
    double sg = 0.0;
    for (const auto& g : G)
        sg += std::abs(g);
    G = rotated(G, -ref_offset(F.data(), G.data(), 0, 16).err_rad);
    for (auto& g : G)
        g /= sg;
    std::vector<cd> w(16);
    cd y0(0.0, 0.0), y1(0.0, 0.0);
    double s = 0.0;
    for (const auto& f : F)
        s += std::abs(f);
    for (int e = 0; e < 16; ++e) {
        y0 += std::conj(G[e]) * x[e];
        y1 += std::conj(F[e] / s) * x[e];
    }
    // the switch has a phase to move: the two weightings disagree on this satellite
    const double total = std::abs(wrap(std::arg(y1) - std::arg(y0)));
    BOOST_REQUIRE_GT(total, 10.0 * DEG);
    double mix = 0.0, prev = 0.0;
    bool first = true;
    for (int pass = 0; pass < 130; ++pass) {
        mix = gnss::step_toward(mix, pass < 65 ? 1.0 : 0.0, 1.0 / 60.0);
        gnss::blend_to_ref(G.data(), F.data(), w.data(), 0, 16, mix);
        cd y(0.0, 0.0);
        for (int e = 0; e < 16; ++e)
            y += std::conj(w[e]) * x[e];
        if (!first)
            BOOST_CHECK_LT(std::abs(wrap(std::arg(y) - prev)), 0.1 * total);
        prev = std::arg(y);
        first = false;
        if (pass == 64) {
            BOOST_CHECK_EQUAL(mix, 1.0);
            BOOST_CHECK_SMALL(wrap(std::arg(y) - std::arg(y1)), 1e-12);
        }
    }
    BOOST_CHECK_EQUAL(mix, 0.0);
}

namespace {
// The consensus of shared_consensus on one pol: the first model is the first shadow alone; each
// pass then averages every shadow, unit-normalised and rotated onto the model, into an EMA.
std::vector<cd> consensus(const std::vector<std::vector<cd>>& sh, int passes, double beta) {
    std::vector<cd> g = sh[0];
    for (int p = 0; p < passes; ++p) {
        std::vector<cd> acc(g.size(), cd(0.0, 0.0));
        for (const auto& v : sh) {
            cd x(0.0, 0.0);
            double s = 0.0;
            for (size_t e = 0; e < v.size(); ++e) {
                x += std::conj(g[e]) * v[e];
                s += std::abs(v[e]);
            }
            const cd rot = std::conj(x) / std::abs(x);
            for (size_t e = 0; e < v.size(); ++e)
                acc[e] += v[e] * rot / s / (double)sh.size();
        }
        for (size_t e = 0; e < g.size(); ++e)
            g[e] += beta * (acc[e] - g[e]);
    }
    return g;
}
int agreeing(const std::vector<std::vector<cd>>& sh, const std::vector<cd>& g, double min_sim) {
    int n = 0;
    for (const auto& v : sh) {
        const auto o = ref_offset(g.data(), v.data(), 0, (int)g.size());
        n += o.ok && o.sim >= min_sim;
    }
    return n;
}
// k shadows of one satellite each: the instrument g at that satellite's phase, plus noise of
// relative amplitude @p snr_inv per element; snr_inv large = shadows learned on noise.
std::vector<std::vector<cd>> shadows(const std::vector<cd>& g, int k, double snr_inv,
                                     unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_real_distribution<double> ph(-M_PI, M_PI);
    std::vector<std::vector<cd>> out;
    for (int i = 0; i < k; ++i) {
        const double a = ph(rng);
        std::vector<cd> v(g.size());
        for (size_t e = 0; e < g.size(); ++e)
            v[e] = g[e] * std::polar(1.0, a) + snr_inv * cd(nd(rng), nd(rng));
        out.push_back(v);
    }
    return out;
}
} // namespace

// A first model is one shadow alone: it latches no own pin while others are warm.
BOOST_AUTO_TEST_CASE(own_pin_waits_for_a_mature_model) {
    BOOST_CHECK(!gnss::own_pin_latchable(1, 6, 4)); // the first model: one shadow of six warm
    BOOST_CHECK(!gnss::own_pin_latchable(3, 6, 4));
    BOOST_CHECK(gnss::own_pin_latchable(4, 6, 4));
    BOOST_CHECK(gnss::own_pin_latchable(1, 1, 4)); // a band with one satellite: as before
    BOOST_CHECK(gnss::own_pin_latchable(2, 2, 4));
    BOOST_CHECK(!gnss::own_pin_latchable(0, 0, 4));
}

// 12-11 bad start: nodes started while the broker's clock was wrong, so every shadow learned
// noise. Their consensus must not count as mature (shadows at 0.7 of it), whether 4 or 8 of them;
// a healthy consensus is (shadows at ~0.9 and above).
BOOST_AUTO_TEST_CASE(noise_shadows_make_no_mature_model) {
    const auto g = instrument(16, 7);
    for (int k : {4, 6, 8}) {
        for (unsigned seed = 1; seed <= 20; ++seed) {
            const auto noise = shadows(g, k, 30.0, 100 * k + seed);
            const auto m = consensus(noise, 30, 0.25);
            BOOST_CHECK_LT(agreeing(noise, m, 0.7), std::min(4, k));
        }
        const auto good = shadows(g, k, 0.15, 7000 + k);
        const auto m = consensus(good, 30, 0.25);
        BOOST_CHECK_EQUAL(agreeing(good, m, 0.7), k);
    }
}

// The replay: a pin latched on noise, then the broker re-anchors and the shadows turn healthy.
// The mature model no longer matches the pin; after drop_s the pin is dropped once (re-anchored
// and latched again from the mature model), and a healthy pin is never dropped.
BOOST_AUTO_TEST_CASE(a_pin_latched_on_noise_is_dropped_by_a_mature_model) {
    const auto g = instrument(16, 11);
    const auto noise_pin = consensus(shadows(g, 1, 30.0, 5), 1, 1.0);
    const auto good = shadows(g, 6, 0.15, 9);
    const auto m = consensus(good, 30, 0.25);
    const bool mature = gnss::own_pin_latchable(agreeing(good, m, 0.7), 6, 4);
    BOOST_REQUIRE(mature);
    const auto o = ref_offset(noise_pin.data(), m.data(), 0, 16);
    BOOST_TEST_MESSAGE("noise pin against the mature model: shape similarity " << o.sim);
    BOOST_REQUIRE_LT(o.sim, 0.5);
    gnss::OwnPinState s;
    int drops = 0;
    for (double t = 0.0; t <= 300.0; t += 2.0)
        drops += gnss::own_pin_drop_due(s, mature, o.sim, 0.5, t, 120.0);
    BOOST_CHECK_EQUAL(drops, 2); // at 120 s, and again at 242 s while the pin still mismatches
    // after the drop the caller latches the mature model itself: never dropped again
    gnss::OwnPinState s2;
    const auto o2 = ref_offset(m.data(), m.data(), 0, 16);
    for (double t = 0.0; t <= 600.0; t += 2.0)
        BOOST_CHECK(!gnss::own_pin_drop_due(s2, mature, o2.sim, 0.5, t, 120.0));
    // an immature model (the broker still wrong) never drops a pin
    gnss::OwnPinState s3;
    for (double t = 0.0; t <= 600.0; t += 2.0)
        BOOST_CHECK(!gnss::own_pin_drop_due(s3, false, o.sim, 0.5, t, 120.0));
}
