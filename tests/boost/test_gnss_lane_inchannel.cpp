// lane_inchannel and lane_protect's arithmetic (gnssN2ProjectMath.hpp xhand_*, protect_*;
// gnssFleetLane.hpp source_direction) against the offline reference on real lane-dump channels
// (testdata/lane_inchannel/README.md), and their edge cases. Header-only.
#define BOOST_TEST_MODULE "test_gnss_lane_inchannel"
#include "gnssFleetLane.hpp"     // for FleetLane, source_direction
#include "gnssN2ProjectMath.hpp" // for XhandBlocks, xhand_z, xhand_update, protect_dirs
#include "gnssProjSubspace.hpp"  // for ProjBasis

#include <boost/test/included/unit_test.hpp>
#include <cmath>   // for sqrt
#include <complex> // for complex, conj, norm, abs
#include <cstdint> // for int32_t
#include <fstream> // for ifstream
#include <random>  // for mt19937, normal_distribution
#include <string>  // for string
#include <vector>  // for vector

using cd = std::complex<double>;

namespace {

struct Channel {
    int32_t fid = 0, K = 0, n_upd = 0;
    std::vector<cd> V;         // the raw block, n x n
    std::vector<double> d;     // the noise model: autos
    std::vector<cd> s;         // ... and pair products
    std::vector<int32_t> xfer; // [K]
    std::vector<cd> lanes;     // [K][n], as the node tested them
    std::vector<cd> w;         // Tau A's steering vector [n]
    std::vector<double> z;     // [K], -1 where xfer != 1
    std::vector<int32_t> upd;  // [K]
    std::vector<cd> v1;        // the updated lanes, [n_upd][n]
    std::vector<cd> x2;        // a probe vector [n]
    std::vector<cd> probes;    // (I - Q Q^H) x for Q unprotected, protected and x = w, x2: [4][n]
    // version 2: the successive step (lane_inchannel_successive)
    int32_t n_upd_s = 0;
    std::vector<int32_t> upd_s; // [K]
    std::vector<cd> v1s;        // [n_upd_s][n]
    std::vector<cd> probes_s;   // as probes, for its projector
    // version 3: whole-vector deflation, modes (native full, step halves), (step full), (both)
    struct Full {
        int32_t n_upd = 0;
        std::vector<int32_t> upd;
        std::vector<cd> v1, probes;
    };
    std::vector<Full> full;
};

struct Fixture {
    int32_t n = 0, n_e = 0, n_pairs = 0, version = 0;
    double ns = 0, z_min = 0, anchor = 0, t = 0, sign = 0, los[3] = {0, 0, 0};
    std::vector<int32_t> isx, e2a, pairs;
    std::vector<double> pos;
    std::vector<Channel> ch;
};

template<typename T>
std::vector<T> take(std::ifstream& f, size_t len) {
    std::vector<T> v(len);
    f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)(len * sizeof(T)));
    BOOST_REQUIRE_EQUAL((size_t)f.gcount(), len * sizeof(T));
    return v;
}

std::vector<cd> widen(const std::vector<std::complex<float>>& v) {
    return std::vector<cd>(v.begin(), v.end());
}

const Fixture& fixture() {
    static Fixture F;
    if (F.n > 0)
        return F;
    std::ifstream f(std::string(TEST_DATA_DIR) + "/lane_inchannel/lane_inchannel_cx43_1203.bin",
                    std::ios::binary);
    BOOST_REQUIRE_MESSAGE(f.good(), "missing fixture lane_inchannel_cx43_1203.bin");
    const std::vector<char> magic = take<char>(f, 8);
    BOOST_REQUIRE(std::string(magic.begin(), magic.end()) == "LANEINCH");
    const std::vector<int32_t> h = take<int32_t>(f, 6);
    BOOST_REQUIRE(h[0] >= 1 && h[0] <= 3);
    F.version = h[0];
    F.n_e = h[2];
    F.n_pairs = h[3];
    const int n_ch = h[4];
    const std::vector<double> g = take<double>(f, 8);
    F.ns = g[0];
    F.z_min = g[1];
    F.anchor = g[2];
    F.t = g[3];
    F.sign = g[4];
    for (int i = 0; i < 3; ++i)
        F.los[i] = g[5 + i];
    const int n = h[1];
    F.isx = take<int32_t>(f, n);
    F.e2a = take<int32_t>(f, F.n_e);
    F.pos = take<double>(f, 3 * (size_t)F.n_e);
    F.pairs = take<int32_t>(f, 2 * (size_t)F.n_pairs);
    for (int c = 0; c < n_ch; ++c) {
        Channel C;
        const std::vector<int32_t> ch = take<int32_t>(f, 4);
        C.fid = ch[0];
        C.K = ch[1];
        C.n_upd = ch[2];
        const std::vector<cd> tri = widen(take<std::complex<float>>(f, (size_t)n * (n + 1) / 2));
        C.V.resize((size_t)n * n);
        size_t k = 0;
        for (int i = 0; i < n; ++i)
            for (int j = i; j < n; ++j, ++k) {
                C.V[(size_t)i * n + j] = tri[k];
                C.V[(size_t)j * n + i] = std::conj(tri[k]);
            }
        C.d = take<double>(f, n);
        C.s = take<cd>(f, F.n_pairs);
        C.xfer = take<int32_t>(f, C.K);
        C.lanes = widen(take<std::complex<float>>(f, (size_t)C.K * n));
        C.w = take<cd>(f, n);
        C.z = take<double>(f, C.K);
        C.upd = take<int32_t>(f, C.K);
        C.v1 = widen(take<std::complex<float>>(f, (size_t)C.n_upd * n));
        C.x2 = take<cd>(f, n);
        C.probes = take<cd>(f, 4 * (size_t)n);
        if (F.version >= 2) {
            C.n_upd_s = take<int32_t>(f, 1)[0];
            C.upd_s = take<int32_t>(f, C.K);
            C.v1s = widen(take<std::complex<float>>(f, (size_t)C.n_upd_s * n));
            C.probes_s = take<cd>(f, 4 * (size_t)n);
        }
        if (F.version >= 3)
            for (int mode = 0; mode < 3; ++mode) {
                Channel::Full R;
                R.n_upd = take<int32_t>(f, 1)[0];
                R.upd = take<int32_t>(f, C.K);
                R.v1 = widen(take<std::complex<float>>(f, (size_t)R.n_upd * n));
                R.probes = take<cd>(f, 4 * (size_t)n);
                C.full.push_back(std::move(R));
            }
        F.ch.push_back(std::move(C));
    }
    F.n = n;
    return F;
}

double max_abs(const cd* x, int n) {
    double m = 0.0;
    for (int i = 0; i < n; ++i)
        m = std::max(m, std::abs(x[i]));
    return m;
}

// The lanes orthonormalised in order, as the stage rebuilds its basis.
gnss::ProjBasis basis_of(int n, int K, const std::vector<cd>& V) {
    gnss::ProjBasis q;
    std::vector<double> W;
    q.init(n, K);
    q.k = gnss_n2proj::orth_rows(n, K, V.data(), gnss_n2proj::XHAND_ORTH_MIN, q.q.data(), W);
    return q;
}

// max |(I - Q Q^H) x - p| / max |x|
double probe_err(const gnss::ProjBasis& q, const cd* x, const cd* p) {
    std::vector<cd> y(x, x + q.n);
    q.project(y.data());
    double e = 0.0;
    for (int i = 0; i < q.n; ++i)
        e = std::max(e, std::abs(y[(size_t)i] - p[i]));
    return e / max_abs(x, q.n);
}

} // namespace

// Real channels: z, the gate, every updated lane, and the projector with and without Tau A
// protected, against taua_gate.py / xpol_test.py's xlanes / taua_gate.protect / refine_test.orth.
BOOST_AUTO_TEST_CASE(real_channels_match_offline) {
    const Fixture& F = fixture();
    const int n = F.n;
    BOOST_REQUIRE_EQUAL(F.ch.size(), 3u);
    gnss_n2proj::XhandBlocks B;
    B.ns = F.ns;
    for (int a = 0; a < n; ++a)
        (F.isx[a] ? B.xi : B.yi).push_back(a);
    std::vector<cd> rs, ar;
    gnss_n2proj::XhandLane L;
    double ez = 0.0, ev = 0.0, ep = 0.0;
    int n_upd = 0;
    for (const Channel& C : F.ch) {
        gnss_n2proj::xhand_blocks(n, C.V.data(), C.d.data(), F.n_pairs, F.pairs.data(), C.s.data(),
                                  B);
        std::vector<cd> V0(C.lanes);
        for (int j = 0; j < C.K; ++j) {
            cd* v = &V0[(size_t)j * n];
            double e = 0.0;
            for (int i = 0; i < n; ++i)
                e += std::norm(v[i]);
            for (int i = 0; i < n; ++i)
                v[i] /= std::sqrt(e);
        }
        std::vector<cd> V1(V0);
        int iu = 0;
        for (int j = 0; j < C.K; ++j) {
            if (C.xfer[j] != 1) {
                BOOST_CHECK_LT(C.z[j], 0.0);
                continue;
            }
            const double z = gnss_n2proj::xhand_z(B, &V0[(size_t)j * n], L);
            ez = std::max(ez, std::abs(z - C.z[j]) / C.z[j]);
            const bool up =
                z > F.z_min && gnss_n2proj::xhand_update(B, F.anchor * B.mu, L, &V1[(size_t)j * n]);
            BOOST_REQUIRE_EQUAL((int)up, C.upd[j]);
            if (!up)
                continue;
            // The eigenvector's phase is arbitrary; align before comparing.
            const cd* a = &V1[(size_t)j * n];
            const cd* b = &C.v1[(size_t)iu++ * n];
            cd c(0.0, 0.0);
            for (int i = 0; i < n; ++i)
                c += std::conj(b[i]) * a[i];
            c /= std::abs(c);
            double e = 0.0;
            for (int i = 0; i < n; ++i)
                e = std::max(e, std::abs(a[i] - c * b[i]));
            ev = std::max(ev, e / max_abs(b, n));
        }
        BOOST_REQUIRE_EQUAL(iu, C.n_upd);
        n_upd += iu;
        // The node's basis of the carried lanes, and the protection against it
        const gnss::ProjBasis q0 = basis_of(n, C.K, V0);
        const int m =
            gnss_n2proj::protect_dirs(n, q0.k, q0.q.data(), 1, C.w.data(), B.xi, B.yi, ar);
        BOOST_CHECK_EQUAL(m, 2);
        std::vector<cd> Vp(V1);
        for (int j = 0; j < C.K; ++j)
            if (C.upd[j])
                gnss_n2proj::protect_lane(n, m, ar.data(), &Vp[(size_t)j * n]);
        const gnss::ProjBasis q1 = basis_of(n, C.K, V1), qp = basis_of(n, C.K, Vp);
        BOOST_CHECK_EQUAL(q1.k, C.K);
        BOOST_CHECK_EQUAL(qp.k, C.K);
        ep = std::max(ep, probe_err(q1, C.w.data(), &C.probes[0]));
        ep = std::max(ep, probe_err(q1, C.x2.data(), &C.probes[(size_t)n]));
        ep = std::max(ep, probe_err(qp, C.w.data(), &C.probes[2 * (size_t)n]));
        ep = std::max(ep, probe_err(qp, C.x2.data(), &C.probes[3 * (size_t)n]));
    }
    BOOST_TEST_MESSAGE("lanes updated " << n_upd << "; max relative error: z " << ez
                                        << ", updated lanes " << ev << ", projector " << ep);
    BOOST_CHECK_GT(n_upd, 0);
    BOOST_CHECK_LT(ez, 1e-9);
    BOOST_CHECK_LT(ev, 1e-6);
    BOOST_CHECK_LT(ep, 1e-6);
}

// Real channels, the successive step (lane_inchannel_successive): z, the lanes measured and their
// projector with and without Tau A protected, against make_fixture.py's successive() (projector
// matrices and xpol_test.xlanes on P Rs P: an independent implementation).
BOOST_AUTO_TEST_CASE(real_channels_successive_match_offline) {
    const Fixture& F = fixture();
    BOOST_REQUIRE_GE(F.version, 2);
    const int n = F.n;
    gnss_n2proj::XhandBlocks B;
    B.ns = F.ns;
    for (int a = 0; a < n; ++a)
        (F.isx[a] ? B.xi : B.yi).push_back(a);
    std::vector<cd> ar;
    gnss_n2proj::XhandLane L;
    gnss_n2proj::XhandSucc S;
    double ez = 0.0, ev = 0.0, ep = 0.0;
    int n_upd = 0;
    for (const Channel& C : F.ch) {
        gnss_n2proj::xhand_blocks(n, C.V.data(), C.d.data(), F.n_pairs, F.pairs.data(), C.s.data(),
                                  B);
        std::vector<cd> V0(C.lanes);
        for (int j = 0; j < C.K; ++j) {
            cd* v = &V0[(size_t)j * n];
            double e = 0.0;
            for (int i = 0; i < n; ++i)
                e += std::norm(v[i]);
            for (int i = 0; i < n; ++i)
                v[i] /= std::sqrt(e);
        }
        std::vector<cd> V1(V0);
        std::vector<char> up((size_t)C.K, 0);
        const int nu = gnss_n2proj::xhand_successive(B, F.anchor * B.mu, F.z_min, n, C.K,
                                                     C.xfer.data(), V1.data(), up.data(), L, S);
        BOOST_REQUIRE_EQUAL(nu, C.n_upd_s);
        int iu = 0;
        for (int j = 0; j < C.K; ++j) {
            if (C.xfer[j] == 1)
                ez = std::max(ez, std::abs(S.z[(size_t)j] - C.z[j]) / C.z[j]);
            else
                BOOST_CHECK_LT(S.z[(size_t)j], 0.0);
            BOOST_REQUIRE_EQUAL((int)up[(size_t)j], C.upd_s[j]);
            if (!up[(size_t)j])
                continue;
            const cd* a = &V1[(size_t)j * n];
            const cd* b = &C.v1s[(size_t)iu++ * n];
            cd c(0.0, 0.0);
            for (int i = 0; i < n; ++i)
                c += std::conj(b[i]) * a[i];
            c /= std::abs(c);
            double e = 0.0;
            for (int i = 0; i < n; ++i)
                e = std::max(e, std::abs(a[i] - c * b[i]));
            ev = std::max(ev, e / max_abs(b, n));
        }
        n_upd += iu;
        const gnss::ProjBasis q0 = basis_of(n, C.K, V0);
        const int m =
            gnss_n2proj::protect_dirs(n, q0.k, q0.q.data(), 1, C.w.data(), B.xi, B.yi, ar);
        std::vector<cd> Vp(V1);
        for (int j = 0; j < C.K; ++j)
            if (up[(size_t)j])
                gnss_n2proj::protect_lane(n, m, ar.data(), &Vp[(size_t)j * n]);
        const gnss::ProjBasis q1 = basis_of(n, C.K, V1), qp = basis_of(n, C.K, Vp);
        BOOST_CHECK_EQUAL(q1.k, C.K);
        BOOST_CHECK_EQUAL(qp.k, C.K);
        ep = std::max(ep, probe_err(q1, C.w.data(), &C.probes_s[0]));
        ep = std::max(ep, probe_err(q1, C.x2.data(), &C.probes_s[(size_t)n]));
        ep = std::max(ep, probe_err(qp, C.w.data(), &C.probes_s[2 * (size_t)n]));
        ep = std::max(ep, probe_err(qp, C.x2.data(), &C.probes_s[3 * (size_t)n]));
    }
    BOOST_TEST_MESSAGE("successive: lanes measured " << n_upd << "; max relative error: z " << ez
                                                     << ", lanes " << ev << ", projector " << ep);
    BOOST_CHECK_GT(n_upd, 0);
    BOOST_CHECK_LT(ez, 1e-9);
    BOOST_CHECK_LT(ev, 1e-6);
    BOOST_CHECK_LT(ep, 1e-6);
}

// Real channels, the whole-vector deflation variants (lane_inchannel_native_deflate,
// lane_inchannel_full_deflate and both), against make_fixture.py's successive_full() (projector
// matrices and xpol_test.xlanes on P Rs P^H).
BOOST_AUTO_TEST_CASE(real_channels_full_deflate_match_offline) {
    const Fixture& F = fixture();
    BOOST_REQUIRE_GE(F.version, 3);
    const int n = F.n;
    gnss_n2proj::XhandBlocks B;
    B.ns = F.ns;
    for (int a = 0; a < n; ++a)
        (F.isx[a] ? B.xi : B.yi).push_back(a);
    std::vector<cd> ar;
    gnss_n2proj::XhandLane L;
    gnss_n2proj::XhandSuccFull S;
    const bool modes[3][2] = {{true, false}, {false, true}, {true, true}};
    for (int mode = 0; mode < 3; ++mode) {
        double ez = 0.0, ev = 0.0, ep = 0.0;
        int n_upd = 0;
        for (const Channel& C : F.ch) {
            const Channel::Full& R = C.full[(size_t)mode];
            gnss_n2proj::xhand_blocks(n, C.V.data(), C.d.data(), F.n_pairs, F.pairs.data(),
                                      C.s.data(), B);
            std::vector<cd> V0(C.lanes);
            for (int j = 0; j < C.K; ++j) {
                cd* v = &V0[(size_t)j * n];
                double e = 0.0;
                for (int i = 0; i < n; ++i)
                    e += std::norm(v[i]);
                for (int i = 0; i < n; ++i)
                    v[i] /= std::sqrt(e);
            }
            std::vector<cd> V1(V0);
            std::vector<char> up((size_t)C.K, 0);
            const int nu = gnss_n2proj::xhand_successive_full(B, F.anchor * B.mu, F.z_min, n, C.K,
                                                              C.xfer.data(), V1.data(), up.data(),
                                                              L, S, modes[mode][0], modes[mode][1]);
            BOOST_REQUIRE_EQUAL(nu, R.n_upd);
            int iu = 0;
            for (int j = 0; j < C.K; ++j) {
                if (C.xfer[j] == 1)
                    ez = std::max(ez, std::abs(S.z[(size_t)j] - C.z[j]) / C.z[j]);
                BOOST_REQUIRE_EQUAL((int)up[(size_t)j], R.upd[j]);
                if (!up[(size_t)j])
                    continue;
                const cd* a = &V1[(size_t)j * n];
                const cd* b = &R.v1[(size_t)iu++ * n];
                cd c(0.0, 0.0);
                for (int i = 0; i < n; ++i)
                    c += std::conj(b[i]) * a[i];
                c /= std::abs(c);
                double e = 0.0;
                for (int i = 0; i < n; ++i)
                    e = std::max(e, std::abs(a[i] - c * b[i]));
                ev = std::max(ev, e / max_abs(b, n));
            }
            n_upd += iu;
            const gnss::ProjBasis q0 = basis_of(n, C.K, V0);
            const int m =
                gnss_n2proj::protect_dirs(n, q0.k, q0.q.data(), 1, C.w.data(), B.xi, B.yi, ar);
            std::vector<cd> Vp(V1);
            for (int j = 0; j < C.K; ++j)
                if (up[(size_t)j])
                    gnss_n2proj::protect_lane(n, m, ar.data(), &Vp[(size_t)j * n]);
            const gnss::ProjBasis q1 = basis_of(n, C.K, V1), qp = basis_of(n, C.K, Vp);
            ep = std::max(ep, probe_err(q1, C.w.data(), &R.probes[0]));
            ep = std::max(ep, probe_err(q1, C.x2.data(), &R.probes[(size_t)n]));
            ep = std::max(ep, probe_err(qp, C.w.data(), &R.probes[2 * (size_t)n]));
            ep = std::max(ep, probe_err(qp, C.x2.data(), &R.probes[3 * (size_t)n]));
        }
        BOOST_TEST_MESSAGE("mode native_full " << modes[mode][0] << " step_full " << modes[mode][1]
                                               << ": lanes " << n_upd << "; max relative error: z "
                                               << ez << ", lanes " << ev << ", projector " << ep);
        BOOST_CHECK_GT(n_upd, 0);
        BOOST_CHECK_LT(ez, 1e-9);
        BOOST_CHECK_LT(ev, 1e-6);
        BOOST_CHECK_LT(ep, 1e-6);
    }
}

// A near pass: a faint satellite A whose pointer overlaps a bright neighbour B. Measured from its
// own pointer alone, A's lane is drawn to B and the projector leaves much of A; measured after B,
// in the complement of B's halves, it stays on A and the projector removes both.
BOOST_AUTO_TEST_CASE(successive_keeps_a_faint_lane_on_its_satellite) {
    const int h = 12, n = 2 * h;
    std::mt19937 rng(1204);
    std::normal_distribution<double> g(0.0, 1.0);
    auto unit = [&](std::vector<cd>& x) {
        double e = 0.0;
        for (const cd& y : x)
            e += std::norm(y);
        for (cd& y : x)
            y /= std::sqrt(e);
    };
    // circularly polarised: the Y half is the X half turned by 90 degrees (and a per-input phase)
    auto satellite = [&](const std::vector<cd>& base, double mix) {
        std::vector<cd> s((size_t)n);
        for (int a = 0; a < h; ++a) {
            const cd x = base[(size_t)a] + mix * cd(g(rng), g(rng));
            s[(size_t)a] = x;
            s[(size_t)(h + a)] = cd(0.0, 1.0) * x;
        }
        unit(s);
        return s;
    };
    std::vector<cd> base((size_t)h);
    for (cd& x : base)
        x = cd(g(rng), g(rng));
    const std::vector<cd> sb = satellite(base, 0.0); // bright B
    const std::vector<cd> sa = satellite(base, 0.9); // faint A, near B (overlap^2 ~ 0.5)
    const double lam_a = 1.0, lam_b = 100.0;
    // the block: both satellites, unit receiver noise on the autos (the model takes it off)
    std::vector<cd> V((size_t)n * n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            V[(size_t)i * n + j] = lam_a * sa[(size_t)i] * std::conj(sa[(size_t)j])
                                   + lam_b * sb[(size_t)i] * std::conj(sb[(size_t)j])
                                   + (i == j ? cd(1.0, 0.0) : cd(0.0, 0.0));
    const std::vector<double> d((size_t)n, 1.0);
    gnss_n2proj::XhandBlocks B;
    for (int a = 0; a < n; ++a)
        (a < h ? B.xi : B.yi).push_back(a);
    B.ns = 1e8; // a deep integration: both lanes detected
    gnss_n2proj::xhand_blocks(n, V.data(), d.data(), 0, nullptr, nullptr, B);
    // carried pointers: each satellite plus a 10 % error
    std::vector<cd> P0((size_t)2 * n);
    for (int k = 0; k < 2; ++k) {
        const std::vector<cd>& s = k == 0 ? sa : sb;
        std::vector<cd> v((size_t)n);
        for (int i = 0; i < n; ++i)
            v[(size_t)i] = s[(size_t)i] + 0.06 * cd(g(rng), g(rng));
        unit(v);
        std::copy(v.begin(), v.end(), P0.begin() + (size_t)k * n);
    }
    const std::vector<int32_t> xfer = {1, 1};
    auto left = [&](const std::vector<cd>& lanes, const std::vector<cd>& s) {
        const gnss::ProjBasis q = basis_of(n, 2, lanes);
        std::vector<cd> y(s);
        q.project(y.data());
        double e = 0.0;
        for (const cd& x : y)
            e += std::norm(x);
        return e;
    };
    // each from its own pointer
    gnss_n2proj::XhandLane L;
    std::vector<cd> Vi(P0);
    for (int k = 0; k < 2; ++k) {
        gnss_n2proj::xhand_z(B, &Vi[(size_t)k * n], L);
        BOOST_REQUIRE(gnss_n2proj::xhand_update(B, 0.0, L, &Vi[(size_t)k * n]));
    }
    // successive
    gnss_n2proj::XhandSucc S;
    std::vector<cd> Vs(P0);
    std::vector<char> up(2, 0);
    BOOST_REQUIRE_EQUAL(
        gnss_n2proj::xhand_successive(B, 0.0, 8.0, n, 2, xfer.data(), Vs.data(), up.data(), L, S),
        2);
    BOOST_CHECK_GT(S.z[1], S.z[0]); // B is measured first
    const double ia = left(Vi, sa), sa_left = left(Vs, sa);
    BOOST_TEST_MESSAGE("A left by the projector: each from its own pointer "
                       << ia << ", successive " << sa_left << "; B: " << left(Vi, sb) << ", "
                       << left(Vs, sb));
    BOOST_CHECK_GT(ia, 1e-3);      // drawn to B: ~1 % of A stays (0.0114 when written)
    BOOST_CHECK_LT(sa_left, 1e-5); // both satellites removed (~1e-7)
    BOOST_CHECK_LT(left(Vs, sb), 1e-5);
}

// The protected source's steering vector, built as the stage builds it (geometry, lane_conj),
// against the one the fixture's reference used.
BOOST_AUTO_TEST_CASE(source_direction_matches_reference) {
    const Fixture& F = fixture();
    const gnss::ElemSteer geo(F.pos, std::vector<double>(), 0, F.sign, 0.0);
    gnss::FleetLane S;
    S.t_utc = F.t;
    for (int i = 0; i < 3; ++i)
        S.los[i] = F.los[i];
    std::vector<gnss::ElemSteer::cf> sh;
    std::vector<cd> raw((size_t)F.n_e);
    double e = 0.0;
    for (const Channel& C : F.ch) {
        BOOST_REQUIRE(gnss::source_direction(S, geo, C.fid * 195312.5, F.t, sh, raw.data()));
        std::vector<cd> v((size_t)F.n, cd(0.0, 0.0));
        for (int el = 0; el < F.n_e; ++el)
            if (F.e2a[el] >= 0)
                v[(size_t)F.e2a[el]] = std::conj(raw[(size_t)el]);
        for (int a = 0; a < F.n; ++a)
            e = std::max(e, std::abs(v[(size_t)a] - C.w[(size_t)a]));
    }
    BOOST_TEST_MESSAGE("steering vector max error " << e);
    BOOST_CHECK_LT(e, 1e-6);
}

// A modelled emitter's lane: the protected source's direction through the instrumental phasors,
// times the learned response where given; a response of the wrong length is refused.
BOOST_AUTO_TEST_CASE(model_direction_is_the_source_times_its_response) {
    const Fixture& F = fixture();
    const gnss::ElemSteer geo(F.pos, std::vector<double>(), 0, F.sign, 0.0);
    gnss::FleetLane S;
    S.t_utc = F.t;
    for (int i = 0; i < 3; ++i)
        S.los[i] = F.los[i];
    std::mt19937 rng(5);
    std::uniform_real_distribution<double> ph(-M_PI, M_PI);
    std::vector<cd> u((size_t)F.n_e), g((size_t)F.n_e);
    for (int el = 0; el < F.n_e; ++el) {
        u[(size_t)el] = std::polar(1.0, ph(rng));
        g[(size_t)el] = std::polar(0.5 + 0.5 * (el % 3), ph(rng));
    }
    std::vector<gnss::ElemSteer::cf> sh;
    std::vector<cd> raw((size_t)F.n_e), m((size_t)F.n_e);
    const double f_hz = F.ch[0].fid * 195312.5;
    BOOST_REQUIRE(gnss::source_direction(S, geo, f_hz, F.t, sh, raw.data()));
    double e = 0.0;
    BOOST_REQUIRE(gnss::model_direction(S, geo, f_hz, F.t, true, u.data(), sh, m.data()));
    for (int el = 0; el < F.n_e; ++el)
        e = std::max(e, std::abs(m[(size_t)el] - std::conj(raw[(size_t)el]) * u[(size_t)el]));
    S.q = g;
    BOOST_REQUIRE(gnss::model_direction(S, geo, f_hz, F.t, false, u.data(), sh, m.data()));
    for (int el = 0; el < F.n_e; ++el)
        e = std::max(e, std::abs(m[(size_t)el] - raw[(size_t)el] * u[(size_t)el] * g[(size_t)el]));
    BOOST_TEST_MESSAGE("model lane max error " << e);
    BOOST_CHECK_LT(e, 1e-12);
    S.q.pop_back();
    const std::vector<cd> before = m;
    BOOST_CHECK(!gnss::model_direction(S, geo, f_hz, F.t, false, u.data(), sh, m.data()));
    BOOST_CHECK(m == before);
}

BOOST_AUTO_TEST_CASE(top_eig2_is_the_top_eigenvector) {
    std::mt19937 rng(11);
    std::normal_distribution<double> g(0.0, 1.0);
    for (int t = 0; t < 200; ++t) {
        double a = g(rng), c = g(rng);
        cd b(g(rng), g(rng));
        if (t == 0)
            b = 0.0; // diagonal, a vs c either way
        if (t == 1)
            c = a, b = 0.0; // degenerate: any unit vector
        cd u0, u1;
        gnss_n2proj::top_eig2(a, b, c, u0, u1);
        const double lam = 0.5 * (a + c) + std::sqrt(0.25 * (a - c) * (a - c) + std::norm(b));
        BOOST_CHECK_CLOSE(std::norm(u0) + std::norm(u1), 1.0, 1e-10);
        BOOST_CHECK_SMALL(std::abs((a - lam) * u0 + b * u1), 1e-12 * (1.0 + std::abs(lam)));
        BOOST_CHECK_SMALL(std::abs(std::conj(b) * u0 + (c - lam) * u1),
                          1e-12 * (1.0 + std::abs(lam)));
    }
}

// A lane with nothing on X and no anchor has no Y half to measure: the update is skipped.
BOOST_AUTO_TEST_CASE(update_skips_a_vanishing_half) {
    const int n = 4;
    std::vector<cd> V((size_t)n * n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            V[(size_t)i * n + j] = i == j ? cd(4.0, 0.0) : cd(0.3 * (i + j), 0.1 * (i - j));
    const std::vector<double> d(n, 1.0);
    gnss_n2proj::XhandBlocks B;
    B.xi = {0, 1};
    B.yi = {2, 3};
    B.ns = 8192;
    std::vector<cd> rs;
    gnss_n2proj::xhand_blocks(n, V.data(), d.data(), 0, nullptr, nullptr, B);
    gnss_n2proj::XhandLane L;
    const std::vector<cd> v = {0.0, 0.0, cd(0.6, 0.1), cd(-0.2, 0.7)};
    std::vector<cd> out(n, cd(9.0, 9.0));
    gnss_n2proj::xhand_z(B, v.data(), L);
    BOOST_CHECK(!gnss_n2proj::xhand_update(B, 0.0, L, out.data()));
    for (const cd& x : out)
        BOOST_CHECK(x == cd(9.0, 9.0));
    gnss_n2proj::xhand_z(B, v.data(), L);
    BOOST_CHECK(gnss_n2proj::xhand_update(B, 1.0, L, out.data()));
}

// The running mean of the blocks: weights a on the newest, the samples behind it ns over the sum
// of the squared weights, settling at ns (2 - a) / a; z on a steady block grows by its square root.
BOOST_AUTO_TEST_CASE(blocks_mean_weights_and_samples) {
    const int n = 4;
    std::vector<cd> V1((size_t)n * n), V2((size_t)n * n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            V1[(size_t)i * n + j] = i == j ? cd(4.0, 0.0) : cd(0.3 * (i + j), 0.1 * (i - j));
            V2[(size_t)i * n + j] = i == j ? cd(5.0, 0.0) : cd(-0.2 * (i + j), 0.4 * (i - j));
        }
    const std::vector<double> d(n, 1.0);
    gnss_n2proj::XhandBlocks B1, B2, B, M;
    for (gnss_n2proj::XhandBlocks* b : {&B1, &B2, &B}) {
        b->xi = {0, 1};
        b->yi = {2, 3};
        b->ns = 8192;
    }
    gnss_n2proj::xhand_blocks(n, V1.data(), d.data(), 0, nullptr, nullptr, B1);
    gnss_n2proj::xhand_blocks(n, V2.data(), d.data(), 0, nullptr, nullptr, B2);
    // The first integration starts the mean: B unchanged.
    gnss_n2proj::xhand_blocks(n, V1.data(), d.data(), 0, nullptr, nullptr, B);
    gnss_n2proj::xhand_blocks_mean(B, M, 0.25);
    BOOST_CHECK_CLOSE(M.ns, 1.0, 1e-12);
    BOOST_CHECK_CLOSE(B.ns, 8192.0, 1e-12);
    BOOST_CHECK_CLOSE(B.mu, B1.mu, 1e-12);
    for (size_t e = 0; e < B.xyr.size(); ++e)
        BOOST_CHECK_EQUAL(B.xyr[e], B1.xyr[e]);
    // The second: 0.75 of the first, 0.25 of the second.
    B.ns = 8192;
    gnss_n2proj::xhand_blocks(n, V2.data(), d.data(), 0, nullptr, nullptr, B);
    gnss_n2proj::xhand_blocks_mean(B, M, 0.25);
    BOOST_CHECK_CLOSE(M.ns, 0.625, 1e-12);
    BOOST_CHECK_CLOSE(B.ns, 8192.0 / 0.625, 1e-12);
    for (size_t e = 0; e < B.xyr.size(); ++e) {
        BOOST_CHECK_CLOSE(B.xyr[e], 0.75 * B1.xyr[e] + 0.25 * B2.xyr[e], 1e-10);
        BOOST_CHECK_CLOSE(B.yxi[e], 0.75 * B1.yxi[e] + 0.25 * B2.yxi[e], 1e-10);
    }
    for (size_t e = 0; e < B.xxr.size(); ++e)
        BOOST_CHECK_CLOSE(B.xxr[e], 0.75 * B1.xxr[e] + 0.25 * B2.xxr[e], 1e-10);
    // A steady block: the mean is that block, z grows by sqrt((2 - a) / a).
    const double a = 0.1;
    gnss_n2proj::XhandBlocks M2;
    for (int r = 0; r < 2000; ++r) {
        B.ns = 8192;
        gnss_n2proj::xhand_blocks(n, V1.data(), d.data(), 0, nullptr, nullptr, B);
        gnss_n2proj::xhand_blocks_mean(B, M2, a);
    }
    BOOST_CHECK_CLOSE(B.ns, 8192.0 * (2.0 - a) / a, 1e-9);
    BOOST_CHECK_CLOSE(B.mu, B1.mu * std::sqrt(a / (2.0 - a)), 1e-9);
    gnss_n2proj::XhandLane L;
    const std::vector<cd> v = {cd(0.5, 0.1), cd(0.3, -0.2), cd(0.6, 0.1), cd(-0.2, 0.7)};
    const double z1 = gnss_n2proj::xhand_z(B1, v.data(), L);
    BOOST_CHECK_CLOSE(gnss_n2proj::xhand_z(B, v.data(), L), z1 * std::sqrt((2.0 - a) / a), 1e-9);
    // A block of another size starts the mean again.
    gnss_n2proj::XhandBlocks C;
    C.xi = {0};
    C.yi = {2, 3};
    C.ns = 8192;
    gnss_n2proj::xhand_blocks(n, V2.data(), d.data(), 0, nullptr, nullptr, C);
    const std::vector<double> c_xy = C.xyr;
    gnss_n2proj::xhand_blocks_mean(C, M2, a);
    BOOST_CHECK_CLOSE(M2.ns, 1.0, 1e-12);
    for (size_t e = 0; e < C.xyr.size(); ++e)
        BOOST_CHECK_EQUAL(C.xyr[e], c_xy[e]);
}

// The protected directions lie outside the carried span, and a basis rebuilt from protected
// lanes leaves them untouched; a half the carried span already holds is dropped.
BOOST_AUTO_TEST_CASE(protect_leaves_the_source_untouched) {
    const int n = 16, k0 = 3;
    std::mt19937 rng(5);
    std::normal_distribution<double> g(0.0, 1.0);
    std::vector<int> xi, yi;
    for (int a = 0; a < n; ++a)
        (a < n / 2 ? xi : yi).push_back(a);
    std::vector<cd> V((size_t)(k0 + 2) * n), w(n);
    for (cd& x : V)
        x = cd(g(rng), g(rng));
    for (cd& x : w)
        x = std::polar(1.0, g(rng));
    const gnss::ProjBasis q0 = basis_of(n, k0, V);
    std::vector<cd> ar;
    const int m = gnss_n2proj::protect_dirs(n, q0.k, q0.q.data(), 1, w.data(), xi, yi, ar);
    BOOST_REQUIRE_EQUAL(m, 2);
    for (int h = 0; h < m; ++h) {
        const cd* r = &ar[(size_t)h * n];
        for (int j = 0; j < k0; ++j) {
            cd s(0.0, 0.0);
            for (int i = 0; i < n; ++i)
                s += std::conj(q0.q[(size_t)j * n + i]) * r[i];
            BOOST_CHECK_SMALL(std::abs(s), 1e-12);
        }
    }
    // Two more lanes, as if updated, projected off the source: the rebuilt basis leaves it alone.
    for (int j = k0; j < k0 + 2; ++j)
        gnss_n2proj::protect_lane(n, m, ar.data(), &V[(size_t)j * n]);
    const gnss::ProjBasis q = basis_of(n, k0 + 2, V);
    BOOST_CHECK_EQUAL(q.k, k0 + 2);
    for (int h = 0; h < m; ++h)
        BOOST_CHECK_SMALL(probe_err(q, &ar[(size_t)h * n], &ar[(size_t)h * n]), 1e-12);
    // A source whose X half lies in the carried span keeps only its Y half.
    std::vector<cd> w2(n, cd(0.0, 0.0));
    for (int a : xi)
        w2[a] = q0.q[a];
    for (int a : yi)
        w2[a] = w[a];
    gnss::ProjBasis q0x;
    q0x.init(n, 1);
    q0x.add(w2.data(), 0.0);
    for (int a : yi)
        q0x.q[a] = 0.0;
    double e = 0.0;
    for (int a : xi)
        e += std::norm(q0x.q[a]);
    for (int a : xi)
        q0x.q[a] /= std::sqrt(e);
    BOOST_CHECK_EQUAL(gnss_n2proj::protect_dirs(n, 1, q0x.q.data(), 1, w2.data(), xi, yi, ar), 1);
}

namespace {

// A satellite seen on n = 2h stations: X half random, the Y half the X half turned by 90 degrees.
std::vector<cd> model_satellite(int h, std::mt19937& rng) {
    std::normal_distribution<double> g(0.0, 1.0);
    std::vector<cd> s((size_t)2 * h);
    double e = 0.0;
    for (int a = 0; a < h; ++a) {
        s[(size_t)a] = cd(g(rng), g(rng));
        s[(size_t)(h + a)] = cd(0.0, 1.0) * s[(size_t)a];
        e += 2.0 * std::norm(s[(size_t)a]);
    }
    for (cd& x : s)
        x /= std::sqrt(e);
    return s;
}

// A pointer near @p s: overlap^2 ~ 1 / (1 + mix^2)
std::vector<cd> model_near(const std::vector<cd>& s, double mix, std::mt19937& rng) {
    std::normal_distribution<double> g(0.0, 1.0);
    const int h = (int)s.size() / 2;
    std::vector<cd> v(s.size());
    double e = 0.0;
    for (int a = 0; a < h; ++a) {
        const cd x = s[(size_t)a] + mix * cd(g(rng), g(rng)) / std::sqrt(2.0 * h);
        v[(size_t)a] = x;
        v[(size_t)(h + a)] = cd(0.0, 1.0) * x;
        e += 2.0 * std::norm(x);
    }
    for (cd& x : v)
        x /= std::sqrt(e);
    return v;
}

} // namespace

// With no lanes the statistic is xhand_z's, the noise model's pair products included.
BOOST_AUTO_TEST_CASE(outside_statistic_is_xhand_z_without_lanes) {
    const int h = 12, n = 2 * h;
    std::mt19937 rng(1212);
    std::normal_distribution<double> g(0.0, 1.0);
    const std::vector<cd> sa = model_satellite(h, rng), sb = model_satellite(h, rng);
    std::vector<cd> V((size_t)n * n);
    for (int i = 0; i < n; ++i)
        for (int j = i; j < n; ++j) {
            const cd x = 3.0 * sa[(size_t)i] * std::conj(sa[(size_t)j])
                         + 40.0 * sb[(size_t)i] * std::conj(sb[(size_t)j])
                         + (i == j ? cd(1.5, 0.0) : 0.01 * cd(g(rng), g(rng)));
            V[(size_t)i * n + j] = x;
            V[(size_t)j * n + i] = std::conj(x);
        }
    std::vector<double> d((size_t)n);
    for (double& x : d)
        x = 1.0 + 0.3 * std::fabs(g(rng));
    // each dish's X and Y inputs, with a small correlated noise product
    std::vector<int32_t> pairs;
    std::vector<cd> s;
    for (int a = 0; a < h; ++a) {
        pairs.push_back(a);
        pairs.push_back(h + a);
        s.push_back(0.05 * cd(g(rng), g(rng)));
    }
    gnss_n2proj::XhandBlocks B;
    for (int a = 0; a < n; ++a)
        (a < h ? B.xi : B.yi).push_back(a);
    B.ns = 8192;
    gnss_n2proj::xhand_blocks(n, V.data(), d.data(), h, pairs.data(), s.data(), B);
    gnss_n2proj::XhandLane L;
    std::vector<cd> t;
    for (const std::vector<cd>* v : {&sa, &sb}) {
        const double z0 = gnss_n2proj::xhand_z(B, v->data(), L);
        const double z1 =
            gnss_n2proj::xhand_z_outside(n, V.data(), d.data(), h, pairs.data(), s.data(), B.xi,
                                         B.yi, B.ns, 0, nullptr, v->data(), t);
        BOOST_CHECK_CLOSE(z1, z0, 1e-9);
    }
}

// A bright satellite with its lane in the basis adds nothing to a silent pointer near it, which
// xhand_z alone reads as a detection. A faint satellite with no lane reads as it would alone,
// where xhand_z on its pointer reads mostly the bright one.
BOOST_AUTO_TEST_CASE(outside_statistic_leaves_a_laned_satellite_out) {
    const int h = 12, n = 2 * h;
    std::mt19937 rng(1213);
    const std::vector<cd> sb = model_satellite(h, rng);  // bright, laned
    const std::vector<cd> sa = model_satellite(h, rng);  // faint, no lane
    const std::vector<cd> vc = model_near(sb, 1.0, rng); // a silent satellite's pointer near B
    auto block = [&](double lam_a, double lam_b) {
        std::vector<cd> V((size_t)n * n);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                V[(size_t)i * n + j] = lam_a * sa[(size_t)i] * std::conj(sa[(size_t)j])
                                       + lam_b * sb[(size_t)i] * std::conj(sb[(size_t)j])
                                       + (i == j ? cd(1.0, 0.0) : cd());
        return V;
    };
    const std::vector<cd> Vb = block(0.0, 1000.0), Vab = block(1.0, 1000.0), Va = block(1.0, 0.0);
    const std::vector<double> d((size_t)n, 1.0);
    std::vector<int> xi, yi;
    for (int a = 0; a < n; ++a)
        (a < h ? xi : yi).push_back(a);
    const double ns = 8192;
    std::vector<cd> t;
    auto z = [&](const std::vector<cd>& V, int k, const std::vector<cd>& v) {
        return gnss_n2proj::xhand_z_outside(n, V.data(), d.data(), 0, nullptr, nullptr, xi, yi, ns,
                                            k, sb.data(), v.data(), t);
    };
    const double zc_raw = z(Vb, 0, vc), zc = z(Vb, 1, vc);
    const double za_alone = z(Va, 0, sa), za_raw = z(Vab, 0, sa), za = z(Vab, 1, sa);
    BOOST_TEST_MESSAGE("silent pointer near B: z " << zc_raw << " -> " << zc << "; faint A alone "
                                                   << za_alone << ", beside B " << za_raw << " -> "
                                                   << za);
    BOOST_CHECK_GT(zc_raw, 1000.0);
    BOOST_CHECK_LT(zc, 1e-8 * zc_raw);
    BOOST_CHECK_GT(za_raw, 10.0 * za_alone);
    BOOST_CHECK_CLOSE(za, za_alone, 20.0);
}

// On sampled noise z^2 averages 1 for a silent pointer near a bright laned satellite, and a faint
// satellite with no lane stands well above it.
BOOST_AUTO_TEST_CASE(outside_statistic_is_thermal) {
    const int h = 12, n = 2 * h, ns = 400, trials = 300;
    std::mt19937 rng(1214);
    std::normal_distribution<double> g(0.0, std::sqrt(0.5)); // unit complex variance
    const std::vector<cd> sb = model_satellite(h, rng), sa = model_satellite(h, rng);
    const std::vector<cd> vc = model_near(sb, 1.0, rng);
    const double lam_b = 50.0, lam_a = 0.3;
    const std::vector<double> d((size_t)n, 1.0);
    std::vector<int> xi, yi;
    for (int a = 0; a < n; ++a)
        (a < h ? xi : yi).push_back(a);
    std::vector<cd> V((size_t)n * n), x((size_t)n), t;
    double zc2 = 0.0, za2 = 0.0;
    for (int r = 0; r < trials; ++r) {
        std::fill(V.begin(), V.end(), cd());
        for (int k = 0; k < ns; ++k) {
            const cd gb(g(rng), g(rng)), ga(g(rng), g(rng));
            for (int i = 0; i < n; ++i)
                x[(size_t)i] = cd(g(rng), g(rng)) + std::sqrt(lam_b) * gb * sb[(size_t)i]
                               + std::sqrt(lam_a) * ga * sa[(size_t)i];
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                    V[(size_t)i * n + j] += x[(size_t)i] * std::conj(x[(size_t)j]) / (double)ns;
        }
        const double zc = gnss_n2proj::xhand_z_outside(n, V.data(), d.data(), 0, nullptr, nullptr,
                                                       xi, yi, ns, 1, sb.data(), vc.data(), t);
        const double za = gnss_n2proj::xhand_z_outside(n, V.data(), d.data(), 0, nullptr, nullptr,
                                                       xi, yi, ns, 1, sb.data(), sa.data(), t);
        zc2 += zc * zc / trials;
        za2 += za * za / trials;
    }
    BOOST_TEST_MESSAGE("mean z^2: silent pointer near B " << zc2 << ", faint A " << za2);
    BOOST_CHECK_GT(zc2, 0.8);
    BOOST_CHECK_LT(zc2, 1.25); // +- ~4 sigma of the mean of 300
    BOOST_CHECK_GT(za2, 4.0);
}

// orth_rows reports the rows kept from its leading rows.
BOOST_AUTO_TEST_CASE(orth_rows_counts_the_leading_rows) {
    const int n = 8;
    std::mt19937 rng(1215);
    std::normal_distribution<double> g(0.0, 1.0);
    std::vector<cd> v((size_t)5 * n);
    for (cd& x : v)
        x = cd(g(rng), g(rng));
    // row 1 repeats row 0: dropped
    std::copy(v.begin(), v.begin() + n, v.begin() + n);
    std::vector<cd> q((size_t)5 * n);
    std::vector<double> W;
    int m_lead = -1;
    BOOST_CHECK_EQUAL(gnss_n2proj::orth_rows(n, 5, v.data(), 0.01, q.data(), W, 3, &m_lead), 4);
    BOOST_CHECK_EQUAL(m_lead, 2);
    BOOST_CHECK_EQUAL(gnss_n2proj::orth_rows(n, 5, v.data(), 0.01, q.data(), W, 5, &m_lead), 4);
    BOOST_CHECK_EQUAL(m_lead, 4);
    BOOST_CHECK_EQUAL(gnss_n2proj::orth_rows(n, 5, v.data(), 0.01, q.data(), W, 0, &m_lead), 4);
    BOOST_CHECK_EQUAL(m_lead, 0);
}
