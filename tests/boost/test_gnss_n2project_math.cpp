#define BOOST_TEST_MODULE "test_gnss_n2project_math"
#include "gnssN2ProjectMath.hpp" // for project, project_cross, extract, writeback, Layout
#include "gnssProjSubspace.hpp"  // for ProjBasis

#include <boost/test/included/unit_test.hpp>
#include <complex> // for complex, conj, norm
#include <cstdint> // for int32_t, uint8_t
#include <cstring> // for memcpy
#include <random>  // for mt19937, normal_distribution
#include <string>
#include <vector>
using cd = std::complex<double>;

namespace {
std::mt19937 rng(7);
std::normal_distribution<double> g(0.0, 1.0);

// Random Hermitian positive definite N x N: A A^H + I.
std::vector<cd> hermitian(int N) {
    std::vector<cd> A((size_t)N * N), V((size_t)N * N);
    for (auto& a : A)
        a = cd(g(rng), g(rng));
    for (int i = 0; i < N; ++i)
        for (int c = 0; c < N; ++c) {
            cd s(i == c ? 1.0 : 0.0, 0.0);
            for (int l = 0; l < N; ++l)
                s += A[(size_t)i * N + l] * std::conj(A[(size_t)c * N + l]);
            V[(size_t)i * N + c] = s;
        }
    return V;
}

// k orthonormal directions over n stations, row-wise q[j * n + i].
gnss::ProjBasis basis(int n, int k) {
    gnss::ProjBasis B;
    B.init(n, k);
    std::vector<cd> v(n);
    while (B.k < k) {
        for (auto& x : v)
            x = cd(g(rng), g(rng));
        B.add(v.data(), 0.01);
    }
    return B;
}

// Brute force M V M^H, M = I - Q Q^H on the first n of N inputs and the identity on the rest.
std::vector<cd> reference(int N, int n, int k, const std::vector<cd>& q, const std::vector<cd>& V) {
    std::vector<cd> Mm((size_t)N * N, cd(0, 0)), T((size_t)N * N), R((size_t)N * N);
    for (int i = 0; i < N; ++i)
        for (int c = 0; c < N; ++c) {
            cd s(i == c ? 1.0 : 0.0, 0.0);
            if (i < n && c < n)
                for (int j = 0; j < k; ++j)
                    s -= q[(size_t)j * n + i] * std::conj(q[(size_t)j * n + c]);
            Mm[(size_t)i * N + c] = s;
        }
    for (int i = 0; i < N; ++i)
        for (int c = 0; c < N; ++c) {
            cd s(0, 0);
            for (int l = 0; l < N; ++l)
                s += Mm[(size_t)i * N + l] * V[(size_t)l * N + c];
            T[(size_t)i * N + c] = s;
        }
    for (int i = 0; i < N; ++i)
        for (int c = 0; c < N; ++c) {
            cd s(0, 0);
            for (int l = 0; l < N; ++l)
                s += T[(size_t)i * N + l] * std::conj(Mm[(size_t)c * N + l]);
            R[(size_t)i * N + c] = s;
        }
    return R;
}
} // namespace

BOOST_AUTO_TEST_CASE(project_matches_brute_force) {
    for (int n : {47, 96, 127})
        for (int k : {1, 8, 33}) {
            const std::vector<cd> V0 = hermitian(n);
            const gnss::ProjBasis B = basis(n, k);
            const std::vector<cd> R = reference(n, n, k, B.q, V0);
            std::vector<cd> V = V0, W, M;
            gnss_n2proj::project(n, k, B.q.data(), V.data(), W, M);
            double err = 0.0, ref = 0.0, herm = 0.0;
            for (int i = 0; i < n; ++i)
                for (int c = 0; c < n; ++c) {
                    err += std::norm(V[(size_t)i * n + c] - R[(size_t)i * n + c]);
                    ref += std::norm(R[(size_t)i * n + c]);
                    herm += std::norm(V[(size_t)i * n + c] - std::conj(V[(size_t)c * n + i]));
                }
            BOOST_TEST_INFO("n " << n << " k " << k);
            BOOST_CHECK_LT(std::sqrt(err / ref), 1e-10);
            BOOST_CHECK_LT(std::sqrt(herm / ref), 1e-10);
        }
}

// The frame written back (station block and the cross products to the other inputs) must be the
// projection of the station voltages alone, read through the n2k layout both ways round.
BOOST_AUTO_TEST_CASE(frame_is_station_voltage_projection) {
    gnss_n2proj::Layout L;
    const int N = L.n_elem;
    std::vector<int> st, ot;
    for (int i = 0; i < N; ++i)
        ((i == 7 || (i >= 48 && i < 64) || i >= 112) ? ot : st).push_back(i);
    const int n = (int)st.size(), n_o = (int)ot.size(), k = 12;
    const std::vector<cd> V0 = hermitian(N);
    // integer frame of 1000 V0, lower triangle in the n2k layout
    const double sc = 1000.0;
    std::vector<int32_t> fr(L.per_freq(), 0);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j <= i; ++j) {
            const cd v = sc * V0[(size_t)i * N + j];
            fr[L.idx(i, j)] = gnss_n2proj::to_i32(v.real());
            fr[L.idx(i, j) + 1] = i == j ? 0 : gnss_n2proj::to_i32(v.imag());
        }
    const gnss::ProjBasis B = basis(n, k);
    std::vector<cd> V((size_t)n * n), X((size_t)n * n_o), W, M, Y;
    gnss_n2proj::extract(L, fr.data(), st, V.data());
    gnss_n2proj::extract_cross(L, fr.data(), st, ot, X.data());
    gnss_n2proj::project(n, k, B.q.data(), V.data(), W, M);
    gnss_n2proj::project_cross(n, n_o, k, B.q.data(), X.data(), Y);
    gnss_n2proj::writeback(L, fr.data(), st, V.data());
    gnss_n2proj::writeback_cross(L, fr.data(), st, ot, X.data());
    // reference on the reordered inputs: stations first, then the others
    std::vector<int> ord(st);
    ord.insert(ord.end(), ot.begin(), ot.end());
    std::vector<cd> Vr((size_t)N * N);
    for (int a = 0; a < N; ++a)
        for (int b = 0; b < N; ++b)
            Vr[(size_t)a * N + b] = V0[(size_t)ord[a] * N + ord[b]];
    const std::vector<cd> R = reference(N, n, k, B.q, Vr);
    double err = 0.0, ref = 0.0;
    for (int a = 0; a < N; ++a)
        for (int b = 0; b < N; ++b) {
            const int i = ord[a], j = ord[b];
            const bool lower = i >= j;
            const size_t x = lower ? L.idx(i, j) : L.idx(j, i);
            cd v((double)fr[x], (double)fr[x + 1]);
            if (!lower)
                v = std::conj(v);
            err += std::norm(v / sc - R[(size_t)a * N + b]);
            ref += std::norm(R[(size_t)a * N + b]);
        }
    // int32 rounding at scale 1000 bounds the agreement
    BOOST_CHECK_LT(std::sqrt(err / ref), 1e-4);
}

namespace {
// V = I + sum_s p_s u_s u_s^H over unit rows u_s ([m][n]).
std::vector<cd> sources(int n, const std::vector<cd>& u, const std::vector<double>& p) {
    std::vector<cd> V((size_t)n * n, cd(0.0, 0.0));
    for (int i = 0; i < n; ++i)
        V[(size_t)i * n + i] = 1.0;
    for (size_t s = 0; s < p.size(); ++s)
        for (int i = 0; i < n; ++i)
            for (int c = 0; c < n; ++c)
                V[(size_t)i * n + c] += p[s] * u[s * n + i] * std::conj(u[s * n + c]);
    return V;
}

// Three orthonormal random rows over n stations.
std::vector<cd> rows3(int n) {
    std::vector<cd> u((size_t)3 * n);
    for (auto& x : u)
        x = cd(g(rng), g(rng));
    gnss_n2proj::rank_orth(n, 3, u.data());
    return u;
}

// Track V's subspace from the seeds for `steps` frames; Uk and S describe the last.
void track(int n, const std::vector<cd>& V, int steps, std::vector<cd>& uk, std::vector<cd>& s) {
    std::vector<cd> un((size_t)3 * n);
    std::vector<double> y;
    for (int j = 0; j < 3; ++j)
        for (int i = 0; i < n; ++i)
            un[(size_t)j * n + i] = gnss_n2proj::rank_seed(j, i);
    gnss_n2proj::rank_orth(n, 3, un.data());
    uk.assign((size_t)3 * n, cd(0.0, 0.0));
    s.assign(9, cd(0.0, 0.0));
    for (int t = 0; t < steps; ++t)
        gnss_n2proj::rank_step(n, 3, V.data(), uk.data(), un.data(), s.data(), y);
}

// The energy of the unit direction a left outside a duplicate-tested basis built from `order`.
double left_after(int n, const cd* a, const std::vector<const cd*>& order) {
    gnss::ProjBasis B;
    B.init(n, 8);
    for (const cd* v : order)
        B.add(v, 0.1);
    double e = 0.0;
    for (int i = 0; i < n; ++i) {
        cd r = a[i];
        for (int j = 0; j < B.k; ++j) {
            cd s(0.0, 0.0);
            for (int c = 0; c < n; ++c)
                s += std::conj(B.q[(size_t)j * n + c]) * a[c];
            r -= B.q[(size_t)j * n + i] * s;
        }
        e += std::norm(r);
    }
    return e;
}
} // namespace

// Two sources: a few frames from the seeds, the top of S is the bright one's eigenvalue and
// each direction's key is the power it explains.
BOOST_AUTO_TEST_CASE(rank_step_finds_the_bright_modes) {
    const int n = 113;
    const std::vector<cd> u = rows3(n);
    const std::vector<cd> V = sources(n, u, {200.0, 30.0});
    std::vector<cd> uk, s;
    track(n, V, 6, uk, s);
    BOOST_CHECK_CLOSE(gnss_n2proj::rank_top(3, s.data()), 201.0, 1.0);
    BOOST_CHECK_CLOSE(gnss_n2proj::rank_key(n, 3, uk.data(), s.data(), &u[0]), 201.0, 1.0);
    BOOST_CHECK_CLOSE(gnss_n2proj::rank_key(n, 3, uk.data(), s.data(), &u[n]), 31.0, 2.0);
    // a direction orthogonal to both sources explains about the noise
    BOOST_CHECK_LT(gnss_n2proj::rank_key(n, 3, uk.data(), s.data(), &u[2 * n]), 3.0);
}

// #229: a lane contaminated by a bright source (overlap 0.92, but stronger in its tracker) and
// the source's own lane (overlap 0.99). In tracker-power order the own lane fails the
// duplicate test and the null stops near 1 - 0.92; ranked by explained power it goes first.
BOOST_AUTO_TEST_CASE(ranked_order_keeps_the_owner_lane) {
    const int n = 113;
    const std::vector<cd> u = rows3(n); // the source, the contaminating satellite, noise
    const std::vector<cd> V = sources(n, u, {1000.0});
    std::vector<cd> cont(n), own(n);
    for (int i = 0; i < n; ++i) {
        cont[i] = std::sqrt(0.92) * u[i] + std::sqrt(0.08) * u[n + i];
        own[i] = std::sqrt(0.99) * u[i] + std::sqrt(0.01) * u[2 * n + i];
    }
    std::vector<cd> uk, s;
    track(n, V, 4, uk, s);
    const double kc = gnss_n2proj::rank_key(n, 3, uk.data(), s.data(), cont.data());
    const double ko = gnss_n2proj::rank_key(n, 3, uk.data(), s.data(), own.data());
    BOOST_CHECK_GT(ko, kc);
    BOOST_CHECK_GT(left_after(n, u.data(), {cont.data(), own.data()}), 0.07);  // power order
    BOOST_CHECK_LT(left_after(n, u.data(), {own.data(), cont.data()}), 0.011); // ranked
}

// The basis is applied rounded to complex<float>, the record's precision: the rounding is exact
// and idempotent, and the projection it gives stays the projection to float precision.
BOOST_AUTO_TEST_CASE(rounded_basis_is_the_record) {
    const int n = 109, k = 27;
    const std::vector<cd> V0 = hermitian(n);
    gnss::ProjBasis B = basis(n, k);
    std::vector<cd> q = B.q;
    gnss_n2proj::round_to_float(q.data(), (size_t)k * n);
    std::vector<cd> q2 = q;
    gnss_n2proj::round_to_float(q2.data(), q2.size());
    BOOST_CHECK(q2 == q);
    double moved = 0.0;
    for (size_t i = 0; i < (size_t)k * n; ++i) {
        BOOST_CHECK(cd(std::complex<float>(q[i])) == q[i]);
        moved = std::max(moved, std::abs(q[i] - B.q[i]));
    }
    BOOST_CHECK_GT(moved, 0.0);
    BOOST_CHECK_LT(moved, 1e-7);
    const std::vector<cd> R = reference(n, n, k, B.q, V0);
    std::vector<cd> V = V0, W, M;
    gnss_n2proj::project(n, k, q.data(), V.data(), W, M);
    double err = 0.0, ref = 0.0;
    for (size_t i = 0; i < V.size(); ++i) {
        err += std::norm(V[i] - R[i]);
        ref += std::norm(R[i]);
    }
    BOOST_CHECK_LT(std::sqrt(err / ref), 1e-6);
}

// The record and live-block layouts at production shape (109 stations, 40 directions, 43
// channels): the sizes the generator renders.
BOOST_AUTO_TEST_CASE(record_and_live_block_sizes) {
    BOOST_CHECK_EQUAL(gnss_n2proj::basis_head_bytes(109), 500u);
    BOOST_CHECK_EQUAL(gnss_n2proj::basis_slot_bytes(40, 109), 34896u);
    BOOST_CHECK_EQUAL(
        gnss_n2proj::basis_head_bytes(109) + 43 * gnss_n2proj::basis_slot_bytes(40, 109), 1501028u);
    BOOST_CHECK_EQUAL(gnss_n2proj::live_head_bytes(0), 64u);
    BOOST_CHECK_EQUAL(gnss_n2proj::live_head_bytes(16), 128u);
    BOOST_CHECK_EQUAL(gnss_n2proj::live_head_bytes(43), 256u);
    gnss_n2proj::Layout L;
    BOOST_CHECK_EQUAL(gnss_n2proj::live_head_bytes(43) + 2 * 43 * L.per_freq() * sizeof(int32_t),
                      6340864u);
}

// Version 2 record sizes at production shape (113 stations, 56 dish pairs, 40 directions).
BOOST_AUTO_TEST_CASE(record_sizes_with_the_noise_model) {
    BOOST_CHECK_EQUAL(gnss_n2proj::basis_head_bytes(113, 56), 968u);
    BOOST_CHECK_EQUAL(gnss_n2proj::basis_slot_bytes(40, 113, 56), 37076u);
    BOOST_CHECK_EQUAL(gnss_n2proj::basis_head_bytes(113, 0), 520u);
}

namespace {
// A noise model over n stations with a pair for station a and a + n/2: autos near 1, pair
// products near 0.2.
void noise_model(int n, std::vector<int32_t>& pairs, std::vector<double>& d, std::vector<cd>& s) {
    pairs.clear();
    for (int a = 0; a < n / 2; ++a) {
        pairs.push_back(a);
        pairs.push_back(a + n / 2);
    }
    d.resize(n);
    for (double& x : d)
        x = 1.0 + 0.12 * g(rng);
    s.resize(pairs.size() / 2);
    for (cd& x : s)
        x = cd(0.15 * g(rng), 0.15 * g(rng));
}

std::vector<cd> dense_model(int n, const std::vector<int32_t>& pairs, const std::vector<double>& d,
                            const std::vector<cd>& s) {
    std::vector<cd> N((size_t)n * n, cd(0.0, 0.0));
    gnss_n2proj::model_add(n, (int)s.size(), pairs.data(), d.data(), s.data(), 1.0, N.data());
    return N;
}
} // namespace

// model_add around project() gives P (V - N) P + N, against the brute-force projection.
BOOST_AUTO_TEST_CASE(model_add_around_project) {
    const int n = 24, k = 7;
    std::vector<int32_t> pairs;
    std::vector<double> d;
    std::vector<cd> s;
    noise_model(n, pairs, d, s);
    const std::vector<cd> V = hermitian(n), N = dense_model(n, pairs, d, s);
    gnss::ProjBasis B = basis(n, k);
    const std::vector<cd> q(B.q.begin(), B.q.begin() + (size_t)k * n);
    std::vector<cd> VmN((size_t)n * n);
    for (size_t x = 0; x < VmN.size(); ++x)
        VmN[x] = V[x] - N[x];
    std::vector<cd> R = reference(n, n, k, q, VmN);
    for (size_t x = 0; x < R.size(); ++x)
        R[x] += N[x];
    std::vector<cd> got = V, W, M;
    gnss_n2proj::model_add(n, (int)s.size(), pairs.data(), d.data(), s.data(), -1.0, got.data());
    gnss_n2proj::project(n, k, q.data(), got.data(), W, M);
    gnss_n2proj::model_add(n, (int)s.size(), pairs.data(), d.data(), s.data(), 1.0, got.data());
    double err = 0.0, ref = 0.0;
    for (size_t x = 0; x < R.size(); ++x) {
        err += std::norm(got[x] - R[x]);
        ref += std::norm(R[x]);
    }
    BOOST_CHECK_LT(std::sqrt(err / ref), 1e-12);
}

// model_update on the expectation of the block a moving basis leaves, E[Y] = N + P (E[V] - N) P,
// starts from the raw autos (satellite power in them, no pair products) and settles on E[V]'s
// autos and pair products, whatever the rest of E[V] holds.
BOOST_AUTO_TEST_CASE(model_update_settles_on_the_expected_block) {
    const int n = 24, k = 9;
    std::vector<int32_t> pairs;
    std::vector<double> d_true;
    std::vector<cd> s_true;
    noise_model(n, pairs, d_true, s_true);
    std::vector<cd> EV = dense_model(n, pairs, d_true, s_true);
    // weak products between other stations, as sky would put there
    for (int a = 0; a < n; ++a)
        for (int b = a + 1; b < n; ++b)
            if (b != a + n / 2) {
                const cd x(0.005 * g(rng), 0.005 * g(rng));
                EV[(size_t)a * n + b] += x;
                EV[(size_t)b * n + a] += std::conj(x);
            }
    std::vector<double> d(n), pd;
    std::vector<cd> s(s_true.size(), cd(0.0, 0.0));
    for (int a = 0; a < n; ++a)
        d[a] = 1.3 * d_true[a];
    const double alpha = 0.01;
    for (int it = 0; it < 4000; ++it) {
        gnss::ProjBasis B = basis(n, k);
        const std::vector<cd> q(B.q.begin(), B.q.begin() + (size_t)k * n);
        const std::vector<cd> N = dense_model(n, pairs, d, s);
        std::vector<cd> D((size_t)n * n);
        for (size_t x = 0; x < D.size(); ++x)
            D[x] = EV[x] - N[x];
        std::vector<cd> Y = reference(n, n, k, q, D);
        for (size_t x = 0; x < Y.size(); ++x)
            Y[x] += N[x];
        gnss_n2proj::model_update(n, k, q.data(), (int)s.size(), pairs.data(), Y.data(), alpha,
                                  d.data(), s.data(), pd);
    }
    double ed = 0.0, es = 0.0;
    for (int a = 0; a < n; ++a)
        ed = std::max(ed, std::fabs(d[a] - d_true[a]) / d_true[a]);
    for (size_t p = 0; p < s.size(); ++p)
        es = std::max(es, std::abs(s[p] - s_true[p]));
    BOOST_CHECK_LT(ed, 2e-3);
    BOOST_CHECK_LT(es, 2e-3);
}

// deflate_rows (four rows a pass, blocks of eight) is Gram-Schmidt's step against orthonormal
// rows, one row at a time, for any row count, vector length and stride.
BOOST_AUTO_TEST_CASE(deflate_rows_matches_row_by_row) {
    for (int len : {5, 56, 111, 112})
        for (int m : {0, 1, 3, 4, 5, 8, 11}) {
            if (m > len)
                continue;
            const gnss::ProjBasis B = basis(len, m);
            const size_t stride = (size_t)len + 9;
            std::vector<double> qr(m * stride + 1, 0.0), qi(m * stride + 1, 0.0), r(len), i(len);
            for (int l = 0; l < m; ++l)
                for (int c = 0; c < len; ++c) {
                    qr[l * stride + c] = B.q[(size_t)l * len + c].real();
                    qi[l * stride + c] = B.q[(size_t)l * len + c].imag();
                }
            std::vector<cd> x(len);
            for (int c = 0; c < len; ++c) {
                x[c] = cd(g(rng), g(rng));
                r[c] = x[c].real();
                i[c] = x[c].imag();
            }
            gnss_n2proj::deflate_rows(len, m, stride, qr.data(), qi.data(), r.data(), i.data());
            B.project(x.data());
            for (int c = 0; c < len; ++c)
                BOOST_CHECK_SMALL(std::abs(cd(r[c], i[c]) - x[c]), 1e-12);
        }
}

// LaneBasis keeps and drops the candidates ProjBasis does, with the same fractions, and its rows
// are ProjBasis's: independent directions, repeats, near repeats and a candidate inside the span.
BOOST_AUTO_TEST_CASE(lane_basis_is_proj_basis) {
    const int n = 111, kmax = 40;
    std::vector<std::vector<cd>> cand;
    for (int j = 0; j < 60; ++j) {
        std::vector<cd> v(n);
        for (auto& x : v)
            x = cd(g(rng), g(rng));
        if (j % 5 == 3) // a repeat of an earlier one, scaled and turned
            for (int c = 0; c < n; ++c)
                v[c] = cand[(size_t)j / 2][c] * cd(0.3, -1.7);
        if (j % 5 == 4) // a near repeat: 20 % or 40 % of its energy new
            for (int c = 0; c < n; ++c)
                v[c] = cand[(size_t)j / 3][c] + (j % 2 ? 0.5 : 0.8) * v[c];
        if (j == 31) // inside the span of three
            for (int c = 0; c < n; ++c)
                v[c] = cand[0][c] - 2.0 * cand[1][c] + cd(0, 1) * cand[2][c];
        cand.push_back(v);
    }
    gnss::ProjBasis A;
    gnss_n2proj::LaneBasis L;
    A.init(n, kmax);
    L.init(n, kmax);
    int dropped = 0;
    for (const auto& v : cand) {
        double fa = 0.0, fl = 0.0;
        const bool ka = A.add(v.data(), 0.1, &fa), kl = L.add(v.data(), 0.1, &fl);
        BOOST_CHECK_EQUAL(ka, kl);
        BOOST_CHECK_SMALL(fa - fl, 1e-12);
        dropped += !ka;
    }
    BOOST_CHECK_EQUAL(A.k, kmax); // the cap was reached, and candidates were dropped on the way
    BOOST_CHECK_GT(dropped, 10);
    BOOST_REQUIRE_EQUAL(L.k, A.k);
    for (size_t e = 0; e < (size_t)A.k * n; ++e)
        BOOST_CHECK_SMALL(std::abs(A.q[e] - L.q[e]), 1e-11);
    // the basis is rebuilt from clear()
    L.clear();
    BOOST_CHECK(L.add(cand[7].data(), 0.1));
    double e = 0.0;
    for (int c = 0; c < n; ++c)
        e += std::norm(L.q[(size_t)c]);
    BOOST_CHECK_CLOSE(e, 1.0, 1e-10);
}

// extract() through extract_table() reads the same block.
BOOST_AUTO_TEST_CASE(extract_by_table) {
    gnss_n2proj::Layout L;
    std::vector<int32_t> f(L.per_freq());
    for (auto& x : f)
        x = (int32_t)(1000.0 * g(rng));
    const std::vector<int> st = {0, 2, 3, 15, 16, 17, 63, 64, 66, 100, 126, 127};
    const int n = (int)st.size();
    std::vector<cd> V((size_t)n * n), T((size_t)n * n);
    gnss_n2proj::extract(L, f.data(), st, V.data());
    const std::vector<uint32_t> tab = gnss_n2proj::extract_table(L, st);
    BOOST_REQUIRE_EQUAL(tab.size(), (size_t)n * (n + 1) / 2);
    gnss_n2proj::extract(tab.data(), f.data(), n, T.data());
    BOOST_CHECK(V == T);
}

BOOST_AUTO_TEST_CASE(meas_due_turn_and_age) {
    const double u0[3] = {0.0, 0.0, 1.0};
    const double move = 4.4e-3, cm = std::cos(move);
    // No record yet
    BOOST_CHECK(gnss_n2proj::meas_due(u0, 10.0, u0, -1.0, cm, 60.0));
    // Same direction, young record
    BOOST_CHECK(!gnss_n2proj::meas_due(u0, 10.0, u0, 5.0, cm, 60.0));
    // Turned by half and by twice the threshold
    const double a1 = 0.5 * move, a2 = 2.0 * move;
    const double u1[3] = {std::sin(a1), 0.0, std::cos(a1)},
                 u2[3] = {std::sin(a2), 0.0, std::cos(a2)};
    BOOST_CHECK(!gnss_n2proj::meas_due(u1, 10.0, u0, 5.0, cm, 60.0));
    BOOST_CHECK(gnss_n2proj::meas_due(u2, 10.0, u0, 5.0, cm, 60.0));
    // Same direction, old record
    BOOST_CHECK(gnss_n2proj::meas_due(u0, 65.0, u0, 5.0, cm, 60.0));
}

BOOST_AUTO_TEST_CASE(meas_write_layout) {
    const int n = 5;
    std::vector<cd> v(n);
    for (auto& x : v)
        x = cd(g(rng), g(rng));
    std::vector<uint8_t> r(gnss_n2proj::meas_rec_bytes(n), 0xff);
    std::fill(r.begin(), r.begin() + 64, 0);
    const double d[9] = {1797000000.5, 0.1, 0.2, 0.97, 1e-4, -2e-4, 3e-5, 12.5, 0.031};
    const int32_t k4[4] = {6497, 2, 3, 1};
    gnss_n2proj::meas_write(r.data(), "plan/gw_1202/lane/1941", d, k4, 0.87f, n, v.data());
    BOOST_CHECK_EQUAL(r.size(), 160u + 8u * n);
    BOOST_CHECK_EQUAL(std::string((const char*)r.data()), "plan/gw_1202/lane/1941");
    double dd[9];
    std::memcpy(dd, r.data() + 64, sizeof(dd));
    for (int i = 0; i < 9; ++i)
        BOOST_CHECK_EQUAL(dd[i], d[i]);
    int32_t kk[4];
    std::memcpy(kk, r.data() + 136, sizeof(kk));
    for (int i = 0; i < 4; ++i)
        BOOST_CHECK_EQUAL(kk[i], k4[i]);
    float ov;
    std::memcpy(&ov, r.data() + 152, sizeof(ov));
    BOOST_CHECK_EQUAL(ov, 0.87f);
    // The vector is v at unit norm, in complex<float>
    double e = 0.0;
    for (const cd& x : v)
        e += std::norm(x);
    const std::complex<float>* out = (const std::complex<float>*)(r.data() + 160);
    double eo = 0.0;
    for (int i = 0; i < n; ++i) {
        eo += std::norm(std::complex<double>(out[i]));
        BOOST_CHECK_SMALL(std::abs(cd(out[i]) - v[i] / std::sqrt(e)), 1e-6);
    }
    BOOST_CHECK_CLOSE(eo, 1.0, 1e-4);
}
