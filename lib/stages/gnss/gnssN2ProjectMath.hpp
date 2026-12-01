/**
 * @file
 * @brief The arithmetic of GnssN2Project, header-only and independent of the stage: the n2k
 *        blocked lower-triangular layout, the live-block extraction and write-back, and the
 *        rank-k projection V' = (I - Q Q^H) V (I - Q Q^H).
 */
#ifndef GNSS_N2_PROJECT_MATH_HPP
#define GNSS_N2_PROJECT_MATH_HPP

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <vector>

namespace gnss_n2proj {

using cd = std::complex<double>;

/// cudaCorrelator / n2k output for one frequency: num_blocks blocks of [16][16][2] int32,
/// block b = ihi (ihi + 1) / 2 + jhi over jhi <= ihi, entry (ilo, jlo) = station i = 16 ihi + ilo
/// (row) against j = 16 jhi + jlo (column), valid where j <= i (N2Accumulate reads only that
/// half; the other half of a diagonal block is never written). The Hermitian completion
/// V(j, i) = conj V(i, j) is implied, and whichever of the two the kernel conjugates, reading
/// and writing with the same rule keeps the projection exact.
struct Layout {
    int n_elem = 128;
    int bs = 16;
    int lin() const {
        return n_elem / bs;
    }
    int num_blocks() const {
        return lin() * (lin() + 1) / 2;
    }
    /// int32 words per frequency.
    size_t per_freq() const {
        return (size_t)num_blocks() * bs * bs * 2;
    }
    /// Word offset of entry (i, j), i >= j, within one frequency.
    size_t idx(int i, int j) const {
        const int ihi = i / bs, jhi = j / bs, ilo = i % bs, jlo = j % bs;
        const size_t b = (size_t)ihi * (ihi + 1) / 2 + jhi;
        return ((b * bs + ilo) * bs + jlo) * 2;
    }
};

/// GnssN2Project's basis record (GnssN2Project.hpp), version 1: a 64-byte header (int64 seq;
/// int32 version, n, n_integrations, n_slots, k_slot, slot_bytes, magic; int64 the source
/// frame's seq at byte 40), int32 stations[n], then the slots.
constexpr int32_t BASIS_VERSION = 1;
constexpr int32_t BASIS_MAGIC = 0x53414250; // "PBAS"
constexpr size_t BASIS_SRC_SEQ = 40;
inline size_t basis_head_bytes(int n) {
    return 64 + 4 * (size_t)n;
}
inline size_t basis_slot_bytes(int k_slot, int n) {
    return 16 + 8 * (size_t)k_slot * n;
}
/// Version 2 carries the noise model applied with the basis (GnssN2Project noise_model): the
/// header goes on after the stations with int32 n_pairs and int32 pairs[n_pairs][2] (positions
/// on the stations axis, a < b), and each slot after q with float d[n] and complex<float>
/// s[n_pairs]; the slot's third int32 holds BASIS_FLAG_MODEL when d and s are set.
constexpr int32_t BASIS_VERSION_MODEL = 2;
constexpr int32_t BASIS_FLAG_MODEL = 1;
inline size_t basis_head_bytes(int n, int n_pairs) {
    return basis_head_bytes(n) + 4 + 8 * (size_t)n_pairs;
}
inline size_t basis_slot_bytes(int k_slot, int n, int n_pairs) {
    return basis_slot_bytes(k_slot, n) + 4 * (size_t)n + 8 * (size_t)n_pairs;
}

/// cudaGnssN2Project's live-block frame, version 1: a 64-byte header (int64 seq, the applied
/// record's source seq (-1 none); int32 version, n_slots, words per slot, magic), int32 k[n_slots]
/// (the applied basis per slot) padded to 64 bytes, then the raw and the projected blocks, each
/// int32 [n_slots][words] in the n2k layout.
constexpr int32_t LIVE_VERSION = 1;
constexpr int32_t LIVE_MAGIC = 0x4556494c; // "LIVE"
inline size_t live_head_bytes(int n_slots) {
    return 64 + (4 * (size_t)n_slots + 63) / 64 * 64;
}

/// Hermitian live block V[a][b] (n x n, row-major) of the stations @p st (ascending).
inline void extract(const Layout& L, const int32_t* f, const std::vector<int>& st, cd* V) {
    const int n = (int)st.size();
    for (int a = 0; a < n; ++a)
        for (int b = 0; b <= a; ++b) {
            const size_t k = L.idx(st[a], st[b]);
            const cd v((double)f[k], (double)f[k + 1]);
            V[(size_t)a * n + b] = v;
            V[(size_t)b * n + a] = std::conj(v);
        }
}

inline int32_t to_i32(double x) {
    const double r = std::nearbyint(x);
    if (r > 2147483647.0)
        return 2147483647;
    if (r < -2147483648.0)
        return -2147483647 - 1;
    return (int32_t)r;
}

/// Write the lower triangle of V back into the frame (the diagonal's imaginary part is 0).
inline void writeback(const Layout& L, int32_t* f, const std::vector<int>& st, const cd* V) {
    const int n = (int)st.size();
    for (int a = 0; a < n; ++a)
        for (int b = 0; b <= a; ++b) {
            const size_t k = L.idx(st[a], st[b]);
            const cd v = V[(size_t)a * n + b];
            f[k] = to_i32(v.real());
            f[k + 1] = (a == b) ? 0 : to_i32(v.imag());
        }
}

/// Eight doubles; the projection's blocks are written in these so they compile to whole vector
/// operations (GCC and clang). Read and written through casts of any double* (unaligned,
/// aliasing double), never passed to or returned from a function, so no ABI depends on them.
typedef double v8d __attribute__((vector_size(64), aligned(8), __may_alias__));

/// V <- (I - Q Q^H) V (I - Q Q^H) in place for Hermitian V, Q = k orthonormal columns given
/// row-wise as q[j * n + i] (ProjSubspace's layout). With W = V Q, M = Q^H W and Q^H V = W^H
/// (V Hermitian): V' = V - Q W^H - W Q^H + Q M Q^H = V - Q W^H - (W - Q M) Q^H. Taking
/// U = W - Q M first makes the update two rank-k products, linear in k, ~2 k n^2 complex
/// multiply-adds with the update on the lower triangle (mirrored after).
///
/// The work is done on real and imaginary parts held apart in @p W, padded to whole blocks of
/// eight, each inner step a block of eight outputs kept in registers while a k-loop runs: no
/// reduction in an inner loop, so the compiler has no sums to reorder. The row length is
/// padded one block past n so the rows do not sit a power of two apart (at n = 127 the 1 KB
/// stride put the update's four operands in the same few L1 sets).
inline void project(int n, int k, const cd* q, cd* V, std::vector<cd>& W, std::vector<cd>& M) {
    if (k <= 0)
        return;
    constexpr int B = 8;
    constexpr int G = 5; // blocks of a row of W held at once
    const int np = (n + B - 1) / B * B + B, kp = (k + B - 1) / B * B, nb = kp / B;
    const size_t nk = (size_t)np * kp, nn = (size_t)np * np, kk = (size_t)kp * kp;
    W.resize(5 * nk + nn);
    M.assign(kk, cd(0.0, 0.0));
    double* s = reinterpret_cast<double*>(W.data());
    double *qr = s, *qi = qr + nk;       // Q, [kp][np]
    double *tr = qi + nk, *ti = tr + nk; // Q transposed, [np][kp]
    double *wr = ti + nk, *wi = wr + nk; // W, [np][kp]
    double *xr = wi + nk, *xi = xr + nk; // W transposed, [kp][np]
    double *ur = xi + nk, *ui = ur + nk; // U, [np][kp]
    double *vr = ui + nk, *vi = vr + nn; // V, [np][np]
    double* mr = reinterpret_cast<double*>(M.data());
    double* mi = mr + kk;
    // The blocks read past n and k: those pads must be finite, so they are zeroed.
    for (int i = 0; i < n; ++i)
        for (int j = k; j < kp; ++j)
            tr[(size_t)i * kp + j] = ti[(size_t)i * kp + j] = 0.0;
    for (int j = 0; j < k; ++j)
        for (int c = n; c < np; ++c)
            qr[(size_t)j * np + c] = qi[(size_t)j * np + c] = xr[(size_t)j * np + c] =
                xi[(size_t)j * np + c] = 0.0;
    for (int i = 0; i < n; ++i)
        for (int c = n; c < np; ++c)
            vr[(size_t)i * np + c] = vi[(size_t)i * np + c] = 0.0;
    for (int j = 0; j < k; ++j)
        for (int i = 0; i < n; ++i) {
            const cd x = q[(size_t)j * n + i];
            qr[(size_t)j * np + i] = tr[(size_t)i * kp + j] = x.real();
            qi[(size_t)j * np + i] = ti[(size_t)i * kp + j] = x.imag();
        }
    for (int i = 0; i < n; ++i)
        for (int c = 0; c < n; ++c) {
            vr[(size_t)i * np + c] = V[(size_t)i * n + c].real();
            vi[(size_t)i * np + c] = V[(size_t)i * n + c].imag();
        }
    // W = V Q, up to G blocks of a row of W in registers while the row of V streams past
    for (int i = 0; i < n; ++i)
        for (int g0 = 0; g0 < nb; g0 += G) {
            const int ng = std::min(G, nb - g0);
            v8d ar[G] = {}, ai[G] = {};
            for (int c = 0; c < n; ++c) {
                const double a = vr[(size_t)i * np + c], b = vi[(size_t)i * np + c];
                const double* tc = tr + (size_t)c * kp + g0 * B;
                const double* sc = ti + (size_t)c * kp + g0 * B;
                for (int t = 0; t < ng; ++t) {
                    const v8d x = *(const v8d*)(tc + t * B), y = *(const v8d*)(sc + t * B);
                    ar[t] += a * x - b * y;
                    ai[t] += a * y + b * x;
                }
            }
            for (int t = 0; t < ng; ++t) {
                *(v8d*)(wr + (size_t)i * kp + (g0 + t) * B) = ar[t];
                *(v8d*)(wi + (size_t)i * kp + (g0 + t) * B) = ai[t];
            }
        }
    // M = Q^H W, row by row
    for (int i = 0; i < n; ++i)
        for (int a = 0; a < k; ++a) {
            const double qa = tr[(size_t)i * kp + a], qb = ti[(size_t)i * kp + a];
            for (int b0 = 0; b0 < kp; b0 += B) {
                const v8d w1 = *(const v8d*)(wr + (size_t)i * kp + b0),
                          w2 = *(const v8d*)(wi + (size_t)i * kp + b0);
                *(v8d*)(mr + (size_t)a * kp + b0) =
                    *(const v8d*)(mr + (size_t)a * kp + b0) + qa * w1 + qb * w2;
                *(v8d*)(mi + (size_t)a * kp + b0) =
                    *(const v8d*)(mi + (size_t)a * kp + b0) + qa * w2 - qb * w1;
            }
        }
    // U = W - Q M
    for (int i = 0; i < n; ++i)
        for (int b0 = 0; b0 < kp; b0 += B) {
            v8d sr = *(const v8d*)(wr + (size_t)i * kp + b0),
                si = *(const v8d*)(wi + (size_t)i * kp + b0);
            for (int l = 0; l < k; ++l) {
                const double a = tr[(size_t)i * kp + l], c = ti[(size_t)i * kp + l];
                const v8d m1 = *(const v8d*)(mr + (size_t)l * kp + b0),
                          m2 = *(const v8d*)(mi + (size_t)l * kp + b0);
                sr -= a * m1 - c * m2;
                si -= a * m2 + c * m1;
            }
            *(v8d*)(ur + (size_t)i * kp + b0) = sr;
            *(v8d*)(ui + (size_t)i * kp + b0) = si;
        }
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < k; ++j) {
            xr[(size_t)j * np + i] = wr[(size_t)i * kp + j];
            xi[(size_t)j * np + i] = wi[(size_t)i * kp + j];
        }
    // V'_ic = V_ic - sum_j q_ji conj(W_cj) - sum_j U_ij conj(q_jc), blocks of c reaching c <= i
    for (int c0 = 0; c0 < n; c0 += B)
        for (int i = c0; i < n; ++i) {
            v8d sr = *(const v8d*)(vr + (size_t)i * np + c0),
                si = *(const v8d*)(vi + (size_t)i * np + c0);
            for (int j = 0; j < k; ++j) {
                const double ar = tr[(size_t)i * kp + j], ai = ti[(size_t)i * kp + j];
                const double br = ur[(size_t)i * kp + j], bi = ui[(size_t)i * kp + j];
                const v8d x1 = *(const v8d*)(xr + (size_t)j * np + c0),
                          x2 = *(const v8d*)(xi + (size_t)j * np + c0);
                const v8d q1 = *(const v8d*)(qr + (size_t)j * np + c0),
                          q2 = *(const v8d*)(qi + (size_t)j * np + c0);
                sr -= ar * x1 + ai * x2 + br * q1 + bi * q2;
                si -= ai * x1 - ar * x2 + bi * q1 - br * q2;
            }
            *(v8d*)(vr + (size_t)i * np + c0) = sr;
            *(v8d*)(vi + (size_t)i * np + c0) = si;
        }
    for (int i = 0; i < n; ++i) {
        for (int c = 0; c <= i; ++c)
            V[(size_t)i * n + c] = cd(vr[(size_t)i * np + c], vi[(size_t)i * np + c]);
        for (int c = 0; c < i; ++c)
            V[(size_t)c * n + i] = std::conj(V[(size_t)i * n + c]);
    }
}

/// Round each of @p len entries to complex<float>, the basis record's precision, so that the
/// record holds exactly the basis applied.
inline void round_to_float(cd* q, size_t len) {
    for (size_t i = 0; i < len; ++i)
        q[i] = cd(std::complex<float>(q[i]));
}

/// V <- V + sign N for the noise model N of one channel on the stations axis: diag(d), and per
/// pair p = (a, b) s_p at V[a][b] and conj(s_p) at V[b][a]. With N subtracted before project()
/// and added after, the block becomes (I - Q Q^H) (V - N) (I - Q Q^H) + N.
inline void model_add(int n, int n_pairs, const int32_t* pairs, const double* d, const cd* s,
                      double sign, cd* V) {
    for (int a = 0; a < n; ++a)
        V[(size_t)a * n + a] += sign * d[a];
    for (int p = 0; p < n_pairs; ++p) {
        const int a = pairs[2 * p], b = pairs[2 * p + 1];
        V[(size_t)a * n + b] += sign * s[p];
        V[(size_t)b * n + a] += sign * std::conj(s[p]);
    }
}

/// One step of the noise model's estimate from the block it was applied to, Y = P (V - N) P + N
/// with P = I - Q Q^H for the @p k rows of @p q. E[Y] = N + P (E[V] - N) P, so each entry of N
/// moves toward Y by @p alpha over the projector's weight on it (P_aa P_bb); the fixed point is
/// E[Y] = N on the model's entries, i.e. N = E[V] there. An input the basis nearly removes
/// (P_aa < 0.2) says little about its own noise and keeps its estimate. @p pd is scratch.
inline void model_update(int n, int k, const cd* q, int n_pairs, const int32_t* pairs, const cd* Y,
                         double alpha, double* d, cd* s, std::vector<double>& pd) {
    pd.assign(n, 1.0);
    for (int j = 0; j < k; ++j)
        for (int a = 0; a < n; ++a)
            pd[a] -= std::norm(q[(size_t)j * n + a]);
    for (int a = 0; a < n; ++a)
        if (pd[a] >= 0.2)
            d[a] += alpha * (Y[(size_t)a * n + a].real() - d[a]) / (pd[a] * pd[a]);
    for (int p = 0; p < n_pairs; ++p) {
        const int a = pairs[2 * p], b = pairs[2 * p + 1];
        if (pd[a] >= 0.2 && pd[b] >= 0.2)
            s[p] += alpha * (Y[(size_t)a * n + b] - s[p]) / (pd[a] * pd[b]);
    }
}

/// The products between the stations @p st and the inputs @p ot outside them, as X[a][o] =
/// V(st[a], ot[o]) (n x n_o, row-major).
inline void extract_cross(const Layout& L, const int32_t* f, const std::vector<int>& st,
                          const std::vector<int>& ot, cd* X) {
    const int n = (int)st.size(), n_o = (int)ot.size();
    for (int a = 0; a < n; ++a)
        for (int o = 0; o < n_o; ++o) {
            const bool lower = st[a] > ot[o];
            const size_t k = lower ? L.idx(st[a], ot[o]) : L.idx(ot[o], st[a]);
            const cd v((double)f[k], (double)f[k + 1]);
            X[(size_t)a * n_o + o] = lower ? v : std::conj(v);
        }
}

inline void writeback_cross(const Layout& L, int32_t* f, const std::vector<int>& st,
                            const std::vector<int>& ot, const cd* X) {
    const int n = (int)st.size(), n_o = (int)ot.size();
    for (int a = 0; a < n; ++a)
        for (int o = 0; o < n_o; ++o) {
            const bool lower = st[a] > ot[o];
            const size_t k = lower ? L.idx(st[a], ot[o]) : L.idx(ot[o], st[a]);
            const cd v = lower ? X[(size_t)a * n_o + o] : std::conj(X[(size_t)a * n_o + o]);
            f[k] = to_i32(v.real());
            f[k + 1] = to_i32(v.imag());
        }
}

/// X <- (I - Q Q^H) X for the station side of the cross products, so that with project() on the
/// station block the frame is M V M^H, M = (I - Q Q^H) on the stations and the identity on the
/// rest: the projection of the station voltages alone.
inline void project_cross(int n, int n_o, int k, const cd* q, cd* X, std::vector<cd>& Y) {
    if (k <= 0 || n_o <= 0)
        return;
    Y.assign((size_t)k * n_o, cd(0.0, 0.0));
    for (int j = 0; j < k; ++j) {
        const cd* qj = q + (size_t)j * n;
        cd* Yj = Y.data() + (size_t)j * n_o;
        for (int a = 0; a < n; ++a) {
            const cd c = std::conj(qj[a]);
            const cd* Xa = X + (size_t)a * n_o;
            for (int o = 0; o < n_o; ++o)
                Yj[o] += c * Xa[o];
        }
    }
    for (int j = 0; j < k; ++j) {
        const cd* qj = q + (size_t)j * n;
        const cd* Yj = Y.data() + (size_t)j * n_o;
        for (int a = 0; a < n; ++a) {
            cd* Xa = X + (size_t)a * n_o;
            for (int o = 0; o < n_o; ++o)
                Xa[o] -= qj[a] * Yj[o];
        }
    }
}
/// Mean of the diagonal (the live autos), the stage's power unit for its thresholds.
inline double mean_auto(int n, const cd* V) {
    double s = 0.0;
    for (int i = 0; i < n; ++i)
        s += V[(size_t)i * n + i].real();
    return n > 0 ? s / n : 0.0;
}

/// A fixed, generic start for row @p j of a tracked subspace (no exact zero overlap with any
/// direction a block can hold).
inline cd rank_seed(int j, int i) {
    const double x = (i + 1) * (j + 1) * 0.6180339887498949;
    return std::polar(1.0, 2.0 * M_PI * (x - std::floor(x)));
}

/// Orthonormalise the m rows of @p U ([m][n]) in place, modified Gram-Schmidt; a row that
/// vanishes is replaced by its seed and orthonormalised again.
inline void rank_orth(int n, int m, cd* U) {
    for (int j = 0; j < m; ++j) {
        cd* u = U + (size_t)j * n;
        for (int pass = 0; pass < 2; ++pass) {
            double e0 = 0.0;
            for (int i = 0; i < n; ++i)
                e0 += std::norm(u[i]);
            for (int l = 0; l < j; ++l) {
                const cd* w = U + (size_t)l * n;
                cd s(0.0, 0.0);
                for (int i = 0; i < n; ++i)
                    s += std::conj(w[i]) * u[i];
                for (int i = 0; i < n; ++i)
                    u[i] -= w[i] * s;
            }
            double e = 0.0;
            for (int i = 0; i < n; ++i)
                e += std::norm(u[i]);
            if (e > 1e-24 * e0 && e > 0.0) {
                const double inv = 1.0 / std::sqrt(e);
                for (int i = 0; i < n; ++i)
                    u[i] *= inv;
                break;
            }
            for (int i = 0; i < n; ++i)
                u[i] = rank_seed(j + pass + 1, i);
        }
    }
}

/// #229: the Hermitian block's dominant m-dimensional subspace, tracked by one step of subspace
/// iteration per call. @p Un holds the iterate ([m][n]; rank_orth of seeds to start). The step
/// moves it to @p Uk, sets S = Uk^H V Uk ([m][m], row-major: the block in that subspace), and
/// leaves orth(V Uk) in @p Un for the next call, so a source that persists is resolved within a
/// few calls. V u is accumulated along V's rows as conj(V(c, i)) u_c (V is Hermitian): an axpy
/// per row, no reduction.
inline void rank_step(int n, int m, const cd* V, cd* Uk, cd* Un, cd* S, std::vector<double>& Y) {
    std::copy(Un, Un + (size_t)m * n, Uk);
    Y.assign((size_t)2 * m * n, 0.0);
    double* yr = Y.data();
    double* yi = yr + (size_t)m * n;
    for (int c = 0; c < n; ++c) {
        const cd* row = V + (size_t)c * n;
        for (int j = 0; j < m; ++j) {
            const double ur = Uk[(size_t)j * n + c].real(), ui = Uk[(size_t)j * n + c].imag();
            double* pr = yr + (size_t)j * n;
            double* pi = yi + (size_t)j * n;
            for (int i = 0; i < n; ++i) {
                const double vr = row[i].real(), vi = row[i].imag();
                pr[i] += vr * ur + vi * ui;
                pi[i] += vr * ui - vi * ur;
            }
        }
    }
    for (int a = 0; a < m; ++a)
        for (int b = 0; b < m; ++b) {
            double sr = 0.0, si = 0.0;
            for (int i = 0; i < n; ++i) {
                const cd u = Uk[(size_t)a * n + i];
                const double y1 = yr[(size_t)b * n + i], y2 = yi[(size_t)b * n + i];
                sr += u.real() * y1 + u.imag() * y2;
                si += u.real() * y2 - u.imag() * y1;
            }
            S[(size_t)a * m + b] = cd(sr, si);
        }
    for (int j = 0; j < m; ++j)
        for (int i = 0; i < n; ++i)
            Un[(size_t)j * n + i] = cd(yr[(size_t)j * n + i], yi[(size_t)j * n + i]);
    rank_orth(n, m, Un);
}

/// The largest diagonal of S: once the subspace has settled, the block's top eigenvalue.
inline double rank_top(int m, const cd* S) {
    double t = 0.0;
    for (int j = 0; j < m; ++j)
        t = std::max(t, S[(size_t)j * m + j].real());
    return t;
}

/// The power of the block that the direction @p q explains within the tracked subspace:
/// a^H S a with a = Uk^H q / |q| (0 for a zero q). For a lane on a bright source this is
/// ~ lambda |q^H u|^2, so of two lanes on the same source the better-aimed ranks first.
inline double rank_key(int n, int m, const cd* Uk, const cd* S, const cd* q) {
    constexpr int M_MAX = 8;
    if (m > M_MAX)
        return 0.0;
    double e = 0.0;
    for (int i = 0; i < n; ++i)
        e += std::norm(q[i]);
    if (!(e > 0.0))
        return 0.0;
    cd a[M_MAX];
    for (int j = 0; j < m; ++j) {
        double sr = 0.0, si = 0.0;
        for (int i = 0; i < n; ++i) {
            const cd u = Uk[(size_t)j * n + i];
            sr += u.real() * q[i].real() + u.imag() * q[i].imag();
            si += u.real() * q[i].imag() - u.imag() * q[i].real();
        }
        a[j] = cd(sr, si);
    }
    double r = 0.0;
    for (int x = 0; x < m; ++x)
        for (int y = 0; y < m; ++y)
            r += (std::conj(a[x]) * S[(size_t)x * m + y] * a[y]).real();
    return r / e;
}

} // namespace gnss_n2proj

#endif
