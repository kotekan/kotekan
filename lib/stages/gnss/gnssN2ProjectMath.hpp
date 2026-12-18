/**
 * @file
 * @brief The arithmetic of GnssN2Project, header-only and independent of the stage: the n2k
 *        blocked lower-triangular layout, the live-block extraction and write-back, the
 *        rank-k projection V' = (I - Q Q^H) V (I - Q Q^H), and the in-channel lane measurement.
 */
#ifndef GNSS_N2_PROJECT_MATH_HPP
#define GNSS_N2_PROJECT_MATH_HPP

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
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

/// The word offset of every entry extract() reads, the lower triangle row by row: fixed for a
/// layout and its stations, so the stage builds it once.
inline std::vector<uint32_t> extract_table(const Layout& L, const std::vector<int>& st) {
    std::vector<uint32_t> tab;
    tab.reserve(st.size() * (st.size() + 1) / 2);
    for (size_t a = 0; a < st.size(); ++a)
        for (size_t b = 0; b <= a; ++b)
            tab.push_back((uint32_t)L.idx(st[a], st[b]));
    return tab;
}

/// extract() with the offsets from extract_table() (@p n stations).
inline void extract(const uint32_t* tab, const int32_t* f, int n, cd* V) {
    for (int a = 0; a < n; ++a) {
        cd* row = V + (size_t)a * n;
        for (int b = 0; b <= a; ++b) {
            const uint32_t k = *tab++;
            row[b] = cd((double)f[k], (double)f[k + 1]);
        }
    }
    // from b = a: extract() leaves the conjugate on the diagonal too (its imaginary part is 0)
    for (int a = 0; a < n; ++a)
        for (int b = a; b < n; ++b)
            V[(size_t)a * n + b] = std::conj(V[(size_t)b * n + a]);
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

/// deflate_rows' pass over @p NB rows: their coefficients q_l^H x from one sweep of x = (r, i),
/// then one update of x.
template<int NB>
inline void deflate_block(int len, size_t stride, const double* qr, const double* qi, double* r,
                          double* i) {
    constexpr int B = 8;
    const int lv = len / B * B;
    v8d sr[NB] = {}, si[NB] = {};
    for (int c = 0; c < lv; c += B) {
        const v8d u = *(const v8d*)(r + c), w = *(const v8d*)(i + c);
        for (int t = 0; t < NB; ++t) {
            const v8d x = *(const v8d*)(qr + t * stride + c),
                      y = *(const v8d*)(qi + t * stride + c);
            sr[t] += x * u + y * w;
            si[t] += x * w - y * u;
        }
    }
    double dr[NB], di[NB];
    for (int t = 0; t < NB; ++t) {
        const double* a = qr + t * stride;
        const double* b = qi + t * stride;
        dr[t] = di[t] = 0.0;
        for (int e = 0; e < B; ++e) {
            dr[t] += sr[t][e];
            di[t] += si[t][e];
        }
        for (int c = lv; c < len; ++c) {
            dr[t] += a[c] * r[c] + b[c] * i[c];
            di[t] += a[c] * i[c] - b[c] * r[c];
        }
    }
    for (int c = 0; c < lv; c += B) {
        v8d u = *(const v8d*)(r + c), w = *(const v8d*)(i + c);
        for (int t = 0; t < NB; ++t) {
            const v8d x = *(const v8d*)(qr + t * stride + c),
                      y = *(const v8d*)(qi + t * stride + c);
            u -= x * dr[t] - y * di[t];
            w -= x * di[t] + y * dr[t];
        }
        *(v8d*)(r + c) = u;
        *(v8d*)(i + c) = w;
    }
    for (int c = lv; c < len; ++c)
        for (int t = 0; t < NB; ++t) {
            const double x = qr[t * stride + c], y = qi[t * stride + c];
            r[c] -= x * dr[t] - y * di[t];
            i[c] -= x * di[t] + y * dr[t];
        }
}

/// x -= sum_l q_l (q_l^H x) for x = (r, i) [len] and the @p m ORTHONORMAL rows (qr, qi)
/// [m][stride], real and imaginary parts apart: Gram-Schmidt's step against a basis. Four rows a
/// pass (classical within the four, modified from pass to pass: the same to rounding for
/// orthonormal rows), each pass whole blocks of eight with the sums kept in registers, so there
/// is no reduction for the compiler to keep in order and no dependence from one row to the next.
inline void deflate_rows(int len, int m, size_t stride, const double* qr, const double* qi,
                         double* r, double* i) {
    int l = 0;
    for (; l + 4 <= m; l += 4)
        deflate_block<4>(len, stride, qr + l * stride, qi + l * stride, r, i);
    for (; l < m; ++l)
        deflate_block<1>(len, stride, qr + l * stride, qi + l * stride, r, i);
}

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

/// lane_inchannel (GnssN2Project): a transferred lane measured again in its own channel, from the
/// cross-hand products of Rs = V - N, the block less its noise model (taua_gate.py's z8a3,
/// fixtures/lane_refine_1203). A satellite is circularly polarised, so its X and Y voltages are
/// fully correlated; the sky is nearly unpolarised and the receivers' noise is not correlated
/// between the two, so Rs[X][Y] holds the satellites and little else. The blocks are held with
/// real and imaginary parts apart so that the products with them vectorise.
struct XhandBlocks {
    std::vector<int> xi, yi; ///< the X and Y positions on the stations axis (set by the caller)
    double ns = 0.0;         ///< samples per integration (set by the caller)
    std::vector<double> xyr, xyi; ///< Rs[X][Y], [nx][ny]
    std::vector<double> yxr, yxi; ///< Rs[Y][X], [ny][nx]
    std::vector<double> xxr, xxi; ///< Rs[X][X]
    std::vector<double> yyr, yyi; ///< Rs[Y][Y]
    std::vector<double> ndx, ndy; ///< |N_aa| on X and on Y
    std::vector<int> at;          ///< scratch
    double mu = 0.0;              ///< the single-frame noise edge, 2 mean |N_aa| sqrt(n / ns)
};

/// orth_rows' threshold when GnssN2Project rebuilds a basis from measured lanes: a lane with less
/// of its energy outside the span so far is inside it (refine_test.py orth()'s cut at 1e-9 of the
/// largest singular value, squared).
constexpr double XHAND_ORTH_MIN = 1e-18;

/// M[a][b] = V[r[a]][c[b]] for V n x n, parts apart.
inline void xhand_gather(int n, const cd* V, const std::vector<int>& r, const std::vector<int>& c,
                         std::vector<double>& mr, std::vector<double>& mi) {
    const size_t nc = c.size();
    mr.resize(r.size() * nc);
    mi.resize(r.size() * nc);
    for (size_t a = 0; a < r.size(); ++a) {
        const cd* row = V + (size_t)r[a] * n;
        for (size_t b = 0; b < nc; ++b) {
            mr[a * nc + b] = row[c[b]].real();
            mi[a * nc + b] = row[c[b]].imag();
        }
    }
}

/// M[k] -= x, parts apart.
inline void xhand_sub(std::vector<double>& mr, std::vector<double>& mi, size_t k, cd x) {
    mr[k] -= x.real();
    mi[k] -= x.imag();
}

/// Fill @p B from the block @p V (n x n) less its noise model (@p d, @p pairs, @p s, as
/// model_add). B.xi and B.yi together must hold every station once.
inline void xhand_blocks(int n, const cd* V, const double* d, int n_pairs, const int32_t* pairs,
                         const cd* s, XhandBlocks& B) {
    const int nx = (int)B.xi.size(), ny = (int)B.yi.size();
    xhand_gather(n, V, B.xi, B.yi, B.xyr, B.xyi);
    xhand_gather(n, V, B.yi, B.xi, B.yxr, B.yxi);
    xhand_gather(n, V, B.xi, B.xi, B.xxr, B.xxi);
    xhand_gather(n, V, B.yi, B.yi, B.yyr, B.yyi);
    // Each station's place in its half: +1 + i on X, -1 - i on Y
    B.at.assign(n, 0);
    for (int a = 0; a < nx; ++a)
        B.at[B.xi[a]] = 1 + a;
    for (int a = 0; a < ny; ++a)
        B.at[B.yi[a]] = -1 - a;
    double m = 0.0;
    B.ndx.resize(nx);
    B.ndy.resize(ny);
    for (int a = 0; a < nx; ++a) {
        B.xxr[(size_t)a * nx + a] -= d[B.xi[a]];
        m += B.ndx[a] = std::fabs(d[B.xi[a]]);
    }
    for (int a = 0; a < ny; ++a) {
        B.yyr[(size_t)a * ny + a] -= d[B.yi[a]];
        m += B.ndy[a] = std::fabs(d[B.yi[a]]);
    }
    // N[a][b] = s_p, N[b][a] = conj(s_p), wherever a and b fall
    for (int p = 0; p < n_pairs; ++p) {
        int ia = B.at[pairs[2 * p]], ib = B.at[pairs[2 * p + 1]];
        cd sp = s[p];
        if (ia == 0 || ib == 0)
            continue;
        if (ia < 0 && ib > 0) { // keep X first: the entry (b, a) holds conj(s_p)
            std::swap(ia, ib);
            sp = std::conj(sp);
        }
        const size_t i = (size_t)std::abs(ia) - 1, j = (size_t)std::abs(ib) - 1;
        if (ia > 0 && ib > 0) {
            xhand_sub(B.xxr, B.xxi, i * nx + j, sp);
            xhand_sub(B.xxr, B.xxi, j * nx + i, std::conj(sp));
        } else if (ia < 0 && ib < 0) {
            xhand_sub(B.yyr, B.yyi, i * ny + j, sp);
            xhand_sub(B.yyr, B.yyi, j * ny + i, std::conj(sp));
        } else {
            xhand_sub(B.xyr, B.xyi, i * ny + j, sp);
            xhand_sub(B.yxr, B.yxi, j * nx + i, std::conj(sp));
        }
    }
    // refine_test.py fit(): mu = 2 mean(nd) sqrt(n / NS)
    B.mu = n > 0 && B.ns > 0.0 ? 2.0 * (m / n) * std::sqrt(n / B.ns) : 0.0;
}

/// lane_inchannel_memory_s: the exponential running mean of a channel's blocks, the newest
/// taking weight @p a. @p B holds this integration's blocks (xhand_blocks); @p M the mean so far,
/// with M.ns the sum of its weights squared (an empty @p M starts one). On return @p B holds the
/// mean, B.ns the samples behind it (ns over that sum: ns (2 - a) / a once settled) and B.mu its
/// noise edge (fixtures/lane_refine_1203 mem_test.py, blind_test.py).
inline void xhand_blocks_mean(XhandBlocks& B, XhandBlocks& M, double a) {
    std::vector<double>* b[] = {&B.xyr, &B.xyi, &B.yxr, &B.yxi, &B.xxr,
                                &B.xxi, &B.yyr, &B.yyi, &B.ndx, &B.ndy};
    std::vector<double>* m[] = {&M.xyr, &M.xyi, &M.yxr, &M.yxi, &M.xxr,
                                &M.xxi, &M.yyr, &M.yyi, &M.ndx, &M.ndy};
    bool start = false;
    for (int i = 0; i < 10; ++i)
        start = start || m[i]->size() != b[i]->size();
    M.ns = start ? 1.0 : (1.0 - a) * (1.0 - a) * M.ns + a * a;
    for (int i = 0; i < 10; ++i) {
        if (start) {
            *m[i] = *b[i];
            continue;
        }
        double* mp = m[i]->data();
        double* bp = b[i]->data();
        for (size_t e = 0; e < b[i]->size(); ++e) {
            mp[e] += a * (bp[e] - mp[e]);
            bp[e] = mp[e];
        }
    }
    B.ns /= M.ns;
    double s = 0.0;
    for (double x : B.ndx)
        s += x;
    for (double x : B.ndy)
        s += x;
    const int n = (int)(B.ndx.size() + B.ndy.size());
    B.mu = n > 0 && B.ns > 0.0 ? 2.0 * (s / n) * std::sqrt(n / B.ns) : 0.0;
}

/// out = M^H c for M [rows][cols], parts apart, accumulated four rows at a time as axpys (no
/// reduction in the inner loop). Rs is Hermitian, so each product with one of its blocks is one
/// of these.
inline void xhand_mhv(int rows, int cols, const double* mr, const double* mi, const double* cr,
                      const double* ci, double* __restrict outr, double* __restrict outi) {
    std::fill(outr, outr + cols, 0.0);
    std::fill(outi, outi + cols, 0.0);
    int r = 0;
    for (; r + 4 <= rows; r += 4) {
        const double a0 = cr[r], b0 = ci[r], a1 = cr[r + 1], b1 = ci[r + 1];
        const double a2 = cr[r + 2], b2 = ci[r + 2], a3 = cr[r + 3], b3 = ci[r + 3];
        const double* __restrict p0 = mr + (size_t)r * cols;
        const double* __restrict q0 = mi + (size_t)r * cols;
        const double* __restrict p1 = p0 + cols;
        const double* __restrict q1 = q0 + cols;
        const double* __restrict p2 = p1 + cols;
        const double* __restrict q2 = q1 + cols;
        const double* __restrict p3 = p2 + cols;
        const double* __restrict q3 = q2 + cols;
        for (int c = 0; c < cols; ++c) {
            outr[c] += p0[c] * a0 + q0[c] * b0 + p1[c] * a1 + q1[c] * b1 + p2[c] * a2 + q2[c] * b2
                       + p3[c] * a3 + q3[c] * b3;
            outi[c] += p0[c] * b0 - q0[c] * a0 + p1[c] * b1 - q1[c] * a1 + p2[c] * b2 - q2[c] * a2
                       + p3[c] * b3 - q3[c] * a3;
        }
    }
    for (; r < rows; ++r) {
        const double a = cr[r], b = ci[r];
        const double* __restrict p = mr + (size_t)r * cols;
        const double* __restrict q = mi + (size_t)r * cols;
        for (int c = 0; c < cols; ++c) {
            outr[c] += p[c] * a + q[c] * b;
            outi[c] += p[c] * b - q[c] * a;
        }
    }
}

/// sum conj(x) y over @p len entries, parts apart.
inline cd xhand_dot(int len, const double* xr, const double* xi, const double* yr,
                    const double* yi) {
    constexpr int B = 8;
    const int lv = len / B * B;
    v8d vr = {}, vi = {};
    for (int c = 0; c < lv; c += B) {
        const v8d a = *(const v8d*)(xr + c), b = *(const v8d*)(xi + c);
        const v8d u = *(const v8d*)(yr + c), w = *(const v8d*)(yi + c);
        vr += a * u + b * w;
        vi += a * w - b * u;
    }
    double sr = 0.0, si = 0.0;
    for (int e = 0; e < B; ++e) {
        sr += vr[e];
        si += vi[e];
    }
    for (int i = lv; i < len; ++i) {
        sr += xr[i] * yr[i] + xi[i] * yi[i];
        si += xr[i] * yi[i] - xi[i] * yr[i];
    }
    return cd(sr, si);
}

/// One lane's state from xhand_z to xhand_update.
struct XhandLane {
    std::vector<double> vxr, vxi, vyr, vyi; ///< the lane on X and on Y
    std::vector<double> lxr, lxi, lyr, lyi; ///< Rs[X][Y] v_Y and Rs[Y][X] v_X
    std::vector<double> tr, ti;             ///< scratch
    cd px;                                  ///< v_X^H Rs[X][Y] v_Y
};

/// The gate statistic of lane @p v ([n], any norm): z = |v_X^H Rs[X][Y] v_Y| / sigma, with
/// sigma^2 = (sum_X |N_aa| |v_a|^2) (sum_Y |N_aa| |v_a|^2) / ns the thermal variance of that
/// number. The unpolarised sky reaches it only through the X-Y leak. Keeps in @p L what
/// xhand_update needs.
inline double xhand_z(const XhandBlocks& B, const cd* v, XhandLane& L) {
    const int nx = (int)B.xi.size(), ny = (int)B.yi.size();
    L.vxr.resize(nx);
    L.vxi.resize(nx);
    L.vyr.resize(ny);
    L.vyi.resize(ny);
    L.lxr.resize(nx);
    L.lxi.resize(nx);
    double sx = 0.0, sy = 0.0;
    for (int a = 0; a < nx; ++a) {
        const cd x = v[B.xi[a]];
        L.vxr[a] = x.real();
        L.vxi[a] = x.imag();
        sx += B.ndx[a] * std::norm(x);
    }
    for (int a = 0; a < ny; ++a) {
        const cd x = v[B.yi[a]];
        L.vyr[a] = x.real();
        L.vyi[a] = x.imag();
        sy += B.ndy[a] * std::norm(x);
    }
    // l_X = Rs[X][Y] v_Y = Rs[Y][X]^H v_Y
    xhand_mhv(ny, nx, B.yxr.data(), B.yxi.data(), L.vyr.data(), L.vyi.data(), L.lxr.data(),
              L.lxi.data());
    L.px = xhand_dot(nx, L.vxr.data(), L.vxi.data(), L.lxr.data(), L.lxi.data());
    return std::abs(L.px) / std::max(std::sqrt(sx * sy / B.ns), 1e-30);
}

/// The top eigenvector (u0, u1), unit norm, of the Hermitian [[a, b], [conj b, c]].
inline void top_eig2(double a, cd b, double c, cd& u0, cd& u1) {
    const double h = std::sqrt(0.25 * (a - c) * (a - c) + std::norm(b));
    // (lambda - c, conj b) and (b, lambda - a) both solve it; the larger is the better conditioned.
    if (a >= c) {
        u0 = cd(0.5 * (a - c) + h, 0.0);
        u1 = std::conj(b);
    } else {
        u0 = b;
        u1 = cd(0.5 * (c - a) + h, 0.0);
    }
    const double e = std::sqrt(std::norm(u0) + std::norm(u1));
    if (e > 0.0) {
        u0 /= e;
        u1 /= e;
    } else {
        u0 = 1.0;
        u1 = 0.0;
    }
}

/// lane_inchannel's successive measurement: the halves of the lanes already measured in a channel,
/// per polarisation, as orthonormal rows (parts apart), so that a later lane is measured in their
/// complement and cannot be drawn to a brighter neighbour's direction.
struct XhandDefl {
    int mx = 0, my = 0;         ///< rows held on X and on Y
    std::vector<double> xr, xi; ///< [mx][nx]
    std::vector<double> yr, yi; ///< [my][ny]
    void clear() {
        mx = my = 0;
    }
};

/// (r, i) -= sum_l q_l (q_l^H (r, i)) over the @p m orthonormal rows (qr, qi) [m][len], parts
/// apart.
inline void xhand_deflate(int len, int m, const double* qr, const double* qi, double* r,
                          double* i) {
    deflate_rows(len, m, (size_t)len, qr, qi, r, i);
}

/// Append the half (hr, hi) [len] of a measured lane as a row, after taking it off the rows there
/// (it was measured in their complement, so this only cleans rounding) and normalising; false,
/// nothing added, if less than 1e-24 of a unit is left.
inline bool xhand_defl_add(int len, int& m, std::vector<double>& qr, std::vector<double>& qi,
                           const double* hr, const double* hi) {
    qr.resize((size_t)(m + 1) * len);
    qi.resize((size_t)(m + 1) * len);
    double* r = qr.data() + (size_t)m * len;
    double* i = qi.data() + (size_t)m * len;
    std::copy(hr, hr + len, r);
    std::copy(hi, hi + len, i);
    xhand_deflate(len, m, qr.data(), qi.data(), r, i);
    double e = 0.0;
    for (int t = 0; t < len; ++t)
        e += r[t] * r[t] + i[t] * i[t];
    if (!(e > 1e-24))
        return false;
    const double inv = 1.0 / std::sqrt(e);
    for (int t = 0; t < len; ++t) {
        r[t] *= inv;
        i[t] *= inv;
    }
    ++m;
    return true;
}

/// The lane measured from the cross-hand products, after xhand_z(B, v, L) (xpol_test.py xlanes,
/// one column): l_X = Rs[X][Y] v_Y and l_Y = Rs[Y][X] v_X, each plus @p anchor / sqrt(2) times
/// v's own half turned to the phase of v_X^H l_X (v_Y^H l_Y), so that a lane with little behind
/// it stays near the carried one. The halves are then weighted by the top eigenvector w of
/// B^H Rs B w = lambda B^H B w, B = [l_X 0; 0 l_Y]: the X/Y ratio and phase that capture the most
/// power in the block. Writes the unit-norm lane B w into @p out ([n]); false, @p out untouched,
/// if one half vanishes (|l|^2 <= 1e-12 of the other's). With @p defl, l_Y is taken off its Y rows
/// (xhand_successive: v and l_X are already in the complement), so the lane is measured on
/// P Rs P, P the projector off the rows; B lies in P's range, so B^H P Rs P B = B^H Rs B.
inline bool xhand_update(const XhandBlocks& B, double anchor, XhandLane& L, cd* out,
                         const XhandDefl* defl = nullptr) {
    const int nx = (int)B.xi.size(), ny = (int)B.yi.size();
    L.lyr.resize(ny);
    L.lyi.resize(ny);
    L.tr.resize(std::max(nx, ny));
    L.ti.resize(std::max(nx, ny));
    // l_Y = Rs[Y][X] v_X = Rs[X][Y]^H v_X
    xhand_mhv(nx, ny, B.xyr.data(), B.xyi.data(), L.vxr.data(), L.vxi.data(), L.lyr.data(),
              L.lyi.data());
    if (defl)
        xhand_deflate(ny, defl->my, defl->yr.data(), defl->yi.data(), L.lyr.data(), L.lyi.data());
    const cd py = xhand_dot(ny, L.vyr.data(), L.vyi.data(), L.lyr.data(), L.lyi.data());
    const double mux = anchor / std::sqrt(2.0);
    const cd ax = mux * (std::abs(L.px) > 0.0 ? L.px / std::abs(L.px) : cd(1.0, 0.0));
    const cd ay = mux * (std::abs(py) > 0.0 ? py / std::abs(py) : cd(1.0, 0.0));
    double g0 = 0.0, g1 = 0.0;
    for (int a = 0; a < nx; ++a) {
        L.lxr[a] += ax.real() * L.vxr[a] - ax.imag() * L.vxi[a];
        L.lxi[a] += ax.real() * L.vxi[a] + ax.imag() * L.vxr[a];
        g0 += L.lxr[a] * L.lxr[a] + L.lxi[a] * L.lxi[a];
    }
    for (int a = 0; a < ny; ++a) {
        L.lyr[a] += ay.real() * L.vyr[a] - ay.imag() * L.vyi[a];
        L.lyi[a] += ay.real() * L.vyi[a] + ay.imag() * L.vyr[a];
        g1 += L.lyr[a] * L.lyr[a] + L.lyi[a] * L.lyi[a];
    }
    if (std::min(g0, g1) <= 1e-12 * std::max(g0, g1))
        return false;
    // B^H Rs B: l_X^H Rs[X][X] l_X, l_X^H Rs[X][Y] l_Y, l_Y^H Rs[Y][Y] l_Y
    double* tr = L.tr.data();
    double* ti = L.ti.data();
    xhand_mhv(nx, nx, B.xxr.data(), B.xxi.data(), L.lxr.data(), L.lxi.data(), tr, ti);
    const double a00 = xhand_dot(nx, L.lxr.data(), L.lxi.data(), tr, ti).real();
    xhand_mhv(ny, nx, B.yxr.data(), B.yxi.data(), L.lyr.data(), L.lyi.data(), tr, ti);
    const cd a01 = xhand_dot(nx, L.lxr.data(), L.lxi.data(), tr, ti);
    xhand_mhv(ny, ny, B.yyr.data(), B.yyi.data(), L.lyr.data(), L.lyi.data(), tr, ti);
    const double a11 = xhand_dot(ny, L.lyr.data(), L.lyi.data(), tr, ti).real();
    // B^H B = diag(g0, g1): the problem in u = diag(sqrt g) w, |u| = 1 (w^H B^H B w = 1)
    cd u0, u1;
    top_eig2(a00 / g0, a01 / std::sqrt(g0 * g1), a11 / g1, u0, u1);
    const cd w0 = u0 / std::sqrt(g0), w1 = u1 / std::sqrt(g1);
    for (int a = 0; a < nx; ++a)
        out[B.xi[a]] = w0 * cd(L.lxr[a], L.lxi[a]);
    for (int a = 0; a < ny; ++a)
        out[B.yi[a]] = w1 * cd(L.lyr[a], L.lyi[a]);
    return true;
}

/// xhand_successive's scratch.
struct XhandSucc {
    XhandDefl d;
    std::vector<int> order;
    std::vector<double> z, hr, hi;
    std::vector<cd> p;
};

/// lane_inchannel's step for the @p k lanes of a channel (@p v [k][n], unit norm; @p xfer [k] 1
/// for a transfer): each transfer's gate statistic z on its own pointer (S.z, -1 for the others),
/// then the gated ones (z > @p z_min) measured in order of z, strongest first, each from its
/// pointer taken off the X and Y halves of the lanes measured before it (renormalised), on the
/// block projected off them, its own halves then joining them (fixtures/lane_refine_1203
/// defl_test2.py sz8a3). A faint satellite's lane then cannot be drawn to a brighter neighbour's
/// direction, which the one-step update from each pointer alone allows (the neighbour's power
/// reaches it through the pointer's sidelobe overlap). A lane with an X or Y half of norm below
/// 1e-3 left after the deflation keeps its pointer; one whose update fails (xhand_update false)
/// becomes the deflated pointer. Writes the measured lanes into @p v, 1 into @p up [k] where a lane
/// changed, and returns their count.
inline int xhand_successive(const XhandBlocks& B, double anchor, double z_min, int n, int k,
                            const int32_t* xfer, cd* v, char* up, XhandLane& L, XhandSucc& S) {
    const int nx = (int)B.xi.size(), ny = (int)B.yi.size();
    S.z.assign((size_t)k, -1.0);
    S.order.clear();
    for (int j = 0; j < k; ++j) {
        up[j] = 0;
        if (xfer[j] != 1)
            continue;
        S.z[(size_t)j] = xhand_z(B, v + (size_t)j * n, L);
        if (S.z[(size_t)j] > z_min)
            S.order.push_back(j);
    }
    std::stable_sort(S.order.begin(), S.order.end(),
                     [&S](int a, int b) { return S.z[(size_t)a] > S.z[(size_t)b]; });
    S.d.clear();
    S.p.resize((size_t)n);
    S.hr.resize((size_t)std::max(nx, ny));
    S.hi.resize((size_t)std::max(nx, ny));
    int nu = 0;
    for (int j : S.order) {
        cd* vj = v + (size_t)j * n;
        // the pointer's halves off the rows
        for (int a = 0; a < nx; ++a) {
            S.hr[a] = vj[B.xi[a]].real();
            S.hi[a] = vj[B.xi[a]].imag();
        }
        xhand_deflate(nx, S.d.mx, S.d.xr.data(), S.d.xi.data(), S.hr.data(), S.hi.data());
        double ex = 0.0;
        for (int a = 0; a < nx; ++a) {
            S.p[B.xi[a]] = cd(S.hr[a], S.hi[a]);
            ex += S.hr[a] * S.hr[a] + S.hi[a] * S.hi[a];
        }
        for (int a = 0; a < ny; ++a) {
            S.hr[a] = vj[B.yi[a]].real();
            S.hi[a] = vj[B.yi[a]].imag();
        }
        xhand_deflate(ny, S.d.my, S.d.yr.data(), S.d.yi.data(), S.hr.data(), S.hi.data());
        double ey = 0.0;
        for (int a = 0; a < ny; ++a) {
            S.p[B.yi[a]] = cd(S.hr[a], S.hi[a]);
            ey += S.hr[a] * S.hr[a] + S.hi[a] * S.hi[a];
        }
        if (std::sqrt(ex) < 1e-3 || std::sqrt(ey) < 1e-3)
            continue;
        const double inv = 1.0 / std::sqrt(ex + ey);
        for (int i = 0; i < n; ++i)
            S.p[(size_t)i] *= inv;
        // l_X = Rs[X][Y] p_Y off the X rows (p_X^H l_X is unchanged: p_X is in the complement)
        xhand_z(B, S.p.data(), L);
        xhand_deflate(nx, S.d.mx, S.d.xr.data(), S.d.xi.data(), L.lxr.data(), L.lxi.data());
        if (!xhand_update(B, anchor, L, vj, &S.d))
            std::copy(S.p.begin(), S.p.end(), vj);
        up[j] = 1;
        ++nu;
        // its halves join the rows
        for (int a = 0; a < nx; ++a) {
            S.hr[a] = vj[B.xi[a]].real();
            S.hi[a] = vj[B.xi[a]].imag();
        }
        xhand_defl_add(nx, S.d.mx, S.d.xr, S.d.xi, S.hr.data(), S.hi.data());
        for (int a = 0; a < ny; ++a) {
            S.hr[a] = vj[B.yi[a]].real();
            S.hi[a] = vj[B.yi[a]].imag();
        }
        xhand_defl_add(ny, S.d.my, S.d.yr, S.d.yi, S.hr.data(), S.hi.data());
    }
    return nu;
}

/// xhand_successive_full's state: the projector P = P_h P_f of the measurement, P_h off
/// per-polarisation half rows (XhandDefl d) and P_f off full rows (fr, fi [mf][nx + ny], local
/// order: the X positions of B then its Y positions), plus scratch.
struct XhandSuccFull {
    XhandDefl d;
    int mf = 0;
    std::vector<double> fr, fi;
    std::vector<int> order;
    std::vector<double> z;
    std::vector<double> ar, ai, br, bi, cr, ci, tr, ti, lxr, lxi, lyr, lyi, rr, ri;
};

/// x (local order, parts apart) := P x = P_h (P_f x).
inline void xhand_full_P(const XhandBlocks& B, const XhandSuccFull& S, double* r, double* i) {
    const int nx = (int)B.xi.size(), ny = (int)B.yi.size();
    xhand_deflate(nx + ny, S.mf, S.fr.data(), S.fi.data(), r, i);
    xhand_deflate(nx, S.d.mx, S.d.xr.data(), S.d.xi.data(), r, i);
    xhand_deflate(ny, S.d.my, S.d.yr.data(), S.d.yi.data(), r + nx, i + nx);
}

/// x := P^H x = P_f (P_h x).
inline void xhand_full_Pt(const XhandBlocks& B, const XhandSuccFull& S, double* r, double* i) {
    const int nx = (int)B.xi.size(), ny = (int)B.yi.size();
    xhand_deflate(nx, S.d.mx, S.d.xr.data(), S.d.xi.data(), r, i);
    xhand_deflate(ny, S.d.my, S.d.yr.data(), S.d.yi.data(), r + nx, i + nx);
    xhand_deflate(nx + ny, S.mf, S.fr.data(), S.fi.data(), r, i);
}

/// (yr, yi) = P Rs P^H (xr, xi), local order; @p S's tr / ti / cr / ci are scratch.
inline void xhand_full_Rp(const XhandBlocks& B, XhandSuccFull& S, const double* xr,
                          const double* xi, double* yr, double* yi) {
    const int nx = (int)B.xi.size(), ny = (int)B.yi.size(), m = nx + ny;
    S.cr.assign(xr, xr + m);
    S.ci.assign(xi, xi + m);
    xhand_full_Pt(B, S, S.cr.data(), S.ci.data());
    S.tr.resize((size_t)std::max(nx, ny));
    S.ti.resize((size_t)std::max(nx, ny));
    // y_X = Rs[X][X] c_X + Rs[X][Y] c_Y, y_Y = Rs[Y][X] c_X + Rs[Y][Y] c_Y (each block product as
    // M^H c)
    xhand_mhv(nx, nx, B.xxr.data(), B.xxi.data(), S.cr.data(), S.ci.data(), yr, yi);
    xhand_mhv(ny, nx, B.yxr.data(), B.yxi.data(), S.cr.data() + nx, S.ci.data() + nx, S.tr.data(),
              S.ti.data());
    for (int a = 0; a < nx; ++a) {
        yr[a] += S.tr[a];
        yi[a] += S.ti[a];
    }
    xhand_mhv(nx, ny, B.xyr.data(), B.xyi.data(), S.cr.data(), S.ci.data(), yr + nx, yi + nx);
    xhand_mhv(ny, ny, B.yyr.data(), B.yyi.data(), S.cr.data() + nx, S.ci.data() + nx, S.tr.data(),
              S.ti.data());
    for (int a = 0; a < ny; ++a) {
        yr[nx + a] += S.tr[a];
        yi[nx + a] += S.ti[a];
    }
    xhand_full_P(B, S, yr, yi);
}

/// lane_inchannel's step with whole-vector deflation (lane_inchannel_native_deflate,
/// lane_inchannel_full_deflate): as xhand_successive, but on P Rs P^H with P = P_h P_f, where P_f
/// is off FULL vectors and P_h off per-polarisation halves (fixtures/lane_refine_1203
/// defl_test6.py). With @p native_full the lanes that are not transfers (xfer != 1: native and
/// fleet) are taken out as full vectors first (their own span, one dimension each, which the basis
/// projects). With
/// @p step_full each measured transfer joins P_f as a full vector, else P_h by its halves (two
/// dimensions, of which the basis projects one). The products l_X = (P Rs P^H [0; p_Y])_X and
/// l_Y = (P Rs P^H [p_X; 0])_Y and the X/Y fit on P Rs P^H are formed in full. A lane with an X or
/// Y half of norm below 1e-3 left after the deflation keeps its pointer; one whose fit fails
/// becomes the deflated pointer. Same arguments and results as xhand_successive.
inline int xhand_successive_full(const XhandBlocks& B, double anchor, double z_min, int n, int k,
                                 const int32_t* xfer, cd* v, char* up, XhandLane& L,
                                 XhandSuccFull& S, bool native_full, bool step_full) {
    const int nx = (int)B.xi.size(), ny = (int)B.yi.size(), m = nx + ny;
    S.z.assign((size_t)k, -1.0);
    S.order.clear();
    for (int j = 0; j < k; ++j) {
        up[j] = 0;
        if (xfer[j] != 1)
            continue;
        S.z[(size_t)j] = xhand_z(B, v + (size_t)j * n, L);
        if (S.z[(size_t)j] > z_min)
            S.order.push_back(j);
    }
    std::stable_sort(S.order.begin(), S.order.end(),
                     [&S](int a, int b) { return S.z[(size_t)a] > S.z[(size_t)b]; });
    S.d.clear();
    S.mf = 0;
    S.ar.resize((size_t)m);
    S.ai.resize((size_t)m);
    S.br.resize((size_t)m);
    S.bi.resize((size_t)m);
    S.lxr.resize((size_t)m);
    S.lxi.resize((size_t)m);
    S.lyr.resize((size_t)m);
    S.lyi.resize((size_t)m);
    S.rr.resize((size_t)m);
    S.ri.resize((size_t)m);
    auto to_local = [&](const cd* x, double* r, double* i) {
        for (int a = 0; a < nx; ++a) {
            r[a] = x[B.xi[a]].real();
            i[a] = x[B.xi[a]].imag();
        }
        for (int a = 0; a < ny; ++a) {
            r[nx + a] = x[B.yi[a]].real();
            i[nx + a] = x[B.yi[a]].imag();
        }
    };
    if (native_full)
        for (int j = 0; j < k; ++j)
            if (xfer[j] != 1) {
                to_local(v + (size_t)j * n, S.ar.data(), S.ai.data());
                xhand_defl_add(m, S.mf, S.fr, S.fi, S.ar.data(), S.ai.data());
            }
    if (S.order.empty())
        return 0;
    int nu = 0;
    for (int j : S.order) {
        cd* vj = v + (size_t)j * n;
        // p = P v, renormalised
        to_local(vj, S.ar.data(), S.ai.data());
        xhand_full_P(B, S, S.ar.data(), S.ai.data());
        double ex = 0.0, ey = 0.0;
        for (int a = 0; a < nx; ++a)
            ex += S.ar[a] * S.ar[a] + S.ai[a] * S.ai[a];
        for (int a = nx; a < m; ++a)
            ey += S.ar[a] * S.ar[a] + S.ai[a] * S.ai[a];
        if (std::sqrt(ex) < 1e-3 || std::sqrt(ey) < 1e-3)
            continue;
        const double inv = 1.0 / std::sqrt(ex + ey);
        for (int a = 0; a < m; ++a) {
            S.ar[a] *= inv;
            S.ai[a] *= inv;
        }
        // l_X = (Rp [0; p_Y])_X, l_Y = (Rp [p_X; 0])_Y
        std::fill(S.br.begin(), S.br.end(), 0.0);
        std::fill(S.bi.begin(), S.bi.end(), 0.0);
        std::copy(S.ar.begin() + nx, S.ar.end(), S.br.begin() + nx);
        std::copy(S.ai.begin() + nx, S.ai.end(), S.bi.begin() + nx);
        xhand_full_Rp(B, S, S.br.data(), S.bi.data(), S.lxr.data(), S.lxi.data());
        std::fill(S.br.begin(), S.br.end(), 0.0);
        std::fill(S.bi.begin(), S.bi.end(), 0.0);
        std::copy(S.ar.begin(), S.ar.begin() + nx, S.br.begin());
        std::copy(S.ai.begin(), S.ai.begin() + nx, S.bi.begin());
        xhand_full_Rp(B, S, S.br.data(), S.bi.data(), S.lyr.data(), S.lyi.data());
        // lx = l_X (first nx of lxr), ly = l_Y (last ny of lyr)
        double* lxr = S.lxr.data();
        double* lxi = S.lxi.data();
        double* lyr = S.lyr.data() + nx;
        double* lyi = S.lyi.data() + nx;
        const cd px = xhand_dot(nx, S.ar.data(), S.ai.data(), lxr, lxi);
        const cd py = xhand_dot(ny, S.ar.data() + nx, S.ai.data() + nx, lyr, lyi);
        const double mux = anchor / std::sqrt(2.0);
        const cd ax = mux * (std::abs(px) > 0.0 ? px / std::abs(px) : cd(1.0, 0.0));
        const cd ay = mux * (std::abs(py) > 0.0 ? py / std::abs(py) : cd(1.0, 0.0));
        double g0 = 0.0, g1 = 0.0;
        for (int a = 0; a < nx; ++a) {
            const double vr = S.ar[a], vi = S.ai[a];
            lxr[a] += ax.real() * vr - ax.imag() * vi;
            lxi[a] += ax.real() * vi + ax.imag() * vr;
            g0 += lxr[a] * lxr[a] + lxi[a] * lxi[a];
        }
        for (int a = 0; a < ny; ++a) {
            const double vr = S.ar[nx + a], vi = S.ai[nx + a];
            lyr[a] += ay.real() * vr - ay.imag() * vi;
            lyi[a] += ay.real() * vi + ay.imag() * vr;
            g1 += lyr[a] * lyr[a] + lyi[a] * lyi[a];
        }
        if (std::min(g0, g1) <= 1e-12 * std::max(g0, g1)) {
            for (int a = 0; a < nx; ++a)
                vj[B.xi[a]] = cd(S.ar[a], S.ai[a]);
            for (int a = 0; a < ny; ++a)
                vj[B.yi[a]] = cd(S.ar[nx + a], S.ai[nx + a]);
        } else {
            // the X/Y fit on Rp: bx = [l_X; 0], by = [0; l_Y]
            std::fill(S.br.begin(), S.br.end(), 0.0);
            std::fill(S.bi.begin(), S.bi.end(), 0.0);
            std::copy(lxr, lxr + nx, S.br.begin());
            std::copy(lxi, lxi + nx, S.bi.begin());
            xhand_full_Rp(B, S, S.br.data(), S.bi.data(), S.rr.data(), S.ri.data());
            const double a00 = xhand_dot(nx, lxr, lxi, S.rr.data(), S.ri.data()).real();
            // by^H Rp bx (the conjugate of a01)
            const cd a10 = xhand_dot(ny, lyr, lyi, S.rr.data() + nx, S.ri.data() + nx);
            std::fill(S.br.begin(), S.br.end(), 0.0);
            std::fill(S.bi.begin(), S.bi.end(), 0.0);
            std::copy(lyr, lyr + ny, S.br.begin() + nx);
            std::copy(lyi, lyi + ny, S.bi.begin() + nx);
            xhand_full_Rp(B, S, S.br.data(), S.bi.data(), S.rr.data(), S.ri.data());
            const double a11 = xhand_dot(ny, lyr, lyi, S.rr.data() + nx, S.ri.data() + nx).real();
            cd u0, u1;
            top_eig2(a00 / g0, std::conj(a10) / std::sqrt(g0 * g1), a11 / g1, u0, u1);
            const cd w0 = u0 / std::sqrt(g0), w1 = u1 / std::sqrt(g1);
            for (int a = 0; a < nx; ++a)
                vj[B.xi[a]] = w0 * cd(lxr[a], lxi[a]);
            for (int a = 0; a < ny; ++a)
                vj[B.yi[a]] = w1 * cd(lyr[a], lyi[a]);
        }
        up[j] = 1;
        ++nu;
        // the measured lane joins P_f whole, or P_h by its halves
        to_local(vj, S.ar.data(), S.ai.data());
        if (step_full) {
            xhand_defl_add(m, S.mf, S.fr, S.fi, S.ar.data(), S.ai.data());
        } else {
            xhand_defl_add(nx, S.d.mx, S.d.xr, S.d.xi, S.ar.data(), S.ai.data());
            xhand_defl_add(ny, S.d.my, S.d.yr, S.d.yi, S.ar.data() + nx, S.ai.data() + nx);
        }
    }
    return nu;
}

/// Orthonormalise the @p k rows of @p v ([k][n]) in order into @p q ([k][n]), Gram-Schmidt
/// (deflate_rows); a row with less than @p min_frac of its energy outside the rows kept before it
/// is dropped (ProjBasis::add's test). Returns the rows kept. The work is done on real and
/// imaginary parts held apart in @p W, padded to whole blocks of eight. With @p m_lead, the rows
/// kept from the first @p k_lead rows of @p v: they are the first rows of @p q.
inline int orth_rows(int n, int k, const cd* v, double min_frac, cd* q, std::vector<double>& W,
                     int k_lead = 0, int* m_lead = nullptr) {
    constexpr int B = 8;
    const int np = (n + B - 1) / B * B;
    W.assign((size_t)2 * (k + 1) * np, 0.0); // the pads past n stay zero
    double* rr = W.data();
    double* ri = rr + np;
    double* qr = ri + np;
    double* qi = qr + (size_t)k * np;
    int m = 0;
    for (int j = 0; j < k; ++j) {
        if (m_lead && j == k_lead)
            *m_lead = m;
        double e_in = 0.0;
        for (int i = 0; i < n; ++i) {
            rr[i] = v[(size_t)j * n + i].real();
            ri[i] = v[(size_t)j * n + i].imag();
            e_in += rr[i] * rr[i] + ri[i] * ri[i];
        }
        if (!(e_in > 0.0))
            continue;
        deflate_rows(np, m, (size_t)np, qr, qi, rr, ri);
        double e = 0.0;
        for (int i = 0; i < n; ++i)
            e += rr[i] * rr[i] + ri[i] * ri[i];
        if (e < min_frac * e_in)
            continue;
        const double inv = 1.0 / std::sqrt(e);
        for (int i = 0; i < n; ++i) {
            qr[(size_t)m * np + i] = rr[i] * inv;
            qi[(size_t)m * np + i] = ri[i] * inv;
            q[(size_t)m * n + i] = cd(rr[i] * inv, ri[i] * inv);
        }
        ++m;
    }
    if (m_lead && k_lead >= k)
        *m_lead = m;
    return m;
}

/// lane_model_measure_every: the cross-hand statistic of direction @p v ([n], stations axis)
/// outside the first @p k rows of @p q ([k][n], orthonormal). z = |a^H Rs b| / sigma, with a and
/// b the X (@p xi) and Y (@p yi) halves of v, zero elsewhere, each projected off those rows;
/// Rs = V - N, N the noise model (autos @p d, pair products @p s as xhand_blocks takes them);
/// sigma^2 = (a^H D a)(b^H D b) / @p ns, D the autos, the thermal variance of a^H Rs b. A
/// satellite whose lane is in those rows is out of both a and b, so it adds nothing to z, unlike
/// xhand_z on a pointer near it. -1 if a or b vanishes. @p t is scratch.
inline double xhand_z_outside(int n, const cd* V, const double* d, int n_pairs,
                              const int32_t* pairs, const cd* s, const std::vector<int>& xi,
                              const std::vector<int>& yi, double ns, int k, const cd* q,
                              const cd* v, std::vector<cd>& t) {
    t.assign((size_t)3 * n, cd(0.0, 0.0));
    cd* a = t.data();
    cd* b = a + n;
    cd* rb = b + n;
    for (const int i : xi)
        a[i] = v[i];
    for (const int i : yi)
        b[i] = v[i];
    for (int l = 0; l < k; ++l) {
        const cd* ql = q + (size_t)l * n;
        cd ca(0.0, 0.0), cb(0.0, 0.0);
        for (int i = 0; i < n; ++i) {
            ca += std::conj(ql[i]) * a[i];
            cb += std::conj(ql[i]) * b[i];
        }
        for (int i = 0; i < n; ++i) {
            a[i] -= ca * ql[i];
            b[i] -= cb * ql[i];
        }
    }
    double sa = 0.0, sb = 0.0;
    for (int i = 0; i < n; ++i) {
        sa += std::fabs(d[i]) * std::norm(a[i]);
        sb += std::fabs(d[i]) * std::norm(b[i]);
    }
    if (!(sa > 0.0 && sb > 0.0))
        return -1.0;
    // rb = (V - N) b
    for (int i = 0; i < n; ++i) {
        const cd* Vi = V + (size_t)i * n;
        cd acc(0.0, 0.0);
        for (int c = 0; c < n; ++c)
            acc += Vi[c] * b[c];
        rb[i] = acc - d[i] * b[i];
    }
    for (int p = 0; p < n_pairs; ++p) {
        const int pa = pairs[2 * p], pb = pairs[2 * p + 1];
        rb[pa] -= s[p] * b[pb];
        rb[pb] -= std::conj(s[p]) * b[pa];
    }
    cd x(0.0, 0.0);
    for (int i = 0; i < n; ++i)
        x += std::conj(a[i]) * rb[i];
    return std::abs(x) / std::sqrt(sa * sb / ns);
}

/// A channel's lane basis, built a candidate at a time by gnss::ProjBasis::add's rule, on
/// deflate_rows: the rows are kept twice, real and imaginary parts apart for the Gram-Schmidt
/// step (padded to whole blocks of eight) and as @c q, [kmax][n] row-major, for everything that
/// reads a basis. A caller may overwrite @c q and @c k (orth_rows after the in-channel update);
/// the parts are then stale until clear().
struct LaneBasis {
    int n = 0, kmax = 0, k = 0;
    std::vector<cd> q;

    void init(int n_elem, int k_max) {
        n = n_elem;
        kmax = std::max(0, k_max);
        k = 0;
        np = ((size_t)n + 7) / 8 * 8;
        q.assign((size_t)kmax * n, cd(0.0, 0.0));
        qr.assign((size_t)kmax * np, 0.0); // the pads past n stay zero
        qi.assign((size_t)kmax * np, 0.0);
        rr.assign(np, 0.0);
        ri.assign(np, 0.0);
    }
    void clear() {
        k = 0;
    }
    /// Gram-Schmidt @p v ([n]) into the basis; a candidate with less than @p min_new_frac of
    /// its energy outside the span is dropped. Returns true if a row was added. With
    /// @p new_frac, the fraction of the energy found outside the span (-1 if the candidate was
    /// not tested: the basis is full or the candidate is zero).
    bool add(const cd* v, double min_new_frac = 0.5, double* new_frac = nullptr) {
        if (new_frac)
            *new_frac = -1.0;
        if (k >= kmax || n <= 0)
            return false;
        double e_in = 0.0;
        for (int i = 0; i < n; ++i) {
            rr[i] = v[i].real();
            ri[i] = v[i].imag();
            e_in += rr[i] * rr[i] + ri[i] * ri[i];
        }
        if (!(e_in > 0.0))
            return false;
        deflate_rows((int)np, k, np, qr.data(), qi.data(), rr.data(), ri.data());
        double e_out = 0.0;
        for (int i = 0; i < n; ++i)
            e_out += rr[i] * rr[i] + ri[i] * ri[i];
        if (new_frac)
            *new_frac = e_out / e_in;
        if (e_out < min_new_frac * e_in)
            return false;
        const double inv = 1.0 / std::sqrt(e_out);
        double* a = &qr[(size_t)k * np];
        double* b = &qi[(size_t)k * np];
        cd* row = &q[(size_t)k * n];
        for (int i = 0; i < n; ++i) {
            a[i] = rr[i] * inv;
            b[i] = ri[i] * inv;
            row[i] = cd(a[i], b[i]);
        }
        ++k;
        return true;
    }

private:
    size_t np = 0;                      ///< n padded to whole blocks of eight
    std::vector<double> qr, qi, rr, ri; ///< the rows [kmax][np], and the candidate
};

/// v <- v - A A^H v for the @p m orthonormal rows of @p ar ([m][n]).
inline void protect_lane(int n, int m, const cd* ar, cd* v) {
    for (int j = 0; j < m; ++j) {
        const cd* aj = ar + (size_t)j * n;
        cd s(0.0, 0.0);
        for (int i = 0; i < n; ++i)
            s += std::conj(aj[i]) * v[i];
        for (int i = 0; i < n; ++i)
            v[i] -= aj[i] * s;
    }
}

/// lane_protect (taua_gate.py protect): the parts of the @p n_src protected sources' steering
/// vectors @p w ([n_src][n]), each split into its X and its Y half, that lie outside the span of
/// the @p k0 orthonormal rows of @p q0 (the basis before the in-channel update), orthonormalised
/// into @p ar ([m][n]); returns m <= 2 n_src. A half with at most 1e-9 of the largest one's norm
/// left after the span and the halves before it is dropped, as orth()'s singular value cut. The
/// projector q0 builds leaves these directions untouched; with every updated lane projected off
/// them (protect_lane) the new projector leaves them untouched too. Protecting each lane on its
/// own fails: two near-duplicate lanes then differ exactly along the source, which puts it into
/// their span.
inline int protect_dirs(int n, int k0, const cd* q0, int n_src, const cd* w,
                        const std::vector<int>& xi, const std::vector<int>& yi,
                        std::vector<cd>& ar) {
    const int m0 = 2 * n_src;
    ar.assign((size_t)m0 * n, cd(0.0, 0.0));
    double e_max = 0.0;
    for (int h = 0; h < m0; ++h) {
        cd* r = &ar[(size_t)h * n];
        const cd* ws = w + (size_t)(h / 2) * n;
        for (const int a : (h % 2 ? yi : xi))
            r[a] = ws[a];
        for (int j = 0; j < k0; ++j) {
            const cd* qj = q0 + (size_t)j * n;
            cd s(0.0, 0.0);
            for (int i = 0; i < n; ++i)
                s += std::conj(qj[i]) * r[i];
            for (int i = 0; i < n; ++i)
                r[i] -= qj[i] * s;
        }
        double e = 0.0;
        for (int i = 0; i < n; ++i)
            e += std::norm(r[i]);
        e_max = std::max(e_max, e);
    }
    int m = 0;
    for (int h = 0; h < m0; ++h) {
        cd* r = &ar[(size_t)m * n];
        if (m != h)
            std::copy(&ar[(size_t)h * n], &ar[(size_t)h * n] + n, r);
        protect_lane(n, m, ar.data(), r);
        double eh = 0.0;
        for (int i = 0; i < n; ++i)
            eh += std::norm(r[i]);
        if (!(eh > 1e-18 * e_max))
            continue;
        const double inv = 1.0 / std::sqrt(eh);
        for (int i = 0; i < n; ++i)
            r[i] *= inv;
        ++m;
    }
    ar.resize((size_t)m * n);
    return m;
}

/// lane_meas_buf's record size for @p n stations (GnssN2Project.hpp gives the layout).
inline size_t meas_rec_bytes(int n) {
    return 160 + 8 * (size_t)n;
}

/// lane_meas_buf: whether a lane's next record is due at time @p t in unit direction @p u, given
/// its last record's (@p last_u, @p last_t; @p last_t < 0 for none): it has turned by more than
/// acos(@p cos_move), or @p max_age_s has passed.
inline bool meas_due(const double* u, double t, const double* last_u, double last_t,
                     double cos_move, double max_age_s) {
    if (last_t < 0.0)
        return true;
    const double dot = u[0] * last_u[0] + u[1] * last_u[1] + u[2] * last_u[2];
    return dot <= cos_move || t - last_t >= max_age_s;
}

/// lane_meas_buf: write one record at @p r: @p owner (at most 63 bytes), @p d (t_utc, los[3],
/// los_rate[3], z, mu), @p k4 (freq_id, rank, n_native, src), @p overlap and the lane @p v [n]
/// scaled to unit norm. The record's other bytes are left as they are.
inline void meas_write(uint8_t* r, const std::string& owner, const double* d, const int32_t* k4,
                       float overlap, int n, const std::complex<double>* v) {
    std::memcpy(r, owner.data(), std::min(owner.size(), (size_t)63));
    std::memcpy(r + 64, d, 9 * sizeof(double));
    std::memcpy(r + 136, k4, 4 * sizeof(int32_t));
    std::memcpy(r + 152, &overlap, sizeof(overlap));
    double e = 0.0;
    for (int i = 0; i < n; ++i)
        e += std::norm(v[i]);
    const double inv = e > 0.0 ? 1.0 / std::sqrt(e) : 0.0;
    std::complex<float>* out = (std::complex<float>*)(r + 160);
    for (int i = 0; i < n; ++i)
        out[i] = std::complex<float>(v[i] * inv);
}

} // namespace gnss_n2proj

#endif
