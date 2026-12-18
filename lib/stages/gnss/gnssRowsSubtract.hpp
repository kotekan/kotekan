/**
 * @file
 * @brief The arithmetic of GnssN2RowsSubtract: a tracker's prompt rows as the correction that
 *        subtracting its replica would make to the N^2 block, after the applied projection.
 *
 * Subtracting a replica s(t) from every input's voltage, with the amplitude fitted per input
 * over a record, and then correlating, changes the block V by -a a^H / E, where a = conj(c),
 * c_e = sum_t s(t)^* v_e(t) is the record's prompt row for input e and E = sum_t |s(t)|^2 the
 * replica's energy. Under the projector P = I - Q Q^H that the GPU applied to the frame,
 * P (V - a a^H / E) P = P V P - (P a)(P a)^H / E, so the correction to the projected block is
 * the outer product of u = P a / sqrt(E), summed over a frame's records and tracked slots.
 */

#ifndef GNSS_ROWS_SUBTRACT_HPP
#define GNSS_ROWS_SUBTRACT_HPP

#include "gnssGpuChain.hpp" // for FrameHdr, PrnCtl, ROW_P, lane_of_row, lanes_per_slot_of
#include "gnssGpuRows.hpp"  // for GpuRow

#include <cmath>   // for sqrt
#include <complex> // for complex, conj
#include <cstddef> // for size_t
#include <cstdint> // for int32_t
#include <vector>  // for vector

namespace gnss_gpu {

using cf = std::complex<float>;

/**
 * Append, for every running slot and record of row @p r and every channel of the row with
 * @p row_fids[c] >= 0, the vector a / sqrt(E) on the stations axis (a_i = conj(c_{st_i})),
 * to @p out_u (n per vector) and its channel's freq_id to @p out_fid. The row's channels are
 * r.channels (planned, for a row given by its band: gnssGpuRows.hpp plan_row), at the first
 * places of its max_chan; the control block's energy rows have the stride its header names.
 *
 * The tiles frame is [n_rec][fg_total][n_tile][16][16][2] int32, a row's lane L against live
 * antenna e in tile ((num_elements + L) / 16 - num_elements / 16) * nlive16 + e / 16 of its
 * channel, cell [(num_elements + L) % 16][e % 16], scaled by the pack's s = 7 / (3 rms), rms from
 * the energy of the slot's first running record (gnssEplAssemble.cpp).
 *
 * @param ctl     the row's control block (ctl_bytes at r.ctl_offset of the control array)
 * @param tiles   the half's tiles frame
 * @param fg_total channels on the tiles' channel axis
 * @param n_tile  mixed tiles per channel
 * @param n_live  live antennas the tiles cover (the tracker elements); stations index them
 * @return the vectors appended, or -1 if the block is not this row's (tag) or has another shape.
 */
inline int prompt_vectors(const uint8_t* ctl, const int32_t* tiles, const GpuRow& r, int fg_total,
                          int n_tile, int num_elements, int n_live, int hops_per_record,
                          const std::vector<int>& stations, const std::vector<int32_t>& row_fids,
                          std::vector<int32_t>& out_fid, std::vector<cf>& out_u) {
    const auto* h = (const FrameHdr*)ctl;
    const int n_chan = (int)r.channels.size();
    const int stride = h->n_chan;
    if (h->_pad1 != r.tag() || h->n_prn != r.n_prn || stride < n_chan || stride > r.max_chan
        || h->n_rec < 1 || h->n_rec > MAX_REC)
        return -1;
    const int n_rec = h->n_rec, n_prn = h->n_prn;
    const int lps = lanes_per_slot_of(h->lanes_per_slot);
    const int lr = lane_of_row(lps, ROW_P);
    const int nlive16 = (n_live + 15) / 16;
    const int na16 = num_elements / 16;
    const auto* ictl = (const PrnCtl*)(ctl + sizeof(FrameHdr) + sizeof(int64_t) * MAX_REC);
    const auto* ienergy = (const double*)(ctl + sizeof(FrameHdr) + sizeof(int64_t) * MAX_REC
                                          + sizeof(PrnCtl) * (size_t)MAX_REC * n_prn);
    const int n = (int)stations.size();
    int added = 0;
    for (int p = 0; p < n_prn; ++p) {
        // The pack scales a slot by the energy rows of its first running record of the frame.
        int r_scale = 0;
        while (r_scale < n_rec && !ictl[(size_t)r_scale * n_prn + p].run)
            ++r_scale;
        if (r_scale == n_rec)
            continue;
        const int job_scale = ictl[(size_t)r_scale * n_prn + p].job0;
        const int lane = lps * p + lr;
        const int gi = num_elements + lane, ihi = gi >> 4, ilo = gi & 15;
        for (int rec = r_scale; rec < n_rec; ++rec) {
            const PrnCtl& pc = ictl[(size_t)rec * n_prn + p];
            if (!pc.run)
                continue;
            for (int c = 0; c < n_chan; ++c) {
                if (row_fids[(size_t)c] < 0)
                    continue;
                const double e0 = ienergy[(size_t)(job_scale + ROW_P) * stride + c];
                const double rms = e0 > 0.0 ? std::sqrt(e0 / (double)hops_per_record) : 0.0;
                const double s = rms > 0.0 ? 7.0 / (3.0 * rms) : 0.0;
                const double e_rec = ienergy[(size_t)(pc.job0 + ROW_P) * stride + c];
                if (!(s > 0.0) || !(e_rec > 0.0))
                    continue;
                const double w = 1.0 / (s * std::sqrt(e_rec));
                const int32_t* slice =
                    tiles + (((size_t)rec * fg_total + r.fg_offset + c) * n_tile) * 512;
                const size_t o = out_u.size();
                out_u.resize(o + (size_t)n);
                for (int i = 0; i < n; ++i) {
                    const int e = stations[(size_t)i];
                    const int jhi = e >> 4, jlo = e & 15;
                    const int mix_k = (ihi - na16) * nlive16 + jhi;
                    const int32_t* tv = slice + (size_t)mix_k * 512 + 32 * ilo + 2 * jlo;
                    // a = conj(c), c = tile / s
                    out_u[o + (size_t)i] = cf((float)(tv[0] * w), (float)(-tv[1] * w));
                }
                out_fid.push_back(row_fids[(size_t)c]);
                ++added;
            }
        }
    }
    return added;
}

/**
 * Project @p m vectors off the @p k rows of a basis, u -= sum_l q_l (q_l^H u), in place. The
 * vectors are ([m][n]) @p ur, @p ui and the rows ([k][n], orthonormal) @p qr, @p qi, real and
 * imaginary parts apart; @p c is scratch.
 */
inline void project_off(int n, int k, const float* qr, const float* qi, int m, float* ur, float* ui,
                        std::vector<float>& c) {
    c.resize(2 * (size_t)k);
    for (int v = 0; v < m; ++v) {
        float* xr = ur + (size_t)v * n;
        float* xi = ui + (size_t)v * n;
        for (int l = 0; l < k; ++l) {
            const float* ar = qr + (size_t)l * n;
            const float* ai = qi + (size_t)l * n;
            // q^H u
            float sr = 0.0f, si = 0.0f;
#pragma omp simd reduction(+ : sr, si)
            for (int i = 0; i < n; ++i) {
                sr += ar[i] * xr[i] + ai[i] * xi[i];
                si += ar[i] * xi[i] - ai[i] * xr[i];
            }
            c[2 * (size_t)l] = sr;
            c[2 * (size_t)l + 1] = si;
        }
        for (int l = 0; l < k; ++l) {
            const float* ar = qr + (size_t)l * n;
            const float* ai = qi + (size_t)l * n;
            const float sr = c[2 * (size_t)l], si = c[2 * (size_t)l + 1];
            for (int i = 0; i < n; ++i) {
                xr[i] -= sr * ar[i] - si * ai[i];
                xi[i] -= sr * ai[i] + si * ar[i];
            }
        }
    }
}

/// The lower triangle of u u^H, row by row (a >= b), added to (@p re, @p im); @p ur, @p ui
/// are u's real and imaginary parts.
inline void add_outer_lower(int n, const float* ur, const float* ui, float* re, float* im) {
    size_t t = 0;
    for (int a = 0; a < n; ++a) {
        const float xr = ur[a], xi = ui[a];
        float* rr = re + t;
        float* ri = im + t;
        for (int b = 0; b <= a; ++b) {
            // u_a conj(u_b)
            rr[b] += xr * ur[b] + xi * ui[b];
            ri[b] += xi * ur[b] - xr * ui[b];
        }
        t += (size_t)a + 1;
    }
}

} // namespace gnss_gpu

#endif // GNSS_ROWS_SUBTRACT_HPP
