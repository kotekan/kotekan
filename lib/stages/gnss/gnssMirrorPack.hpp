/**
 * @file
 * @brief One frame of a mirror row: which satellites run in each record, the record energies and
 *        pack scales, each satellite's rotation, the control block in the epl layout, and the
 *        4+4-bit synthetic-station value of one sample. Host code, and pack_value() for the GPU.
 *
 * The row is GPS's PRN slots 1..MIRROR_N_PRN, slot = PRN - 1, two lanes per slot (P and P_HEAD,
 * LANES_PROMPT, the head being the whole record), so its lanes never move as satellites rise and
 * set. Satellite s's template at hop k of the frame is mirror(k) exp(+i 2 pi rot_s(k)), rot_s(k)
 * = a + b k + c k^2 (gnssMirrorFeed.hpp frame_rot). As cudaGnssInject's pack, the conjugate of
 * the template is quantized, s = 7 / (3 rms) with rms over the record's hops, so the correlator's
 * mixed tile is sum_t x conj(template), x the antenna voltage in the usual sign, and
 * gnss_gpu::assemble_epl reads it with the record energies written here.
 */
#ifndef GNSS_MIRROR_PACK_HPP
#define GNSS_MIRROR_PACK_HPP

#include <cmath>   // for floor, sqrt, cos, sin
#include <cstdint> // for int64_t, uint8_t, uint16_t

#ifdef __CUDACC__
#define MIRROR_HD __host__ __device__
#else
#define MIRROR_HD
#endif

namespace gnss {
namespace mirror {

constexpr int MIRROR_N_PRN = 32; ///< GPS PRN slots
constexpr int MIRROR_LANES = 2;  ///< P and P_HEAD (gnss_gpu::LANES_PROMPT)

/// The 4+4-bit synthetic-station byte (real in the high nibble, offset 8) of the conjugated
/// template at one sample: mirror code @p code rotated by @p cycles, times @p scale, rounded and
/// clamped to [-7, 7]. 0x88 (0+0j) for a missing sample.
MIRROR_HD inline uint8_t pack_value(uint8_t code, double cycles, float scale) {
    if (code > 15)
        return 0x88;
    const float mi = (float)(2 * (code & 3) - 3), mq = (float)(2 * ((code >> 2) & 3) - 3);
    const double f = cycles - floor(cycles);
    const float c = (float)cos(6.283185307179586 * f), s = (float)sin(6.283185307179586 * f);
    const float ti = mi * c - mq * s, tq = mi * s + mq * c;
    int qr = (int)lrintf(scale * ti), qi = (int)lrintf(-scale * tq);
    qr = qr < -7 ? -7 : (qr > 7 ? 7 : qr);
    qi = qi < -7 ? -7 : (qi > 7 ? 7 : qi);
    return (uint8_t)(((qr + 8) << 4) | ((qi + 8) & 0xf));
}

} // namespace mirror
} // namespace gnss

#ifndef __CUDACC__

#include "gnssGpuChain.hpp"   // for FrameHdr, PrnCtl, off_*, ctl_bytes, LANES_PROMPT
#include "gnssMirrorFeed.hpp" // for Model, Grid, FrameRot, frame_rot, MISSING

#include <cstring> // for memset
#include <limits>  // for quiet_NaN
#include <vector>  // for vector

namespace gnss {
namespace mirror {

/// One frame of a mirror row, from its channels' codes and the satellites' models.
struct FramePlan {
    int n_rec = 0, n_chan = 0, hops_per_record = 0;
    std::vector<uint8_t> run;    ///< [rec][slot]
    std::vector<uint16_t> prn;   ///< [slot]: its PRN, 0 for none
    std::vector<double> energy;  ///< [rec][chan]: sum of |mirror|^2 over the record's samples
    std::vector<float> scale;    ///< [chan]: the pack scale, from the first running record
    std::vector<double> rot;     ///< [slot][3]: a, b, c
    std::vector<uint8_t> active; ///< [slot]
};

/**
 * @param codes  [chan][n_rec * hops_per_record] mirror codes of the frame (MISSING where none)
 * @param models satellites with a model near the frame; PRNs outside 1..MIRROR_N_PRN are left out
 * @param min_present fraction of a record's samples (on every channel) needed for it to run
 */
inline FramePlan plan_frame(const uint8_t* codes, int n_chan, int n_rec, int hops_per_record,
                            const std::vector<Model>& models, const Grid& g, int64_t hop0,
                            double min_present) {
    FramePlan p;
    p.n_rec = n_rec;
    p.n_chan = n_chan;
    p.hops_per_record = hops_per_record;
    p.run.assign((size_t)n_rec * MIRROR_N_PRN, 0);
    p.prn.assign(MIRROR_N_PRN, 0);
    p.energy.assign((size_t)n_rec * n_chan, 0.0);
    p.scale.assign((size_t)n_chan, 0.0f);
    p.rot.assign((size_t)MIRROR_N_PRN * 3, 0.0);
    p.active.assign(MIRROR_N_PRN, 0);
    for (const Model& m : models) {
        if (m.prn < 1 || m.prn > MIRROR_N_PRN)
            continue;
        const int s = m.prn - 1;
        const FrameRot f = frame_rot(m, g, hop0);
        p.prn[s] = m.prn;
        p.active[s] = 1;
        p.rot[3 * s] = f.a;
        p.rot[3 * s + 1] = f.b;
        p.rot[3 * s + 2] = f.c;
    }
    const size_t n_hops = (size_t)n_rec * hops_per_record;
    int first = -1;
    for (int r = 0; r < n_rec; ++r) {
        bool ok = true;
        for (int c = 0; c < n_chan; ++c) {
            const uint8_t* q = codes + (size_t)c * n_hops + (size_t)r * hops_per_record;
            int present = 0;
            double e = 0.0;
            for (int k = 0; k < hops_per_record; ++k)
                if (q[k] <= 15) {
                    ++present;
                    const int i = 2 * (q[k] & 3) - 3, qq = 2 * ((q[k] >> 2) & 3) - 3;
                    e += i * i + qq * qq;
                }
            p.energy[(size_t)r * n_chan + c] = e;
            ok = ok && present >= min_present * hops_per_record && e > 0.0;
        }
        if (!ok)
            continue;
        if (first < 0)
            first = r;
        for (int s = 0; s < MIRROR_N_PRN; ++s)
            p.run[(size_t)r * MIRROR_N_PRN + s] = p.active[s];
    }
    // assemble_epl takes a slot's scale from its first running record, as cudaGnssInject packs
    if (first >= 0)
        for (int c = 0; c < n_chan; ++c) {
            const double rms =
                std::sqrt(p.energy[(size_t)first * n_chan + c] / (double)hops_per_record);
            p.scale[(size_t)c] = rms > 0.0 ? (float)(7.0 / (3.0 * rms)) : 0.0f;
        }
    return p;
}

/**
 * The frame's control block, the epl layout without corr (gnssGpuChain.hpp), into @p ctl of
 * gnss_gpu::ctl_bytes(MIRROR_N_PRN, n_chan) bytes: four energy rows per running (record, slot),
 * all the record's mirror energy (a rotation keeps it), and no rotation in PrnCtl::rot, so
 * assemble_epl's E and L rows are copies of P.
 */
inline void write_ctl(const FramePlan& p, int64_t hop0, int64_t fft_len, double utc0,
                      int64_t row_tag, uint8_t* ctl) {
    using namespace gnss_gpu;
    std::memset(ctl, 0, ctl_bytes(MIRROR_N_PRN, p.n_chan));
    auto* hdr = (FrameHdr*)ctl;
    auto* win = (int64_t*)(ctl + off_winstart());
    auto* pc = (PrnCtl*)(ctl + off_prnctl());
    auto* en = (double*)(ctl + off_corr(MIRROR_N_PRN));
    const uint64_t mask = p.n_chan >= 64 ? ~0ULL : ((1ULL << p.n_chan) - 1);
    int jobs = 0;
    for (int r = 0; r < p.n_rec; ++r) {
        win[r] = (hop0 + (int64_t)r * p.hops_per_record) * fft_len;
        for (int s = 0; s < MIRROR_N_PRN; ++s) {
            PrnCtl& c = pc[(size_t)r * MIRROR_N_PRN + s];
            c.prn = p.prn[s];
            c.ang0 = std::numeric_limits<double>::quiet_NaN();
            c.phi_ddop = std::numeric_limits<double>::quiet_NaN();
            if (!p.run[(size_t)r * MIRROR_N_PRN + s])
                continue;
            c.run = 1;
            c.job0 = jobs * ROWS_PLAIN;
            c.chan_mask = mask;
            c.n_owned = (float)p.n_chan;
            for (int t = 0; t < ROWS_PLAIN; ++t)
                for (int ch = 0; ch < p.n_chan; ++ch)
                    en[(size_t)(c.job0 + t) * p.n_chan + ch] = p.energy[(size_t)r * p.n_chan + ch];
            ++jobs;
        }
    }
    hdr->n_rec = p.n_rec;
    hdr->n_prn = MIRROR_N_PRN;
    hdr->n_chan = p.n_chan;
    hdr->n_jobs = jobs * ROWS_PLAIN;
    hdr->seq0 = hop0 * fft_len;
    hdr->utc0 = utc0;
    hdr->n_rows_spec = ROWS_PLAIN;
    hdr->lanes_per_slot = LANES_PROMPT;
    hdr->_pad1 = row_tag;
}

/// The byte cudaGnssMirrorInject's kernel writes at (hop @p k of the frame, channel @p c, lane
/// @p lane of the row): the host reference of the kernel.
inline uint8_t pack_at(const FramePlan& p, const uint8_t* codes, int k, int c, int lane) {
    const int s = lane / MIRROR_LANES, r = k / p.hops_per_record;
    if (s >= MIRROR_N_PRN || !p.run[(size_t)r * MIRROR_N_PRN + s])
        return 0x88;
    const double* f = &p.rot[3 * (size_t)s];
    const double cyc = f[0] + (double)k * (f[1] + f[2] * (double)k);
    return pack_value(codes[(size_t)c * p.n_rec * p.hops_per_record + k], cyc, p.scale[(size_t)c]);
}

} // namespace mirror
} // namespace gnss

#endif // __CUDACC__

#endif // GNSS_MIRROR_PACK_HPP
