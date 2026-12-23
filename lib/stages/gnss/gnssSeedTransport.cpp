#ifdef _OPENMP
#include <omp.h>
#endif
#include "gnssChannelizedDespread.hpp" // for channelized_despread
#include "gnssSeedTransport.hpp"
#ifdef GNSS_CUDA
#include "GnssCudaDespread.hpp" // for refine_peak_cuda
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <vector>

namespace gnss {

double refine_peak(const ChannelizedReplicaBank& bank, int prn_index,
                   const std::vector<std::vector<std::complex<float>>>& data,
                   const std::vector<int>& cov_global, double coarse_cp, int nh_phase, double dop,
                   long long anchor, int n_hops, double sample_rate, int refine_span,
                   int refine_step, int n_threads) {
    const double cps = bank.chip_rate_hz() / sample_rate;
    // The Doppler is fixed across the scan, so the cumulative channel filter (the
    // O(num_taps * fft_len) half of the hop-rate generator) is built once, not per trial.
    const ChannelizedReplicaBank::HopRateFilter rf = bank.hoprate_filter(cov_global, dop);
    const int step = std::max(1, refine_step);

    // Scan the full +-refine_span: the true lobe is the highest of the grating lobes, so the
    // scan only has to reach it (see the header).
    const int span = std::max(step, refine_span);
    const int n_eval = 2 * span / step + 1;

    std::vector<double> pw((size_t)n_eval, -1.0);
    // Per-thread replica scratch, indexed by thread id, so the loop does not allocate a
    // multi-MB replica per trial.
    const int nthr = n_threads > 0 ? n_threads : 1;
    std::vector<std::vector<std::vector<std::complex<float>>>> scratch((size_t)nthr);
    // n_hops may be shorter than the data (the refine only localizes a peak that already passed
    // detection). channelized_despread needs matching lengths, so take the leading n_hops of
    // each channel once rather than per trial.
    std::vector<std::vector<std::complex<float>>> dview;
    const std::vector<std::vector<std::complex<float>>>* dp = &data;
    if (!data.empty() && (int)data[0].size() > n_hops) {
        dview.resize(data.size());
        for (size_t c = 0; c < data.size(); ++c)
            dview[c].assign(data[c].begin(), data[c].begin() + n_hops);
        dp = &dview;
    }
#pragma omp parallel for schedule(static) num_threads(nthr)
    for (int e = 0; e < n_eval; ++e) {
        const double cp = coarse_cp + (double)(-span + e * step) * cps;
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        auto& r = scratch[(size_t)std::min(tid, nthr - 1)];
        bank.hoprate_stream_into(rf, prn_index, anchor, cp, dop, n_hops, {}, nh_phase, r);
        pw[(size_t)e] = std::norm(channelized_despread(*dp, r).amplitude);
    }
    // Serial reduction, first strict maximum, so a tie does not depend on thread scheduling.
    int best_e = 0;
    for (int e = 1; e < n_eval; ++e)
        if (pw[(size_t)e] > pw[(size_t)best_e])
            best_e = e;
    return coarse_cp + (double)(-span + best_e * step) * cps;
}

OverlaySync sync_overlay(const ChannelizedReplicaBank& bank, int prn_index,
                         const std::vector<int8_t>& secondary,
                         const std::vector<std::vector<std::complex<float>>>& data,
                         const std::vector<int>& cov_global, double best_cp, double dop,
                         long long anchor, double sample_rate, double dop_span_hz,
                         double min_ratio) {
    using cd = std::complex<double>;
    OverlaySync out;
    out.cp = best_cp;
    out.dop = dop;
    const int n_sec = (int)secondary.size();
    const int n_hops = data.empty() ? 0 : (int)data[0].size();
    if (n_sec == 0 || n_hops == 0)
        return out;
    const int fft_len = bank.fft_len();
    const double L = (double)bank.code_length();
    const double cps = bank.chip_rate_hz() / sample_rate;
    const double cps_d = cps * (1.0 + bank.code_doppler_sign * dop / bank.carrier_hz());
    const double period_s = L / bank.chip_rate_hz();
    const ChannelizedReplicaBank::HopRateFilter rf = bank.hoprate_filter(cov_global, dop);
    std::vector<std::vector<std::complex<float>>> r;
    double best_pw = -1.0;
    for (int hop = -1; hop <= 1; ++hop) {
        const double cp = best_cp + (double)(hop * fft_len) * cps;
        bank.hoprate_stream_into(rf, prn_index, anchor, cp, dop, n_hops, {}, -1, r);
        // Each hop's primary period, at its centre sample n: C(n) = cp + n * cps_d over the
        // absolute sample index, the period index overlay_sign takes.
        std::vector<long long> per((size_t)n_hops);
        for (int m = 0; m < n_hops; ++m)
            per[(size_t)m] = (long long)std::floor(
                (cp + ((double)anchor + ((double)m + 0.5) * fft_len) * cps_d) / L);
        const long long p0 = per[0];
        const int n_per = (int)(per[(size_t)n_hops - 1] - p0) + 1;
        std::vector<cd> y((size_t)n_per, cd(0.0, 0.0));
        for (int m = 0; m < n_hops; ++m) {
            cd g(0.0, 0.0);
            for (size_t c = 0; c < data.size(); ++c)
                g += cd(data[c][(size_t)m]) * std::conj(cd(r[c][(size_t)m]));
            y[(size_t)(per[(size_t)m] - p0)] += g;
        }
        // Residual Doppler grid at a quarter of the snapshot's resolution. The r2c bank's
        // channels conjugate the frequency axis, so a residual f turns the sums at -f.
        const double df = 0.25 / (n_per * period_s);
        const int n_f = (int)std::ceil(dop_span_hz / df);
        std::vector<cd> rot((size_t)(2 * n_f + 1) * n_per);
        for (int i = -n_f; i <= n_f; ++i)
            for (int k = 0; k < n_per; ++k)
                rot[(size_t)(i + n_f) * n_per + k] =
                    std::polar(1.0, -2.0 * M_PI * i * df * k * period_s);
        std::vector<double> pw_nh((size_t)n_sec, 0.0);
        std::vector<int> f_nh((size_t)n_sec, 0);
        std::vector<cd> u((size_t)n_per);
        for (int nh = 0; nh < n_sec; ++nh) {
            for (int k = 0; k < n_per; ++k)
                u[(size_t)k] =
                    y[(size_t)k]
                    * (double)secondary[(size_t)(((p0 + k + nh) % n_sec + n_sec) % n_sec)];
            for (int i = 0; i <= 2 * n_f; ++i) {
                cd z(0.0, 0.0);
                const cd* w = rot.data() + (size_t)i * n_per;
                for (int k = 0; k < n_per; ++k)
                    z += u[(size_t)k] * w[k];
                if (std::norm(z) > pw_nh[(size_t)nh]) {
                    pw_nh[(size_t)nh] = std::norm(z);
                    f_nh[(size_t)nh] = i - n_f;
                }
            }
        }
        int nh_best = 0;
        for (int nh = 1; nh < n_sec; ++nh)
            if (pw_nh[(size_t)nh] > pw_nh[(size_t)nh_best])
                nh_best = nh;
        if (pw_nh[(size_t)nh_best] <= best_pw)
            continue;
        best_pw = pw_nh[(size_t)nh_best];
        double next = 0.0;
        for (int nh = 0; nh < n_sec; ++nh)
            if (nh != nh_best)
                next = std::max(next, pw_nh[(size_t)nh]);
        out.cp = cp;
        out.dop = dop - f_nh[(size_t)nh_best] * df;
        out.ratio = next > 0.0 ? best_pw / next : 0.0;
        out.nh = out.ratio >= min_ratio ? nh_best : -1;
    }
    return out;
}

#ifdef GNSS_CUDA
double refine_peak_cuda(std::vector<CudaRefineGroup>& groups, const ChannelizedReplicaBank& bank,
                        int prn_index, const std::complex<float>* window, int window_stride,
                        long long anchor, double coarse_cp, int nh_phase, double dop,
                        double sample_rate, int refine_span, int refine_step) {
    // Same scan as refine_peak (cps, step/span clamping, n_eval, ascending first-strict-max
    // tie-break), so the two paths differ only in the despread.
    const double cps = bank.chip_rate_hz() / sample_rate;
    const int step = std::max(1, refine_step);
    const int span = std::max(step, refine_span);
    const int n_eval = 2 * span / step + 1;
    if (groups.empty())
        return coarse_cp;

    // The overlay's absolute period index at hops 0 and n_hops - 1, as hoprate_stream_into
    // indexes each chip: floor((comb_mult*cp + n*cps_d) / L) at the hop's reference sample.
    constexpr int NAV_N = ::GnssCudaDespread::Spec::NAV_N;
    const bool overlay = nh_phase >= 0 && bank.secondary_length() > 0;
    const double cps_d = bank.eff_chip_rate() / sample_rate
                         * (1.0 + bank.code_doppler_sign * dop / bank.carrier_hz());
    const long double L = (long double)bank.eff_code_length();
    const long long n0 = anchor + bank.fft_len() - 1;
    const long long n1 = n0 + (long long)(groups[0].n_hops - 1) * bank.fft_len();

    // One engine per group of <= 64 channels (DespreadJob::chan_mask is a uint64_t).
    // correlation and replica_energy (sum_c sum_m |R|^2) both add over channels, so the group
    // totals recombine exactly. Each group's channels are de-interleaved into its own window.
    for (CudaRefineGroup& g : groups) {
        const int ng = (int)g.local.size();
        g.stage.resize((size_t)g.n_hops * (size_t)ng);
        for (int m = 0; m < g.n_hops; ++m)
            for (int i = 0; i < ng; ++i)
                g.stage[(size_t)m * ng + i] =
                    window[(size_t)m * window_stride + g.local[(size_t)i]];
        g.gpu->upload_window(g.stage.data(), anchor);
    }

    // Three trials per Spec: with the prompt on the middle trial and the spacing one scan step,
    // Spec gg's {early, prompt, late} are trials {3gg, 3gg+1, 3gg+2}. Chunked to the engine's
    // job arena (GnssCudaDespread::max_batch_specs).
    int cap = 1 << 30;
    for (const CudaRefineGroup& g : groups)
        cap = std::min(cap, std::max(1, g.gpu->max_batch_specs()));
    const int n_group = (n_eval + 2) / 3;

    std::vector<std::complex<double>> corr((size_t)n_eval, {0.0, 0.0});
    std::vector<double> energy((size_t)n_eval, 0.0);

    for (int g0 = 0; g0 < n_group; g0 += cap) {
        const int ng2 = std::min(cap, n_group - g0);
        for (CudaRefineGroup& grp : groups) {
            std::vector<::GnssCudaDespread::Spec> specs;
            specs.reserve((size_t)ng2);
            std::vector<int> all(grp.local.size());
            for (size_t i = 0; i < grp.local.size(); ++i)
                all[i] = (int)i; // every channel of this group is covering, in group-local order
            for (int gg = g0; gg < g0 + ng2; ++gg) {
                ::GnssCudaDespread::Spec sp;
                sp.p = prn_index;
                sp.cp_seed = coarse_cp + (double)(-span + (3 * gg + 1) * step) * cps;
                sp.spacing_chips = (double)step * cps;
                sp.doppler_hz = dop;
                sp.covering = all;
                if (overlay) {
                    const double cp0 = (double)bank.comb_mult() * sp.cp_seed;
                    const long long p0 =
                        (long long)std::floor(((long double)cp0 + (long double)n0 * cps_d) / L);
                    const long long p1 =
                        (long long)std::floor(((long double)cp0 + (long double)n1 * cps_d) / L);
                    for (int k = 0; k < NAV_N; ++k)
                        sp.nav[(size_t)k] = (int8_t)bank.overlay_sign(p0 + k, nh_phase);
                    // The kernels repeat the last entry for later periods: mask them instead.
                    if (p1 - p0 >= NAV_N)
                        sp.nav[NAV_N - 1] = 0;
                    sp.nav_on = true;
                }
                specs.push_back(sp);
            }
            const std::vector<std::array<DespreadResult, 3>> res = grp.gpu->despread_batch(specs);
            for (size_t k = 0; k < res.size(); ++k)
                for (int j = 0; j < 3; ++j) {
                    const int e = (g0 + (int)k) * 3 + j;
                    if (e >= n_eval) // the last group's padding: computed, never scored
                        break;
                    corr[(size_t)e] += res[k][(size_t)j].correlation;
                    energy[(size_t)e] += res[k][(size_t)j].replica_energy;
                }
        }
    }

    int best_e = 0;
    double best_pw = -1.0;
    for (int e = 0; e < n_eval; ++e) {
        const double en = energy[(size_t)e];
        const double pw = (en > 0.0) ? std::norm(corr[(size_t)e] / en) : 0.0;
        if (pw > best_pw) { // strict >, ascending e: same first-max rule as refine_peak
            best_pw = pw;
            best_e = e;
        }
    }
    return coarse_cp + (double)(-span + best_e * step) * cps;
}
#endif // GNSS_CUDA

DetectionPhase detection_phase(const ChannelizedReplicaBank& bank, double best_cp, int best_nh,
                               int n_nh, double dop, long long snap_start_hop, long long anchor,
                               double sample_rate, long peak_tau_samples) {
    DetectionPhase out;
    const int fft_len = bank.fft_len();
    const int Mp = bank.repl_period_hops();
    const double cps = bank.chip_rate_hz() / sample_rate;
    const double L = (double)bank.code_length();
    const double dop_frac = bank.code_doppler_sign * dop / bank.carrier_hz();
    // Chips per sample at this Doppler: the same double every generator computes
    // (ChannelizedReplicaBank::channels, hoprate_stream_into, window_advance_chips), in the
    // same order. One ulp of difference, times a sample index of ~2e15, is ~1e-3 chips.
    const double cps_d = cps * (1.0 + dop_frac);
    // x mod m in long double, the result in [0, m).
    const auto reduce = [](long double x, long double m) {
        long double r = x - std::floor(x / m) * m;
        if (r < 0.0L)
            r += m;
        return r;
    };

    // best_cp is the argument of a replica generated at `anchor` that matches the data at the
    // snapshot start S_snap = snap_start_hop * fft_len. Every generator forms
    //     C(n) = arg + n * cps_d
    // over the ABSOLUTE sample index n, so the replica's j-th sample carries
    // best_cp + (anchor + j) * cps_d and the data's carries arg0 + (S_snap + j) * cps_d, arg0
    // being the data's own argument (its phase referred to absolute sample 0). Matching them:
    //     arg0 = best_cp - (S_snap - anchor) * cps_d        (mod L)
    // The advance to remove runs over S_snap - anchor, not S_snap. The anchor's share is one
    // replica period, Mp * fft_len samples: its nominal part, 16 L at CHORD, is 0 mod L and
    // drops out of cp0, but its code-Doppler part, 16 L * dop_frac (16 ms of code times the
    // code Doppler), does not, and neither part is 0 mod n_nh * L. Until 2026-10-18 the
    // advance was taken over S_snap alone, which left exactly that on every cp0 and cp_long:
    // a Doppler lever of one replica period, 16 ms at CHORD, on the broker's clock solve,
    // joint feed and search monitor (#207), and cp_long one period (16 of 20) off.
    //
    // The product is in long double, as in window_advance_chips: s_rel is exact in a 64-bit
    // mantissa and the reduced result is good to ~3e-7 chips, where a double gives ~0.5
    // chips at 2e15 samples. (An earlier form reduced snap_start_hop modulo Mp first, which
    // assumes Mp * fft_len * cps is exactly 16 L in floating point; it is not, and the
    // rounding, times ~4e7 periods, is ~1e-3 chips.)
    const long long s_rel = snap_start_hop * (long long)fft_len - anchor;
    const long double adv = (long double)s_rel * (long double)cps_d;
    out.cp0 = std::fmod(best_cp - (double)reduce(adv, (long double)L), L);
    if (out.cp0 < 0.0)
        out.cp0 += L;

    // A bank with no separate overlay holds its whole code: a code with the overlay tiled in
    // (GPS_L5_Q_NH, whose replica period spans the NH20) or one with no overlay at all. Its
    // phases mod L are then the long ones, and the lift below is 0 mod L.
    if (n_nh > 1 ? best_nh < 0 : bank.secondary_length() > 0)
        return out;

    // Long-code phase, mod n_nh*L: the phase a tracker despreading the overlaid code needs. A
    // phase known only mod L leaves the overlay period unknown, so best_cp is lifted into the
    // long code by the alignment the acquire measured, plus the whole primary periods inside
    // the correlation lag, and the same advance as above is removed at the long length.
    //
    // The lag spans one replica period (16 primary periods at CHORD), but best_cp is reduced
    // mod one period, so its whole-period count is taken from peak_tau_samples. The overlay is
    // 20 periods and 16 is not 0 mod 20, so best_nh alone cannot carry it. The lag is known
    // only modulo the replica span, so the count is read as a signed residual, [0,16) folded to
    // (-8,+8]: the acquire searches alignment and lag jointly, and the winning pair leaves a
    // small residual lag. The unfolded count would be wrong for every negative lag.
    const double tau_chips = (double)peak_tau_samples * bank.chip_rate_hz() / sample_rate;
    const int lag_span_periods =
        (int)std::llround((double)Mp * (double)fft_len * cps / L); // 16 at CHORD
    int lag_periods = 0;
    if (lag_span_periods > 0) {
        const int raw = (int)std::floor(tau_chips / L) % lag_span_periods;
        lag_periods = ((raw % lag_span_periods) + lag_span_periods) % lag_span_periods;
        if (lag_periods > lag_span_periods / 2)
            lag_periods -= lag_span_periods; // fold to the signed residual
    }
    // Lift into the long code: measured alignment plus the lag's period count, in primary
    // periods.
    const double lift = ((double)best_nh + (double)lag_periods) * L;

    const long double LL = (long double)L * (long double)n_nh;
    double cpl = std::fmod(best_cp + lift - (double)reduce(adv, LL), (double)LL);
    if (cpl < 0.0)
        cpl += (double)LL;
    out.cp_long = cpl;

    // The same phase referred to the snapshot, which is what should be transported. best_cp is
    // the argument of a replica at `anchor` that matches the data at the snapshot, so the
    // data's phase there is best_cp lifted plus the anchor's own advance: a fixed ~1.6e5 chips
    // (L5 at CHORD) with a Doppler sensitivity of ~1e-4 chips/Hz, against thousands of
    // chips/Hz for cp0. Done here rather than with bank.phase_from_arg(), which reduces mod L.
    //
    // The epoch is the hop's last sample (anchor + fft_len - 1), the reference every phase on
    // the C++ side shares (ChannelizedReplicaBank::window_advance_chips, phase_from_arg,
    // arg_from_phase, propagate_seed and the e2e harness), so cp_at_ref is comparable with the
    // tracker's own propagation, and cp_at_ref mod L == phase_from_arg(cp0, S_snap, dop) at
    // every Doppler (tests/boost/test_gnss_channelized_acquire.cpp pins this). cp0 above is
    // referred back from the hop's first sample, so a phase rebuilt from cp0 at the first
    // sample of ref_hop sits (fft_len-1)*cps below cp_at_ref by construction; consumers that
    // mix the two fields convert (gnss_broker/fits.py seed_phase_at_ref).
    const long double a_adv = (long double)(anchor + (long long)fft_len - 1) * (long double)cps_d;
    double phr = std::fmod(best_cp + lift + (double)reduce(a_adv, LL), (double)LL);
    if (phr < 0.0)
        phr += (double)LL;
    out.cp_at_ref = phr;
    return out;
}

int period_label(const ChannelizedReplicaBank& bank, int nh, int n_nh, long peak_tau_samples,
                 double sample_rate) {
    if (nh < 0 || n_nh <= 1)
        return nh;
    // detection_phase's lag_periods.
    const double L = (double)bank.code_length();
    const double cps = bank.chip_rate_hz() / sample_rate;
    const double tau_chips = (double)peak_tau_samples * bank.chip_rate_hz() / sample_rate;
    const int span =
        (int)std::llround((double)bank.repl_period_hops() * (double)bank.fft_len() * cps / L);
    int lag = 0;
    if (span > 0) {
        lag = ((int)std::floor(tau_chips / L) % span + span) % span;
        if (lag > span / 2)
            lag -= span;
    }
    return ((nh + lag) % n_nh + n_nh) % n_nh;
}

SeedPropagation propagate_seed(const ChannelizedReplicaBank& bank, const SeedState& sd,
                               long long hop0, double sample_rate, double carrier_hz,
                               double trim_chips) {
    SeedPropagation out;
    const int fft_len = bank.fft_len();
    const double dh = (double)(hop0 - sd.ref_hop);
    const double dt = dh * (double)fft_len / sample_rate;
    out.doppler_hz = sd.doppler_hz + (sd.dop_rate + 0.5 * sd.dop_rate2 * dt) * dt;

    // The phase advances at the true code rate: nominal scaled by the code Doppler. The seed's
    // cp_rate is a residual; the geometric code Doppler is fed forward here, as the replica
    // generator feeds it forward through cps(dop).
    const double chips_per_hop =
        // eff_chip_rate, not chip_rate_hz: phase_now goes to arg_from_phase, which works in
        // combined chips (it subtracts window_advance_chips, built from the combined rate, and
        // divides by comb_mult). The two rates differ only when comb_mult > 1 (TDM and BOC).
        bank.eff_chip_rate() * (double)fft_len / sample_rate
        * (1.0 + bank.code_doppler_sign * sd.doppler_hz / bank.carrier_hz());
    const double quad = 0.5 * (bank.chip_rate_hz() / carrier_hz) * sd.dop_rate * dt * dt;
    const double cubic = (bank.chip_rate_hz() / carrier_hz) * sd.dop_rate2 * dt * dt * dt / 6.0;

    // The seed's phase_ref_chips is in component chips (CM chips for GPS_L2C_CM), the unit of
    // code_phase_chips, cp_at_ref and the broker (gnss_broker/fits.py seed_phase_at_ref).
    // phase_from_arg returns combined chips (comb_mult * arg + advance), as are chips_per_hop
    // and arg_from_phase's input, so the phase branch scales by comb_mult on entry. cp_rate,
    // quad, cubic and trim_chips are added unscaled.
    out.phase_ref =
        (sd.phase_ref_chips >= 0.0)
            ? (double)bank.comb_mult() * sd.phase_ref_chips
            : bank.phase_from_arg(sd.cp_chips, sd.ref_hop * (long long)fft_len, sd.doppler_hz);
    out.phase_now = out.phase_ref + (chips_per_hop + sd.cp_rate) * dh + quad + cubic + trim_chips;
    out.cp = bank.arg_from_phase(out.phase_now, hop0 * (long long)fft_len, out.doppler_hz);
    return out;
}

bool seed_plausible(const SeedPropagation& pr, double ctrim_hz, double carrier_hz) {
    // Written so that a NaN fails.
    return std::fabs(pr.doppler_hz + ctrim_hz) <= SEED_MAX_DOPPLER_FRAC * carrier_hz
           && std::fabs(pr.phase_now) <= 1e15 && std::isfinite(pr.cp);
}

} // namespace gnss
