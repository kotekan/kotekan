#define BOOST_TEST_MODULE "test_gnss_channelized_acquire"

#include "dspPfbPrototype.hpp"         // for pfb_prototype
#include "gnssChannelizedAcquire.hpp"  // for channelized_accumulate, channelized_peak
#include "gnssChannelizedDespread.hpp" // for channelized_despread (cp refine, as the stage does)
#include "gnssChannelizedReplica.hpp"  // for ChannelizedReplicaBank (real production replica)
#include "gnssSeedTransport.hpp"       // for detection_phase, period_label, propagate_seed,
                                       // seed_plausible
#include "gnssSignal.hpp"              // for signal_by_name, SignalDescriptor
#include "gpsCACode.hpp"               // for generate_ca_code

#include <boost/test/included/unit_test.hpp>
#include <cmath>
#include <complex>
#include <limits>
#include <random>
#include <vector>

using cf = std::complex<float>;

namespace {

constexpr double CHIP_RATE = 1.023e6;
constexpr int SP = 4;                 // samples per chip
constexpr double FS = CHIP_RATE * SP; // 4.092 MHz
constexpr int N = 31;                 // channels (31 | 4092, one period)
constexpr int P = 4;                  // PFB taps
constexpr long CODE_LEN = 1023;
constexpr int NS = CODE_LEN * SP; // 4092 = one code period
constexpr int M = NS / N;         // 132 hops

std::vector<int8_t> ca(int prn) {
    auto a = gps::generate_ca_code(prn);
    return std::vector<int8_t>(a.begin(), a.end());
}

// Reproducible standard-normal sample by Box-Muller on the engine's raw output;
// std::normal_distribution gives different sequences under libc++ and libstdc++.
double gauss(std::mt19937& rng) {
    const double u1 = (rng() + 1.0) / 4294967297.0; // (0,1), excludes 0 for log
    const double u2 = (rng() + 1.0) / 4294967297.0;
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * M_PI * u2);
}

// Wideband baseband signal at code phase `cp` chips, Doppler `fd` Hz, amp `amp`.
std::vector<cf> gen(int prn, double cp, double fd, cf amp) {
    auto code = ca(prn);
    std::vector<cf> s(NS);
    for (int n = 0; n < NS; ++n) {
        long idx = (long)std::floor(cp + n * CHIP_RATE / FS) % CODE_LEN;
        if (idx < 0)
            idx += CODE_LEN;
        const double ph = 2.0 * M_PI * fd * n / FS;
        s[n] = amp * (float)code[idx] * cf(std::cos(ph), std::sin(ph));
    }
    return s;
}

std::vector<int> energy_covering(const std::vector<std::vector<cf>>& repl) {
    std::vector<double> e(N, 0.0);
    double emax = 0.0;
    for (int c = 0; c < N; ++c) {
        for (const cf& v : repl[c])
            e[c] += std::norm(v);
        emax = std::max(emax, e[c]);
    }
    std::vector<int> cov;
    for (int c = 0; c < N; ++c)
        if (e[c] > 0.05 * emax)
            cov.push_back(c);
    return cov;
}

// Windowed-DFT filterbank folded newest first (dsp::pfb_push / pfb_fold), as
// ChannelizedReplicaBank and the CHORD F-engine fold, so its fine-lag axis runs against the coarse
// one as gnss::FINE_LAG_SIGN_PFB says. Channels come out in natural DFT order, or with DC moved
// to the centre (fftshift, the fftwEngine convention). The delay line is warmed from the periodic
// tail so the first hop is circular, matching the acquire's circular correlation.
std::vector<std::vector<cf>> analyze(const std::vector<cf>& x, int Nc,
                                     const std::vector<float>& proto, bool fftshift) {
    const int Ns = (int)x.size();
    const int Mh = Ns / Nc;
    std::vector<cf> hist((size_t)Nc * P, cf(0.0f, 0.0f)), block(Nc), v(Nc), spec(Nc);
    std::vector<std::vector<cf>> ch(Nc, std::vector<cf>(Mh));
    auto do_hop = [&](int m, bool store) {
        for (int i = 0; i < Nc; ++i)
            block[i] = x[(((long)m * Nc + i) % Ns + Ns) % Ns];
        dsp::pfb_push(hist.data(), block.data(), Nc, P);
        if (!store)
            return;
        dsp::pfb_fold(hist.data(), proto.data(), Nc, P, v.data());
        for (int k = 0; k < Nc; ++k) {
            cf X(0.0f, 0.0f);
            for (int p = 0; p < Nc; ++p) {
                const double a = -2.0 * M_PI * k * p / Nc;
                X += v[p] * cf(std::cos(a), std::sin(a));
            }
            spec[k] = X;
        }
        for (int j = 0; j < Nc; ++j)
            ch[j][m] = fftshift ? spec[(j + Nc / 2) % Nc] : spec[j]; // fftshift: DC at j = Nc/2
    };
    for (int w = 0; w < P - 1; ++w)
        do_hop(Mh - (P - 1) + w, false); // warm history from the tail
    for (int m = 0; m < Mh; ++m)
        do_hop(m, true);
    return ch;
}

// The N-channel bank over one code period (M hops), in natural order.
std::vector<std::vector<cf>> stft(const std::vector<cf>& x, const std::vector<float>& proto) {
    return analyze(x, N, proto, false);
}

std::vector<int> energy_covering_n(const std::vector<std::vector<cf>>& repl, int Nc) {
    std::vector<double> e(Nc, 0.0);
    double emax = 0.0;
    for (int c = 0; c < Nc; ++c) {
        for (const cf& v : repl[c])
            e[c] += std::norm(v);
        emax = std::max(emax, e[c]);
    }
    std::vector<int> cov;
    for (int c = 0; c < Nc; ++c)
        if (e[c] > 0.05 * emax)
            cov.push_back(c);
    return cov;
}

// Single-window acquire: one channelized_accumulate into a fresh surface, then channelized_peak.
gnss::AcquisitionResult
channelized_acquire(const std::vector<std::vector<cf>>& data_ch,
                    const std::vector<std::vector<cf>>& repl0_ch, const std::vector<int>& covering,
                    const std::vector<double>& doppler_grid, double sample_rate, double chip_rate,
                    int num_chan, long code_length, const std::vector<int>& chan_freq = {},
                    int samples_per_hop = 0) {
    std::vector<double> surf;
    gnss::AcquireWorkspace ws;
    const auto dims =
        gnss::channelized_accumulate(data_ch, repl0_ch, covering, doppler_grid, sample_rate,
                                     num_chan, surf, ws, chan_freq, samples_per_hop);
    return gnss::channelized_peak(surf, dims, doppler_grid, sample_rate, chip_rate, code_length);
}

} // namespace

BOOST_AUTO_TEST_CASE(recovers_with_fftwengine_convention) {
    // Even Nc dividing one code period (4092 = 2^2*3*11*31): Nc=12, DC at bin 6.
    constexpr int Nc = 12;
    const auto proto = dsp::pfb_prototype(Nc, P, dsp::Window::Hamming);
    const long true_tau = 20; // q=1, s=8 -> exercises fine lag
    const double true_dop = 200.0;

    auto data =
        analyze(gen(5, true_tau * CHIP_RATE / FS, true_dop, cf(1.0f, 0.0f)), Nc, proto, true);
    auto repl0 = analyze(gen(5, 0.0, 0.0, cf(1.0f, 0.0f)), Nc, proto, true);
    const auto cov = energy_covering_n(repl0, Nc);

    // fftshifted bank: DC at channel Nc/2, so chan_freq = j - Nc/2.
    std::vector<int> chan_freq;
    for (int c : cov)
        chan_freq.push_back(c - Nc / 2);

    const std::vector<double> grid = {-400, -200, 0, 200, 400};
    auto r = channelized_acquire(data, repl0, cov, grid, FS, CHIP_RATE, Nc, CODE_LEN, chan_freq);
    BOOST_CHECK_LT(std::abs(r.doppler_hz - true_dop),
                   100.0); // sub-grid refine: within half a 200 Hz cell
    BOOST_CHECK_LE(std::abs(r.peak_tau_samples - true_tau), (long)SP);
    BOOST_CHECK_GT(r.snr, 15.0);
}

BOOST_AUTO_TEST_CASE(recovers_code_phase_and_doppler) {
    const auto proto = dsp::pfb_prototype(N, P, dsp::Window::Hamming);
    const long true_tau = 50; // not hop-aligned: q=1, s=19 -> exercises fine lag
    const double true_dop = 200.0;

    const double cp = true_tau * CHIP_RATE / FS;
    auto data = stft(gen(5, cp, true_dop, cf(1.0f, 0.0f)), proto);
    auto repl0 = stft(gen(5, 0.0, 0.0, cf(1.0f, 0.0f)), proto);
    const auto cov = energy_covering(repl0);

    const std::vector<double> grid = {-400, -200, 0, 200, 400};
    auto r = channelized_acquire(data, repl0, cov, grid, FS, CHIP_RATE, N, CODE_LEN);

    BOOST_CHECK_LT(std::abs(r.doppler_hz - true_dop),
                   100.0); // sub-grid refine: within half a 200 Hz cell
    BOOST_CHECK_LE(std::abs(r.peak_tau_samples - true_tau), (long)SP); // within one chip
    BOOST_CHECK_GT(r.snr, 20.0);                                       // sharp peak
}

BOOST_AUTO_TEST_CASE(hop_aligned_phase_recovered) {
    const auto proto = dsp::pfb_prototype(N, P, dsp::Window::Hamming);
    const long true_tau = 2 * N; // exactly two hops: s=0
    auto data = stft(gen(12, true_tau * CHIP_RATE / FS, 0.0, cf(1.0f, 0.0f)), proto);
    auto repl0 = stft(gen(12, 0.0, 0.0, cf(1.0f, 0.0f)), proto);

    const std::vector<double> grid = {-200, 0, 200};
    auto r =
        channelized_acquire(data, repl0, energy_covering(repl0), grid, FS, CHIP_RATE, N, CODE_LEN);
    BOOST_CHECK_LT(std::abs(r.doppler_hz), 100.0); // sub-grid refine: ~0 within half a cell
    BOOST_CHECK_LE(std::abs(r.peak_tau_samples - true_tau), (long)SP);
}

BOOST_AUTO_TEST_CASE(wrong_prn_has_low_snr) {
    const auto proto = dsp::pfb_prototype(N, P, dsp::Window::Hamming);
    auto data = stft(gen(5, 40.0 * CHIP_RATE / FS, 0.0, cf(1.0f, 0.0f)), proto);
    auto repl0 = stft(gen(7, 0.0, 0.0, cf(1.0f, 0.0f)), proto); // different PRN

    const std::vector<double> grid = {-200, 0, 200};
    auto r =
        channelized_acquire(data, repl0, energy_covering(repl0), grid, FS, CHIP_RATE, N, CODE_LEN);
    BOOST_CHECK_LT(r.snr, 12.0); // no coherent peak for the wrong code
}

// channelized_acquire (above) is channelized_accumulate over one window plus channelized_peak;
// calling the two directly with a caller-owned AcquireWorkspace must reproduce it exactly and
// report the expected surface dimensions.
BOOST_AUTO_TEST_CASE(accumulate_peak_matches_wrapper) {
    const auto proto = dsp::pfb_prototype(N, P, dsp::Window::Hamming);
    const long true_tau = 50;
    const double true_dop = 200.0;
    auto data = stft(gen(5, true_tau * CHIP_RATE / FS, true_dop, cf(1.0f, 0.0f)), proto);
    auto repl0 = stft(gen(5, 0.0, 0.0, cf(1.0f, 0.0f)), proto);
    const auto cov = energy_covering(repl0);
    const std::vector<double> grid = {-400, -200, 0, 200, 400};

    auto rw = channelized_acquire(data, repl0, cov, grid, FS, CHIP_RATE, N, CODE_LEN);

    gnss::AcquireWorkspace ws;
    std::vector<double> surf;
    const auto dims = gnss::channelized_accumulate(data, repl0, cov, grid, FS, N, surf, ws);
    auto rs = gnss::channelized_peak(surf, dims, grid, FS, CHIP_RATE, CODE_LEN);

    BOOST_CHECK_EQUAL(dims.n_dop, (int)grid.size());
    BOOST_CHECK_EQUAL(dims.Mp, M);  // repl0 hop-period
    BOOST_CHECK_EQUAL(dims.sph, N); // complex bank: hop == channel count (samples_per_hop=0)
    BOOST_CHECK_EQUAL(rs.peak_tau_samples, rw.peak_tau_samples);
    BOOST_CHECK_EQUAL(rs.doppler_hz, rw.doppler_hz);
    BOOST_CHECK_CLOSE(rs.snr, rw.snr, 1e-2);
}

// channelized_accumulate must read only the covering rows of repl0: GnssChannelizedSearch builds
// those rows alone and leaves the rest empty (7 rows of 8192 on a CHORD bank). Checked with a
// strong wrong-code replica in the non-covering rows and with empty ones; both must give the
// full replica's surface bit for bit.
BOOST_AUTO_TEST_CASE(accumulate_reads_only_covering_rows) {
    const auto proto = dsp::pfb_prototype(N, P, dsp::Window::Hamming);
    auto data = stft(gen(5, 50 * CHIP_RATE / FS, 200.0, cf(1.0f, 0.0f)), proto);
    auto repl0 = stft(gen(5, 0.0, 0.0, cf(1.0f, 0.0f)), proto);
    const auto cov = energy_covering(repl0);
    const std::vector<double> grid = {-400, -200, 0, 200, 400};
    BOOST_REQUIRE_LT(cov.size(), (size_t)N); // otherwise the test proves nothing

    gnss::AcquireWorkspace ws;
    std::vector<double> ref_surf;
    const auto ref_dims = gnss::channelized_accumulate(data, repl0, cov, grid, FS, N, ref_surf, ws);

    std::vector<bool> is_cov(N, false);
    for (int c : cov)
        is_cov[(size_t)c] = true;

    // (a) poison: a different PRN's replica in every non-covering row.
    auto poisoned = repl0;
    auto wrong = stft(gen(17, 300.0, -1000.0, cf(50.0f, 0.0f)), proto);
    for (int c = 0; c < N; ++c)
        if (!is_cov[(size_t)c])
            poisoned[(size_t)c] = wrong[(size_t)c];
    std::vector<double> p_surf;
    gnss::channelized_accumulate(data, poisoned, cov, grid, FS, N, p_surf, ws);

    // (b) banded: non-covering rows empty, as the search builds them.
    auto banded = std::vector<std::vector<cf>>((size_t)N);
    for (int c : cov)
        banded[(size_t)c] = repl0[(size_t)c];
    std::vector<double> b_surf;
    const auto b_dims = gnss::channelized_accumulate(data, banded, cov, grid, FS, N, b_surf, ws);

    BOOST_CHECK_EQUAL(b_dims.Mp, ref_dims.Mp);
    BOOST_REQUIRE_EQUAL(p_surf.size(), ref_surf.size());
    BOOST_REQUIRE_EQUAL(b_surf.size(), ref_surf.size());
    for (size_t i = 0; i < ref_surf.size(); ++i) {
        BOOST_REQUIRE_EQUAL(p_surf[i], ref_surf[i]); // bit-identical: poison never read
        BOOST_REQUIRE_EQUAL(b_surf[i], ref_surf[i]); // bit-identical: banded == full
    }
}

// With combed covering channels the fine-lag axis is stored for one period only, and that must
// be exact: the stored period must equal the full-width surface computed from the definition,
// and channelized_peak must give the same peak cell, Doppler and SNR on both. On CHORD's
// stride-16 comb this saves 16x.
BOOST_AUTO_TEST_CASE(fine_lag_period_is_exact) {
    const auto proto = dsp::pfb_prototype(N, P, dsp::Window::Hamming);
    auto data = stft(gen(5, 50 * CHIP_RATE / FS, 200.0, cf(1.0f, 0.0f)), proto);
    auto repl0 = stft(gen(5, 0.0, 0.0, cf(1.0f, 0.0f)), proto);
    const std::vector<double> grid = {-400, -200, 0, 200, 400};

    // A combed covering set: stride 3 with sph = 30, so gcd(3, 30) = 3 and the stored period is
    // 10. The stft bank's own sph, N = 31, is prime and would store the full width.
    const std::vector<int> cov = {0, 3, 6, 9};
    const int sph = 30;
    std::vector<std::vector<std::vector<cf>>> Pall(cov.size());
    for (size_t ci = 0; ci < cov.size(); ++ci) {
        gnss::AcquireWorkspace w;
        Pall[ci] = gnss::channel_correlate(data[(size_t)cov[ci]], repl0[(size_t)cov[ci]], grid, FS,
                                           sph, w);
    }

    std::vector<double> surf;
    const auto dims = gnss::aggregate_accumulate(Pall, cov, sph, surf);
    BOOST_REQUIRE_EQUAL(dims.sph, sph);
    BOOST_REQUIRE_EQUAL(dims.s_stored, 10); // gcd(3, 30) = 3 -> period 10
    BOOST_REQUIRE_EQUAL((long)surf.size(), (long)dims.n_dop * dims.Mp * 10);

    // Compute the full-width surface from the definition and check the stored one is exactly one
    // period of it.
    const int nd = dims.n_dop, Mp = dims.Mp;
    for (int d = 0; d < nd; ++d)
        for (int q = 0; q < Mp; ++q)
            for (int s = 0; s < sph; ++s) {
                std::complex<double> D(0.0, 0.0);
                for (size_t ci = 0; ci < cov.size(); ++ci) {
                    const double a = 2.0 * M_PI * cov[ci] * s / sph;
                    D += std::complex<double>(Pall[ci][d][q].real(), Pall[ci][d][q].imag())
                         * std::complex<double>(std::cos(a), std::sin(a));
                }
                const double want = std::norm(D);
                const double got = surf[((long)d * Mp + q) * 10 + (s % 10)];
                // 1e-5 relative: production builds the ramp and D in float32 so the s-loop
                // vectorizes, ~2e-6 from this double reference. A wrong period is O(1).
                BOOST_REQUIRE_SMALL(got - want, 1e-5 * std::max(1.0, want));
            }

    // channelized_peak must pick the same cell on the stored surface as on the full-width one
    // tiled from it. SNR is a surface mean, so it would shift if the copies were not uniform.
    std::vector<double> wide((size_t)nd * Mp * sph);
    for (int d = 0; d < nd; ++d)
        for (int q = 0; q < Mp; ++q)
            for (int s = 0; s < sph; ++s)
                wide[((size_t)d * Mp + q) * sph + s] = surf[((long)d * Mp + q) * 10 + (s % 10)];

    const gnss::AcquisitionSurface wide_dims{nd, Mp, sph, sph};
    const auto r_red = gnss::channelized_peak(surf, dims, grid, FS, CHIP_RATE, CODE_LEN);
    const auto r_wide = gnss::channelized_peak(wide, wide_dims, grid, FS, CHIP_RATE, CODE_LEN);
    // The same cell gives the same delay up to the fold: each surface folds the fine index to a
    // signed half of its own period (10 stored, 30 wide), so a peak column in the upper half of
    // the stored period reads exactly one stored period away. The comb cannot tell those apart.
    const long dtau = r_red.peak_tau_samples - r_wide.peak_tau_samples;
    BOOST_CHECK_EQUAL(dtau % 10, 0L);
    BOOST_CHECK_LE(std::abs(dtau), 10L);
    BOOST_CHECK_EQUAL(r_red.doppler_hz, r_wide.doppler_hz);
    BOOST_CHECK_CLOSE(r_red.snr, r_wide.snr, 1e-9);
}

// Re-accumulating the same noiseless window K times scales the |D|^2 surface (and
// its peak) by K, leaving the peak/mean ratio and the recovered lag/Doppler
// unchanged -- the basic invariant the incoherent accumulator must satisfy.
BOOST_AUTO_TEST_CASE(accumulation_scales_surface_linearly) {
    const auto proto = dsp::pfb_prototype(N, P, dsp::Window::Hamming);
    const long true_tau = 50;
    const double true_dop = 200.0;
    auto data = stft(gen(5, true_tau * CHIP_RATE / FS, true_dop, cf(1.0f, 0.0f)), proto);
    auto repl0 = stft(gen(5, 0.0, 0.0, cf(1.0f, 0.0f)), proto);
    const auto cov = energy_covering(repl0);
    const std::vector<double> grid = {-400, -200, 0, 200, 400};

    gnss::AcquireWorkspace ws;
    std::vector<double> surf1, surfK;
    const auto dims1 = gnss::channelized_accumulate(data, repl0, cov, grid, FS, N, surf1, ws);
    constexpr int K = 5;
    gnss::AcquisitionSurface dimsK{};
    for (int k = 0; k < K; ++k)
        dimsK = gnss::channelized_accumulate(data, repl0, cov, grid, FS, N, surfK, ws);

    auto r1 = gnss::channelized_peak(surf1, dims1, grid, FS, CHIP_RATE, CODE_LEN);
    auto rK = gnss::channelized_peak(surfK, dimsK, grid, FS, CHIP_RATE, CODE_LEN);

    BOOST_CHECK_EQUAL(rK.peak_tau_samples, r1.peak_tau_samples);
    BOOST_CHECK_EQUAL(rK.doppler_hz, r1.doppler_hz);
    BOOST_CHECK_CLOSE(rK.peak, K * r1.peak, 1e-2); // surface scales by K
    BOOST_CHECK_CLOSE(rK.snr, r1.snr, 1e-2);       // ratio invariant
}

// A signal too weak to acquire in one window (a noise spike wins the surface) is
// recovered once enough independent-noise windows are integrated incoherently --
// the sensitivity mechanism the accumulation exists for.
BOOST_AUTO_TEST_CASE(accumulation_recovers_weak_signal_under_noise) {
    const auto proto = dsp::pfb_prototype(N, P, dsp::Window::Hamming);
    const long true_tau = 50;
    const double true_dop = 200.0;
    const double cp = true_tau * CHIP_RATE / FS;
    constexpr float AMP = 0.30f;  // per-sample signal amplitude
    constexpr float SIGMA = 6.0f; // per-I/Q noise sigma (signal well below noise)
    constexpr int K = 32;

    auto repl0 = stft(gen(5, 0.0, 0.0, cf(1.0f, 0.0f)), proto);
    const auto cov = energy_covering(repl0);
    const std::vector<double> grid = {-400, -200, 0, 200, 400};

    std::mt19937 rng(2024u);

    gnss::AcquireWorkspace ws;
    std::vector<double> surf;
    gnss::AcquisitionSurface dims{};
    long tau1 = 0;
    for (int k = 0; k < K; ++k) {
        auto wb = gen(5, cp, true_dop, cf(AMP, 0.0f));
        for (auto& v : wb)
            v += cf((float)(SIGMA * gauss(rng)), (float)(SIGMA * gauss(rng)));
        dims = gnss::channelized_accumulate(stft(wb, proto), repl0, cov, grid, FS, N, surf, ws);
        if (k == 0) {
            std::vector<double> s1(surf); // first-window-only surface
            tau1 = gnss::channelized_peak(s1, dims, grid, FS, CHIP_RATE, CODE_LEN).peak_tau_samples;
        }
    }
    auto rK = gnss::channelized_peak(surf, dims, grid, FS, CHIP_RATE, CODE_LEN);

    BOOST_CHECK_GT(std::abs(tau1 - true_tau), (long)SP); // single window: misses
    BOOST_CHECK_LT(std::abs(rK.doppler_hz - true_dop),
                   100.0); // K windows: Doppler right (sub-grid refine)
    BOOST_CHECK_LE(std::abs(rK.peak_tau_samples - true_tau), (long)SP); // ...and code phase
}

// --------------------------------------------------------------------------------------------
// L2C through the real ChannelizedReplicaBank (time-multiplexed CM/CL) and a single-window acquire,
// at a 5 MSPS real front end with N = 12 and f_off = Fs/4.
namespace {
constexpr double FS_L2C = 5.0e6;    // 5 MSPS real
constexpr double FOFF_L2C = 1.25e6; // IF = Fs/4
constexpr int N_L2C = 12;
constexpr int TAPS_L2C = 4;
} // namespace

// A known L2C code phase and Doppler, generated and matched through the replica bank over one
// replica period (an integer number of code periods), is recovered with a sharp peak.
BOOST_AUTO_TEST_CASE(l2c_single_window_acquire_recovers) {
    const gnss::SignalDescriptor* sig = gnss::signal_by_name("GPS_L2C_CM");
    BOOST_REQUIRE(sig != nullptr);
    gnss::ChannelizedReplicaBank bank(*sig, FS_L2C, FOFF_L2C, N_L2C, TAPS_L2C, dsp::Window::Hamming,
                                      {1});
    const int fft_len = 2 * N_L2C; // 24 real samples / hop (r2c)
    const int Mp =
        bank.repl_period_hops(); // 12500 hops = 3 code periods (24 does not divide 100000)
    const long long anchor = (long long)Mp * fft_len; // warm-up reads the periodic code

    // repl0 (code 0, Doppler 0) over one replica period; covering = channels carrying energy.
    auto repl0 = bank.channels(0, anchor, 0.0, 0.0, Mp); // [N][Mp], natural-order r2c
    const auto cov = energy_covering_n(repl0, N_L2C);
    BOOST_REQUIRE(!cov.empty());

    const double true_cp = 137.0;  // CM chips (sub-chip / sub-hop lag exercised)
    const double true_dop = 200.0; // Hz
    auto data = bank.channels(0, anchor, true_cp, true_dop, Mp);

    const std::vector<double> grid = {-400, -200, 0, 200, 400};
    // As the stage does: samples_per_hop = fft_len (r2c), chan_freq = covering (natural order),
    // code phase in component CM chips (sig->chip_rate_hz, code_length).
    auto r = channelized_acquire(data, repl0, cov, grid, FS_L2C, sig->chip_rate_hz, N_L2C,
                                 sig->code_length, cov, fft_len);

    BOOST_TEST_MESSAGE("L2C single-window: snr=" << r.snr << " dop=" << r.doppler_hz
                                                 << " cp=" << r.code_phase_chips << " (true "
                                                 << true_cp << ")");
    BOOST_CHECK_LT(std::abs(std::abs(r.doppler_hz) - true_dop),
                   100.0);       // grid value (sign per bank convention)
    BOOST_CHECK_GT(r.snr, 15.0); // sharp coherent peak
    double cp_err = std::fabs(r.code_phase_chips - true_cp);
    cp_err = std::min(cp_err, (double)sig->code_length - cp_err);
    BOOST_CHECK_LT(cp_err, 2.0); // within ~1 CM chip
}

// The incoherent search sums contiguous coherent windows, so a window must span an integer
// number of code periods. At N = 12, Fs = 5 MHz one L2C CM period is 100000 samples
// = 4166.67 hops: a 4166-hop window advances the code phase by 99984 mod 100000 = -16 samples
// per window, so the |D|^2 peak walks and the sum smears it away. The 12500-hop replica period
// (3 code periods) keeps the peak stationary.
BOOST_AUTO_TEST_CASE(l2c_incoherent_window_must_span_integer_code_periods) {
    const gnss::SignalDescriptor* sig = gnss::signal_by_name("GPS_L2C_CM");
    BOOST_REQUIRE(sig != nullptr);
    gnss::ChannelizedReplicaBank bank(*sig, FS_L2C, FOFF_L2C, N_L2C, TAPS_L2C, dsp::Window::Hamming,
                                      {1});
    const int fft_len = 2 * N_L2C;
    const int Mp = bank.repl_period_hops(); // 12500 hops = 3 code periods
    const long long anchor = (long long)Mp * fft_len;

    auto repl0 = bank.channels(0, anchor, 0.0, 0.0, Mp);
    const auto cov = energy_covering_n(repl0, N_L2C);
    BOOST_REQUIRE(!cov.empty());

    const double true_cp = 137.0, true_dop = 200.0;
    const int nwin_int = 4;              // 4 integer-period windows
    const int snap_hops = nwin_int * Mp; // 50000 hops = 12 code periods of continuous signal
    auto snap = bank.channels(0, anchor, true_cp, true_dop, snap_hops);
    const std::vector<double> grid = {-400, -200, 0, 200, 400};

    // Slice contiguous windows of `hpr` hops out of the snapshot and integrate |D|^2, as
    // GnssChannelizedSearch::search_snapshot does. Returns the surface peak/mean SNR.
    auto run = [&](int hpr) {
        gnss::AcquireWorkspace ws;
        std::vector<double> surf;
        gnss::AcquisitionSurface dims{};
        const int nwin = snap_hops / hpr;
        std::vector<std::vector<cf>> dch(N_L2C, std::vector<cf>(hpr));
        for (int w = 0; w < nwin; ++w) {
            for (int c = 0; c < N_L2C; ++c)
                for (int m = 0; m < hpr; ++m)
                    dch[c][m] = snap[c][(size_t)w * hpr + m];
            dims = gnss::channelized_accumulate(dch, repl0, cov, grid, FS_L2C, N_L2C, surf, ws, cov,
                                                fft_len);
        }
        return gnss::channelized_peak(surf, dims, grid, FS_L2C, sig->chip_rate_hz, sig->code_length)
            .snr;
    };

    const double snr_int = run(Mp);    // 12500 hops = 3 code periods (integer) -> stationary peak
    const double snr_live = run(4166); // ~1 period, not an integer number of periods -> smears

    BOOST_TEST_MESSAGE("L2C incoherent snr: integer-period(12500)=" << snr_int
                                                                    << "  live(4166)=" << snr_live);
    BOOST_CHECK_GT(snr_int, 15.0);           // legal window detects
    BOOST_CHECK_LT(snr_live, snr_int * 0.5); // non-integer window smears the peak away
}

// L5 Q5 at a 20 MSPS real front end (N = 10, f_off = Fs/4). It passes the central ~10 MHz of
// L5's ~20 MHz main lobe; the bank band-limits the replica the same way, so the despread stays
// matched. fft_len = 20 divides the 20000-sample code period, so the search window is exactly
// one 1 ms period, within one NH20 chip.
BOOST_AUTO_TEST_CASE(l5_single_window_acquire_recovers) {
    const gnss::SignalDescriptor* sig = gnss::signal_by_name("GPS_L5_Q");
    BOOST_REQUIRE(sig != nullptr);
    constexpr double FS_L5 = 20.0e6;  // 20 MSPS real
    constexpr double FOFF_L5 = 5.0e6; // = Fs/4
    constexpr int N_L5 = 10;
    gnss::ChannelizedReplicaBank bank(*sig, FS_L5, FOFF_L5, N_L5, 4, dsp::Window::Hamming, {1});
    const int fft_len = 2 * N_L5;           // 20
    const int Mp = bank.repl_period_hops(); // 20000 / gcd(20,20000) = 1000 hops = 1 ms (1 period)
    const long long anchor = (long long)Mp * fft_len;
    BOOST_REQUIRE_EQUAL(Mp, 1000); // one code period is an integer number of hops at N=10

    auto repl0 = bank.channels(0, anchor, 0.0, 0.0, Mp);
    const auto cov = energy_covering_n(repl0, N_L5);
    BOOST_REQUIRE(!cov.empty());

    const double true_cp = 137.0; // L5 chips (~1.96 samples/chip -> sub-hop lag exercised)
    const double true_dop = 200.0;
    auto data = bank.channels(0, anchor, true_cp, true_dop, Mp);

    const std::vector<double> grid = {-400, -200, 0, 200, 400};
    auto r = channelized_acquire(data, repl0, cov, grid, FS_L5, sig->chip_rate_hz, N_L5,
                                 sig->code_length, cov, fft_len);

    BOOST_TEST_MESSAGE("L5 acquire: snr=" << r.snr << " dop=" << r.doppler_hz
                                          << " cp=" << r.code_phase_chips << " (true " << true_cp
                                          << ")  cov=" << cov.size() << " chans");
    BOOST_CHECK_LT(std::abs(std::abs(r.doppler_hz) - true_dop),
                   100.0);       // detects with the right Doppler
    BOOST_CHECK_GT(r.snr, 15.0); // strong peak
    // The acquire places the coarse lag to ~1 hop; with only ~half of L5's main lobe the
    // correlation peak is ~2x broader.
    const long true_tau = (long)std::llround(true_cp * FS_L5 / sig->chip_rate_hz);
    BOOST_CHECK_LE(std::abs(r.peak_tau_samples - true_tau), (long)(2 * fft_len));

    // The stage refines cp after the acquire with an exact-despread scan of +-1 hop
    // (refine_peak); the same scan here must land within a chip.
    const double cps = sig->chip_rate_hz / FS_L5; // chips per sample
    const double dop = -r.doppler_hz;             // r2c sign flip, as the stage applies
    double best_cp = r.code_phase_chips, best_pw = -1.0;
    for (int off = -fft_len; off <= fft_len; ++off) {
        const double cp = r.code_phase_chips + off * cps;
        const auto repl = bank.channels(0, anchor, cp, dop, Mp);
        std::vector<std::vector<cf>> d, rr;
        for (int c : cov) {
            d.push_back(data[c]);
            rr.push_back(repl[c]);
        }
        const double pw = std::norm(gnss::channelized_despread(d, rr).amplitude);
        if (pw > best_pw) {
            best_pw = pw;
            best_cp = cp;
        }
    }
    double cp_err = std::fabs(best_cp - true_cp);
    cp_err = std::min(cp_err, (double)sig->code_length - cp_err);
    BOOST_TEST_MESSAGE("L5 refined cp=" << best_cp << " (true " << true_cp << "), err " << cp_err
                                        << " chips");
    BOOST_CHECK_LT(cp_err, 1.0); // sub-chip after the refine
}

// gnss::detection_phase against the generator convention, at a snapshot far from the replica
// anchor and at Doppler. best_cp is the argument of a replica generated at `anchor` that
// matches the data at the snapshot start S_snap, and every generator forms
// C(n) = arg + n*cps*(1 + s*dop/f) over the ABSOLUTE sample index, so data generated with
// argument arg0 give
//     best_cp = arg0 + (S_snap - anchor)*cps_d   (mod L).
// The anchor's share of that advance is one replica period: its nominal part is 0 mod L and
// drops out of cp0, its code-Doppler part is not, and neither is 0 mod n_nh*L. Removing the
// advance over S_snap alone left the anchor's Doppler share on cp0 and cp_long, a Doppler
// lever of one replica period (16 ms at CHORD) on every search-derived clock offset (#207),
// and cp_long 16 of 20 periods off. The acquire tests above generate their data AT the anchor,
// where none of this shows, so this one generates them 3.2 days away.
BOOST_AUTO_TEST_CASE(detection_phase_removes_the_anchor_at_every_doppler) {
    const gnss::SignalDescriptor* sig = gnss::signal_by_name("GPS_L5_Q");
    BOOST_REQUIRE(sig != nullptr);
    constexpr double FS = 20.0e6;
    constexpr double FOFF = 5.0e6;
    constexpr int N = 10;
    gnss::ChannelizedReplicaBank bank(*sig, FS, FOFF, N, 4, dsp::Window::Hamming, {1});
    const int fft_len = 2 * N;
    const int Mp = bank.repl_period_hops();
    const long long anchor = (long long)Mp * fft_len;
    const double L = (double)sig->code_length;
    const int n_nh = 20;
    const double LL = L * n_nh;
    const double cps = sig->chip_rate_hz / FS;
    // 3.2 days in at 1e6 hops/s, off any replica-period boundary.
    const long long snap_hop = 276480000000LL + 123457LL;
    const long long S_snap = snap_hop * fft_len;
    BOOST_REQUIRE_NE(snap_hop % Mp, 0);
    const double arg0 = 137.0;
    // The argument of a replica at the anchor that matches data generated with arg0 at S_snap,
    // in long double as the generators and window_advance_chips do it (the product is ~3e12
    // chips, where a double is good to ~5e-4 chips).
    auto best_cp_for = [&](double dop) {
        const double cps_d = cps * (1.0 + bank.code_doppler_sign * dop / sig->carrier_hz);
        const long double adv = (long double)(S_snap - anchor) * (long double)cps_d;
        long double r = (long double)arg0 + adv;
        r -= std::floor(r / (long double)L) * (long double)L;
        return (double)r;
    };
    auto wrapL = [](double x, double m) {
        double r = std::fmod(x, m);
        if (r > 0.5 * m)
            r -= m;
        if (r <= -0.5 * m)
            r += m;
        return r;
    };

    // (1) The convention itself, by despreading: a replica at the anchor with that argument
    // matches data generated at S_snap, and one a chip either side does not. This pins the
    // nominal advance (3e12 chips here) to a chip; the anchor's Doppler share is L*dop/f =
    // 0.013 chip in this bank and below what a despread can place, so the Doppler half of the
    // convention rests on (2)-(4) below and on the harness at CHORD geometry
    // (scripts/gnss/e2e.cpp, 16 periods per anchor, a --dop sweep).
    {
        const double dop = 1500.0;
        const double pred = best_cp_for(dop);
        const auto data = bank.channels(0, S_snap, arg0, dop, Mp);
        const auto repl0 = bank.channels(0, anchor, 0.0, 0.0, Mp);
        const auto cov = energy_covering_n(repl0, N);
        BOOST_REQUIRE(!cov.empty());
        auto power_at = [&](double cp) {
            const auto repl = bank.channels(0, anchor, cp, dop, Mp);
            std::vector<std::vector<cf>> d, r;
            for (int c : cov) {
                d.push_back(data[c]);
                r.push_back(repl[c]);
            }
            return std::norm(gnss::channelized_despread(d, r).amplitude);
        };
        const double p0 = power_at(pred);
        const double pm = power_at(pred - 1.0);
        const double pp = power_at(pred + 1.0);
        BOOST_TEST_MESSAGE("anchor-replica match: P(pred)=" << p0 << " P(-1 chip)=" << pm
                                                            << " P(+1 chip)=" << pp);
        BOOST_CHECK_GT(p0, 4.0 * pm);
        BOOST_CHECK_GT(p0, 4.0 * pp);
    }

    // (2) cp0 gives the argument back at every Doppler, (3) cp_long agrees with it mod L and
    // (4) cp_at_ref mod L is cp0 re-advanced to the hop's last sample (phase_from_arg), the
    // identity gnss_broker/fits.py seed_phase_at_ref relies on. The lift (best_nh, peak_tau)
    // is a multiple of L and drops out of all three; its period count is the harness's
    // SEARCH/CP_LONG LEG period check, not this test's.
    for (double dop : {-4000.0, 0.0, 4000.0}) {
        const double best_cp = best_cp_for(dop);
        const gnss::DetectionPhase dp =
            gnss::detection_phase(bank, best_cp, /*best_nh*/ 7, n_nh, dop, snap_hop, anchor, FS,
                                  /*peak_tau_samples*/ 0);
        BOOST_TEST_MESSAGE("dop " << dop << ": best_cp " << best_cp << " -> cp0 " << dp.cp0
                                  << " cp_long " << dp.cp_long << " cp_at_ref " << dp.cp_at_ref);
        BOOST_CHECK_SMALL(wrapL(dp.cp0 - arg0, L), 1e-5);
        BOOST_REQUIRE_GE(dp.cp_long, 0.0);
        BOOST_REQUIRE_GE(dp.cp_at_ref, 0.0);
        BOOST_CHECK_LT(dp.cp_long, LL);
        BOOST_CHECK_SMALL(wrapL(dp.cp_long - dp.cp0, L), 1e-5);
        const double ph_cp0 = bank.phase_from_arg(dp.cp0, S_snap, dop);
        BOOST_CHECK_SMALL(wrapL(dp.cp_at_ref - ph_cp0, L), 1e-4);
    }
    // And the lever itself: cp0 must not move with Doppler by the anchor's advance. The toy
    // bank's anchor is one code period, so the old defect would be L*dop/f = 0.035 chips at
    // +-4 kHz; the tolerance above is 3500x tighter.
}

// A bank holding the whole code (GPS_L5_Q_NH, the NH20 tiled in) reports its long phases with
// n_nh = 1: cp_long is cp0 and cp_at_ref is cp0 re-advanced to the hop's last sample, both mod
// the tiled length. A bank holding only the primary of an overlaid code, searched without
// alignments, reports neither.
BOOST_AUTO_TEST_CASE(detection_phase_whole_code_bank) {
    const gnss::SignalDescriptor* tiled = gnss::signal_by_name("GPS_L5_Q_NH");
    const gnss::SignalDescriptor* primary = gnss::signal_by_name("GPS_L5_Q");
    BOOST_REQUIRE(tiled != nullptr && primary != nullptr);
    constexpr double FS = 20.0e6;
    constexpr double FOFF = 5.0e6;
    constexpr int N = 10;
    const int fft_len = 2 * N;
    const long long snap_hop = 276480000000LL + 123457LL;
    const long long S_snap = snap_hop * fft_len;
    const double dop = 1500.0;
    const double best_cp = 150137.0;
    auto wrap = [](double x, double m) {
        double r = std::fmod(x, m);
        if (r > 0.5 * m)
            r -= m;
        if (r <= -0.5 * m)
            r += m;
        return r;
    };

    gnss::ChannelizedReplicaBank bank(*tiled, FS, FOFF, N, 4, dsp::Window::Hamming, {1});
    const double L = (double)tiled->code_length;
    const long long anchor = (long long)bank.repl_period_hops() * fft_len;
    const gnss::DetectionPhase dp =
        gnss::detection_phase(bank, best_cp, 0, 1, dop, snap_hop, anchor, FS, 0);
    BOOST_TEST_MESSAGE("tiled: cp0 " << dp.cp0 << " cp_long " << dp.cp_long << " cp_at_ref "
                                     << dp.cp_at_ref);
    BOOST_REQUIRE_GE(dp.cp_long, 0.0);
    BOOST_REQUIRE_GE(dp.cp_at_ref, 0.0);
    BOOST_CHECK_LT(dp.cp_at_ref, L);
    BOOST_CHECK_SMALL(wrap(dp.cp_long - dp.cp0, L), 1e-6);
    BOOST_CHECK_SMALL(wrap(dp.cp_at_ref - bank.phase_from_arg(dp.cp0, S_snap, dop), L), 1e-4);

    gnss::ChannelizedReplicaBank pbank(*primary, FS, FOFF, N, 4, dsp::Window::Hamming, {1});
    const long long panchor = (long long)pbank.repl_period_hops() * fft_len;
    const gnss::DetectionPhase dq =
        gnss::detection_phase(pbank, 137.0, 0, 1, dop, snap_hop, panchor, FS, 0);
    BOOST_CHECK_EQUAL(dq.cp_long, -1.0);
    BOOST_CHECK_EQUAL(dq.cp_at_ref, -1.0);
}

// The acquire can return any (alignment, lag) pair with whole periods traded between them,
// (nh - d, tau + d periods). period_label, the refine's nh_phase, and cp_long must not depend on
// which. N = 256 makes the lag span 16 periods, as at CHORD.
BOOST_AUTO_TEST_CASE(period_label_is_invariant_under_the_lag_trade) {
    const gnss::SignalDescriptor* sig = gnss::signal_by_name("GPS_L5_Q");
    BOOST_REQUIRE(sig != nullptr);
    constexpr double FS = 20.0e6;
    constexpr int N = 256;
    gnss::ChannelizedReplicaBank bank(*sig, FS, 5.0e6, N, 4, dsp::Window::Hamming, {1});
    const long per = 20000; // samples per code period
    const long span = (long)bank.repl_period_hops() * 2 * N;
    BOOST_REQUIRE_EQUAL(span, 16 * per);
    const long long anchor = span;
    const long long snap_hop = 276480000000LL + 123457LL;
    const double L = (double)sig->code_length, LL = 20.0 * L;
    const int n_nh = 20, nh0 = 9;
    const long tau0 = 3 * per + 1234;
    const int label0 = gnss::period_label(bank, nh0, n_nh, tau0, FS);
    BOOST_CHECK_EQUAL(label0, 12);
    const double cpl0 =
        gnss::detection_phase(bank, 4466.75, nh0, n_nh, 1500.0, snap_hop, anchor, FS, tau0).cp_long;
    for (int d = -10; d <= 5; ++d) { // lag 3 + d over the folded range (-8, 8]
        const int nh = ((nh0 - d) % n_nh + n_nh) % n_nh;
        const long tau = ((tau0 + d * per) % span + span) % span;
        BOOST_CHECK_EQUAL(gnss::period_label(bank, nh, n_nh, tau, FS), label0);
        const double cpl =
            gnss::detection_phase(bank, 4466.75, nh, n_nh, 1500.0, snap_hop, anchor, FS, tau)
                .cp_long;
        const double dl = std::fmod(cpl - cpl0 + 1.5 * LL, LL) - 0.5 * LL;
        BOOST_CHECK_SMALL(dl, 1e-6);
    }
    BOOST_CHECK_EQUAL(gnss::period_label(bank, -1, n_nh, tau0, FS), -1);
}

// A seed is judged on what it propagates to. The first case stopped eight nodes on 2026-12-23: a
// rate of 845 Hz/s, harmless at its own epoch, over the 2.4 days since hop 0.
BOOST_AUTO_TEST_CASE(seed_plausible_refuses_what_no_satellite_has) {
    const gnss::SignalDescriptor* sig = gnss::signal_by_name("GPS_L5_Q");
    BOOST_REQUIRE(sig != nullptr);
    constexpr double FS = 20.0e6;
    constexpr int N = 10;
    gnss::ChannelizedReplicaBank bank(*sig, FS, 5.0e6, N, 4, dsp::Window::Hamming, {1});
    const double inf = std::numeric_limits<double>::infinity();
    const auto ok = [&](double dop, double rate, double age_s, double cp_rate = 0.0,
                        double ctrim = 0.0) {
        gnss::SeedState sd;
        sd.phase_ref_chips = 10.0;
        sd.doppler_hz = dop;
        sd.dop_rate = rate;
        sd.cp_rate = cp_rate;
        const long long hop0 = std::llround(age_s * FS / (2.0 * N));
        return gnss::seed_plausible(gnss::propagate_seed(bank, sd, hop0, FS, sig->carrier_hz, 0.0),
                                    ctrim, sig->carrier_hz);
    };
    BOOST_CHECK(!ok(-157.0, 845.25, 204914.0));
    BOOST_CHECK(ok(-157.0, 845.25, 1.0));
    BOOST_CHECK(ok(35e3, -300.0, 30.0)); // a low orbit
    BOOST_CHECK(!ok(70e3, 0.0, 0.0));
    BOOST_CHECK(!ok(0.0, 0.0, 0.0, 0.0, -70e3));
    BOOST_CHECK(!ok(std::nan(""), 0.0, 0.0));
    BOOST_CHECK(!ok(inf, 0.0, 0.0));
    BOOST_CHECK(!ok(0.0, 0.0, 0.0, 0.0, std::nan("")));
    BOOST_CHECK(!ok(0.0, 0.0, 1.0, 1e300)); // a code phase past any uptime's
}

// A seed's Doppler is a polynomial in the time since ref_hop and its code phase follows the
// integral: dop_rate2 adds dop_rate2*dt^2/2 Hz and (f_chip/f_carrier)*dop_rate2*dt^3/6 chips, on
// either side of ref_hop.
BOOST_AUTO_TEST_CASE(propagate_seed_carries_the_second_doppler_rate) {
    const gnss::SignalDescriptor* sig = gnss::signal_by_name("GPS_L5_Q");
    BOOST_REQUIRE(sig != nullptr);
    constexpr double FS = 20.0e6;
    constexpr int N = 10;
    gnss::ChannelizedReplicaBank bank(*sig, FS, 5.0e6, N, 4, dsp::Window::Hamming, {1});
    gnss::SeedState sd;
    sd.phase_ref_chips = 1234.5;
    sd.doppler_hz = -1500.0;
    sd.dop_rate = -40.0;
    sd.ref_hop = 5000000;
    gnss::SeedState sd2 = sd;
    sd2.dop_rate2 = 0.8;
    for (const long long dh : {-2000000LL, 0LL, 3000000LL}) {
        const double dt = (double)dh * 2.0 * N / FS;
        const gnss::SeedPropagation a =
            gnss::propagate_seed(bank, sd, sd.ref_hop + dh, FS, sig->carrier_hz, 0.0);
        const gnss::SeedPropagation b =
            gnss::propagate_seed(bank, sd2, sd.ref_hop + dh, FS, sig->carrier_hz, 0.0);
        BOOST_CHECK_SMALL(a.doppler_hz - (sd.doppler_hz + sd.dop_rate * dt), 1e-9);
        BOOST_CHECK_SMALL(b.doppler_hz - a.doppler_hz - 0.5 * sd2.dop_rate2 * dt * dt, 1e-9);
        BOOST_CHECK_SMALL(b.phase_now - a.phase_now
                              - sig->chip_rate_hz / sig->carrier_hz * sd2.dop_rate2 * dt * dt * dt
                                    / 6.0,
                          1e-6);
    }
}

// Doppler-hinted search: the broker sends the physical predicted Doppler, and
// GnssChannelizedSearch scans a narrow grid around -hint because the r2c bank reports the
// conjugate sign. A narrow grid around -true_dop must still detect and one around +true_dop must
// miss. The Doppler is large so the wrong-sign grid, 2*dop away, misses cleanly; at small Doppler
// the 1 ms coherent resolution would hide a sign error.
BOOST_AUTO_TEST_CASE(narrowed_doppler_grid_recovers_and_sign_is_right) {
    const gnss::SignalDescriptor* sig = gnss::signal_by_name("GPS_L5_Q");
    BOOST_REQUIRE(sig != nullptr);
    constexpr double FS_L5 = 20.0e6, FOFF_L5 = 5.0e6;
    constexpr int N_L5 = 10;
    gnss::ChannelizedReplicaBank bank(*sig, FS_L5, FOFF_L5, N_L5, 4, dsp::Window::Hamming, {1});
    const int fft_len = 2 * N_L5;
    const int Mp = bank.repl_period_hops();
    const long long anchor = (long long)Mp * fft_len;
    auto repl0 = bank.channels(0, anchor, 0.0, 0.0, Mp);
    const auto cov = energy_covering_n(repl0, N_L5);

    const double true_cp = 137.0, true_dop = 3000.0; // physical Doppler, as the broker predicts
    auto data = bank.channels(0, anchor, true_cp, true_dop, Mp);

    const double hint = true_dop, margin = 100.0, step = 50.0;
    auto grid_around = [&](double centre) {
        std::vector<double> g;
        for (double f = centre - margin; f <= centre + margin + 1e-6; f += step)
            g.push_back(f);
        return g;
    };
    // Centred at -hint, as the search does: detects.
    const auto narrow = grid_around(-hint);
    auto r = channelized_acquire(data, repl0, cov, narrow, FS_L5, sig->chip_rate_hz, N_L5,
                                 sig->code_length, cov, fft_len);
    BOOST_TEST_MESSAGE("narrow(-hint): snr=" << r.snr << " dop=" << r.doppler_hz);
    BOOST_CHECK_LT(std::abs(r.doppler_hz + true_dop),
                   25.0);        // ~-physical within half a 50 Hz cell (r2c + sub-grid refine)
    BOOST_CHECK_GT(r.snr, 15.0); // narrowing kept the detection

    // Wrong sign: centre at +hint (2*dop from the true peak) -> a clean miss.
    const auto wrong = grid_around(hint);
    auto rw = channelized_acquire(data, repl0, cov, wrong, FS_L5, sig->chip_rate_hz, N_L5,
                                  sig->code_length, cov, fft_len);
    BOOST_TEST_MESSAGE("narrow(+hint, wrong): snr=" << rw.snr);
    BOOST_CHECK_LT(rw.snr, r.snr * 0.3); // wrong-sign window decorrelates -> no peak
}

// A GLONASS L1OF carrier above the Nyquist frequency reaches a real-input channelizer folded
// (bank.channels(), whose rows stop at N). Read as second-zone channels, conjugate row
// fft_len - k for id k, it is acquired against the hop-rate replica of those ids like any other
// carrier: at its code phase and at -Doppler (the r2c sign).
BOOST_AUTO_TEST_CASE(second_zone_carrier_is_acquired_as_an_ordinary_one) {
    const gnss::SignalDescriptor* sig = gnss::signal_by_name("GLO_L1OF");
    BOOST_REQUIRE(sig != nullptr);
    constexpr double FS_G = 20.44e6; // 40 samples per chip, 1022 hops per code period
    constexpr int N_G = 10;
    const int fft_len = 2 * N_G;
    // Bin 12.25 of 20, and a whole number of cycles per code period, as every carrier here is:
    // the acquisition takes the replica as periodic over Mp hops.
    gnss::ChannelizedReplicaBank bank(*sig, FS_G, 12.52e6, N_G, 4, dsp::Window::Hamming, {1});
    const int Mp = bank.repl_period_hops();
    const long long anchor = (long long)Mp * fft_len;
    const std::vector<int> ids = {11, 12, 13};

    const double true_cp = 137.0, true_dop = 3000.0;
    const auto folded = bank.channels(0, anchor, true_cp, true_dop, Mp);
    const auto r0 = bank.channels_hoprate(0, anchor, 0.0, 0.0, Mp, ids);
    std::vector<std::vector<cf>> data((size_t)fft_len), repl0((size_t)fft_len);
    for (size_t ci = 0; ci < ids.size(); ++ci) {
        data[(size_t)ids[ci]] = folded[(size_t)(fft_len - ids[ci])];
        for (cf& v : data[(size_t)ids[ci]])
            v = std::conj(v);
        repl0[(size_t)ids[ci]] = r0[ci];
    }

    std::vector<double> grid; // the transform bin is fs / (Mp * fft_len) = 1000 Hz
    for (double f = -4000.0; f <= 4000.0 + 1e-6; f += 1000.0)
        grid.push_back(f);
    auto r = channelized_acquire(data, repl0, ids, grid, FS_G, sig->chip_rate_hz, N_G,
                                 sig->code_length, ids, fft_len);
    BOOST_TEST_MESSAGE("second zone: snr=" << r.snr << " dop=" << r.doppler_hz
                                           << " cp=" << r.code_phase_chips);
    BOOST_CHECK_GT(r.snr, 15.0);
    BOOST_CHECK_LT(std::abs(r.doppler_hz + true_dop), 50.0);
    double cp_err = std::fabs(r.code_phase_chips - true_cp);
    cp_err = std::min(cp_err, (double)sig->code_length - cp_err);
    BOOST_CHECK_LT(cp_err, 2.0);
}

// The sub-grid Doppler refine must beat the grid cell on an off-grid signal.
//
// The grid step must be the transform bin. peak_from_reduction inverts r = |g(1-d)|/|g(d)| with
// g(x) = sin(pi*x*u)/x and x in bins, so the +-1 grid neighbour must be the +-1 bin; on a sub-bin
// grid the ratio is ~1 whatever the offset and the estimate saturates at half a step.
// GnssChannelizedSearch warns on such a grid and the CUDA acquire refuses it; production uses a
// 62.5 Hz step on a 62.5 Hz bin. Here bin = fs / (Mp * fft_len) = 20e6 / (1000 * 20) = 1000 Hz.
// Truth is the analytic Doppler; the channelization bias, ~0.01 bin, is inside the tolerance.
BOOST_AUTO_TEST_CASE(doppler_refine_beats_grid) {
    const gnss::SignalDescriptor* sig = gnss::signal_by_name("GPS_L5_Q");
    constexpr double FS_L5 = 20.0e6, FOFF_L5 = 5.0e6;
    constexpr int N_L5 = 10;
    gnss::ChannelizedReplicaBank bank(*sig, FS_L5, FOFF_L5, N_L5, 4, dsp::Window::Hamming, {1});
    const int fft_len = 2 * N_L5;
    const int Mp = bank.repl_period_hops();
    const long long anchor = (long long)Mp * fft_len;
    auto repl0 = bank.channels(0, anchor, 0.0, 0.0, Mp);
    const auto cov = energy_covering_n(repl0, N_L5);

    // Truth 0.3 bin off a grid point: far enough that a saturating or inert refine fails, close
    // enough to stay in the estimator's interpolating regime.
    const double bin_hz = FS_L5 / ((double)Mp * (double)fft_len); // 1000 Hz here
    const double true_cp = 137.0, true_dop = 3000.0 + 0.3 * bin_hz;
    auto data = bank.channels(0, anchor, true_cp, true_dop, Mp);
    auto acq = [&](const std::vector<double>& g) {
        return channelized_acquire(data, repl0, cov, g, FS_L5, sig->chip_rate_hz, N_L5,
                                   sig->code_length, cov, fft_len);
    };
    auto grid_around = [&](double c, double margin, double step) {
        std::vector<double> g;
        for (double f = c - margin; f <= c + margin + 1e-6; f += step)
            g.push_back(f);
        return g;
    };
    const double ref = -true_dop; // the search reports the conjugate sign; analytic truth
    // Bin-spaced grid, wide enough that the winning cell is strictly interior (the refine is
    // skipped at the edges).
    const auto coarse = grid_around(-3000.0, 3.0 * bin_hz, bin_hz);
    const double refined = acq(coarse).doppler_hz;
    // the grid cell nearest truth, 0.3 bin away: the answer without the refine
    double cell = coarse[0];
    for (double f : coarse)
        if (std::abs(f - ref) < std::abs(cell - ref))
            cell = f;
    const double err_grid = std::abs(cell - ref), err_ref = std::abs(refined - ref);
    BOOST_TEST_MESSAGE("refine: fine-ref=" << ref << " coarse-cell=" << cell
                                           << " refined=" << refined << " | grid_err=" << err_grid
                                           << " refined_err=" << err_ref);
    BOOST_CHECK_LT(err_ref, err_grid);     // closer to truth than the raw cell (0.3 bin)
    BOOST_CHECK_LT(err_ref, 0.1 * bin_hz); // and inside a tenth of a bin
}

// Galileo E1-C at 5 MSPS, N = 20: the BOC(1,1) pilot as an expanded code (2 half-cycle slots per
// chip at 2.046 Mcps, the same comb_mult expansion as L2C TDM, which gives the hop-rate path and
// the GPU despread BOC support). Runs the real bank through channelized_acquire and the
// stage's exact-despread refine.
BOOST_AUTO_TEST_CASE(gal_e1c_single_window_acquire_recovers) {
    const gnss::SignalDescriptor* sig = gnss::signal_by_name("GAL_E1C");
    BOOST_REQUIRE(sig != nullptr);
    constexpr double FS = 5.0e6; // 5 MSPS real
    constexpr double FOFF = 1.25e6;
    constexpr int N = 20;
    gnss::ChannelizedReplicaBank bank(*sig, FS, FOFF, N, 4, dsp::Window::Hamming, {11});
    BOOST_REQUIRE_EQUAL(bank.comb_mult(), 2);          // BOC(1,1) -> expanded x2
    BOOST_REQUIRE_EQUAL(bank.eff_code_length(), 8184); // 4092 * 2
    const int fft_len = 2 * N;
    const int Mp = bank.repl_period_hops(); // 20000 samples / gcd(40, 20000) = 500 hops = 4 ms
    BOOST_REQUIRE_EQUAL(Mp, 500); // one 4 ms E1 period is an integer number of hops at N=20
    const long long anchor = (long long)Mp * fft_len;

    auto repl0 = bank.channels(0, anchor, 0.0, 0.0, Mp);
    const auto cov = energy_covering_n(repl0, N);
    BOOST_REQUIRE(!cov.empty());

    const double true_cp = 1234.25; // E1 chips (4.89 samples/chip)
    const double true_dop = 300.0;
    auto data = bank.channels(0, anchor, true_cp, true_dop, Mp);

    const std::vector<double> grid = {-600, -300, 0, 300, 600};
    auto r = channelized_acquire(data, repl0, cov, grid, FS, sig->chip_rate_hz, N, sig->code_length,
                                 cov, fft_len);
    BOOST_TEST_MESSAGE("E1C acquire: snr=" << r.snr << " dop=" << r.doppler_hz
                                           << " cp=" << r.code_phase_chips << " (true " << true_cp
                                           << ")  cov=" << cov.size() << " chans");
    BOOST_CHECK_LT(std::abs(std::abs(r.doppler_hz) - true_dop), 150.0);
    BOOST_CHECK_GT(r.snr, 15.0);

    // Stage-style exact-despread refine around the coarse lag -> sub-chip cp.
    const double cps = sig->chip_rate_hz / FS;
    const double dop = -r.doppler_hz; // r2c sign flip, as the stage applies
    double best_cp = r.code_phase_chips, best_pw = -1.0;
    for (int off = -fft_len; off <= fft_len; ++off) {
        const double cp = r.code_phase_chips + off * cps;
        const auto repl = bank.channels(0, anchor, cp, dop, Mp);
        std::vector<std::vector<cf>> d, rr;
        for (int c : cov) {
            d.push_back(data[c]);
            rr.push_back(repl[c]);
        }
        const double pw = std::norm(gnss::channelized_despread(d, rr).amplitude);
        if (pw > best_pw) {
            best_pw = pw;
            best_cp = cp;
        }
    }
    double cp_err = std::fabs(best_cp - true_cp);
    cp_err = std::min(cp_err, (double)sig->code_length - cp_err);
    BOOST_TEST_MESSAGE("E1C refined cp=" << best_cp << " err " << cp_err << " chips");
    BOOST_CHECK_LT(cp_err, 0.5); // the BOC correlation peak is sharper than BPSK's

    // Cross-PRN rejection: despreading PRN 11's signal with PRN 12's replica finds no peak.
    gnss::ChannelizedReplicaBank bank12(*sig, FS, FOFF, N, 4, dsp::Window::Hamming, {12});
    auto repl12 = bank12.channels(0, anchor, 0.0, 0.0, Mp);
    auto r12 = channelized_acquire(data, repl12, cov, grid, FS, sig->chip_rate_hz, N,
                                   sig->code_length, cov, fft_len);
    BOOST_TEST_MESSAGE("E1C cross-PRN snr=" << r12.snr);
    BOOST_CHECK_LT(r12.snr, r.snr * 0.25);
}

// BeiDou-3 B1C pilot at 20 MSPS, N = 10: Weil-code primary, BOC(1,1) expanded, 10 ms period =
// 10000 hops. Same acquire and refine as the E1C case.
BOOST_AUTO_TEST_CASE(bds_b1c_single_window_acquire_recovers) {
    const gnss::SignalDescriptor* sig = gnss::signal_by_name("BDS_B1C_P");
    BOOST_REQUIRE(sig != nullptr);
    constexpr double FS = 20.0e6;
    constexpr double FOFF = 5.0e6;
    constexpr int N = 10;
    gnss::ChannelizedReplicaBank bank(*sig, FS, FOFF, N, 4, dsp::Window::Hamming, {19});
    BOOST_REQUIRE_EQUAL(bank.comb_mult(), 2);
    const int fft_len = 2 * N;
    const int Mp = bank.repl_period_hops();
    BOOST_REQUIRE_EQUAL(Mp, 10000); // 10 ms = 200000 samples / 20 = integer hops
    const long long anchor = (long long)Mp * fft_len;

    auto repl0 = bank.channels(0, anchor, 0.0, 0.0, Mp);
    const auto cov = energy_covering_n(repl0, N);
    BOOST_REQUIRE(!cov.empty());

    const double true_cp = 5678.5;
    const double true_dop = -150.0;
    auto data = bank.channels(0, anchor, true_cp, true_dop, Mp);
    const std::vector<double> grid = {-300, -150, 0, 150, 300};
    auto r = channelized_acquire(data, repl0, cov, grid, FS, sig->chip_rate_hz, N, sig->code_length,
                                 cov, fft_len);
    BOOST_TEST_MESSAGE("B1C acquire: snr=" << r.snr << " dop=" << r.doppler_hz
                                           << " cp=" << r.code_phase_chips);
    BOOST_CHECK_GT(r.snr, 15.0);
    BOOST_CHECK_LT(std::abs(std::abs(r.doppler_hz) - 150.0), 80.0);

    const double cps = sig->chip_rate_hz / FS;
    const double dop = -r.doppler_hz;
    double best_cp = r.code_phase_chips, best_pw = -1.0;
    for (int off = -fft_len; off <= fft_len; ++off) {
        const double cp = r.code_phase_chips + off * cps;
        const auto repl = bank.channels(0, anchor, cp, dop, Mp);
        std::vector<std::vector<cf>> d, rr;
        for (int c : cov) {
            d.push_back(data[c]);
            rr.push_back(repl[c]);
        }
        const double pw = std::norm(gnss::channelized_despread(d, rr).amplitude);
        if (pw > best_pw) {
            best_pw = pw;
            best_cp = cp;
        }
    }
    double cp_err = std::fabs(best_cp - true_cp);
    cp_err = std::min(cp_err, (double)sig->code_length - cp_err);
    BOOST_TEST_MESSAGE("B1C refined cp=" << best_cp << " err " << cp_err);
    BOOST_CHECK_LT(cp_err, 0.5);
}

// gnss::sync_overlay on E5a-Q: data from the CS100-tiled code (GAL_E5A_Q_CS) at a known long
// argument, searched with the primary-only bank (GAL_E5A_Q), as the 1 ms search sees them. From a
// refined peak one hop and 180 Hz off, the sync must find the alignment, move the hop back and
// refine the Doppler, so that detection_phase reports the long argument. Noise alone must leave
// the alignment unresolved. Real and I/Q input both, since each bank conjugates its carrier.
BOOST_AUTO_TEST_CASE(e5a_overlay_sync_finds_the_cs100_period) {
    const gnss::SignalDescriptor* prim = gnss::signal_by_name("GAL_E5A_Q");
    const gnss::SignalDescriptor* tiled = gnss::signal_by_name("GAL_E5A_Q_CS");
    BOOST_REQUIRE(prim != nullptr && tiled != nullptr);
    constexpr double FS = 20.0e6;
    constexpr double FOFF = 5.0e6;
    constexpr int N = 10;
    constexpr int PRN = 11;
    const double L = (double)prim->code_length;
    const double LL = (double)tiled->code_length;
    const double cps = prim->chip_rate_hz / FS;
    const double arg0 = 437123.4; // in the 43rd of the 100 periods
    const double dop = 1234.0;
    const std::vector<int8_t> sec = gnss::prn_secondary("GAL_E5A_Q", PRN);
    BOOST_REQUIRE_EQUAL(sec.size(), 100u);
    auto wrap = [](double x, double m) {
        double r = std::fmod(x, m);
        if (r > 0.5 * m)
            r -= m;
        if (r <= -0.5 * m)
            r += m;
        return r;
    };

    for (bool iq : {false, true}) {
        gnss::Channelization chz{FS, N, 4, dsp::Window::Hamming};
        chz.complex_input = iq;
        gnss::ChannelizedReplicaBank bank(*prim, chz, FOFF, {PRN});
        gnss::ChannelizedReplicaBank sky(*tiled, chz, FOFF, {PRN});
        const int fft_len = chz.fft_len();
        const int Mp = bank.repl_period_hops(); // one 1 ms period
        const long long anchor = (long long)Mp * fft_len;
        const long long snap_hop = 1012345LL * 20 / fft_len; // ~a second in
        const long long S_snap = snap_hop * fft_len;

        const auto cov = energy_covering_n(bank.channels(0, anchor, 0.0, 0.0, Mp), N);
        BOOST_REQUIRE(!cov.empty());
        const auto sky_ch = sky.channels(0, S_snap, arg0, dop, 64 * Mp);
        std::vector<std::vector<cf>> d;
        for (int c : cov)
            d.push_back(sky_ch[c]);
        // The refined peak: the argument of a replica at the anchor that matches the data at
        // S_snap.
        const double cps_d = cps * (1.0 + bank.code_doppler_sign * dop / prim->carrier_hz);
        const double best_cp = std::fmod(arg0 + (double)(S_snap - anchor) * cps_d, L);

        const gnss::OverlaySync s = gnss::sync_overlay(
            bank, 0, sec, d, cov, best_cp + fft_len * cps, dop + 180.0, anchor, FS, 300.0, 2.0);
        BOOST_TEST_MESSAGE((iq ? "I/Q" : "real")
                           << " sync: nh " << s.nh << " ratio " << s.ratio << " cp " << s.cp
                           << " (want " << best_cp << ") dop " << s.dop);
        BOOST_REQUIRE_GE(s.nh, 0);
        BOOST_CHECK_GT(s.ratio, 5.0);
        BOOST_CHECK_SMALL(wrap(s.cp - best_cp, L), 1e-3);
        BOOST_CHECK_SMALL(s.dop - dop, 4.0);
        const gnss::DetectionPhase dp = gnss::detection_phase(bank, s.cp, s.nh, (int)sec.size(),
                                                              s.dop, snap_hop, anchor, FS, 0);
        BOOST_TEST_MESSAGE("cp_long " << dp.cp_long << " (want " << arg0 << ") cp_at_ref "
                                      << dp.cp_at_ref);
        BOOST_CHECK_SMALL(wrap(dp.cp_long - arg0, LL), 0.05);
        BOOST_CHECK_SMALL(wrap(dp.cp_at_ref - sky.phase_from_arg(arg0, S_snap, dop), LL), 0.05);

        std::mt19937 rng(7);
        for (auto& col : d)
            for (auto& v : col)
                v = cf((float)gauss(rng), (float)gauss(rng));
        const gnss::OverlaySync z =
            gnss::sync_overlay(bank, 0, sec, d, cov, best_cp, dop, anchor, FS, 300.0, 2.0);
        BOOST_TEST_MESSAGE("noise: nh " << z.nh << " ratio " << z.ratio);
        BOOST_CHECK_EQUAL(z.nh, -1);
    }
}
