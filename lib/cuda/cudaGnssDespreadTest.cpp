// Standalone GPU checks for the GNSS despread kernels, on a synthetic window (the replica at a
// known code phase and Doppler plus deterministic noise):
//  - the fused despread (launch_despread) against a CPU reference built with
//    ChannelizedReplicaBank::hoprate_filter/hoprate_stream: correlation and energy per output
//    row, summed over channels, within 1e-5 relative plus an anchor-scaled term
//  - the waveform + N x M correlator split on CHORD 4+4b data against the fused kernel, with
//    the split's kernel timings
// followed by a throughput bench. Exits 0 when every check passes.
//
//   [GNSS_TEST_IQ=1] ./cuda_gnss_despread_test [signal_name] [N] [n_hops] [cp_true]

#include "GnssCudaDespread.hpp"
#include "cudaGnssChordDespread.hpp"
#include "cudaGnssDespreadKernel.hpp"
#include "dspPfbPrototype.hpp"
#include "gnssChannelizedDespread.hpp"
#include "gnssChannelizedReplica.hpp"
#include "gnssSignal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using cf = std::complex<float>;

#define CK(x)                                                                                      \
    do {                                                                                           \
        cudaError_t e = (x);                                                                       \
        if (e != cudaSuccess) {                                                                    \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__,           \
                    __LINE__);                                                                     \
            exit(2);                                                                               \
        }                                                                                          \
    } while (0)

int main(int argc, char** argv) {
    // Default: GPS L1 C/A at 5 MSPS real, N=20 channels, 4-tap Hamming PFB. Examples:
    //   `cuda_gnss_despread_test GPS_L2C_CM 10`: the TDM signal (comb_mult 2), 5000-hop (20 ms)
    //   records.
    //   `cuda_gnss_despread_test GPS_L2C_CL 10 5000`: 20 ms records despread against a segment
    //   of the 1.5 s CL code. Without the n_hops override a record is one code period, 375,000
    //   hops here.
    // cp_true is the code-phase argument, referred to absolute sample 0 (see
    // ChannelizedReplicaBank::phase_from_arg), so where a record falls in the code also depends
    // on the anchor below; a record across the CL code wrap needs the two chosen together.
    // L1 C/A and CM runs take seconds; CL runs take minutes, because the CPU reference and the
    // bench walk CL's 1,534,500-chip combined code (75x CM's). The bench saturates the GPU, so
    // never run this beside a live node.
    // GNSS_TEST_IQ runs the checks on I/Q input folded in time order (gnss::Channelization),
    // with the carrier below the tuned frequency.
    const bool iq = getenv("GNSS_TEST_IQ") != nullptr;
    // GNSS_TEST_FS and GNSS_TEST_FOFF (Hz) set the sample rate and carrier offset, e.g. the
    // bladeRF's I/Q at 122.88e6 and L5 at -48.55e6, with N = 64 and n_hops = 1920.
    const double fs = getenv("GNSS_TEST_FS") ? atof(getenv("GNSS_TEST_FS")) : 5.0e6;
    const double f_off =
        getenv("GNSS_TEST_FOFF") ? atof(getenv("GNSS_TEST_FOFF")) : (iq ? -1.25e6 : 1.25e6);
    const int N = (argc > 2) ? atoi(argv[2]) : 20;
    const int taps = 4;
    const int prn = 19;
    const double dop = -2900.0;
    // Absolute anchor at CHORD scale: hop 114436200145 of 16384 samples (n ~ 1.9e15, 6.8 days
    // of uptime, scripts/gnss/e2e's --hop0 default). Errors from a small quantity times a huge
    // absolute index (wc*n, n*cps) are invisible at small anchors, and this test is the
    // independent CPU check on the GPU replica, so it runs where they show.
    long long window_start = 114436200145LL * 16384LL;
    // GNSS_TEST_HOP0 overrides the anchor hop, to scan it: a GPU-vs-CPU error that grows with
    // the anchor is precision lost in an absolute-index product.
    if (const char* e = getenv("GNSS_TEST_HOP0"))
        window_start = atoll(e) * 16384LL;

    const gnss::SignalDescriptor* sig = gnss::signal_by_name(argc > 1 ? argv[1] : "GPS_L1CA");
    if (!sig) {
        fprintf(stderr, "unknown signal %s\n", argv[1]);
        return 2;
    }
    const double cp_true =
        (argc > 4) ? atof(argv[4]) : ((sig->code_length > 1023) ? 5170.25 : 517.25);
    gnss::ChannelizedReplicaBank bank(
        *sig, gnss::Channelization{fs, N, taps, dsp::window_from_string("hamming"), iq, iq}, f_off,
        {prn});
    // Window length: one code period by default; override for sub-period records (L2C CL).
    const int n_hops = (argc > 3) ? atoi(argv[3]) : bank.repl_period_hops(); // 125 @ L1/5MSPS
    const int fft_len = bank.fft_len();

    const auto cover = bank.covering_bins(dop, 250000.0);
    const int n_chan = (int)cover.size();

    // "Sky": the replica at (cp_true, dop), scaled by 3, plus deterministic noise.
    const auto sky = bank.channels_hoprate(0, window_start, cp_true, dop, n_hops, cover);
    std::vector<std::vector<cf>> data_ch(n_chan, std::vector<cf>(n_hops));
    unsigned seed = 1234567u;
    auto frand = [&seed]() { // deterministic LCG noise, +-0.5
        seed = seed * 1664525u + 1013904223u;
        return ((double)(seed >> 8) / (double)(1 << 24)) - 0.5;
    };
    for (int c = 0; c < n_chan; ++c)
        for (int m = 0; m < n_hops; ++m)
            data_ch[c][m] = sky[c][m] * 3.0f + cf((float)frand(), (float)frand());

    // Two jobs: one at the true code phase, one an off-peak control. The fused kernel returns
    // E, P and L for each and an all-zero P_HEAD row. m_head matters to the waveform split
    // below: the first job cuts P_HEAD at hop 40, the second sets m_head = 0, which gives an
    // all-zero P_HEAD row, so both branches are covered.
    const double spacing = 0.5;
    struct FusedTrial {
        double cp_prompt;
        int m_head;
    };
    const std::vector<FusedTrial> ftrials = {{cp_true, 40}, {cp_true + 137.0, 0}};
    const char* row_name[3] = {"E", "P", "L"};
    // Row -> code phase as the kernel defines it; the CPU must reproduce it.
    auto row_cp = [&](const FusedTrial& ft, int t) { return ft.cp_prompt + (t - 1) * spacing; };

    // --- CPU reference: a hoprate replica per row, correlated in double ---
    const auto filt = bank.hoprate_filter(cover, dop);
    std::vector<std::complex<double>> cpu_corr; // [job][E/P/L][chan]
    std::vector<double> cpu_energy;
    for (const auto& ft : ftrials)
        for (int t = 0; t < 3; ++t) {
            const auto repl =
                bank.hoprate_stream(filt, 0, window_start, row_cp(ft, t), dop, n_hops);
            for (int c = 0; c < n_chan; ++c) {
                std::complex<double> g(0.0, 0.0);
                double e = 0.0;
                for (int m = 0; m < n_hops; ++m) {
                    g += std::complex<double>(data_ch[c][m])
                         * std::conj(std::complex<double>(repl[c][m]));
                    e += std::norm(std::complex<double>(repl[c][m]));
                }
                cpu_corr.push_back(g);
                cpu_energy.push_back(e);
            }
        }

    // --- GPU: same inputs through the fused kernel ---
    const int Lf = fft_len * taps;
    const int n_spec = (int)ftrials.size(); // kernel jobs
    const int n_out = 4 * n_spec;           // output rows (E, P, L, P_HEAD per job)
    // As GnssCudaDespread builds its jobs: combined-stream chip rate and code table (TDM/BOC
    // expanded), code phase and spacing scaled by comb_mult below.
    const int comb = bank.comb_mult();
    const double cps =
        bank.eff_chip_rate() / fs * (1.0 + bank.code_doppler_sign * dop / sig->carrier_hz);
    const double wc = 2.0 * M_PI * (f_off + dop) / fs;
    // Anchor-scaled tolerance. The kernel reduces the code phase mod code_len once at n0 (on
    // the host, in long double) and advances by an intra-record offset; the reference evaluates
    // cp0 + n_m*cps in long double every hop. They differ by O(1) long-double ULPs of the anchor
    // product n0*cps, which grows with the anchor (2^-15 chips at a week here). A constant bound
    // would be either red at a deep anchor or meaningless at a shallow one, so the bound scales
    // with that ULP. The two sides are deliberately independent: giving the reference the
    // kernel's anchor convention would leave this term unable to fail. 32 ULP is margin over the
    // few ULP seen, and a double-precision reference still fails it at a deep anchor.
    const long double anchor_chips =
        std::fabs((long double)(window_start + fft_len - 1) * (long double)cps);
    const double ulp_anchor = // long double ULP at the anchor product, in chips (64-bit mantissa)
        (anchor_chips > 0.0L) ? std::ldexp(1.0, std::ilogbl(anchor_chips) - 63) : 0.0;
    const double TOL = 1e-5 + 32.0 * ulp_anchor;
    printf("anchor n0*cps = %.4Le chips -> long double ULP %.3e chips -> tolerance %.3e\n",
           anchor_chips, ulp_anchor, TOL);
    // Carrier phase at the hop reference sample, reduced in long double as
    // GnssCudaDespread::Impl::ang0_for does, so the kernel's wc multiplies only the intra-record
    // offset. Duplicated rather than shared because this test is the independent check on the
    // kernel; keep the two expressions equivalent by hand.
    const auto ang0_of = [&](long long n0) {
        constexpr long double TWO_PI_L = 6.283185307179586476925286766559005768L;
        long double fr = fmodl(
            ((long double)f_off + (long double)dop) / (long double)fs * (long double)n0, 1.0L);
        if (fr < 0.0L)
            fr += 1.0L;
        return (double)(TWO_PI_L * fr);
    };

    const auto& fcode = bank.full_code(0); // slot 0 == our PRN
    std::vector<int8_t> code8(fcode.begin(), fcode.end());

    // Mirrors GnssCudaDespread::Impl::cp_ref_for, duplicated for the same reason as ang0_of.
    const auto cp_ref_of = [&](double cp0, long long n0) {
        long double c = (long double)cp0 + (long double)n0 * (long double)cps;
        const long double L = (long double)code8.size();
        c = fmodl(c, L);
        if (c < 0.0L)
            c += L;
        return (double)c;
    };

    std::vector<float2> phiA((size_t)n_chan * (Lf + 1)), phiB((size_t)n_chan * (Lf + 1));
    for (int c = 0; c < n_chan; ++c)
        for (int k = 0; k <= Lf; ++k) {
            phiA[(size_t)c * (Lf + 1) + k] =
                make_float2((float)filt.PhiA[c][k].real(), (float)filt.PhiA[c][k].imag());
            phiB[(size_t)c * (Lf + 1) + k] =
                make_float2((float)filt.PhiB[c][k].real(), (float)filt.PhiB[c][k].imag());
        }
    std::vector<float2> dataf((size_t)n_chan * n_hops);
    for (int c = 0; c < n_chan; ++c)
        for (int m = 0; m < n_hops; ++m)
            dataf[(size_t)c * n_hops + m] = make_float2(data_ch[c][m].real(), data_ch[c][m].imag());
    std::vector<gnss_cuda::DespreadJob> jobs(n_spec);
    const uint64_t all_mask = (n_chan >= 64) ? ~0ULL : ((1ULL << n_chan) - 1);
    // Each job carries its own Phi pointers (d_phiA/d_phiB), filled in below once allocated.

    gnss_cuda::DespreadParams p;
    p.n0 = window_start + fft_len - 1; // hoprate_stream's per-hop reference sample
    p.fft_len = fft_len;
    p.n_hops = n_hops;
    p.Lf = Lf;
    p.data_stride = n_hops;
    p.complex_input = iq ? 1 : 0;

    float2* d_data;
    int8_t* d_code;
    float2 *d_phiA, *d_phiB;
    double2* d_corr;
    gnss_cuda::DespreadJob* d_jobs;
    double* d_energy;
    CK(cudaMalloc(&d_data, dataf.size() * sizeof(float2)));
    CK(cudaMalloc(&d_code, code8.size()));
    CK(cudaMalloc(&d_phiA, phiA.size() * sizeof(float2)));
    CK(cudaMalloc(&d_phiB, phiB.size() * sizeof(float2)));
    CK(cudaMalloc(&d_jobs, jobs.size() * sizeof(gnss_cuda::DespreadJob)));
    CK(cudaMalloc(&d_corr, (size_t)n_out * n_chan * sizeof(double2)));
    CK(cudaMalloc(&d_energy, (size_t)n_out * n_chan * sizeof(double)));
    CK(cudaMemcpy(d_data, dataf.data(), dataf.size() * sizeof(float2), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_code, code8.data(), code8.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_phiA, phiA.data(), phiA.size() * sizeof(float2), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_phiB, phiB.data(), phiB.size() * sizeof(float2), cudaMemcpyHostToDevice));
    for (int b = 0; b < n_spec; ++b) // component -> combined chips, as production does
        jobs[b] = {(double)comb * spacing,
                   cp_ref_of((double)comb * ftrials[b].cp_prompt, window_start + fft_len - 1),
                   cps,
                   1.0 / cps,
                   wc,
                   ang0_of(window_start + fft_len - 1),
                   0,
                   (int)code8.size(),
                   all_mask,
                   d_phiA,
                   d_phiB,
                   filt.n_chips,
                   ftrials[b].m_head};
    CK(cudaMemcpy(d_jobs, jobs.data(), jobs.size() * sizeof(gnss_cuda::DespreadJob),
                  cudaMemcpyHostToDevice));

    CK(gnss_cuda::launch_despread(d_data, d_code, d_jobs, n_spec, n_chan, p, d_corr, d_energy, 0));
    CK(cudaDeviceSynchronize());

    std::vector<double2> g_corr((size_t)n_out * n_chan);
    std::vector<double> g_energy((size_t)n_out * n_chan);
    CK(cudaMemcpy(g_corr.data(), d_corr, g_corr.size() * sizeof(double2), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(g_energy.data(), d_energy, g_energy.size() * sizeof(double),
                  cudaMemcpyDeviceToHost));

    // --- Compare ---
    double max_rel = 0.0;
    bool pass = true;
    for (int b = 0; b < n_out; ++b) {
        const FusedTrial& ft = ftrials[b / 4];
        const int t = b % 4;
        std::complex<double> cc(0, 0), gc(0, 0);
        double ce = 0, ge = 0;
        for (int c = 0; c < n_chan; ++c) {
            gc += std::complex<double>(g_corr[(size_t)b * n_chan + c].x,
                                       g_corr[(size_t)b * n_chan + c].y);
            ge += g_energy[(size_t)b * n_chan + c];
        }
        if (t == 3) { // the P_HEAD slot: the fused kernel writes zeros
            const bool ok = gc == std::complex<double>(0.0, 0.0) && ge == 0.0;
            pass = pass && ok;
            printf("HEAD (zero in the fused kernel): GPU |G|=%12.4f E=%12.1f %s\n", std::abs(gc),
                   ge, ok ? "OK" : "FAIL");
            continue;
        }
        const size_t crow = (size_t)(3 * (b / 4) + t) * n_chan; // CPU rows are [job][E/P/L]
        // The correlation is compared as the vector of per-channel values, not their sum: an
        // E or L row's channel sum can be a near-null (L2C CM over its covering set, twice the
        // CM rate since the time-multiplexed rule: |sum| is 0.2% of the prompt's), where the
        // GPU's float tables against the CPU's double replica read 1e-5 of each term as 1e-2
        // of the sum. The vector norm has no cancellation and the same ULP floor.
        double d2 = 0.0, c2 = 0.0;
        for (int c = 0; c < n_chan; ++c) {
            const std::complex<double> g(g_corr[(size_t)b * n_chan + c].x,
                                         g_corr[(size_t)b * n_chan + c].y);
            const std::complex<double> r = cpu_corr[crow + c];
            d2 += std::norm(g - r);
            c2 += std::norm(r);
            cc += r;
            ce += cpu_energy[crow + c];
        }
        const double rc = std::sqrt(d2 / std::max(1e-60, c2));
        const double re = std::fabs(ge - ce) / std::max(1e-30, ce);
        max_rel = std::max({max_rel, rc, re});
        const bool ok = rc < TOL && re < TOL;
        pass = pass && ok;
        printf("%-4s cp=%9.2f hops=%4d: CPU |G|=%12.4f E=%12.1f | GPU |G|=%12.4f E=%12.1f | "
               "rel %.2e/%.2e %s\n",
               row_name[t], row_cp(ft, t), n_hops, std::abs(cc), ce, std::abs(gc), ge, rc, re,
               ok ? "OK" : "FAIL");
    }
    printf("%s (max relative error %.3e; %d jobs x 4 rows x %d channels x %d hops)\n",
           pass ? "PASS" : "FAIL", max_rel, n_spec, n_chan, n_hops);

    // --- Data symbols in the fused kernel: job 0 carries three, -1, +1 under a 7-chip code
    // shift, and 0 (masked). The CPU reference despreads each hop against its symbol's replica
    // times the sign and leaves the masked hops out. Job 1 must not change.
    {
        const int e1 = n_hops / 3, e2 = 2 * n_hops / 3;
        const int8_t sym[3] = {-1, 1, 0};
        const int16_t shift[3] = {0, 7, 0};
        std::vector<gnss_cuda::DespreadJob> nj = jobs;
        nj[0].nav_n = 3;
        nj[0].nav_edge[0] = e1;
        nj[0].nav_edge[1] = e2;
        for (int k = 0; k < 3; ++k) {
            nj[0].nav[k] = sym[k];
            nj[0].csk[k] = shift[k];
        }
        gnss_cuda::DespreadJob* d_nj = nullptr;
        CK(cudaMalloc(&d_nj, nj.size() * sizeof(gnss_cuda::DespreadJob)));
        CK(cudaMemcpy(d_nj, nj.data(), nj.size() * sizeof(gnss_cuda::DespreadJob),
                      cudaMemcpyHostToDevice));
        CK(gnss_cuda::launch_despread(d_data, d_code, d_nj, n_spec, n_chan, p, d_corr, d_energy,
                                      0));
        CK(cudaDeviceSynchronize());
        std::vector<double2> n_corr((size_t)n_out * n_chan);
        std::vector<double> n_energy((size_t)n_out * n_chan);
        CK(cudaMemcpy(n_corr.data(), d_corr, n_corr.size() * sizeof(double2),
                      cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(n_energy.data(), d_energy, n_energy.size() * sizeof(double),
                      cudaMemcpyDeviceToHost));
        cudaFree(d_nj);
        bool nav_ok = true;
        for (int t = 0; t < 3; ++t) {
            const double cp = row_cp(ftrials[0], t);
            const auto r0 = bank.hoprate_stream(filt, 0, window_start, cp, dop, n_hops);
            const auto r1 =
                bank.hoprate_stream(filt, 0, window_start, cp + 7.0 / comb, dop, n_hops);
            double d2 = 0.0, c2 = 0.0, ce = 0.0, ge = 0.0;
            for (int c = 0; c < n_chan; ++c) {
                std::complex<double> g(0.0, 0.0);
                for (int m = 0; m < n_hops; ++m) {
                    const int k = (m < e1) ? 0 : (m < e2) ? 1 : 2;
                    if (sym[k] == 0)
                        continue;
                    const std::complex<double> r =
                        (double)sym[k] * std::complex<double>(shift[k] ? r1[c][m] : r0[c][m]);
                    g += std::complex<double>(data_ch[c][m]) * std::conj(r);
                    ce += std::norm(r);
                }
                const size_t row = (size_t)t * n_chan + c; // job 0's E/P/L rows
                d2 += std::norm(std::complex<double>(n_corr[row].x, n_corr[row].y) - g);
                c2 += std::norm(g);
                ge += n_energy[row];
            }
            const double rc = std::sqrt(d2 / std::max(1e-60, c2));
            const double re = std::fabs(ge - ce) / std::max(1e-30, ce);
            const bool ok = rc < TOL && re < TOL;
            nav_ok = nav_ok && ok;
            printf("fused data signs %s: rel %.2e/%.2e %s\n", row_name[t], rc, re,
                   ok ? "OK" : "FAIL");
        }
        size_t ndiff = 0;
        for (size_t i = (size_t)4 * n_chan; i < (size_t)8 * n_chan; ++i) // job 1's rows
            ndiff += n_corr[i].x != g_corr[i].x || n_corr[i].y != g_corr[i].y
                     || n_energy[i] != g_energy[i];
        printf("fused data signs: job 1 rows differ in %zu values %s\n", ndiff,
               ndiff == 0 ? "OK" : "FAIL");
        nav_ok = nav_ok && ndiff == 0;
        pass = pass && nav_ok;
    }

    // --- CHORD 4+4b data ---
    // The voltage quantized to 4+4b bytes (gnss44.hpp), each channel scaled to ~3 lsb rms per
    // component. The fused kernel despreads the same voltages dequantized to float, and that is
    // the reference for the split below: rows E/P/L from the record, and the P_HEAD row from the
    // fused prompt over the head hops alone.
    {
        // The split's float correlation against the fused kernel's double, relative.
        const double CORR_TOL = 1e-5;
        std::vector<float> h_scale(n_chan), h_inv(n_chan);
        for (int c = 0; c < n_chan; ++c) {
            double ss = 0.0;
            for (int m = 0; m < n_hops; ++m)
                ss += std::norm(std::complex<double>(data_ch[c][m]));
            const double rms = std::sqrt(ss / (2.0 * n_hops)); // per-component rms
            h_inv[c] = (float)(3.0 / std::max(1e-12, rms));    // volts -> lsb
            h_scale[c] = 1.0f / h_inv[c];                      // lsb -> volts
        }
        std::vector<unsigned char> q((size_t)n_chan * n_hops);
        std::vector<float2> deq((size_t)n_chan * n_hops);
        for (int c = 0; c < n_chan; ++c)
            for (int m = 0; m < n_hops; ++m) {
                const size_t k = (size_t)c * n_hops + m;
                int railed = 0;
                q[k] = gnss44::pack(data_ch[c][m].real(), data_ch[c][m].imag(), h_inv[c], &railed);
                deq[k] = gnss_cuda::unpack_44(q[k], h_scale[c]); // what the split will see
            }
        float2* d_deq;
        float* d_scale;
        CK(cudaMalloc(&d_deq, deq.size() * sizeof(float2)));
        CK(cudaMalloc(&d_scale, h_scale.size() * sizeof(float)));
        CK(cudaMemcpy(d_deq, deq.data(), deq.size() * sizeof(float2), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_scale, h_scale.data(), h_scale.size() * sizeof(float),
                      cudaMemcpyHostToDevice));
        CK(gnss_cuda::launch_despread(d_deq, d_code, d_jobs, n_spec, n_chan, p, d_corr, d_energy,
                                      0));
        CK(cudaDeviceSynchronize());
        std::vector<double2> fc((size_t)n_out * n_chan);
        std::vector<double> fe((size_t)n_out * n_chan);
        CK(cudaMemcpy(fc.data(), d_corr, fc.size() * sizeof(double2), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(fe.data(), d_energy, fe.size() * sizeof(double), cudaMemcpyDeviceToHost));
        // P_HEAD reference: the fused prompt row of a launch over hops [0, m_head) only. Here
        // every lane of either path holds at most one head hop and the reductions are the same
        // power-of-two trees (the split's extra lanes add exact zeros), so it differs only by
        // the split's float accumulation. A job with m_head = 0 keeps the fused kernel's zero row.
        for (int b = 0; b < n_spec; ++b) {
            if (ftrials[b].m_head == 0)
                continue;
            gnss_cuda::DespreadParams ph = p;
            ph.n_hops = ftrials[b].m_head;
            CK(gnss_cuda::launch_despread(d_deq, d_code, d_jobs, n_spec, n_chan, ph, d_corr,
                                          d_energy, 0));
            CK(cudaDeviceSynchronize());
            const size_t src = (size_t)(4 * b + 1) * n_chan, dst = (size_t)(4 * b + 3) * n_chan;
            CK(cudaMemcpy(fc.data() + dst, d_corr + src, n_chan * sizeof(double2),
                          cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(fe.data() + dst, d_energy + src, n_chan * sizeof(double),
                          cudaMemcpyDeviceToHost));
        }

        // --- CHORD split (waveform generation + N x M correlation) vs the fused kernel ---
        // The split generates each replica once and correlates it against N antennas instead of
        // regenerating it inside the MAC. At N=1 both paths synthesise the same replica and
        // energy (gather, carrier, combination), which must agree exactly; the split accumulates
        // the correlation in float, so it agrees to float rounding (CORR_TOL).
        {
            const int n_elem = 1;
            // The fused kernel read the dequantized voltage as [chan][hop] floats; the CHORD
            // correlator reads the bytes in its native frame order [hop][chan][elem] and
            // dequantizes on load. Same voltages, transposed.
            std::vector<unsigned char> qt((size_t)n_hops * n_chan * n_elem);
            for (int c = 0; c < n_chan; ++c)
                for (int m = 0; m < n_hops; ++m)
                    qt[((size_t)m * n_chan + c) * n_elem + 0] = q[(size_t)c * n_hops + m];
            std::vector<int> h_chan_ids(n_chan);
            for (int c = 0; c < n_chan; ++c)
                h_chan_ids[c] = c;

            unsigned char* d_qt = nullptr;
            int* d_chan_ids = nullptr;
            float2* d_wave = nullptr;
            double2* d_ncorr = nullptr;
            double* d_nenergy = nullptr;
            CK(cudaMalloc(&d_qt, qt.size()));
            CK(cudaMalloc(&d_chan_ids, h_chan_ids.size() * sizeof(int)));
            CK(cudaMalloc(&d_wave, (size_t)3 * n_spec * n_chan * n_hops * sizeof(float2)));
            CK(cudaMalloc(&d_ncorr, (size_t)4 * n_spec * n_chan * n_elem * sizeof(double2)));
            CK(cudaMalloc(&d_nenergy, (size_t)4 * n_spec * n_chan * sizeof(double)));
            CK(cudaMemcpy(d_qt, qt.data(), qt.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_chan_ids, h_chan_ids.data(), h_chan_ids.size() * sizeof(int),
                          cudaMemcpyHostToDevice));

            CK(gnss_cuda::launch_waveform(d_code, d_jobs, n_spec, n_chan, p, nullptr, d_wave,
                                          d_nenergy, 0));
            CK(gnss_cuda::launch_correlate_nm(d_qt, d_scale, d_chan_ids, d_wave, d_jobs, nullptr,
                                              n_spec, n_chan, n_elem, n_elem, n_chan, p, d_ncorr,
                                              0));
            CK(cudaDeviceSynchronize());

            std::vector<double2> nc((size_t)4 * n_spec * n_chan * n_elem);
            std::vector<double> ne((size_t)4 * n_spec * n_chan);
            CK(cudaMemcpy(nc.data(), d_ncorr, nc.size() * sizeof(double2), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(ne.data(), d_nenergy, ne.size() * sizeof(double),
                          cudaMemcpyDeviceToHost));

            double cmax = 0.0, emax = 0.0;
            for (int b = 0; b < n_spec; ++b)
                for (int j = 0; j < 4; ++j)
                    for (int c = 0; c < n_chan; ++c) {
                        const size_t kf = (size_t)(4 * b + j) * n_chan + c;
                        const size_t ks = ((size_t)(4 * b + j) * n_chan + c) * n_elem + 0;
                        const std::complex<double> a(fc[kf].x, fc[kf].y);
                        const std::complex<double> bb(nc[ks].x, nc[ks].y);
                        cmax = std::max(cmax, std::abs(bb - a) / std::max(1e-9, std::abs(a)));
                        emax = std::max(emax, std::abs(ne[kf] - fe[kf])
                                                  / std::max(1e-9, std::abs(fe[kf])));
                    }
            bool split_ok = (cmax < CORR_TOL) && (emax == 0.0);
            printf("CHORD split (waveform + NxM) vs fused despread, N=1: corr %.3e (< %.0e) "
                   "energy %.3e (exact) %s\n",
                   cmax, CORR_TOL, emax, split_ok ? "OK" : "FAIL");

            // --- Second-Nyquist-zone channels (DespreadParams::conj_flip): channel 1's bytes
            // conjugated (imag nibble negated) and flagged must correlate exactly as the same
            // bytes unconjugated and unflagged, on every row, channel and element. The base
            // copy moves channel 1's imag -8 to -7, whose negation 4 bits can hold.
            {
                std::vector<unsigned char> qb = qt, qc;
                for (int m = 0; m < n_hops; ++m) {
                    unsigned char& b = qb[((size_t)m * n_chan + 1) * n_elem + 0];
                    if ((b & 0x0f) == 0)
                        b = (unsigned char)((b & 0xf0) | 1);
                }
                qc = qb;
                for (int m = 0; m < n_hops; ++m) {
                    unsigned char& b = qc[((size_t)m * n_chan + 1) * n_elem + 0];
                    const int im = (int)(b & 0x0f) - 8;
                    b = (unsigned char)((b & 0xf0) | ((-im + 8) & 0x0f));
                }
                auto run = [&](const std::vector<unsigned char>& bytes,
                               const gnss_cuda::DespreadParams& pp) {
                    CK(cudaMemcpy(d_qt, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
                    CK(gnss_cuda::launch_correlate_nm(d_qt, d_scale, d_chan_ids, d_wave, d_jobs,
                                                      nullptr, n_spec, n_chan, n_elem, n_elem,
                                                      n_chan, pp, d_ncorr, 0));
                    CK(cudaDeviceSynchronize());
                    std::vector<double2> out(nc.size());
                    CK(cudaMemcpy(out.data(), d_ncorr, out.size() * sizeof(double2),
                                  cudaMemcpyDeviceToHost));
                    return out;
                };
                gnss_cuda::DespreadParams pf = p;
                pf.conj_flip = 1ULL << 1;
                const std::vector<double2> ref = run(qb, p), flip = run(qc, pf);
                CK(cudaMemcpy(d_qt, qt.data(), qt.size(), cudaMemcpyHostToDevice));
                size_t ndiff = 0, nlive = 0;
                for (size_t i = 0; i < ref.size(); ++i) {
                    ndiff += (flip[i].x != ref[i].x || flip[i].y != ref[i].y);
                    nlive += (ref[i].x != 0.0 || ref[i].y != 0.0);
                }
                const bool zone2_ok = ndiff == 0 && nlive > 0 && n_chan > 1;
                printf("second-zone channel (conj_flip) on conjugated bytes == plain: %zu of %zu "
                       "differ (%zu non-zero) %s\n",
                       ndiff, ref.size(), nlive, zone2_ok ? "OK" : "FAIL");
                split_ok = split_ok && zone2_ok;
            }

            // --- Streamed data signs on the waveform path: job 0 carries three symbols, the
            // middle one negative; its wave rows must be the unsigned ones negated over exactly
            // the middle symbol's hops, and every other job and every energy unchanged.
            {
                std::vector<gnss_cuda::DespreadJob> nj = jobs;
                const int e1 = n_hops / 3, e2 = 2 * n_hops / 3;
                nj[0].nav_n = 3;
                nj[0].nav_edge[0] = e1;
                nj[0].nav_edge[1] = e2;
                nj[0].nav[0] = 1;
                nj[0].nav[1] = -1;
                nj[0].nav[2] = 1;
                gnss_cuda::DespreadJob* d_nj = nullptr;
                float2* d_nwave = nullptr;
                double* d_nen = nullptr;
                const size_t nw = (size_t)3 * n_spec * n_chan * n_hops;
                CK(cudaMalloc(&d_nj, nj.size() * sizeof(gnss_cuda::DespreadJob)));
                CK(cudaMalloc(&d_nwave, nw * sizeof(float2)));
                CK(cudaMalloc(&d_nen, (size_t)4 * n_spec * n_chan * sizeof(double)));
                CK(cudaMemcpy(d_nj, nj.data(), nj.size() * sizeof(gnss_cuda::DespreadJob),
                              cudaMemcpyHostToDevice));
                CK(gnss_cuda::launch_waveform(d_code, d_nj, n_spec, n_chan, p, nullptr, d_nwave,
                                              d_nen, 0));
                CK(cudaDeviceSynchronize());
                std::vector<float2> w0(nw), w1(nw);
                std::vector<double> en((size_t)4 * n_spec * n_chan);
                CK(cudaMemcpy(w0.data(), d_wave, nw * sizeof(float2), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(w1.data(), d_nwave, nw * sizeof(float2), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(en.data(), d_nen, en.size() * sizeof(double),
                              cudaMemcpyDeviceToHost));
                long bad = 0, flipped = 0;
                for (int b = 0; b < n_spec; ++b)
                    for (int t = 0; t < 3; ++t)
                        for (int c = 0; c < n_chan; ++c)
                            for (int m = 0; m < n_hops; ++m) {
                                const size_t k = ((size_t)(3 * b + t) * n_chan + c) * n_hops + m;
                                const float sg = (b == 0 && m >= e1 && m < e2) ? -1.f : 1.f;
                                if (w1[k].x != sg * w0[k].x || w1[k].y != sg * w0[k].y)
                                    ++bad;
                                else if (sg < 0.f && (w0[k].x != 0.f || w0[k].y != 0.f))
                                    ++flipped;
                            }
                const bool en_ok = std::equal(en.begin(), en.end(), ne.begin());
                const bool nav_ok = bad == 0 && flipped > 0 && en_ok;
                printf("waveform data signs: %ld samples differ from +-the unsigned wave, %ld "
                       "flipped, energies %s: %s\n",
                       bad, flipped, en_ok ? "equal" : "DIFFER", nav_ok ? "OK" : "FAIL");
                pass &= nav_ok;
                cudaFree(d_nj);
                cudaFree(d_nwave);
                cudaFree(d_nen);
            }

            // --- Masked symbols (nav 0) on the waveform path: job 0 carries four symbols, +1,
            // 0, -1, +1, the masked one across job 0's head gate at hop 40. Checked against a
            // CPU reference from the unsigned rows: the wave rows are the unsigned ones times
            // the symbol's sign, zero over the masked hops, in the plain and the rotated
            // synthesis; the energy rows the unsigned hops' energy summed over the unmasked
            // hops; the correlation the coherent sum over the unmasked hops alone. Job 1 must
            // not change.
            {
                const int e[3] = {20, n_hops / 2, 3 * n_hops / 4};
                const int8_t sym_sign[4] = {1, 0, -1, 1};
                std::vector<gnss_cuda::DespreadJob> mj = jobs;
                mj[0].nav_n = 4;
                for (int k = 0; k < 3; ++k)
                    mj[0].nav_edge[k] = e[k];
                for (int k = 0; k < 4; ++k)
                    mj[0].nav[k] = sym_sign[k];
                // The sign the reference applies at (job, hop).
                std::vector<float> sg((size_t)n_hops, 1.f);
                for (int m = 0; m < n_hops; ++m) {
                    int k = 0;
                    while (k < 3 && m >= e[k])
                        ++k;
                    sg[m] = (float)sym_sign[k];
                }
                const size_t nw = (size_t)3 * n_spec * n_chan * n_hops;
                const size_t n_en = (size_t)4 * n_spec * n_chan;
                const size_t n_cr = (size_t)4 * n_spec * n_chan * n_elem;
                gnss_cuda::DespreadJob* d_mj = nullptr;
                float2* d_mw = nullptr;
                double* d_men = nullptr;
                double2* d_mc = nullptr;
                float* d_mrot = nullptr;
                CK(cudaMalloc(&d_mj, mj.size() * sizeof(gnss_cuda::DespreadJob)));
                CK(cudaMalloc(&d_mw, nw * sizeof(float2)));
                CK(cudaMalloc(&d_men, n_en * sizeof(double)));
                CK(cudaMalloc(&d_mc, n_cr * sizeof(double2)));
                CK(cudaMalloc(&d_mrot, (size_t)n_spec * n_chan * sizeof(float)));
                CK(cudaMemcpy(d_mj, mj.data(), mj.size() * sizeof(gnss_cuda::DespreadJob),
                              cudaMemcpyHostToDevice));
                std::vector<float> h_mrot((size_t)n_spec * n_chan);
                for (size_t i = 0; i < h_mrot.size(); ++i)
                    h_mrot[i] = 0.1f * (float)(i + 1);
                CK(cudaMemcpy(d_mrot, h_mrot.data(), h_mrot.size() * sizeof(float),
                              cudaMemcpyHostToDevice));
                auto synth = [&](const gnss_cuda::DespreadJob* dj, const float* rot,
                                 std::vector<float2>& w, std::vector<double>& en) {
                    w.resize(nw);
                    en.resize(n_en);
                    CK(gnss_cuda::launch_waveform(d_code, dj, n_spec, n_chan, p, rot, d_mw, d_men,
                                                  0));
                    CK(cudaDeviceSynchronize());
                    CK(cudaMemcpy(w.data(), d_mw, nw * sizeof(float2), cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(en.data(), d_men, n_en * sizeof(double), cudaMemcpyDeviceToHost));
                };
                // The masked job's wave rows must be the unsigned ones times sg; its energy rows
                // the unsigned rows' energy over the unmasked hops (E and L equal to P under rot).
                // Job 1's rows must be the unsigned ones exactly.
                auto check_rows = [&](const char* what, const float* rot) {
                    std::vector<float2> w0, w1;
                    std::vector<double> en0, en1;
                    synth(d_jobs, rot, w0, en0);
                    synth(d_mj, rot, w1, en1);
                    long bad = 0, zeroed = 0, flipped = 0;
                    double erel = 0.0;
                    for (int b = 0; b < n_spec; ++b)
                        for (int t = 0; t < 3; ++t)
                            for (int c = 0; c < n_chan; ++c)
                                for (int m = 0; m < n_hops; ++m) {
                                    const size_t k =
                                        ((size_t)(3 * b + t) * n_chan + c) * n_hops + m;
                                    const float s = b == 0 ? sg[m] : 1.f;
                                    if (w1[k].x != s * w0[k].x || w1[k].y != s * w0[k].y)
                                        ++bad;
                                    else if (s == 0.f && (w0[k].x != 0.f || w0[k].y != 0.f))
                                        ++zeroed;
                                    else if (s < 0.f && (w0[k].x != 0.f || w0[k].y != 0.f))
                                        ++flipped;
                                }
                    for (int c = 0; c < n_chan; ++c)
                        for (int j = 0; j < 4; ++j) {
                            const int t = rot ? 1 : (j == 3 ? 1 : j);
                            double ref = 0.0;
                            for (int m = 0; m < n_hops; ++m) {
                                if (sg[m] == 0.f || (j == 3 && m >= ftrials[0].m_head))
                                    continue;
                                const float2 v = w0[((size_t)t * n_chan + c) * n_hops + m];
                                ref += (double)(v.x * v.x + v.y * v.y);
                            }
                            const double got = en1[(size_t)j * n_chan + c];
                            erel = std::max(erel, std::fabs(got - ref) / std::max(1e-30, ref));
                        }
                    const bool other_ok =
                        std::equal(en1.begin() + 4 * n_chan, en1.end(), en0.begin() + 4 * n_chan);
                    const bool ok =
                        bad == 0 && zeroed > 0 && flipped > 0 && erel < 1e-6 && other_ok;
                    printf("masked symbol, %s: %ld samples differ from sign x unsigned (%ld "
                           "zeroed, %ld flipped), energy vs unmasked hops %.2e, job 1 %s: %s\n",
                           what, bad, zeroed, flipped, erel, other_ok ? "equal" : "DIFFERS",
                           ok ? "OK" : "FAIL");
                    return ok;
                };
                bool mask_ok = check_rows("plain", nullptr);
                mask_ok = check_rows("rotated", d_mrot) && mask_ok;

                // The correlation of the plain masked rows against the coherent sum of the
                // unsigned rows over the unmasked hops, each signed, in double.
                std::vector<float2> w0, w1;
                std::vector<double> en0, en1;
                synth(d_jobs, nullptr, w0, en0);
                synth(d_mj, nullptr, w1, en1);
                CK(gnss_cuda::launch_correlate_nm(d_qt, d_scale, d_chan_ids, d_mw, d_mj, nullptr,
                                                  n_spec, n_chan, n_elem, n_elem, n_chan, p, d_mc,
                                                  0));
                CK(cudaDeviceSynchronize());
                std::vector<double2> mc(n_cr);
                CK(cudaMemcpy(mc.data(), d_mc, n_cr * sizeof(double2), cudaMemcpyDeviceToHost));
                double cworst = 0.0, cleft = 0.0;
                for (int j = 0; j < 4; ++j) {
                    const int t = j == 3 ? 1 : j;
                    double d2 = 0.0, r2 = 0.0, l2 = 0.0;
                    for (int c = 0; c < n_chan; ++c) {
                        std::complex<double> ref(0.0, 0.0), left(0.0, 0.0);
                        for (int m = 0; m < n_hops; ++m) {
                            if (j == 3 && m >= ftrials[0].m_head)
                                continue;
                            const float2 dd = deq[(size_t)c * n_hops + m];
                            const float2 v = w0[((size_t)t * n_chan + c) * n_hops + m];
                            const std::complex<double> term =
                                std::complex<double>(dd.x, dd.y)
                                * std::conj(std::complex<double>(v.x, v.y));
                            if (sg[m] == 0.f)
                                left += term;
                            else
                                ref += (double)sg[m] * term;
                        }
                        const size_t k = ((size_t)j * n_chan + c) * n_elem;
                        d2 += std::norm(std::complex<double>(mc[k].x, mc[k].y) - ref);
                        r2 += std::norm(ref);
                        l2 += std::norm(left);
                    }
                    cworst = std::max(cworst, std::sqrt(d2 / std::max(1e-60, r2)));
                    // What the masked hops would have added, against the masked prompt: the
                    // check above can only fail if this is well over its tolerance.
                    if (j == 1)
                        cleft = std::sqrt(l2 / std::max(1e-60, r2));
                }
                // Job 1's correlation is the unsigned one exactly.
                bool other_c = true;
                for (size_t k = (size_t)4 * n_chan * n_elem; k < n_cr; ++k)
                    other_c = other_c && mc[k].x == nc[k].x && mc[k].y == nc[k].y;
                const bool corr_ok = cworst < CORR_TOL && cleft > 100.0 * CORR_TOL && other_c;
                printf("masked symbol, correlation vs the unmasked hops' coherent sum: %.2e (< "
                       "%.0e; the masked hops would add %.2e), job 1 %s: %s\n",
                       cworst, CORR_TOL, cleft, other_c ? "equal" : "DIFFERS",
                       corr_ok ? "OK" : "FAIL");
                pass &= mask_ok && corr_ok;
                cudaFree(d_mj);
                cudaFree(d_mw);
                cudaFree(d_men);
                cudaFree(d_mc);
                cudaFree(d_mrot);
            }

            // --- Code shift keying on the waveform path: job 0's middle symbol is shifted by
            // csk chips. Over that symbol's hops its wave rows must match a job whose code phase
            // is advanced by the same chips, and elsewhere the unshifted rows exactly.
            {
                std::vector<gnss_cuda::DespreadJob> cj = jobs, rj = jobs;
                const int e1 = n_hops / 3, e2 = 2 * n_hops / 3;
                const int sh = 74;
                cj[0].nav_n = 3;
                cj[0].nav_edge[0] = e1;
                cj[0].nav_edge[1] = e2;
                cj[0].nav[0] = cj[0].nav[1] = cj[0].nav[2] = 1;
                cj[0].csk[1] = sh;
                rj[0].cp_ref = std::fmod(jobs[0].cp_ref + sh, (double)jobs[0].code_len);
                const size_t nw = (size_t)3 * n_spec * n_chan * n_hops;
                std::vector<float2> w0(nw), wc_(nw), wr(nw);
                CK(cudaMemcpy(w0.data(), d_wave, nw * sizeof(float2), cudaMemcpyDeviceToHost));
                gnss_cuda::DespreadJob* d_cj = nullptr;
                float2* d_cw = nullptr;
                double* d_cen = nullptr;
                CK(cudaMalloc(&d_cj, cj.size() * sizeof(gnss_cuda::DespreadJob)));
                CK(cudaMalloc(&d_cw, nw * sizeof(float2)));
                CK(cudaMalloc(&d_cen, (size_t)4 * n_spec * n_chan * sizeof(double)));
                for (int pass_i = 0; pass_i < 2; ++pass_i) {
                    const auto& jj = pass_i == 0 ? cj : rj;
                    CK(cudaMemcpy(d_cj, jj.data(), jj.size() * sizeof(gnss_cuda::DespreadJob),
                                  cudaMemcpyHostToDevice));
                    CK(gnss_cuda::launch_waveform(d_code, d_cj, n_spec, n_chan, p, nullptr, d_cw,
                                                  d_cen, 0));
                    CK(cudaDeviceSynchronize());
                    CK(cudaMemcpy(pass_i == 0 ? wc_.data() : wr.data(), d_cw, nw * sizeof(float2),
                                  cudaMemcpyDeviceToHost));
                }
                long outside = 0;
                double dmax = 0.0, amax = 0.0, moved = 0.0;
                for (int b = 0; b < n_spec; ++b)
                    for (int t = 0; t < 3; ++t)
                        for (int c = 0; c < n_chan; ++c)
                            for (int m = 0; m < n_hops; ++m) {
                                const size_t k = ((size_t)(3 * b + t) * n_chan + c) * n_hops + m;
                                if (b != 0 || m < e1 || m >= e2) {
                                    outside += wc_[k].x != w0[k].x || wc_[k].y != w0[k].y;
                                    continue;
                                }
                                dmax = std::max(dmax, (double)std::hypot(wc_[k].x - wr[k].x,
                                                                         wc_[k].y - wr[k].y));
                                amax = std::max(amax, (double)std::hypot(wr[k].x, wr[k].y));
                                moved = std::max(moved, (double)std::hypot(wc_[k].x - w0[k].x,
                                                                           wc_[k].y - w0[k].y));
                            }
                const bool csk_ok = outside == 0 && dmax <= 1e-4 * amax && moved > 0.1 * amax;
                printf("waveform code shift: %ld samples outside the shifted symbol differ, "
                       "inside |shifted - advanced job| %.2e of %.2e (moved %.2e): %s\n",
                       outside, dmax, amax, moved, csk_ok ? "OK" : "FAIL");
                pass &= csk_ok;
                cudaFree(d_cj);
                cudaFree(d_cw);
                cudaFree(d_cen);
            }

            // --- E/L from the prompt (launch_waveform's rot) vs the fused kernel's own E/L ---
            // Row 0 (the prompt - ds trial) is the prompt rotated by +2 pi (f_c - f_car)
            // ds/cps/fs on the channel at f_c; row 2 the opposite (the sign is empirical). The
            // rotation ignores the delay's phase ramp across one channel (0.06 rad at CHORD,
            // 0.4 rad at this test's 125 kHz channels), so the checks are: P and P_HEAD as
            // before, and the rotated prompt much closer to the fused E than the opposite
            // rotation (which is what the L row carries) is. The tracker's configuration
            // (rot_prompt_only, E and L rotated in the correlator) must also match the
            // correlation of the rotated wave rows.
            {
                std::vector<float> h_rot((size_t)n_spec * n_chan);
                const double delay_s = (double)comb * spacing / cps / fs;
                const double f_car = wc * fs / (2.0 * M_PI);
                for (int b = 0; b < n_spec; ++b)
                    for (int c = 0; c < n_chan; ++c) {
                        const double f_c = bank.chan_freq(cover[c]);
                        h_rot[(size_t)b * n_chan + c] =
                            (float)(2.0 * M_PI * (f_c - f_car) * delay_s);
                    }
                float* d_rot = nullptr;
                CK(cudaMalloc(&d_rot, h_rot.size() * sizeof(float)));
                CK(cudaMemcpy(d_rot, h_rot.data(), h_rot.size() * sizeof(float),
                              cudaMemcpyHostToDevice));
                gnss_cuda::DespreadParams pp = p;
                pp.rot_prompt_only = 1;
                CK(gnss_cuda::launch_waveform(d_code, d_jobs, n_spec, n_chan, pp, d_rot, d_wave,
                                              d_nenergy, 0));
                CK(gnss_cuda::launch_correlate_nm(d_qt, d_scale, d_chan_ids, d_wave, d_jobs, d_rot,
                                                  n_spec, n_chan, n_elem, n_elem, n_chan, pp,
                                                  d_ncorr, 0));
                CK(cudaDeviceSynchronize());
                std::vector<double2> rc((size_t)4 * n_spec * n_chan * n_elem);
                std::vector<double> re((size_t)4 * n_spec * n_chan);
                CK(cudaMemcpy(rc.data(), d_ncorr, rc.size() * sizeof(double2),
                              cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(re.data(), d_nenergy, re.size() * sizeof(double),
                              cudaMemcpyDeviceToHost));
                // The rotated wave rows correlated as they are (the pack below reads them too).
                CK(gnss_cuda::launch_waveform(d_code, d_jobs, n_spec, n_chan, p, d_rot, d_wave,
                                              d_nenergy, 0));
                CK(gnss_cuda::launch_correlate_nm(d_qt, d_scale, d_chan_ids, d_wave, d_jobs,
                                                  nullptr, n_spec, n_chan, n_elem, n_elem, n_chan,
                                                  p, d_ncorr, 0));
                CK(cudaDeviceSynchronize());
                std::vector<double2> wc_((size_t)4 * n_spec * n_chan * n_elem);
                CK(cudaMemcpy(wc_.data(), d_ncorr, wc_.size() * sizeof(double2),
                              cudaMemcpyDeviceToHost));
                double pmax = 0.0, same = 0.0, flip = 0.0, den = 0.0, emaxr = 0.0, wmax = 0.0;
                for (int b = 0; b < n_spec; ++b)
                    for (int c = 0; c < n_chan; ++c) {
                        auto at = [&](int j) {
                            const size_t k = ((size_t)(4 * b + j) * n_chan + c) * n_elem;
                            return std::complex<double>(rc[k].x, rc[k].y);
                        };
                        auto fused = [&](int j) {
                            const size_t k = (size_t)(4 * b + j) * n_chan + c;
                            return std::complex<double>(fc[k].x, fc[k].y);
                        };
                        for (int j = 1; j < 4; j += 2) { // P, P_HEAD
                            const size_t k = (size_t)(4 * b + j) * n_chan + c;
                            pmax = std::max(pmax, std::abs(at(j) - fused(j))
                                                      / std::max(1e-9, std::abs(fused(j))));
                            emaxr = std::max(emaxr, std::fabs(re[k] - fe[k])
                                                        / std::max(1e-9, std::fabs(fe[k])));
                        }
                        for (int j = 0; j < 3; j += 2) { // E, L vs the rotated wave rows
                            const size_t k = ((size_t)(4 * b + j) * n_chan + c) * n_elem;
                            const std::complex<double> w(wc_[k].x, wc_[k].y);
                            wmax =
                                std::max(wmax, std::abs(at(j) - w) / std::max(1e-9, std::abs(w)));
                        }
                        // E and L energy rows must equal the prompt's
                        const size_t kp = (size_t)(4 * b + 1) * n_chan + c;
                        for (int j = 0; j < 3; j += 2)
                            emaxr = std::max(emaxr, std::fabs(re[kp + (j - 1) * n_chan] - re[kp])
                                                        / std::max(1e-9, re[kp]));
                        same += std::norm(at(0) - fused(0)) + std::norm(at(2) - fused(2));
                        flip += std::norm(at(2) - fused(0)) + std::norm(at(0) - fused(2));
                        den += std::norm(fused(0)) + std::norm(fused(2));
                    }
                const double r_same = std::sqrt(same / std::max(1e-30, den));
                const double r_flip = std::sqrt(flip / std::max(1e-30, den));
                const bool rot_ok = (pmax < CORR_TOL) && (emaxr == 0.0) && (wmax < CORR_TOL)
                                    && (r_same < 0.25) && (r_same < 0.25 * r_flip);
                printf("E/L from the rotated prompt vs fused E/L: P,P_HEAD %.3e, energy %.3e "
                       "(exact), E/L vs the rotated rows' correlation %.3e, E/L residual %.3e "
                       "(opposite rotation %.3e) %s\n",
                       pmax, emaxr, wmax, r_same, r_flip, rot_ok ? "OK" : "FAIL");
                split_ok = split_ok && rot_ok;

                // --- The pack's lane contract: two lanes per slot (P, P_HEAD) must hold the
                // bytes the four-lane layout holds at its P and P_HEAD lanes, head gate and
                // scale included (job 0 gates the head at hop 40, job 1 has none); lanes the
                // chain does not own are untouched. Written at lane_base 16, a chain sharing
                // the axis with another. ---
                {
                    const int n_slot = n_spec, pitch = 48;
                    std::vector<int> h_s2s(n_slot), h_cmap(n_chan);
                    for (int s = 0; s < n_slot; ++s)
                        h_s2s[s] = s;
                    for (int c = 0; c < n_chan; ++c)
                        h_cmap[c] = c;
                    int *d_s2s = nullptr, *d_cmap = nullptr;
                    unsigned char *d_s4 = nullptr, *d_s2 = nullptr;
                    const size_t sbytes = (size_t)n_hops * n_chan * pitch;
                    CK(cudaMalloc(&d_s2s, h_s2s.size() * sizeof(int)));
                    CK(cudaMalloc(&d_cmap, h_cmap.size() * sizeof(int)));
                    CK(cudaMalloc(&d_s4, sbytes));
                    CK(cudaMalloc(&d_s2, sbytes));
                    CK(cudaMemcpy(d_s2s, h_s2s.data(), h_s2s.size() * sizeof(int),
                                  cudaMemcpyHostToDevice));
                    CK(cudaMemcpy(d_cmap, h_cmap.data(), h_cmap.size() * sizeof(int),
                                  cudaMemcpyHostToDevice));
                    CK(cudaMemset(d_s4, 0, sbytes));
                    CK(cudaMemset(d_s2, 0, sbytes));
                    CK(gnss_cuda::launch_pack44(d_wave, d_nenergy, nullptr, d_jobs, d_s2s, n_slot,
                                                4, n_chan, n_hops, d_cmap, n_chan, 4 * n_slot, 0,
                                                pitch, d_s4, 0));
                    CK(gnss_cuda::launch_pack44(d_wave, d_nenergy, nullptr, d_jobs, d_s2s, n_slot,
                                                2, n_chan, n_hops, d_cmap, n_chan, 2 * n_slot, 16,
                                                pitch, d_s2, 0));
                    CK(cudaDeviceSynchronize());
                    std::vector<unsigned char> h4(sbytes), h2(sbytes);
                    CK(cudaMemcpy(h4.data(), d_s4, sbytes, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(h2.data(), d_s2, sbytes, cudaMemcpyDeviceToHost));
                    long bad = 0, live = 0, stray = 0;
                    for (int m = 0; m < n_hops; ++m)
                        for (int c = 0; c < n_chan; ++c) {
                            const unsigned char* a4 = h4.data() + ((size_t)m * n_chan + c) * pitch;
                            const unsigned char* a2 = h2.data() + ((size_t)m * n_chan + c) * pitch;
                            for (int s = 0; s < n_slot; ++s) {
                                bad += (a2[16 + 2 * s] != a4[4 * s + 1]);     // P
                                bad += (a2[16 + 2 * s + 1] != a4[4 * s + 3]); // P_HEAD
                                live += (a4[4 * s + 1] != 0x88) + (a4[4 * s + 3] != 0x88);
                            }
                            for (int l = 0; l < pitch; ++l)
                                if ((l < 16 || l >= 16 + 2 * n_slot) && a2[l] != 0)
                                    ++stray;
                        }
                    const bool pack_ok = bad == 0 && live > 0 && stray == 0;
                    printf("pack lanes: two per slot = the four-lane P/P_HEAD bytes, %ld "
                           "mismatches over %ld cells (%ld live), %ld bytes outside the "
                           "chain's lanes %s\n",
                           bad, (long)n_hops * n_chan * n_slot * 2, live, stray,
                           pack_ok ? "OK" : "FAIL");
                    split_ok = split_ok && pack_ok;
                    // Second-zone channel 1 (conj_flip): its replica bytes are the plain pack's
                    // with the imag nibble negated (the pack clamps to +-7, symmetric), and
                    // every other byte is the same.
                    {
                        CK(cudaMemset(d_s2, 0, sbytes));
                        CK(gnss_cuda::launch_pack44(d_wave, d_nenergy, nullptr, d_jobs, d_s2s,
                                                    n_slot, 4, n_chan, n_hops, d_cmap, n_chan,
                                                    4 * n_slot, 0, pitch, d_s2, 0, 1ULL << 1));
                        CK(cudaDeviceSynchronize());
                        std::vector<unsigned char> hf(sbytes);
                        CK(cudaMemcpy(hf.data(), d_s2, sbytes, cudaMemcpyDeviceToHost));
                        long fbad = 0, flive = 0;
                        for (int m = 0; m < n_hops; ++m)
                            for (int c = 0; c < n_chan; ++c)
                                for (int l = 0; l < pitch; ++l) {
                                    const size_t i = ((size_t)m * n_chan + c) * pitch + l;
                                    unsigned char want = h4[i];
                                    if (c == 1) {
                                        const int im = (int)(h4[i] & 0x0f) - 8;
                                        want = (unsigned char)((h4[i] & 0xf0) | ((-im + 8) & 0x0f));
                                        flive += (h4[i] != 0x88 && h4[i] != 0);
                                    }
                                    fbad += (hf[i] != want);
                                }
                        const bool flip_ok = fbad == 0 && flive > 0;
                        printf("pack, second-zone channel (conj_flip): replica imag negated on "
                               "channel 1 only, %ld mismatches (%ld live) %s\n",
                               fbad, flive, flip_ok ? "OK" : "FAIL");
                        split_ok = split_ok && flip_ok;
                    }
                    CK(cudaFree(d_s2s));
                    CK(cudaFree(d_cmap));
                    CK(cudaFree(d_s4));
                    CK(cudaFree(d_s2));
                }
                // --- A chain and its data component in one launch (launch_waveform_pair) ---
                // The data code is the first half of a code made of two equal halves, so at half
                // the chain's length it exercises the index reduction: its prompt must equal that
                // doubled code's own prompt-only launch bit for bit, and the chain's prompt rows
                // and energies must equal its own launch's.
                if (code8.size() % 2 == 0) {
                    const size_t L = code8.size(), H = L / 2;
                    std::vector<int8_t> full(L);
                    for (size_t i = 0; i < L; ++i) // differs from the chain's code
                        full[i] = (int8_t)(code8[i % H] * (((i % H) % 3) ? 1 : -1));
                    std::vector<gnss_cuda::DespreadJob> half = jobs;
                    for (auto& j : half)
                        j.code_len = (int)H;
                    int8_t* d_full = nullptr;
                    gnss_cuda::DespreadJob* d_half = nullptr;
                    const size_t nw = (size_t)3 * n_spec * n_chan * n_hops;
                    const size_t ne = (size_t)4 * n_spec * n_chan;
                    float2* d_w[4];
                    double* d_e[4];
                    CK(cudaMalloc(&d_full, L));
                    CK(cudaMemcpy(d_full, full.data(), L, cudaMemcpyHostToDevice));
                    CK(cudaMalloc(&d_half, half.size() * sizeof(gnss_cuda::DespreadJob)));
                    CK(cudaMemcpy(d_half, half.data(), half.size() * sizeof(gnss_cuda::DespreadJob),
                                  cudaMemcpyHostToDevice));
                    for (int k = 0; k < 4; ++k) {
                        CK(cudaMalloc(&d_w[k], nw * sizeof(float2)));
                        CK(cudaMalloc(&d_e[k], ne * sizeof(double)));
                    }
                    // 0, 1: the chain and the doubled code alone; 2, 3: the pair
                    CK(gnss_cuda::launch_waveform(d_code, d_jobs, n_spec, n_chan, pp, d_rot, d_w[0],
                                                  d_e[0], 0));
                    CK(gnss_cuda::launch_waveform(d_full, d_jobs, n_spec, n_chan, pp, d_rot, d_w[1],
                                                  d_e[1], 0));
                    CK(gnss_cuda::launch_waveform_pair(d_code, d_jobs, d_full, d_half, n_spec,
                                                       n_chan, pp, d_rot, d_w[2], d_e[2], d_w[3],
                                                       d_e[3], 0));
                    CK(cudaDeviceSynchronize());
                    std::vector<float2> hw[4];
                    std::vector<double> he[4];
                    for (int k = 0; k < 4; ++k) {
                        hw[k].resize(nw);
                        he[k].resize(ne);
                        CK(cudaMemcpy(hw[k].data(), d_w[k], nw * sizeof(float2),
                                      cudaMemcpyDeviceToHost));
                        CK(cudaMemcpy(he[k].data(), d_e[k], ne * sizeof(double),
                                      cudaMemcpyDeviceToHost));
                    }
                    size_t bad_w = 0, bad_e = 0;
                    for (int k = 0; k < 2; ++k) {
                        for (int b = 0; b < n_spec; ++b) { // the P rows, the only ones written
                            const size_t o = (size_t)(3 * b + 1) * n_chan * n_hops;
                            bad_w += std::memcmp(&hw[k][o], &hw[k + 2][o],
                                                 (size_t)n_chan * n_hops * sizeof(float2))
                                     != 0;
                        }
                        bad_e +=
                            std::memcmp(he[k].data(), he[k + 2].data(), ne * sizeof(double)) != 0;
                    }
                    // the data code must change the prompt, or the check would pass vacuously
                    const bool differs = std::memcmp(&hw[0][(size_t)n_chan * n_hops],
                                                     &hw[1][(size_t)n_chan * n_hops],
                                                     (size_t)n_chan * n_hops * sizeof(float2))
                                         != 0;
                    const bool pair_ok = bad_w == 0 && bad_e == 0 && differs;
                    printf("Chain + data component in one launch vs each alone: prompt rows %zu "
                           "differ, energies %zu differ (both exact; data code half the chain's) "
                           "%s\n",
                           bad_w, bad_e, pair_ok ? "OK" : "FAIL");
                    split_ok = split_ok && pair_ok;
                    for (int k = 0; k < 4; ++k) {
                        CK(cudaFree(d_w[k]));
                        CK(cudaFree(d_e[k]));
                    }
                    CK(cudaFree(d_half));
                    CK(cudaFree(d_full));
                }
                CK(cudaFree(d_rot));
            }

            // ---- Kernel split timing ----
            // enqueue_batch_nm launches launch_waveform (replica synthesis) then
            // launch_correlate_nm (the correlation over elements). Time them separately: the
            // correlation is the part CHORD's N^2 correlator can absorb (as it does for
            // cudaGnssInject's waveforms); the synthesis it cannot.
            {
                const int NIT = 200;
                cudaEvent_t e0, e1, e2;
                CK(cudaEventCreate(&e0));
                CK(cudaEventCreate(&e1));
                CK(cudaEventCreate(&e2));
                // warm-up
                CK(gnss_cuda::launch_waveform(d_code, d_jobs, n_spec, n_chan, p, nullptr, d_wave,
                                              d_nenergy, 0));
                CK(gnss_cuda::launch_correlate_nm(d_qt, d_scale, d_chan_ids, d_wave, d_jobs,
                                                  nullptr, n_spec, n_chan, n_elem, n_elem, n_chan,
                                                  p, d_ncorr, 0));
                CK(cudaDeviceSynchronize());
                CK(cudaEventRecord(e0, 0));
                for (int it = 0; it < NIT; ++it)
                    CK(gnss_cuda::launch_waveform(d_code, d_jobs, n_spec, n_chan, p, nullptr,
                                                  d_wave, d_nenergy, 0));
                CK(cudaEventRecord(e1, 0));
                for (int it = 0; it < NIT; ++it)
                    CK(gnss_cuda::launch_correlate_nm(d_qt, d_scale, d_chan_ids, d_wave, d_jobs,
                                                      nullptr, n_spec, n_chan, n_elem, n_elem,
                                                      n_chan, p, d_ncorr, 0));
                CK(cudaEventRecord(e2, 0));
                CK(cudaDeviceSynchronize());
                float ms_syn = 0.f, ms_cor = 0.f;
                CK(cudaEventElapsedTime(&ms_syn, e0, e1));
                CK(cudaEventElapsedTime(&ms_cor, e1, e2));
                ms_syn /= NIT;
                ms_cor /= NIT;
                printf(
                    "KERNEL SPLIT (%d spec x %d chan x %d elem x %d hops):\n"
                    "   synthesis  (waveform)     %8.4f ms  %5.1f%%   <- N^2 cannot absorb this\n"
                    "   correlation(nm, %2d elem) %8.4f ms  %5.1f%%   <- this is the N^2 "
                    "candidate\n",
                    n_spec, n_chan, n_elem, p.n_hops, ms_syn, 100.0 * ms_syn / (ms_syn + ms_cor),
                    n_elem, ms_cor, 100.0 * ms_cor / (ms_syn + ms_cor));
                // Element sweep: synthesis does not depend on n_elem (one replica per PRN/chan/hop
                // serves every element) while the correlation scales with it, so a 1-element timing
                // understates the correlation's share.
                for (int ne : {1, 8, 32}) {
                    unsigned char* d_q2 = nullptr;
                    double2* d_c2 = nullptr;
                    CK(cudaMalloc(&d_q2, (size_t)n_hops * n_chan * ne));
                    CK(cudaMemset(d_q2, 0, (size_t)n_hops * n_chan * ne));
                    CK(cudaMalloc(&d_c2, (size_t)4 * n_spec * n_chan * ne * sizeof(double2)));
                    CK(gnss_cuda::launch_correlate_nm(d_q2, d_scale, d_chan_ids, d_wave, d_jobs,
                                                      nullptr, n_spec, n_chan, ne, ne, n_chan, p,
                                                      d_c2, 0));
                    CK(cudaDeviceSynchronize());
                    cudaEvent_t a0, a1;
                    CK(cudaEventCreate(&a0));
                    CK(cudaEventCreate(&a1));
                    CK(cudaEventRecord(a0, 0));
                    for (int it = 0; it < NIT; ++it)
                        CK(gnss_cuda::launch_correlate_nm(d_q2, d_scale, d_chan_ids, d_wave, d_jobs,
                                                          nullptr, n_spec, n_chan, ne, ne, n_chan,
                                                          p, d_c2, 0));
                    CK(cudaEventRecord(a1, 0));
                    CK(cudaDeviceSynchronize());
                    float ms = 0.f;
                    CK(cudaEventElapsedTime(&ms, a0, a1));
                    ms /= NIT;
                    printf("   n_elem %2d: synthesis %8.4f ms (%5.1f%%) | correlation %8.4f ms "
                           "(%5.1f%%)\n",
                           ne, ms_syn, 100.0 * ms_syn / (ms_syn + ms), ms,
                           100.0 * ms / (ms_syn + ms));
                    cudaEventDestroy(a0);
                    cudaEventDestroy(a1);
                    cudaFree(d_q2);
                    cudaFree(d_c2);
                }
                cudaEventDestroy(e0);
                cudaEventDestroy(e1);
                cudaEventDestroy(e2);
            }
            pass = pass && split_ok;

            cudaFree(d_qt);
            cudaFree(d_ncorr);

            // --- Element axis: N>1 indexing and stride ---
            // N=1 above checks the arithmetic, not the element indexing. Replicate the voltage into
            // every element, pad the element axis with a poison byte (0x00 = (-8,-8), the loudest
            // code; 0x88 decodes to zero and would hide a stride error), and require every element
            // to match the fused answer to CORR_TOL. n_elem = 5 with elem_stride = 7 is not a power
            // of two and is less than the stride. It is below the 32-wide element block, so
            // launch_correlate_nm makes the block 5 wide and the ragged-tail predication (n_elem
            // above 32, not a multiple of it) is not exercised.
            const int nE = 5, strideE = 7;
            std::vector<unsigned char> qm((size_t)n_hops * n_chan * strideE, 0x00); // poison
            for (int c = 0; c < n_chan; ++c)
                for (int m = 0; m < n_hops; ++m)
                    for (int e = 0; e < nE; ++e)
                        qm[((size_t)m * n_chan + c) * strideE + e] = q[(size_t)c * n_hops + m];

            unsigned char* d_qm = nullptr;
            double2* d_mcorr = nullptr;
            CK(cudaMalloc(&d_qm, qm.size()));
            CK(cudaMalloc(&d_mcorr, (size_t)4 * n_spec * n_chan * nE * sizeof(double2)));
            CK(cudaMemcpy(d_qm, qm.data(), qm.size(), cudaMemcpyHostToDevice));
            CK(gnss_cuda::launch_correlate_nm(d_qm, d_scale, d_chan_ids, d_wave, d_jobs, nullptr,
                                              n_spec, n_chan, nE, strideE, n_chan, p, d_mcorr, 0));
            CK(cudaDeviceSynchronize());
            std::vector<double2> mc((size_t)4 * n_spec * n_chan * nE);
            CK(cudaMemcpy(mc.data(), d_mcorr, mc.size() * sizeof(double2), cudaMemcpyDeviceToHost));

            double mmax = 0.0;
            for (int b = 0; b < n_spec; ++b)
                for (int j = 0; j < 4; ++j)
                    for (int c = 0; c < n_chan; ++c) {
                        const size_t kf = (size_t)(4 * b + j) * n_chan + c;
                        const std::complex<double> a(fc[kf].x, fc[kf].y);
                        for (int e = 0; e < nE; ++e) {
                            const size_t km = ((size_t)(4 * b + j) * n_chan + c) * nE + e;
                            const std::complex<double> bb(mc[km].x, mc[km].y);
                            mmax = std::max(mmax, std::abs(bb - a) / std::max(1e-9, std::abs(a)));
                        }
                    }
            printf("CHORD NxM element axis, N=%d stride=%d (poison-padded): max rel %.3e %s\n", nE,
                   strideE, mmax, (mmax < CORR_TOL) ? "OK" : "FAIL");
            pass = pass && (mmax < CORR_TOL);

            cudaFree(d_qm);
            cudaFree(d_mcorr);
            cudaFree(d_chan_ids);
            cudaFree(d_wave);
            cudaFree(d_nenergy);
        }

        cudaFree(d_deq);
        cudaFree(d_scale);
    }

    // --- What set_psi_synth refuses. GLO_L2P's 1 s m-sequence has no period below its length, so
    // its Psi table would be the whole code; L1 C/A's 1023-chip period passes, on the channels
    // around the 5 MHz carrier. Channel 0 lies at 0 Hz, where the carrier's two images are equally
    // far: the table, which holds the near one only, cannot serve it.
    struct PsiCase {
        const char* name;
        std::vector<int> channels;
        const char* refusal; ///< in the message, nullptr = accepted
    };
    for (const PsiCase& pc :
         {PsiCase{"GLO_L2P", {4, 5, 6}, "primary period"}, PsiCase{"GPS_L1CA", {4, 5, 6}, nullptr},
          PsiCase{"GPS_L1CA", {0, 4, 5, 6}, "far carrier image"}}) {
        const char* name = pc.name;
        const double pfs = 20.0e6;
        const int pN = 10;
        gnss::ChannelizedReplicaBank pbank(*gnss::signal_by_name(name), pfs, 5.0e6, pN, taps,
                                           dsp::window_from_string("hamming"), {1, 2});
        GnssCudaDespread pgpu(pbank, 2, pc.channels, 1000, pfs);
        std::string why;
        try {
            pgpu.set_psi_synth();
        } catch (const std::runtime_error& e) {
            why = e.what();
        }
        const bool ok =
            pc.refusal != nullptr ? why.find(pc.refusal) != std::string::npos : why.empty();
        printf("psi bound %s from channel %d: %s (%s)\n", name, pc.channels[0],
               why.empty() ? "accepted" : why.c_str(), ok ? "PASS" : "FAIL");
        pass &= ok;
    }

    // --- Throughput bench: GnssCudaDespread::despread_batch (upload_window, one batched launch and
    // one sync per record), every PRN slot in one batch. Reports records/s, and records/s over
    // 1 kHz as the realtime factor, which assumes L1 C/A's 1 ms records.
    //
    // The bench uses a 20 MSPS, N=10 front end (1000-hop records for L1 C/A, ~3.9 hops per thread),
    // not the correctness geometry above. The kernel's speed depends on hops per thread
    // (n_hops / min(pow2 >= n_hops, 256)): near 1 it is latency-bound and occupancy dominates; at
    // several it is throughput-bound and replica work dominates, and the two regimes rank kernel
    // changes differently. The 125-hop correctness geometry sits at ~1 hop per thread.
    const double bfs = 20.0e6, bf_off = 5.0e6; // IF = Fs/4
    const int bN = 10;
    for (int bench_prn : {12, 32}) {
        std::vector<int> prns;
        for (int q = 1; q <= bench_prn; ++q)
            prns.push_back(q);
        gnss::ChannelizedReplicaBank bbank(*sig, bfs, bf_off, bN, taps,
                                           dsp::window_from_string("hamming"), prns);
        const int bn_hops = bbank.repl_period_hops(); // 1000 @ L1/20MSPS
        const int bfft_len = 2 * bN;
        std::vector<int> bench_ids((size_t)bN);
        std::iota(bench_ids.begin(), bench_ids.end(), 0); // contiguous 0..bN-1 for the bench
        GnssCudaDespread gpu(bbank, bench_prn, bench_ids, bn_hops, bfs);
        std::vector<cf> win((size_t)bn_hops * bN);
        for (auto& v : win)
            v = cf((float)frand(), (float)frand());
        std::vector<GnssCudaDespread::Spec> specs(bench_prn);
        std::vector<int> allch(bN);
        for (int c = 0; c < bN; ++c)
            allch[c] = c;
        for (int q = 0; q < bench_prn; ++q)
            specs[q] = {q, 100.0 + 7.0 * q, 0.5, -4000.0 + 250.0 * q, allch};
        gpu.upload_window(win.data(), window_start);
        (void)gpu.despread_batch(specs); // warm-up (Phi builds + JIT)
        const int NREC = 2000;
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < NREC; ++r) {
            gpu.upload_window(win.data(), window_start + (long long)r * bn_hops * bfft_len);
            (void)gpu.despread_batch(specs);
        }
        const double dt =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("BENCH(live 20MSPS) %2d PRN x E/P/L x %2d chan x %d hops (%.1f hops/thread): "
               "%6.0f rec/s (%.1fx realtime @1kHz, %.0f PRN-despreads/s)\n",
               bench_prn, bN, bn_hops, (double)bn_hops / (bn_hops < 256 ? bn_hops : 256), NREC / dt,
               NREC / dt / 1000.0, 3.0 * bench_prn * NREC / dt);
    }
    return pass ? 0 : 1;
}
