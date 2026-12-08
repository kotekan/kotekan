// Synthetic bladeRF capture: GNSS signals plus noise as int8 I/Q at 122.88 MSPS, written as
// rawFileWrite records with GnssChanMetadata, for rawFileRead to replay into fftwEngine.
//
//   gnss_iqsim OUT_FILE N_FRAMES SEQ0 SAT [SAT...]
//     SAT = signal,prn,doppler_hz,cp_chips,cn0_dbhz[,nh_phase[,bit_periods]]
//
// cp_chips is the bank's code-phase argument, referred to sample 0. nh_phase >= 0 applies the
// signal's shared secondary code. bit_periods > 0 adds random data bits, one per that many
// code periods, and writes them to OUT_FILE.bits.<signal>.<prn>.
//
// Build: build.sh in this directory.
#include "gnssChannelizedReplica.hpp"
#include "gnssSignal.hpp"

#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static constexpr double FS = 122.88e6, F_LO = 1225.0e6, SIGMA = 22.0;
static constexpr long FRAME = 1966080; // samples, 16 ms

struct Sat {
    const gnss::SignalDescriptor* sig;
    std::unique_ptr<gnss::ChannelizedReplicaBank> bank;
    int prn, nh_phase = -1, bit_periods = 0;
    double dop, cp, amp;
    std::vector<int8_t> bits; // by bit index from sample 0, mod its length
};

int main(int argc, char** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s OUT_FILE N_FRAMES SEQ0 SAT [SAT...]\n", argv[0]);
        return 2;
    }
    const std::string out = argv[1];
    const long n_frames = atol(argv[2]);
    const long long seq0 = atoll(argv[3]);
    if (seq0 % FRAME != 0) {
        fprintf(stderr, "SEQ0 must be a multiple of %ld\n", FRAME);
        return 2;
    }
    std::vector<Sat> sats;
    for (int a = 4; a < argc; ++a) {
        std::vector<std::string> f;
        std::stringstream ss(argv[a]);
        for (std::string tok; std::getline(ss, tok, ',');)
            f.push_back(tok);
        if (f.size() < 5) {
            fprintf(stderr, "bad SAT '%s'\n", argv[a]);
            return 2;
        }
        Sat s;
        s.sig = gnss::signal_by_name(f[0]);
        if (!s.sig) {
            fprintf(stderr, "unknown signal %s\n", f[0].c_str());
            return 2;
        }
        s.prn = atoi(f[1].c_str());
        s.dop = atof(f[2].c_str());
        s.cp = atof(f[3].c_str());
        // Complex noise variance is 2 SIGMA^2 per sample, so N0 = 2 SIGMA^2 / FS.
        s.amp = std::sqrt(2.0) * SIGMA * std::sqrt(std::pow(10.0, atof(f[4].c_str()) / 10.0) / FS);
        if (f.size() > 5)
            s.nh_phase = atoi(f[5].c_str());
        if (f.size() > 6)
            s.bit_periods = atoi(f[6].c_str());
        gnss::Channelization chz{FS, 64, 4, dsp::Window::Hamming, true, true};
        s.bank = std::make_unique<gnss::ChannelizedReplicaBank>(*s.sig, chz,
                                                                s.sig->carrier_hz - F_LO,
                                                                std::vector<int>{s.prn});
        if (s.bit_periods > 0) {
            std::mt19937 rng(1000u * (unsigned)s.prn + (unsigned)a);
            s.bits.resize(4096);
            for (auto& b : s.bits)
                b = (rng() & 1) ? 1 : -1;
            const std::string bf = out + ".bits." + f[0] + "." + f[1];
            FILE* fb = fopen(bf.c_str(), "w");
            for (int8_t b : s.bits)
                fputc(b > 0 ? '1' : '0', fb);
            fclose(fb);
        }
        fprintf(stderr, "%s PRN %d: dop %.1f Hz, cp %.3f, amplitude %.3f counts\n", f[0].c_str(),
                s.prn, s.dop, s.cp, s.amp);
        sats.push_back(std::move(s));
    }

    FILE* fp = fopen(out.c_str(), "wb");
    if (!fp) {
        perror(out.c_str());
        return 1;
    }
    std::vector<int8_t> frame(2 * FRAME);
    std::vector<std::complex<float>> acc(FRAME);
    constexpr long BLOCK = 4096;
    for (long fr = 0; fr < n_frames; ++fr) {
        const long long s0 = seq0 + (long long)fr * FRAME;
#pragma omp parallel for schedule(static)
        for (long b = 0; b < FRAME / BLOCK; ++b) {
            std::mt19937_64 rng((uint64_t)(s0 / BLOCK + b) * 0x9E3779B97F4A7C15ull + 1);
            std::normal_distribution<float> gauss(0.0f, (float)SIGMA);
            for (long i = b * BLOCK; i < (b + 1) * BLOCK; ++i)
                acc[(size_t)i] = {gauss(rng), gauss(rng)};
            for (const Sat& s : sats) {
                const auto& bank = *s.bank;
                const long double cps =
                    bank.eff_chip_rate() / FS * (1.0 + s.dop / bank.carrier_hz());
                const long double L = (long double)bank.eff_code_length();
                const long long n0 = s0 + b * BLOCK;
                const long double w =
                    2.0L * (long double)M_PI * (long double)(bank.f_offset() + s.dop) / FS;
                std::complex<double> ph =
                    std::polar(1.0, (double)std::fmod(w * (long double)n0,
                                                      2.0L * (long double)M_PI));
                const std::complex<double> step = std::polar(1.0, (double)w);
                for (long i = 0; i < BLOCK; ++i) {
                    const long double C =
                        (long double)bank.comb_mult() * s.cp + (long double)(n0 + i) * cps;
                    const long long period = (long long)std::floor(C / L);
                    double v = bank.code_chip(0, (double)(C - (long double)period * L));
                    if (s.nh_phase >= 0)
                        v *= bank.overlay_sign(period, s.nh_phase);
                    if (s.bit_periods > 0) {
                        long long k = (period / s.bit_periods) % (long long)s.bits.size();
                        if (k < 0)
                            k += (long long)s.bits.size();
                        v *= s.bits[(size_t)k];
                    }
                    acc[(size_t)(b * BLOCK + i)] += (std::complex<float>)(s.amp * v * ph);
                    ph *= step;
                }
            }
            for (long i = b * BLOCK; i < (b + 1) * BLOCK; ++i) {
                const float re = std::round(acc[(size_t)i].real());
                const float im = std::round(acc[(size_t)i].imag());
                frame[(size_t)(2 * i)] = (int8_t)std::max(-128.0f, std::min(127.0f, re));
                frame[(size_t)(2 * i + 1)] = (int8_t)std::max(-128.0f, std::min(127.0f, im));
            }
        }
        const uint32_t msize = 12, zero = 0;
        const int64_t seq = s0;
        fwrite(&msize, 4, 1, fp);
        fwrite(&seq, 8, 1, fp);
        fwrite(&zero, 4, 1, fp);
        fwrite(frame.data(), 1, frame.size(), fp);
    }
    fclose(fp);
    return 0;
}
