#define BOOST_TEST_MODULE "test_gnss_mirror_pack"

#include "gnssEplAssemble.hpp"  // for EplShape
#include "gnssGpuChain.hpp"     // for FrameHdr, PrnCtl, off_corr, ctl_bytes, frame_bytes
#include "gnssMirrorPack.hpp"   // for plan_frame, write_ctl, pack_at, pack_value
#include "gnssMirrorRecord.hpp" // for mirr_quantize

#include <boost/test/included/unit_test.hpp>
#include <cmath>   // for cos, sin, sqrt, abs
#include <complex> // for complex, conj, norm
#include <cstdint> // for int64_t, uint8_t, int32_t
#include <random>  // for mt19937, normal_distribution
#include <vector>  // for vector

using cf = std::complex<float>;
using cd = std::complex<double>;
using namespace gnss::mirror;

namespace {

constexpr int64_t FRAME0_UNIX_NS = 1796334003000003890LL;
constexpr int N_REC = 4, HPR = 512, N_CHAN = 3, N_EL = 32, LANES = 64;
constexpr int N_HOPS = N_REC * HPR;

cd unpack(uint8_t b) {
    return {(double)((b >> 4) - 8), (double)((b & 15) - 8)};
}

// The model of satellite prn, rot = cyc + hz dt from hop h0's time.
Model model(const Grid& g, int prn, int64_t h0, double cyc, double hz) {
    Model m;
    m.prn = (uint16_t)prn;
    const int64_t t = g.gpst_of_hop(h0);
    m.gpst_s = t / 2'000'000'000 * 2;
    const int64_t rem = t - m.gpst_s * 1'000'000'000;
    m.sample0 = rem / HOP_NS;
    m.offset_ns = (int32_t)(rem % HOP_NS);
    m.cycles_frac = cyc;
    m.hz = hz;
    return m;
}

} // namespace

// The byte: the conjugated rotated template, real in the high nibble, offset 8, clamped.
BOOST_AUTO_TEST_CASE(pack_byte) {
    BOOST_CHECK_EQUAL(pack_value(MISSING, 0.3, 1.0f), 0x88);
    // code 0b1110: I = +1, Q = +3 (bits 2-3 = 3); at 0 cycles, scale 2: T = 2 + 6i -> conj 2 - 6i
    BOOST_CHECK_EQUAL(pack_value(0b1110, 0.0, 2.0f), ((2 + 8) << 4) | ((-6 + 8) & 15));
    // a quarter turn: T = i (1 + 3i) = -3 + i -> conj -3 - i, scale 1
    BOOST_CHECK_EQUAL(pack_value(0b1110, 0.25, 1.0f), ((-3 + 8) << 4) | ((-1 + 8) & 15));
    // whole cycles do not count; a large scale clamps to 7
    BOOST_CHECK_EQUAL(pack_value(0b1110, 1234.0, 2.0f), pack_value(0b1110, 0.0, 2.0f));
    BOOST_CHECK_EQUAL(pack_value(0b1111, 0.0, 5.0f), ((7 + 8) << 4) | ((-7 + 8) & 15));
}

// The plan: a record without mirror samples does not run, the scale comes from the first
// running record, and only PRNs 1..32 take slots.
BOOST_AUTO_TEST_CASE(plan) {
    const Grid g = Grid::from_unix(FRAME0_UNIX_NS, 18, 14820);
    const int64_t h0 = 10'000'000;
    std::vector<uint8_t> codes((size_t)N_CHAN * N_HOPS, 0b0101); // I = Q = -1: |m|^2 = 2
    for (int c = 0; c < N_CHAN; ++c)
        for (int k = 0; k < HPR; ++k)
            codes[(size_t)c * N_HOPS + k] = MISSING; // record 0 missing
    for (int k = 2 * HPR; k < 3 * HPR; ++k)
        codes[(size_t)1 * N_HOPS + k] = 0b1111; // record 2, channel 1: |m|^2 = 18
    const auto p = plan_frame(codes.data(), N_CHAN, N_REC, HPR,
                              {model(g, 7, h0, 0.25, 1000.0), model(g, 40, h0, 0, 0)}, g, h0, 0.9);
    BOOST_CHECK_EQUAL(p.run[0 * MIRROR_N_PRN + 6], 0);
    BOOST_CHECK_EQUAL(p.run[1 * MIRROR_N_PRN + 6], 1);
    BOOST_CHECK_EQUAL(p.run[1 * MIRROR_N_PRN + 5], 0);
    BOOST_CHECK_EQUAL(p.prn[6], 7);
    BOOST_CHECK_CLOSE(p.energy[1 * N_CHAN + 0], 2.0 * HPR, 1e-12);
    BOOST_CHECK_CLOSE(p.energy[2 * N_CHAN + 1], 18.0 * HPR, 1e-12);
    BOOST_CHECK_CLOSE(p.scale[1], 7.0 / (3.0 * std::sqrt(2.0)), 1e-5); // record 1's
    BOOST_CHECK_CLOSE(p.rot[3 * 6], 0.25, 1e-9);
    BOOST_CHECK_CLOSE(p.rot[3 * 6 + 1], 1000.0 * 5.12e-6, 1e-9);
}

// End to end on the CPU: a satellite's channel signal s seen by every element through its own
// response, the mirror the sender would make of it (s turned back by the rotation, at 2 bits),
// the bytes the kernel packs, the correlator's mixed tiles against the elements' 4+4-bit
// voltages in CHORD's sign, and assemble_epl. The P row is the satellite's element response,
// and a rotation 20 kHz off (52 cycles a record) keeps little power.
BOOST_AUTO_TEST_CASE(through_assemble_epl) {
    const Grid g = Grid::from_unix(FRAME0_UNIX_NS, 18, 14820);
    const int64_t h0 = 20'000'000;
    const double hz = 2345.6, cyc0 = 0.4;
    std::mt19937 rng(7);
    std::normal_distribution<double> n01(0.0, 1.0);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    std::vector<cd> resp((size_t)N_CHAN * N_EL);
    for (auto& a : resp)
        a = std::polar(1.0, 6.283185307179586 * u01(rng));
    std::vector<uint8_t> codes((size_t)N_CHAN * N_HOPS);
    std::vector<cd> x((size_t)N_CHAN * N_EL * N_HOPS);
    for (int c = 0; c < N_CHAN; ++c) {
        std::vector<cf> mirr(N_HOPS);
        for (int k = 0; k < N_HOPS; ++k) {
            const cd s(n01(rng), n01(rng));
            const double rot = cyc0 + hz * (double)k * 5.12e-6;
            mirr[k] = cf(s * std::polar(1.0, -6.283185307179586 * rot));
            for (int e = 0; e < N_EL; ++e)
                x[((size_t)c * N_EL + e) * N_HOPS + k] =
                    0.5 * resp[(size_t)c * N_EL + e] * s + cd(n01(rng), n01(rng));
        }
        std::vector<uint8_t> b((N_HOPS + 1) / 2);
        gnss::mirr_quantize(mirr.data(), N_HOPS, b.data());
        for (int k = 0; k < N_HOPS; ++k)
            codes[(size_t)c * N_HOPS + k] = (uint8_t)((b[k / 2] >> (4 * (k % 2))) & 15);
    }

    double power[2] = {0.0, 0.0};
    for (int w = 0; w < 2; ++w) {
        const double dhz = w ? 20000.0 : 0.0;
        const auto p = plan_frame(codes.data(), N_CHAN, N_REC, HPR,
                                  {model(g, 7, h0, cyc0, hz + dhz)}, g, h0, 1.0);
        std::vector<uint8_t> ctl(gnss_gpu::ctl_bytes(MIRROR_N_PRN, N_CHAN));
        write_ctl(p, h0, 16384, 1.0e9, 0, ctl.data());

        // the row's mixed tiles: [rec][chan][tile][16][16][2], tile = (lane/16) x 2 + e/16
        const int n_tile = (LANES / 16) * (N_EL / 16);
        std::vector<int32_t> tiles((size_t)N_REC * N_CHAN * n_tile * 512, 0);
        for (int r = 0; r < N_REC; ++r)
            for (int c = 0; c < N_CHAN; ++c)
                for (int lane : {2 * 6, 2 * 6 + 1})
                    for (int e = 0; e < N_EL; ++e) {
                        cd v(0, 0);
                        for (int k = r * HPR; k < (r + 1) * HPR; ++k) {
                            const cd xe = x[((size_t)c * N_EL + e) * N_HOPS + k];
                            // the F-engine's conjugated voltage at 4+4 bits
                            const cd d(std::max(-7.0, std::min(7.0, std::round(2 * xe.real()))),
                                       std::max(-7.0, std::min(7.0, std::round(-2 * xe.imag()))));
                            v += unpack(pack_at(p, codes.data(), k, c, lane)) * std::conj(d);
                        }
                        int32_t* t =
                            &tiles[(((size_t)r * N_CHAN + c) * n_tile + (lane / 16) * 2 + e / 16)
                                       * 512
                                   + 32 * (lane % 16) + 2 * (e % 16)];
                        t[0] = (int32_t)std::lround(v.real());
                        t[1] = (int32_t)std::lround(v.imag());
                    }

        gnss_gpu::EplShape shape{N_EL, LANES, N_EL, N_CHAN, MIRROR_N_PRN, gnss_gpu::LANES_PROMPT,
                                 HPR,  N_REC};
        shape.check("test", tiles.size() * sizeof(int32_t));
        std::vector<uint8_t> out(
            gnss_gpu::frame_bytes(MIRROR_N_PRN, N_CHAN, gnss_gpu::ROWS_PLAIN, N_EL));
        BOOST_REQUIRE_EQUAL(
            shape.assemble("test", ctl.data(), tiles.data(), out.data(), out.size()), N_REC);
        const auto* oc = (const gnss_gpu::PrnCtl*)(out.data() + gnss_gpu::off_prnctl());
        const auto* corr = (const double*)(out.data() + gnss_gpu::off_corr(MIRROR_N_PRN));
        for (int r = 0; r < N_REC; ++r) {
            const gnss_gpu::PrnCtl& pc = oc[(size_t)r * MIRROR_N_PRN + 6];
            BOOST_REQUIRE(pc.run);
            BOOST_CHECK_EQUAL(pc.prn, 7);
            for (int c = 0; c < N_CHAN; ++c) {
                // |<corr, resp>|^2 / (|corr|^2 |resp|^2)
                const double* row =
                    corr + ((size_t)(pc.job0 + gnss_gpu::ROW_P) * N_CHAN + c) * N_EL * 2;
                cd dot(0, 0);
                double nn = 0;
                for (int e = 0; e < N_EL; ++e) {
                    const cd v(row[2 * e], row[2 * e + 1]);
                    dot += v * std::conj(resp[(size_t)c * N_EL + e]);
                    nn += std::norm(v);
                }
                power[w] += nn;
                if (w == 0)
                    BOOST_CHECK_GT(std::norm(dot) / (nn * N_EL), 0.95);
            }
        }
    }
    // A single record of a bright satellite still leaves some of it in a wrong template (its
    // |s|^2 fluctuation), at random phase from record to record; the matched template has
    // ~80x the power.
    BOOST_CHECK_GT(power[0] / power[1], 20.0);
}
