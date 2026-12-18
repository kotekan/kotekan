#define BOOST_TEST_MODULE "test_gnss_rows_subtract"

#include "gnssEplAssemble.hpp"  // for assemble_epl, CtlView, TilesView
#include "gnssGpuChain.hpp"     // for FrameHdr, PrnCtl, frame_bytes, off_*
#include "gnssGpuRows.hpp"      // for GpuRow
#include "gnssRowsSubtract.hpp" // for prompt_vectors, project_off, add_outer_lower

#include <boost/test/included/unit_test.hpp>
#include <cmath>   // for sqrt
#include <complex> // for complex, conj
#include <cstdint> // for int32_t, uint8_t
#include <map>     // for map
#include <random>  // for mt19937, normal_distribution
#include <vector>  // for vector

using namespace gnss_gpu;
using cd = std::complex<double>;

namespace {
constexpr int N_REC = 3, N_PRN = 2, N_CHAN = 2, N_ELEM = 32, N_LIVE = 32, HOPS = 4;
constexpr int N_TILE = 2; // one synth tile row (lanes 32..47) x two live tile columns
constexpr int FG_TOTAL = 5, FG_OFFSET = 2;
constexpr size_t TILE = 512;

GpuRow make_row() {
    GpuRow r;
    r.name = "gnss0_test";
    r.chain = "test";
    r.chain_id = 3;
    r.row = 1;
    r.channels = {40, 41};
    r.max_chan = N_CHAN;
    r.lanes = 16;
    r.fg_offset = FG_OFFSET;
    r.n_prn = N_PRN;
    return r;
}

// A control block tagged for @p r; slot 1 skips record 0, so its scale comes from record 1.
std::vector<uint8_t> make_ctl(const GpuRow& r, int lanes_per_slot) {
    std::vector<uint8_t> ctl(off_corr(N_PRN) + sizeof(double) * MAX_REC * N_PRN * 4 * N_CHAN);
    auto* hdr = (FrameHdr*)ctl.data();
    hdr->n_rec = N_REC;
    hdr->n_prn = N_PRN;
    hdr->n_chan = N_CHAN;
    hdr->lanes_per_slot = lanes_per_slot;
    hdr->_pad1 = r.tag();
    auto* pc = (PrnCtl*)(ctl.data() + off_prnctl());
    int job = 0;
    for (int rec = 0; rec < N_REC; ++rec)
        for (int p = 0; p < N_PRN; ++p) {
            PrnCtl& c = pc[rec * N_PRN + p];
            c.prn = 10 + p;
            c.run = !(rec == 0 && p == 1);
            if (c.run) {
                c.job0 = job * ROWS_PLAIN;
                ++job;
            }
        }
    auto* en = (double*)(ctl.data() + off_corr(N_PRN));
    for (int i = 0; i < N_REC * N_PRN * ROWS_PLAIN * N_CHAN; ++i)
        en[i] = 100.0 + 7.0 * i;
    return ctl;
}
} // namespace

// The vectors are the conjugate of assemble_epl's P rows over the stations, over the square
// root of each record's energy, for every running (record, slot) and channel; the record a
// slot does not run is left out.
BOOST_AUTO_TEST_CASE(prompt_vectors_match_assemble_epl) {
    for (const int lps : {LANES_FULL, LANES_PROMPT}) {
        const GpuRow row = make_row();
        const std::vector<uint8_t> ctl = make_ctl(row, lps);
        std::vector<int32_t> tiles((size_t)N_REC * FG_TOTAL * N_TILE * TILE);
        for (size_t i = 0; i < tiles.size(); ++i)
            tiles[i] = (int32_t)(i % 4093) - 2000;
        // the reference: the epl frame of the same block, its tiles at the row's channels
        const size_t nb = frame_bytes(N_PRN, N_CHAN, ROWS_PLAIN, N_LIVE);
        std::vector<uint8_t> epl(nb, 0);
        const TilesView tv{tiles.data(), (size_t)FG_TOTAL * N_TILE * TILE, FG_OFFSET, N_CHAN,
                           N_TILE};
        const int jobs =
            assemble_epl({ctl.data()}, tv, epl.data(), nb, N_PRN, lps, N_ELEM, N_LIVE, HOPS);
        BOOST_REQUIRE_EQUAL(jobs, N_REC * N_PRN - 1);
        const auto* ec = (const PrnCtl*)(epl.data() + off_prnctl());
        const auto* corr = (const double*)(epl.data() + off_corr(N_PRN));
        const auto* energy =
            (const double*)(epl.data() + off_energy(N_PRN, N_CHAN, ROWS_PLAIN, N_LIVE));

        const std::vector<int> stations = {1, 5, 20, 31};
        const std::vector<int32_t> fids = {6000, 6016};
        std::vector<int32_t> out_fid;
        std::vector<cf> out_u;
        const int got = prompt_vectors(ctl.data(), tiles.data(), row, FG_TOTAL, N_TILE, N_ELEM,
                                       N_LIVE, HOPS, stations, fids, out_fid, out_u);
        BOOST_REQUIRE_EQUAL(got, (N_REC * N_PRN - 1) * N_CHAN);
        BOOST_REQUIRE_EQUAL(out_u.size(), (size_t)got * stations.size());
        // prompt_vectors' order: slot, record, channel
        int v = 0;
        for (int p = 0; p < N_PRN; ++p)
            for (int rec = 0; rec < N_REC; ++rec) {
                const PrnCtl& c = ec[rec * N_PRN + p];
                if (!c.run)
                    continue;
                for (int ch = 0; ch < N_CHAN; ++ch, ++v) {
                    BOOST_CHECK_EQUAL(out_fid[(size_t)v], fids[(size_t)ch]);
                    const size_t prow = (size_t)(c.job0 + ROW_P);
                    const double e_rec = energy[prow * N_CHAN + ch];
                    for (size_t i = 0; i < stations.size(); ++i) {
                        const size_t oi = ((prow * N_CHAN + ch) * N_LIVE + stations[i]) * 2;
                        const cd want = std::conj(cd(corr[oi], corr[oi + 1])) / std::sqrt(e_rec);
                        const cf u = out_u[(size_t)v * stations.size() + i];
                        BOOST_CHECK_SMALL(std::abs(cd(u) - want), 1e-5 * std::abs(want) + 1e-9);
                    }
                }
            }
        // a row planned with one channel of its two places reads channel 0 at the header's
        // stride
        GpuRow one = row;
        one.channels = {40};
        std::vector<int32_t> one_fid;
        std::vector<cf> one_u;
        BOOST_REQUIRE_EQUAL(prompt_vectors(ctl.data(), tiles.data(), one, FG_TOTAL, N_TILE, N_ELEM,
                                           N_LIVE, HOPS, stations, {6000}, one_fid, one_u),
                            N_REC * N_PRN - 1);
        for (int q = 0; q < N_REC * N_PRN - 1; ++q)
            for (size_t i = 0; i < stations.size(); ++i)
                BOOST_CHECK_EQUAL(one_u[(size_t)q * stations.size() + i],
                                  out_u[(size_t)q * N_CHAN * stations.size() + i]);
        // a block tagged for another row is refused
        GpuRow other = row;
        other.chain_id = 4;
        BOOST_CHECK_EQUAL(prompt_vectors(ctl.data(), tiles.data(), other, FG_TOTAL, N_TILE, N_ELEM,
                                         N_LIVE, HOPS, stations, fids, out_fid, out_u),
                          -1);
    }
}

// Projected off a basis and summed as lower-triangle outer products, the vectors give
// P (sum a a^H) P with P = I - Q Q^H, computed directly in double.
BOOST_AUTO_TEST_CASE(projected_outer_products) {
    const int n = 12, k = 3, m = 5;
    std::mt19937 rng(1213);
    std::normal_distribution<double> g(0.0, 1.0);
    // an orthonormal basis
    std::vector<cd> Q((size_t)k * n);
    for (int l = 0; l < k; ++l) {
        cd* q = &Q[(size_t)l * n];
        for (int i = 0; i < n; ++i)
            q[i] = cd(g(rng), g(rng));
        for (int j = 0; j < l; ++j) {
            const cd* p = &Q[(size_t)j * n];
            cd d(0.0, 0.0);
            for (int i = 0; i < n; ++i)
                d += std::conj(p[i]) * q[i];
            for (int i = 0; i < n; ++i)
                q[i] -= d * p[i];
        }
        double e = 0.0;
        for (int i = 0; i < n; ++i)
            e += std::norm(q[i]);
        for (int i = 0; i < n; ++i)
            q[i] /= std::sqrt(e);
    }
    std::vector<cd> A((size_t)m * n);
    for (cd& x : A)
        x = cd(g(rng), g(rng));
    // reference: P a for each, then the lower triangle of the summed outer products
    std::vector<cd> ref((size_t)n * n, cd(0.0, 0.0));
    for (int v = 0; v < m; ++v) {
        std::vector<cd> u(A.begin() + (size_t)v * n, A.begin() + (size_t)(v + 1) * n);
        for (int l = 0; l < k; ++l) {
            const cd* q = &Q[(size_t)l * n];
            cd d(0.0, 0.0);
            for (int i = 0; i < n; ++i)
                d += std::conj(q[i]) * u[(size_t)i];
            for (int i = 0; i < n; ++i)
                u[(size_t)i] -= d * q[i];
        }
        for (int a = 0; a < n; ++a)
            for (int b = 0; b < n; ++b)
                ref[(size_t)a * n + b] += u[(size_t)a] * std::conj(u[(size_t)b]);
    }
    std::vector<float> qr((size_t)k * n), qi((size_t)k * n), ur((size_t)m * n), ui((size_t)m * n);
    for (size_t i = 0; i < Q.size(); ++i) {
        qr[i] = (float)Q[i].real();
        qi[i] = (float)Q[i].imag();
    }
    for (size_t i = 0; i < A.size(); ++i) {
        ur[i] = (float)A[i].real();
        ui[i] = (float)A[i].imag();
    }
    std::vector<float> c;
    project_off(n, k, qr.data(), qi.data(), m, ur.data(), ui.data(), c);
    std::vector<float> re((size_t)n * (n + 1) / 2, 0.0f), im((size_t)n * (n + 1) / 2, 0.0f);
    for (int v = 0; v < m; ++v)
        add_outer_lower(n, &ur[(size_t)v * n], &ui[(size_t)v * n], re.data(), im.data());
    size_t t = 0;
    double worst = 0.0;
    for (int a = 0; a < n; ++a)
        for (int b = 0; b <= a; ++b, ++t)
            worst = std::max(worst, std::abs(cd(re[t], im[t]) - ref[(size_t)a * n + b]));
    BOOST_TEST_MESSAGE("worst |float - double| " << worst);
    BOOST_CHECK_LT(worst, 1e-4);
    // and the projected vectors are orthogonal to the basis
    for (int v = 0; v < m; ++v)
        for (int l = 0; l < k; ++l) {
            cd d(0.0, 0.0);
            for (int i = 0; i < n; ++i)
                d += std::conj(Q[(size_t)l * n + i])
                     * cd(ur[(size_t)v * n + i], ui[(size_t)v * n + i]);
            BOOST_CHECK_SMALL(std::abs(d), 1e-5);
        }
}
