#define BOOST_TEST_MODULE "test_gnss_mirror_feed"

#include "gnssMirrorFeed.hpp"   // for parse_mirr, parse_mphs, Grid, frame_rot, Store
#include "gnssMirrorRecord.hpp" // for mirr_record, mirr_stamp

#include <boost/test/included/unit_test.hpp>
#include <cmath>   // for fabs, floor
#include <complex> // for complex
#include <cstdint> // for int64_t, uint8_t
#include <cstring> // for memcpy
#include <string>  // for string
#include <vector>  // for vector

using cf = std::complex<float>;
using namespace gnss::mirror;

namespace {

// The 12-03 21:40:03Z F-engine start (an odd GPS second) and the 12-04 receiver clock.
constexpr int64_t FRAME0_UNIX_NS = 1796334003000003890LL;
constexpr int LEAP_S = 18;
constexpr int64_t TAU_NS = 14820;

template<typename T>
void wr(std::vector<uint8_t>& b, size_t off, T v) {
    std::memcpy(b.data() + off, &v, sizeof(T));
}

// A record of n_chan x n_samp samples whose code at (c, k) is (c + 3 k) % 16.
std::vector<uint8_t> record(int64_t gpst_ns, uint16_t first_fid, uint16_t n_chan, uint32_t n_samp) {
    std::vector<cf> zero((size_t)n_chan * n_samp);
    auto r = gnss::mirr_record(gpst_ns, HOP_NS, first_fid, n_chan, n_samp, zero.data());
    const size_t cb = ((size_t)n_samp + 1) / 2, at = MIRR_HEAD + 4 * (size_t)n_chan;
    for (size_t c = 0; c < n_chan; ++c)
        for (size_t k = 0; k < n_samp; ++k) {
            uint8_t& b = r[at + c * cb + k / 2];
            const uint8_t code = (uint8_t)((c + 3 * k) % 16);
            b = (uint8_t)(k % 2 ? (b & 0x0F) | code << 4 : (b & 0xF0) | code);
        }
    return r;
}

} // namespace

// GnssMirrorSend's records parse back to what went in.
BOOST_AUTO_TEST_CASE(mirr_round_trip) {
    const Grid g = Grid::from_unix(FRAME0_UNIX_NS, LEAP_S, TAU_NS);
    const int64_t t = g.gpst_of_hop(123456789);
    auto r = record(t, 6180, 211, 3125);
    gnss::mirr_stamp(r, 42, 1796428119.5);
    MirrHead h;
    BOOST_REQUIRE_EQUAL(parse_mirr(r.data(), r.size(), h), "");
    BOOST_CHECK_EQUAL(h.total(), r.size());
    BOOST_CHECK_EQUAL(r.size(), 330689u);
    BOOST_CHECK_EQUAL(h.seq, 42u);
    BOOST_CHECK_EQUAL(h.t_out, 1796428119.5);
    BOOST_CHECK_EQUAL(h.gpst_ns(), t);
    BOOST_CHECK_EQUAL(h.first_fid, 6180);
    BOOST_CHECK_EQUAL(h.n_chan, 211);
    BOOST_CHECK_EQUAL(h.n_samp, 3125u);
    BOOST_CHECK_EQUAL(h.offset_ns, 790);
    BOOST_CHECK_EQUAL(mirr_code(r.data(), h, 5, 7), (5 + 21) % 16);
    BOOST_CHECK_EQUAL(mirr_code(r.data(), h, 210, 3124), (210 + 3 * 3124) % 16);

    std::string why;
    BOOST_CHECK_EQUAL(parse_mirr(r.data(), r.size() - 1, h), "short record");
    auto bad = r;
    wr<uint32_t>(bad, 4, 0x12345678u);
    BOOST_CHECK_EQUAL(parse_mirr(bad.data(), bad.size(), h), "magic");
    bad = r;
    wr<uint16_t>(bad, 8, 2);
    BOOST_CHECK_EQUAL(parse_mirr(bad.data(), bad.size(), h), "version 2");
    bad = r;
    wr<uint32_t>(bad, 40, 3124u);
    BOOST_CHECK(parse_mirr(bad.data(), bad.size(), h).rfind("length", 0) == 0);
    bad = r;
    wr<int64_t>(bad, 16, h.gpst_s + 1);
    BOOST_CHECK_EQUAL(parse_mirr(bad.data(), bad.size(), h), "odd gpst_s");
    bad = r;
    wr<int32_t>(bad, 32, 5120);
    BOOST_CHECK_EQUAL(parse_mirr(bad.data(), bad.size(), h), "offset");
}

// The MPHS offsets of mirror_phase.py (struct "<IIHHIBBHIqqiqddddff", 92 bytes).
BOOST_AUTO_TEST_CASE(mphs_layout) {
    std::vector<uint8_t> b(MPHS_BYTES, 0);
    wr<uint32_t>(b, 0, 88);
    wr<uint32_t>(b, 4, MPHS_MAGIC);
    wr<uint16_t>(b, 8, 1);
    wr<uint32_t>(b, 12, 7);
    b[16] = 'G';
    b[17] = 1;
    wr<uint16_t>(b, 18, 17);
    wr<uint32_t>(b, 20, 3);
    wr<int64_t>(b, 24, 1480369220);
    wr<int64_t>(b, 32, 9999);
    wr<int32_t>(b, 40, 790);
    wr<int64_t>(b, 44, -1234567);
    wr<double>(b, 52, 0.25);
    wr<double>(b, 60, -4321.5);
    wr<double>(b, 68, 0.75);
    wr<double>(b, 76, 1796428119.5);
    wr<float>(b, 84, 0.01f);
    wr<float>(b, 88, 2.0f);
    BOOST_CHECK_EQUAL(std::string((const char*)b.data() + 4, 4), "MPHS");
    Model m;
    BOOST_REQUIRE_EQUAL(parse_mphs(b.data(), b.size(), m), "");
    BOOST_CHECK_EQUAL(m.seq, 7u);
    BOOST_CHECK_EQUAL(m.sys, 'G');
    BOOST_CHECK_EQUAL(m.sig, 1);
    BOOST_CHECK_EQUAL(m.prn, 17);
    BOOST_CHECK_EQUAL(m.arc_id, 3u);
    BOOST_CHECK_EQUAL(m.t_ns(), 1480369220LL * 1'000'000'000 + 9999LL * 5120 + 790);
    BOOST_CHECK_EQUAL(m.cycles_int, -1234567);
    BOOST_CHECK_EQUAL(m.cycles_frac, 0.25);
    BOOST_CHECK_EQUAL(m.hz, -4321.5);
    BOOST_CHECK_EQUAL(m.hz_per_s, 0.75);
    BOOST_CHECK_EQUAL(m.t_out, 1796428119.5);
    BOOST_CHECK_EQUAL(m.fit_rms_cycles, 0.01f);
    BOOST_CHECK_EQUAL(m.fit_span_s, 2.0f);
    wr<uint32_t>(b, 0, 96);
    BOOST_CHECK_EQUAL(parse_mphs(b.data(), b.size(), m), "length 96");
}

// The grid past the even GPS seconds: 790 ns on the 12-03 (odd-second) start with tau 14.82
// us, 3350 ns on an even-second start; hops and GPS times map both ways.
BOOST_AUTO_TEST_CASE(grid) {
    const Grid g = Grid::from_unix(FRAME0_UNIX_NS, LEAP_S, TAU_NS);
    BOOST_CHECK_EQUAL(g.frame0_gpst_ns, 1480369221LL * 1'000'000'000 + 3890);
    BOOST_CHECK_EQUAL(g.offset_ns(), 790);
    BOOST_CHECK_EQUAL(Grid::from_unix(FRAME0_UNIX_NS + 1'000'000'000, LEAP_S, TAU_NS).offset_ns(),
                      3350);
    for (int64_t hop : {0LL, 1LL, 195312LL, 390625LL, 987654321LL}) {
        int64_t resid = 99;
        BOOST_CHECK_EQUAL(g.hop_of(g.gpst_of_hop(hop), &resid), hop);
        BOOST_CHECK_EQUAL(resid, 0);
        BOOST_CHECK_EQUAL(g.hop_of(g.gpst_of_hop(hop) + 2559, &resid), hop);
        BOOST_CHECK_EQUAL(resid, 2559);
        BOOST_CHECK_EQUAL(g.hop_of(g.gpst_of_hop(hop) - 2560, &resid), hop);
        BOOST_CHECK_EQUAL(resid, -2560);
        BOOST_CHECK_EQUAL(g.hop_of(g.gpst_of_hop(hop) + 2560, &resid), hop + 1);
        BOOST_CHECK_EQUAL(resid, -2560);
    }
    // a sender on this grid writes offset_ns 790 on every record
    MirrHead h;
    auto r = record(g.gpst_of_hop(5'000'001), 6180, 2, 4);
    BOOST_REQUIRE_EQUAL(parse_mirr(r.data(), r.size(), h), "");
    BOOST_CHECK_EQUAL(h.offset_ns, 790);
}

// frame_rot's quadratic is the model's rotation, rot(t) = cycles_frac + hz dt + hz_per_s dt^2 /
// 2 (GnssMirrorCheck's rule), at hops across a frame, less whole cycles.
BOOST_AUTO_TEST_CASE(frame_rotation) {
    const Grid g = Grid::from_unix(FRAME0_UNIX_NS, LEAP_S, TAU_NS);
    Model m;
    m.gpst_s = 1480400000;
    m.sample0 = 12345;
    m.offset_ns = 790;
    m.cycles_frac = 0.375;
    m.hz = 8123.456;
    m.hz_per_s = -1.75;
    const int64_t hop0 = g.hop_of(m.t_ns()) + 30000; // ~0.15 s past the model
    const FrameRot f = frame_rot(m, g, hop0);
    BOOST_CHECK(f.a >= 0.0 && f.a < 1.0);
    for (int k : {0, 1, 4000, 8191}) {
        const double dt = (double)(g.gpst_of_hop(hop0 + k) - m.t_ns()) * 1e-9;
        double want = m.cycles_frac + m.hz * dt + 0.5 * m.hz_per_s * dt * dt;
        double got = f.a + f.b * k + f.c * (double)k * k;
        want -= std::floor(want);
        got -= std::floor(got);
        double d = std::fabs(want - got);
        BOOST_CHECK_SMALL(std::min(d, 1.0 - d), 1e-7);
        BOOST_CHECK_SMALL(std::fabs(m.rot_frac(g.gpst_of_hop(hop0 + k)) - want), 1e-12);
    }
}

// The store keeps its channels by hop: records join across a frame, a gap and an overwritten
// hop read MISSING, a channel the record lacks reads MISSING, and an off-grid record is
// refused.
BOOST_AUTO_TEST_CASE(store) {
    const Grid g = Grid::from_unix(FRAME0_UNIX_NS, LEAP_S, TAU_NS);
    const int64_t h0 = 2'000'000;
    Store s({6181, 6183, 6500}, 14); // 16384 hops
    MirrHead h;
    std::string why;
    auto r1 = record(g.gpst_of_hop(h0), 6180, 5, 3125);
    auto r2 = record(g.gpst_of_hop(h0 + 3125), 6180, 5, 3125);
    BOOST_REQUIRE_EQUAL(parse_mirr(r1.data(), r1.size(), h), "");
    BOOST_CHECK_EQUAL(s.insert(r1.data(), h, g, 100, &why), 3 * 3125);
    BOOST_REQUIRE_EQUAL(parse_mirr(r2.data(), r2.size(), h), "");
    BOOST_CHECK_EQUAL(s.insert(r2.data(), h, g, 100, &why), 3 * 3125);
    BOOST_CHECK_EQUAL(s.newest_hop(), h0 + 6249);

    std::vector<uint8_t> out(3 * 4000);
    BOOST_CHECK_EQUAL(s.fill(s.fids(), h0 + 3000, 4000, out.data()),
                      3250);                               // 3000..6249 of 3000..6999
    BOOST_CHECK_EQUAL(out[0], (1 + 3 * 3000) % 16);        // fid 6181 = column 1
    BOOST_CHECK_EQUAL(out[200], (1 + 3 * 75) % 16);        // r2's sample 75
    BOOST_CHECK_EQUAL(out[4000 + 200], (3 + 3 * 75) % 16); // fid 6183
    BOOST_CHECK_EQUAL(out[2 * 4000 + 200], MISSING);       // fid 6500: not in the record
    BOOST_CHECK_EQUAL(out[3249], (1 + 3 * 3124) % 16);
    BOOST_CHECK_EQUAL(out[3250], MISSING); // past the newest record

    // 16384 hops later the first record's hops are overwritten: they read MISSING
    auto r3 = record(g.gpst_of_hop(h0 + 16384), 6180, 5, 3125);
    BOOST_REQUIRE_EQUAL(parse_mirr(r3.data(), r3.size(), h), "");
    BOOST_CHECK_EQUAL(s.insert(r3.data(), h, g, 100, &why), 3 * 3125);
    BOOST_CHECK_EQUAL(s.fill(s.fids(), h0, 3125, out.data()), 0);
    BOOST_CHECK_EQUAL(s.fill(s.fids(), h0 + 16384, 3125, out.data()), 3125);

    // a record 300 ns off our grid (a new F-engine start, a wrong tau) is refused
    auto r4 = record(g.gpst_of_hop(h0 + 20000) + 300, 6180, 5, 3125);
    BOOST_REQUIRE_EQUAL(parse_mirr(r4.data(), r4.size(), h), "");
    int64_t resid = 0;
    BOOST_CHECK_EQUAL(s.insert(r4.data(), h, g, 100, &why, &resid), -1);
    BOOST_CHECK_EQUAL(resid, 300);
    BOOST_CHECK_EQUAL(why, "off grid by 300 ns");
    // and one older than the ring
    BOOST_REQUIRE_EQUAL(parse_mirr(r1.data(), r1.size(), h), "");
    BOOST_CHECK_EQUAL(s.insert(r1.data(), h, g, 100, &why), -1);
    BOOST_CHECK_EQUAL(why, "older than the ring");
    // a record reaching into the ring places only its hops inside it (newest h0 + 19508, so
    // the window starts at h0 + 3125) and leaves the newer hops in the slots it shares
    auto r5 = record(g.gpst_of_hop(h0 + 3000), 6180, 5, 3125);
    BOOST_REQUIRE_EQUAL(parse_mirr(r5.data(), r5.size(), h), "");
    BOOST_CHECK_EQUAL(s.insert(r5.data(), h, g, 100, &why), 3 * 3000);
    BOOST_CHECK_EQUAL(s.fill(s.fids(), h0 + 19508, 1, out.data()), 1);
    BOOST_CHECK_EQUAL(out[0], (1 + 3 * 3124) % 16);
    BOOST_CHECK_EQUAL(s.fill(s.fids(), h0 + 3125, 3000, out.data()), 3000);
}

// The board serves a GPU half its own channels in its own order, and the satellites' models
// near a frame; a heartbeat is not a model.
BOOST_AUTO_TEST_CASE(board) {
    const Grid g = Grid::from_unix(FRAME0_UNIX_NS, LEAP_S, TAU_NS);
    Board b;
    std::vector<uint8_t> out(2 * 10);
    BOOST_CHECK_EQUAL(b.fill({6183, 6181}, 0, 10, out.data()), 0); // not configured
    b.configure(g, {6181, 6183, 6185}, 14);
    const int64_t h0 = 3'000'000;
    auto r = record(g.gpst_of_hop(h0), 6180, 5, 3125);
    MirrHead h;
    BOOST_REQUIRE_EQUAL(parse_mirr(r.data(), r.size(), h), "");
    std::string why;
    int64_t resid = 1;
    BOOST_CHECK_EQUAL(b.insert(r.data(), h, 100, &why, &resid), 3 * 3125);
    BOOST_CHECK_EQUAL(resid, 0);
    BOOST_CHECK_EQUAL(b.newest_hop(), h0 + 3124);
    BOOST_CHECK_EQUAL(b.fill({6183, 6181}, h0 + 5, 10, out.data()), 10);
    BOOST_CHECK_EQUAL(out[0], (3 + 3 * 5) % 16);
    BOOST_CHECK_EQUAL(out[10], (1 + 3 * 5) % 16);
    BOOST_CHECK_EQUAL(b.fill({6185, 6190}, h0, 10, out.data()), 10);
    BOOST_CHECK_EQUAL(out[0], MISSING);  // 6185 is past the record's 6180..6184
    BOOST_CHECK_EQUAL(out[10], MISSING); // 6190 is not kept

    Model m;
    m.prn = 17;
    m.gpst_s = g.gpst_of_hop(h0) / 2'000'000'000 * 2;
    m.offset_ns = 790;
    b.set_model(m);
    Model hb;
    b.set_model(hb); // prn 0
    BOOST_CHECK_EQUAL(b.models_at(m.t_ns() + 1'500'000'000, 2.0).size(), 1u);
    BOOST_CHECK_EQUAL(b.models_at(m.t_ns() + 2'500'000'000, 2.0).size(), 0u);
}
