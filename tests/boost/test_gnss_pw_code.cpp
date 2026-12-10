#define BOOST_TEST_MODULE "test_gnss_pw_code"

#include "gnssPwBoard.hpp"
#include "gnssPwCode.hpp"
#include "gnssPwRecord.hpp"

#include <boost/test/included/unit_test.hpp>
#include <random>

using namespace gnss;

// A made-up W: one bit per dump index.
static int w_bit(int prn, int64_t j) {
    uint64_t x = (uint64_t)j * 0x9E3779B97F4A7C15ull + (uint64_t)prn * 0xD1B54A32D192ED03ull;
    x ^= x >> 29;
    x *= 0xBF58476D1CE4E5B9ull;
    return (int)((x >> 40) & 1);
}

BOOST_AUTO_TEST_CASE(w_bits_tile_the_x1_epoch) {
    BOOST_CHECK_EQUAL(pw::W_PER_X1 * pw::W_CHIPS, gps_p::X1_CHIPS);
    BOOST_CHECK_EQUAL(pw::W_PER_WEEK * pw::W_CHIPS, gps_p::WEEK_CHIPS);
}

BOOST_AUTO_TEST_CASE(fill_is_p_times_the_dump_of_each_chip) {
    const gps_p::Tables t;
    const int prn = 5;
    // Across an X1 epoch boundary deep in the week.
    const int64_t k0 = 1234 * gps_p::X1_CHIPS - 1000;
    const int n = 3000;
    pw::WRing ring(1 << 12);
    const int64_t j0 = k0 / pw::W_CHIPS - 2, nj = n / pw::W_CHIPS + 6;
    std::vector<int8_t> wi((size_t)nj), wq((size_t)nj);
    for (int64_t j = 0; j < nj; ++j) {
        wi[(size_t)j] = w_bit(prn, j0 + j) ? -3 : 3;
        wq[(size_t)j] = (int8_t)(1 - 2 * (int)((j0 + j) & 1));
    }
    ring.push(j0, wi.data(), wq.data(), (size_t)nj);
    std::vector<int8_t> oi((size_t)n), oq((size_t)n);
    BOOST_CHECK_EQUAL(pw::fill(t, prn, k0, n, ring, oi.data(), oq.data()), 0);
    for (int c = 0; c < n; ++c) {
        const int64_t k = k0 + c, j = k / pw::W_CHIPS;
        const int p = t.chip(prn, k) ? -1 : 1;
        BOOST_REQUIRE_EQUAL((int)oi[(size_t)c], p * (w_bit(prn, j) ? -3 : 3));
        BOOST_REQUIRE_EQUAL((int)oq[(size_t)c], p * (1 - 2 * (int)(j & 1)));
    }
    // The product with the transmitted Y = P xor W is the same sign on every chip.
    int64_t s = 0;
    for (int c = 0; c < n; ++c) {
        const int64_t k = k0 + c;
        const int y = (t.chip(prn, k) ^ w_bit(prn, k / pw::W_CHIPS)) ? -1 : 1;
        s += y * oi[(size_t)c];
    }
    BOOST_CHECK_EQUAL(s, (int64_t)3 * n);
}

BOOST_AUTO_TEST_CASE(the_axis_projection_recovers_the_bit) {
    const gps_p::Tables t;
    const int prn = 20;
    const int64_t k0 = 77 * gps_p::X1_CHIPS + 22 * 1000;
    const int n = 22 * 400;
    // The W bit lies along an axis at 0.31 cycles; the dump is its 2-bit I and Q.
    const float axis = 0.31f;
    const float c = std::cos(2 * (float)M_PI * axis), s = std::sin(2 * (float)M_PI * axis);
    auto q2 = [](float x) { return (int8_t)(x > 0 ? (x > 2 ? 3 : 1) : (x < -2 ? -3 : -1)); };
    pw::WRing ring(1 << 10);
    const int64_t j0 = k0 / pw::W_CHIPS;
    std::vector<int8_t> wi(400), wq(400);
    for (int j = 0; j < 400; ++j) {
        const float b = w_bit(prn, j0 + j) ? -3.0f : 3.0f;
        wi[(size_t)j] = q2(b * c);
        wq[(size_t)j] = q2(b * s);
    }
    ring.push(j0, wi.data(), wq.data(), 400);
    std::vector<int8_t> out((size_t)n);
    for (float a : {axis, axis + 0.5f}) {
        BOOST_CHECK_EQUAL(pw::fill_axis(t, prn, k0, n, ring, a, out.data()), 0);
        int64_t sum = 0, mag = 0;
        for (int x = 0; x < n; ++x) {
            const int64_t k = k0 + x;
            const int y = (t.chip(prn, k) ^ w_bit(prn, k / pw::W_CHIPS)) ? -1 : 1;
            sum += y * out[(size_t)x];
            mag += std::abs((int)out[(size_t)x]);
        }
        // Every chip agrees with Y, with one sign for the whole span.
        BOOST_CHECK_EQUAL(std::abs(sum), mag);
        BOOST_CHECK(mag >= 5 * (int64_t)n);
        BOOST_CHECK((sum > 0) == (a == axis));
    }
    // Across the axis the dumps give next to nothing.
    pw::fill_axis(t, prn, k0, n, ring, axis + 0.25f, out.data());
    int64_t mag = 0;
    for (int x = 0; x < n; ++x)
        mag += std::abs((int)out[(size_t)x]);
    BOOST_CHECK(mag <= 2 * (int64_t)n);
}

BOOST_AUTO_TEST_CASE(missing_dumps_leave_their_chips_out) {
    const gps_p::Tables t;
    pw::WRing ring(1 << 10);
    const int64_t j0 = 5000;
    std::vector<int8_t> one(10, 1);
    ring.push(j0, one.data(), one.data(), 10);
    std::vector<int8_t> oi(22 * 14), oq(22 * 14);
    // Two dumps before the ring's ten and two after.
    const int miss = pw::fill(t, 9, (j0 - 2) * pw::W_CHIPS, 22 * 14, ring, oi.data(), oq.data());
    BOOST_CHECK_EQUAL(miss, 22 * 4);
    BOOST_CHECK_EQUAL((int)oi[0], 0);
    BOOST_CHECK(oi[22 * 2] != 0);
    BOOST_CHECK_EQUAL((int)oi[22 * 12], 0);
    // An overwritten slot is not returned for the old index.
    ring.push(j0 + 1024, one.data(), one.data(), 10);
    int8_t a, b;
    BOOST_CHECK(!ring.get(j0, a, b));
    BOOST_CHECK(ring.get(j0 + 1024, a, b));
    BOOST_CHECK_EQUAL(ring.newest(), j0 + 1033);
}

BOOST_AUTO_TEST_CASE(the_epoch_comes_from_coarse_time) {
    // Epoch 250 000 of the week, phase 1 000 000.25 chips; the time is off by up to 0.6 s.
    const int64_t e = 250000;
    const double c = 1000000.25;
    const double t = ((double)e * (double)gps_p::X1_CHIPS + c) / gps_p::CHIP_RATE_HZ;
    for (double err : {-0.6, -0.07, 0.0, 0.001, 0.6})
        BOOST_CHECK_EQUAL(pw::x1_epoch_chip(t + err, c), e * gps_p::X1_CHIPS);
    // Just before the week start the code is in the last epoch, 1.49 s into it; just after, in
    // the first.
    BOOST_CHECK_EQUAL(pw::x1_epoch_chip(-0.01, 1.49 * 10.23e6), 403199 * gps_p::X1_CHIPS);
    BOOST_CHECK_EQUAL(pw::x1_epoch_chip(0.11, 0.1 * 10.23e6), 0);
}

BOOST_AUTO_TEST_CASE(a_wbit_record_reaches_the_board) {
    // One record of 6975 dumps for PRN 20, as the sender packs it.
    const uint32_t n = 6975;
    const int64_t j0 = 4321 * pw::W_PER_X1 + 6975 * 3;
    std::vector<uint8_t> rec(pw::WBIT_HEAD + n);
    auto put = [&](size_t at, const void* v, size_t len) { std::memcpy(rec.data() + at, v, len); };
    const uint32_t magic = pw::WBIT_MAGIC, seq = 77;
    const uint16_t ver = 1, flags = 0, prn = 20, week = 2448, nch = 22;
    const float scale = 1.5f, off = -5.0f, axis = 0.02f;
    const double t_out = 1480890000.25;
    put(0, &magic, 4);
    put(4, &ver, 2);
    put(6, &flags, 2);
    put(8, &seq, 4);
    rec[12] = 'G';
    rec[13] = 3;
    put(14, &prn, 2);
    put(16, &week, 2);
    put(18, &nch, 2);
    put(20, &j0, 8);
    put(28, &n, 4);
    put(32, &scale, 4);
    put(36, &off, 4);
    put(40, &axis, 4);
    put(44, &t_out, 8);
    for (uint32_t k = 0; k < n; ++k)
        rec[pw::WBIT_HEAD + k] = (uint8_t)((k % 4) | (((k / 4) % 4) << 2));
    pw::WbitHead h;
    BOOST_CHECK_EQUAL(pw::parse_wbit(rec.data(), rec.size(), h), "");
    BOOST_CHECK_EQUAL(h.prn, 20);
    BOOST_CHECK_EQUAL(h.j0, j0);
    BOOST_CHECK_EQUAL(h.n_samp, n);
    BOOST_CHECK_EQUAL(h.t_out, t_out);
    BOOST_CHECK_EQUAL(pw::parse_wbit(rec.data(), rec.size() - 1, h).substr(0, 6), "length");
    std::vector<int8_t> di, dq;
    pw::wbit_dumps(rec.data(), h, di, dq);
    BOOST_CHECK_EQUAL((int)di[0], -3);
    BOOST_CHECK_EQUAL((int)di[3], 3);
    BOOST_CHECK_EQUAL((int)dq[4], -1);
    pw::Board& b = pw::Board::instance();
    b.push(h.prn, h.j0, di.data(), dq.data(), di.size(), h.axis_cycles);
    std::vector<int8_t> lv(10);
    // Two dumps before the record, then its first eight, along an axis near I.
    BOOST_CHECK_EQUAL(b.levels(20, j0 - 2, 10, lv.data()), 8);
    BOOST_CHECK_EQUAL((int)lv[0], 0);
    BOOST_CHECK_EQUAL((int)lv[2], (int)pw::on_axis(di[0], dq[0], std::cos(2 * (float)M_PI * axis),
                                                   std::sin(2 * (float)M_PI * axis)));
    BOOST_CHECK_EQUAL(b.levels(21, j0, 10, lv.data()), 0);
}

BOOST_AUTO_TEST_CASE(probe_levels_are_balanced_and_unrelated) {
    const int n = 200000;
    std::vector<int8_t> a(n), b(n), c(n);
    pw::probe_levels(5, 1000000, n, a.data());
    pw::probe_levels(5, 1000000, n, b.data());
    pw::probe_levels(6, 1000000, n, c.data());
    long sa = 0, sab = 0, sac = 0, lag = 0;
    for (int k = 0; k < n; ++k) {
        BOOST_REQUIRE(a[k] == 4 || a[k] == -4);
        sa += a[k];
        sab += a[k] * b[k];
        sac += a[k] * c[k];
        if (k)
            lag += a[k] * a[k - 1];
    }
    BOOST_CHECK_EQUAL(sab, 16L * n); // deterministic
    BOOST_CHECK(std::abs(sa) < 4L * 4 * 450);
    BOOST_CHECK(std::abs(sac) < 16L * 4 * 450);
    BOOST_CHECK(std::abs(lag) < 16L * 4 * 450);
}
