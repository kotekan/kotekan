#define BOOST_TEST_MODULE "test_gnss_pw_code"

#include "gnssPwCode.hpp"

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
