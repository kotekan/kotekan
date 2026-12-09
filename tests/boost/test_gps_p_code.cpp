#define BOOST_TEST_MODULE "test_gps_p_code"

#include "gpsPCode.hpp"

#include <boost/test/included/unit_test.hpp>
#include <cmath>

// IS-GPS-200 Table 3-I: the first 12 chips of P, octal, PRN 1..37.
static int first12(int prn) {
    static const int head[9] = {04444, 04000, 04222, 04333, 04377, 04355, 04344, 04340, 04342};
    return prn <= 9 ? head[prn - 1] : 04343;
}

BOOST_AUTO_TEST_CASE(first_chips_match_the_icd) {
    const gps_p::Tables t;
    BOOST_CHECK_EQUAL((int64_t)t.x1.size(), gps_p::X1_CHIPS);
    BOOST_CHECK_EQUAL((int64_t)t.x2.size(), gps_p::X2_CHIPS);
    for (int prn = 1; prn <= 37; ++prn) {
        int v = 0;
        for (int n = 0; n < 12; ++n)
            v = (v << 1) | t.chip(prn, n);
        BOOST_CHECK_MESSAGE(v == first12(prn), "PRN " << prn << ": first 12 chips " << std::oct << v
                                                      << ", ICD " << first12(prn));
    }
}

BOOST_AUTO_TEST_CASE(x1_repeats_and_x2_precesses) {
    const gps_p::Tables t;
    // X1's second epoch is its first; X2 comes 37 chips later each epoch.
    for (int64_t n :
         {int64_t(0), int64_t(4091), int64_t(4092), int64_t(15344656), int64_t(15344999)})
        for (int prn : {1, 17, 37}) {
            const int a = t.chip(prn, n + gps_p::X1_CHIPS) ^ t.x1[(size_t)n];
            const int64_t m = n + gps_p::X1_CHIPS - prn;
            BOOST_CHECK_EQUAL(a, (int)t.x2[(size_t)(m % gps_p::X2_CHIPS)]);
        }
    // Balanced, as a long code must be.
    int64_t ones = 0;
    for (int64_t n = 0; n < 1000000; ++n)
        ones += t.chip(5, 123456789 + n);
    BOOST_CHECK(ones > 498000 && ones < 502000);
}

BOOST_AUTO_TEST_CASE(prns_do_not_correlate) {
    const gps_p::Tables t;
    const int64_t n0 = 40 * gps_p::X1_CHIPS + 777, len = 200000;
    auto corr = [&](int a, int b, int64_t lag) {
        int64_t s = 0;
        for (int64_t n = 0; n < len; ++n)
            s += (t.chip(a, n0 + n) ^ t.chip(b, n0 + n + lag)) ? -1 : 1;
        return (double)s / (double)len;
    };
    BOOST_CHECK_EQUAL(corr(7, 7, 0), 1.0);
    BOOST_CHECK(std::abs(corr(7, 7, 1)) < 0.02);
    BOOST_CHECK(std::abs(corr(7, 8, 0)) < 0.02);
    // PRN i is PRN j's X2 moved: at X1-aligned lags it is a different code.
    BOOST_CHECK(std::abs(corr(7, 8, 1)) < 0.02);
}
