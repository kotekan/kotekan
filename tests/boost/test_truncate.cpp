#define BOOST_TEST_MODULE "test_truncate"

#include "kotekanLoggingFixture.hpp" // for kotekan_logging_fixture
#include "truncate.hpp"              // for bit_truncate, bit_truncate_complex, bit_truncate_float

#include <boost/test/included/unit_test.hpp>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>

BOOST_GLOBAL_FIXTURE(kotekan_logging_fixture);

BOOST_AUTO_TEST_CASE(test_integer_beam_sums) {
    BOOST_CHECK_EQUAL(bit_truncate(13, 0), 13);
    BOOST_CHECK_EQUAL(bit_truncate(10, 2), 8);
    BOOST_CHECK_EQUAL(bit_truncate(-14, 2), -16);
    BOOST_CHECK_EQUAL(bit_truncate((1 << 29) + 3, 1), (1 << 29) + 4);
    BOOST_CHECK_EQUAL(bit_truncate(-(1 << 30), 1000000000), -(1 << 30));
    using limits = std::numeric_limits<std::int32_t>;
    BOOST_CHECK_EQUAL(bit_truncate(limits::max(), 1), limits::max());
    BOOST_CHECK_EQUAL(bit_truncate(limits::min(), 1), limits::min());
}

BOOST_AUTO_TEST_CASE(test_rounding_step) {
    BOOST_CHECK_EQUAL(bit_truncate_float(0.11f, 0.01f), 0.109375f);
    BOOST_CHECK_EQUAL(bit_truncate_float(0.99f, 0.04f), 1.0f);
    BOOST_CHECK_EQUAL(bit_truncate_float(-1e-6f, 0.07f), 0.0f);
    BOOST_CHECK(std::signbit(bit_truncate_float(-1e-6f, 0.07f)));

    // At err = 1/8 the step doubles to 1/4. Both halfway cases round to even.
    BOOST_CHECK_EQUAL(bit_truncate_float(1.125f, std::nextafter(0.125f, 0.0f)), 1.125f);
    BOOST_CHECK(bit_truncate_complex({1.125f, -1.375f}, 0.125f)
                == std::complex<float>(1.0f, -1.5f));
}

BOOST_AUTO_TEST_CASE(test_float_range) {
    using limits = std::numeric_limits<float>;
    const float tiny = limits::denorm_min();
    BOOST_CHECK_EQUAL(bit_truncate_float(3 * tiny, tiny), 4 * tiny);
    BOOST_CHECK_EQUAL(bit_truncate_float(limits::min(), 0.01f), 0.0f);
    BOOST_CHECK_EQUAL(bit_truncate_float(limits::max(), tiny), limits::max());
    BOOST_CHECK_EQUAL(bit_truncate_float(limits::max(), 0.001 * limits::max()), limits::max());
    BOOST_CHECK_EQUAL(bit_truncate_float(0x1p-105f, 0.001 * 0x1p-105f), 0x1p-105f);
}

BOOST_AUTO_TEST_CASE(test_special_values) {
    using limits = std::numeric_limits<float>;
    for (float err : {0.0f, -1.0f, limits::infinity(), limits::quiet_NaN()})
        BOOST_CHECK_EQUAL(bit_truncate_float(-1.1f, err), -1.1f);

    BOOST_CHECK_EQUAL(bit_truncate_float(-limits::infinity(), 0.1f), -limits::infinity());
    const auto v = bit_truncate_complex({limits::quiet_NaN(), -0.99f}, 0.04f);
    BOOST_CHECK(std::isnan(v.real()));
    BOOST_CHECK_EQUAL(v.imag(), -1.0f);
}

BOOST_AUTO_TEST_CASE(test_valid_weight_or_zero) {
    using limits = std::numeric_limits<float>;
    BOOST_CHECK_EQUAL(valid_weight_or_zero(1.5f), 1.5f);
    for (float w : {0.0f, -1.0f, limits::infinity(), -limits::infinity(), limits::quiet_NaN()})
        BOOST_CHECK_EQUAL(valid_weight_or_zero(w), 0.0f);
}
