#define BOOST_TEST_MODULE "test_gnss_mirror_record"

#include "gnssMirrorRecord.hpp" // for mirr_record, mirr_stamp, mirr_quantize, mirr_dequantize

#include <boost/test/included/unit_test.hpp>
#include <cmath>   // for sqrt
#include <complex> // for complex, conj, norm
#include <cstdint> // for int64_t, uint8_t, uint16_t, uint32_t
#include <cstring> // for memcpy
#include <random>  // for mt19937, normal_distribution
#include <string>  // for string
#include <vector>  // for vector

using cf = std::complex<float>;

namespace {

template<typename T>
T at(const std::vector<uint8_t>& b, size_t off) {
    T v;
    std::memcpy(&v, b.data() + off, sizeof(T));
    return v;
}

} // namespace

// The layout the gnss VM and the nodes parse (MIRR v1): a u32 length, the header fields in
// order, a scale per channel, then each channel's samples at 2 bits per component.
BOOST_AUTO_TEST_CASE(record_layout) {
    const int64_t gpst_ns = 1480369221LL * 1'000'000'000 + 12345LL * 5120 + 790;
    std::vector<cf> data(3 * 5, cf(1, -1));
    auto r = gnss::mirr_record(gpst_ns, 5120, 6180, 3, 5, data.data());
    BOOST_CHECK_EQUAL(gnss::MIRR_HEADER_BYTES, 48u);
    BOOST_REQUIRE_EQUAL(r.size(), 4 + 48 + 3 * 4 + 3 * 3);
    BOOST_CHECK_EQUAL(at<uint32_t>(r, 0), r.size() - 4);
    BOOST_CHECK_EQUAL(at<uint32_t>(r, 4), gnss::MIRR_MAGIC);
    BOOST_CHECK_EQUAL(std::string((const char*)r.data() + 4, 4), "MIRR");
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 8), 1);
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 10), 0);
    const int64_t gpst_s = at<int64_t>(r, 16), sample0 = at<int64_t>(r, 24);
    const int32_t offset_ns = at<int32_t>(r, 32);
    BOOST_CHECK_EQUAL(gpst_s, 1480369220LL); // the even second below
    BOOST_CHECK(offset_ns >= 0 && offset_ns < 5120);
    BOOST_CHECK_EQUAL(gpst_s * 1'000'000'000 + sample0 * 5120 + offset_ns, gpst_ns);
    BOOST_CHECK_EQUAL(offset_ns, (1'000'000'000 + 790) % 5120);
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 36), 6180);
    BOOST_CHECK_EQUAL(at<uint16_t>(r, 38), 3);
    BOOST_CHECK_EQUAL(at<uint32_t>(r, 40), 5u);
    gnss::mirr_stamp(r, 77, 1796428119.25);
    BOOST_CHECK_EQUAL(at<uint32_t>(r, 12), 77u);
    BOOST_CHECK_EQUAL(at<double>(r, 44), 1796428119.25);
    BOOST_CHECK_EQUAL(at<float>(r, 52), 0.5f); // rms 1 per component
}

// Codes 0-3 stand for -3, -1, +1, +3 scales, thresholds 0 and +-rms; sample k in nibble k % 2.
BOOST_AUTO_TEST_CASE(codes_and_packing) {
    // rms per component: sqrt((4 + 4 + 0.25 + 0.25 + 1 + 1) / 6) = sqrt(1.75)
    const std::vector<cf> x = {cf(2, -2), cf(0.5, -0.5), cf(-1, 1)};
    std::vector<uint8_t> b(2);
    const float scale = gnss::mirr_quantize(x.data(), 3, b.data());
    BOOST_CHECK_CLOSE(scale, std::sqrt(1.75f) / 2, 1e-4);
    // I 3 Q 0 | I 2 Q 1 << 4, then I 1 Q 2 and an empty high nibble
    BOOST_CHECK_EQUAL(b[0], (3 | 0 << 2) | (2 | 1 << 2) << 4);
    BOOST_CHECK_EQUAL(b[1], 1 | 2 << 2);
    std::vector<cf> y(3);
    gnss::mirr_dequantize(b.data(), 3, scale, y.data());
    BOOST_CHECK_EQUAL(y[0], cf(3 * scale, -3 * scale));
    BOOST_CHECK_EQUAL(y[1], cf(scale, -scale));
    BOOST_CHECK_EQUAL(y[2], cf(-scale, scale));
}

// Gaussian noise keeps ~0.88 of its S/N through 2 bits (its correlation with itself squared),
// and ~0.88 of its power.
BOOST_AUTO_TEST_CASE(noise_survives_two_bits) {
    const size_t n = 3125;
    std::mt19937 rng(1);
    std::normal_distribution<float> g(0.0f, 7.0f);
    std::vector<cf> x(n), y(n);
    for (auto& v : x)
        v = cf(g(rng), g(rng));
    std::vector<uint8_t> b((n + 1) / 2);
    const float scale = gnss::mirr_quantize(x.data(), n, b.data());
    gnss::mirr_dequantize(b.data(), n, scale, y.data());
    std::complex<double> xy = 0;
    double xx = 0, yy = 0;
    for (size_t k = 0; k < n; ++k) {
        xy += std::complex<double>(x[k]) * std::conj(std::complex<double>(y[k]));
        xx += std::norm(x[k]);
        yy += std::norm(y[k]);
    }
    const double r = std::abs(xy) / std::sqrt(xx * yy);
    BOOST_TEST_MESSAGE("2-bit correlation " << r << ", power ratio " << yy / xx);
    BOOST_CHECK(r * r > 0.86 && r * r < 0.90);
    BOOST_CHECK_CLOSE(yy / xx, 0.885, 3);
}
