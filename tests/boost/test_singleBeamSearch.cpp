#define BOOST_TEST_MODULE "test_singleBeamSearch"

#include "singleBeamSearch.hpp" // for search, downsample, Matrix

#include <boost/test/included/unit_test.hpp>
#include <cmath>   // for pow, fabs, lround
#include <cstdint> // for int64_t
#include <random>  // for mt19937, normal_distribution
#include <vector>  // for vector

namespace {

constexpr int64_t NCHAN = 64;
constexpr int64_t NTIME = 65536;
constexpr double DELTA_TIME_S = 2.56e-6;
constexpr double K_DM = 4149.377593360996;

std::vector<double> band() {
    std::vector<double> freq(NCHAN);
    for (int64_t c = 0; c < NCHAN; ++c)
        freq[c] = 800.0 - 400.0 * c / NCHAN;
    return freq;
}

// Unit Gaussian noise in every channel, plus a top-hat pulse of `width` samples dispersed at
// `dm` (if `amplitude` > 0), arriving at sample 10000 in the top channel.
single_beam_search::Matrix channels(double dm, int64_t width, float amplitude) {
    single_beam_search::Matrix m;
    m.rows = NCHAN;
    m.cols = NTIME;
    m.data.resize(NCHAN * NTIME);
    std::mt19937 rng(1956);
    std::normal_distribution<float> noise(0.f, 1.f);
    for (auto& x : m.data)
        x = noise(rng);
    const auto freq = band();
    for (int64_t c = 0; c < NCHAN && amplitude > 0; ++c) {
        const int64_t start =
            10000
            + std::lround(K_DM * dm * (std::pow(freq[c], -2.0) - std::pow(freq[0], -2.0))
                          / DELTA_TIME_S);
        for (int64_t t = start; t < start + width; ++t)
            m.row(c)[t] += amplitude;
    }
    return m;
}

} // namespace

BOOST_AUTO_TEST_CASE(finds_dispersed_pulse) {
    const auto norm = channels(5.0, 64, 0.5f);
    const auto norm_ds = single_beam_search::downsample(norm, 64);
    const std::vector<int64_t> fpga(NCHAN, 0);

    // start 0.4 off the true DM, as a trigger's DM would be
    const auto r = single_beam_search::search(norm, norm_ds, band(), fpga, 5.4, 2.0);
    BOOST_REQUIRE(r.ok);
    BOOST_TEST_MESSAGE("DM " << r.dm << ", width " << r.best_width_samples << ", S/N "
                             << r.best_snr);
    BOOST_CHECK_SMALL(r.dm - 5.0, 0.02);
    BOOST_CHECK_GE(r.best_width_samples, 32);
    BOOST_CHECK_LE(r.best_width_samples, 128);
    BOOST_CHECK_GT(r.best_snr, 20.0);
}

BOOST_AUTO_TEST_CASE(noise_only) {
    const auto norm = channels(5.0, 64, 0.f);
    const auto norm_ds = single_beam_search::downsample(norm, 64);
    const std::vector<int64_t> fpga(NCHAN, 0);

    const auto r = single_beam_search::search(norm, norm_ds, band(), fpga, 5.0, 2.0);
    BOOST_REQUIRE(r.ok);
    BOOST_TEST_MESSAGE("noise only: S/N " << r.best_snr);
    BOOST_CHECK_LT(r.best_snr, 8.0);
}
