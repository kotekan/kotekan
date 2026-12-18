// Boost tests for gnssCombPlan.hpp: a chain's channels on one comb, from the frames' coarse_freq.

#define BOOST_TEST_MODULE "test_gnss_comb_plan"

#include "gnssCombPlan.hpp" // for plan_chain_comb, comb_max_chan, CombWatch

#include <boost/test/included/unit_test.hpp> // for BOOST_CHECK, BOOST_AUTO_TEST_CASE
#include <string>                            // for string
#include <vector>                            // for vector

namespace {
// The local channels of comb @p r: every 16th freq_id from @p lo, @p n of them.
std::vector<int> comb(int r, int lo, int n) {
    std::vector<int> cf;
    for (int f = lo; (int)cf.size() < n; ++f)
        if (f % 16 == r)
            cf.push_back(f);
    return cf;
}
std::vector<int> range(int lo, int hi) {
    std::vector<int> v;
    for (int f = lo; f < hi; ++f)
        v.push_back(f);
    return v;
}
} // namespace

BOOST_AUTO_TEST_CASE(max_chan_over_the_combs) {
    BOOST_CHECK_EQUAL(gnss::comb_max_chan(range(5974, 6080)), 7); // 106 channels
    BOOST_CHECK_EQUAL(gnss::comb_max_chan(range(5974, 6070)), 6); // 96
    BOOST_CHECK_EQUAL(gnss::comb_max_chan({8070}), 1);
    BOOST_CHECK_EQUAL(gnss::comb_max_chan({8070, 8070, 8086}), 2); // duplicates count once
    BOOST_CHECK_EQUAL(gnss::comb_max_chan({}), 0);
}

BOOST_AUTO_TEST_CASE(plan_finds_the_band_on_the_comb) {
    // Comb 6 (5974 % 16): the frames' channels shuffled, so local != rank.
    std::vector<int> cf = comb(6, 5000, 400);
    std::swap(cf[60], cf[70]);
    std::string err;
    const gnss::ChainComb c = gnss::plan_chain_comb(range(5974, 6080), cf, err);
    BOOST_CHECK(err.empty());
    BOOST_CHECK_EQUAL(c.max_chan, 7);
    BOOST_CHECK((c.freq_ids == std::vector<int>{5974, 5990, 6006, 6022, 6038, 6054, 6070}));
    BOOST_REQUIRE_EQUAL(c.n(), 7);
    for (int i = 0; i < c.n(); ++i)
        BOOST_CHECK_EQUAL(cf[c.local[i]], c.freq_ids[i]);
}

BOOST_AUTO_TEST_CASE(a_band_off_the_comb_is_empty) {
    std::string err;
    const gnss::ChainComb c = gnss::plan_chain_comb({8070}, comb(5, 5000, 400), err);
    BOOST_CHECK(err.empty());
    BOOST_CHECK(c.empty());
    BOOST_CHECK_EQUAL(c.max_chan, 1);
    // Unnamed local channels (-1) match nothing.
    const gnss::ChainComb u = gnss::plan_chain_comb({8070}, std::vector<int>(8, -1), err);
    BOOST_CHECK(err.empty() && u.empty());
}

BOOST_AUTO_TEST_CASE(plan_refuses_what_would_overrun) {
    std::string err;
    // Two combs on one GPU carry more of the band than one comb's max_chan.
    std::vector<int> cf = comb(6, 5900, 20);
    for (int f : comb(7, 5900, 20))
        cf.push_back(f);
    BOOST_CHECK(gnss::plan_chain_comb(range(5974, 6080), cf, err).empty());
    BOOST_CHECK(!err.empty());
    // An explicit max_chan large enough takes them.
    BOOST_CHECK_EQUAL(gnss::plan_chain_comb(range(5974, 6080), cf, err, 14).n(), 14);
    BOOST_CHECK(err.empty());
    // A freq_id on two local channels.
    BOOST_CHECK(gnss::plan_chain_comb({8070}, {8070, 8070}, err).empty());
    BOOST_CHECK(!err.empty());
}

BOOST_AUTO_TEST_CASE(watch_sees_a_rewire) {
    gnss::CombWatch w;
    BOOST_CHECK(!w.planned());
    const std::vector<int> a = comb(6, 5000, 64), b = comb(9, 5000, 64);
    w.plan(a);
    BOOST_CHECK(w.planned());
    BOOST_CHECK(!w.changed(a));
    BOOST_CHECK(w.changed(b));
    BOOST_CHECK((gnss::CombWatch::combs(a) == std::vector<int>{6}));
    const std::string m = w.change_message("gnss0_gps_l5", b);
    BOOST_CHECK(m.find("[6] -> [9]") != std::string::npos);
}

BOOST_AUTO_TEST_CASE(comb_reply_names_the_residue_and_channels) {
    gnss::CombWatch w;
    BOOST_CHECK(gnss::comb_reply(w, {})["residue"].empty());
    const std::vector<int> cf = comb(6, 5000, 400);
    w.plan(cf);
    std::string err;
    const auto j =
        gnss::comb_reply(w, {{"gps_l5", gnss::plan_chain_comb(range(5974, 6080), cf, err)},
                             {"gps_l1ca", gnss::plan_chain_comb({8071}, cf, err)}});
    BOOST_CHECK(j["planned"].get<bool>());
    BOOST_CHECK((j["residue"].get<std::vector<int>>() == std::vector<int>{6}));
    BOOST_CHECK_EQUAL(j["chains"]["gps_l5"]["n"].get<int>(), 7);
    BOOST_CHECK_EQUAL(j["chains"]["gps_l5"]["local_channels"].size(), 7u);
    BOOST_CHECK_EQUAL(j["chains"]["gps_l1ca"]["n"].get<int>(), 0);
    BOOST_CHECK_EQUAL(j["chains"]["gps_l1ca"]["max_chan"].get<int>(), 1);
}
