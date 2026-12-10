#define BOOST_TEST_MODULE "test_gnss_lane_sat"

#include "gnssLaneSat.hpp"

#include <boost/test/included/unit_test.hpp>

using gnss::lane_sat;

BOOST_AUTO_TEST_CASE(owners_name_their_satellite) {
    BOOST_CHECK(lane_sat("/gnss0_gps_l2pw_n2assemble/lane/3")
                == std::make_pair(std::string("gps"), 3));
    BOOST_CHECK(lane_sat("cx44//gnss1_gps_l2c_n2assemble/lane/14")
                == std::make_pair(std::string("gps"), 14));
    BOOST_CHECK(lane_sat("plan/gal_e5b/lane/19") == std::make_pair(std::string("gal"), 19));
    BOOST_CHECK(lane_sat("/gnss1_qzss_l6e_n2assemble/lane/211")
                == std::make_pair(std::string("qzss"), 201));
    BOOST_CHECK(lane_sat("/gnss0_gw_1202_n2assemble/lane/1457")
                == std::make_pair(std::string("gw"), 1457));
    BOOST_CHECK_EQUAL(lane_sat("/gnss0_records/basis").second, -1);
    BOOST_CHECK_EQUAL(lane_sat("/gnss0_gps_l5_n2assemble/lane/").second, -1);
    BOOST_CHECK_EQUAL(lane_sat("/gnss0_gps_l5_n2assemble/lane/7x").second, -1);
}

BOOST_AUTO_TEST_CASE(the_best_native_lane_stands_alone) {
    const std::vector<gnss::LaneSatCand> c = {
        {"/gnss0_gps_l2pw_n2assemble/lane/3", 0.92, true},       // 0: P(Y), native, best
        {"/gnss0_gps_l2c_n2assemble/lane/3", 0.80, true},        // 1: L2C, native, weaker
        {"plan/gps_l2c/lane/3", 0.97, false},                    // 2: planned twin
        {"cx44//gnss1_gps_l1ca_n2assemble/lane/3", 0.99, false}, // 3: relayed twin
        {"/gnss0_gps_l2pw_n2assemble/lane/5", 0.30, true},       // 4: PRN 5's native, under the bar
        {"plan/gps_l2c/lane/5", 0.95, false},                    // 5: PRN 5's planned lane stays
        {"/gnss0_gal_e5b_n2assemble/lane/19", 0.60, true},       // 6: another constellation alone
        {"/gnss0_records/basis", 0.99, true},                    // 7: no satellite
    };
    const std::vector<char> d = gnss::one_lane_per_sat(c, 0.5);
    const std::vector<char> want = {0, 1, 1, 1, 0, 0, 0, 0};
    BOOST_CHECK_EQUAL_COLLECTIONS(d.begin(), d.end(), want.begin(), want.end());
    // The same satellite number in two constellations is two satellites.
    const std::vector<gnss::LaneSatCand> c2 = {{"/gnss0_gps_l5_n2assemble/lane/7", 0.9, true},
                                               {"plan/gal_e5a/lane/7", 0.9, false}};
    const std::vector<char> d2 = gnss::one_lane_per_sat(c2, 0.5);
    BOOST_CHECK(d2[0] == 0 && d2[1] == 0);
}
