#define BOOST_TEST_MODULE "test_qzss_l6_code"

#include "gnssSignal.hpp" // for QZSS_L6D, QZSS_L6E, prn_map_error
#include "qzssL6Code.hpp"

#include <boost/test/included/unit_test.hpp> // for BOOST_PP_IIF_1, BOOST_CHECK_EQUAL
#include <cstdint>                           // for uint32_t
#include <string>                            // for string

// IS-QZSS-L6 Table 3.2.2-1: the end states after 10229 shifts, PRN 193..212, octal.
static const uint32_t END[20] = {03766050, 01277740, 0407113,  0223234,  01761450,
                                 0325503,  02675565, 01374150, 01534774, 01610215,
                                 0765516,  03617751, 0454615,  02147760, 0753651,
                                 01210414, 01417417, 03450571, 01617410, 01240160};

BOOST_AUTO_TEST_CASE(end_states_match_the_is) {
    for (int prn = qzss::L6_PRN_MIN; prn <= qzss::L6_PRN_MAX; ++prn)
        BOOST_CHECK_EQUAL(qzss::l6_end_state(prn), END[prn - qzss::L6_PRN_MIN]);
}

// The first chips of J09's two codes (1 = -1), as ~/gnss/fixtures/qzss_l6/l6code.py gives them;
// the site's demodulator found the 0x1ACFFC1D preamble on both with these codes (2026-12-09).
BOOST_AUTO_TEST_CASE(first_chips_of_201_and_211) {
    const std::string want[2] = {"011001011001100101110110", "011111011100011000011101"};
    const int prns[2] = {201, 211};
    for (int i = 0; i < 2; ++i) {
        const auto c = qzss::generate_l6_code(prns[i]);
        BOOST_REQUIRE_EQUAL(c.size(), (size_t)qzss::L6_CODE_LENGTH);
        std::string got;
        for (int k = 0; k < 24; ++k)
            got += c[k] < 0 ? '1' : '0';
        BOOST_CHECK_EQUAL(got, want[i]);
    }
}

BOOST_AUTO_TEST_CASE(prn_out_of_range) {
    BOOST_CHECK_THROW(qzss::generate_l6_code(192), std::out_of_range);
    BOOST_CHECK_THROW(qzss::generate_l6_code(213), std::out_of_range);
}

// /set_prns: L6D takes its own PRNs 193..202 and L6E its 203..212, never the other code's.
BOOST_AUTO_TEST_CASE(set_prns_ranges_per_code) {
    BOOST_CHECK(gnss::prn_map_error(gnss::QZSS_L6D, {201}).empty());
    BOOST_CHECK(!gnss::prn_map_error(gnss::QZSS_L6D, {211}).empty());
    BOOST_CHECK(gnss::prn_map_error(gnss::QZSS_L6E, {211}).empty());
    BOOST_CHECK(gnss::prn_map_error(gnss::QZSS_L6E, {212}).empty());
    BOOST_CHECK(!gnss::prn_map_error(gnss::QZSS_L6E, {201}).empty());
    BOOST_CHECK(!gnss::prn_map_error(gnss::QZSS_L6E, {213}).empty());
}
