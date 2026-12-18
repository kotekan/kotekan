#define BOOST_TEST_MODULE "test_gnss_signal"

#include "gnssSignal.hpp" // for ALL_SIGNALS, SignalDescriptor, signal_by_id, signal_by_name

#include <boost/test/included/unit_test.hpp> // for BOOST_CHECK_EQUAL, BOOST_AUTO_TEST_CASE
#include <cstdint>                           // for int8_t
#include <iterator>                          // for size
#include <set>                               // for set
#include <stdexcept>                         // for exception
#include <string>                            // for string
#include <vector>                            // for vector

using gnss::ALL_SIGNALS;
using gnss::SignalDescriptor;
using gnss::SignalId;

namespace {

// The lowest PRN in the signal's range that its code function accepts.
int first_prn(const SignalDescriptor& s) {
    for (int prn = s.min_prn; prn <= s.max_prn; ++prn) {
        try {
            s.code(prn);
            return prn;
        } catch (const std::exception&) {
        }
    }
    return -1;
}

// tiled must be n periods of base, each period multiplied by one sign.
void check_tiled(const std::vector<int8_t>& t, const std::vector<int8_t>& b) {
    BOOST_REQUIRE(!b.empty());
    BOOST_REQUIRE_EQUAL(t.size() % b.size(), 0u);
    BOOST_CHECK_GT(t.size() / b.size(), 1u);
    size_t mismatches = 0;
    for (size_t k = 0; k < t.size() / b.size(); ++k) {
        int sign = 0;
        for (size_t i = 0; i < b.size(); ++i) {
            const int8_t c = t[k * b.size() + i];
            if (sign == 0 && b[i] != 0)
                sign = c * b[i];
            if (c != sign * b[i])
                ++mismatches;
        }
        BOOST_CHECK(sign == 1 || sign == -1);
    }
    BOOST_CHECK_EQUAL(mismatches, 0u);
}

void check_tiled(const SignalDescriptor& tiled, const SignalDescriptor& base, int prn) {
    BOOST_TEST_INFO(tiled.name << " PRN " << prn);
    check_tiled(tiled.code(prn), base.code(prn));
}

} // namespace

BOOST_AUTO_TEST_CASE(ids_index_all_signals) {
    for (size_t i = 0; i < std::size(ALL_SIGNALS); ++i) {
        BOOST_TEST_INFO(ALL_SIGNALS[i]->name);
        BOOST_CHECK_EQUAL(static_cast<size_t>(ALL_SIGNALS[i]->id), i);
        BOOST_CHECK(gnss::signal_by_id(static_cast<SignalId>(i)) == ALL_SIGNALS[i]);
    }
    BOOST_CHECK(gnss::signal_by_id(static_cast<SignalId>(std::size(ALL_SIGNALS))) == nullptr);
    BOOST_CHECK_EQUAL(static_cast<size_t>(SignalId::GPS_L2PW_SEG), std::size(ALL_SIGNALS) - 1);
}

BOOST_AUTO_TEST_CASE(names_unique_and_found) {
    std::set<std::string> names;
    for (const SignalDescriptor* s : ALL_SIGNALS) {
        BOOST_CHECK(names.insert(s->name).second);
        BOOST_CHECK(gnss::signal_by_name(s->name) == s);
    }
    BOOST_CHECK(gnss::signal_by_name("GPS_L1") == nullptr);
}

BOOST_AUTO_TEST_CASE(code_matches_descriptor) {
    for (const SignalDescriptor* s : ALL_SIGNALS) {
        BOOST_TEST_INFO(s->name);
        const int prn = first_prn(*s);
        BOOST_REQUIRE_GE(prn, 0);
        const std::vector<int8_t> c = s->code(prn);
        BOOST_CHECK_EQUAL(static_cast<long>(c.size()), s->code_length);
        size_t zeros = 0, bad = 0;
        for (int8_t x : c) {
            zeros += x == 0;
            bad += x != 0 && x != 1 && x != -1;
        }
        BOOST_CHECK_EQUAL(bad, 0u);
        // Only the codes with empty slots (the L2OC TDM data slots, the GuoWang data half) have
        // zero chips, and there they fill half the code. The P(Y) tables are written per record
        // and start as zeros.
        const std::string name = s->name;
        if (name == "GLO_L2OC_P" || name == "GLO_L2OC_P_OC" || name == "GW_1202")
            BOOST_CHECK_EQUAL(2 * zeros, c.size());
        else if (name == "GPS_L2PW" || name == "GPS_L2PW_SEG")
            BOOST_CHECK_EQUAL(zeros, c.size());
        else
            BOOST_CHECK_EQUAL(zeros, 0u);
    }
}

BOOST_AUTO_TEST_CASE(tiled_codes_repeat_their_primary) {
    using namespace gnss;
    for (int prn : {1, 7, 32}) {
        check_tiled(GPS_L5_Q_NH, GPS_L5_Q, prn);
        check_tiled(SBAS_L5_I_MC, SBAS_L5_I, prn);
        check_tiled(GAL_E5A_Q_CS, GAL_E5A_Q, prn);
        check_tiled(GAL_E5B_Q_CS, GAL_E5B_Q, prn);
        check_tiled(GAL_E6_C_CS, GAL_E6_C, prn);
        check_tiled(BDS_B2A_P_CS, BDS_B2A_P, prn);
        check_tiled(BDS_B3I_NH, BDS_B3I, prn);
        check_tiled(GLO_L3OC_P_NH, GLO_L3OC_P, prn);
        check_tiled(GLO_L2OC_P_OC, GLO_L2OC_P, prn);
        check_tiled(GLO_L2OF_MC, GLO_L2OF, prn);
        check_tiled(GLO_L1OF_MC, GLO_L1OF, prn);
        BOOST_CHECK(GLO_L1OF.code(prn) == GLO_L2OF.code(prn));
        check_tiled(GPS_L5_I_NH, GPS_L5_I, prn);
        check_tiled(GPS_L1CA_BIT, GPS_L1CA, prn);
        check_tiled(SBAS_L1_SYM, SBAS_L1, prn);
        check_tiled(GAL_E1C_CS, GAL_E1C, prn);
        check_tiled(GAL_E5A_I_CS, GAL_E5A_I, prn);
        check_tiled(GAL_E5B_I_CS, GAL_E5B_I, prn);
        check_tiled(BDS_B2A_D_CS, BDS_B2A_D, prn);
        check_tiled(BDS_B1I_NH, BDS_B1I, prn);
        BOOST_CHECK(BDS_B2I.code(prn) == BDS_B1I.code(prn));
    }
    for (int prn : {193, 197, 202}) {
        check_tiled(QZSS_L5_Q_NH, QZSS_L5_Q, prn);
        BOOST_CHECK(QZSS_L5_Q.code(prn) == GPS_L5_Q.code(prn));
        BOOST_CHECK(QZSS_L2C_CM.code(prn) == GPS_L2C_CM.code(prn));
    }
    const std::vector<int8_t> p = GLO_L2P.code(1), ms = GLO_L2P_MS.code(1);
    BOOST_CHECK(std::vector<int8_t>(p.begin(), p.begin() + (long)ms.size()) == ms);
}

BOOST_AUTO_TEST_CASE(qzss_l6_codes_split_the_prns) {
    using namespace gnss;
    BOOST_CHECK_EQUAL(QZSS_L6D.max_prn + 1, QZSS_L6E.min_prn);
    BOOST_CHECK(QZSS_L6D.code(QZSS_L6D.max_prn).size() == (size_t)QZSS_L6D.code_length);
    BOOST_CHECK_THROW(QZSS_L6D.code(QZSS_L6E.min_prn), std::exception);
    BOOST_CHECK_THROW(QZSS_L6E.code(QZSS_L6D.max_prn), std::exception);
}

BOOST_AUTO_TEST_CASE(bds3s_codes) {
    using namespace gnss;
    for (const SignalDescriptor* s : ALL_SIGNALS) {
        const std::string name = s->name;
        const bool has = name == "BDS_B2A_P" || name == "BDS_B2A_P_CS" || name == "BDS_B2A_D"
                         || name == "BDS_B2A_D_CS" || name == "BDS_B2B_I" || name == "BDS_B3I"
                         || name == "BDS_B3I_NH";
        BOOST_TEST_INFO(name);
        BOOST_CHECK_EQUAL(s->bds3s_code != nullptr, has);
        if (has)
            BOOST_CHECK_EQUAL(static_cast<long>(s->bds3s_code(58).size()), s->code_length);
    }
    BOOST_TEST_INFO("BeiDou-3S tiled codes");
    check_tiled(BDS_B2A_P_CS.bds3s_code(58), BDS_B2A_P.bds3s_code(58));
    check_tiled(BDS_B2A_D_CS.bds3s_code(58), BDS_B2A_D.bds3s_code(58));
    check_tiled(BDS_B3I_NH.bds3s_code(58), BDS_B3I.bds3s_code(58));
}
