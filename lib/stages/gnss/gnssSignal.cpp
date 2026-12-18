#include "gnssSignal.hpp"

#include "beidou3sCode.hpp"    // for generate_b2ap_3s_code, generate_b2ad_3s_code, ...
#include "beidouB1CCode.hpp"   // for generate_b1cp_code, generate_b1cd_code
#include "beidouB1ICode.hpp"   // for generate_b1i_code, generate_b1i_g2shift_code, B1I_NH20
#include "beidouB2aCode.hpp"   // for generate_b2ap_code, generate_b2ad_code, b2ap_secondary, ...
#include "beidouB2bCode.hpp"   // for generate_b2bi_code
#include "beidouB3ICode.hpp"   // for generate_b3i_code, B3I_NH20
#include "galileoE1Code.hpp"   // for generate_e1b_code, generate_e1c_code, E1C_CS25
#include "galileoE5aCode.hpp"  // for generate_e5aq_code, generate_e5ai_code, e5aq_secondary, ...
#include "galileoE5bCode.hpp"  // for generate_e5bq_code, generate_e5bi_code, e5bq_secondary, ...
#include "galileoE6Code.hpp"   // for generate_e6b_code, generate_e6c_code, ...
#include "glonassCACode.hpp"   // for ca_code
#include "glonassL2OCCode.hpp" // for generate_l2ocp_code, L2OC_OC2
#include "glonassL3OCCode.hpp" // for generate_l3ocp_code, generate_l3ocd_code, L3OC_NH10
#include "glonassPCode.hpp"    // for p_code
#include "gpsCACode.hpp"       // for generate_ca_code
#include "gpsL1CCode.hpp"      // for generate_l1cp_code, generate_l1cd_code
#include "gpsL2CCode.hpp"      // for generate_l2cm_code, generate_l2cl_code
#include "gpsL5Code.hpp"       // for generate_l5i_code, generate_l5q_code, L5_NH10, L5_NH20
#include "guowang1202Code.hpp" // for generate_gw1202_frame
#include "qzssL6Code.hpp"      // for generate_l6_code, L6E_PRN_MIN

#include <array>     // for array
#include <stdexcept> // for out_of_range
#include <string>    // for to_string

namespace gnss {

namespace {

template<typename Code>
std::vector<int8_t> to_vector(const Code& a) {
    return std::vector<int8_t>(a.begin(), a.end());
}

// A primary code tiled by a secondary code, with overlay_sign()'s sign convention
// (chip * secondary[period]): a code phase in the tiled space is
// primary cp + primary_length * (period index mod secondary_length).
template<typename Prim, typename Sec>
std::vector<int8_t> bake_secondary(const Prim& a, const Sec& s) {
    std::vector<int8_t> tiled;
    tiled.reserve(a.size() * s.size());
    for (size_t k = 0; k < s.size(); ++k)
        for (size_t i = 0; i < a.size(); ++i)
            tiled.push_back((int8_t)(a[i] * s[k]));
    return tiled;
}

// The 2-chip Manchester pair of the SBAS L5 I5 data symbol.
constexpr std::array<int8_t, 2> MANCHESTER_2 = {1, -1};

// The Manchester halves of a 20 ms GLONASS L2OF bit: ten +1 periods, then ten -1.
constexpr std::array<int8_t, 20> MANCHESTER_20 = {1,  1,  1,  1,  1,  1,  1,  1,  1,  1,
                                                  -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};

// Identical periods: one 20 ms GPS LNAV bit, one 2 ms SBAS L1 symbol.
constexpr std::array<int8_t, 20> REPEAT_20 = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                                              1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
constexpr std::array<int8_t, 2> REPEAT_2 = {1, 1};

} // namespace

// ---- GPS, QZSS and SBAS ----

std::vector<int8_t> code_gps_l1ca(int prn) {
    return to_vector(gps::generate_ca_code(prn));
}

std::vector<int8_t> code_gps_l1ca_bit(int prn) {
    return bake_secondary(gps::generate_ca_code(prn), REPEAT_20);
}

std::vector<int8_t> code_gps_l1c_p(int prn) {
    return to_vector(gps::generate_l1cp_code(prn));
}

std::vector<int8_t> code_gps_l1c_d(int prn) {
    return to_vector(gps::generate_l1cd_code(prn));
}

std::vector<int8_t> code_gps_l2c_cm(int prn) {
    return gps::generate_l2cm_code(prn);
}

std::vector<int8_t> code_gps_l2c_cl(int prn) {
    return gps::generate_l2cl_code(prn);
}

std::vector<int8_t> code_gps_l5_i(int prn) {
    return to_vector(gps::generate_l5i_code(prn));
}

std::vector<int8_t> code_gps_l5_q(int prn) {
    return to_vector(gps::generate_l5q_code(prn));
}

std::vector<int8_t> code_gps_l5_q_nh(int prn) {
    return bake_secondary(gps::generate_l5q_code(prn), gps::L5_NH20);
}

std::vector<int8_t> code_gps_l5_i_nh(int prn) {
    return bake_secondary(gps::generate_l5i_code(prn), gps::L5_NH10);
}

// P times the measured W: written per record (gnssPwCode.hpp), so the table starts as zeros.
std::vector<int8_t> code_gps_l2pw(int prn) {
    if (prn < 1 || prn > 37)
        throw std::out_of_range("GPS_L2PW: PRN " + std::to_string(prn) + " has no P code here");
    return std::vector<int8_t>((size_t)GPS_L2PW.code_length, 0);
}

std::vector<int8_t> code_gps_l2pw_seg(int prn) {
    if (prn < 1 || prn > 37)
        throw std::out_of_range("GPS_L2PW_SEG: PRN " + std::to_string(prn) + " has no P code here");
    return std::vector<int8_t>((size_t)GPS_L2PW_SEG.code_length, 0);
}

// QZSS: PRN 193..202 of the GPS L5 and L2C tables.
std::vector<int8_t> code_qzss_l5_q(int prn) {
    return code_gps_l5_q(prn);
}

std::vector<int8_t> code_qzss_l5_q_nh(int prn) {
    return code_gps_l5_q_nh(prn);
}

std::vector<int8_t> code_qzss_l2c_cm(int prn) {
    return gps::generate_l2cm_code(prn);
}

std::vector<int8_t> code_qzss_l2c_cl(int prn) {
    return gps::generate_l2cl_code(prn);
}

// L6D's PRNs are 193..202 and L6E's 203..212: the other component's code is not this one.
std::vector<int8_t> code_qzss_l6d(int prn) {
    if (prn >= qzss::L6E_PRN_MIN)
        throw std::out_of_range("QZSS_L6D: PRN " + std::to_string(prn) + " is the other code's");
    return qzss::generate_l6_code(prn);
}

std::vector<int8_t> code_qzss_l6e(int prn) {
    if (prn < qzss::L6E_PRN_MIN)
        throw std::out_of_range("QZSS_L6E: PRN " + std::to_string(prn) + " is the other code's");
    return qzss::generate_l6_code(prn);
}

// SBAS: PRN 120..158 of the GPS C/A and L5 tables.
std::vector<int8_t> code_sbas_l5_i(int prn) {
    return to_vector(gps::generate_l5i_code(prn));
}

std::vector<int8_t> code_sbas_l5_i_mc(int prn) {
    return bake_secondary(gps::generate_l5i_code(prn), MANCHESTER_2);
}

std::vector<int8_t> code_sbas_l1(int prn) {
    return to_vector(gps::generate_ca_code(prn));
}

std::vector<int8_t> code_sbas_l1_sym(int prn) {
    return bake_secondary(gps::generate_ca_code(prn), REPEAT_2);
}

// ---- Galileo ----

std::vector<int8_t> code_gal_e1c(int prn) {
    return to_vector(galileo::generate_e1c_code(prn));
}

std::vector<int8_t> code_gal_e1c_cs(int prn) {
    return bake_secondary(galileo::generate_e1c_code(prn), galileo::E1C_CS25);
}

std::vector<int8_t> code_gal_e1b(int prn) {
    return to_vector(galileo::generate_e1b_code(prn));
}

std::vector<int8_t> code_gal_e5a_q(int prn) {
    return to_vector(galileo::generate_e5aq_code(prn));
}

std::vector<int8_t> code_gal_e5a_q_cs(int prn) {
    return bake_secondary(galileo::generate_e5aq_code(prn), galileo::e5aq_secondary(prn));
}

std::vector<int8_t> code_gal_e5a_i(int prn) {
    return to_vector(galileo::generate_e5ai_code(prn));
}

std::vector<int8_t> code_gal_e5a_i_cs(int prn) {
    return bake_secondary(galileo::generate_e5ai_code(prn), galileo::e5ai_secondary());
}

std::vector<int8_t> code_gal_e5b_q(int prn) {
    return to_vector(galileo::generate_e5bq_code(prn));
}

std::vector<int8_t> code_gal_e5b_q_cs(int prn) {
    return bake_secondary(galileo::generate_e5bq_code(prn), galileo::e5bq_secondary(prn));
}

std::vector<int8_t> code_gal_e5b_i(int prn) {
    return to_vector(galileo::generate_e5bi_code(prn));
}

std::vector<int8_t> code_gal_e5b_i_cs(int prn) {
    return bake_secondary(galileo::generate_e5bi_code(prn), galileo::e5bi_secondary());
}

std::vector<int8_t> code_gal_e6_c(int prn) {
    return to_vector(galileo::generate_e6c_code(prn));
}

std::vector<int8_t> code_gal_e6_c_cs(int prn) {
    return bake_secondary(galileo::generate_e6c_code(prn), galileo::generate_e6c_secondary(prn));
}

std::vector<int8_t> code_gal_e6_b(int prn) {
    return to_vector(galileo::generate_e6b_code(prn));
}

// ---- BeiDou ----

std::vector<int8_t> code_bds_b1c_p(int prn) {
    return to_vector(beidou::generate_b1cp_code(prn));
}

std::vector<int8_t> code_bds_b1c_d(int prn) {
    return to_vector(beidou::generate_b1cd_code(prn));
}

std::vector<int8_t> code_bds_b1i(int prn) {
    return to_vector(beidou::generate_b1i_code(prn));
}

std::vector<int8_t> code_bds_b1i_nh(int prn) {
    return bake_secondary(beidou::generate_b1i_code(prn), beidou::B1I_NH20);
}

std::vector<int8_t> code_bds_b2i(int prn) {
    // The ICD defines one generator for B1I and B2I; only the carrier differs.
    return to_vector(beidou::generate_b1i_code(prn));
}

std::vector<int8_t> code_bds_b3i(int prn) {
    return to_vector(beidou::generate_b3i_code(prn));
}

std::vector<int8_t> code_bds_b3i_nh(int prn) {
    return bake_secondary(beidou::generate_b3i_code(prn), beidou::B3I_NH20);
}

std::vector<int8_t> code_bds_b2a_p(int prn) {
    return to_vector(beidou::generate_b2ap_code(prn));
}

std::vector<int8_t> code_bds_b2a_p_cs(int prn) {
    return bake_secondary(beidou::generate_b2ap_code(prn), beidou::b2ap_secondary(prn));
}

std::vector<int8_t> code_bds_b2a_d(int prn) {
    return to_vector(beidou::generate_b2ad_code(prn));
}

std::vector<int8_t> code_bds_b2a_d_cs(int prn) {
    return bake_secondary(beidou::generate_b2ad_code(prn), beidou::b2ad_secondary());
}

std::vector<int8_t> code_bds_b2b_i(int prn) {
    return to_vector(beidou::generate_b2bi_code(prn));
}

// BeiDou-3S: the B2a/B2b codes of beidou3sCode.hpp, and B3I without the G1 reset.

std::vector<int8_t> bds3s_code_bds_b2a_p(int prn) {
    return to_vector(beidou::generate_b2ap_3s_code(prn));
}

std::vector<int8_t> bds3s_code_bds_b2a_p_cs(int prn) {
    return bake_secondary(beidou::generate_b2ap_3s_code(prn), beidou::b2ap_secondary(prn));
}

std::vector<int8_t> bds3s_code_bds_b2a_d(int prn) {
    return to_vector(beidou::generate_b2ad_3s_code(prn));
}

std::vector<int8_t> bds3s_code_bds_b2a_d_cs(int prn) {
    return bake_secondary(beidou::generate_b2ad_3s_code(prn), beidou::b2ad_secondary());
}

std::vector<int8_t> bds3s_code_bds_b2b_i(int prn) {
    return to_vector(beidou::generate_b2bp_3s_code(prn));
}

std::vector<int8_t> bds3s_code_bds_b3i(int prn) {
    return to_vector(beidou::generate_b3i_code(prn, false));
}

std::vector<int8_t> bds3s_code_bds_b3i_nh(int prn) {
    return bake_secondary(beidou::generate_b3i_code(prn, false), beidou::B3I_NH20);
}

// ---- GLONASS ----

std::vector<int8_t> code_glo_l3oc_p(int prn) {
    return to_vector(glonass::generate_l3ocp_code(prn));
}

std::vector<int8_t> code_glo_l3oc_p_nh(int prn) {
    return bake_secondary(glonass::generate_l3ocp_code(prn), glonass::L3OC_NH10);
}

std::vector<int8_t> code_glo_l3oc_d(int prn) {
    return to_vector(glonass::generate_l3ocd_code(prn));
}

std::vector<int8_t> code_glo_l2of(int) {
    // FDMA: every satellite sends the same code, separated by carrier.
    return to_vector(glonass::ca_code());
}

std::vector<int8_t> code_glo_l2of_mc(int) {
    return bake_secondary(glonass::ca_code(), MANCHESTER_20);
}

// L1OF sends the L2OF code.
std::vector<int8_t> code_glo_l1of(int) {
    return to_vector(glonass::ca_code());
}

std::vector<int8_t> code_glo_l1of_mc(int) {
    return bake_secondary(glonass::ca_code(), MANCHESTER_20);
}

// Shared by every satellite, as L2OF's.
std::vector<int8_t> code_glo_l2p(int) {
    return glonass::p_code();
}

// The first millisecond of the shared P code.
std::vector<int8_t> code_glo_l2p_ms(int) {
    const auto& a = glonass::p_code();
    return std::vector<int8_t>(a.begin(), a.begin() + GLO_L2P_MS.code_length);
}

std::vector<int8_t> code_glo_l2oc_p(int prn) {
    // zeros in the data slots of the TDM stream
    return glonass::generate_l2ocp_code(prn);
}

std::vector<int8_t> code_glo_l2oc_p_oc(int prn) {
    return bake_secondary(glonass::generate_l2ocp_code(prn), glonass::L2OC_OC2);
}

// ---- GuoWang ----

std::vector<int8_t> code_gw_1202(int prn) {
    return guowang::generate_gw1202_frame(prn);
}

// ---- CentiSpace ----

// PRN = the B1I-family code's G2 shift + 1.
std::vector<int8_t> code_cs_1176(int prn) {
    return to_vector(beidou::generate_b1i_g2shift_code(prn - 1));
}

} // namespace gnss
