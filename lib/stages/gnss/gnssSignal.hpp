/**
 * @file
 * @brief GNSS signal descriptors: the per-signal constants the replica, search and tracking
 *        code read.
 *
 * A @ref SignalDescriptor holds what differs between signals (carrier, chip rate, code length
 * and period, modulation, secondary code, PRN range) so the DSP core stays generic. Each
 * descriptor also names its code function, which builds a PRN's chips from the signal's code
 * generator (gpsCACode, galileoE5aCode, ...), and carries a fixed numeric id (SignalId).
 */

#ifndef GNSS_SIGNAL_HPP
#define GNSS_SIGNAL_HPP

#include "gpsCACode.hpp"  // for SBAS_PRN_MIN, SBAS_PRN_MAX
#include "gpsL5Code.hpp"  // for QZSS_PRN_MIN, QZSS_PRN_MAX
#include "qzssL6Code.hpp" // for L6E_PRN_MIN, L6_PRN_MAX

#include <cstdint>  // for int8_t, uint16_t
#include <iterator> // for size
#include <string>   // for string
#include <vector>   // for vector

namespace gnss {

/// Modulation type of the spreading waveform.
enum class Modulation {
    BPSK, ///< plain bi-phase code (GPS L1 C/A, L2C, BeiDou B1I, ...)
    BOC,  ///< binary offset carrier: code x square-wave subcarrier (L1C, E1, ...)
};

/// Fixed numeric id of each signal: the index in ALL_SIGNALS. Append new signals at the end and
/// never renumber, so an id keeps its meaning across builds.
enum class SignalId : uint16_t {
    GPS_L1CA = 0,
    GPS_L1C_P = 1,
    GPS_L2C_CM = 2,
    GPS_L2C_CL = 3,
    GPS_L5_I = 4,
    GPS_L5_Q = 5,
    GPS_L5_Q_NH = 6,
    GAL_E1C = 7,
    GAL_E1B = 8,
    BDS_B1C_P = 9,
    BDS_B1C_D = 10,
    GAL_E5A_Q = 11,
    GAL_E5A_Q_CS = 12,
    GAL_E5A_I = 13,
    GAL_E5B_Q_CS = 14,
    BDS_B2A_P = 15,
    BDS_B2A_P_CS = 16,
    BDS_B2A_D = 17,
    BDS_B2B_I = 18,
    GAL_E5B_Q = 19,
    GAL_E5B_I = 20,
    GPS_L1C_D = 21,
    GAL_E6_C = 22,
    GAL_E6_B = 23,
    BDS_B1I = 24,
    BDS_B3I = 25,
    BDS_B3I_NH = 26,
    BDS_B2I = 27,
    GLO_L3OC_P = 28,
    GLO_L3OC_D = 29,
    GLO_L2OF = 30,
    GLO_L2OC_P = 31,
    GAL_E6_C_CS = 32,
    GLO_L3OC_P_NH = 33,
    GLO_L2OC_P_OC = 34,
    SBAS_L5_I = 35,
    SBAS_L5_I_MC = 36,
    GLO_L2OF_MC = 37,
    GW_1202 = 38,
    CS_1176 = 39,
    BDS_B1I_NH = 40,
    GPS_L1CA_BIT = 41,
    SBAS_L1 = 42,
    SBAS_L1_SYM = 43,
    GAL_E1C_CS = 44,
    GPS_L5_I_NH = 45,
    GAL_E5A_I_CS = 46,
    BDS_B2A_D_CS = 47,
    GAL_E5B_I_CS = 48,
    QZSS_L5_Q = 49,
    QZSS_L5_Q_NH = 50,
    QZSS_L2C_CM = 51,
    QZSS_L2C_CL = 52,
    GLO_L2P = 53,
    GLO_L2P_MS = 54,
    GLO_L1OF = 55,
    GLO_L1OF_MC = 56,
    QZSS_L6D = 57,
    QZSS_L6E = 58,
    GPS_L2PW = 59,
    GPS_L2PW_SEG = 60,
};

/// Code functions: the chips (+1/-1, 0 in an empty TDM slot) of one code period of a PRN, at the
/// component chip rate. The *_NH, *_CS, *_OC, *_MC, *_BIT and *_SYM signals return the code with
/// their secondary tiled in. The bds3s_code_* functions give the BeiDou-3S code (beidou3sCode.hpp)
/// of the signals that have one. A PRN the generator has no code for throws. Defined in
/// gnssSignal.cpp.
std::vector<int8_t> code_gps_l1ca(int prn);
std::vector<int8_t> code_gps_l1c_p(int prn);
std::vector<int8_t> code_gps_l2c_cm(int prn);
std::vector<int8_t> code_gps_l2c_cl(int prn);
std::vector<int8_t> code_gps_l5_i(int prn);
std::vector<int8_t> code_gps_l5_q(int prn);
std::vector<int8_t> code_gps_l5_q_nh(int prn);
std::vector<int8_t> code_gal_e1c(int prn);
std::vector<int8_t> code_gal_e1b(int prn);
std::vector<int8_t> code_bds_b1c_p(int prn);
std::vector<int8_t> code_bds_b1c_d(int prn);
std::vector<int8_t> code_gal_e5a_q(int prn);
std::vector<int8_t> code_gal_e5a_q_cs(int prn);
std::vector<int8_t> code_gal_e5a_i(int prn);
std::vector<int8_t> code_gal_e5b_q_cs(int prn);
std::vector<int8_t> code_bds_b2a_p(int prn);
std::vector<int8_t> code_bds_b2a_p_cs(int prn);
std::vector<int8_t> code_bds_b2a_d(int prn);
std::vector<int8_t> code_bds_b2b_i(int prn);
std::vector<int8_t> code_gal_e5b_q(int prn);
std::vector<int8_t> code_gal_e5b_i(int prn);
std::vector<int8_t> code_gps_l1c_d(int prn);
std::vector<int8_t> code_gal_e6_c(int prn);
std::vector<int8_t> code_gal_e6_b(int prn);
std::vector<int8_t> code_bds_b1i(int prn);
std::vector<int8_t> code_bds_b3i(int prn);
std::vector<int8_t> code_bds_b3i_nh(int prn);
std::vector<int8_t> code_bds_b2i(int prn);
std::vector<int8_t> code_glo_l3oc_p(int prn);
std::vector<int8_t> code_glo_l3oc_d(int prn);
std::vector<int8_t> code_glo_l2of(int prn);
std::vector<int8_t> code_glo_l2oc_p(int prn);
std::vector<int8_t> code_gal_e6_c_cs(int prn);
std::vector<int8_t> code_glo_l3oc_p_nh(int prn);
std::vector<int8_t> code_glo_l2oc_p_oc(int prn);
std::vector<int8_t> code_sbas_l5_i(int prn);
std::vector<int8_t> code_sbas_l5_i_mc(int prn);
std::vector<int8_t> code_glo_l2of_mc(int prn);
std::vector<int8_t> code_gw_1202(int prn);
std::vector<int8_t> code_cs_1176(int prn);
std::vector<int8_t> code_bds_b1i_nh(int prn);
std::vector<int8_t> code_gps_l1ca_bit(int prn);
std::vector<int8_t> code_sbas_l1(int prn);
std::vector<int8_t> code_sbas_l1_sym(int prn);
std::vector<int8_t> code_gal_e1c_cs(int prn);
std::vector<int8_t> code_gps_l5_i_nh(int prn);
std::vector<int8_t> code_gal_e5a_i_cs(int prn);
std::vector<int8_t> code_bds_b2a_d_cs(int prn);
std::vector<int8_t> code_gal_e5b_i_cs(int prn);
std::vector<int8_t> code_qzss_l5_q(int prn);
std::vector<int8_t> code_qzss_l5_q_nh(int prn);
std::vector<int8_t> code_qzss_l2c_cm(int prn);
std::vector<int8_t> code_qzss_l2c_cl(int prn);
std::vector<int8_t> code_glo_l2p(int prn);
std::vector<int8_t> code_glo_l2p_ms(int prn);
std::vector<int8_t> code_glo_l1of(int prn);
std::vector<int8_t> code_glo_l1of_mc(int prn);
std::vector<int8_t> code_qzss_l6d(int prn);
std::vector<int8_t> code_qzss_l6e(int prn);
std::vector<int8_t> code_gps_l2pw(int prn);
std::vector<int8_t> code_gps_l2pw_seg(int prn);
std::vector<int8_t> bds3s_code_bds_b2a_p(int prn);
std::vector<int8_t> bds3s_code_bds_b2a_p_cs(int prn);
std::vector<int8_t> bds3s_code_bds_b2a_d(int prn);
std::vector<int8_t> bds3s_code_bds_b2b_i(int prn);
std::vector<int8_t> bds3s_code_bds_b3i(int prn);
std::vector<int8_t> bds3s_code_bds_b3i_nh(int prn);
std::vector<int8_t> bds3s_code_bds_b2a_d_cs(int prn);

/// Signal-specific parameters: public spec constants, the PRN range, and the functions that build a
/// PRN's chips from the signal's code generator. ChannelizedReplicaBank (the bank) expands the
/// chips for TDM and BOC signals.
struct SignalDescriptor {
    SignalId id;          ///< index in ALL_SIGNALS
    const char* name;     ///< e.g. "GPS_L1CA", "GPS_L2C_CL"
    double carrier_hz;    ///< nominal sky carrier
    double chip_rate_hz;  ///< chip rate of the code table, before the bank's TDM/BOC expansion
    long code_length;     ///< chips in one code period, before the bank's TDM/BOC expansion
    double code_period_s; ///< code period

    Modulation mod; ///< BPSK or BOC
    int boc_m;      ///< BOC subcarrier order (subcarrier = boc_m * 1.023 MHz); 0 if BPSK
    int boc_n;      ///< BOC code order (code = boc_n * 1.023 Mcps); 0 if BPSK

    int secondary_length; ///< secondary (overlay) length in primary periods; 0 if none or tiled
                          ///< into the code. The bank applies a shared overlay only for signals
                          ///< it lists by name; per-PRN overlays are tiled into the *_CS codes.
                          ///< overlay_registry_check() compares the combiner's gnssOverlay.hpp
                          ///< rows (shared overlays under a data component) against this field.

    bool time_multiplexed; ///< component chip-interleaved with a sibling (L2C CM/CL)
    int tdm_phase;         ///< which combined-chip parity carries this code (0=even, 1=odd);
                           ///< only meaningful when time_multiplexed

    /// PRNs /set_prns takes. SBAS signals take 120..158, the SBAS rows of the C/A and L5 code
    /// tables, and QZSS signals 193..202, the QZSS rows of the L5 and L2C tables (their other rows
    /// are GPS satellites); QZSS L6 has two codes, L6D 193..202 and L6E 203..212. GW_1202 and
    /// CS_1176 number their satellites by G2 phase, 1..2047. The others take 1..63, BeiDou's range
    /// and the widest GNSS table; a PRN outside a narrower generator's range is refused when the
    /// swap applies.
    int min_prn;
    int max_prn;                                ///< see min_prn
    std::vector<int8_t> (*code)(int prn);       ///< this signal's code function
    std::vector<int8_t> (*bds3s_code)(int prn); ///< its BeiDou-3S code; nullptr if it has none
};

// ---- Known descriptors ----
// Descriptors suffixed _NH, _CS or _OC have the secondary code tiled into the code table: the code
// period becomes the overlay period, secondary_length is 0, and a code phase includes the
// overlay phase. Trackers use them because a CHORD record (2048 hops, 10.49 ms) spans several
// primary periods, which add coherently only with the overlay signs applied; a record then
// straddles at most one code-period boundary, as the P_HEAD row assumes. The search uses the
// plain descriptor.
//
// gnss_broker/signals.py reads these initializers by regex: keep the name and the next four
// fields as plain literals in this order, and keep comments inside an initializer short
// (signals.py looks for secondary_length within 400 characters of the code period).

/// GPS L1 C/A (1575.42 MHz). Code: gpsCACode (IS-GPS-200 G2 tap table).
inline constexpr SignalDescriptor GPS_L1CA = {
    SignalId::GPS_L1CA,
    "GPS_L1CA",
    1575.42e6,
    1.023e6,
    1023,
    1e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_gps_l1ca,
    /*bds3s_code=*/nullptr,
};

/// GPS L1 C/A tiled to one 50 bps LNAV bit: twenty identical periods, one 20460-chip, 20 ms
/// code, as GLO_L2OF_MC tiles its bit. L1 C/A has no secondary, so the replica is the bare
/// code's; the tiling moves the period boundary to the bit edge. A 10.49 ms record then holds at
/// most one boundary, where bare GPS_L1CA would hold ten, and the data sign can flip only there.
/// Bit edges fall on GPS time mod 20 ms. The tracker code of the gps_l1ca chain; the broker pairs
/// it with GPS_L1CA (gnss_broker/signals.py).
inline constexpr SignalDescriptor GPS_L1CA_BIT = {
    SignalId::GPS_L1CA_BIT,
    "GPS_L1CA_BIT",
    1575.42e6,
    1.023e6,
    20460,
    20e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_gps_l1ca_bit,
    /*bds3s_code=*/nullptr,
};

/// GPS L1C-P (1575.42 MHz), the dataless pilot: 10230-chip Weil code at 1.023 Mcps (10 ms),
/// BOC(1,1). The per-PRN 1800-chip L1CO overlay (18 s, generate_l1co_code) is not applied: no
/// tiled descriptor carries it. Code: gpsL1CCode (Legendre + Weil + 7-chip insertion).
inline constexpr SignalDescriptor GPS_L1C_P = {
    SignalId::GPS_L1C_P,
    "GPS_L1C_P",
    1575.42e6,
    1.023e6,
    10230,
    10e-3,
    Modulation::BOC,
    1,
    1, // BOC(1,1)
    /*secondary_length=*/1800,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_gps_l1c_p,
    /*bds3s_code=*/nullptr,
};

/// GPS L1C-D (1575.42 MHz), the L1C data channel carrying CNAV-2: same 10230-chip BOC(1,1)
/// primary at 10 ms as L1C-P (its own Weil code), no secondary of its own. CNAV-2 is 50 bps
/// through rate-1/2 LDPC = 100 sps, one symbol per code period. Code-synchronous with L1C-P.
/// Decoder: gps_cnav2.py. Code: gpsL1CCode generate_l1cd_code().
inline constexpr SignalDescriptor GPS_L1C_D = {
    SignalId::GPS_L1C_D,
    "GPS_L1C_D",
    1575.42e6,
    1.023e6,
    10230,
    10e-3,
    Modulation::BOC,
    1,
    1, // BOC(1,1)
    /*secondary_length=*/0,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_gps_l1c_d,
    /*bds3s_code=*/nullptr,
};

/// GPS L2C CM (1227.6 MHz), the data component: 10230 chips at 511.5 kcps (20 ms),
/// interleaved with CL on the even chips of a 1.023 Mcps stream; carries CNAV (25 bps through
/// rate-1/2 FEC = 50 sps). Code: gpsL2CCode (27-stage LFSR, CM initial states).
inline constexpr SignalDescriptor GPS_L2C_CM = {
    SignalId::GPS_L2C_CM,
    "GPS_L2C_CM",
    1227.6e6,
    511.5e3,
    10230,
    20e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/true,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_gps_l2c_cm,
    /*bds3s_code=*/nullptr,
};

/// GPS L2C CL (1227.6 MHz), the dataless pilot: 767250 chips at 511.5 kcps (1.5 s) on the odd
/// chips of the interleaved stream. Acquisition is time-assisted: the 1.5 s period is too long
/// to search blind. Code: gpsL2CCode (27-stage LFSR, CL initial states).
inline constexpr SignalDescriptor GPS_L2C_CL = {
    SignalId::GPS_L2C_CL,
    "GPS_L2C_CL",
    1227.6e6,
    511.5e3,
    767250,
    1.5,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/true,
    /*tdm_phase=*/1,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_gps_l2c_cl,
    /*bds3s_code=*/nullptr,
};

/// GPS L2 P(Y) (1227.6 MHz), semi-codeless: the replica is P times the W bits an independent
/// receiver measured (gnssPwCode.hpp), so its code is not a fixed table. The chain tracks it as
/// the 1.5 s X1 epoch, 15 345 000 chips at 10.23 Mcps, in step with L2C's CL; which of the
/// week's epochs a record is in comes from coarse time, and the record's chips are written into
/// the table before each synthesis (GnssCudaDespread::write_code_span). The bank's own table is
/// zeros: a slot whose W dumps have not arrived has no replica. Code: gpsPCode, PRN 1..37.
inline constexpr SignalDescriptor GPS_L2PW = {
    SignalId::GPS_L2PW,
    "GPS_L2PW",
    1227.6e6,
    10.23e6,
    15345000,
    1.5,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_gps_l2pw,
    /*bds3s_code=*/nullptr,
};

/// GPS L2 P(Y)'s 20 ms segment, the broker's primary for the gps_l2pw pair as GPS_L2C_CM is
/// gps_l2c's: 204600 chips, 75 to the X1 epoch. The broker keeps the chain's clock mod this
/// and places the segment in the epoch from absolute time. No node despreads it (the table is
/// zeros, as GPS_L2PW's).
inline constexpr SignalDescriptor GPS_L2PW_SEG = {
    SignalId::GPS_L2PW_SEG,
    "GPS_L2PW_SEG",
    1227.6e6,
    10.23e6,
    204600,
    20e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/75,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_gps_l2pw_seg,
    /*bds3s_code=*/nullptr,
};

/// GPS L5 I5 (1176.45 MHz), the data component (CNAV): 10230 chips at 10.23 Mcps (1 ms), with
/// the shared NH10 overlay (10 ms). Code: gpsL5Code (XA x per-PRN-shifted XB).
inline constexpr SignalDescriptor GPS_L5_I = {
    SignalId::GPS_L5_I,
    "GPS_L5_I",
    1176.45e6,
    10.23e6,
    10230,
    1e-3,
    Modulation::BPSK,
    0,
    0,
    // L5 CNAV is 50 bps through rate-1/2 FEC = 100 sps: a 10 ms symbol, exactly one NH10
    // period. A nav-bit wipe over 20 ms would straddle two symbols.
    /*secondary_length=*/10,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_gps_l5_i,
    /*bds3s_code=*/nullptr,
};

/// GPS L5 Q5 (1176.45 MHz), the dataless pilot: the same 1 ms primary construction as I5
/// (a different XB advance) with the shared NH20 overlay (20 ms).
inline constexpr SignalDescriptor GPS_L5_Q = {
    SignalId::GPS_L5_Q,
    "GPS_L5_Q",
    1176.45e6,
    10.23e6,
    10230,
    1e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/20,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_gps_l5_q,
    /*bds3s_code=*/nullptr,
};

/// GPS L5 Q5 with NH20 tiled into the code: one 204600-chip, 20 ms code. Without the overlay in
/// the table, the ~10 NH20 chips a CHORD record spans largely cancel. The NH20 phase follows
/// from GPS time, since the overlay is locked to the satellite's code periods.
inline constexpr SignalDescriptor GPS_L5_Q_NH = {
    SignalId::GPS_L5_Q_NH,
    "GPS_L5_Q_NH",
    1176.45e6,
    10.23e6,
    204600,
    20e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_gps_l5_q_nh,
    /*bds3s_code=*/nullptr,
};

/// GPS L5 I5 with NH10 tiled into the code: one 102300-chip, 10 ms code, one CNAV symbol. What
/// remains in each record is the symbol's sign, which flips only at this code's period boundary.
/// I5 and Q5 are code-synchronous, so a seed in GPS_L5_Q_NH's 204600-chip space places it.
inline constexpr SignalDescriptor GPS_L5_I_NH = {
    SignalId::GPS_L5_I_NH,
    "GPS_L5_I_NH",
    1176.45e6,
    10.23e6,
    102300,
    10e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_gps_l5_i_nh,
    /*bds3s_code=*/nullptr,
};

/// QZSS L5 Q5 (1176.45 MHz), the dataless pilot of the QZSS satellites (PRNs 193..202): the
/// GPS L5 structure (IS-QZSS-PNT), so GPS_L5_Q's numbers and NH20 on the QZSS rows of gpsL5Code.
/// A descriptor of its own: a chain's tag and the broker's constellation come from the name.
inline constexpr SignalDescriptor QZSS_L5_Q = {
    SignalId::QZSS_L5_Q,
    "QZSS_L5_Q",
    1176.45e6,
    10.23e6,
    10230,
    1e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/20,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/gps::QZSS_PRN_MIN,
    /*max_prn=*/gps::QZSS_PRN_MAX,
    /*code=*/code_qzss_l5_q,
    /*bds3s_code=*/nullptr,
};

/// QZSS L5 Q5 with NH20 tiled into the code, as GPS_L5_Q_NH: one 204600-chip, 20 ms code. The
/// tracker code of the qzss_l5 chain; the broker pairs it with QZSS_L5_Q (gnss_broker/signals.py).
inline constexpr SignalDescriptor QZSS_L5_Q_NH = {
    SignalId::QZSS_L5_Q_NH,
    "QZSS_L5_Q_NH",
    1176.45e6,
    10.23e6,
    204600,
    20e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/gps::QZSS_PRN_MIN,
    /*max_prn=*/gps::QZSS_PRN_MAX,
    /*code=*/code_qzss_l5_q_nh,
    /*bds3s_code=*/nullptr,
};

/// QZSS L2C CM (1227.6 MHz), the data component of the QZSS satellites that send L2C (PRNs
/// 193..202; IS-QZSS-PNT): GPS L2C's structure with QZSS initial states, so GPS_L2C_CM's
/// numbers. A descriptor of its own: a chain's tag and the broker's constellation come from the
/// name. Code: gpsL2CCode (the QZSS rows).
inline constexpr SignalDescriptor QZSS_L2C_CM = {
    SignalId::QZSS_L2C_CM,
    "QZSS_L2C_CM",
    1227.6e6,
    511.5e3,
    10230,
    20e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/true,
    /*tdm_phase=*/0,
    /*min_prn=*/gps::QZSS_PRN_MIN,
    /*max_prn=*/gps::QZSS_PRN_MAX,
    /*code=*/code_qzss_l2c_cm,
    /*bds3s_code=*/nullptr,
};

/// QZSS L2C CL (1227.6 MHz), the dataless pilot, as GPS_L2C_CL on the QZSS rows. The broker
/// pairs it with QZSS_L2C_CM as gps_l2c pairs the GPS two (gnss_broker/signals.py).
inline constexpr SignalDescriptor QZSS_L2C_CL = {
    SignalId::QZSS_L2C_CL,
    "QZSS_L2C_CL",
    1227.6e6,
    511.5e3,
    767250,
    1.5,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/true,
    /*tdm_phase=*/1,
    /*min_prn=*/gps::QZSS_PRN_MIN,
    /*max_prn=*/gps::QZSS_PRN_MAX,
    /*code=*/code_qzss_l2c_cl,
    /*bds3s_code=*/nullptr,
};

/// QZSS L6D (1278.75 MHz), Code 1 of L62: 10230 chips at 2.5575 Mcps (4 ms) on the even chips of
/// the 5.115 Mcps stream it shares with L6E. Code shift keyed, no pilot: each 4 ms symbol is the
/// code rotated by N = 0..255 chips, which a tracker takes as streamed values (set_nav_symbols).
/// Code: qzssL6Code (IS-QZSS-L6, Kasami).
inline constexpr SignalDescriptor QZSS_L6D = {
    SignalId::QZSS_L6D,
    "QZSS_L6D",
    1278.75e6,
    2.5575e6,
    10230,
    4e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/true,
    /*tdm_phase=*/0,
    /*min_prn=*/gps::QZSS_PRN_MIN,
    /*max_prn=*/gps::QZSS_PRN_MAX,
    /*code=*/code_qzss_l6d,
    /*bds3s_code=*/nullptr,
};

/// QZSS L6E (1278.75 MHz), Code 2 of L62 on the odd chips; otherwise as QZSS_L6D.
inline constexpr SignalDescriptor QZSS_L6E = {
    SignalId::QZSS_L6E,
    "QZSS_L6E",
    1278.75e6,
    2.5575e6,
    10230,
    4e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/true,
    /*tdm_phase=*/1,
    /*min_prn=*/qzss::L6E_PRN_MIN,
    /*max_prn=*/qzss::L6_PRN_MAX,
    /*code=*/code_qzss_l6e,
    /*bds3s_code=*/nullptr,
};

/// SBAS L5 (1176.45 MHz) of the WAAS/EGNOS/MSAS/GAGAN GEOs (PRNs 120..158): ONE in-phase BPSK(10)
/// component, data only, with no pilot. ICAO Annex 10 (DFMC SBAS, 3.7.3.4.6): 250 bps through
/// rate-1/2 FEC to 500 sps, each 2 ms symbol bi-binary (Manchester) encoded as two 1 ms halves
/// of opposite sign, on the I5 code of the GPS L5 family (gpsL5Code, the ICD's XB advance for the
/// SBAS PRNs). No Q5 is defined for SBAS, and receivers track it on I (IGS WILL00CAN logs
/// S31/S33/S35 as C5I at ~46 dB-Hz, 10-23). The Manchester pair is the secondary here (+1, -1;
/// 2 ms): a replica without it sums each symbol's two halves to zero.
inline constexpr SignalDescriptor SBAS_L5_I = {
    SignalId::SBAS_L5_I,
    "SBAS_L5_I",
    1176.45e6,
    10.23e6,
    10230,
    1e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/2,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/gps::SBAS_PRN_MIN,
    /*max_prn=*/gps::SBAS_PRN_MAX,
    /*code=*/code_sbas_l5_i,
    /*bds3s_code=*/nullptr,
};
/// SBAS L5 I with the Manchester pair tiled into the code: one 20460-chip, 2 ms code, i.e. one
/// data symbol, as GPS_L5_Q_NH tiles NH20. The data sign flips whole tiles, so a 2048-hop record
/// (~5 symbols) sums ~5 unknown signs: the E/P/L powers keep ~1/5 of a pilot's per-record power
/// (~7 dB), and the carrier walk comes from the combiner's squared record-to-record product,
/// which every chain uses. The pair's phase follows from the satellite's code periods; a
/// one-period slip pairs adjacent symbols instead and keeps nearly the same power.
inline constexpr SignalDescriptor SBAS_L5_I_MC = {
    SignalId::SBAS_L5_I_MC,
    "SBAS_L5_I_MC",
    1176.45e6,
    10.23e6,
    20460,
    2e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/gps::SBAS_PRN_MIN,
    /*max_prn=*/gps::SBAS_PRN_MAX,
    /*code=*/code_sbas_l5_i_mc,
    /*bds3s_code=*/nullptr,
};
/// SBAS L1 (1575.42 MHz) of the WAAS/EGNOS/MSAS/GAGAN GEOs (PRNs 120..158): the C/A code family
/// (gpsCACode, the SBAS PRNs' G2 delays) at 1.023 Mcps, data only, no secondary. 250 bps
/// through rate-1/2 FEC to 500 sps: one 2 ms symbol per two code periods.
inline constexpr SignalDescriptor SBAS_L1 = {
    SignalId::SBAS_L1,
    "SBAS_L1",
    1575.42e6,
    1.023e6,
    1023,
    1e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/gps::SBAS_PRN_MIN,
    /*max_prn=*/gps::SBAS_PRN_MAX,
    /*code=*/code_sbas_l1,
    /*bds3s_code=*/nullptr,
};
/// SBAS L1 tiled to one 500 sps symbol: two identical C/A periods, one 2046-chip, 2 ms code, as
/// GPS_L1CA_BIT tiles its LNAV bit. The replica is the bare code's; the period boundary moves to
/// the symbol edge, placed from absolute time. A 10.49 ms record sums ~5 unknown symbol signs, as
/// SBAS_L5_I_MC's does, and a one-period slip keeps nearly the same power. The tracker code of
/// the sbas_l1 chain; the broker pairs it with SBAS_L1 (gnss_broker/signals.py).
inline constexpr SignalDescriptor SBAS_L1_SYM = {
    SignalId::SBAS_L1_SYM,
    "SBAS_L1_SYM",
    1575.42e6,
    1.023e6,
    2046,
    2e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/gps::SBAS_PRN_MIN,
    /*max_prn=*/gps::SBAS_PRN_MAX,
    /*code=*/code_sbas_l1_sym,
    /*bds3s_code=*/nullptr,
};
/// Galileo E1-C (1575.42 MHz, the GPS L1 carrier), the OS dataless pilot: 4092-chip memory
/// code at 1.023 Mcps (4 ms). Transmitted CBOC(6,1,1/11) and modelled as BOC(1,1), which loses
/// ~0.4 dB. Shared CS25 secondary (100 ms). Code: galileoE1Code (ICD Annex C tables).
inline constexpr SignalDescriptor GAL_E1C = {
    SignalId::GAL_E1C,
    "GAL_E1C",
    1575.42e6,
    1.023e6,
    4092,
    4e-3,
    Modulation::BOC,
    1,
    1, // BOC(1,1)
    /*secondary_length=*/25,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_gal_e1c,
    /*bds3s_code=*/nullptr,
};

/// Galileo E1-C with the shared CS25 tiled into the code: one 102300-chip, 100 ms BOC(1,1) code,
/// as GAL_E5A_Q_CS tiles CS100. The CS25 phase follows from Galileo system time and the broker
/// places it from absolute time. The tracker code of the gal_e1c chain; the broker pairs it with
/// GAL_E1C (gnss_broker/signals.py).
inline constexpr SignalDescriptor GAL_E1C_CS = {
    SignalId::GAL_E1C_CS,
    "GAL_E1C_CS",
    1575.42e6,
    1.023e6,
    102300,
    100e-3,
    Modulation::BOC,
    1,
    1, // BOC(1,1)
    /*secondary_length=*/0,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_gal_e1c_cs,
    /*bds3s_code=*/nullptr,
};

/// Galileo E1-B (1575.42 MHz), the OS data component (I/NAV, 250 sps: one 4 ms symbol per code
/// period). Same geometry as E1-C, no secondary code.
inline constexpr SignalDescriptor GAL_E1B = {
    SignalId::GAL_E1B,
    "GAL_E1B",
    1575.42e6,
    1.023e6,
    4092,
    4e-3,
    Modulation::BOC,
    1,
    1, // BOC(1,1)
    /*secondary_length=*/0,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_gal_e1b,
    /*bds3s_code=*/nullptr,
};

/// BeiDou-3 B1C pilot (1575.42 MHz, the GPS L1 carrier): 10230-chip Weil code at 1.023 Mcps
/// (10 ms). Transmitted QMBOC(6,1,4/33) and modelled as BOC(1,1), which loses the 4/33 of pilot
/// power in the quadrature BOC(6,1) term (~0.6 dB). The per-PRN 1800-chip overlay
/// (generate_b1cp_secondary) is not applied: no tiled descriptor carries it. BDS-3 only. Code:
/// beidouB1CCode (Legendre/Weil).
inline constexpr SignalDescriptor BDS_B1C_P = {
    SignalId::BDS_B1C_P,
    "BDS_B1C_P",
    1575.42e6,
    1.023e6,
    10230,
    10e-3,
    Modulation::BOC,
    1,
    1, // BOC(1,1)
    /*secondary_length=*/1800,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_bds_b1c_p,
    /*bds3s_code=*/nullptr,
};

/// BeiDou-3 B1C data (1575.42 MHz), carrying B-CNAV1: same 10230-chip BOC(1,1) primary at
/// 10 ms (its own Weil tables), no secondary. B-CNAV1 is 50 bps through rate-1/2 LDPC = 100 sps,
/// one symbol per code period. Code-synchronous with B1C-P. Decoder: beidou_bcnav1.py.
inline constexpr SignalDescriptor BDS_B1C_D = {
    SignalId::BDS_B1C_D,
    "BDS_B1C_D",
    1575.42e6,
    1.023e6,
    10230,
    10e-3,
    Modulation::BOC,
    1,
    1, // BOC(1,1)
    /*secondary_length=*/0,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_bds_b1c_d,
    /*bds3s_code=*/nullptr,
};

/// Galileo E5a-Q (1176.45 MHz, the GPS L5 carrier), the E5a dataless pilot: 10230-chip primary
/// at 10.23 Mcps (1 ms, two 14-stage LFSRs), per-PRN CS100 secondary (100 ms).
/// Code: galileoE5aCode (PocketSDR-sourced tables).
inline constexpr SignalDescriptor GAL_E5A_Q = {
    SignalId::GAL_E5A_Q,
    "GAL_E5A_Q",
    1176.45e6,
    10.23e6,
    10230,
    1e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/100,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_gal_e5a_q,
    /*bds3s_code=*/nullptr,
};

/// Galileo E5a-Q with each PRN's CS100 tiled into the code: one 1023000-chip, 100 ms code that
/// differs per satellite. The CS100 phase follows from Galileo system time; the search cannot
/// find it, because per-PRN overlays are not in the bank's overlay slot, so nh_search on
/// GAL_E5A_Q has no effect. Trackers on this signal are seeded by the broker's dead reckoning
/// instead: broadcast ephemeris plus a receiver clock adopted from other chains.
inline constexpr SignalDescriptor GAL_E5A_Q_CS = {
    SignalId::GAL_E5A_Q_CS,
    "GAL_E5A_Q_CS",
    1176.45e6,
    10.23e6,
    1023000,
    100e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_gal_e5a_q_cs,
    /*bds3s_code=*/nullptr,
};

/// Galileo E5a-I (1176.45 MHz), the E5a data channel carrying F/NAV: same 10230-chip primary at
/// 1 ms (its own X2 start table), shared CS20 secondary. F/NAV is 25 bps through rate-1/2 FEC =
/// 50 sps, so CS20 spans exactly one 20 ms symbol. Code-synchronous with E5a-Q.
/// Decoder: galileo_fnav.py.
inline constexpr SignalDescriptor GAL_E5A_I = {
    SignalId::GAL_E5A_I,
    "GAL_E5A_I",
    1176.45e6,
    10.23e6,
    10230,
    1e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/20,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_gal_e5a_i,
    /*bds3s_code=*/nullptr,
};

/// Galileo E5a-I with the shared CS20 tiled into the code: one 204600-chip, 20 ms code, one
/// F/NAV symbol, as GPS_L5_I_NH tiles NH10 into I5. Its period divides GAL_E5A_Q_CS's, so the
/// pilot's seeds place it.
inline constexpr SignalDescriptor GAL_E5A_I_CS = {
    SignalId::GAL_E5A_I_CS,
    "GAL_E5A_I_CS",
    1176.45e6,
    10.23e6,
    204600,
    20e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_gal_e5a_i_cs,
    /*bds3s_code=*/nullptr,
};

/// BeiDou-3 B2a pilot (1176.45 MHz): 10230-chip primary at 10.23 Mcps (1 ms, two 13-stage
/// LFSRs), per-PRN 100-chip Weil-1021 secondary (100 ms). BDS-3 only.
/// Code: beidouB2aCode (PocketSDR-sourced tables).
inline constexpr SignalDescriptor BDS_B2A_P = {
    SignalId::BDS_B2A_P,
    "BDS_B2A_P",
    1176.45e6,
    10.23e6,
    10230,
    1e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/100,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_bds_b2a_p,
    /*bds3s_code=*/bds3s_code_bds_b2a_p,
};

/// BeiDou-3 B2a pilot with each PRN's secondary tiled into the code: one 1023000-chip, 100 ms
/// code, built and seeded as GAL_E5A_Q_CS; the secondary phase follows from BeiDou time.
inline constexpr SignalDescriptor BDS_B2A_P_CS = {
    SignalId::BDS_B2A_P_CS,
    "BDS_B2A_P_CS",
    1176.45e6,
    10.23e6,
    1023000,
    100e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_bds_b2a_p_cs,
    /*bds3s_code=*/bds3s_code_bds_b2a_p_cs,
};

/// BeiDou-3 B2a data (1176.45 MHz), carrying B-CNAV2: same 10230-chip primary at 1 ms (its own
/// generator polynomials), shared 5-chip secondary. B-CNAV2 is 100 bps through GF(64) LDPC =
/// 200 sps, so the secondary spans exactly one 5 ms symbol. Code-synchronous with B2a-P.
/// Decoder: beidou_bcnav2.py.
inline constexpr SignalDescriptor BDS_B2A_D = {
    SignalId::BDS_B2A_D,
    "BDS_B2A_D",
    1176.45e6,
    10.23e6,
    10230,
    1e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/5,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_bds_b2a_d,
    /*bds3s_code=*/bds3s_code_bds_b2a_d,
};

/// BeiDou-3 B2a data with the shared 5-chip secondary tiled into the code: one 51150-chip, 5 ms
/// code, one B-CNAV2 symbol, as GAL_E5A_I_CS. Its period divides BDS_B2A_P_CS's.
inline constexpr SignalDescriptor BDS_B2A_D_CS = {
    SignalId::BDS_B2A_D_CS,
    "BDS_B2A_D_CS",
    1176.45e6,
    10.23e6,
    51150,
    5e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_bds_b2a_d_cs,
    /*bds3s_code=*/bds3s_code_bds_b2a_d_cs,
};

/// BeiDou-3 B2b-I (1207.14 MHz), the open PPP-B2b data channel carrying B-CNAV3: 10230-chip
/// primary at 10.23 Mcps (1 ms) from two 13-stage LFSRs. There is no open pilot, so deep
/// integration needs a nav-bit wipe, as on GPS L1 C/A. B-CNAV3 is 1000 sps, one symbol per code
/// period, with no secondary. BDS-3 only. Code: beidouB2bCode (checked by b2b_code_check.py).
inline constexpr SignalDescriptor BDS_B2B_I = {
    SignalId::BDS_B2B_I,
    "BDS_B2B_I",
    1207.14e6,
    10.23e6,
    10230,
    1e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_bds_b2b_i,
    /*bds3s_code=*/bds3s_code_bds_b2b_i,
};

/// Galileo E5b-Q (1207.14 MHz, the BeiDou B2b carrier), the E5b dataless pilot: 10230-chip
/// primary at 10.23 Mcps (1 ms, two 14-stage LFSRs with the E5b polynomials), per-PRN CS100
/// secondary (100 ms). Code: galileoE5bCode (checked by e5b_code_check.py).
inline constexpr SignalDescriptor GAL_E5B_Q = {
    SignalId::GAL_E5B_Q,
    "GAL_E5B_Q",
    1207.14e6,
    10.23e6,
    10230,
    1e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/100,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_gal_e5b_q,
    /*bds3s_code=*/nullptr,
};

/// Galileo E5b-Q with each PRN's CS100 (galileo::e5bq_secondary) tiled into the code: one
/// 1023000-chip, 100 ms code, built and seeded as GAL_E5A_Q_CS.
inline constexpr SignalDescriptor GAL_E5B_Q_CS = {
    SignalId::GAL_E5B_Q_CS,
    "GAL_E5B_Q_CS",
    1207.14e6,
    10.23e6,
    1023000,
    100e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_gal_e5b_q_cs,
    /*bds3s_code=*/nullptr,
};

/// Galileo E5b-I (1207.14 MHz), the E5b data channel carrying I/NAV (the E1-B message): same
/// 10230-chip primary at 1 ms (its own X2 start table), shared CS4 secondary. I/NAV is 125 bps
/// through rate-1/2 FEC = 250 sps, so CS4 spans exactly one 4 ms symbol. Code-synchronous with
/// E5b-Q. Decoder: galileo_inav.py.
inline constexpr SignalDescriptor GAL_E5B_I = {
    SignalId::GAL_E5B_I,
    "GAL_E5B_I",
    1207.14e6,
    10.23e6,
    10230,
    1e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/4,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_gal_e5b_i,
    /*bds3s_code=*/nullptr,
};

/// Galileo E5b-I with the shared CS4 tiled into the code: one 40920-chip, 4 ms code, one I/NAV
/// symbol, as GAL_E5A_I_CS. Its period divides GAL_E5B_Q_CS's.
inline constexpr SignalDescriptor GAL_E5B_I_CS = {
    SignalId::GAL_E5B_I_CS,
    "GAL_E5B_I_CS",
    1207.14e6,
    10.23e6,
    40920,
    4e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_gal_e5b_i_cs,
    /*bds3s_code=*/nullptr,
};

/// Galileo E6-C (1278.75 MHz), the E6 dataless pilot: 5115-chip memory code at 5.115 Mcps
/// (1 ms), BPSK(5), with a per-PRN 100-chip secondary (100 ms), unlike E1-C's shared CS25.
/// Code: galileoE6Code (E6-B/C Codes Technical Note tables; checked by e6_code_check.py).
inline constexpr SignalDescriptor GAL_E6_C = {
    SignalId::GAL_E6_C,
    "GAL_E6_C",
    1278.75e6,
    5.115e6,
    5115,
    1e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/100,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_gal_e6_c,
    /*bds3s_code=*/nullptr,
};

/// Galileo E6-C with each PRN's 100-chip secondary tiled into the code: one 511500-chip, 100 ms
/// code, built and seeded as GAL_E5A_Q_CS.
inline constexpr SignalDescriptor GAL_E6_C_CS = {
    SignalId::GAL_E6_C_CS,
    "GAL_E6_C_CS",
    1278.75e6,
    5.115e6,
    511500,
    100e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_gal_e6_c_cs,
    /*bds3s_code=*/nullptr,
};

/// Galileo E6-B (1278.75 MHz), the E6 data channel carrying the High Accuracy Service (HAS)
/// message at 1000 sps: one symbol per code period and no secondary (the 100-chip secondary is
/// E6-C's). Code-synchronous with E6-C.
inline constexpr SignalDescriptor GAL_E6_B = {
    SignalId::GAL_E6_B,
    "GAL_E6_B",
    1278.75e6,
    5.115e6,
    5115,
    1e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_gal_e6_b,
    /*bds3s_code=*/nullptr,
};

/// BeiDou B1I (1561.098 MHz), broadcast by BDS-2 and BDS-3: 2046-chip Gold code at 2.046 Mcps
/// (1 ms), BPSK(2). Data only, so it is acquired directly and nav-wiped, as GPS L1 C/A. The
/// 50 bps D1 message is spread by a shared 20-chip NH secondary, one chip per code period, so a
/// symbol is 20 ms. Code: beidouB1ICode (checked by b1i_b3i_code_check.py).
inline constexpr SignalDescriptor BDS_B1I = {
    SignalId::BDS_B1I,
    "BDS_B1I",
    1561.098e6,
    2.046e6,
    2046,
    1e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/20,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_bds_b1i,
    /*bds3s_code=*/nullptr,
};

/// BeiDou B1I with the shared D1 NH20 tiled into the code: one 40920-chip, 20 ms code, built as
/// BDS_B3I_NH. What remains is the D1 nav sign, constant over each 20 ms code period. The GEO
/// satellites' D2 message has no NH, so this code serves the MEO and IGSO satellites. The tracker
/// code of the bds_b1i chain; the broker pairs it with BDS_B1I (gnss_broker/signals.py).
inline constexpr SignalDescriptor BDS_B1I_NH = {
    SignalId::BDS_B1I_NH,
    "BDS_B1I_NH",
    1561.098e6,
    2.046e6,
    40920,
    20e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_bds_b1i_nh,
    /*bds3s_code=*/nullptr,
};

/// BeiDou B3I (1268.52 MHz), carrying the same D1 message as B1I: 10230-chip code at
/// 10.23 Mcps (1 ms), BPSK(10), from two 13-stage LFSRs with G1 reset to all ones as the ICD
/// specifies. Data only, with B1I's shared NH20 and 20 ms symbol. Code: beidouB3ICode.
inline constexpr SignalDescriptor BDS_B3I = {
    SignalId::BDS_B3I,
    "BDS_B3I",
    1268.52e6,
    10.23e6,
    10230,
    1e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/20,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_bds_b3i,
    /*bds3s_code=*/bds3s_code_bds_b3i,
};

/// BeiDou B3I with the shared NH20 tiled into the code: one 204600-chip, 20 ms code, built as
/// GPS_L5_Q_NH. What remains is the D1 nav sign, constant over each 20 ms code period.
inline constexpr SignalDescriptor BDS_B3I_NH = {
    SignalId::BDS_B3I_NH,
    "BDS_B3I_NH",
    1268.52e6,
    10.23e6,
    204600,
    20e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_bds_b3i_nh,
    /*bds3s_code=*/bds3s_code_bds_b3i_nh,
};

/// BeiDou B2I (1207.14 MHz, the B2b and Galileo E5b centre), BDS-2's legacy second signal. It
/// uses B1I's ranging code (the ICD defines one generator for C_B1I and C_B2I), so only the
/// carrier and the broadcasting satellites differ: same 2046 chips at 2.046 Mcps (1 ms), D1
/// message and 20-chip NH. BDS-2 only; BDS-3 broadcasts B2a and B2b instead.
inline constexpr SignalDescriptor BDS_B2I = {
    SignalId::BDS_B2I,
    "BDS_B2I",
    1207.14e6,
    2.046e6,
    2046,
    1e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/20,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_bds_b2i,
    /*bds3s_code=*/nullptr,
};

/// GLONASS L3OC-p (1202.025 MHz), the dataless pilot of GLONASS's CDMA signal: 10230-chip code
/// at 10.23 Mcps (1 ms), BPSK(10), the same geometry as BDS_B2B_I and BDS_B3I. Shared NH10
/// secondary (10 ms). GLONASS-K satellites only. The PRN is the code index (1..63), which is not
/// assumed to equal the orbital slot (see glonassL3OCCode.hpp). Code: glonassL3OCCode.
inline constexpr SignalDescriptor GLO_L3OC_P = {
    SignalId::GLO_L3OC_P,
    "GLO_L3OC_P",
    1202.025e6,
    10.23e6,
    10230,
    1e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/10,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_glo_l3oc_p,
    /*bds3s_code=*/nullptr,
};

/// GLONASS L3OC-p with the shared NH10 tiled into the code: one 102300-chip, 10 ms code, built
/// as GPS_L5_Q_NH and BDS_B3I_NH (gnssChannelizedReplica.cpp), so a 10.5 ms record despreads
/// coherently instead of summing NH chips that largely cancel (NH10 sums to +2 of 10). The pilot
/// is dataless, so nothing remains above the 10 ms period. The tracker code of the glo_l3oc
/// chain; the broker pairs it with GLO_L3OC_P (gnss_broker/signals.py).
inline constexpr SignalDescriptor GLO_L3OC_P_NH = {
    SignalId::GLO_L3OC_P_NH,
    "GLO_L3OC_P_NH",
    1202.025e6,
    10.23e6,
    102300,
    10e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_glo_l3oc_p_nh,
    /*bds3s_code=*/nullptr,
};

/// GLONASS L3OC-d (1202.025 MHz), the data component beside L3OC-p: the CDMA navigation message
/// at 100 bps through rate-1/2 coding = 200 sps, spread by the shared 5-chip Barker secondary,
/// so a symbol is 5 ms (the BDS_B2A_D shape). Code-synchronous with L3OC-p.
inline constexpr SignalDescriptor GLO_L3OC_D = {
    SignalId::GLO_L3OC_D,
    "GLO_L3OC_D",
    1202.025e6,
    10.23e6,
    10230,
    1e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/5,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_glo_l3oc_d,
    /*bds3s_code=*/nullptr,
};

/// GLONASS L2OF (~1246 MHz), the legacy FDMA open signal and the only signal here whose
/// satellites are separated by frequency rather than code: one 511-chip m-sequence at 511 kcps
/// (1 ms), BPSK, shared by every satellite. Frequency channel k sits at 1246.0 + k*0.4375 MHz,
/// k = -7..+6 (a 5.69 MHz comb), so @c carrier_hz is the k = 0 centre and each satellite's
/// offset is set with ChannelizedReplicaBank::set_prn_freq_offsets() (GnssChannelizedSearch
/// config prn_freq_offset_hz). k is reassigned as satellites are replaced, so it must come from
/// broadcast ephemeris (read by gnss_ephemeris.glonass_freq_channels()), never a hardcoded table.
/// Data only: 50 bps Manchester-coded to 100 sps, so each 20 ms bit is a +-/-+ pair of 10 ms
/// symbols. There is no secondary; a wipe at the 10 ms symbol also removes the Manchester
/// structure. The PRN is the orbital slot (1..32); since the code is shared, only the carrier
/// offset depends on it. Code: glonassCACode (checked by glonass_ca_code_check.py).
inline constexpr SignalDescriptor GLO_L2OF = {
    SignalId::GLO_L2OF,
    "GLO_L2OF",
    1246.0e6,
    511e3,
    511,
    1e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_glo_l2of,
    /*bds3s_code=*/nullptr,
};

/// GLONASS L2OF with the 10 ms Manchester halves tiled into the code: twenty 1 ms periods, ten
/// +1 then ten -1, one 10220-chip, 20 ms code (one 50 bps data bit), as SBAS_L5_I_MC tiles its
/// pair. A 10.49 ms record holds at most one period boundary of this code, where bare GLO_L2OF
/// would hold ten, and the Manchester flip inside a bit is in the replica, so only the data sign
/// is unknown per record. The bit epoch is GLONASS time, a whole number of seconds from GPS time
/// (+3 h, leap seconds) plus tau_GPS, so the clock mod 20 ms places it. The 0.3 s time mark
/// ending each 2 s string is plain 10 ms symbols, not Manchester pairs; records over it lose
/// power. The per-satellite carrier offset is set as for GLO_L2OF.
inline constexpr SignalDescriptor GLO_L2OF_MC = {
    SignalId::GLO_L2OF_MC,
    "GLO_L2OF_MC",
    1246.0e6,
    511e3,
    10220,
    20e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_glo_l2of_mc,
    /*bds3s_code=*/nullptr,
};

/// GLONASS L1OF (~1602 MHz): GLO_L2OF's code and data on the L1 comb, frequency channel k at
/// 1602.0 + k*0.5625 MHz, k = -7..+6 (7.31 MHz), the per-satellite offset set as for GLO_L2OF.
/// At CHORD's 3200 MS/s the comb straddles the 1600 MHz Nyquist frequency: the channels k >= -3
/// arrive folded, in the second Nyquist zone (see Channelization). The Manchester halves of the
/// 20 ms bit are its secondary here, ten +1 periods then ten -1, so a search over the 20
/// alignments (GnssChannelizedSearch nh_search) integrates across them; the data sign of each
/// bit stays unknown.
inline constexpr SignalDescriptor GLO_L1OF = {
    SignalId::GLO_L1OF,
    "GLO_L1OF",
    1602.0e6,
    511e3,
    511,
    1e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/20,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_glo_l1of,
    /*bds3s_code=*/nullptr,
};

/// GLONASS L1OF with the Manchester halves tiled into the code, as GLO_L2OF_MC.
inline constexpr SignalDescriptor GLO_L1OF_MC = {
    SignalId::GLO_L1OF_MC,
    "GLO_L1OF_MC",
    1602.0e6,
    511e3,
    10220,
    20e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_glo_l1of_mc,
    /*bds3s_code=*/nullptr,
};

/// GLONASS L2OC-p (1248.06 MHz), the modernised CDMA pilot, 2.06 MHz above the L2OF k = 0
/// centre; GLONASS-K satellites only. Its base ranging code is L3OC-p's (glonassL2OCCode expands
/// generate_l3ocp_code()): each base chip becomes [0, 0, +chip, -chip], BOC(1,1) plus data/pilot
/// TDM, so the transmitted code is 40920 chips at 2.046 Mcps (20 ms) with half the chips zero.
/// The expansion is in the code table, so this is a plain BPSK descriptor at the expanded rate.
/// Shared 50-chip OC2 secondary, one chip per 20 ms period (1 s). Acquired by a blind
/// full-period search, like L2C CM. Code: glonassL2OCCode (checked by l2oc_code_check.py).
inline constexpr SignalDescriptor GLO_L2OC_P = {
    SignalId::GLO_L2OC_P,
    "GLO_L2OC_P",
    1248.06e6,
    2.046e6,
    40920,
    20e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/50,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_glo_l2oc_p,
    /*bds3s_code=*/nullptr,
};

/// GLONASS L2OC-p with the shared OC2 baked into the code: one 2,046,000-chip, 1 s code (50
/// periods of GLO_L2OC_P, each times its OC2 chip), built in gnssChannelizedReplica.cpp as
/// GLO_L3OC_P_NH is. A CHORD record (10.49 ms) straddles a 20 ms period boundary about half the
/// time and 24 of OC2's 50 boundaries flip sign, so the bare code loses up to the whole record
/// there and decorrelates from record to record; no combiner wipe can serve a record that is not
/// a code period. The ICD starts each OC2 period on a GLONASS second mark, which falls on a GPS
/// second (both scales are whole seconds from UTC), so the broker places the 1 s segment from
/// absolute time. The tracker code of the glo_l2oc chain; the broker pairs it with GLO_L2OC_P
/// (gnss_broker/signals.py).
inline constexpr SignalDescriptor GLO_L2OC_P_OC = {
    SignalId::GLO_L2OC_P_OC,
    "GLO_L2OC_P_OC",
    1248.06e6,
    2.046e6,
    2046000,
    1.0,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_glo_l2oc_p_oc,
    /*bds3s_code=*/nullptr,
};

/// The first millisecond of the GLONASS P code (5110 chips): the primary of the glo_l2p chain, not
/// a periodic code of its own. The broker keeps that chain's code phase and clock mod 1 ms, as it
/// keeps L2OF's mod one C/A period, and places the millisecond within the 1 s GLO_L2P code from
/// absolute time, as it places GLO_L2OC_P_OC's 20 ms period (long_code_segments 1000). The record
/// slot-2 argument is reduced mod 5110 chips (record_cp_mod_chips), so float32 keeps ~5e-4 chip
/// where the 5,110,000-chip phase would keep 0.5. Never searched alone.
inline constexpr SignalDescriptor GLO_L2P_MS = {
    SignalId::GLO_L2P_MS,
    "GLO_L2P_MS",
    1246.0e6,
    5.11e6,
    5110,
    1e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_glo_l2p_ms,
    /*bds3s_code=*/nullptr,
};

/// GLONASS L2 P (FDMA, the GLO_L2OF carriers), in quadrature with L2OF: one 5,110,000-chip code
/// at 5.11 Mcps, 1 s, shared by every satellite (glonassPCode; not in the ICD). Chip 0 is sent on
/// the GLONASS second, a whole number of seconds from GPS time as for GLO_L2OC_P_OC, so the broker
/// places it from absolute time and tau_n. The per-satellite carrier offset is set as for
/// GLO_L2OF. Some satellites carry 4 ms symbols on the 1 s grid (slots 4 and 5 on 2026-12-03),
/// others none: a 10.49 ms record of a data satellite keeps about a third of its power unless the
/// symbols are wiped, as for GW_1202. The mode is per satellite and can change, so tell it from
/// flips at the 4 ms boundaries, not from a table. A float32 code phase near 5.11 M chips
/// resolves only 0.5 chip.
inline constexpr SignalDescriptor GLO_L2P = {
    SignalId::GLO_L2P,
    "GLO_L2P",
    1246.0e6,
    5.11e6,
    5110000,
    1.0,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/63,
    /*code=*/code_glo_l2p,
    /*bds3s_code=*/nullptr,
};

/// GuoWang 1202.025 MHz (China's LEO broadband satellites, no ICD; docs/CHORD_BUGLIST.md #227):
/// BPSK at 2.046 Mcps in 2 ms, 4092-chip frames of a fixed 2046-chip code then 2046 data chips.
/// The replica zeroes the data half (guowang1202Code), so the code table is one frame. The data
/// sign (4 ms) is unknown and multiplies whole frames: a record keeps about a third of a pilot's
/// power, and the carrier walk comes from the combiner's squared record product (SBAS_L5_I_MC).
/// PRN = the satellite's G2' phase + 1, 1..2047 (max_prn). Code: guowang1202Code.
inline constexpr SignalDescriptor GW_1202 = {
    SignalId::GW_1202,
    "GW_1202",
    1202.025e6,
    2.046e6,
    4092,
    2e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/2047,
    /*code=*/code_gw_1202,
    /*bds3s_code=*/nullptr,
};

/// CentiSpace-1 Group 05 at 1176.45 MHz (Beijing Future Navigation's LEO augmentation
/// satellites, launched 2026; no public ICD): BPSK at 2.046 Mcps, 1 ms codes of the BeiDou B1I
/// Gold family, read off the sky by the gx10 on 2026-12-06. Each satellite sends two codes at one
/// code phase, in quadrature and within ~1 dB in power, with no data seen on either: each is
/// tracked as a pilot in its own slot. PRN = the code's G2 shift + 1, 1..2047 (max_prn), as
/// GW_1202 numbers its satellites. Code: beidouB1ICode generate_b1i_g2shift_code.
inline constexpr SignalDescriptor CS_1176 = {
    SignalId::CS_1176,
    "CS_1176",
    1176.45e6,
    2.046e6,
    2046,
    1e-3,
    Modulation::BPSK,
    0,
    0,
    /*secondary_length=*/0,
    /*time_multiplexed=*/false,
    /*tdm_phase=*/0,
    /*min_prn=*/1,
    /*max_prn=*/2047,
    /*code=*/code_cs_1176,
    /*bds3s_code=*/nullptr,
};

/// Every descriptor a config can name: signal_by_name searches this list, and the gnss interface
/// document (gnssInterface.hpp) lists it. A descriptor left out compiles, but a node whose config
/// names it cannot start; test_gnss_interface checks that every descriptor above is here.
inline constexpr const SignalDescriptor* ALL_SIGNALS[] = {
    &GPS_L1CA,     &GPS_L1C_P,   &GPS_L2C_CM,   &GPS_L2C_CL,    &GPS_L5_I,      &GPS_L5_Q,
    &GPS_L5_Q_NH,  &GAL_E1C,     &GAL_E1B,      &BDS_B1C_P,     &BDS_B1C_D,     &GAL_E5A_Q,
    &GAL_E5A_Q_CS, &GAL_E5A_I,   &GAL_E5B_Q_CS, &BDS_B2A_P,     &BDS_B2A_P_CS,  &BDS_B2A_D,
    &BDS_B2B_I,    &GAL_E5B_Q,   &GAL_E5B_I,    &GPS_L1C_D,     &GAL_E6_C,      &GAL_E6_B,
    &BDS_B1I,      &BDS_B3I,     &BDS_B3I_NH,   &BDS_B2I,       &GLO_L3OC_P,    &GLO_L3OC_D,
    &GLO_L2OF,     &GLO_L2OC_P,  &GAL_E6_C_CS,  &GLO_L3OC_P_NH, &GLO_L2OC_P_OC, &SBAS_L5_I,
    &SBAS_L5_I_MC, &GLO_L2OF_MC, &GW_1202,      &CS_1176,       &BDS_B1I_NH,    &GPS_L1CA_BIT,
    &SBAS_L1,      &SBAS_L1_SYM, &GAL_E1C_CS,   &GPS_L5_I_NH,   &GAL_E5A_I_CS,  &BDS_B2A_D_CS,
    &GAL_E5B_I_CS, &QZSS_L5_Q,   &QZSS_L5_Q_NH, &QZSS_L2C_CM,   &QZSS_L2C_CL,   &GLO_L2P,
    &GLO_L2P_MS,   &GLO_L1OF,    &GLO_L1OF_MC,  &QZSS_L6D,      &QZSS_L6E,      &GPS_L2PW,
    &GPS_L2PW_SEG};

/// Look up a descriptor by its @c name (the config string); nullptr if unknown.
inline const SignalDescriptor* signal_by_name(const std::string& name) {
    for (const SignalDescriptor* s : ALL_SIGNALS)
        if (name == s->name)
            return s;
    return nullptr;
}

/// Look up a descriptor by its id; nullptr if the id is out of range.
inline const SignalDescriptor* signal_by_id(SignalId id) {
    const auto i = static_cast<size_t>(id);
    return i < std::size(ALL_SIGNALS) ? ALL_SIGNALS[i] : nullptr;
}

/// Why /set_prns refuses @p want, one PRN per slot, on signal @p s, or "" if it takes it.
inline std::string prn_map_error(const SignalDescriptor& s, const std::vector<int>& want) {
    for (size_t i = 0; i < want.size(); ++i) {
        if (want[i] < s.min_prn || want[i] > s.max_prn)
            return "PRN " + std::to_string(want[i]) + " at slot " + std::to_string(i)
                   + " is outside " + std::to_string(s.min_prn) + ".." + std::to_string(s.max_prn);
        for (size_t j = 0; j < i; ++j)
            if (want[j] == want[i])
                // A duplicate would put one satellite in two slots, and the broker would fold
                // both copies into its per-satellite state as independent measurements.
                return "PRN " + std::to_string(want[i]) + " appears in slots " + std::to_string(j)
                       + " and " + std::to_string(i);
    }
    return "";
}

} // namespace gnss

#endif // GNSS_SIGNAL_HPP
