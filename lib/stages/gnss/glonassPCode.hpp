#ifndef GLONASS_P_CODE_HPP
#define GLONASS_P_CODE_HPP

#include <stdint.h>
#include <vector>

/**
 * GLONASS P ranging code: the high-accuracy FDMA signal on L1 and L2, in quadrature with C/A.
 *
 * Not in the ICD. Structure from G. Lennen, "The USSR's GLONASS P-Code: Determination and Initial
 * Results", ION GPS-89: 5.11 Mcps from a 25-stage maximal-length LFSR (x^25 + x^3 + 1), reset to
 * all ones every second, so the code is 5,110,000 chips of the m-sequence and 1 s long. Every
 * satellite transmits this one code; satellites are separated by carrier, as for C/A.
 *
 * Pinned on the sky (bladeRF, L2, GLONASS-M slots 4, 5, 14, 15, 16; 2026-12-03):
 *  - The sequence is s[n+25] = s[n+22] ^ s[n] from s[0..24] = 1: feedback from stages 3 and 25
 *    with stage 1 the input. The other reading, s[n+25] = s[n+3] ^ s[n], does not correlate.
 *  - The chip sent on the GLONASS second is s[15] (the output of stage 10), so chip 0 here is
 *    s[15]. Against B3I and L2C time, C/A epochs sit on the GLONASS ms to 0.2 us and P chip 0 on
 *    the second to 0.5 us. Starting the register 15 chips before the second would give the same
 *    code except the last 15 chips, which the sky cannot tell apart.
 *
 * Sign convention: logic 0 -> +1, as glonassCACode. glonass_p_code_check.py checks the code.
 */
namespace glonass {

constexpr long P_CODE_LENGTH = 5110000;
constexpr double P_CHIP_RATE_HZ = 5.11e6;

/// The P code as +-1 chips, shared by every satellite; generated on first use.
const std::vector<int8_t>& p_code();

} // namespace glonass

#endif
