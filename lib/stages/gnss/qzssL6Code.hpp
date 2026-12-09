/**
 * @file
 * @brief QZSS L6 (L62) spreading-code generation (IS-QZSS-L6).
 *
 * L6 carries two codes, time-multiplexed chip by chip into a 5.115 Mcps stream: Code 1 (L6D,
 * PRN 193..202) on the even chips and Code 2 (L6E, PRN 203..212) on the odd, each 10230 chips at
 * 2.5575 Mcps (4 ms). Both are code shift keyed: each 4 ms symbol is the code cyclically rotated
 * by N = 0..255 chips. Each code is a Kasami sequence: a 20-stage register
 * G(X) = X^20 + X^19 + X^16 + X^14 + 1 from the PRN's initial state, XOR a 10-stage register
 * G(X) = X^10 + X^9 + X^6 + X^5 + X^4 + X^3 + 1 from all ones, reset every 10230 chips. No kotekan
 * dependencies.
 */

#ifndef QZSS_L6_CODE_HPP
#define QZSS_L6_CODE_HPP

#include <cstdint> // for int8_t, uint32_t
#include <vector>  // for vector

namespace qzss {

constexpr int L6_CODE_LENGTH = 10230; ///< chips per code (4 ms @ 2.5575 Mcps)
constexpr int L6_PRN_MIN = 193;       ///< L6D: 193..202; L6E: 203..212
constexpr int L6_PRN_MAX = 212;
constexpr int L6E_PRN_MIN = 203; ///< the first L6E (Code 2) PRN

/**
 * @brief Generate the L6 code for a PRN as bipolar +1 / -1.
 * @param prn  193..202 (L6D) or 203..212 (L6E).
 * @returns    length-10230 vector of int8_t (chip 0 -> +1, 1 -> -1).
 * @throws std::out_of_range if @p prn is outside 193..212.
 */
std::vector<int8_t> generate_l6_code(int prn);

/**
 * @brief The 20-stage register's state after 10229 shifts from the PRN's initial state, as the
 *        IS tabulates it (bit k of the number is stage k + 1), for checking the generator.
 * @throws std::out_of_range if @p prn is outside 193..212.
 */
uint32_t l6_end_state(int prn);

} // namespace qzss

#endif // QZSS_L6_CODE_HPP
