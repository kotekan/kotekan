#ifndef GPS_P_CODE_HPP
#define GPS_P_CODE_HPP

#include <stdint.h>
#include <vector>

/**
 * GPS P code (IS-GPS-200, 3.3.2.2), by chip index in the week.
 *
 * P_i(n) = X1(n) xor X2(n - i), i = PRN 1..37, at 10.23 Mcps. X1 is X1A xor X1B and X2 is X2A
 * xor X2B, four 12-stage registers short-cycled to 4092 (X1A, X2A) and 4093 (X1B, X2B) chips.
 * An X1 epoch is 3750 X1A cycles, 15 345 000 chips (1.5 s); X1B runs 3749 cycles and holds its
 * last chip for the 343 chips left. X2 is the same pair held 37 chips longer, 15 345 037 chips,
 * so it precesses 37 chips an epoch against X1; before the week's first chip its output is the
 * held one. The week is 403 200 X1 epochs.
 *
 * Checked against the ICD's first 12 chips per PRN (4444, 4000, 4222, ... octal) and the X1A /
 * X1B end states. Not covered: the week's last X1 epoch, where the ICD holds X2A, X2B and X1B
 * (chip() there is this pattern continued, which is wrong for up to 1.5 s a week), and PRN
 * 38..63 (P_(i-37) a day late). The broadcast code is Y = P xor W; W is not public.
 *
 * Chips are logic values, 0 or 1.
 */
namespace gps_p {

constexpr int64_t X1_CHIPS = 15345000;
constexpr int64_t X2_CHIPS = 15345037;
constexpr int64_t WEEK_CHIPS = 403200 * X1_CHIPS;
constexpr double CHIP_RATE_HZ = 10.23e6;

/// X1 over one epoch, X1_CHIPS values.
std::vector<uint8_t> x1_chips();
/// X2 over one period, X2_CHIPS values; its last chip is the held one.
std::vector<uint8_t> x2_chips();

/// The two tables, built once.
struct Tables {
    std::vector<uint8_t> x1, x2;
    Tables() : x1(x1_chips()), x2(x2_chips()) {}

    /// P code chip @p n of the week (0 <= n < WEEK_CHIPS) for PRN @p prn (1..37).
    int chip(int prn, int64_t n) const {
        const int64_t m = n - prn;
        return x1[(size_t)(n % X1_CHIPS)] ^ (m < 0 ? x2.back() : x2[(size_t)(m % X2_CHIPS)]);
    }
};

} // namespace gps_p

#endif
