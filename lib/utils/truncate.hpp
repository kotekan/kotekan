#ifndef KOTEKAN_TRUNCATE_HPP
#define KOTEKAN_TRUNCATE_HPP

#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>

namespace truncate_detail {

// Keep only the exponent of 2 * err to get the first power of two above err.
// Double precision keeps the step and the scaled float in range.
inline double rounding_step(double err) {
    static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double) == 8);
    double step = 2.0 * err;
    if (!(step > 0.0) || !std::isfinite(step))
        return 0.0;
    std::uint64_t bits;
    std::memcpy(&bits, &step, sizeof bits);
    bits &= 0x7ff0000000000000ULL;
    std::memcpy(&step, &bits, sizeof bits);
    return step;
}

inline float round_to_step(float value, double step) {
    if (step == 0.0 || !std::isfinite(value))
        return value;
    const double rounded = std::nearbyint(value / step) * step;
    // Rounding up across a power of two can overflow float.
    return std::abs(rounded) > std::numeric_limits<float>::max() ? value
                                                                 : static_cast<float>(rounded);
}

} // namespace truncate_detail

/// Round integer beam sums to the nearest power-of-two grid, ties to even.
/// Double precision represents every int32 value and its scaled value exactly.
inline std::int32_t bit_truncate(std::int32_t value, std::int32_t err) {
    if (err <= 0)
        return value;
    const double step = truncate_detail::rounding_step(err);
    const double rounded = std::nearbyint(value / step) * step;
    if (rounded > std::numeric_limits<std::int32_t>::max())
        return value;
    return static_cast<std::int32_t>(rounded);
}

/**
 * @brief Round to a power-of-two grid with absolute error at most err.
 *
 * Requires the default rounding mode (nearest, ties to even). Nonpositive
 * or nonfinite tolerances and nonfinite values leave the input unchanged.
 */
inline float bit_truncate_float(float value, double err) {
    return truncate_detail::round_to_step(value, truncate_detail::rounding_step(err));
}

/// Apply the same absolute error limit to each component.
inline std::complex<float> bit_truncate_complex(std::complex<float> value, double err) {
    const double step = truncate_detail::rounding_step(err);
    return {truncate_detail::round_to_step(value.real(), step),
            truncate_detail::round_to_step(value.imag(), step)};
}

/// Return weight, or zero (no data) if it is negative or not finite.
inline float valid_weight_or_zero(float weight) {
    return weight > 0.0f && std::isfinite(weight) ? weight : 0.0f;
}

#endif
