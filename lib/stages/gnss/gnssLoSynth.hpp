/**
 * @file
 * @brief The LO the AD9361's fractional-N synthesizer actually lands on, and the carrier
 * correction it implies.
 *
 * f_LO = f_PFD (N_int + N_frac / 8388593) / D, D the power of two putting the VCO in 6-12 GHz,
 * N_frac rounded to the nearest step. At f_PFD 76.8 MHz, 1225 MHz lands 0.309945 Hz low. The
 * sample clock is exact, so every carrier sits that much higher in the samples than
 * carrier - nominal LO.
 *
 * The nominal LO stays the reference for the frequency grid (channel bins, whole-Hz offsets);
 * replica banks add lo_carrier_corr_hz() to their carrier, so a replica run at a model Doppler
 * matches the samples, phase 0 at sample 0. A carrier taken from a combiner's adr_cycles (the
 * received phase against the nominal LO, as pw_models.py feeds GnssPwDespread) already holds
 * the error and must not add it. Configured by a top-level block; without it the correction is
 * 0:
 * @code
 * lo_synth:
 *     input: /bladerf_input   # the stage whose `freq` (MHz) is the requested LO
 *     pfd_hz: 76.8e6
 * @endcode
 */
#ifndef GNSS_LO_SYNTH_HPP
#define GNSS_LO_SYNTH_HPP

#include "Config.hpp" // for Config

#include <cmath>     // for llround
#include <cstdint>   // for int64_t
#include <stdexcept> // for runtime_error
#include <string>    // for string

namespace gnss {

constexpr int64_t AD9361_FRACN_MODULUS = 8388593;

/// Actual minus requested LO, Hz, for the synthesizer word nearest @p requested_hz.
inline double fracn_lo_err_hz(int64_t requested_hz, int64_t pfd_hz) {
    const int64_t M = AD9361_FRACN_MODULUS;
    int64_t d = 2;
    while (d <= 128 && (double)requested_hz * d < 6e9)
        d *= 2;
    if (d > 128 || (double)requested_hz * d > 12e9 || pfd_hz <= 0)
        throw std::runtime_error("fracn_lo_err_hz: no VCO divider fits the requested LO");
    const int64_t vco = requested_hz * d;
    const int64_t n_int = vco / pfd_hz;
    const int64_t n_frac = (2 * (vco - n_int * pfd_hz) * M + pfd_hz) / (2 * pfd_hz);
    // pfd (n_int M + n_frac) / (M d) - requested, over one exact integer numerator.
    return (double)(pfd_hz * (n_int * M + n_frac) - requested_hz * M * d) / ((double)M * d);
}

/// The LO error for the `lo_synth` block visible from @p path, or 0 without one.
inline double lo_err_hz(kotekan::Config& config, const std::string& path) {
    const double pfd_hz = config.get_default<double>(path, "lo_synth/pfd_hz", 0.0);
    if (pfd_hz == 0.0)
        return 0.0;
    const double freq_mhz =
        config.get<double>(config.get<std::string>(path, "lo_synth/input"), "freq");
    return fracn_lo_err_hz(std::llround(freq_mhz * 1e6), std::llround(pfd_hz));
}

/// What a carrier NCO adds to carrier - nominal LO: +0.309945 Hz at 1225 MHz on a 76.8 MHz PFD.
inline double lo_carrier_corr_hz(kotekan::Config& config, const std::string& path) {
    return -lo_err_hz(config, path);
}

} // namespace gnss

#endif // GNSS_LO_SYNTH_HPP
