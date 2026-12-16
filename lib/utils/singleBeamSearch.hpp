/*****************************************
@file
@brief DM and width search on a single beam's per-channel normalised power.

The same search as the CHIME/FRB baseband pipeline's, so both find the same DM and width:
from the trigger DM, coarse to fine, the channels are lined up at trial DMs (each channel
starts at its own `time0_fpga`), summed over the band, and searched with sliding boxcars
(2.56 us to 10.5 ms) using a median/MAD noise estimate.
*****************************************/
#ifndef SINGLE_BEAM_SEARCH_HPP
#define SINGLE_BEAM_SEARCH_HPP

#include <cstdint> // for int64_t
#include <string>  // for string
#include <vector>  // for vector

namespace single_beam_search {

/// Dispersion constant, MHz^2 pc^-1 cm^3 s (the CHIME/FRB pipeline's value).
constexpr double K_DM = 4149.377593360996;

/// Samples per bin of the downsampled power used to locate the burst.
constexpr int64_t DOWNSAMPLE_FACTOR = 64;

/// Dispersion delay of `freq` relative to `ref` (both MHz), in seconds.
inline double dispersion_delay_s(double dm, double freq, double ref) {
    return K_DM * dm * (1.0 / (freq * freq) - 1.0 / (ref * ref));
}

/// Rows of equal length, row-major.
struct Matrix {
    int64_t rows = 0;
    int64_t cols = 0;
    std::vector<float> data;
    float* row(int64_t r) {
        return data.data() + r * cols;
    }
    const float* row(int64_t r) const {
        return data.data() + r * cols;
    }
};

struct WidthResult {
    int64_t width; ///< samples
    double snr;
    int64_t centre; ///< full-resolution sample of the reference channel
};

struct Result {
    double dm_start = 0;
    double dm_range = 0;
    double dm = 0;
    int64_t dm_trials = 0;
    int64_t best_width_samples = 0;
    double best_snr = 0;
    int64_t peak_sample = 0;
    std::vector<WidthResult> snr_vs_width;
    bool ok = false; ///< false if there was nothing to search
};

/// Boxcar widths, in samples (2.56 us to 10.5 ms).
const std::vector<int64_t>& default_widths();

/// Mean over `factor`-sample bins of every row (NaN-aware).
Matrix downsample(const Matrix& m, int64_t factor, int64_t col0 = 0, int64_t col1 = -1);

/**
 * @brief Find the burst's DM and width.
 * @param norm     (channels, samples) normalised power per channel, NaN where missing.
 * @param norm_ds  The same, 64x downsampled.
 * @param freq     Channel centre frequencies, MHz.
 * @param fpga     First sample of each channel (FPGA count).
 * @param dm0      Starting DM (the trigger's).
 * @param dm_range Search +- this much around dm0 in the first stage.
 */
Result search(const Matrix& norm, const Matrix& norm_ds, const std::vector<double>& freq,
              const std::vector<int64_t>& fpga, double dm0, double dm_range);

/// The result as the prototype's JSON (`realtime_search`).
std::string to_json_string(const Result& r, int64_t rfi_channels);

} // namespace single_beam_search

#endif // SINGLE_BEAM_SEARCH_HPP
