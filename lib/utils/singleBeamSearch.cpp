#include "singleBeamSearch.hpp"

#include "json.hpp" // for json

#include <algorithm> // for max, min, nth_element, max_element
#include <cmath>     // for isfinite, sqrt, fabs, rint, ceil, NAN, INFINITY, pow
#include <cstdio>    // for snprintf

namespace single_beam_search {

namespace {

constexpr double DELTA_TIME_S = 2.56e-6;
constexpr double K_DM = 4149.377593360996; // chime_frb_constants.K_DM
constexpr int64_t LOCATE_FACTOR = 64;

/// Python floor division
int64_t fdiv(int64_t a, int64_t b) {
    int64_t q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0)))
        --q;
    return q;
}

/// Dispersion delay of `f` relative to `ref` (MHz), in samples.
double delay_samples(double dm, double f, double ref) {
    return K_DM * dm * (std::pow(f, -2.0) - std::pow(ref, -2.0)) / DELTA_TIME_S;
}

double nanmedian(std::vector<double> v) {
    v.erase(std::remove_if(v.begin(), v.end(), [](double x) { return !std::isfinite(x); }),
            v.end());
    if (v.empty())
        return NAN;
    const size_t m = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + m, v.end());
    const double hi = v[m];
    if (v.size() % 2)
        return hi;
    return 0.5 * (*std::max_element(v.begin(), v.begin() + m) + hi);
}

size_t argmax_freq(const std::vector<double>& freq) {
    return std::max_element(freq.begin(), freq.end()) - freq.begin();
}

/// Channels shifted so a burst at `dm` lines up (reference: highest frequency); columns
/// [lo, hi) of the reference channel's axis, in samples of `factor` x 2.56 us.
Matrix align(const Matrix& norm, const std::vector<double>& freq, const std::vector<int64_t>& fpga,
             double dm, int64_t lo, int64_t hi, int64_t factor) {
    const size_t ref = argmax_freq(freq);
    Matrix out;
    out.rows = norm.rows;
    out.cols = std::max<int64_t>(hi - lo, 0);
    out.data.assign(out.rows * out.cols, NAN);
    for (int64_t r = 0; r < norm.rows; ++r) {
        const int64_t shift = static_cast<int64_t>(std::rint(
            (delay_samples(dm, freq[r], freq[ref]) - static_cast<double>(fpga[r] - fpga[ref]))
            / factor));
        const float* src = norm.row(r);
        float* dst = out.row(r);
        for (int64_t j = 0; j < out.cols; ++j) {
            const int64_t idx = lo + j + shift;
            if (idx >= 0 && idx < norm.cols)
                dst[j] = src[idx];
        }
    }
    return out;
}

/// Band sum / sqrt(channels), NaN where fewer than 80% of channels have data.
std::vector<double> band_series(const Matrix& aligned) {
    std::vector<double> s(aligned.cols, 0.0);
    std::vector<int64_t> n(aligned.cols, 0);
    for (int64_t r = 0; r < aligned.rows; ++r) {
        const float* row = aligned.row(r);
        for (int64_t j = 0; j < aligned.cols; ++j)
            if (!std::isnan(row[j])) {
                s[j] += row[j];
                ++n[j];
            }
    }
    int64_t nmax = 0;
    for (auto c : n)
        nmax = std::max(nmax, c);
    const double cut = 0.8 * std::max<int64_t>(nmax, 1);
    for (int64_t j = 0; j < aligned.cols; ++j) {
        s[j] /= std::sqrt(static_cast<double>(std::max<int64_t>(n[j], 1)));
        if (n[j] < cut)
            s[j] = NAN;
    }
    return s;
}

/// Sliding sum over `width` samples / sqrt(width) at every start; NaN if the window has gaps.
std::vector<double> boxcar(const std::vector<double>& series, int64_t width) {
    const int64_t n = series.size();
    if (n < width)
        return {};
    std::vector<double> cs(n + 1, 0.0);
    std::vector<int64_t> cv(n + 1, 0);
    for (int64_t i = 0; i < n; ++i) {
        const bool ok = std::isfinite(series[i]);
        cs[i + 1] = cs[i] + (ok ? series[i] : 0.0);
        cv[i + 1] = cv[i] + (ok ? 1 : 0);
    }
    std::vector<double> out(n - width + 1);
    const double norm = std::sqrt(static_cast<double>(width));
    for (int64_t i = 0; i + width <= n; ++i)
        out[i] = (cv[i + width] - cv[i]) < width ? NAN : (cs[i + width] - cs[i]) / norm;
    return out;
}

bool any_finite(const std::vector<double>& v) {
    for (double x : v)
        if (std::isfinite(x))
            return true;
    return false;
}

int64_t nanargmax(const std::vector<double>& v) {
    int64_t best = -1;
    for (int64_t i = 0; i < static_cast<int64_t>(v.size()); ++i)
        if (std::isfinite(v[i]) && (best < 0 || v[i] > v[best]))
            best = i;
    return best;
}

/// (peak S/N, peak index) with median and MAD noise.
std::pair<double, int64_t> robust_snr(const std::vector<double>& b) {
    const double med = nanmedian(b);
    std::vector<double> dev(b.size());
    for (size_t i = 0; i < b.size(); ++i)
        dev[i] = std::fabs(b[i] - med);
    const double noise = 1.4826 * nanmedian(dev);
    const int64_t i = nanargmax(b);
    return {noise > 0 ? (b[i] - med) / noise : 0.0, i};
}

std::vector<WidthResult> width_scan(const std::vector<double>& series,
                                    const std::vector<int64_t>& widths) {
    std::vector<WidthResult> out;
    for (int64_t w : widths) {
        const auto b = boxcar(series, w);
        if (!any_finite(b))
            continue;
        const auto [snr, i] = robust_snr(b);
        out.push_back({w, snr, i + w / 2});
    }
    return out;
}

/// Brightest bin at `dm` on the 64x downsampled copy, as a full-resolution sample (or -1).
int64_t locate(const Matrix& norm_ds, const std::vector<double>& freq,
               const std::vector<int64_t>& fpga, double dm) {
    const auto series = band_series(align(norm_ds, freq, fpga, dm, 0, norm_ds.cols, LOCATE_FACTOR));
    const int64_t i = nanargmax(series);
    return i < 0 ? -1 : i * LOCATE_FACTOR + LOCATE_FACTOR / 2;
}

struct FineDm {
    double dm;
    int64_t trials;
    double step;
};

/// DM maximising the burst's boxcar peak at `width`, near `dm0`.
FineDm fine_dm(const Matrix& norm, const std::vector<double>& freq,
               const std::vector<int64_t>& fpga, double dm0, int64_t width, int64_t peak,
               double half_range, int64_t max_trials = 101) {
    const double f_lo = *std::min_element(freq.begin(), freq.end());
    const double f_hi = *std::max_element(freq.begin(), freq.end());
    const double per_dm = std::fabs(delay_samples(1.0, f_lo, f_hi));
    const double step = std::max({width / 2.0 / per_dm, 2 * half_range / (max_trials - 1), 1e-5});
    // numpy.arange(dm0 - half_range, dm0 + half_range + step / 2, step)
    const double start = dm0 - half_range, stop = dm0 + half_range + step / 2;
    const int64_t ndm =
        std::max<int64_t>(static_cast<int64_t>(std::ceil((stop - start) / step)), 0);

    const int64_t win = std::max<int64_t>(static_cast<int64_t>(0.002 / DELTA_TIME_S), 64 * width);
    const int64_t f = std::max<int64_t>(1, width / 2);
    const size_t ref = argmax_freq(freq);
    double resid_max = 0;
    for (size_t r = 0; r < freq.size(); ++r)
        resid_max = std::max(resid_max, std::fabs(delay_samples(dm0, freq[r], freq[ref])
                                                  - static_cast<double>(fpga[r] - fpga[ref])));
    const int64_t margin = static_cast<int64_t>(resid_max + per_dm * half_range) + f;
    const int64_t n = norm.cols;
    const int64_t r0 = std::max<int64_t>(peak - win - margin, 0);
    const int64_t r1 = std::min<int64_t>(peak + win + margin, n);
    const Matrix region = downsample(norm, f, r0, r1);
    const int64_t lo = std::max<int64_t>(fdiv(peak - win - r0, f), 0);
    const int64_t hi = std::min<int64_t>(fdiv(peak + win - r0, f), region.cols);
    const int64_t w = std::max<int64_t>(width / f, 1);

    double best_dm = start, best_peak = -INFINITY;
    for (int64_t i = 0; i < ndm; ++i) {
        const double dm = start + i * step;
        const auto b = boxcar(band_series(align(region, freq, fpga, dm, lo, hi, f)), w);
        double pk = -INFINITY;
        for (double x : b)
            if (std::isfinite(x))
                pk = std::max(pk, x);
        if (pk > best_peak) { // first maximum wins, as numpy.argmax
            best_peak = pk;
            best_dm = dm;
        }
    }
    return {best_dm, ndm, step};
}

} // namespace


const std::vector<int64_t>& default_widths() {
    static const std::vector<int64_t> w{1,   2,   4,   8,   16,   32,   64,
                                        128, 256, 384, 512, 1024, 2048, 4096};
    return w;
}

Matrix downsample(const Matrix& m, int64_t factor, int64_t col0, int64_t col1) {
    if (col1 < 0)
        col1 = m.cols;
    const int64_t n = (col1 - col0) / factor;
    Matrix out;
    out.rows = m.rows;
    out.cols = n;
    out.data.assign(out.rows * out.cols, NAN);
    for (int64_t r = 0; r < m.rows; ++r) {
        const float* src = m.row(r) + col0;
        float* dst = out.row(r);
        for (int64_t b = 0; b < n; ++b) {
            double s = 0;
            int64_t c = 0;
            for (int64_t k = b * factor; k < (b + 1) * factor; ++k)
                if (!std::isnan(src[k])) {
                    s += src[k];
                    ++c;
                }
            dst[b] = c ? static_cast<float>(s / c) : NAN;
        }
    }
    return out;
}

Result search(const Matrix& norm, const Matrix& norm_ds, const std::vector<double>& freq,
              const std::vector<int64_t>& fpga, double dm0, double dm_range) {
    Result res;
    res.dm_start = dm0;
    res.dm_range = dm_range;
    if (norm.rows == 0 || norm.cols == 0)
        return res;
    const auto& widths = default_widths();
    const int64_t win = static_cast<int64_t>(0.05 / DELTA_TIME_S);
    const int64_t n = norm.cols;

    auto scan_at = [&](double dm) {
        std::vector<WidthResult> out;
        const int64_t centre = locate(norm_ds, freq, fpga, dm);
        if (centre < 0)
            return out;
        const int64_t lo = std::max<int64_t>(centre - win, 0), hi = std::min(centre + win, n);
        for (auto r : width_scan(band_series(align(norm, freq, fpga, dm, lo, hi, 1)), widths))
            out.push_back({r.width, r.snr, lo + r.centre});
        return out;
    };

    const double per_dm = std::fabs(delay_samples(1.0, *std::min_element(freq.begin(), freq.end()),
                                                  *std::max_element(freq.begin(), freq.end())));
    int64_t width = 384; // ~1 ms to start, robust to a large DM error
    int64_t peak = locate(norm_ds, freq, fpga, dm0);
    if (peak < 0)
        return res;
    double dm = dm0, half_range = dm_range;
    int64_t ntrials = 0;
    std::vector<WidthResult> scan;
    WidthResult best{0, 0, 0};
    for (int stage = 0; stage < 8; ++stage) { // bounded: at most ~800 trials
        const FineDm fd = fine_dm(norm, freq, fpga, dm, width, peak, half_range);
        dm = fd.dm;
        ntrials += fd.trials;
        scan = scan_at(dm);
        if (scan.empty())
            return res;
        best = scan[0];
        for (auto& r : scan)
            if (r.snr > best.snr) // first maximum wins, as Python's max()
                best = r;
        const bool resolved = fd.step <= 1.01 * width / 2.0 / per_dm;
        if (resolved && best.width >= width)
            break;
        half_range = 3 * fd.step;
        width = best.width;
        peak = best.centre;
    }
    res.dm = dm;
    res.dm_trials = ntrials;
    res.best_width_samples = best.width;
    res.best_snr = best.snr;
    res.peak_sample = best.centre;
    res.snr_vs_width = scan;
    res.ok = true;
    return res;
}

std::string to_json_string(const Result& r, int64_t rfi_channels) {
    auto round_to = [](double x, int digits) {
        const double s = std::pow(10.0, digits);
        return std::rint(x * s) / s;
    };
    nlohmann::json j;
    j["dm_start"] = r.dm_start;
    j["dm_range"] = r.dm_range;
    j["dm"] = r.dm;
    j["dm_trials"] = r.dm_trials;
    j["best_width_samples"] = r.best_width_samples;
    j["best_width_ms"] = round_to(r.best_width_samples * DELTA_TIME_S * 1e3, 5);
    j["best_snr"] = round_to(r.best_snr, 2);
    j["peak_sample"] = r.peak_sample;
    nlohmann::json snr = nlohmann::json::object();
    for (auto& w : r.snr_vs_width) {
        char key[32];
        std::snprintf(key, sizeof(key), "%.4g", w.width * DELTA_TIME_S * 1e3);
        snr[key] = round_to(w.snr, 2);
    }
    j["snr_vs_width_ms"] = snr;
    j["rfi_channels"] = rfi_channels;
    j["search_ok"] = r.ok;
    return j.dump();
}

} // namespace single_beam_search
