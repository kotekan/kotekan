#include "testSkySignal.hpp"

#include "Config.hpp"         // for Config
#include "DataType.hpp"       // for int4x2_swapped_withoffset_t
#include "kotekanLogging.hpp" // for FATAL_ERROR_NON_OO
#include "pfbPrototype.hpp"   // for pfb_prototype, pfb_window_from_string, PfbWindow

#include "json.hpp" // for json, basic_json<>::object_t, basic_json<>::value_type

#include <algorithm> // for clamp, fill, find, max, min
#include <array>     // for array
#include <cmath>     // for abs, ceil, cos, exp, llround, log, pow, rint, sin, sqrt, M_PI
#include <complex>   // for complex, polar, operator*, operator+
#include <cstddef>   // for ptrdiff_t, size_t
#include <cstdint>   // for int64_t, uint64_t, int8_t
#include <cstdlib>   // for abort
#include <memory>    // for unique_ptr
#include <stdexcept> // for invalid_argument
#include <string>    // for string
#include <vector>    // for vector

#ifdef WITH_FFTW
#include "fftwPlannerLock.hpp" // for fftw_planner_mutex

#include <fftw3.h> // for fftwf_complex, fftwf_destroy_plan, fftwf_execute_dft, fftwf_free
#include <mutex>   // for lock_guard
#endif

namespace {

// The inputs listed in `list`, a list of [dish, polarization], as flags [P][D]
std::vector<bool> input_set(const nlohmann::json& list, const int num_polarizations,
                            const int num_dishes) {
    std::vector<bool> set(std::size_t(num_polarizations) * num_dishes, false);
    for (const auto& dp : list.get<std::vector<std::vector<int>>>()) {
        if (dp.size() != 2 || dp[0] < 0 || dp[0] >= num_dishes || dp[1] < 0
            || dp[1] >= num_polarizations)
            FATAL_ERROR_NON_OO("testSkySignal: bad entry in `active_inputs`");
        set.at(dp[1] * num_dishes + dp[0]) = true;
    }
    return set;
}

// The response H(x) of a PFB with prototype `h` and `num_chan` channels, `x` channel widths from
// the channel centre, without the delay of the prototype: H(0) = 1
double channel_response(const std::vector<double>& h, const int num_chan, const double x) {
    const double centre = (h.size() - 1) / 2.0;
    double sum = 0, response = 0;
    for (std::size_t r = 0; r < h.size(); ++r) {
        sum += h[r];
        response += h[r] * std::cos(2 * M_PI * x * (r - centre) / num_chan);
    }
    return response / sum;
}

// The minimum-phase FIR q with Σ_l q[l] q[l+m] = rho[m] for 0 <= m < rho.size(), or nothing if
// it does not converge. Bauer's method: row i of the Cholesky factor C of the band Toeplitz
// matrix rho[|i-j|] converges to q, C[i][i-l] -> q[l], as i grows.
std::vector<double> spectral_factor(const std::vector<double>& rho) {
    const int K = int(rho.size()) - 1;
    std::vector<std::vector<double>> rows; // rows[i][l] = C[i][i-l]
    for (int i = 0; i < 10000; ++i) {
        std::vector<double> row(K + 1, 0.0);
        for (int l = std::min(i, K); l >= 0; --l) {
            const int j = i - l;
            const std::vector<double>& row_j = l > 0 ? rows[j] : row;
            double sum = rho[l];
            for (int k = std::max(0, i - K); k < j; ++k)
                sum -= row[i - k] * row_j[j - k];
            if (l > 0)
                row[l] = sum / rows[j][0];
            else if (sum > 0)
                row[0] = std::sqrt(sum);
            else
                return {};
        }
        double change = 0;
        if (i > K)
            for (int l = 0; l <= K; ++l)
                change = std::max(change, std::abs(row[l] - rows.back()[l]));
        if (i > K && change < 1.0e-14)
            return row;
        rows.push_back(row);
    }
    return {};
}

// Gaussian noise with standard deviation `rms` per component (Box-Muller). The spectral kurtosis
// RFI flagging needs Gaussian statistics; approximations such as a sum of a few uniform variates
// have visibly lower kurtosis and are flagged.
std::complex<float> box_muller(const std::uint64_t seed, const float rms,
                               const std::uint64_t index) {
    const std::uint64_t h = splitmix64(seed * 0x2545f4914f6cdd1dULL + index);
    const double u1 = (double(h >> 32) + 1) / 4294967296.0;   // (0, 1]
    const double u2 = double(h & 0xffffffffU) / 4294967296.0; // [0, 1)
    return std::polar(float(rms * std::sqrt(-2 * std::log(u1))), float(2 * M_PI * u2));
}

// Round to the nearest integer (half to even, as lrintf) in [-7, 7]. rint is inlined, unlike
// lrintf.
std::int8_t quantize(const float x) {
    return std::int8_t(std::rint(std::clamp(x, -7.0f, 7.0f)));
}

// The size of the noise tables
constexpr int table_size = 1 << 16;

// The speed of light [m/s]
constexpr double c0 = 299792458.0;

// Noise sources: the block size and hop of the weighted overlap-add
constexpr int wola_size = 4096;
constexpr int wola_hop = wola_size / 2;

// Pulses: the samples kept beyond the residual dispersion delays, for the tails of the band edges
constexpr int pulse_margin = 2048;

// A track: a non-empty list of [seq, n_x, n_y] with increasing seq on the unit sphere
std::vector<std::array<double, 3>> parse_track(const nlohmann::json& list) {
    std::vector<std::array<double, 3>> track;
    for (const auto& point : list) {
        track.push_back(
            {point.at(0).get<double>(), point.at(1).get<double>(), point.at(2).get<double>()});
        const auto& [seq, n_x, n_y] = track.back();
        if (n_x * n_x + n_y * n_y > 1)
            FATAL_ERROR_NON_OO("testSkySignal: track direction is not on the unit sphere");
        if (track.size() > 1 && !(seq > track[track.size() - 2][0]))
            FATAL_ERROR_NON_OO("testSkySignal: track samples must increase");
    }
    if (track.empty())
        FATAL_ERROR_NON_OO("testSkySignal: empty track");
    return track;
}

// Whether a line of `channel` emits, for the coarse channels `channels` (empty: all)
bool emits(const std::vector<int>& channels, const int channel) {
    return channels.empty()
           || std::find(channels.begin(), channels.end(), channel) != channels.end();
}

// The frequency δ_k of bin k of `size` bins, in channel widths, in [-1/2, 1/2)
double bin_frequency(const int k, const int size) {
    return double(k < size / 2 ? k : k - size) / size;
}

#ifdef WITH_FFTW
// Floor division for a positive divisor
std::int64_t floor_div(const std::int64_t a, const std::int64_t b) {
    return a >= 0 ? a / b : -((-a + b - 1) / b);
}

// An in-place complex FFT plan of `size` samples
fftwf_plan make_plan(const int size, const int sign) {
    std::lock_guard<std::mutex> planner_lock(fftw_planner_mutex());
    fftwf_complex* const buffer = fftwf_alloc_complex(size);
    if (!buffer)
        FATAL_ERROR_NON_OO("testSkySignal: cannot allocate the FFTW planning buffer");
    const fftwf_plan plan = fftwf_plan_dft_1d(size, buffer, buffer, sign, FFTW_ESTIMATE);
    fftwf_free(buffer);
    if (!plan)
        FATAL_ERROR_NON_OO("testSkySignal: cannot create the FFTW plan");
    return plan;
}

// An FFTW buffer of `size` samples
std::unique_ptr<std::complex<float>, decltype(&fftwf_free)> fft_buffer(const std::size_t size) {
    std::unique_ptr<std::complex<float>, decltype(&fftwf_free)> buffer(
        reinterpret_cast<std::complex<float>*>(fftwf_alloc_complex(size)), &fftwf_free);
    if (!buffer)
        std::abort(); // Cannot throw out of the OpenMP region
    return buffer;
}
#endif

// exp(-2πi δ_k Δν τ) for the bins k of `phases`, Δν = `channel_width`: 16 interleaved
// recurrences in each half, which vectorize
void bin_delays(const double channel_width, const double delay,
                std::vector<std::complex<float>>& phases) {
    constexpr int stride = 16;
    const int size = int(phases.size()), half = size / 2;
    const double x = -2 * M_PI * delay * channel_width / size;
    for (int k = 0; k < stride; ++k) {
        phases[k] = std::polar(1.0, x * k);
        phases[half + k] = std::polar(1.0, x * (k - half));
    }
    const std::complex<float> step(std::polar(1.0, x * stride));
    for (int k = stride; k < half; ++k) {
        phases[k] = phases[k - stride] * step;
        phases[half + k] = phases[half + k - stride] * step;
    }
}

} // namespace

// Per-thread buffers for the noise sources
struct testSkySignal::WolaScratch {
#ifdef WITH_FFTW
    std::unique_ptr<std::complex<float>, decltype(&fftwf_free)> fft{nullptr, &fftwf_free};
#endif
    std::ptrdiff_t scale_freq = -1;            // the channel of `scale`
    std::vector<float> scale;                  // [source][j][k]: sqrt(S)
    std::vector<std::complex<float>> spectrum; // [field][j][k]: H(δ_k + j) sqrt(S) a
    std::vector<std::complex<float>> delay;    // [k]: exp(-2πi δ_k Δν τ_d)
    std::vector<std::complex<float>> value;    // [k]: one field in one input
    std::vector<bool> used;                    // [dish][P]: a source added to the sum
    std::vector<std::complex<float>> rows;     // [P][dish][row]
#ifdef WITH_FFTW
    std::unique_ptr<std::complex<float>, decltype(&fftwf_free)> pulse_fft{nullptr, &fftwf_free};
#endif
    std::ptrdiff_t pulse_freq = -1;                  // the channel of `pulse_spectrum`
    std::vector<std::complex<float>> pulse_spectrum; // [pulse][block][j][k]: filtered lines
    std::vector<bool> pulse_on;                      // [pulse][block]: any line nonzero
    std::vector<std::complex<float>> pulse_delay;    // [k]: exp(-2πi δ_k Δν τ_d)
};

testSkySignal::testSkySignal(const kotekan::Config& config, const std::string& unique_name,
                             const int num_times, const std::vector<int>& frequency_channels,
                             const int num_polarizations, const int num_dishes) :
    num_times(num_times), frequency_channels(frequency_channels),
    num_frequencies(frequency_channels.size()), num_polarizations(num_polarizations),
    num_dishes(num_dishes),
    num_elements(std::ptrdiff_t(num_frequencies) * num_polarizations * num_dishes),
    first_fpga_seq_num(config.get_default<std::int64_t>(unique_name, "first_fpga_seq_num", 0)),
    noise_rms(config.get_default<float>(unique_name, "noise_rms", 0)),
    seed(config.get_default<std::uint64_t>(unique_name, "seed", 1)),
    noise_period(config.get_default<std::int64_t>(unique_name, "noise_period_frames", 4)
                 * num_times) {
    if (num_polarizations > 2)
        FATAL_ERROR_NON_OO("testSkySignal supports at most 2 polarizations");
    if (noise_period < 0)
        FATAL_ERROR_NON_OO("testSkySignal: noise_period_frames must not be negative");

    for (const auto& s :
         config.get_default<nlohmann::json>(unique_name, "sources", nlohmann::json::array())) {
        Source src;
        src.amplitude = s.at("amplitude").get<float>();
        src.phase = s.contains("phase") ? s.at("phase").get<double>() : 0.0;
        if (s.contains("track") == s.contains("direction"))
            FATAL_ERROR_NON_OO("testSkySignal: a source needs either `direction` or `track`");
        if (s.contains("track")) {
            src.track = parse_track(s.at("track"));
            if (noise_period != 0)
                FATAL_ERROR_NON_OO("testSkySignal: a source with a track needs "
                                   "noise_period_frames: 0");
            src.n_x = src.track[0][1];
            src.n_y = src.track[0][2];
        } else {
            src.n_x = s.at("direction").at(0).get<double>();
            src.n_y = s.at("direction").at(1).get<double>();
        }
        src.tone_cycles_per_frame = s.at("tone_cycles_per_frame").get<int>();
        src.pol[0] = s.contains("pol") ? s.at("pol").at(0).get<float>() : 1.0f;
        src.pol[1] = s.contains("pol") ? s.at("pol").at(1).get<float>() : 1.0f;
        src.windowed = s.contains("window");
        src.window_begin = src.windowed ? s.at("window").at(0).get<std::int64_t>() : 0;
        src.window_end = src.windowed ? s.at("window").at(1).get<std::int64_t>() : 0;
        if (s.contains("active_inputs"))
            src.active = input_set(s.at("active_inputs"), num_polarizations, num_dishes);
        if (s.contains("channels"))
            src.channels = s.at("channels").get<std::vector<int>>();
        if (src.n_x * src.n_x + src.n_y * src.n_y > 1)
            FATAL_ERROR_NON_OO("testSkySignal: source direction is not on the unit sphere");
        sources.push_back(src);
    }

    for (const auto& s : config.get_default<nlohmann::json>(unique_name, "noise_sources",
                                                            nlohmann::json::array())) {
        NoiseSource src;
        src.amplitude = s.at("snr").get<float>(); // scaled below
        if (s.contains("track") == s.contains("direction"))
            FATAL_ERROR_NON_OO("testSkySignal: a noise source needs either `direction` or "
                               "`track`");
        if (s.contains("track")) {
            src.track = parse_track(s.at("track"));
            src.n_x = src.track[0][1];
            src.n_y = src.track[0][2];
        } else {
            src.n_x = s.at("direction").at(0).get<double>();
            src.n_y = s.at("direction").at(1).get<double>();
        }
        src.pol[0] = s.contains("pol") ? s.at("pol").at(0).get<float>() : 1.0f;
        src.pol[1] = s.contains("pol") ? s.at("pol").at(1).get<float>() : 1.0f;
        src.pol_phase = s.contains("pol_phase") ? s.at("pol_phase").get<double>() : 0.0;
        src.unpolarized = s.contains("unpolarized") && s.at("unpolarized").get<bool>();
        if (s.contains("active_inputs"))
            src.active = input_set(s.at("active_inputs"), num_polarizations, num_dishes);
        if (s.contains("channels"))
            src.channels = s.at("channels").get<std::vector<int>>();
        src.flat = !s.contains("spectrum");
        src.continuum[0] = 0;
        src.continuum[1] = 1;
        src.continuum[2] = 0;
        if (!src.flat) {
            const auto& spectrum = s.at("spectrum");
            if (spectrum.contains("continuum"))
                for (int i = 0; i < 3; ++i)
                    src.continuum[i] = spectrum.at("continuum").at(i).get<double>();
            if (spectrum.contains("lines"))
                for (const auto& line : spectrum.at("lines"))
                    src.lines.push_back({line.at(0).get<double>(), line.at(1).get<double>(),
                                         line.at(2).get<double>()});
            bool valid = src.continuum[0] >= 0 && src.continuum[1] > 0;
            for (const auto& [power, centre, sigma] : src.lines)
                valid = valid && power >= 0 && centre > 0 && sigma > 0;
            if (!valid)
                FATAL_ERROR_NON_OO("testSkySignal: a noise source spectrum needs non-negative "
                                   "powers and positive frequencies and widths");
        }
        if (!(src.amplitude >= 0))
            FATAL_ERROR_NON_OO("testSkySignal: noise source snr must not be negative");
        if (src.n_x * src.n_x + src.n_y * src.n_y > 1)
            FATAL_ERROR_NON_OO("testSkySignal: noise source direction is not on the unit sphere");
        if (src.unpolarized && src.pol_phase != 0)
            FATAL_ERROR_NON_OO("testSkySignal: an unpolarized noise source has no pol_phase");
        noise_sources.push_back(src);
    }
    if (noise_sources.size() >= (std::size_t(1) << 15))
        FATAL_ERROR_NON_OO("testSkySignal: at most 32767 noise sources");
    // Sources with the same direction and polarization share the delays of each input
    for (std::size_t s = 0; s < noise_sources.size(); ++s) {
        const NoiseSource& src = noise_sources[s];
        auto group = noise_groups.begin();
        for (; group != noise_groups.end(); ++group) {
            const NoiseSource& other = noise_sources[group->front()];
            if (src.n_x == other.n_x && src.n_y == other.n_y && src.track == other.track
                && src.pol[0] == other.pol[0] && src.pol[1] == other.pol[1]
                && src.pol_phase == other.pol_phase && src.unpolarized == other.unpolarized
                && src.active == other.active)
                break;
        }
        if (group == noise_groups.end())
            noise_groups.push_back({s});
        else
            group->push_back(s);
    }
    if (!noise_sources.empty() && noise_period != 0)
        FATAL_ERROR_NON_OO("testSkySignal: noise sources need noise_period_frames: 0");
#ifndef WITH_FFTW
    if (!noise_sources.empty())
        FATAL_ERROR_NON_OO("testSkySignal: noise sources need FFTW (-DUSE_FFTW=ON)");
#endif

    for (const auto& s :
         config.get_default<nlohmann::json>(unique_name, "pulses", nlohmann::json::array())) {
        Pulse pulse;
        pulse.amplitude = s.at("snr").get<float>(); // scaled below
        pulse.n_x = s.at("direction").at(0).get<double>();
        pulse.n_y = s.at("direction").at(1).get<double>();
        pulse.pol[0] = s.contains("pol") ? s.at("pol").at(0).get<float>() : 1.0f;
        pulse.pol[1] = s.contains("pol") ? s.at("pol").at(1).get<float>() : 1.0f;
        if (s.contains("active_inputs"))
            pulse.active = input_set(s.at("active_inputs"), num_polarizations, num_dishes);
        pulse.peak = s.at("peak_seq").get<std::int64_t>() - first_fpga_seq_num;
        pulse.fwhm = s.at("fwhm_samples").get<double>();
        pulse.dm = s.contains("dm") ? s.at("dm").get<double>() : 0.0;
        pulse.reference_frequency =
            s.contains("reference_frequency") ? s.at("reference_frequency").get<double>() : 715e6;
        if (s.contains("channels"))
            pulse.channels = s.at("channels").get<std::vector<int>>();
        if (!(pulse.amplitude >= 0))
            FATAL_ERROR_NON_OO("testSkySignal: pulse snr must not be negative");
        if (pulse.n_x * pulse.n_x + pulse.n_y * pulse.n_y > 1)
            FATAL_ERROR_NON_OO("testSkySignal: pulse direction is not on the unit sphere");
        if (!(pulse.fwhm > 0))
            FATAL_ERROR_NON_OO("testSkySignal: pulse fwhm_samples must be positive");
        if (!(pulse.dm >= 0 && pulse.reference_frequency > 0))
            FATAL_ERROR_NON_OO("testSkySignal: pulse dm must not be negative and "
                               "reference_frequency must be positive");
        pulses.push_back(pulse);
    }
    if (!pulses.empty() && noise_period != 0)
        FATAL_ERROR_NON_OO("testSkySignal: pulses need noise_period_frames: 0");
#ifndef WITH_FFTW
    if (!pulses.empty())
        FATAL_ERROR_NON_OO("testSkySignal: pulses need FFTW (-DUSE_FFTW=ON)");
#endif

    // Which inputs carry signal
    active = config.exists(unique_name, "active_inputs")
                 ? input_set(config.get<nlohmann::json>(unique_name, "active_inputs"),
                             num_polarizations, num_dishes)
                 : std::vector<bool>(std::size_t(num_polarizations) * num_dishes, true);

    // Dish positions in the grid frame
    const double dx = config.get<double>("/telescope", "dish_separation_x_m");
    const double dy = config.get<double>("/telescope", "dish_separation_y_m");
    exists.assign(num_dishes, false);
    pos_x.assign(num_dishes, 0);
    pos_y.assign(num_dishes, 0);
    pos_z.assign(num_dishes, 0);
    for (const auto& dish : config.get<nlohmann::json>("/telescope", "dish_inputs")) {
        const int d = dish.at("dish_idx").get<int>();
        if (d < 0 || d >= num_dishes)
            FATAL_ERROR_NON_OO("testSkySignal: dish_idx {:d} out of range", d);
        if (dish.at("type").get<std::string>() == "Missing")
            continue;
        const auto& disp = dish.at("feed_pos_disp_m");
        exists.at(d) = true;
        pos_x.at(d) = dx * dish.at("grid_x_idx").get<int>() + disp.at(0).get<double>();
        pos_y.at(d) = dy * dish.at("grid_y_idx").get<int>() + disp.at(1).get<double>();
        pos_z.at(d) = disp.at(2).get<double>();
    }

    // Per-input noise switch
    has_noise.resize(num_elements);
    for (std::ptrdiff_t f = 0; f < num_frequencies; ++f)
        for (int p = 0; p < num_polarizations; ++p)
            for (int d = 0; d < num_dishes; ++d)
                has_noise[(f * num_polarizations + p) * num_dishes + d] =
                    noise_rms > 0 && exists[d] && active[p * num_dishes + d];

    // The F-engine PFB prototype; empty without the channel shape
    const int num_chan = config.get<int>(unique_name, "num_samples_per_frame");
    const int fengine_num_taps = config.get_default<int>(unique_name, "fengine_num_taps", 0);
    if (fengine_num_taps < 0)
        FATAL_ERROR_NON_OO("testSkySignal: fengine_num_taps must not be negative");
    std::vector<double> h;
    if (fengine_num_taps > 0) {
        const std::string window_name =
            config.get_default<std::string>(unique_name, "fengine_window", "hamming");
        PfbWindow window;
        try {
            window = pfb_window_from_string(window_name);
        } catch (const std::invalid_argument&) {
            FATAL_ERROR_NON_OO("testSkySignal: unknown fengine_window \"{:s}\"", window_name);
        }
        const std::vector<float> proto = pfb_prototype(num_chan, fengine_num_taps, window);
        h.assign(proto.begin(), proto.end());
    }

    // The noise filter: the spectral factor of the F-engine output autocorrelation, normalized
    // to rho[0] = 1, or white noise
    if (fengine_num_taps > 0 || noise_period == 0) {
        std::vector<double> rho(std::max(fengine_num_taps, 1), 1.0);
        for (int m = 1; m < fengine_num_taps; ++m) {
            double sum0 = 0, sum = 0;
            for (std::size_t r = 0; r < h.size(); ++r) {
                sum0 += h[r] * h[r];
                if (r + m * num_chan < h.size())
                    sum += h[r] * h[r + m * num_chan];
            }
            rho[m] = sum / sum0;
        }
        const std::vector<double> q = spectral_factor(rho);
        if (q.empty())
            FATAL_ERROR_NON_OO("testSkySignal: the F-engine noise filter does not converge");
        for (const double q_l : q)
            noise_filter.push_back(float(noise_rms * q_l));
        // The realized autocorrelation must match rho
        for (std::size_t m = 0; noise_rms > 0 && m < rho.size(); ++m) {
            double sum = 0;
            for (std::size_t l = 0; l + m < q.size(); ++l)
                sum += double(noise_filter[l]) * noise_filter[l + m];
            if (std::abs(sum / (double(noise_rms) * noise_rms) - rho[m]) > 1.0e-6)
                FATAL_ERROR_NON_OO("testSkySignal: the F-engine noise filter has the "
                                   "autocorrelation {:.8f} at lag {:d} instead of {:.8f}",
                                   sum / (double(noise_rms) * noise_rms), m, rho[m]);
        }

        // Rayleigh quantiles with E[r^2] = 2 (unit variance per component): the mean of
        // -2 log v over each of `table_size` equal bins of v in (0, 1], whose antiderivative is
        // G(v) = 2 (v - v log v)
        rayleigh.resize(table_size);
        phasor.resize(table_size);
        for (int i = 0; i < table_size; ++i) {
            const double v0 = double(i) / table_size, v1 = double(i + 1) / table_size;
            const double g0 = i == 0 ? 0 : 2 * (v0 - v0 * std::log(v0));
            const double g1 = 2 * (v1 - v1 * std::log(v1));
            rayleigh[i] = float(std::sqrt((g1 - g0) * table_size));
            phasor[i] = std::polar(1.0, 2 * M_PI * i / table_size);
        }
    }

    // Geometric phases, amplitudes and polarization weights per source and input
    const double adc_frequency = config.get<double>(unique_name, "adc_frequency");
    const int nyquist_zone = config.get_default<int>("/telescope", "nyquist_zone", 1);
    freq0 = (nyquist_zone / 2) * adc_frequency;
    zone_sign = nyquist_zone % 2 ? 1 : -1;
    channel_width =
        zone_sign * adc_frequency / config.get<double>(unique_name, "num_samples_per_frame");
    // With the channel shape, channel f also holds the lines of channels f + j, |j| <= 2
    max_alias = h.empty() ? 0 : 2;
    geometry.resize(sources.size() * num_elements);
    for (std::size_t s = 0; s < sources.size(); ++s) {
        Source& src = sources[s];
        src.response.assign(2 * max_alias + 1, 1.0); // H(δ + j)
        if (!h.empty())
            for (int j = -max_alias; j <= max_alias; ++j)
                src.response[j + max_alias] = channel_response(
                    h, num_chan, double(src.tone_cycles_per_frame) / num_times + j);
        if (!src.track.empty())
            continue;
        for (std::ptrdiff_t f = 0; f < num_frequencies; ++f)
            for (int p = 0; p < num_polarizations; ++p)
                for (int d = 0; d < num_dishes; ++d)
                    geometry[s * num_elements + (f * num_polarizations + p) * num_dishes + d] =
                        tone_coefficient(src, f, p, d, src.n_x, src.n_y);
    }

    // Noise sources: the channel response per bin, the window, the amplitude of the lines and
    // the FFT plan
    if (!noise_sources.empty()) {
        const int num_lines = 2 * max_alias + 1;
        std::vector<double> response(num_lines * wola_size, 1.0);
        if (!h.empty()) {
#pragma omp parallel for
            for (int i = 0; i < num_lines * wola_size; ++i)
                response[i] = channel_response(h, num_chan,
                                               bin_frequency(i % wola_size, wola_size)
                                                   + i / wola_size - max_alias);
        }
        double power = 0; // Σ_k Σ_j H(δ_k + j)^2
        for (const double r : response) {
            wola_response.push_back(float(r));
            power += r * r;
        }
        for (NoiseSource& src : noise_sources)
            src.amplitude = float(std::sqrt(src.amplitude / power) * noise_rms);
        wola_window.resize(wola_size);
        for (int n = 0; n < wola_size; ++n)
            wola_window[n] = float(std::sin(M_PI * (n + 0.5) / wola_size));
#ifdef WITH_FFTW
        wola_plan = make_plan(wola_size, FFTW_BACKWARD);
#endif
    }

    // Pulses: the block size from the largest residual dispersion delays within a line, the
    // channel response per bin, the amplitude of the emitted samples and the FFT plans
    if (!pulses.empty()) {
        double before = 0, after = 0; // residual delays [samples]
        for (const Pulse& pulse : pulses)
            for (std::ptrdiff_t f = 0; f < num_frequencies; ++f)
                for (int j = -max_alias; j <= max_alias; ++j) {
                    const int channel = frequency_channels[f] + j;
                    for (const double x : {-0.5, 0.0, 0.5})
                        if (!(freq0 + (channel + x) * channel_width > 0))
                            FATAL_ERROR_NON_OO("testSkySignal: pulse in coarse channel {:d} "
                                               "with a sky frequency that is not positive",
                                               channel);
                    const double centre = dispersion_delay(pulse, freq0 + channel * channel_width);
                    for (const double x : {-0.5, 0.5}) {
                        const double residual =
                            dispersion_delay(pulse, freq0 + (channel + x) * channel_width) - centre;
                        before = std::max(before, residual);
                        after = std::max(after, -residual);
                    }
                }
        pulse_before = int(std::ceil(before)) + pulse_margin;
        pulse_after = int(std::ceil(after)) + pulse_margin;
        pulse_size = 4096;
        while (pulse_size < 2 * (pulse_before + pulse_after))
            pulse_size *= 2;
        const int block_size = config.get_default<int>(unique_name, "pulse_block_size", 0);
        if (block_size != 0) {
            if (block_size < pulse_size || (block_size & (block_size - 1)) != 0)
                FATAL_ERROR_NON_OO("testSkySignal: pulse_block_size={:d} must be a power of 2 "
                                   "and at least {:d}",
                                   block_size, pulse_size);
            pulse_size = block_size;
        }

        const int num_lines = 2 * max_alias + 1;
        pulse_response.assign(std::size_t(num_lines) * pulse_size, 1.0f);
        if (!h.empty()) {
#pragma omp parallel for
            for (int i = 0; i < num_lines * pulse_size; ++i)
                pulse_response[i] = float(channel_response(h, num_chan,
                                                           bin_frequency(i % pulse_size, pulse_size)
                                                               + i / pulse_size - max_alias));
        }
        double power = 0; // Σ_j Σ_k H(δ_k + j)^2 / N_p
        for (const float r : pulse_response)
            power += double(r) * r / pulse_size;
        for (Pulse& pulse : pulses)
            pulse.amplitude = float(std::sqrt(pulse.amplitude / power) * noise_rms);
#ifdef WITH_FFTW
        pulse_forward = make_plan(pulse_size, FFTW_FORWARD);
        pulse_backward = make_plan(pulse_size, FFTW_BACKWARD);
#endif
    }
}

testSkySignal::~testSkySignal() {
#ifdef WITH_FFTW
    std::lock_guard<std::mutex> planner_lock(fftw_planner_mutex());
    for (const fftwf_plan plan : {wola_plan, pulse_forward, pulse_backward})
        if (plan)
            fftwf_destroy_plan(plan);
#endif
}

bool testSkySignal::input_on(const std::vector<bool>& source_active, const int p,
                             const int d) const {
    return exists[d] && active[p * num_dishes + d]
           && (source_active.empty() || source_active[p * num_dishes + d]);
}

std::complex<float> testSkySignal::tone_coefficient(const Source& src, const std::ptrdiff_t f,
                                                    const int p, const int d, const double n_x,
                                                    const double n_y) const {
    if (!input_on(src.active, p, d))
        return 0.0f;
    const double n_z = std::sqrt(1 - n_x * n_x - n_y * n_y);
    const double delay = -zone_sign * (n_x * pos_x[d] + n_y * pos_y[d] + n_z * pos_z[d]) / c0;
    // The lines in channel f: channels f + j, at their sky frequencies
    std::complex<double> value = 0;
    for (int j = -max_alias; j <= max_alias; ++j) {
        const int channel = frequency_channels[f] + j;
        if (!src.channels.empty()
            && std::find(src.channels.begin(), src.channels.end(), channel) == src.channels.end())
            continue;
        const double nu =
            freq0 + (channel + double(src.tone_cycles_per_frame) / num_times) * channel_width;
        value += std::polar(double(src.amplitude * src.pol[p]) * src.response[j + max_alias],
                            src.phase - 2 * M_PI * nu * delay);
    }
    return std::complex<float>(value);
}

std::array<double, 2>
testSkySignal::track_direction(const std::vector<std::array<double, 3>>& track, const double seq) {
    if (seq <= track.front()[0])
        return {track.front()[1], track.front()[2]};
    for (std::size_t i = 1; i < track.size(); ++i)
        if (seq < track[i][0]) {
            const double u = (seq - track[i - 1][0]) / (track[i][0] - track[i - 1][0]);
            return {track[i - 1][1] + u * (track[i][1] - track[i - 1][1]),
                    track[i - 1][2] + u * (track[i][2] - track[i - 1][2])};
        }
    return {track.back()[1], track.back()[2]};
}

double testSkySignal::noise_spectrum(const NoiseSource& src, const double nu) {
    if (src.flat)
        return 1;
    double power = src.continuum[0] * std::pow(nu / src.continuum[1], src.continuum[2]);
    for (const auto& [line_power, centre, sigma] : src.lines) {
        const double u = (nu - centre) / sigma;
        power += line_power * std::exp(-u * u / 2);
    }
    return power;
}

void testSkySignal::noise_source_rows(const std::ptrdiff_t f, const int d0, const int d1,
                                      const std::int64_t rel0, const int num_rows,
                                      WolaScratch& scratch) const {
#ifdef WITH_FFTW
    const int num_lines = 2 * max_alias + 1;
    const std::int64_t first_block = floor_div(rel0 - wola_size, wola_hop) + 1;
    const int num_blocks = int(floor_div(rel0 + num_rows - 1, wola_hop) - first_block + 1);
    const std::size_t num_sources = noise_sources.size();
    bool any_emits = false;
    for (const NoiseSource& src : noise_sources)
        for (int j = -max_alias; j <= max_alias; ++j)
            any_emits = any_emits || emits(src.channels, frequency_channels[f] + j);
    if (!any_emits)
        return;

    // sqrt(S) of each source with a spectrum, per line and bin of channel f
    if (scratch.scale_freq != f) {
        scratch.scale.resize(num_sources * num_lines * wola_size);
        for (std::size_t s = 0; s < num_sources; ++s) {
            if (noise_sources[s].flat)
                continue;
            for (int j = -max_alias; j <= max_alias; ++j)
                for (int k = 0; k < wola_size; ++k) {
                    const double nu =
                        freq0
                        + (frequency_channels[f] + j + bin_frequency(k, wola_size)) * channel_width;
                    scratch.scale[(s * num_lines + j + max_alias) * wola_size + k] =
                        float(std::sqrt(noise_spectrum(noise_sources[s], nu)));
                }
        }
        scratch.scale_freq = f;
    }

    // Per block, the sum over sources of the spectra of each input [dish - d0][P][k], then its
    // inverse FFT
    std::complex<float>* const sums = scratch.fft.get();
    for (int b = 0; b < num_blocks; ++b) {
        const std::int64_t block = first_block + b;
        std::fill(sums, sums + std::ptrdiff_t(d1 - d0) * 2 * wola_size, 0.0f);
        scratch.used.assign(2 * (d1 - d0), false);
        for (const std::vector<std::size_t>& group : noise_groups) {
            const NoiseSource& first = noise_sources[group.front()];
            const int num_fields = first.unpolarized ? 2 : 1;

            // The amplitudes Σ_s H(δ_k + j) sqrt(S_s) a_s(f + j, k, b) of the sources of the
            // group, per field and line, shared by all inputs
            bool line_on[5] = {false, false, false, false, false};
            for (const std::size_t s : group) {
                const NoiseSource& src = noise_sources[s];
                for (int j = -max_alias; j <= max_alias; ++j) {
                    const int channel = frequency_channels[f] + j;
                    if (!emits(src.channels, channel))
                        continue;
                    const float* const response = &wola_response[(j + max_alias) * wola_size];
                    const float* const scale =
                        src.flat ? nullptr
                                 : &scratch.scale[(s * num_lines + j + max_alias) * wola_size];
                    for (int field = 0; field < num_fields; ++field) {
                        std::complex<float>* const spectrum =
                            &scratch.spectrum[(field * num_lines + j + max_alias) * wola_size];
                        if (!line_on[j + max_alias])
                            std::fill(spectrum, spectrum + wola_size, 0.0f);
                        // A hash of (source, field, block, line)
                        const std::uint64_t key =
                            (std::uint64_t(s & 0xff) << 56) ^ (std::uint64_t(s >> 8) << 48)
                            ^ (std::uint64_t(field) << 55) ^ (std::uint64_t(block) << 20)
                            ^ std::uint64_t(channel + 2);
                        const std::uint64_t line_hash =
                            splitmix64(key ^ splitmix64(seed * 0x9e3779b97f4a7c15ULL + 1));
                        for (int k = 0; k < wola_size; ++k) {
                            const std::uint64_t hash = splitmix64(line_hash + k);
                            float amplitude = src.amplitude * response[k];
                            if (scale)
                                amplitude *= scale[k];
                            spectrum[k] +=
                                (amplitude * rayleigh[hash >> 48]) * phasor[(hash >> 32) & 0xffff];
                        }
                    }
                    line_on[j + max_alias] = true;
                }
            }
            int lines[5], num_on = 0;
            for (int j = 0; j < num_lines; ++j)
                if (line_on[j])
                    lines[num_on++] = j;
            if (num_on == 0)
                continue;

            // The direction at the block centre
            std::array<double, 2> direction = {first.n_x, first.n_y};
            if (!first.track.empty())
                direction = track_direction(first.track, first_fpga_seq_num + block * wola_hop
                                                             + 0.5 * wola_size);
            const auto [n_x, n_y] = direction;
            const double n_z = std::sqrt(1 - n_x * n_x - n_y * n_y);
            // z_s makes pol_phase the phase on the sky
            const std::complex<float> weight1(
                std::polar(double(first.pol[1]), zone_sign * first.pol_phase));

            for (int d = d0; d < d1; ++d) {
                std::complex<float> weight[2] = {0, 0};
                for (int p = 0; p < num_polarizations; ++p)
                    if (input_on(first.active, p, d))
                        weight[p] = p == 0 ? std::complex<float>(first.pol[0]) : weight1;
                if (weight[0] == 0.0f && weight[1] == 0.0f)
                    continue;
                const double delay =
                    -zone_sign * (n_x * pos_x[d] + n_y * pos_y[d] + n_z * pos_z[d]) / c0;
                // exp(-2πi ν_{f+j}(δ_k) τ) = line[j] delay[k]
                std::complex<float> line[5];
                for (int j = -max_alias; j <= max_alias; ++j)
                    line[j + max_alias] = std::polar(
                        1.0,
                        -2 * M_PI * delay * (freq0 + (frequency_channels[f] + j) * channel_width));
                bin_delays(channel_width, delay, scratch.delay);

                // One field in both polarizations, or one per polarization
                for (int field = 0; field < num_fields; ++field) {
                    const std::complex<float>* const spectrum =
                        &scratch.spectrum[field * num_lines * wola_size];
                    std::complex<float>* const value = scratch.value.data();
                    for (int i = 0; i < num_on; ++i) {
                        const std::complex<float> phase = line[lines[i]];
                        const std::complex<float>* const amplitude =
                            &spectrum[lines[i] * wola_size];
                        if (i == 0)
                            for (int k = 0; k < wola_size; ++k)
                                value[k] = phase * amplitude[k];
                        else
                            for (int k = 0; k < wola_size; ++k)
                                value[k] += phase * amplitude[k];
                    }
                    for (int k = 0; k < wola_size; ++k)
                        value[k] *= scratch.delay[k];
                    for (int p = 0; p < num_polarizations; ++p) {
                        if (weight[p] == 0.0f || (first.unpolarized && p != field))
                            continue;
                        std::complex<float>* const sum =
                            &sums[(std::ptrdiff_t(d - d0) * 2 + p) * wola_size];
                        for (int k = 0; k < wola_size; ++k)
                            sum[k] += weight[p] * scratch.value[k];
                        scratch.used[2 * (d - d0) + p] = true;
                    }
                }
            }
        }

        // Inverse FFT, window and add the samples of [rel0, rel0 + num_rows)
        const std::int64_t start = block * wola_hop;
        const int n0 = int(std::max<std::int64_t>(start, rel0) - start);
        const int n1 = int(std::min<std::int64_t>(start + wola_size, rel0 + num_rows) - start);
        for (int d = d0; d < d1; ++d)
            for (int p = 0; p < num_polarizations; ++p) {
                if (!scratch.used[2 * (d - d0) + p])
                    continue;
                std::complex<float>* const fft =
                    &sums[(std::ptrdiff_t(d - d0) * 2 + p) * wola_size];
                fftwf_execute_dft(wola_plan, reinterpret_cast<fftwf_complex*>(fft),
                                  reinterpret_cast<fftwf_complex*>(fft));
                std::complex<float>* const rows =
                    &scratch.rows[(std::ptrdiff_t(p) * (d1 - d0) + d - d0) * num_rows];
                for (int n = n0; n < n1; ++n)
                    rows[start - rel0 + n] += wola_window[n] * fft[n];
            }
    }
#else
    (void)f, (void)d0, (void)d1, (void)rel0, (void)num_rows, (void)scratch;
#endif
}

double testSkySignal::dispersion_delay(const Pulse& pulse, const double nu) const {
    return K_DM * pulse.dm
           * (1 / (nu * nu) - 1 / (pulse.reference_frequency * pulse.reference_frequency))
           * std::abs(channel_width);
}

void testSkySignal::pulse_rows(const std::ptrdiff_t f, const int d0, const int d1,
                               const std::int64_t rel0, const int num_rows,
                               WolaScratch& scratch) const {
#ifdef WITH_FFTW
    const int num_lines = 2 * max_alias + 1;
    const int valid = pulse_size - pulse_before - pulse_after;
    const std::int64_t first_block = floor_div(rel0, valid);
    const int num_blocks = int(floor_div(rel0 + num_rows - 1, valid) - first_block + 1);
    std::complex<float>* const fft = scratch.pulse_fft.get();

    // The lines of channel f, emitted, delayed and filtered, shared by all inputs:
    // H(δ_k + j) X_{f+j}[k] exp(-i Φ_{f+j}(δ_k) - 2πi δ_k ε_{f+j}) / N_p
    if (scratch.pulse_freq != f) {
        scratch.pulse_spectrum.assign(pulses.size() * num_blocks * num_lines * pulse_size, 0.0f);
        scratch.pulse_on.assign(pulses.size() * num_blocks, false);
        for (std::size_t s = 0; s < pulses.size(); ++s) {
            const Pulse& pulse = pulses[s];
            const std::int64_t reach = std::int64_t(std::ceil(4 * pulse.fwhm));
            for (int j = -max_alias; j <= max_alias; ++j) {
                const int channel = frequency_channels[f] + j;
                if (!emits(pulse.channels, channel))
                    continue;
                const double nu_c = freq0 + channel * channel_width;
                const double delay = dispersion_delay(pulse, nu_c);
                const std::int64_t shift = std::llround(delay);
                const double frac = delay - shift;
                const std::uint64_t key = (std::uint64_t(s) << 56) ^ std::uint64_t(channel + 2);
                const std::uint64_t line_hash =
                    splitmix64(key ^ splitmix64(seed * 0x9e3779b97f4a7c15ULL + 2));
                const float* const response = &pulse_response[(j + max_alias) * pulse_size];
                for (int b = 0; b < num_blocks; ++b) {
                    // The emitted samples of input sample n of the block
                    const std::int64_t e0 = (first_block + b) * valid - pulse_before - shift;
                    if (e0 + pulse_size <= pulse.peak - reach || e0 > pulse.peak + reach)
                        continue;
                    for (int n = 0; n < pulse_size; ++n) {
                        const double u = double(e0 + n - pulse.peak);
                        if (std::abs(u) > reach) {
                            fft[n] = 0;
                            continue;
                        }
                        const std::uint64_t hash = splitmix64(line_hash + std::uint64_t(e0 + n));
                        const float envelope = float(
                            std::exp(-2 * std::log(2.0) * (u / pulse.fwhm) * (u / pulse.fwhm)));
                        fft[n] = (pulse.amplitude * envelope * rayleigh[hash >> 48])
                                 * phasor[(hash >> 32) & 0xffff];
                    }
                    fftwf_execute_dft(pulse_forward, reinterpret_cast<fftwf_complex*>(fft),
                                      reinterpret_cast<fftwf_complex*>(fft));
                    std::complex<float>* const spectrum =
                        &scratch.pulse_spectrum[((s * num_blocks + b) * num_lines + j + max_alias)
                                                * pulse_size];
                    for (int k = 0; k < pulse_size; ++k) {
                        const double delta = bin_frequency(k, pulse_size);
                        const double x = delta * channel_width;
                        const double chirp = 2 * M_PI * zone_sign * K_DM * pulse.dm
                                             * (-x * x / (nu_c * nu_c * (nu_c + x)));
                        spectrum[k] =
                            std::complex<float>(std::polar(double(response[k]) / pulse_size,
                                                           -chirp - 2 * M_PI * delta * frac))
                            * fft[k];
                    }
                    scratch.pulse_on[s * num_blocks + b] = true;
                }
            }
        }
        scratch.pulse_freq = f;
    }

    for (std::size_t s = 0; s < pulses.size(); ++s) {
        const Pulse& pulse = pulses[s];
        const double n_z = std::sqrt(1 - pulse.n_x * pulse.n_x - pulse.n_y * pulse.n_y);
        for (int d = d0; d < d1; ++d) {
            float weight[2] = {0, 0};
            for (int p = 0; p < num_polarizations; ++p)
                weight[p] = input_on(pulse.active, p, d) ? pulse.pol[p] : 0.0f;
            if (weight[0] == 0 && weight[1] == 0)
                continue;
            const double delay =
                -zone_sign * (pulse.n_x * pos_x[d] + pulse.n_y * pos_y[d] + n_z * pos_z[d]) / c0;
            // exp(-2πi ν_{f+j}(δ_k) τ) = line[j] delay[k]
            std::complex<float> line[5];
            for (int j = -max_alias; j <= max_alias; ++j)
                line[j + max_alias] = std::polar(
                    1.0, -2 * M_PI * delay * (freq0 + (frequency_channels[f] + j) * channel_width));
            bin_delays(channel_width, delay, scratch.pulse_delay);

            for (int b = 0; b < num_blocks; ++b) {
                if (!scratch.pulse_on[s * num_blocks + b])
                    continue;
                const std::complex<float>* const spectrum =
                    &scratch.pulse_spectrum[(s * num_blocks + b) * num_lines * pulse_size];
                for (int k = 0; k < pulse_size; ++k) {
                    std::complex<float> value = 0;
                    for (int j = 0; j < num_lines; ++j)
                        value += line[j] * spectrum[j * pulse_size + k];
                    fft[k] = scratch.pulse_delay[k] * value;
                }
                fftwf_execute_dft(pulse_backward, reinterpret_cast<fftwf_complex*>(fft),
                                  reinterpret_cast<fftwf_complex*>(fft));
                // Add the valid samples in [rel0, rel0 + num_rows)
                const std::int64_t start = (first_block + b) * valid;
                const int n0 = int(std::max<std::int64_t>(start, rel0) - start);
                const int n1 = int(std::min<std::int64_t>(start + valid, rel0 + num_rows) - start);
                for (int p = 0; p < num_polarizations; ++p) {
                    if (weight[p] == 0)
                        continue;
                    std::complex<float>* const rows =
                        &scratch.rows[(std::ptrdiff_t(p) * (d1 - d0) + d - d0) * num_rows];
                    for (int n = n0; n < n1; ++n)
                        rows[start - rel0 + n] += weight[p] * fft[pulse_before + n];
                }
            }
        }
    }
#else
    (void)f, (void)d0, (void)d1, (void)rel0, (void)num_rows, (void)scratch;
#endif
}

std::uint64_t testSkySignal::noise_index(const std::int64_t seq) const {
    const std::int64_t rel = seq - first_fpga_seq_num;
    return std::uint64_t(noise_period > 0 ? (rel % noise_period + noise_period) % noise_period
                                          : rel)
           * num_elements;
}

void testSkySignal::fill(kotekan::int4x2_swapped_withoffset_t* const frame,
                         const std::int64_t frame_seq, const int t_begin, const int t_end,
                         const bool periodic_only) const {
    const int num_rows = t_end - t_begin;
    const std::ptrdiff_t num_sources = sources.size();

    // The tone phasors [source][row]; zero while a source is off
    std::vector<std::complex<float>> tones(num_sources * num_rows, 0.0f);
#pragma omp parallel for
    for (int t = 0; t < num_rows; ++t) {
        const std::int64_t seq = frame_seq + t_begin + t;
        const std::int64_t rel = seq - first_fpga_seq_num;
        const std::int64_t cycle = (rel % num_times + num_times) % num_times;
        for (std::ptrdiff_t s = 0; s < num_sources; ++s) {
            const Source& src = sources[s];
            if (src.windowed && (periodic_only || seq < src.window_begin || seq >= src.window_end))
                continue;
            tones[s * num_rows + t] =
                std::polar(1.0, 2 * M_PI * src.tone_cycles_per_frame * double(cycle) / num_times);
        }
    }
    // Tracked sources: the directions at the start and the end of the frame
    std::vector<std::array<double, 2>> track_begin(num_sources), track_end(num_sources);
    for (std::ptrdiff_t s = 0; s < num_sources; ++s)
        if (!sources[s].track.empty()) {
            track_begin[s] = track_direction(sources[s].track, frame_seq);
            track_end[s] = track_direction(sources[s].track, frame_seq + num_times);
        }

    // The noise filter's history: the white noise of the samples before t_begin
    const int history = table_noise() ? int(noise_filter.size()) - 1 : 0;
    // The noise index of element 0, from `history` samples before t_begin
    std::vector<std::uint64_t> index(history + num_rows);
    for (int t = 0; t < history + num_rows; ++t)
        index[t] = noise_index(frame_seq + t_begin - history + t);

    // Work items of up to 64 dishes of one channel. For each polarization, a row of samples per
    // element, then the block of elements is written row by row. Sources often emit in a few
    // neighbouring channels only, so the items are handed out one at a time.
    constexpr int block_size = 64;
    const int num_dish_blocks = (num_dishes + block_size - 1) / block_size;
#pragma omp parallel
    {
        std::vector<std::complex<float>> row(num_rows), white(history + num_rows);
        std::vector<kotekan::int4x2_swapped_withoffset_t> values(block_size * num_rows);
        WolaScratch scratch;
        const bool sky_noise = !noise_sources.empty() || !pulses.empty();
        if (sky_noise)
            scratch.rows.resize(std::size_t(num_polarizations) * block_size * num_rows);
        if (!noise_sources.empty()) {
#ifdef WITH_FFTW
            scratch.fft = fft_buffer(std::size_t(block_size) * 2 * wola_size);
#endif
            scratch.spectrum.resize(2 * (2 * max_alias + 1) * wola_size);
            scratch.delay.resize(wola_size);
            scratch.value.resize(wola_size);
        }
        if (!pulses.empty()) {
#ifdef WITH_FFTW
            scratch.pulse_fft = fft_buffer(pulse_size);
#endif
            scratch.pulse_delay.resize(pulse_size);
        }
#pragma omp for schedule(dynamic)
        for (std::ptrdiff_t item = 0; item < num_frequencies * num_dish_blocks; ++item) {
            const std::ptrdiff_t f = item / num_dish_blocks;
            const int d0 = int(item % num_dish_blocks) * block_size;
            const int d1 = std::min(d0 + block_size, num_dishes);
            const std::int64_t rel0 = frame_seq + t_begin - first_fpga_seq_num;
            if (sky_noise)
                std::fill(scratch.rows.begin(), scratch.rows.end(), 0.0f);
            if (!noise_sources.empty())
                noise_source_rows(f, d0, d1, rel0, num_rows, scratch);
            if (!pulses.empty())
                pulse_rows(f, d0, d1, rel0, num_rows, scratch);
            for (int p = 0; p < num_polarizations; ++p) {
                const std::ptrdiff_t block = (f * num_polarizations + p) * num_dishes + d0;
                const std::ptrdiff_t block_end = block + (d1 - d0);
                for (std::ptrdiff_t e = block; e < block_end; ++e) {
                    std::fill(row.begin(), row.end(), 0.0f);
                    for (std::ptrdiff_t s = 0; s < num_sources; ++s) {
                        if (!sources[s].track.empty()) {
                            // Interpolate the coefficient linearly within the frame
                            const int d = d0 + int(e - block);
                            const std::complex<float> g0 = tone_coefficient(
                                sources[s], f, p, d, track_begin[s][0], track_begin[s][1]);
                            const std::complex<float> dg =
                                tone_coefficient(sources[s], f, p, d, track_end[s][0],
                                                 track_end[s][1])
                                - g0;
                            for (int t = 0; t < num_rows; ++t)
                                row[t] += (g0 + float(double(t_begin + t) / num_times) * dg)
                                          * tones[s * num_rows + t];
                            continue;
                        }
                        const std::complex<float> g = geometry[s * num_elements + e];
                        if (g == 0.0f)
                            continue;
                        for (int t = 0; t < num_rows; ++t)
                            row[t] += g * tones[s * num_rows + t];
                    }
                    if (sky_noise) {
                        const std::complex<float>* const rows =
                            &scratch.rows[(std::ptrdiff_t(p) * (d1 - d0) + (e - block)) * num_rows];
                        for (int t = 0; t < num_rows; ++t)
                            row[t] += rows[t];
                    }
                    if (has_noise[e] && table_noise()) {
                        for (int t = 0; t < history + num_rows; ++t) {
                            const std::uint64_t hash =
                                splitmix64(seed * 0x2545f4914f6cdd1dULL + index[t] + e);
                            white[t] = rayleigh[hash >> 48] * phasor[(hash >> 32) & 0xffff];
                        }
                        for (int t = 0; t < num_rows; ++t) {
                            std::complex<float> value = 0;
                            for (int l = 0; l <= history; ++l)
                                value += noise_filter[l] * white[history + t - l];
                            row[t] += value;
                        }
                    } else if (has_noise[e]) {
                        for (int t = 0; t < num_rows; ++t)
                            row[t] += box_muller(seed, noise_rms, index[t] + e);
                    }
                    // The arguments are (imaginary, real)
                    for (int t = 0; t < num_rows; ++t)
                        values[(e - block) * num_rows + t] = kotekan::int4x2_swapped_withoffset_t(
                            quantize(row[t].imag()), quantize(row[t].real()));
                }
                for (int t = 0; t < num_rows; ++t)
                    for (std::ptrdiff_t e = block; e < block_end; ++e)
                        frame[std::ptrdiff_t(t_begin + t) * num_elements + e] =
                            values[(e - block) * num_rows + t];
            }
        }
    }
}
