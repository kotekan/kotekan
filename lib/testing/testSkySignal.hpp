#ifndef TEST_SKY_SIGNAL_HPP
#define TEST_SKY_SIGNAL_HPP

#include "Config.hpp"         // for Config
#include "DataType.hpp"       // for int4x2_swapped_withoffset_t
#include "kotekanLogging.hpp" // for FATAL_ERROR_NON_OO

#include <algorithm> // for find
#include <array>     // for array
#include <cmath>     // for ldexp, M_PI
#include <complex>   // for complex
#include <cstddef>   // for ptrdiff_t
#include <cstdint>   // for int64_t, uint64_t
#include <string>    // for string
#include <utility>   // for pair
#include <vector>    // for vector

#ifdef WITH_FFTW
#include <fftw3.h> // for fftwf_plan
#endif

/// A 64-bit hash (the splitmix64 finalizer), for reproducible test patterns
inline std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

/**
 * @brief Simulated packet loss, shared by the test generators `inventPLMask` and `inventVoltage`.
 *
 * Random loss drops whole packets. A packet holds 16 FPGA samples of 4 consecutive frequencies, for
 * all dishes and polarizations; the packet of FPGA sample `seq` and local frequency index `f` is
 * `(p, q) = (seq / 16, f / 4)`. It is lost with probability `loss_rate`:
 *
 *     splitmix64(((p << 16) | q) ^ splitmix64(loss_seed)) < loss_rate * 2^64
 *
 * In addition, all samples in `loss_boxes` are lost. Boxes may begin and end at any even sample,
 * the resolution of the packet loss mask. python/integration-tests/check_packetloss.py reproduces
 * this.
 *
 * @conf loss_boxes  List of [begin, end), FPGA samples, multiples of 2. Default: none.
 * @conf loss_rate   Float, in [0, 1). Default 0.
 * @conf loss_seed   Int. Default 1.
 */
class testPacketLoss {
public:
    testPacketLoss(const kotekan::Config& config, const std::string& unique_name) :
        boxes(config.get_default<std::vector<std::pair<std::int64_t, std::int64_t>>>(
            unique_name, "loss_boxes", {})),
        loss_rate(config.get_default<double>(unique_name, "loss_rate", 0)),
        threshold(std::uint64_t(std::ldexp(loss_rate, 64))),
        seed_hash(splitmix64(config.get_default<std::uint64_t>(unique_name, "loss_seed", 1))) {
        if (!(loss_rate >= 0 && loss_rate < 1))
            FATAL_ERROR_NON_OO("testPacketLoss: loss_rate={:g} must be in [0, 1)", loss_rate);
        for (const auto& [begin, end] : boxes)
            if (begin % 2 != 0 || end % 2 != 0)
                FATAL_ERROR_NON_OO("testPacketLoss: loss box [{:d}, {:d}) must begin and end at "
                                   "even FPGA samples",
                                   begin, end);
    }

    /// Whether FPGA sample `seq` (>= 0) of local frequency index `freq` is lost
    bool lost(const std::int64_t seq, const int freq) const {
        for (const auto& [begin, end] : boxes)
            if (seq >= begin && seq < end)
                return true;
        const std::uint64_t key = (std::uint64_t(seq / 16) << 16) | std::uint64_t(freq / 4);
        return splitmix64(key ^ seed_hash) < threshold;
    }

private:
    const std::vector<std::pair<std::int64_t, std::int64_t>> boxes;
    const double loss_rate;
    const std::uint64_t threshold; // loss_rate * 2^64
    const std::uint64_t seed_hash;
};

/**
 * @brief Simulated bad feeds, shared by the test generators `inventBFMask` and `inventVoltage`.
 *
 * Time is divided into periods of `bad_feed_change_in_samples` FPGA samples, starting at
 * `first_fpga_seq_num`. In period `k` (>= 0), `n = min + h(k, 0) mod (max - min + 1)` inputs are
 * bad, with `[min, max]` = `bad_feed_count`. They are the first `n` distinct values of
 * `h(k, i) mod I` for i = 1, 2, ..., where `I` is the number of inputs, input `p * num_dishes + d`
 * is polarization `p` of dish `d` (the order of the bad feed mask), and
 *
 *     h(k, i) = splitmix64(((k << 16) | i) ^ splitmix64(bad_feed_seed))
 *
 * There are no bad feeds before `first_fpga_seq_num`.
 * python/integration-tests/check_badfeeds.py reproduces this.
 *
 * @conf bad_feed_change_in_samples Int. Default 0: no bad feeds.
 * @conf bad_feed_count             [min, max], 0 <= min <= max <= I. Default [3, 5].
 * @conf bad_feed_seed              Int. Default 1.
 * @conf first_fpga_seq_num         Int. Default 0.
 * @conf num_polarizations, num_dishes Int.
 */
class testBadFeeds {
public:
    testBadFeeds(const kotekan::Config& config, const std::string& unique_name) :
        num_inputs(config.get<int>(unique_name, "num_polarizations")
                   * config.get<int>(unique_name, "num_dishes")),
        change(config.get_default<std::int64_t>(unique_name, "bad_feed_change_in_samples", 0)),
        count(config.get_default<std::vector<int>>(unique_name, "bad_feed_count", {3, 5})),
        seed_hash(splitmix64(config.get_default<std::uint64_t>(unique_name, "bad_feed_seed", 1))),
        first_fpga_seq_num(config.get_default<std::int64_t>(unique_name, "first_fpga_seq_num", 0)) {
        if (change < 0)
            FATAL_ERROR_NON_OO("testBadFeeds: bad_feed_change_in_samples={:d} must not be negative",
                               change);
        if (!(count.size() == 2 && 0 <= count[0] && count[0] <= count[1] && count[1] <= num_inputs))
            FATAL_ERROR_NON_OO("testBadFeeds: bad_feed_count must be [min, max] with 0 <= min <= "
                               "max <= {:d}",
                               num_inputs);
    }

    /// The length of a period in FPGA samples, or 0 if there are no bad feeds
    std::int64_t get_change_in_samples() const {
        return change;
    }

    /// The bad inputs at FPGA sample `seq`
    std::vector<int> bad_inputs(const std::int64_t seq) const {
        std::vector<int> bad;
        if (change == 0 || seq < first_fpga_seq_num)
            return bad;
        const std::uint64_t k = (seq - first_fpga_seq_num) / change;
        const int n = count[0] + int(hash(k, 0) % std::uint64_t(count[1] - count[0] + 1));
        for (std::uint64_t i = 1; int(bad.size()) < n; ++i) {
            const int input = int(hash(k, i) % std::uint64_t(num_inputs));
            if (std::find(bad.begin(), bad.end(), input) == bad.end())
                bad.push_back(input);
        }
        return bad;
    }

private:
    std::uint64_t hash(const std::uint64_t k, const std::uint64_t i) const {
        return splitmix64(((k << 16) | i) ^ seed_hash);
    }

    const int num_inputs;
    const std::int64_t change;
    const std::vector<int> count;
    const std::uint64_t seed_hash;
    const std::int64_t first_fpga_seq_num;
};

/**
 * @brief Point-source tones plus noise as channelized F-engine voltages, for test generators.
 *
 * A source with amplitude `A`, phase `φ`, direction `n = (n_x, n_y)` in the telescope grid frame
 * (the convention of the `setBBBeams` beam positions) and `k` tone cycles per frame contributes
 *
 *     E[d,p](f,t) = A w_p exp(iφ) exp(2πi k (t - t0) / T) exp(-2πi ν_f τ_d)
 *
 * to dish `d`, polarization `p`, coarse channel `f` and FPGA sample `t`. Here `t0` is
 * `first_fpga_seq_num`, `T` is `num_times`, `ν_f = ν_0 ± (channel + k/T) Δν` is the tone
 * frequency, and `r_d` is the dish position, computed from `telescope.dish_inputs` (not via
 * `Telescope`). As in `Telescope`, Nyquist zone `z` (`telescope.nyquist_zone`, default 1) has
 * `ν_0 = floor(z/2) adc_frequency` and the sign `+` for odd and `-` for even zones. The
 * delay is `τ_d = -z_s n·r_d / c` with `z_s = +1` in odd and `-1` in even zones: a dish
 * displaced towards the source receives it earlier, and even zones conjugate the signal (see
 * `Telescope::nyquist_zone`). This is the convention of RadioTelescopeFEngine.jl, for which the
 * `calcBBPhase` beam with position `n_b` peaks at `n = n_b`. Dishes not listed in `dish_inputs`, or
 * listed with `type: Missing`, receive nothing.
 *
 * Noise is complex Gaussian with standard deviation `noise_rms` per component, independent per
 * input. It repeats every `noise_period_frames` frames; with 0 it does not repeat. Values are
 * rounded and clamped to [-7, +7]; -8 is reserved as the no-data value.
 *
 * **F-engine channel shape** (`fengine_num_taps` > 0). The F-engine PFB has the prototype
 * `h = pfb_prototype(num_samples_per_frame, fengine_num_taps, fengine_window)` of length
 * `L = N M` (`N = num_samples_per_frame`, `M = fengine_num_taps`), with the channel response
 *
 *     H(x) = Σ_r h[r] cos(2π x (r - (L-1)/2) / N) / Σ_r h[r]
 *
 * at `x` channel widths from the channel centre (zero phase, `H(0) = 1`). A tone at `δ = k/T`
 * then has the coefficient
 *
 *     A w_p exp(iφ) Σ_{j=-2..2} H(δ + j) exp(-2πi ν_{f+j} τ_d)
 *
 * in place of the one above: in channel `f` it is the sum of the tone lines at `δ` of the
 * channels `f + j`, with their sky frequencies `ν_{f+j} = ν_0 ± (channel + j + δ) Δν`. A
 * source's `channels` restricts its lines to the listed coarse channels; their aliases into
 * the neighbouring channels remain. The noise is white noise filtered at the coarse sample rate
 * with an FIR `q` of `M` taps whose autocorrelation is that of the F-engine output,
 *
 *     Σ_l q[l] q[l+m] = ρ[m] / ρ[0],   ρ[m] = Σ_r h[r] h[r + m N],   0 <= m < M,
 *
 * so that its spectrum is `P(δ) = Σ_j H(δ + j)^2`, normalized to `∫ P = 1` over a channel, and
 * `noise_rms` is still its standard deviation. `q` is the minimum-phase factor of `ρ`, computed
 * with Bauer's method (the rows of the Cholesky factor of the Toeplitz matrix of `ρ` converge to
 * it). python/integration-tests/kit.py reproduces `h`, `H`, `P` and the tone coefficients.
 *
 * With `fengine_num_taps` > 0 or `noise_period_frames: 0` the white noise comes from tables of
 * the Rayleigh quantiles and of phasors, indexed by hash bits, instead of Box-Muller.
 *
 * **Drifting tones.** A source with `track` instead of `direction` moves: its direction is
 * interpolated linearly between the track points `[seq, n_x, n_y]` and held at the first and
 * last point outside them. The coefficient is computed for the directions at the start and the
 * end of each frame and interpolated linearly (as a complex number) within the frame.
 *
 * **Noise sources.** A noise source is the same complex Gaussian sky noise in every dish, with
 * the geometric delay `τ_d` at every frequency, independent of the receiver noise
 * and without repetition. Its power per component is `snr noise_rms^2` in each input, times
 * `w_p^2`, with the spectrum of the receiver noise. It is synthesized by weighted overlap-add
 * in blocks of `N_b = 4096` samples, a hop of 2048 samples and the window
 * `w[n] = sin(π (n + 1/2) / N_b)`, whose squares add to 1 for overlapping blocks. Block `b`
 * starts at sample `t0 + 2048 b`. Its spectrum in channel `f` and input `d` is
 *
 *     Y_d[k] = Σ_j H(δ_k + j) a(f + j, k, b) exp(-2πi ν_{f+j}(δ_k) τ_d),   |j| <= 2,
 *
 * with `δ_k = k / N_b` in [-1/2, 1/2), the sky frequency `ν_{f+j}(δ) = ν_0 ± (channel + j + δ)
 * Δν`, and complex Gaussian amplitudes `a` per line, bin and block from a hash, shared by all
 * inputs. The block is its inverse FFT times `w`. Without the channel shape only `j = 0` exists
 * and `H = 1`. The amplitudes are scaled so that the power is exact: `E|a|^2 = 2 snr
 * noise_rms^2 / Σ_k Σ_j H(δ_k + j)^2`. python/integration-tests/kit.py (`source_visibility`)
 * gives the covariance between inputs. Noise sources and tracks need `noise_period_frames: 0`;
 * noise sources need FFTW.
 *
 * A noise source's `spectrum` multiplies `E|a|^2` in each bin by the relative power
 *
 *     S(ν) = S_0 (ν / ν_0)^α + Σ_l S_l exp(-(ν - ν_l)^2 / (2 σ_l^2))
 *
 * at its sky frequency (default `S = 1`). With `unpolarized` the two polarizations carry
 * independent fields of equal power (times `w_p^2`); otherwise one field, times `w_0` and `w_1
 * exp(i z_s pol_phase)`, so that `pol_phase` is the phase of polarization 1 on the sky. A
 * source with `track` moves as a drifting tone does; its direction is taken at the centre of
 * each block. `channels` restricts the lines that emit, as for tones. The sources are summed per
 * input before the inverse FFT of each block, and the spectra of sources with the same
 * direction and polarization before their delays are applied.
 *
 * **Pulses.** A pulse is complex Gaussian sky noise like a noise source, modulated in time and
 * dispersed. Each line `c = f + j` emits white noise `x_c(s)`, a hash of (pulse, line, FPGA
 * sample), times `sqrt(I(s - s_p))` with the Gaussian intensity `I(u) = exp(-4 ln 2 (u /
 * fwhm)^2)`, zero for `|u| > 4 fwhm`. A line `c` arrives with the dispersion delay
 *
 *     Δt(ν) = K_DM dm (ν^-2 - ν_ref^-2)
 *
 * (`K_DM`, as in `basebandApiManager`) at every sky frequency `ν` within it. The delay at the line
 * centre is an integer shift `k_c` of the emitted samples plus a fractional delay `ε_c`. The
 * rest is the residual chirp: in bin `δ` (channel widths) the phase `Φ_c(δ) = 2π z_s K_DM dm
 * (-x^2 / (ν_c^2 (ν_c + x)))` with `x = δ Δν` (Δν negative in even zones), whose group delay is
 * `Δt(ν_c + x) - Δt(ν_c)`. Channel f holds
 *
 *     Y_d[k] = Σ_j H(δ_k + j) X_{f+j}[k] exp(-i Φ_{f+j}(δ_k) - 2πi δ_k ε_{f+j})
 *              exp(-2πi ν_{f+j}(δ_k) τ_d),   |j| <= 2,
 *
 * computed by overlap-save in blocks of `N_p` samples (a power of 2, at least 4096) whose first
 * and last samples are discarded: the largest residual delay before and after the line centre
 * over all configured channels, each plus `pulse_margin` = 2048 samples for the tails of the
 * band edges. So delays longer than a block carry over and nothing wraps around. Block `b`
 * outputs the samples `[b V, (b + 1) V)` relative to `first_fpga_seq_num`, `V = N_p` minus the
 * discarded samples. `snr` is the power at the peak relative to the receiver noise, with the
 * spectrum of the receiver noise. python/integration-tests/kit.py (`pulse_response`) gives
 * the expected power. `pulse_block_size` sets a larger block. Pulses need
 * `noise_period_frames: 0` and FFTW.
 *
 * @conf sources              List of objects, each with `amplitude` (LSB), `direction`
 *                            ([n_x, n_y]) or `track` (list of [seq, n_x, n_y], increasing
 *                            seq), `tone_cycles_per_frame` (integer), optional `phase`
 *                            (radians, default 0), optional `pol` ([w_0, w_1], default [1, 1]),
 *                            optional `window` ([begin, end), FPGA samples; default: always
 *                            on), optional `active_inputs` (as below; default: all inputs) and
 *                            optional `channels` (coarse channels; default: all)
 * @conf noise_sources        List of objects, each with `snr` (power relative to the receiver
 *                            noise), `direction` ([n_x, n_y]) or `track` (as for `sources`),
 *                            optional `pol` ([w_0, w_1], default [1, 1]), optional `pol_phase`
 *                            (radians, default 0), optional `unpolarized` (bool, default
 *                            false), optional `spectrum` ({`continuum`: [S_0, ν_0 (Hz), α],
 *                            `lines`: list of [S_l, ν_l (Hz), σ_l (Hz)]}, each optional),
 *                            optional `active_inputs` and optional `channels`. Default: none.
 * @conf pulses               List of objects, each with `snr` (peak power relative to the
 *                            receiver noise), `direction` ([n_x, n_y]), `peak_seq` (FPGA
 *                            sample of the peak at `reference_frequency`), `fwhm_samples`
 *                            (intensity), optional `dm` (pc cm^-3, default 0), optional
 *                            `reference_frequency` (Hz, default 715e6), optional `pol`,
 *                            optional `active_inputs` and optional `channels` (coarse
 *                            channels whose lines emit, as for `sources`). Default: none.
 * @conf pulse_block_size     Int. The overlap-save block of the pulses, a power of 2 at least
 *                            the size chosen from the delays. Default: that size.
 * @conf noise_rms           Float. Default 0.
 * @conf seed                 Int. Noise seed. Default 1.
 * @conf noise_period_frames  Int. 0: the noise does not repeat. Default 4.
 * @conf fengine_num_taps     Int. Taps of the F-engine PFB; 0: no channel shape. Default 0.
 * @conf fengine_window       String. Window of the F-engine PFB prototype, see
 *                            `pfb_window_from_string`. Default hamming.
 * @conf active_inputs        List of [dish, polarization]. If set, all other inputs are zero.
 *                            A source's own `active_inputs` further restricts that source.
 * @conf first_fpga_seq_num   Int. Default 0.
 */
class testSkySignal {
public:
    struct Source {
        float amplitude;
        double phase;
        double n_x, n_y;
        std::vector<std::array<double, 3>> track; // [seq, n_x, n_y]; empty: fixed direction
        int tone_cycles_per_frame;
        float pol[2];
        bool windowed;
        std::int64_t window_begin, window_end;
        std::vector<bool> active;     // [P][D]; empty: all inputs
        std::vector<int> channels;    // coarse channels; empty: all
        std::vector<double> response; // H(δ + j), |j| <= max_alias
    };

    struct NoiseSource {
        float amplitude; // of the line amplitudes a per component
        double n_x, n_y;
        std::vector<std::array<double, 3>> track; // [seq, n_x, n_y]; empty: fixed direction
        float pol[2];
        double pol_phase;
        bool unpolarized;
        std::vector<bool> active;                 // [P][D]; empty: all inputs
        std::vector<int> channels;                // the lines that emit; empty: all
        bool flat;                                // no spectrum: S = 1
        double continuum[3];                      // S_0, ν_0, α
        std::vector<std::array<double, 3>> lines; // S_l, ν_l, σ_l
    };

    struct Pulse {
        float amplitude; // of the emitted samples per component
        double n_x, n_y;
        float pol[2];
        std::vector<bool> active;   // [P][D]; empty: all inputs
        std::int64_t peak;          // relative to first_fpga_seq_num
        double fwhm;                // [samples]
        double dm;                  // [pc cm^-3]
        double reference_frequency; // [Hz]
        std::vector<int> channels;  // the lines that emit; empty: all
    };

    /// The dispersion constant [Hz^2 s / (pc cm^-3)], as `basebandApiManager::K_DM`
    static constexpr double K_DM = 1.6021766208e-19 * 1.6021766208e-19 / 2 / M_PI / 4 / M_PI
                                   / 8.854187817620389e-12 / 9.10938356e-31 / 299792458.0
                                   * (3.0856775813057292e+16 / (1e-2 * 1e-2 * 1e-2));

    testSkySignal(const kotekan::Config& config, const std::string& unique_name,
                  const int num_times, const std::vector<int>& frequency_channels,
                  const int num_polarizations, const int num_dishes);
    ~testSkySignal();
    testSkySignal(const testSkySignal&) = delete;
    testSkySignal& operator=(const testSkySignal&) = delete;

    const std::vector<Source>& get_sources() const {
        return sources;
    }

    /// The period of the noise in FPGA samples; 0: the noise does not repeat
    std::int64_t get_noise_period() const {
        return noise_period;
    }

    /// Fill rows [t_begin, t_end) of a [T, F, P, D] frame whose first sample is `frame_seq`.
    /// With `periodic_only`, sources with a time window are left out.
    void fill(kotekan::int4x2_swapped_withoffset_t* frame, std::int64_t frame_seq, int t_begin,
              int t_end, bool periodic_only) const;

private:
    struct WolaScratch;

    // The noise index of element 0 at FPGA sample `seq`
    std::uint64_t noise_index(std::int64_t seq) const;

    // The table-based noise, with `noise_filter`
    bool table_noise() const {
        return !noise_filter.empty();
    }

    // Whether input (p, d) carries signal, for a source with the inputs `source_active`
    bool input_on(const std::vector<bool>& source_active, int p, int d) const;

    // The coefficient of tone `src` in input (p, d) of channel f for the direction (n_x, n_y)
    std::complex<float> tone_coefficient(const Source& src, std::ptrdiff_t f, int p, int d,
                                         double n_x, double n_y) const;

    // The direction along `track` at FPGA sample `seq`
    static std::array<double, 2> track_direction(const std::vector<std::array<double, 3>>& track,
                                                 double seq);

    // The relative power S(ν) of noise source `src` at sky frequency `nu`
    static double noise_spectrum(const NoiseSource& src, double nu);

    // The noise sources in channel f and dishes [d0, d1) for `num_rows` samples from `rel0`
    // (relative to first_fpga_seq_num), into `scratch.rows` [P][d - d0][row]
    void noise_source_rows(std::ptrdiff_t f, int d0, int d1, std::int64_t rel0, int num_rows,
                           WolaScratch& scratch) const;

    // The dispersion delay of pulse `pulse` at sky frequency `nu`, in samples
    double dispersion_delay(const Pulse& pulse, double nu) const;

    // The pulses in channel f and dishes [d0, d1), added to `scratch.rows` as above
    void pulse_rows(std::ptrdiff_t f, int d0, int d1, std::int64_t rel0, int num_rows,
                    WolaScratch& scratch) const;

    const int num_times;
    const std::vector<int> frequency_channels;
    const std::ptrdiff_t num_frequencies;
    const int num_polarizations, num_dishes;
    const std::ptrdiff_t num_elements;
    const std::int64_t first_fpga_seq_num;
    const float noise_rms;
    const std::uint64_t seed;
    const std::int64_t noise_period;

    // Dishes, inputs and frequencies
    std::vector<bool> exists;                // [D]
    std::vector<bool> active;                // [P][D]
    std::vector<double> pos_x, pos_y, pos_z; // [D], grid frame [m]
    double freq0, channel_width;             // [Hz]; the width is negative in even zones
    double zone_sign;                        // +1 in odd, -1 in even Nyquist zones
    int max_alias;                           // the lines f + j, |j| <= max_alias, in channel f

    std::vector<Source> sources;
    std::vector<std::complex<float>> geometry; // [source][F][P][D]; 0 for tracked sources
    std::vector<NoiseSource> noise_sources;
    // The noise sources with the same direction and polarization
    std::vector<std::vector<std::size_t>> noise_groups;
    // For noise sources: H(δ_k + j) [j][k] and the window w[n]
    std::vector<float> wola_response;
    std::vector<float> wola_window;
#ifdef WITH_FFTW
    fftwf_plan wola_plan = nullptr; // in-place inverse FFT of N_b samples
#endif
    std::vector<Pulse> pulses;
    // For pulses: the overlap-save block, the samples discarded before and after the valid
    // outputs, H(δ_k + j) [j][k] on its bins, and the inverse and forward FFT plans
    int pulse_size = 0, pulse_before = 0, pulse_after = 0;
    std::vector<float> pulse_response;
#ifdef WITH_FFTW
    fftwf_plan pulse_backward = nullptr, pulse_forward = nullptr;
#endif
    std::vector<bool> has_noise; // [F][P][D]
    // For table-based noise: the FIR applied to white noise, noise_rms q (one tap: white), and
    // the tables of Rayleigh quantiles and of phasors
    std::vector<float> noise_filter;
    std::vector<float> rayleigh;
    std::vector<std::complex<float>> phasor;
};

#endif // TEST_SKY_SIGNAL_HPP
