"""T12 loading and quantization efficiency: every requantization must load its output and keep
the signal of a correlated source as its model predicts.

Input: complex Gaussian noise of `INPUT_RMS` LSB per component (receiver noise plus source) with
the F-engine channel shape (`fengine_num_taps` 4, Hamming), without repetition, in which a
correlated noise source at zenith (kit.source_visibility) has the power ratio `snr` per input,
rounded to int4 (T0). The variants `rms1.5` to `rms4` have a weak source (snr = `WEAK_SNR` / D,
so that the BB beam on it is not compressed), `frb` and `bright` a strong one. `fengine` reads a
RadioTelescopeFEngine.jl file instead: its input statistics are measured from the written
voltages. One BB beam and one FRB2 beam point at the source.

Models, per output:
- Upchannelizer (every U, CHIME shares U = 128 with HFB), per fine channel: the int4 rms, the
  fraction at ±7 and the mean against a reference simulation of the chain (Gaussian noise with
  the input's autocorrelation, int4 rounding, the upchannelizer with the float16 `upchan_gain`,
  float16 and int4 rounding), which also models the light tails that the clipped int4 input
  gives the output. Reported: the analytic chain (the rounded Gaussian of the filtered input
  noise, check_upchan.output_noise), the edge under-loading of a flat gain, and the design
  target. The source correlation between inputs after the upchannelizer against the Gaussian
  chain (kit.quantized_correlation of the filtered input covariances), with the linear gain of
  the output rounding from the simulation for a weak source.
- BB, per beam and polarization: rms, saturation and mean of the integer beamformer applied to
  the written phases and scales. Use the Gaussian model with the input kurtosis, a Gaussian
  mixture over the source where it has more than 1% of the power, and the exact lattice of a
  beam with equal phases; the cross-polarization product (the source in the beam).
- FRB1: the beam sum of every sample and fine channel against Parseval's sum of the written
  upchannelized (U = 1: coarse) voltages, with the float16 gains; the bias and the scatter of
  the float16 accumulation.
- FRB2: kit.frb2_weights at the sky frequencies of the fine channels applied to the written
  FRB1 beams, within float16 rounding.
- FRB3: every code equals that of the quantizer's CPU version (correct rounding of
  (x - offset) / scale with the stored offset and scale); the quantization noise and the
  efficiency are reported.

Efficiencies are the source's correlation coefficient after a requantization over that before
it. A value passes within kit.sigma_threshold of the number of values compared.

See docs/integration-tests/T12-loading.md.
"""

import math

import numpy as np

from check_gains import unrounded_sigma
from check_upchan import (
    chains,
    fit_ratio,
    output_noise,
    pass_rule,
    read_chain,
    scalar,
    upchan_gains,
)
from kit import (
    INT4_THRESHOLDS,
    CheckFailed,
    NUM_TAPS,
    audit,
    check_codes,
    decode_bb,
    decode_int4x2,
    fengine_autocorrelation,
    fengine_shape,
    frb1_weight,
    frb2_beam_positions,
    frb2_frequencies,
    frb2_weights,
    frb3_codes,
    geometric_phases,
    grid_beam_direction,
    has_bb,
    has_value,
    input_factor,
    large_seq,
    normal_pdf,
    quantized_correlation,
    read_output,
    require,
    rounded_gaussian,
    rounding_probabilities,
    sky_frequency,
    tone_gain,
    upchan_t_star,
    upchan_window,
    value,
)

VARIANTS = ["rms1.5", "rms2", "rms2.8", "rms4", "frb", "bright", "fengine"]
# The input rms per component (receiver noise plus source) of the generated variants
INPUT_RMS = {
    "rms1.5": 1.5,
    "rms2": 2.0,
    "rms2.8": 2.8,
    "rms4": 4.0,
    "frb": 2.8,
    "bright": 2.8,
}
FENGINE_NUM_TAPS = 4
NUM_FRAMES = 3  # frames written of the upchannelized voltages and BB
# The source: S/SEFD per input WEAK_SNR / D (rms variants), a 100 Jy FRB, Cyg A (T0)
WEAK_SNR = 0.5
FRB_SNR = 0.02
BRIGHT_SNR = {"CHORDTelescope": 0.3, "CHIMETelescope": 0.06}
# The direction (angle_x, angle_y) [rad] of the NoiseSource of the RadioTelescopeFEngine.jl
# scripts (bin/<telescope>.jl), whose files `fengine` reads
FENGINE_SOURCE = (0.02, 0.03)
# A channel of a RadioTelescopeFEngine.jl file whose input rms exceeds the lower quartile by this
# factor holds one of its tones, which clip; it is left out of the statistics (CHIME has tones in
# half of its channels)
TONE_RMS_FACTOR = 1.2
NUM_SEGMENTS = 64  # time segments, for the statistical errors
# The reference simulation: samples per component, in chunks
SIM_SAMPLES = 1 << 27
SIM_CHUNK = 1 << 22
# Bins of the unrounded output of the simulation, for the linear gain of the output rounding
SIM_BINS_PER_LSB = 256
SIM_RANGE = 8
# A source with a correlation below this gets the linear model of the output rounding
WEAK_CORRELATION = 0.05
# A BB beam in which the source has more than this fraction of the power gets the Gaussian
# mixture over the source, which models its compression by the int4 input; on a finer grid
# where the source dominates, so that the conditional distribution is narrow
SOURCE_NOTABLE = 0.01
SOURCE_DOMINATED = 0.5
MIXTURE_NODES = {False: 25, True: 81}
FRB2_BEAMS = 16  # FRB2 beams checked against the FRB1 beams
# FRB3 codes may differ from correct rounding where y is within this of a rounding tie, the
# float32 resolution of y
FRB3_TIE = 1e-4
# float16 roundings per FRB1 beam value besides the accumulation over time (beamforming FFT,
# squares)
FRB1_EXTRA_ROUNDINGS = 16
FLOAT16_EPS = 2.0**-11  # half the float16 spacing at 1
LUT = decode_int4x2(np.arange(256)).astype(np.complex64)
LUT_RE = (np.arange(256) >> 4) - 8
LUT_IM = (np.arange(256) & 0xF) - 8
GAUSS_NODES, GAUSS_WEIGHTS = np.polynomial.hermite_e.hermegauss(24)
GAUSS_WEIGHTS = GAUSS_WEIGHTS / GAUSS_WEIGHTS.sum()


def source_snr(config, variant):
    if variant == "frb":
        return FRB_SNR
    if variant == "bright":
        return BRIGHT_SNR[config["telescope"]["name"]]
    return WEAK_SNR / value(config, "num_dishes")


def source_direction(variant):
    """The source direction (n_x, n_y): zenith, or that of the RadioTelescopeFEngine.jl source,
    whose delay is -(sin(angle_x) x + sin(angle_y) y) / c."""
    if variant == "fengine":
        return [math.sin(a) for a in FENGINE_SOURCE]
    return [0.0, 0.0]


def manual_beams(positions, direction):
    """Beams at `positions`, the first moved to `direction`."""
    positions = [list(p) for p in positions]
    positions[0] = direction
    return [
        {"id": b, "x_dir_grid": float(x), "y_dir_grid": float(y)}
        for b, (x, y) in enumerate(positions)
    ]


def variables(tel, config, variant):
    num_times = value(config, "num_times")
    direction = source_direction(variant)
    if variant == "fengine":
        var = {
            "first_fpga_seq_num": 0,
            "input_kind": "file",
            "voltage_file_dir": f"data/fengine_{tel}_init",
        }
    else:
        snr = source_snr(config, variant)
        sigma = INPUT_RMS[variant]
        var = {
            "first_fpga_seq_num": large_seq(config),
            "input_kind": "sky",
            "noise_rms": sigma / math.sqrt(1 + snr),
            "noise_period_frames": 0,
            "fengine_num_taps": FENGINE_NUM_TAPS,
            "noise_sources": [{"snr": snr, "direction": direction, "pol": [1, 1]}],
        }
    var["frb2_beam_layout"] = {
        "mode": "manual",
        "beams": manual_beams(frb2_beam_positions(config), direction),
    }
    names = [f"upchan_U{U}_voltage" for U in config["upchan_factors"]]
    write = {name: NUM_FRAMES for name in names}
    # FRB1 at U = 1 reads the coarse voltages, from T* on
    if has_value(config, "upchan_U1_max_channel"):
        t_star = upchan_t_star(config)
        write["voltage"] = -(-(t_star + NUM_FRAMES * num_times) // num_times)
    else:
        write["voltage"] = 1
    if has_bb(config):
        grid = [
            grid_beam_direction(config, "bb", bx, by)
            for by in range(value(config, "bb_num_beams_y"))
            for bx in range(value(config, "bb_num_beams_x"))
        ]
        var["bb_beam_layout"] = {
            "fixed_mode": "manual",
            "fixed_beams": manual_beams(grid, direction),
        }
        write.update({"bb_beams": NUM_FRAMES, "bb_phase": 1, "bb_scale": 1})
    for name in [
        "frb1_beams",
        "frb2_beams",
        "frb2_beam_positions",
        "frb3_beams",
        "frb3_beams_offsetscale",
    ]:
        write[name] = 1
    var["outputs"] = list(write)
    var["write_frames"] = write
    return var


################################################################################
# Models


def normal_cdf(u):
    """Φ(u), vectorized (erfc of Numerical Recipes, relative error below 1.2e-7)."""
    x = np.abs(np.asarray(u, dtype=float)) / math.sqrt(2)
    t = 1 / (1 + 0.5 * x)
    poly = -1.26551223 + t * (
        1.00002368
        + t
        * (
            0.37409196
            + t
            * (
                0.09678418
                + t
                * (
                    -0.18628806
                    + t
                    * (
                        0.27886807
                        + t
                        * (
                            -1.13520398
                            + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))
                        )
                    )
                )
            )
        )
    )
    tail = 0.5 * t * np.exp(-x * x + poly)
    return np.where(np.asarray(u) < 0, tail, 1 - tail)


def rounded_moments(sigma, mean=0.0, kappa=0.0, limit=7):
    """E[Q], E[Q²] and P(|Q| = limit) of signed rounding Q of y = mean + n, n with standard deviation
    `sigma` and the excess kurtosis `kappa` (Edgeworth: density φ(1 + κ He4 / 24), CDF
    Φ(t) - φ(t) κ He3(t) / 24). Arrays broadcast."""
    sigma, mean, kappa = np.broadcast_arrays(
        *(np.asarray(a, float) for a in (sigma, mean, kappa))
    )
    if limit > 7:
        # Keep the threshold axis of the conditional mixture small.
        if mean.size > 16384:
            parts = [
                rounded_moments(
                    sigma.ravel()[i : i + 16384],
                    mean.ravel()[i : i + 16384],
                    kappa.ravel()[i : i + 16384],
                    limit,
                )
                for i in range(0, mean.size, 16384)
            ]
            return tuple(np.concatenate(v).reshape(mean.shape) for v in zip(*parts))
        if sigma.min() > 2 and (np.abs(mean) + 10 * sigma < limit).all():
            return mean, mean**2 + sigma**2 + 1 / 12, np.zeros_like(mean)
    t = (np.arange(-limit, limit) + 0.5 - mean[..., None]) / sigma[..., None]
    cdf = normal_cdf(t) - normal_pdf(t) * kappa[..., None] / 24 * (t**3 - 3 * t)
    p = np.diff(cdf, prepend=0, append=1, axis=-1)
    k = np.arange(-limit, limit + 1)
    return (p * k).sum(-1), (p * k**2).sum(-1), p[..., 0] + p[..., -1]


def rounded_product(sigma_a, sigma_b, cov, mean_a=0.0, mean_b=0.0):
    """E[Q(u) Q(v)] for int4 rounding Q of jointly Gaussian u, v (standard deviations
    `sigma_a`, `sigma_b`, covariance `cov`, means), for any correlation: the integral over u of
    Q(u) E[Q(v) | u], piecewise between the rounding thresholds."""
    t = np.linspace(-12, 12, 4801)
    edges = (INT4_THRESHOLDS - mean_a) / sigma_a
    t = np.union1d(t, edges[np.abs(edges) < 12])
    u = mean_a + sigma_a * t
    s = math.sqrt(max(sigma_b**2 - cov**2 / sigma_a**2, 1e-30))
    mu = mean_b + cov / sigma_a**2 * (u - mean_a)
    m = -7 + normal_cdf((mu[:, None] - INT4_THRESHOLDS) / s).sum(axis=1)
    f = normal_pdf(t) * m
    mid = mean_a + sigma_a * (t[1:] + t[:-1]) / 2
    q = np.clip(np.floor(mid + 0.5), -7, 7)
    return float((q * (f[1:] + f[:-1]) / 2 * np.diff(t)).sum())


def input_kurtosis(sigma):
    """The fourth cumulant per component of int4-rounded Gaussian noise of `sigma`."""
    p = rounding_probabilities(sigma)
    k = np.arange(-7, 8)
    m2 = (p * k**2).sum()
    return (p * k**4).sum() - 3 * m2**2


def spectral_factor(rho):
    """The minimum-phase taps q with Σ_l q[l] q[l + m] = rho[m] (Bauer's method, as
    testSkySignal): the last row of the Cholesky factor of the banded Toeplitz matrix.
    """
    n = 256
    toeplitz = np.zeros((n, n))
    for m, r in enumerate(rho):
        toeplitz += r * (np.eye(n, k=m) + (np.eye(n, k=-m) if m else 0))
    return np.linalg.cholesky(toeplitz)[-1, n - len(rho) :][::-1]


def upchannelize(x, U, gains):
    """The upchannelizer z[u, n] = (G_u/U) Σ_s W(s) exp(-2πi c_u s) x(n U + s) of the complex
    samples x, by polyphase FFT; n runs over the outputs whose window lies inside x."""
    window = upchan_window(NUM_TAPS, U)
    n = len(x) // U - NUM_TAPS + 1
    blocks = x[: (n + NUM_TAPS - 1) * U].reshape(-1, U)
    v = sum(
        (-1) ** m * window[m * U : (m + 1) * U] * blocks[m : m + n]
        for m in range(NUM_TAPS)
    )
    v = v * np.exp(1j * np.pi * (U - 1) * np.arange(U) / U)
    return np.fft.fft(v, axis=1).T * (gains / U)[:, None]


def simulate(sigma, rho, upchans, seed):
    """The reference simulation of the upchannelizers `upchans` (list of (name, U, gains)) for
    Gaussian input noise of `sigma` per component with the normalized autocorrelation `rho`
    (lags < taps), rounded to int4: per U the counts [chunk, U, 15] of the int4 output values
    -7..7 (both components; the output is rounded to float16 first, as on the GPU) and the
    histogram [U, bins] of the unrounded output in 1/SIM_BINS_PER_LSB bins over ±SIM_RANGE, by
    name."""
    taps = spectral_factor(rho)
    rng = np.random.default_rng(seed)
    num_chunks = SIM_SAMPLES // SIM_CHUNK
    num_bins = 2 * SIM_RANGE * SIM_BINS_PER_LSB
    counts = {name: np.zeros((num_chunks, U, 15)) for name, U, _ in upchans}
    hists = {name: np.zeros((U, num_bins)) for name, U, _ in upchans}
    for c in range(num_chunks):
        w = rng.standard_normal((2, SIM_CHUNK + len(taps) - 1))
        lag = len(taps) - 1
        x = sum(t * w[:, lag - l : lag - l + SIM_CHUNK] for l, t in enumerate(taps))
        x = np.clip(np.rint(sigma * x), -7, 7)
        x = x[0] + 1j * x[1]
        for name, U, gains in upchans:
            z = upchannelize(x, U, gains)
            u = np.arange(U)[:, None]
            for part in [z.real, z.imag]:
                q = np.clip(np.rint(part.astype(np.float16).astype(float)), -7, 7)
                index = (u * 15 + q + 7).astype(np.int64).ravel()
                counts[name][c] += np.bincount(index, minlength=U * 15).reshape(U, 15)
                b = np.floor((part + SIM_RANGE) * SIM_BINS_PER_LSB)
                b = np.clip(b, 0, num_bins - 1).astype(np.int64)
                hists[name] += np.bincount(
                    (u * num_bins + b).ravel(), minlength=U * num_bins
                ).reshape(U, num_bins)
    return {name: (counts[name], hists[name]) for name, _, _ in upchans}


def simulated_moments(counts):
    """E[Q], E[Q²], P(|Q| = 7) [U] of the simulation, and their errors from the scatter between
    chunks."""
    k = np.arange(-7, 8)
    p = counts / counts.sum(axis=-1, keepdims=True)  # [chunk, U, 15]
    stats = np.stack([(p * k).sum(-1), (p * k**2).sum(-1), p[..., 0] + p[..., -1]])
    return stats.mean(axis=1), stats.std(axis=1) / math.sqrt(counts.shape[0])


def linear_gain(hist, sigma_c):
    """E_c[m(c)²] / σ_c² for the simulated output distribution `hist` [bins] and a common
    Gaussian component c of σ_c per component, m(c) = E[Q(z + c)]: the gain of the output
    rounding for the correlation of a weak source between two inputs (Bussgang's β0² for
    Gaussian z)."""
    edges = np.arange(len(hist) + 1) / SIM_BINS_PER_LSB - SIM_RANGE
    cdf = np.concatenate([[0], np.cumsum(hist)]) / hist.sum()
    points = INT4_THRESHOLDS[None, :] - sigma_c * GAUSS_NODES[:, None]
    m = -7 + (1 - np.interp(points, edges, cdf)).sum(axis=1)
    return float((GAUSS_WEIGHTS * m**2).sum()) / sigma_c**2


################################################################################
# The input


class InputModel:
    """The input statistics per component: the standard deviation `sigma` of the unrounded
    input, its normalized autocorrelation `rho` [lags < taps], the correlation coefficients
    `r_same` (inputs of one polarization) and `r_cross` (the two polarizations) that the source
    gives two inputs, and the source phases `phases` [F, D] (exp(-2πi ν τ_d)); `excluded` holds
    the indices of channels left out (tones of a RadioTelescopeFEngine.jl file)."""

    def __init__(self, sigma, rho, r_same, r_cross, phases, excluded=()):
        self.sigma, self.rho = sigma, np.asarray(rho)
        self.r_same, self.r_cross = r_same, r_cross
        self.phases = phases
        self.excluded = list(excluded)
        self.variance = rounded_gaussian(sigma)[0] ** 2  # per component, after rounding

    def efficiency(self):
        """The efficiency of the input rounding: the source correlation after over before."""
        if self.r_same == 0:
            return 1.0
        return quantized_correlation(self.sigma, self.r_same) / (
            self.variance * self.r_same
        )

    def autocovariance(self):
        """Per component, after rounding, at lags 0 .. taps - 1."""
        return np.array(
            [self.variance]
            + [quantized_correlation(self.sigma, r) for r in self.rho[1:]]
        )

    def crosscovariance(self, r):
        """Per component, between two inputs whose source gives the correlation r, at lags
        0 .. taps - 1: the source has the spectral shape of the receiver noise."""
        return np.array([quantized_correlation(self.sigma, r * c) for c in self.rho])


def solve_increasing(f, target, lo, hi):
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < target else (lo, mid)
    return (lo + hi) / 2


def phase_sums(values, phases):
    """S_p = Σ_d conj(w_d) v_pd [..., P] of values [..., F, P, D] with phases [F, D]."""
    return np.einsum("...fpd,fd->...fp", values, phases.conj().astype(np.complex64))


def input_model(out_dir, var, config, results, points):
    """The input model: for generated inputs from the config, with the written voltage checked
    against it (rms, lags, source covariance); for `fengine` measured from the written voltage
    (one frame), with the inverse of the rounding models."""
    voltage = read_output(out_dir, "voltage")
    audit(voltage, first_seq=var["first_fpga_seq_num"])
    num_times = value(config, "num_times")
    channels = np.array(value(config, "frequency_channels"))
    num_dishes = value(config, "num_dishes")
    num_lags = FENGINE_NUM_TAPS
    if var["input_kind"] == "file":
        direction = source_direction("fengine")
    else:
        direction = var["noise_sources"][0]["direction"]
    phases = geometric_phases(config, direction, sky_frequency(config, channels))
    # Per segment of the first frame: per channel the lag covariances per component, and the
    # source covariances between inputs of one polarization and across polarizations
    lags = np.zeros((NUM_SEGMENTS, len(channels), num_lags))
    same = np.zeros((NUM_SEGMENTS, len(channels)))
    cross = np.zeros((NUM_SEGMENTS, len(channels)))
    for s, rows in enumerate(np.array_split(np.arange(num_times), NUM_SEGMENTS)):
        frame = voltage.data[rows]  # [t, F, P, D]
        for part in (LUT_RE, LUT_IM):
            x = part[frame].astype(np.float32)
            lags[s] += np.transpose(
                [
                    (x[: len(rows) - m] * x[m:]).mean(axis=(0, 2, 3)) / 2
                    for m in range(num_lags)
                ]
            )
        z = LUT[frame]
        sums = phase_sums(z, phases)  # [t, F, P]
        power = (np.abs(z) ** 2).sum(axis=-1)
        same[s] = (np.abs(sums) ** 2 - power).mean(axis=(0, 2)) / (
            num_dishes * (num_dishes - 1)
        )
        cross[s] = (sums[..., 0] * sums[..., 1].conj()).real.mean(
            axis=0
        ) / num_dishes**2
    rms = np.sqrt(lags[:, :, 0].mean(axis=0))
    excluded = []
    if var["input_kind"] == "file":
        excluded = np.nonzero(rms > TONE_RMS_FACTOR * np.quantile(rms, 0.25))[
            0
        ].tolist()
    keep = np.setdiff1d(np.arange(len(channels)), excluded)
    lag, lag_e = segment_stats(lags[:, keep].mean(axis=1))
    same, same_e = segment_stats(same[:, keep].mean(axis=1))
    cross, cross_e = segment_stats(cross[:, keep].mean(axis=1))
    if var["input_kind"] == "file":
        sigma = unrounded_sigma(math.sqrt(lag[0]))
        rho = [1.0] + [
            solve_increasing(lambda r: quantized_correlation(sigma, r), c, -0.99, 0.99)
            for c in lag[1:]
        ]
        r_same = solve_increasing(
            lambda r: quantized_correlation(sigma, r), same / 2, -0.99, 0.99
        )
        # A mirrored or reordered file can still show a weak source in this direction.
        # Check the script's injected signal before using its measured covariance.
        snr = source_snr(config, "bright")
        expected = 2 * quantized_correlation(sigma, snr / (1 + snr))
        pass_rule(
            [
                scalar("voltage: F-engine source covariance", same, same_e, expected),
                scalar(
                    "voltage: F-engine cross-polarization covariance", cross, cross_e, 0
                ),
            ]
        )
        results.append(
            f"input (measured, {len(keep)} channels; tone channels "
            f"{channels[excluded].tolist()} left out): rms {math.sqrt(lag[0]):.4f} LSB per "
            f"component (unrounded σ {sigma:.4f}), channels {rms[keep].min():.4f} to "
            f"{rms[keep].max():.4f}; lags 1 to 3 before rounding "
            f"{np.round(np.array(rho[1:]), 5).tolist()}; source correlation {r_same:.5f} per "
            f"polarization (S/SEFD {r_same / (1 - r_same):.4f}), covariance across "
            f"polarizations {cross:+.5f} ± {cross_e:.5f}"
        )
        return InputModel(sigma, rho, r_same, 0.0, phases, excluded)
    snr = var["noise_sources"][0]["snr"]
    sigma = var["noise_rms"] * math.sqrt(1 + snr)
    r = snr / (1 + snr)
    model = InputModel(
        sigma, fengine_autocorrelation(fengine_shape(config)), r, r, phases
    )
    expected = model.autocovariance()
    covariance = 2 * quantized_correlation(sigma, r)
    one = np.ones(1, bool)
    points.append(
        (
            "input lags",
            lag,
            expected,
            lag_e,
            np.ones(num_lags, bool),
            [("m", np.arange(num_lags))],
        )
    )
    points.append(
        (
            "input source covariance",
            np.array([same]),
            np.array([covariance]),
            np.array([same_e]),
            one,
            [],
        )
    )
    points.append(
        (
            "input source covariance across polarizations",
            np.array([cross]),
            np.array([covariance]),
            np.array([cross_e]),
            one,
            [],
        )
    )
    results.append(
        f"input: rms {math.sqrt(lag[0]):.4f} LSB (model {math.sqrt(expected[0]):.4f}), lags 1 "
        f"to 3 {np.round(lag[1:] / lag[0], 5).tolist()} (model "
        f"{np.round(expected[1:] / expected[0], 5).tolist()}); source covariance "
        f"{same:.5f} ± {same_e:.5f} (model {covariance:.5f}), across polarizations "
        f"{cross:.5f} ± {cross_e:.5f}; efficiency of the input rounding "
        f"{covariance / 2 / expected[0] / r:.5f}"
    )
    return model


################################################################################
# Checks


def segment_stats(per_segment):
    """Mean and error of the mean over axis 0 (segments)."""
    per_segment = np.asarray(per_segment)
    return (
        per_segment.mean(axis=0),
        per_segment.std(axis=0) / math.sqrt(len(per_segment)),
    )


def byte_stats(hist):
    """E[Q], E[Q²], P(|Q| = 7) per component and the fraction of -8, from byte counts [..., 256]
    of int4x2_swapped_withoffset values (both components pooled)."""
    total = 2 * hist.sum(axis=-1)
    parts = [LUT_RE, LUT_IM]
    mean = sum(hist @ p for p in parts) / total
    square = sum(hist @ p**2 for p in parts) / total
    clipped = sum(hist @ (np.abs(p) == 7) for p in parts) / total
    nodata = sum(hist @ (p == -8) for p in parts) / total
    return mean, square, clipped, nodata


def upchan_source_model(model, U, gains, hist, sigma_z):
    """The source covariance between two inputs after the upchannelizer of factor U with the
    float16 `gains`, per fine channel, for a source at zenith: before the output rounding per
    component (cov_same [U]), and after it, summed over the components, for inputs of one
    polarization and across polarizations (model_same, model_cross [U]), and the ratio of
    the simulated linear gain to the Gaussian value. `hist` is the simulated output
    histogram [U, bins] and `sigma_z` the output σ per component before rounding."""
    # The source covariance between inputs, before the output rounding, per component
    cov_same = (
        output_noise(U, gains, model.crosscovariance(model.r_same), np.zeros(1))[0] ** 2
    )
    cov_cross = np.zeros(U)
    if model.r_cross > 0:
        cov_cross = (
            output_noise(U, gains, model.crosscovariance(model.r_cross), np.zeros(1))[0]
            ** 2
        )
    model_same = np.zeros(U)
    model_cross = np.zeros(U)
    gain_ratio = np.ones(U)
    for i in range(U):
        for cov, out in [(cov_same[i], model_same), (cov_cross[i], model_cross)]:
            if cov == 0:
                continue
            r = cov / sigma_z[i] ** 2
            # The linear gain of the simulated output rounding, smoothed by the source
            gain = linear_gain(hist[i], math.sqrt(cov))
            if out is model_same:
                gain_ratio[i] = gain / tone_gain(0, sigma_z[i])[0] ** 2
            if r < WEAK_CORRELATION:
                out[i] = 2 * gain * cov
            else:
                out[i] = 2 * rounded_product(sigma_z[i], sigma_z[i], cov)
    return cov_same, model_same, model_cross, gain_ratio


def check_upchan(
    out_dir, var, config, model, sims, results, points, summary, frb1_power
):
    """Every upchannelizer: per fine channel the int4 statistics against the simulation, and the
    source covariance between inputs against the Gaussian chain."""
    num_dishes = value(config, "num_dishes")
    autocov = model.autocovariance()
    for chain, U, t_star in chains(config):
        name = f"{chain}_voltage"
        data, slots, rel = read_chain(out_dir, var, config, chain, U, t_star)
        keep = ~np.isin(slots, model.excluded)
        data, slots = data[:, keep], slots[keep]
        gains = upchan_gains(config, chain)
        phases = model.phases[slots].astype(np.complex64)  # [slot, D]
        hist = np.zeros((NUM_SEGMENTS, U, 256))
        same = np.zeros((NUM_SEGMENTS, U))
        cross = np.zeros((NUM_SEGMENTS, U), complex)
        power = np.zeros(data.shape[:3])  # [T̄, slot, U], for FRB1
        rows = np.array_split(np.arange(data.shape[0]), NUM_SEGMENTS)
        u_index = (256 * np.arange(U))[None, None, :, None]
        for s, row in enumerate(rows):
            seg = data[row]  # [t, slot, U, I]
            hist[s] = np.bincount(
                (seg.astype(np.int64) + u_index).ravel(), minlength=256 * U
            ).reshape(U, 256)
            values = LUT[seg].reshape(
                *seg.shape[:3], 2, num_dishes
            )  # [t, slot, U, P, D]
            sq = (np.abs(values) ** 2).sum(axis=-1)  # [t, slot, U, P]
            power[row] = sq.sum(axis=-1)
            sums = np.einsum("tsupd,sd->tsup", values, phases.conj())
            n = seg.shape[0] * seg.shape[1]
            same[s] = (np.abs(sums) ** 2 - sq).sum(axis=(0, 1, 3)) / (
                2 * num_dishes * (num_dishes - 1) * n
            )
            cross[s] = (sums[..., 0] * sums[..., 1].conj()).sum(axis=(0, 1)) / (
                num_dishes**2 * n
            )
        frb1_power[U] = (power, slots)
        del data
        stats = [segment_stats(x) for x in byte_stats(hist)]
        (mean, mean_e), (square, square_e), (clip, clip_e), (nodata, _) = stats
        require(not nodata.any(), f"{name}: -8 in the used slots")
        sim_stats, sim_errors = simulated_moments(sims[chain][0])
        u = np.arange(U)
        axes = [("u", u)]
        ok = np.ones(U, bool)
        for label, measured, error, i in [
            ("mean", mean, mean_e, 0),
            ("rms²", square, square_e, 1),
            ("±7", clip, clip_e, 2),
        ]:
            sigma = np.sqrt(error**2 + sim_errors[i] ** 2)
            points.append((f"{name} {label}", measured, sim_stats[i], sigma, ok, axes))
        # The analytic chain: the filtered input noise, rounded as a Gaussian
        sigma_z, _, _ = output_noise(U, gains, autocov, np.zeros(1))
        chain_rms = np.array([rounded_gaussian(s)[0] for s in sigma_z])
        target = rounded_gaussian(
            0.8
            * math.sqrt((upchan_window(NUM_TAPS, U) ** 2).sum() / U)
            * math.sqrt(model.variance)
        )[0]
        (
            cov_same,
            model_same,
            model_cross,
            gain_ratio,
        ) = upchan_source_model(model, U, gains, sims[chain][1], sigma_z)
        same_m, same_e = segment_stats(same)
        cross_m, cross_e = segment_stats(cross.real)
        points.append(
            (
                f"{name} source covariance",
                same_m,
                model_same,
                same_e,
                ok,
                axes,
            )
        )
        if model.r_cross > 0:
            points.append(
                (
                    f"{name} source covariance across polarizations",
                    cross_m,
                    model_cross,
                    cross_e,
                    ok,
                    axes,
                )
            )
        # Efficiencies: the normalized source correlation after the output rounding over that
        # before it, from the least-squares gain of the measured covariance
        ratio, error = fit_ratio(same_m, model_same, same_e)
        points.append(scalar(f"{name} source covariance gain", ratio, error))
        rho_z = cov_same / sigma_z**2
        rho_out = model_same / (2 * sim_stats[1])
        efficiency = ratio * np.mean(rho_out / rho_z)
        rms = np.sqrt(square)
        edge, centre = np.argmin(sigma_z), np.argmax(sigma_z)
        summary[name] = {
            "U": U,
            "rms": (rms[edge], rms[centre]),
            "clipped": clip.mean(),
            "efficiency": (efficiency, error * np.mean(rho_out / rho_z)),
            "sky": ratio * np.mean(rho_out) / model.r_same,
        }
        results.append(
            f"{name}: rms {rms[edge]:.4f} (edge) to {rms[centre]:.4f} (centre) LSB, simulation "
            f"{math.sqrt(sim_stats[1][edge]):.4f} to {math.sqrt(sim_stats[1][centre]):.4f}, "
            f"Gaussian chain {chain_rms[edge]:.4f} to {chain_rms[centre]:.4f} (σ before "
            f"rounding {sigma_z[edge]:.3f} to {sigma_z[centre]:.3f}), design target "
            f"{target:.3f}: edge/centre {rms[edge] / rms[centre]:.3f}; ±7 {clip.mean():.2e} "
            f"(simulation {sim_stats[2].mean():.2e}, Gaussian "
            f"{np.mean([rounded_gaussian(s)[2] for s in sigma_z]):.2e}); source correlation "
            f"{np.mean(rho_out) * ratio:.5f}, x{ratio:.4f} ± {error:.4f} of the model: "
            f"efficiency {efficiency:.4f} ± {error * np.mean(rho_out / rho_z):.4f}, of the sky "
            f"{summary[name]['sky']:.4f}; linear gain of the output rounding / Gaussian "
            f"{gain_ratio.min():.4f} to {gain_ratio.max():.4f}"
        )


def bb_parameters(out_dir, config, bb):
    """Complex integer weights and fixed-point scales, one set per beam."""
    phase = read_output(out_dir, "bb_phase").data[0]
    a = phase[..., 0].astype(float) + 1j * phase[..., 1]
    scale = read_output(out_dir, "bb_scale").data[0].astype(np.int64)
    norm = np.sqrt((a.real**2 + a.imag**2).sum(axis=-1))
    require((norm > 0).all(), "bb_phase: zero weights")
    require(
        np.array_equal(scale, np.rint(value(config, "bb_gain") * 2**24 / norm)),
        "bb_scale: wrong gain normalization",
    )
    return a, scale, 127 if bb.data.dtype == np.int8 else 7


def bb_model(model, a, scale, keep, limit, lines=None):
    """Moments of the rounded voltage J = clamp((S Σ A_d E_d + 2^23) >> 24).
    Include the fourth cumulant of the independent inputs. For a source with finite
    bandwidth, average its coherent power over the lines (weights and phases).
    """
    gain = scale / 2**24
    if lines is None:
        lines = (np.ones((len(keep), 1)), model.phases[keep][:, None, :])
    weights, w = lines
    v = 2 * model.variance
    c_same = 2 * quantized_correlation(model.sigma, model.r_same)
    c_cross = 2 * quantized_correlation(model.sigma, model.r_cross)
    coherent = np.einsum("fpbd,fld->fpbl", a, w, optimize=True)  # Σ_d A_d w_d per line
    incoherent = (np.abs(a) ** 2).sum(axis=-1)
    source = np.einsum("fl,fpbl->fpb", weights, np.abs(coherent) ** 2) * c_same
    power = gain**2 * (incoherent * (v - c_same) + source)
    variance = power / 2
    sigma = np.sqrt(variance)
    mean = np.zeros_like(sigma)
    kappa = (
        gain**4
        * ((a.real**4 + a.imag**4).sum(axis=-1))
        * input_kurtosis(model.sigma)
        / variance**2
    )
    moments = rounded_moments(sigma, mean, kappa, limit)
    cross = np.einsum("fl,fbl->fb", weights, coherent[:, 0] * coherent[:, 1].conj())
    cov = gain[:, 0] * gain[:, 1] * cross * c_cross
    return moments, cov, sigma, mean, gain**2 * source / power


def convolve_power(pmf, n):
    """The n-fold convolution of `pmf` (values 0, 1, ...) with itself, by FFT."""
    size = 1 << int(math.ceil(math.log2(n * (len(pmf) - 1) + 1)))
    out = np.fft.irfft(np.fft.rfft(pmf, size) ** n, size)[: n * (len(pmf) - 1) + 1]
    return np.maximum(out, 0)


def bb_equal_phase(model, a, scale, num_dishes, limit, nodes=401):
    """Convolve the conditional int4 distribution for a beam with equal real weights.
    Apply the integer scale, rounding and clamp to the exact lattice of sums.
    """
    sigma_s = math.sqrt(model.r_same) * model.sigma
    sigma_n = math.sqrt(1 - model.r_same) * model.sigma
    x = np.linspace(-8, 8, nodes)
    w = normal_pdf(x) / normal_pdf(x).sum()
    stats = np.zeros((nodes, 4))
    for i, source in enumerate(sigma_s * x):
        cdf = normal_cdf((INT4_THRESHOLDS - source) / sigma_n)
        pmf = np.diff(np.concatenate([[0], cdf, [1]]))
        total = convolve_power(pmf, num_dishes)
        t = a * (np.arange(len(total)) - 7 * num_dishes)
        j = np.clip((t * scale + 2**23) >> 24, -limit, limit)
        stats[i] = [total @ j, total @ (j**2), total @ (np.abs(j) == limit), total @ j]
    moments = w @ stats[:, :3]
    return moments, stats[:, 3], w


def bb_mixture(model, a, w, scale, limit, nodes):
    """The output of BB beams that a source reaches, with phases a [F, K, D] (K beams and
    polarizations), source phases w [F, D] and scales [F, K]: given the source s (complex, a
    fraction r_same of the input power), the beam is the sum of independent rounded inputs,
    Gaussian with the mean S 2^-24 Σ_d a_d m(s w_d) and the summed variances (with the Edgeworth
    correction of their kurtosis), where m(u) = E[Q(u + n)] per component compresses large s;
    the average over s on a grid of nodes² points over ±5σ gives the light tails of a
    compressed source. Returns E[J], E[J²], P(|J| = 7) [F, K] per component and the
    conditional means E[J | s] [F, K, G] with their weights [G]."""
    sigma_s = math.sqrt(model.r_same) * model.sigma
    sigma_n = math.sqrt(1 - model.r_same) * model.sigma
    # m(u), the variance and the fourth cumulant of Q(u + n), tabulated on a uniform grid
    u = np.linspace(-8 * sigma_s - 1, 8 * sigma_s + 1, 4001)
    cdf = normal_cdf((INT4_THRESHOLDS[None, :] - u[:, None]) / sigma_n)
    p = np.diff(cdf, prepend=0, append=1, axis=1)
    k = np.arange(-7, 8)
    m1, m2, m3, m4 = (p @ k**n for n in range(1, 5))
    q = m2 - m1**2
    tables = np.stack([m1, q, m4 - 4 * m1 * m3 + 6 * m1**2 * m2 - 3 * m1**4 - 3 * q**2])
    x = np.linspace(-5, 5, nodes)
    weights = np.outer(normal_pdf(x), normal_pdf(x)).ravel()
    weights /= weights.sum()
    source = sigma_s * (x[:, None] + 1j * x[None, :]).ravel()  # [G]
    gain = scale / 2**24
    out = [np.zeros(scale.shape) for _ in range(3)]
    means = np.zeros((*scale.shape, len(source)), complex)
    step = max(1, (1 << 22) // (len(source) * a.shape[-1]))
    for f0 in range(0, len(a), step):
        fs = slice(f0, f0 + step)
        sw = source[None, :, None] * w[fs, None, :]  # [f, G, D]
        parts = []
        for values in (sw.real, sw.imag):
            position = (values - u[0]) / (u[1] - u[0])
            i = np.clip(position.astype(int), 0, len(u) - 2)
            t = position - i
            parts.append([tab[i] * (1 - t) + tab[i + 1] * t for tab in tables])
        (mr, qr, kr), (mi, qi, ki) = parts
        ar = a[fs].real.transpose(0, 2, 1)  # [f, D, K]
        ai = a[fs].imag.transpose(0, 2, 1)
        g = gain[fs][:, None, :]  # [f, 1, K]
        mean = g * (mr @ ar - mi @ ai) + 1j * g * (mr @ ai + mi @ ar)  # [f, G, K]
        var_re = g**2 * (qr @ ar**2 + qi @ ai**2)
        var_im = g**2 * (qr @ ai**2 + qi @ ar**2)
        k4_re = g**4 * (kr @ ar**4 + ki @ ai**4) / var_re**2
        k4_im = g**4 * (kr @ ai**4 + ki @ ar**4) / var_im**2
        re = rounded_moments(np.sqrt(var_re), mean.real, k4_re, limit)
        im = rounded_moments(np.sqrt(var_im), mean.imag, k4_im, limit)
        for n in range(3):
            out[n][fs] = weights @ ((re[n] + im[n]) / 2)
        means[fs] = (re[0] + 1j * im[0]).transpose(0, 2, 1)
    return out, means, weights


def check_bb(out_dir, var, config, model, results, points, summary):
    """BB, per beam and polarization: rms, saturation fraction and mean; per beam the product of the
    polarizations, the source power in the beam."""
    channels = np.array(value(config, "frequency_channels"))
    bb = read_output(out_dir, "bb_beams")  # [Thi, B, F, P, T]
    audit(bb, first_seq=var["first_fpga_seq_num"], frequency_channels=channels)
    a, scale, limit = bb_parameters(out_dir, config, bb)
    keep = np.setdiff1d(np.arange(len(channels)), model.excluded)
    a, scale = a[keep], scale[keep]
    num_beams = bb.data.shape[1]
    data = np.moveaxis(bb.data[:, :, keep], 4, 1)  # [Thi, T, B, F, P, ...]
    data = data.reshape(-1, *data.shape[2:])
    stats = np.zeros((3, NUM_SEGMENTS, num_beams, 2))
    products = np.zeros((NUM_SEGMENTS, num_beams), complex)
    for s, rows in enumerate(np.array_split(np.arange(data.shape[0]), NUM_SEGMENTS)):
        j = decode_bb(data[rows])
        require(
            (np.abs(j.real) <= limit).all() and (np.abs(j.imag) <= limit).all(),
            "bb_beams: reserved code",
        )
        stats[0, s] = (j.real + j.imag).mean(axis=(0, 2), dtype=float) / 2
        stats[1, s] = (j.real**2 + j.imag**2).mean(axis=(0, 2), dtype=float) / 2
        stats[2, s] = (
            (np.abs(j.real) == limit).mean(axis=(0, 2))
            + (np.abs(j.imag) == limit).mean(axis=(0, 2))
        ) / 2
        products[s] = (j[..., 0] * j[..., 1].conj()).mean(axis=(0, 2), dtype=complex)
    (mean, mean_e), (square, square_e), (clip, clip_e) = map(segment_stats, stats)
    # Resolve an unobserved saturation probability down to one count.
    clip_e = np.maximum(clip_e, 1 / (2 * len(keep) * len(data)))
    (m_mean, m_square, m_clip), cov, sigma, bias, fraction = bb_model(
        model, a, scale, keep, limit
    )
    # E[J0 J1*] = 2 B(Re V / 2) + i (B(Im V / 2) - B(-Im V / 2)), B the rounded bivariate product
    m_products = np.zeros(cov.shape, complex)
    for f in range(cov.shape[0]):
        for b in range(num_beams):
            if limit == 127:
                m_products[f, b] = cov[f, b]  # bright beams get the mixture below
                continue
            s0, s1 = sigma[f, 0, b], sigma[f, 1, b]
            mu0, mu1 = bias[f, 0, b], bias[f, 1, b]
            re = 2 * rounded_product(s0, s1, cov[f, b].real / 2, mu0, mu1)
            im = 0.0
            if abs(cov[f, b].imag) > 1e-9:
                im = rounded_product(
                    s0, s1, cov[f, b].imag / 2, mu0, mu1
                ) - rounded_product(s0, s1, -cov[f, b].imag / 2, mu0, mu1)
            m_products[f, b] = re + 1j * im
    # Beams whose phases are equal real integers for all dishes: the exact lattice model
    exact = []
    for b in range(num_beams):
        same = np.all(a[:, :, b] == a[:, :, b, :1], axis=-1) & (a[:, :, b, 0].imag == 0)
        if not same.all():
            continue
        exact.append(b)
        cache = {}
        for f in range(a.shape[0]):
            m = []
            for pol in range(2):
                key = (int(a[f, pol, b, 0].real), int(scale[f, pol, b]))
                if key not in cache:
                    cache[key] = bb_equal_phase(
                        model, *key, value(config, "num_dishes"), limit
                    )
                (
                    (m_mean[f, pol, b], m_square[f, pol, b], m_clip[f, pol, b]),
                    mk,
                    wk,
                ) = cache[key]
                m.append(mk)
            require(
                model.r_cross in (0, model.r_same),
                "bb_beams: the exact model needs the same source in both polarizations, or none",
            )
            if model.r_cross == 0:
                m_products[f, b] = 2 * m_mean[f, 0, b] * m_mean[f, 1, b]
            else:
                m_products[f, b] = 2 * (wk * m[0] * m[1]).sum()
    # Other beams with a notable source: the Gaussian mixture over the source
    mixed = [
        b
        for b in range(num_beams)
        if b not in exact and fraction[:, :, b].mean() > SOURCE_NOTABLE
    ]
    w = model.phases[keep]
    for dominated in (False, True):
        beams = [
            b
            for b in mixed
            if (fraction[:, :, b].max() > SOURCE_DOMINATED) == dominated
        ]
        if not beams:
            continue
        (mm, ms, mc), mk, wk = bb_mixture(
            model,
            a[:, :, beams].reshape(a.shape[0], -1, a.shape[-1]),
            w,
            scale[:, :, beams].reshape(a.shape[0], -1),
            limit,
            MIXTURE_NODES[dominated],
        )
        shape = (a.shape[0], 2, len(beams))
        m_mean[:, :, beams] = mm.reshape(shape)
        m_square[:, :, beams] = ms.reshape(shape)
        m_clip[:, :, beams] = mc.reshape(shape)
        mk = mk.reshape(*shape, -1)
        if model.r_cross == 0:
            m_products[:, beams] = (mk[:, 0] @ wk) * (mk[:, 1] @ wk).conj()
        elif model.r_cross == model.r_same:
            m_products[:, beams] = (mk[:, 0] * mk[:, 1].conj()) @ wk
    axes = [("beam", np.arange(num_beams)), ("pol", np.arange(2))]
    ok = np.ones((num_beams, 2), bool)
    for label, measured, error, expected in [
        ("mean", mean, mean_e, m_mean),
        ("rms²", square, square_e, m_square),
        (f"±{limit}", clip, clip_e, m_clip),
    ]:
        points.append(
            (f"bb_beams {label}", measured, expected.mean(axis=0).T, error, ok, axes)
        )
    p_mean, p_error = segment_stats(products)
    p_error = np.hypot(
        segment_stats(products.real)[1], segment_stats(products.imag)[1]
    ) / math.sqrt(2)
    points.append(
        (
            "bb_beams polarization product",
            p_mean,
            m_products.mean(axis=0),
            p_error,
            np.ones(num_beams, bool),
            [("beam", np.arange(num_beams))],
        )
    )
    # The source beam: its rms against σ before rounding (compression), and the correlation of
    # the polarizations after and before the final rounding (efficiency)
    rms = np.sqrt(square[0].mean())
    line = (
        f"bb_beams: source beam rms {rms:.4f} LSB (model {np.sqrt(m_square[:, :, 0].mean()):.4f}; "
        f"σ before rounding {sigma[:, :, 0].mean():.3f}, source {fraction[:, :, 0].mean():.1%} "
        f"of the power), ±{limit} {clip[0].mean():.4f} (model {m_clip[:, :, 0].mean():.4f}), mean "
        f"{mean[0].mean():+.5f} (model {m_mean[:, :, 0].mean():+.5f}); other beams rms "
        f"{np.sqrt(square[1:].mean()):.4f} (model {np.sqrt(m_square[:, :, 1:].mean()):.4f}), ±{limit} "
        f"{clip[1:].mean():.4f} (model {m_clip[:, :, 1:].mean():.4f}), mean "
        f"{mean[1:].mean():+.5f} (model {m_mean[:, :, 1:].mean():+.5f})"
    )
    summary["bb"] = {
        "rms": rms,
        "sigma": sigma[:, :, 0].mean(),
        "clipped": clip[0].mean(),
        "fraction": fraction[:, :, 0].mean(),
    }
    if model.r_cross > 0:
        rho_j = p_mean[0].real / (2 * math.sqrt(square[0, 0] * square[0, 1]))
        var_y = 2 * sigma[:, :, 0] ** 2  # [F, P]
        rho_y = np.mean(cov[:, 0].real / np.sqrt(var_y[:, 0] * var_y[:, 1]))
        rho_model = np.mean(m_products[:, 0].real) / (
            2 * math.sqrt(m_square[:, 0, 0].mean() * m_square[:, 1, 0].mean())
        )
        summary["bb"]["efficiency"] = rho_j / rho_y
        line += (
            f"; polarization correlation in the source beam {rho_j:.5f} (model "
            f"{rho_model:.5f}, before rounding {rho_y:.5f}): efficiency {rho_j / rho_y:.4f}"
        )
    if exact:
        line += f"; exact lattice model for beams {exact} (equal phases)"
    if mixed:
        line += f"; Gaussian mixture over the source for beams {mixed}"
    results.append(line)


def check_frb1(out_dir, var, config, model, frb1_power, results, points, summary):
    """FRB1, every sample and fine channel: the sum over all beams against Parseval's sum of the
    upchannelized (U = 1: coarse) voltage power, with output_gain and input_gain W in float16.
    """
    channels = np.array(value(config, "frequency_channels"))
    seq0 = var["first_fpga_seq_num"]
    t_star = upchan_t_star(config)
    frb1 = read_output(out_dir, "frb1_beams")  # [Ttilde, Fbar, Q, P]
    audit(frb1, first_seq=seq0 + t_star, frequency_channels=channels)
    num_slots = len(np.atleast_1d(frb1.attr("coarse_freq")))
    coarse = np.atleast_1d(frb1.attr("coarse_freq"))[:num_slots]
    factor = np.atleast_1d(frb1.attr("freq_upchan_factor"))[:num_slots]
    index = np.atleast_1d(frb1.attr("freq_upchan_index"))[:num_slots]
    data = frb1.data[:, :num_slots].astype(np.float64)
    total = data.sum(axis=(2, 3))  # [Ttilde, slot]
    squares = (data**2).sum(axis=(2, 3))
    num_beams = data.shape[2] * data.shape[3]
    del data
    gain_in = 1 / math.sqrt(num_beams)  # 1 / (2 sqrt(M N))
    w = frb1_weight(config)
    weight = sum(float(np.float16(gain_in * c)) ** 2 for c in w) / gain_in**2
    downsampling = value(config, "frb_downsampling_factor")
    lines = []
    for U in sorted(set(factor.tolist())):
        tds = downsampling // U
        gain_out = float(np.float16(1 / tds))  # 2 / (P Tds) with P = 2 polarizations
        if U == 1:
            voltage = read_output(out_dir, "voltage")  # [T, F, P, D]
            local = [list(channels).index(c) for c in coarse[factor == 1]]
            num = (voltage.data.shape[0] - t_star) // tds * tds
            power = np.zeros((num, len(local)))
            for rows in np.array_split(np.arange(num), NUM_SEGMENTS):
                seg = voltage.data[t_star + rows][:, local]
                power[rows] = (np.abs(LUT[seg]) ** 2).sum(axis=(2, 3))
            columns = np.nonzero(factor == 1)[0]
            per_slot = power
        else:
            power, slots = frb1_power[input_factor(config, U)]
            # The kernel accumulates adjacent PFB bins like consecutive time samples.
            power = power.reshape(*power.shape[:2], U, -1).transpose(0, 3, 1, 2)
            power = power.reshape(-1, len(slots), U)
            columns, per = [], []
            for f in np.nonzero(factor == U)[0]:
                k = np.nonzero(channels[slots] == coarse[f])[0]
                if not len(k) and list(channels).index(coarse[f]) in model.excluded:
                    continue
                require(len(k) == 1, f"frb1_beams: no unique input for slot {f}")
                columns.append(f)
                per.append(power[:, k[0], index[f]])
            columns = np.array(columns)
            per_slot = np.transpose(per)
        num_samples = min(per_slot.shape[0] // tds, total.shape[0])
        blocks = per_slot[: num_samples * tds].reshape(num_samples, tds, -1).sum(axis=1)
        expected = gain_out * weight * blocks
        measured = total[:num_samples, columns]
        rounding = FLOAT16_EPS * math.sqrt((tds + FRB1_EXTRA_ROUNDINGS) / 3)
        sigma = rounding * np.sqrt(squares[:num_samples, columns])
        ok = expected > 0
        require(ok.size and ok.all(), f"frb1_beams U={U}: no input power")
        ratio = measured[ok] / expected[ok] - 1
        bias, bias_e = ratio.mean(), ratio.std() / math.sqrt(ratio.size)
        # Systematic float16 effects (the beamforming phases, the squares) bias the sums by a
        # fraction of the float16 resolution; the random roundings scatter them around that
        require(
            abs(bias) <= FLOAT16_EPS,
            f"frb1_beams U={U}: the beam sums are biased by {bias:+.2e} ± {bias_e:.1e}, more "
            "than float16 rounding",
        )
        expected = expected * (1 + bias)
        points.append(
            (
                f"frb1_beams U={U}",
                measured,
                expected,
                sigma,
                ok,
                [("Ttilde", np.arange(num_samples)), ("slot", columns)],
            )
        )
        scatter = (measured - expected)[ok] / sigma[ok]
        summary.setdefault("frb1", {})[U] = (bias, bias_e)
        lines.append(
            f"U={U}: bias {bias:+.2e} ± {bias_e:.1e}, scatter {ratio.std():.1e} "
            f"({scatter.std():.2f} of the rounding model), {ok.sum()} values"
        )
    results.append("frb1_beams (beam sums against Parseval): " + "; ".join(lines))
    return frb1


def frb2_deviation(config, positions, frequencies, measured, frb1):
    """The deviation of FRB2 `measured` [R, F, T] from kit.frb2_weights at `frequencies` applied
    to the written FRB1 beams, in units of the float16 rounding of the output (the kernel
    accumulates in float32) and of the weights, and the model."""
    weights = frb2_weights(config, positions, frequencies).astype(np.float64)
    spacing = np.spacing(np.abs(weights).astype(np.float16)).astype(float)
    expected = np.zeros(measured.shape)
    bound = np.zeros(measured.shape)
    for f in range(measured.shape[1]):
        intensity = frb1.data[: measured.shape[2], f].astype(np.float64)  # [T, Q, P]
        expected[:, f] = np.einsum("rqp,tqp->rt", weights[f], intensity)
        # The kernel's float16 weights may differ by one spacing (rounding ties)
        bound[:, f] = np.einsum("rqp,tqp->rt", spacing[f], intensity)
    bound += 0.5 * np.spacing(np.abs(expected).astype(np.float16)).astype(float)
    return np.abs(measured - expected) / bound, expected


def check_frb2(out_dir, var, config, frb1, results, points):
    """FRB2 against kit.frb2_weights at the sky frequencies of the fine channels applied to the
    written FRB1 beams, for `FRB2_BEAMS` beams, within float16 rounding."""
    seq0 = var["first_fpga_seq_num"]
    frb2 = read_output(out_dir, "frb2_beams")  # [Ttildehi256, R, Fbar, Ttildelo256]
    audit(frb2, first_seq=seq0 + upchan_t_star(config))
    positions = read_output(out_dir, "frb2_beam_positions").data.reshape(
        -1, frb2.data.shape[1], 2
    )[0]
    beams = np.arange(min(FRB2_BEAMS, len(positions)))
    num = len(np.atleast_1d(frb2.attr("coarse_freq")))
    frequencies = frb2_frequencies(config)
    require(
        len(frequencies) == num,
        f"frb2_beams: {num} frequencies, kit.frb2_frequencies {len(frequencies)}",
    )
    measured = frb2.data[0][beams][:, :num].astype(np.float64)  # [R, F, T]
    deviation, expected = frb2_deviation(
        config, positions[beams], frequencies, measured, frb1
    )
    worst = np.unravel_index(deviation.argmax(), deviation.shape)
    require(np.isfinite(deviation).all(), "frb2_beams: invalid deviation")
    if deviation.max() > 1:
        message = (
            f"frb2_beams: {(deviation > 1).sum()} values beyond float16 rounding, e.g. "
            f"{measured[worst]:.4f} instead of {expected[worst]:.4f} (beam, Fbar, Ttilde = "
            f"{worst})"
        )
        raise CheckFailed(message)
    rel = np.abs(measured - expected) / np.maximum(np.abs(expected), 1e-30)
    results.append(
        f"frb2_beams ({len(beams)} beams, {num} frequencies) against kit.frb2_weights on FRB1: "
        f"relative deviation {np.median(rel):.1e} median, {rel.max():.1e} max ({deviation.max():.2f} of "
        f"the float16 bound)"
    )
    return frb2


def reference_codes(x, offset, scale, nodata):
    """The FRB3 codes of the quantizers' CPU versions (cpu_quantize4_chunk and
    cpu_quantize8_chunk, lib/cuda/cudaQuantizeKernel{4,8}.cu): y = (x - offset) / scale in
    float32 with the stored float16 offset and scale (y = 0 for scale 0), rounded to the nearest
    integer and clamped to the codes; and y."""
    with np.errstate(divide="ignore", invalid="ignore"):
        y = (x.astype(np.float32) - offset.astype(np.float32)) / scale.astype(
            np.float32
        )
    y = np.where(scale == 0, np.float32(0), y).astype(np.float64)
    lo, hi = (-7, 7) if nodata == -8 else (1, 254)
    return np.clip(np.rint(y), lo, hi), y


def check_frb3(out_dir, var, config, frb2, model, results, points, summary):
    """FRB3 against FRB2: every code must be that of the quantizer's CPU version, correct
    rounding with the stored offset and scale, except within FRB3_TIE of a rounding tie; the
    quantization noise and the efficiency (the FRB2 variance per beam and frequency over that
    plus the quantization noise) are reported."""
    num = len(np.atleast_1d(frb2.attr("coarse_freq")))
    for name in ["frb3_beams", "frb3_beams_offsetscale"]:
        audit(
            read_output(out_dir, name),
            first_seq=var["first_fpga_seq_num"] + upchan_t_star(config),
        )
    q_all, offset_all, scale_all, nodata, qmin, qmax = frb3_codes(out_dir, num)
    # Fine channels of the channels left out of the statistics (tones)
    coarse = np.atleast_1d(frb2.attr("coarse_freq"))[:num]
    channels = np.array(value(config, "frequency_channels"))
    used = ~np.isin(coarse, channels[model.excluded])
    counts = np.zeros(5)  # codes, equal, off near a tie, off elsewhere, off by > 1
    worst = 0.0  # the largest distance from a tie of a code that is off
    uniform = np.zeros(2)  # below saturation: Σ e² of correct rounding, Σ scale²/12
    noise = np.zeros(3)  # Σ e² measured and of correct rounding, Σ FRB2 variance
    for beam in range(0, frb2.data.shape[1], 16):
        beams = slice(beam, beam + 16)
        x = frb2.data[:, beams, :num].astype(np.float64)
        q = q_all[:, beams]
        scale, offset = scale_all[:, beams], offset_all[:, beams]
        if nodata == 0:
            # One scale and offset per 16 fine channels and 16 time samples.
            scale, offset = (
                a.repeat(16, axis=2).repeat(16, axis=3) for a in (scale, offset)
            )
        scale, offset = np.broadcast_to(scale, q.shape), np.broadcast_to(
            offset, q.shape
        )
        check_codes(x, True, q, offset, scale, nodata, qmin, qmax)
        reference, y = reference_codes(x, offset, scale, nodata)
        off = q != reference
        tie = np.abs(np.abs(y - np.floor(y)) - 0.5)
        counts += [
            q.size,
            (~off).sum(),
            (off & (tie <= FRB3_TIE)).sum(),
            (off & (tie > FRB3_TIE)).sum(),
            (np.abs(q - reference) > 1).sum(),
        ]
        if off.any():
            worst = max(worst, float(tie[off].max()))
        sel = np.broadcast_to(used[None, None, :, None], q.shape)
        inner = sel & (reference > qmin) & (reference < qmax)
        correct = x - (reference * scale + offset)
        noise += [
            ((x - (q * scale + offset))[sel] ** 2).sum(),
            (correct[sel] ** 2).sum(),
            x[:, :, used].var(axis=-1).sum() * x.shape[-1],
        ]
        uniform += [(correct[inner] ** 2).sum(), (scale[inner] ** 2 / 12).sum()]
    require(
        noise[1] > 0 and noise[2] > 0 and uniform[1] > 0,
        "frb3_beams: no quantization statistics",
    )
    excess = noise[0] / noise[1] - 1
    efficiency = noise[2] / (noise[2] + noise[0])
    summary["frb3"] = efficiency
    line = (
        f"frb3_beams ({'4' if nodata == -8 else '8'} bits): {counts[1] / counts[0]:.4%} of "
        f"the {counts[0]:.3g} codes are those of the CPU version (correct rounding of "
        f"(x - offset) / scale), {counts[2]:.0f} differ within {FRB3_TIE} of a tie, "
        f"{counts[3]:.0f} elsewhere (up to {worst:.3f} from a tie), {counts[4]:.0f} by more "
        f"than one; quantization noise x{1 + excess:.5f} of correct rounding, which is "
        f"x{uniform[0] / uniform[1]:.4f} of scale²/12 below saturation; efficiency "
        f"{efficiency:.5f}"
    )
    results.append(line)
    require(not counts[3] and not counts[4], line)


def summary_line(model, summary):
    """The loading and the efficiencies of every stage, for the tables in T12-loading.md."""
    upchan = [
        f"{name.removesuffix('_voltage')} rms {v['rms'][0]:.2f} to {v['rms'][1]:.2f}, ±7 "
        f"{v['clipped']:.1e}, η {v['efficiency'][0]:.4f} ± {v['efficiency'][1]:.4f}"
        for name, v in summary.items()
        if name.startswith("upchan")
    ]
    bb = summary["bb"]
    line = (
        f"summary: input rms {math.sqrt(model.variance):.3f}, η {model.efficiency():.4f}; "
        + "; ".join(upchan)
        + f"; BB source beam rms {bb['rms']:.3f} (σ {bb['sigma']:.2f} before rounding, "
        f"source {bb['fraction']:.1%}), ±7 {bb['clipped']:.3f}"
    )
    if "efficiency" in bb:
        line += f", η {bb['efficiency']:.4f}"
    biases = ", ".join(
        f"U={U} {b:+.1e}" for U, (b, _) in sorted(summary["frb1"].items())
    )
    return line + f"; FRB1 bias {biases}; FRB3 η {summary['frb3']:.4f}"


def check(out_dir, var, config):
    results = []
    points = []
    summary = {}
    try:
        model = input_model(out_dir, var, config, results, points)
        upchans = [
            (chain, U, upchan_gains(config, chain)) for chain, U, _ in chains(config)
        ]
        sims = simulate(model.sigma, model.rho, upchans, seed=12)
        frb1_power = {}
        check_upchan(
            out_dir, var, config, model, sims, results, points, summary, frb1_power
        )
        del sims
        if "bb_beams" in var["outputs"]:
            check_bb(out_dir, var, config, model, results, points, summary)
        frb1 = check_frb1(
            out_dir, var, config, model, frb1_power, results, points, summary
        )
        del frb1_power
        frb2 = check_frb2(out_dir, var, config, frb1, results, points)
        del frb1
        # A wrong FRB3 code fails the test after the pass rule has been applied to the rest
        try:
            check_frb3(out_dir, var, config, frb2, model, results, points, summary)
        except CheckFailed as error:
            frb3_error = error
        else:
            frb3_error = None
        results.append(summary_line(model, summary))
        results += pass_rule(points)
        if frb3_error:
            raise frb3_error
        return results
    except CheckFailed as error:
        raise CheckFailed("\n    ".join(results + [str(error)]))
