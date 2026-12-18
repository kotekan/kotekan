"""T11 upchannelizer response: every fine channel must respond to a tone as the window model
predicts, across adjacent coarse channels and in time.

Input: complex Gaussian noise of `NOISE` LSB per component with the F-engine channel shape
(`fengine_num_taps` 4, Hamming), without repetition, and weak tones of `AMPLITUDE` from zenith,
one per group of inputs (per-source `active_inputs`), rounded to int4. A tone of δ cycles per
sample has the coefficient g = A Σ_j H(δ + j) (kit.tone_coefficient, with the aliases of the
lines of the neighbouring channels). The upchannelizer of factor U outputs

    Ē_u = β_out G_u β_in g exp(2πi δ (w - t0)) R_u(δ)

with R_u = kit.upchan_response, G_u the float16 `upchan_gain`, w the start of the input window
of the output sample, and β_in, β_out the int4 tone gains of the input and the output
(kit.tone_gain). R_u(δ) depends only on x = U δ - u + (U-1)/2, the offset from the centre of
fine channel u in fine-channel widths, and is periodic in δ with period 1.

- `offsets`: the tones in every coarse channel, at the offsets δ_k = frac(k φ) - 1/2 (φ the
  golden ratio), one per group, so that every fine channel of every U sees offsets at many
  fractional positions; δ_0 = -1/2 is the coarse-channel edge. The coherent average over time,
  the inputs of the group and the channels gives R_u(δ_k) per U, u and k, real and imaginary
  part. Reported per U: the response at the fine-channel centre and edge (scalloping), at the
  neighbouring fine-channel centres (leakage) and in the stopband, the ripple of Σ_u |R_u|², and
  the peak of every fine channel against the sky frequency of its freq_upchan_index.
- `adjacent`: consecutive coarse channels in every U band (`frequency_channels`) and tones near
  the coarse-channel edges (0.3 <= |δ| < 0.5) whose lines are only in every third channel
  (`channels`). The neighbours c ± 1 of a line channel c see its alias H(δ ∓ 1) R_u(δ), at the
  same fine offset; the line channel and each neighbour are checked on their own. Reported: the
  alias amplitude, the spacing of the fine-channel centres across coarse-channel boundaries
  (from the metadata and from the measured peaks), and the band tiling: the power of the fine
  channels of both coarse channels whose centres lie near the line's sky frequency.
- `edge`: T1's tone, time-limited, in noise, starting at `EDGE_GROUPS` phases relative to the
  output samples. Each output sample of every fine channel equals the partial sum of the window
  over the samples inside the tone's window.

The errors come from a noise model. The int4 input noise has the autocovariance of the rounded
shaped noise (kit.quantized_correlation). The upchannelizer filters it; a coherent average over N
output samples has the variance S(δ U) / N, S the spectral density of the output noise, plus the
white rounding noise of the int4 output. A value passes within kit.sigma_threshold of the number
of values compared.

See docs/integration-tests/T11-upchan-response.md.
"""

import math

import numpy as np

import check_phases
from kit import (
    INT4_THRESHOLDS,
    NUM_TAPS,
    active_inputs,
    audit,
    channel_width,
    decode_int4x2,
    dish_positions,
    fengine_autocorrelation,
    fengine_response,
    fengine_shape,
    large_seq,
    normal_cdf,
    quantized_correlation,
    read_output,
    require,
    rounded_gaussian,
    sigma_threshold,
    sky_frequency,
    tone_coefficient,
    tone_gain,
    upchan_response,
    upchan_t_star,
    upchan_window,
    used_channels,
    value,
)

VARIANTS = ["offsets", "adjacent", "edge"]
# Input noise for the production gains, per component.
NOISE = 2.8
# A tone at a fine-channel centre reaches 0.81 sqrt(U) A = 2.75 LSB at U = 128 (CHIME HFB), in
# 2 LSB of noise; kit.tone_gain models the rare clipping
AMPLITUDE = 0.3
FENGINE_NUM_TAPS = 4
MAX_GROUPS = 512
NUM_FRAMES = 8  # frames written of each output (`offsets`, `adjacent`)
GOLDEN = (math.sqrt(5) - 1) / 2
EDGE_MIN = 0.3  # the smallest |δ| of `adjacent`
ALIAS_MIN = 0.02  # an alias is checked where |H(δ ± 1)| is at least this
# `edge`: groups, the window of group g starts EDGE_START + EDGE_STEP g samples into the frame
# and lasts EDGE_LENGTH + EDGE_STRETCH g samples, in two consecutive frames
EDGE_GROUPS = 16
# The edge model rounds every sample (`rounded_mean`), so this tone may clip: it reaches
# 0.81 sqrt(128) 0.6 = 5.5 LSB on CHIME's HFB plateau
EDGE_AMPLITUDE = 0.6
EDGE_START = 1000
EDGE_STEP = 17
EDGE_LENGTH = 3000
EDGE_STRETCH = 5
EDGE_FRAMES = 3
CHUNK_ELEMENTS = 1 << 26  # complex samples decoded at once
LUT = decode_int4x2(np.arange(256)).astype(np.complex64)
# The response bins of `offsets`, in |x| (fine-channel widths)
BINS = [
    ("centre", 0, 0.1),
    ("edge", 0.4, 0.5),
    ("neighbour", 0.9, 1.1),
    ("stopband", 2, math.inf),
]


def chains(config):
    """(name, U, T*) of each PFB, including the one shared by CHIME FRB and HFB."""
    return [
        (f"upchan_U{U}", U, upchan_t_star(config)) for U in config["upchan_factors"]
    ]


def group_inputs(config, k, num):
    """The inputs [dish, polarization] of group k of `num`: input i = p D + d with i mod num = k."""
    num_dishes = value(config, "num_dishes")
    num_inputs = value(config, "num_polarizations") * num_dishes
    return [[i % num_dishes, i // num_dishes] for i in range(k, num_inputs, num)]


def num_groups(config):
    return min(
        MAX_GROUPS, value(config, "num_polarizations") * value(config, "num_dishes")
    )


def offset(variant, k):
    """The tone offset δ_k (cycles per sample) of group k: golden-ratio steps over the channel
    (`offsets`) or over 0.3 <= |δ| < 0.5, alternating in sign (`adjacent`)."""
    step = k * GOLDEN % 1
    if variant == "offsets":
        return step - 0.5
    return (EDGE_MIN + (0.5 - EDGE_MIN) * step) * (1 if k % 2 == 0 else -1)


def adjacent_channels(config):
    """Consecutive coarse channels in place of those of each range of `upchan_channel_ranges`,
    as many as the range has, centred on the configured ones. On the pathfinder the U=8 N2
    chain (`n2k_U8_schedule`) splits a range where it starts, so that it keeps its channels.
    """
    channels = value(config, "frequency_channels")
    ranges = sorted(config["frb_output_schedule"]["upchan_channel_ranges"].values())
    if "n2k_U8_schedule" in config:
        ((start, _),) = config["n2k_U8_schedule"]["upchan_channel_ranges"].values()
        ranges = sorted(
            part
            for lo, hi in ranges
            for part in ([[lo, start], [start, hi]] if lo < start < hi else [[lo, hi]])
        )
    result = []
    for lo, hi in ranges:
        band = [c for c in channels if lo <= c < hi]
        if band:
            start = (band[0] + band[-1] + 1 - len(band)) // 2
            result += range(start, start + len(band))
    return result


def variables(tel, config, variant):
    num_times = value(config, "num_times")
    seq0 = large_seq(config)
    names = [f"{chain}_voltage" for chain, _, _ in chains(config)]
    var = {
        "first_fpga_seq_num": seq0,
        "input_kind": "sky",
        "noise_rms": NOISE,
        "noise_period_frames": 0,
        "fengine_num_taps": FENGINE_NUM_TAPS,
        "outputs": names,
    }
    sources = []
    if variant == "edge":
        # The first frame that every output covers
        first = -(-max(t_star for _, _, t_star in chains(config)) // num_times)
        for g in range(EDGE_GROUPS):
            for n in range(2):
                begin = seq0 + (first + n) * num_times + EDGE_START + EDGE_STEP * g
                sources.append(
                    {
                        "amplitude": EDGE_AMPLITUDE,
                        "direction": [0, 0],
                        "tone_cycles_per_frame": check_phases.tone_cycles(config),
                        "window": [begin, begin + EDGE_LENGTH + EDGE_STRETCH * g],
                        "active_inputs": group_inputs(config, g, EDGE_GROUPS),
                    }
                )
        frames = EDGE_FRAMES
    else:
        num = num_groups(config)
        if variant == "adjacent":
            var["frequency_channels"] = adjacent_channels(config)
        for k in range(num):
            source = {
                "amplitude": AMPLITUDE,
                "direction": [0, 0],
                "tone_cycles_per_frame": round(offset(variant, k) * num_times),
                "active_inputs": group_inputs(config, k, num),
            }
            if variant == "adjacent":
                source["channels"] = [
                    c for c in var["frequency_channels"] if c % 3 == k % 3
                ]
            sources.append(source)
        frames = NUM_FRAMES
    var["sources"] = sources
    var["write_frames"] = {name: frames for name in names}
    return var


def input_model(config, sources):
    """The tone coefficient g [F, I] of every input (kit.tone_coefficient; input i = p D + d), the
    tone cycles per frame [I] and the group [I] (index into `sources`, -1 without a tone). Each
    input has at most one tone."""
    num_frequencies = len(value(config, "frequency_channels"))
    exists = np.tile(dish_positions(config)[1], value(config, "num_polarizations"))
    g = np.zeros((num_frequencies, len(exists)), complex)
    cycles = np.zeros(len(exists), int)
    group = np.full(len(exists), -1)
    for k, source in enumerate(sources):
        on = active_inputs(config, source["active_inputs"]).ravel() & exists
        g[:, on] = tone_coefficient(config, source).reshape(num_frequencies, -1)[:, on]
        cycles[on] = source["tone_cycles_per_frame"]
        group[on] = k
    return g, cycles, group


def input_gains(g, group, num):
    """The int4 tone gain β_in of each group, for the rms |g| of its inputs."""
    power = np.bincount(
        group[group >= 0], (np.abs(g[:, group >= 0]) ** 2).mean(axis=0), num
    )
    count = np.bincount(group[group >= 0], minlength=num)
    return tone_gain(np.sqrt(power / np.maximum(count, 1)), NOISE)


def input_autocovariance(config):
    """The autocovariance per component of the int4 input noise at lags 0 to taps - 1: the rounded
    Gaussian variance, and kit.quantized_correlation of the F-engine autocorrelation ρ̂.
    """
    rho = fengine_autocorrelation(fengine_shape(config))
    return np.array(
        [rounded_gaussian(NOISE)[0] ** 2]
        + [quantized_correlation(NOISE, r) for r in rho[1:]]
    )


def centres(U):
    """The fine-channel centres c_u = (u - (U-1)/2) / U, in cycles per sample."""
    return (np.arange(U) - (U - 1) / 2) / U


def output_covariance(U, gains, autocov):
    """The autocovariance C(m) = E[z(n) z(n + m)*] [U, 2 taps + 1] of the output of every fine
    channel u before rounding, at lags m = -taps .. taps, for input noise with the autocovariance
    `autocov` per component: C(m) = (G_u/U)² Σ_l C_x(l) exp(2πi c_u (mU - l)) A(mU - l), with
    A(k) = Σ_s W(s) W(s + k) and C_x(l) = 2 autocov(|l|) (see `output_noise`)."""
    window = upchan_window(NUM_TAPS, U)
    length = len(window)
    corr = np.correlate(window, window, "full")  # A(k) at k + length - 1
    lags = np.arange(-NUM_TAPS, NUM_TAPS + 1)
    cov = np.zeros((U, len(lags)), complex)
    for l in range(1 - len(autocov), len(autocov)):
        k = lags * U - l
        ok = np.abs(k) < length
        cov[:, ok] += (
            2
            * autocov[abs(l)]
            * corr[k[ok] + length - 1]
            * np.exp(2j * np.pi * np.outer(centres(U), k[ok]))
        )
    return cov * (gains / U)[:, None] ** 2


def output_noise(U, gains, autocov, freqs):
    """The noise of the int4 output of every fine channel u, for input noise with the
    autocovariance `autocov` per component: the standard deviation σ [U] per component before
    rounding, the variance q [U] per component after rounding, and the spectral density
    S [U, K] of the rounded output (E|z|² per unit frequency) at `freqs` [K] (cycles per output
    sample). The output z(n) = Σ_s h_s x(n U + s), h_s = (G_u / U) W(s) exp(-2πi c_u s), has
    the autocovariance C(m) of `output_covariance`. Then S = β0² Σ_m C(m) exp(-2πi f m) plus
    the white rounding noise 2 (q - β0² σ²), with β0 the Bussgang gain."""
    lags = np.arange(-NUM_TAPS, NUM_TAPS + 1)
    cov = output_covariance(U, gains, autocov)
    sigma = np.sqrt(cov[:, NUM_TAPS].real / 2)
    q = np.array([rounded_gaussian(s)[0] ** 2 for s in sigma])
    beta0 = np.array([tone_gain(0, s)[0] for s in sigma])
    spectrum = (cov @ np.exp(-2j * np.pi * np.outer(lags, freqs))).real
    spectrum = beta0[:, None] ** 2 * spectrum
    return sigma, q, spectrum + 2 * (q - beta0**2 * sigma**2)[:, None]


def output_gains(amplitude, sigma):
    """kit.tone_gain β_out [U, ...] of the int4 output for tones of `amplitude` [U, ...] in
    noise of `sigma` [U], interpolated between 5 amplitudes per fine channel."""
    beta = np.empty(amplitude.shape)
    for u, s in enumerate(sigma):
        grid = np.linspace(0, max(amplitude[u].max(), 1e-3), 5)
        beta[u] = np.interp(amplitude[u], grid, tone_gain(grid, s))
    return beta


def rounded_mean(y, sigma):
    """E[Q(y + n)] per component, for int4 rounding Q and Gaussian noise n of `sigma` [U]:
    -7 + Σ_θ Φ((y - θ)/σ) over the thresholds θ, for y [..., U, G]."""

    def component(x):
        z = np.subtract.outer(x, INT4_THRESHOLDS) / sigma[:, None, None]
        return -7 + normal_cdf(z).sum(axis=-1)

    return component(y.real) + 1j * component(y.imag)


def upchan_gains(config, chain):
    """The float16 `upchan_gain` of every fine channel of `chain`."""
    gains = value(config, f"run_set_{chain}_gain")["upchan_gain"]
    return np.array(gains, dtype=np.float16).astype(float)


def read_chain(out_dir, var, config, chain, U, t_star):
    """The output of `chain`: the data [T̄, slot, U, I] (int4 bytes), the index of each slot's
    coarse channel in frequency_channels, and w - t0 for every row."""
    name = f"{chain}_voltage"
    out = read_output(out_dir, name)
    channels = np.array(value(config, "frequency_channels"))
    seq0 = var["first_fpga_seq_num"]
    audit(out, upchan_factor=U, first_seq=seq0 + t_star, frequency_channels=channels)
    data = used_channels(out, 1)
    coarse = np.atleast_1d(out.attr("coarse_freq"))
    fine = np.atleast_1d(out.attr("freq_upchan_index"))
    num_slots = len(coarse) // U
    require(
        np.all(fine.reshape(num_slots, U) == np.arange(U)),
        f"{name}: freq_upchan_index is not 0..U-1 per channel",
    )
    slots = np.searchsorted(channels, coarse.reshape(num_slots, U)[:, 0])
    labels = out.fpga_seq_num + U * np.arange(data.shape[0])
    rel = labels - (NUM_TAPS - 1) * U // 2 - seq0
    return data.reshape(data.shape[0], num_slots, U, -1), slots, rel


def coherent_means(data, rel, cycles, num_times):
    """The average over rows of data [T̄, slot, U, I] times exp(-2πi k_i (w - t0) / T), k_i the
    tone cycles per frame of input i: [slot, U, I]."""
    step = max(1, CHUNK_ELEMENTS // data[0].size)
    total = np.zeros(data.shape[1:], np.complex128)
    for t0 in range(0, len(rel), step):
        t1 = min(t0 + step, len(rel))
        turns = np.mod(np.outer(rel[t0:t1], cycles), num_times) / num_times
        unit = np.exp(-2j * np.pi * turns).astype(np.complex64)
        total += (LUT[data[t0:t1]] * unit[:, None, None, :]).sum(axis=0)
    return total / len(rel)


def wrap(x, U):
    """x (fine-channel widths) wrapped into [-U/2, U/2)."""
    return (x + U / 2) % U - U / 2


def fit_ratio(measured, model, sigma):
    """The least-squares factor a of measured = a model (per component errors sigma), and its
    error."""
    weight = np.sum(np.abs(model) ** 2 / sigma**2)
    ratio = np.sum((model.conj() * measured).real / sigma**2) / weight
    return ratio, 1 / math.sqrt(weight)


def db(x):
    return 20 * math.log10(max(x, 1e-12))


def scalar(label, measured, error, expected=1.0):
    """A single real value for `pass_rule`."""
    one = np.ones(1)
    return (label, measured * one, expected * one, error * one, one > 0, [])


def peak_shifts(U, delta, measured, model, sigma, use):
    """The shift Δ_u (fine-channel widths) of the peak of every fine channel u: the fit of |R̂|
    to |R_u(δ - Δ/U)| ≈ |R_u| - Δ ∂|R_u|/∂x over the points `use` [U, K]; its error, and
    whether any point constrains it."""
    step = 1e-4
    u = np.arange(U)[:, None]
    slope = (
        np.abs(upchan_response(U, u, delta[None, :] + step / U))
        - np.abs(upchan_response(U, u, delta[None, :] - step / U))
    ) / (2 * step)
    slope *= np.abs(model) / np.maximum(np.abs(upchan_response(U, u, delta)), 1e-30)
    weight = np.where(use, slope**2 / sigma**2, 0).sum(axis=1)
    fitted = weight > 0
    weight = np.where(fitted, weight, 1)
    residual = np.where(use, (np.abs(measured) - np.abs(model)) * slope / sigma**2, 0)
    return -residual.sum(axis=1) / weight, 1 / np.sqrt(weight), fitted


def check(out_dir, var, config):
    if "window" in var["sources"][0]:
        return check_edge(out_dir, var, config)
    adjacent = "channels" in var["sources"][0]
    num_times = value(config, "num_times")
    channels = np.array(value(config, "frequency_channels"))
    sources = var["sources"]
    num = len(sources)
    g, cycles, group = input_model(config, sources)
    beta_in = input_gains(g, group, num)
    member = (group[:, None] == np.arange(num)).astype(float)  # [I, K]
    delta = np.array([s["tone_cycles_per_frame"] for s in sources]) / num_times
    shape = fengine_shape(config)
    autocov = input_autocovariance(config)
    lines = [np.array(s.get("channels", channels)) for s in sources]
    # Class j: the group's line is in channel f + j
    classes = {0: "line", 1: "c - 1", -1: "c + 1"} if adjacent else {0: ""}
    points = []  # for `pass_rule`
    results = []
    for chain, U, t_star in chains(config):
        name = f"{chain}_voltage"
        data, slots, rel = read_chain(out_dir, var, config, chain, U, t_star)
        gains = upchan_gains(config, chain)
        means = coherent_means(data, rel, cycles, num_times)  # [slot, U, I]
        del data
        m = beta_in[group] * (group >= 0) * g[slots]  # [slot, I]
        weighted = (means * m.conj()[:, None, :]) @ member  # [slot, U, K]
        power = (np.abs(m) ** 2) @ member  # [slot, K]
        count = (np.abs(m) > 0) @ member
        cls = np.full((len(slots), num), 2)
        for k in range(num):
            for j in classes:
                cls[np.isin(channels[slots] + j, lines[k]), k] = j
        sigma_out, _, spectrum = output_noise(U, gains, autocov, delta * U)
        u = np.arange(U)
        x = wrap(U * delta[None, :] - u[:, None] + (U - 1) / 2, U)  # [U, K]
        response = upchan_response(U, u[:, None], delta[None, :])
        axes = [("u", u), ("δ", delta)]
        fits = {}
        for j, label in classes.items():
            line = f"{name} {label}".rstrip()
            use = cls == j
            den = (power * use).sum(axis=0)  # [K]
            amplitude = np.sqrt(den / np.maximum((count * use).sum(axis=0), 1))
            valid = den > 0
            if j != 0:
                valid &= np.abs(fengine_response(shape, delta + j)) >= ALIAS_MIN
            require(valid.any(), f"{line}: the model has no tone in these channels")
            den = np.where(valid, den, 1)
            measured = (weighted * use[:, None, :]).sum(axis=0) / (den * gains[:, None])
            beta_out = output_gains(
                gains[:, None] * amplitude * np.abs(response), sigma_out
            )
            model = beta_out * response
            sigma = np.sqrt(spectrum / (2 * len(rel) * den * gains[:, None] ** 2))
            ok = np.broadcast_to(valid, x.shape)
            points.append((line, measured, model, sigma, ok, axes))
            fits[j] = (measured, model, sigma, ok, amplitude)
            chi2 = np.sum(np.abs(measured - model)[ok] ** 2 / sigma[ok] ** 2)
            ratio, error = fit_ratio(measured[ok], model[ok], sigma[ok])
            points.append(scalar(f"{line} gain", ratio, error))
            results.append(
                f"{line}: {2 * ok.sum()} values, χ²/dof {chi2 / (2 * ok.sum()):.4f}, "
                f"gain x{ratio:.5f} ± {error:.5f}"
            )
            if j != 0:
                alias = np.abs(fengine_response(shape, delta + j))[valid]
                results[-1] += (
                    f", the alias H(δ {'+' if j > 0 else '-'} 1) = {alias.min():.3f} "
                    f"to {alias.max():.3f}"
                )
        measured, model, sigma, ok, _ = fits[0]
        # A phase error φ of the odd input samples gives R_u + (exp(iφ) - 1) / 2 d with
        # d = R_u - R_{u+U/2}, twice the odd samples' part of R_u, and an image of fine
        # channel u + U/2
        odd = (model - np.roll(model, -(U // 2), axis=0))[ok]
        weight = np.sum(np.abs(odd) ** 2 / sigma[ok] ** 2)
        factor = np.sum(odd.conj() * (measured - model)[ok] / sigma[ok] ** 2) / weight
        error = 1 / math.sqrt(weight)
        rotation = np.degrees(np.angle(1 + 2 * factor))
        line = (
            f"{name}: odd input samples rotated by {rotation:+.3f}° ± "
            f"{np.degrees(2 * error):.3f}°, image of fine channel u + U/2 "
            f"{db(abs(factor)):.0f} dB"
        )
        # Any model error projects onto Re(factor), which the pass rule checks; a rotation
        # shows in Im(factor)
        points.append(scalar(f"{name} odd samples", factor.real, error, 0))
        require(
            abs(factor.imag) <= sigma_threshold(len(chains(config))) * error,
            line
            + (
                f": the π/U = {180 / U:.3f}° of the half-channel offset that time bit 0 "
                "carries is missing"
                if abs(rotation - 180 / U) < 0.1 * 180 / U
                else ""
            ),
        )
        results.append(line)
        if not adjacent:
            results += response_lines(name, U, x, measured, model, sigma, ok, points)
        shift, shift_error, fitted = peak_shifts(
            U, delta, measured, model, sigma, ok & (np.abs(x) <= 1)
        )
        points.append(
            (f"{name} peak", shift, np.zeros(U), shift_error, fitted, [("u", u)])
        )
        # The sky frequencies of the fine-channel centres and of the measured peaks
        chans = channels[slots][:, None]
        implied = sky_frequency(config, chans, centres(U)[None, :])
        peaks = sky_frequency(config, chans, (centres(U) + shift / U)[None, :])
        results.append(
            f"{name}: {fitted.sum()} fine channels peak at the sky frequency of "
            f"freq_upchan_index within {np.abs(peaks - implied)[:, fitted].max():.2f} Hz "
            f"({np.abs(shift[fitted]).max():.5f} fine channels, at most "
            f"{np.abs(shift / shift_error)[fitted].max():.1f}σ)"
            + (
                "; the sky frequency falls with u"
                if np.all(np.diff(implied) < 0)
                else ""
            )
        )
        if adjacent:
            results += adjacent_lines(
                config, name, U, slots, delta, fits, shift, shift_error, points
            )
    return results + pass_rule(points)


def response_lines(name, U, x, measured, model, sigma, ok, points):
    """`offsets`: the response in the bins of |x| and the ripple of Σ_u |R_u|², measured against
    the model."""
    parts = []
    for label, lo, hi in BINS:
        sel = ok & (np.abs(x) >= lo) & (np.abs(x) < hi)
        # U = 4 has only x = -2 in the stopband, a zero of the response
        if not sel.any() or np.abs(model[sel]).max() < 1e-9:
            continue
        level = db(np.sqrt(np.mean(np.abs(model[sel]) ** 2)))
        ratio, error = fit_ratio(measured[sel], model[sel], sigma[sel])
        points.append(scalar(f"{name} {label}", ratio, error))
        if error < 0.1:
            parts.append(f"{label} {level:.2f} dB (x{ratio:.4f} ± {error:.4f})")
        else:
            parts.append(
                f"{label} {level:.0f} dB (below the noise of "
                f"{db(np.median(sigma[sel])):.0f} dB; x{ratio:.2g} ± {error:.2g})"
            )
    total = (np.abs(measured) ** 2 - 2 * sigma**2).sum(axis=0)
    expected = (np.abs(model) ** 2).sum(axis=0)
    error = np.sqrt((4 * np.abs(model) ** 2 * sigma**2 + 4 * sigma**4).sum(axis=0))
    points.append(
        (
            f"{name} Σ_u |R_u|²",
            total,
            expected,
            error,
            ok[0],
            [("k", np.arange(len(total)))],
        )
    )
    return [
        f"{name}: response at " + ", ".join(parts),
        f"{name}: Σ_u |R_u|² from {10 * math.log10(expected.min()):.3f} dB (fine-channel "
        f"edges) to {10 * math.log10(expected.max()):.3f} dB (centres), measured within "
        f"{np.abs((total - expected) / error).max():.1f}σ",
    ]


def adjacent_lines(config, name, U, slots, delta, fits, shift, shift_error, points):
    """`adjacent`: the spacing of the fine channels across coarse-channel boundaries, and the
    band tiling."""
    channels = np.array(value(config, "frequency_channels"))[slots]
    spacing = abs(channel_width(config)) / U
    runs = np.split(np.arange(len(channels)), np.nonzero(np.diff(channels) != 1)[0] + 1)
    boundaries = 0
    for run in runs:
        sky = sky_frequency(config, channels[run][:, None], centres(U)[None, :])
        require(
            np.allclose(np.diff(np.sort(sky.ravel())), spacing, rtol=0, atol=1e-6),
            f"{name}: the fine-channel centres of channels {channels[run][0]} to "
            f"{channels[run][-1]} are not spaced {spacing:.3f} Hz",
        )
        boundaries += len(run) - 1
    lines = []
    if boundaries:
        # The distance between the peaks of fine channel U-1 of c and 0 of c + 1, in spacings
        across = 1 + shift[0] - shift[-1]
        error = math.hypot(shift_error[0], shift_error[-1])
        points.append(scalar(f"{name} spacing across boundaries", across, error))
        lines.append(
            f"{name}: the fine-channel centres of {len(channels)} channels are spaced "
            f"{spacing:.3f} Hz, also across {boundaries} coarse-channel boundaries; the "
            f"measured peaks across a boundary are {across:.5f} ± {error:.5f} spacings apart"
        )
    # Band tiling: per line, the power of the fine channels with centres within 2 widths of its
    # sky frequency, in the line channel and its neighbours, relative to A²
    tiled, expected = 0, 0
    for j, (measured, model, sigma, ok, amplitude) in fits.items():
        distance = U * (delta[None, :] + j) - np.arange(U)[:, None] + (U - 1) / 2
        near = ok & (np.abs(distance) < 2)
        scale = (amplitude / AMPLITUDE) ** 2
        power = np.abs(measured) ** 2 - 2 * sigma**2
        tiled = tiled + np.where(near, power, 0).sum(axis=0) * scale
        expected = expected + np.where(near, np.abs(model) ** 2, 0).sum(axis=0) * scale
    inside = 0.5 - np.abs(
        delta
    )  # from the coarse-channel boundary, in cycles per sample
    for label, sel in [
        ("within half a fine channel of the boundary", inside * U < 0.5),
        (f"at |δ| = {EDGE_MIN} to {EDGE_MIN + 0.02}", inside > 0.5 - EDGE_MIN - 0.02),
    ]:
        if sel.any():
            lines.append(
                f"{name}: tiled power {label}: {10 * math.log10(tiled[sel].mean()):.3f} dB "
                f"(model {10 * math.log10(expected[sel].mean()):.3f} dB, {sel.sum()} lines)"
            )
    return lines


def pass_rule(points):
    """Every value against its model within kit.sigma_threshold of the number of values, complex
    values per component. `points` holds (label, measured, model, sigma, ok, axes): arrays of
    one shape, and the names and coordinates of their axes."""
    num = sum(
        ok.sum() * (2 if np.iscomplexobj(measured) else 1)
        for _, measured, _, _, ok, _ in points
    )
    require(num > 0, "no values to compare")
    threshold = sigma_threshold(num)
    worst, where = 0, ""
    for label, measured, model, sigma, ok, axes in points:
        diff = measured - model
        error = np.maximum(np.abs(diff.real), np.abs(diff.imag))
        require(
            np.all(~ok | (np.isfinite(error) & np.isfinite(sigma) & (sigma >= 0))),
            f"{label}: nonfinite residual or invalid uncertainty",
        )
        require(
            not np.any(ok & (sigma == 0) & (error != 0)),
            f"{label}: nonzero residual with zero uncertainty",
        )
        z = np.divide(
            error, sigma, out=np.zeros_like(error, dtype=float), where=ok & (sigma > 0)
        )
        if z.max() > worst:
            index = np.unravel_index(z.argmax(), z.shape)
            at = ", ".join(f"{a} {c[i]:.4g}" for (a, c), i in zip(axes, index))
            kind = complex if np.iscomplexobj(measured) else float
            worst = z.max()
            where = (
                f"{label}{f' ({at})' if at else ''}: {kind(measured[index]):.5f}, model "
                f"{kind(model[index]):.5f} ± {float(sigma[index]):.5f}"
            )
    require(
        worst <= threshold,
        f"{where}: {worst:.1f}σ, more than {threshold:.2f}σ for {num} values",
    )
    return [f"{num} values within {threshold:.2f}σ (largest {worst:.2f}σ: {where})"]


def check_edge(out_dir, var, config):
    """`edge`: per group, output sample and fine channel, the coherent average over the inputs
    and channels against the partial sum of the window over the tone's windows."""
    num_times = value(config, "num_times")
    seq0 = var["first_fpga_seq_num"]
    sources = var["sources"]
    groups = sources[::2]  # the first window of each group
    g, _, group = input_model(config, groups)
    beta_in = input_gains(g, group, len(groups))
    member = (group[:, None] == np.arange(len(groups))).astype(float)  # [I, G]
    windows = [[] for _ in groups]
    for k, source in enumerate(sources):
        windows[k // 2].append([w - seq0 for w in source["window"]])
    edges = np.array(windows).ravel()
    delta = groups[0]["tone_cycles_per_frame"] / num_times
    autocov = input_autocovariance(config)
    points = []
    results = []
    for chain, U, t_star in chains(config):
        name = f"{chain}_voltage"
        data, slots, rel = read_chain(out_dir, var, config, chain, U, t_star)
        gains = upchan_gains(config, chain)
        span = NUM_TAPS * U
        near = (rel[:, None] + span > edges[None, :] - 2 * U) & (
            rel[:, None] < edges[None, :] + 2 * U
        )
        rows = np.nonzero(near.any(axis=1))[0]
        m = (beta_in[group] * (group >= 0) * g[slots]).astype(np.complex64)  # [slot, I]
        z = (LUT[data[rows]] * m.conj()[None, :, None, :]).sum(axis=1)  # [t, u, I]
        del data
        unit = np.exp(-2j * np.pi * delta * rel[rows])
        den = ((np.abs(m) ** 2) @ member).sum(axis=0)  # [G]
        count = ((np.abs(m) > 0) @ member).sum(axis=0)
        measured = (
            (z @ member) * unit[:, None, None] / (den * gains[:, None])
        )  # [t, u, G]
        # (1/U) Σ_s W(s) exp(2πi (δ - c_u) s) over the samples w + s inside the windows
        s = np.arange(span)
        inside = np.zeros((len(rows), len(groups), span))
        t = rel[rows][:, None] + s[None, :]
        for k, ws in enumerate(windows):
            for begin, end in ws:
                inside[:, k] += (t >= begin) & (t < end)
        kernel = (
            upchan_window(NUM_TAPS, U)[:, None]
            / U
            * np.exp(2j * np.pi * np.outer(s, delta - centres(U)))
        )  # [s, u]
        partial = np.einsum("tks,su->tuk", inside, kernel)
        sigma_out, q, _ = output_noise(U, gains, autocov, np.zeros(1))
        scale = gains[:, None] * np.sqrt(den / count)  # [u, G]
        model = rounded_mean(scale * partial, sigma_out) / scale
        sigma = np.broadcast_to(
            np.sqrt(
                q[None, :, None] / (den[None, None, :] * gains[None, :, None] ** 2)
            ),
            model.shape,
        )
        ok = np.ones(model.shape, bool)
        axes = [
            ("w", rel[rows]),
            ("u", np.arange(U)),
            ("group", np.arange(len(groups))),
        ]
        points.append((name, measured, model, sigma, ok, axes))
        chi2 = np.sum(np.abs(measured - model) ** 2 / sigma**2)
        # The slopes of the fine channel with the tone, from 5% to 95% of the plateau
        plateau = np.abs(upchan_response(U, np.arange(U), delta))
        main = plateau.argmax()
        level = np.abs(partial[:, main]) / plateau[main]
        slope = (level > 0.05) & (level < 0.95)
        ratio, error = fit_ratio(
            measured[:, main][slope], model[:, main][slope], sigma[:, main][slope]
        )
        points.append(scalar(f"{name} slopes", ratio, error))
        results.append(
            f"{name}: {len(rows)} samples near the edges, {2 * model.size} values, χ²/dof "
            f"{chi2 / (2 * model.size):.4f}; fine channel {main}: {slope.sum()} samples on "
            f"the slopes, x{ratio:.4f} ± {error:.4f} of the model (noise per sample "
            f"{sigma[0, main, 0] / plateau[main]:.1%} of the plateau)"
        )
    return results + pass_rule(points)
