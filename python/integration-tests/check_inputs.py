"""T0 inputs: the test voltages of `inventVoltage` (lib/testing/testSkySignal.hpp) must have the
statistics of their model, so that the Level 2 tests can rely on them.

Input: complex Gaussian noise of `NOISE_RMS` LSB per component with the F-engine channel shape
(`fengine_num_taps` 4, Hamming window), rounded to int4.

- `noise`: noise that does not repeat (`noise_period_frames: 0`). The int4 histogram and rms
  equal the rounded Gaussian (kit.rounding_probabilities), the autocorrelation at lags 1 to 3
  equals the F-engine autocorrelation ρ after rounding (kit.quantized_correlation), also for
  sample pairs across a frame boundary, and different frames are uncorrelated. The generator
  rate is reported.
- `periodic`: the same noise with `noise_period_frames: 2`: the same checks, but frame 2 must
  equal frame 0.
- `tones`: two tones in that noise. Tone A is in every channel (the comb) near the channel
  edge, so that the alias of the neighbouring channel's line is strong; tone B is restricted to
  two coarse channels with `channels`: one simulated channel sees only the alias of its
  neighbour's line, another only its own line. The coherent average of every input equals
  kit.tone_coefficient times the int4 tone gain (kit.tone_gain).
- `source`: a noise source 45° from zenith in that noise. The covariances between the inputs
  of a subset of dishes equal kit.source_visibility after int4 rounding
  (kit.quantized_correlation), per polarization pair, channel, dish and baseline delay (which
  shows the bandwidth decorrelation); the autocorrelation at lags 0 to 3 is that of the sum of
  source and receiver noise; variance and covariances do not change with the position within
  the overlap-add blocks.
- `track`: a tone whose direction follows a `track`, with a kink and clamped ends. The coherent
  average of every input over each half frame equals kit.track_coefficient times the int4 tone
  gain.
- `pulse`: a pulse (`pulses`) without dispersion, 4 ms wide in intensity, peaking at a frame
  boundary in every channel. The power per bin of `PULSE_BIN` samples, averaged over the
  inputs, equals kit.pulse_power plus the receiver noise after int4 rounding, with the error
  from the scatter between channels far enough apart not to share lines; so does the fluence.
  Near the peak the covariances between dishes equal kit.source_visibility scaled by the
  pulse power, after rounding.
- `pulse_dm`: a pulse with DM = 100 pc cm⁻³ in eight adjacent channels at the bottom of the
  band, referred to the second one. The power per bin follows kit.pulse_power: the arrival
  time of each channel, the sweep within it, and no power where the overlap-save blocks
  could wrap around. The errors come from the model's variance of the rounded power,
  including the covariance of the pulse between inputs. With the sign of DM reversed, or
  without the sweep within a channel, the model must fail.
- `models`: the models that later tests share, where kotekan output checks them cheaply. Two BB
  tracking beams (`bb_tracking_beams`) next to fixed beams: their written positions equal
  kit.grid_track at the centre of each phase lifetime, to float32 rounding; a tone that follows
  the first one (a `track` from kit.grid_track) peaks in it. kit.frb2_weights interpolates exactly
  at the FRB1 beams, kit.array_factor peaks at the beam.

Statistical errors come from the scatter between inputs, which are independent, or, with a
noise source, between segments of `SEGMENT` samples. A value passes within kit.sigma_threshold
of the number of values compared.

See docs/integration-tests/T0-inputs.md.
"""

import math
from re import findall

import numpy as np

import check_phases
from kit import (
    C0,
    WOLA_SIZE,
    channel_width,
    array_factor,
    audit,
    bb_peak_line,
    decode_int4x2,
    direction_vector,
    dish_positions,
    fengine_autocorrelation,
    fengine_response,
    fengine_shape,
    fengine_spectrum,
    find_stages,
    frame_seq_nums,
    frb1_swap_MN,
    frb2_frequencies,
    frb2_weights,
    geometric_delay,
    geometric_phases,
    grid_track,
    INT4_THRESHOLDS,
    large_seq,
    normal_cdf,
    normal_pdf,
    pulse_blocks,
    pulse_power,
    quantized_correlation,
    read_output,
    require,
    rounding_probabilities,
    sigma_threshold,
    sky_frequency,
    source_visibility,
    tone_coefficient,
    tone_gain,
    track_coefficient,
    track_direction,
    value,
    zone_sign,
)

VARIANTS = [
    "noise",
    "periodic",
    "tones",
    "source",
    "track",
    "pulse",
    "pulse_dm",
    "models",
]
NOISE_RMS = 2.8
FENGINE_NUM_TAPS = 4
NUM_FRAMES = 3  # voltage frames written
TIMING_FRAMES = 40  # frames generated in `noise`, for the generator rate
NUM_LAGS = 3
NUM_GROUPS = 64  # input groups for the histogram errors
OFF_BINS = [
    -4,
    -3,
    -2,
    -1,
    1,
    2,
    3,
    4,
]  # off-tone frequencies, in cycles per written span
CHUNK = 1024  # time rows per chunk
# The noise source of `source`: S/SEFD 0.5, 45° from zenith along the diagonal of the arrays so
# that long baselines decorrelate measurably, weaker in pol 1
SOURCE = {"snr": 0.5, "direction": [0.45, 0.55], "pol": [1, 0.7]}
SEGMENT = 128  # samples per segment, for the errors with a noise source
NUM_SOURCE_DISHES = 64  # dishes whose covariances `source` checks
NUM_DELAY_BINS = 4
WOLA_HOP = WOLA_SIZE // 2
NUM_POSITION_BINS = WOLA_HOP // SEGMENT
TRACK_PHASE = 0.25  # the largest phase change per frame of the tracked tone, in turns
# The pulses: peak power relative to the receiver noise, FWHM in intensity (s), direction, DM of
# `pulse_dm` (pc cm⁻³), frames written, samples per power bin, adjacent channels of `pulse_dm`,
# dishes and time points of the `pulse` covariances
PULSE_SNR = 1.0
PULSE_FWHM = 4e-3
PULSE_DIRECTION = [0.3, 0.2]
PULSE_DM = 100
PULSE_FRAMES = {"pulse": 3, "pulse_dm": 4}
PULSE_BIN = 128
PULSE_DM_CHANNELS = 8
PULSE_SUBBANDS = 64  # sub-bands of a channel for the coherence of the dispersed pulse
NUM_PULSE_DISHES = 16
PULSE_VIS_POINTS = 33
# `models`: BB phase lifetime and number of lifetimes written, BB frames written, and the BB
# tracking beams (id, RA, Dec in degrees) by telescope. These are fixed numbers, so that a model
# error does not cancel between the input and the check; at the first sample (`large_seq`) they
# are near the grid directions (0.1, 0.05) and (0.3, -0.25).
MODEL_LIFETIME_FRAMES = 3
MODEL_LIFETIMES = 8
MODEL_BB_FRAMES = 2
TRACKING_BEAMS = {
    "CHORDTelescope": [(1000, 173.7910, 51.8120), (1001, 185.2802, 32.3379)],
    "CHIMETelescope": [(1000, 81.8947, 51.8324), (1001, 93.3844, 32.3573)],
}


def tone_sources(config):
    """Tone A on polarization 0 in every channel, near the channel edge; tone B on polarization
    1 only in the lines of coarse channels c1 + 1 and c3 (c_i: the i-th simulated channel), so
    that channel c1 holds only the alias H(δ_B + 1) and channel c3 only its own line."""
    num_times = value(config, "num_times")
    channels = value(config, "frequency_channels")
    return [
        {
            "amplitude": 1.0,
            "direction": [0.5, 0.4],
            "tone_cycles_per_frame": round(0.43 * num_times),
            "phase": 0.3,
            "pol": [1, 0],
        },
        {
            "amplitude": 1.5,
            "direction": [-0.3, 0.6],
            "tone_cycles_per_frame": round(-0.4 * num_times),
            "pol": [0, 1],
            "channels": [channels[1] + 1, channels[3]],
        },
    ]


def track_source(config):
    """A tone with a `track` that moves by at most `TRACK_PHASE` turns per frame in any input:
    held before 0.5 frames, then along x until 2.25 frames, then along y until 2.5 frames, then
    held."""
    seq0 = large_seq(config)
    num_times = value(config, "num_times")
    pos, exists = dish_positions(config)
    nu = np.abs(sky_frequency(config, value(config, "frequency_channels"))).max()
    speed = TRACK_PHASE * 299792458.0 / (nu * np.linalg.norm(pos[exists], axis=1).max())
    n0 = np.array([0.2, -0.1])
    n1 = n0 + [1.75 * speed, 0]
    n2 = n1 + [0, 0.25 * speed]
    return {
        "amplitude": 1.0,
        "track": [
            [seq0 + num_times // 2, *n0],
            [seq0 + 9 * num_times // 4, *n1],
            [seq0 + 5 * num_times // 2, *n2],
        ],
        "tone_cycles_per_frame": round(0.2 * num_times),
        "phase": 0.5,
        "pol": [1, 0.6],
    }


def low_end(config):
    """The configured channel with the lowest sky frequency, and the direction (+1 or -1) of
    the channel numbers away from it: the first channel in odd Nyquist zones, the last in even
    ones (CHIME)."""
    channels = value(config, "frequency_channels")
    return (channels[0], 1) if zone_sign(config) > 0 else (channels[-1], -1)


def pulse_variables(config, variant):
    """The pulse of `pulse` or `pulse_dm` and, for `pulse_dm`, the frequency channels: up to
    `PULSE_DM_CHANNELS` channels adjacent to the one with the lowest sky frequency, in the slots
    of its FRB output band (which keep their number), and the pulse referred to the second
    of them."""
    seq0 = large_seq(config)
    num_times = value(config, "num_times")
    pulse = {
        "snr": PULSE_SNR,
        "direction": PULSE_DIRECTION,
        "fwhm_samples": round(PULSE_FWHM * channel_width(config)),
    }
    if variant == "pulse":
        return None, dict(pulse, peak_seq=seq0 + num_times, dm=0)
    channels = list(value(config, "frequency_channels"))
    require(
        channels == sorted(channels), "pulse_dm: the frequency channels must be sorted"
    )
    end, step = low_end(config)
    ((lo, hi),) = [
        r
        for r in config["frb_output_schedule"]["upchan_channel_ranges"].values()
        if r[0] <= end < r[1]
    ]
    num = min(PULSE_DM_CHANNELS, sum(lo <= c < hi for c in channels))
    adjacent = sorted(end + step * k for k in range(num))
    slots = slice(0, num) if step > 0 else slice(len(channels) - num, len(channels))
    rest = channels[num:] if step > 0 else channels[:-num]
    require(
        num >= 2 and (rest[0] > adjacent[-1] if step > 0 else rest[-1] < adjacent[0]),
        "pulse_dm: no room for adjacent channels",
    )
    channels[slots] = adjacent
    return channels, dict(
        pulse,
        peak_seq=seq0 + 2 * num_times,
        dm=PULSE_DM,
        reference_frequency=float(sky_frequency(config, end + step)),
    )


def model_variables(config):
    """`models`: fixed BB beams on a line at n_x = -0.4, the tracking beams `TRACKING_BEAMS`,
    and T2's tone (check_phases.py) on a `track` that follows the first one, with a point at
    every frame boundary."""
    seq0 = large_seq(config)
    num_times = value(config, "num_times")
    tracking = [
        {"id": i, "ra_cirs_deg": ra, "dec_cirs_deg": dec}
        for i, ra, dec in TRACKING_BEAMS[config["telescope"]["name"]]
    ]
    num_fixed = value(config, "bb_num_beams") - len(tracking)
    fixed = [
        {"id": b, "x_dir_grid": -0.4, "y_dir_grid": -0.4 + 0.8 * b / (num_fixed - 1)}
        for b in range(num_fixed)
    ]
    # More frames than are written, since the generator runs ahead of the writers
    seqs = seq0 + num_times * np.arange(2 * MODEL_LIFETIMES * MODEL_LIFETIME_FRAMES + 1)
    track = grid_track(
        config, tracking[0]["ra_cirs_deg"], tracking[0]["dec_cirs_deg"], seqs
    )
    return {
        "sources": [
            {
                "amplitude": check_phases.AMPLITUDE,
                "track": [[int(t), *map(float, n)] for t, n in zip(seqs, track)],
                "tone_cycles_per_frame": check_phases.tone_cycles(config),
            }
        ],
        "noise_rms": check_phases.NOISE,
        "noise_period_frames": 0,
        "bf_mask_lifetime_frames": MODEL_LIFETIME_FRAMES,
        "bb_beam_layout": {"fixed_mode": "manual", "fixed_beams": fixed},
        "bb_tracking_beams": tracking,
        "outputs": ["bb_beams", "bb_beam_positions", "bb_beam_ids"],
        "write_frames": {
            "bb_beams": MODEL_BB_FRAMES,
            "bb_beam_positions": MODEL_LIFETIMES,
            "bb_beam_ids": MODEL_LIFETIMES,
        },
    }


def variables(tel, config, variant):
    if variant == "models":
        return {
            "first_fpga_seq_num": large_seq(config),
            "input_kind": "sky",
            **model_variables(config),
        }
    var = {
        "first_fpga_seq_num": large_seq(config),
        "input_kind": "sky",
        "noise_rms": NOISE_RMS,
        "fengine_num_taps": FENGINE_NUM_TAPS,
        "fengine_window": "hamming",
        "noise_period_frames": 2 if variant == "periodic" else 0,
        "outputs": ["voltage"],
        "write_frames": {"voltage": NUM_FRAMES},
    }
    if variant == "noise":
        # A small output that keeps kotekan running for the generator rate
        var["outputs"].append("rfi_S012tilde")
        var["write_frames"]["rfi_S012tilde"] = TIMING_FRAMES
    if variant == "tones":
        var["sources"] = tone_sources(config)
    if variant == "source":
        var["noise_sources"] = [SOURCE]
    if variant == "track":
        var["sources"] = [track_source(config)]
    if variant in PULSE_FRAMES:
        channels, pulse = pulse_variables(config, variant)
        var["pulses"] = [pulse]
        var["write_frames"]["voltage"] = PULSE_FRAMES[variant]
        if channels is not None:
            var["frequency_channels"] = channels
    return var


def chunks(data):
    """The int4 components (real, imaginary; int8) of `data` [T, E] (bytes) in chunks of time
    rows, each with the next `NUM_LAGS` rows appended: (first row, re, im)."""
    for t0 in range(0, data.shape[0], CHUNK):
        rows = data[t0 : t0 + CHUNK + NUM_LAGS]
        yield t0, (rows >> 4).astype(np.int8) - 8, (rows & 0xF).astype(np.int8) - 8


def mean_error(per_input):
    """Mean over inputs (axis -1) and its standard error."""
    n = per_input.shape[-1]
    return per_input.mean(axis=-1), per_input.std(axis=-1, ddof=1) / math.sqrt(n)


def compare(values, label, measured, model, error):
    values.append((label, float(measured), float(model), float(error)))


def verdict(values, results):
    """Fail unless every value agrees with its model within the threshold for their number."""
    require(bool(values), "no input statistics")
    threshold = sigma_threshold(len(values))
    bad = []
    for label, measured, model, error in values:
        require(math.isfinite(error) and error > 0, f"{label}: invalid uncertainty")
        z = (measured - model) / error
        line = f"{label}: {measured:.6g} (model {model:.6g} ± {error:.2g}, {z:+.1f}σ)"
        if not abs(z) <= threshold:
            bad.append(line)
    results.append(f"{len(values)} values within {threshold:.2f}σ of the model")
    require(
        not bad,
        f"{len(bad)} of {len(values)} values beyond {threshold:.2f}σ:\n    "
        + "\n    ".join(bad)
        + "\n  "
        + "\n  ".join(results),
    )
    return results


def generator_rate(out_dir):
    """The last average time per frame (ms) of inventVoltage's timing statistics, or None."""
    with open(out_dir + ".log", errors="replace") as log:
        times = findall(r"avg:\s+([0-9.]+) ms/frame", log.read())
    return float(times[-1]) if times else None


def check_noise(data, var, config, values, results):
    """Histogram, rms, autocorrelation, frame boundaries and repetition of noise [T, E]."""
    num_times = value(config, "num_times")
    num_rows, num_inputs = data.shape
    sigma = var["noise_rms"]
    shape = fengine_shape(config)
    rho = fengine_autocorrelation(shape)

    # The model itself: P(δ) from ρ must equal Σ_j H(δ + j)², normalized over the channel
    delta = np.arange(64) / 64 - 0.5
    aliased = sum(fengine_response(shape, delta + j) ** 2 for j in range(-8, 9))
    spectrum = fengine_spectrum(shape, delta)
    mismatch = np.abs(spectrum - aliased / aliased.mean()).max()
    require(mismatch < 1e-6, f"kit: P(δ) differs from Σ_j H(δ + j)² by {mismatch:.1e}")
    results.append(
        f"P(δ) from ρ equals Σ_j H(δ + j)² within {mismatch:.0e}: P(0) {spectrum[32]:.4f}, "
        f"P(±1/2) {spectrum[0]:.4f}"
    )

    # Per input: Σ x_t x_{t+m} over both components; per input group: the histogram
    lags = np.zeros((NUM_LAGS + 1, num_inputs))
    boundary = np.zeros((NUM_LAGS + 1, num_inputs))
    hist = np.zeros((NUM_GROUPS, 16))
    group = np.arange(num_inputs) % NUM_GROUPS
    for t0, re, im in chunks(data):
        rows = min(CHUNK, num_rows - t0)
        for nibble in [re, im]:
            codes = group[None, :] * 16 + nibble[:rows].astype(int) + 8
            hist += np.bincount(codes.ravel(), minlength=16 * NUM_GROUPS).reshape(
                -1, 16
            )
            x = nibble.astype(np.int16)
            for m in range(NUM_LAGS + 1):
                pairs = min(rows, num_rows - m - t0)
                lags[m] += (x[:pairs] * x[m : m + pairs]).sum(axis=0)
                # Pairs (t, t + m) across a frame boundary
                for t in range(t0, t0 + pairs):
                    if (t + m) // num_times != t // num_times:
                        boundary[m] += x[t - t0] * x[t - t0 + m]

    require(
        hist[:, 0].sum() == 0, f"voltage: {int(hist[:, 0].sum())} components are -8"
    )
    p_model = rounding_probabilities(sigma)
    p_mean, p_err = mean_error((hist[:, 1:] / hist[:, 1:].sum(axis=1, keepdims=True)).T)
    for k in range(15):
        compare(values, f"P({k - 7:+d})", p_mean[k], p_model[k], p_err[k])
    worst = np.abs((p_mean - p_model) / p_err).max()
    results.append(
        f"histogram: P(0) {p_mean[7]:.5f} (model {p_model[7]:.5f}), P(±7) "
        f"{p_mean[0] + p_mean[14]:.5f} ({p_model[0] + p_model[14]:.5f}), largest deviation "
        f"{worst:.1f}σ"
    )

    num_boundaries = num_rows // num_times - 1
    line = []
    for m in range(NUM_LAGS + 1):
        model = quantized_correlation(sigma, rho[m]) if m else rounding_variance(sigma)
        mean, err = mean_error(lags[m] / (2 * (num_rows - m)))
        compare(values, f"lag {m}", mean, model, err)
        if m == 0:
            results.append(
                f"rms {math.sqrt(mean):.5f} LSB (model {math.sqrt(model):.5f}, "
                f"noise_rms {sigma})"
            )
            var0 = mean
            continue
        line.append(
            f"lag {m} {mean / var0:+.5f} ({model / rounding_variance(sigma):+.5f}, "
            f"ρ {rho[m]:+.5f})"
        )
        mean, err = mean_error(boundary[m] / (2 * m * num_boundaries))
        compare(values, f"lag {m} across frame boundaries", mean, model, err)
    results.append("autocorrelation after rounding: " + ", ".join(line))
    results.append(
        f"across {num_boundaries} frame boundaries: lag 1 "
        f"{mean_error(boundary[1] / (2 * num_boundaries))[0] / var0:+.4f}"
    )


def rounding_variance(sigma):
    p = rounding_probabilities(sigma)
    return (p * np.arange(-7, 8) ** 2).sum()


def check_repetition(data, var, config, values, results):
    """Frames must be uncorrelated, except frames a noise period apart, which are equal."""
    num_times = value(config, "num_times")
    num_frames = data.shape[0] // num_times
    period = var["noise_period_frames"]
    frames = data.reshape(num_frames, num_times, -1)
    for k in range(num_frames):
        for k2 in range(k + 1, num_frames):
            if period and (k2 - k) % period == 0:
                equal = np.array_equal(frames[k], frames[k2])
                require(
                    equal,
                    f"voltage: frames {k} and {k2} differ (noise period {period})",
                )
                results.append(f"frames {k} and {k2} are equal (noise period {period})")
                continue
            cross = np.zeros(frames.shape[2])
            for t0 in range(0, num_times, CHUNK):
                a, b = frames[k, t0 : t0 + CHUNK], frames[k2, t0 : t0 + CHUNK]
                for shift, mask in [(4, 0xFF), (0, 0xF)]:
                    xa = ((a & mask) >> shift).astype(np.int16) - 8
                    xb = ((b & mask) >> shift).astype(np.int16) - 8
                    cross += (xa * xb).sum(axis=0)
            mean, err = mean_error(cross / (2 * num_times))
            compare(values, f"frames {k}, {k2} correlation", mean, 0, err)
            correlation = mean / rounding_variance(var["noise_rms"])
            results.append(f"frames {k} and {k2}: correlation {correlation:+.1e}")


def gain_ratio(model, measured, noise):
    """The least-squares ratio of the coherent averages `measured` to `model`, and its error per
    component for the noise variance `noise` of a coherent average."""
    weight = (np.abs(model) ** 2).sum()
    return (model.conj() * measured).sum() / weight, math.sqrt(noise / (2 * weight))


def check_tones(data, seq, var, config, values, results):
    """The coherent average of every input at each tone against its model."""
    num_times = value(config, "num_times")
    num_rows = data.shape[0]
    sigma = var["noise_rms"]
    sources = var["sources"]
    shape = fengine_shape(config)
    channels = value(config, "frequency_channels")
    # Frequencies (cycles per sample): per source the tone and the off-tone bins
    span = num_rows / num_times
    freqs = [
        (s["tone_cycles_per_frame"] + n / span) / num_times
        for s in sources
        for n in [0] + OFF_BINS
    ]
    t = seq - var["first_fpga_seq_num"] + np.arange(num_rows)
    coherent = np.zeros((len(freqs), data.shape[1]), complex)
    for t0, re, im in chunks(data):
        e = np.empty((min(CHUNK, num_rows - t0), data.shape[1]), np.complex64)
        e.real, e.imag = re[: len(e)], im[: len(e)]
        u = np.exp(-2j * np.pi * np.outer(t[t0 : t0 + len(e)], freqs)).astype(
            np.complex64
        )
        coherent += u.T @ e
    coherent /= num_rows
    coherent = coherent.reshape(len(sources), 1 + len(OFF_BINS), *data.shape[1:])

    num_freqs = len(channels)
    for s, source in enumerate(sources):
        pol = int(np.argmax(source["pol"]))
        g = tone_coefficient(config, source)[:, pol]  # [F, D]
        measured = coherent[s, 0].reshape(num_freqs, -1, g.shape[1])[:, pol]
        off = coherent[s, 1:].reshape(len(OFF_BINS), num_freqs, -1, g.shape[1])[
            :, :, pol
        ]
        # The noise variance of a coherent average, from the off-tone bins of all inputs
        noise = (np.abs(off) ** 2).mean()
        # The int4 tone gain is smooth in the amplitude; interpolate it
        amplitudes = np.linspace(0, np.abs(g).max(), 201)
        gain = np.interp(np.abs(g), amplitudes, tone_gain(amplitudes, sigma))
        model = gain * g
        # χ² of the residuals, with noise / 2 per component and 2 degrees of freedom per input;
        # its error includes that of the noise estimate (|off|² is exponentially distributed)
        dof = 2 * g.size
        chi2 = (np.abs(measured - model) ** 2).sum() / (noise / 2)
        chi2_err = dof * math.sqrt(2 / dof + 1 / off.size)
        compare(values, f"tone {s} χ² over {g.size} inputs", chi2, dof, chi2_err)
        # The gain against the model over all inputs and per channel with a line, real and
        # imaginary part
        total, total_err = gain_ratio(model, measured, noise)
        compare(values, f"tone {s} gain", total.real, 1, total_err)
        compare(values, f"tone {s} phase", total.imag, 0, total_err)
        ratios = []
        for f in np.nonzero((np.abs(g) ** 2).sum(axis=1) > 0)[0]:
            ratio, err = gain_ratio(model[f], measured[f], noise)
            compare(values, f"tone {s} channel {channels[f]} gain", ratio.real, 1, err)
            compare(values, f"tone {s} channel {channels[f]} phase", ratio.imag, 0, err)
            ratios.append(ratio)
        delta = source["tone_cycles_per_frame"] / num_times
        responses = ", ".join(
            f"H({delta + j:+.3f}) {fengine_response(shape, delta + j):+.4f}"
            for j in [-1, 0, 1]
        )
        ratios = np.array(ratios)
        results.append(
            f"tone {s} (δ {delta:+.3f}, {responses}): χ²/dof {chi2 / dof:.4f} over {g.size} "
            f"inputs, gain {total.real:.5f} ± {total_err:.5f} overall, "
            f"{np.abs(ratios).min():.4f} to {np.abs(ratios).max():.4f} and phase "
            f"{np.degrees(np.angle(ratios)).min():+.2f} to "
            f"{np.degrees(np.angle(ratios)).max():+.2f} deg in {len(ratios)} channels, int4 gain "
            f"{gain.min():.4f} to {gain.max():.4f}"
        )
        if "channels" in source:
            power = (np.abs(measured) ** 2).mean(axis=1) / noise
            for f in range(num_freqs):
                if channels[f] in [
                    c + j for c in source["channels"] for j in [-1, 0, 1]
                ]:
                    results.append(
                        f"tone {s} channel {channels[f]}: |coherent| "
                        f"{np.abs(measured[f]).mean():.4f}, model {np.abs(model[f]).mean():.4f}"
                    )
            others = [f for f in range(num_freqs) if (np.abs(g[f]) == 0).all()]
            results.append(
                f"tone {s}: {len(others)} channels without a line, power/noise "
                f"{power[others].max():.3f} at most"
            )


def segment_stats(per_segment, segments=None):
    """Mean over segments (axis 0) and its standard error; with `segments`, the mean over those
    segments with the error from the scatter of all segments."""
    n = per_segment.shape[0]
    err = per_segment.std(axis=0, ddof=1)
    if segments is None:
        return per_segment.mean(axis=0), err / math.sqrt(n)
    return per_segment[segments].mean(axis=0), err / math.sqrt(len(segments))


def source_dishes(config, direction):
    """Up to `NUM_SOURCE_DISHES` existing dishes, spread over the array, including the two with
    the smallest and largest delay."""
    pos, exists = dish_positions(config)
    dishes = np.nonzero(exists)[0]
    if len(dishes) <= NUM_SOURCE_DISHES:
        return dishes
    delay = pos[dishes] @ direction_vector(direction)
    spread = np.round(np.linspace(0, len(dishes) - 1, NUM_SOURCE_DISHES - 2)).astype(
        int
    )
    return np.unique(
        np.concatenate([dishes[[delay.argmin(), delay.argmax()]], dishes[spread]])
    )


def quantized_covariance(vis, sigma):
    """E[Q(x_a) Q(x_b)*] for complex Gaussian inputs with covariance `vis` [..., P, D, P, D]
    and standard deviation per component `sigma` [P]: per component pair, Mehler's expansion
    for the correlation (Re or Im of vis) / 2 σ_a σ_b."""
    model = np.zeros(vis.shape, complex)
    for pa in range(len(sigma)):
        for pb in range(len(sigma)):
            v = vis[..., pa, :, pb, :] / (2 * sigma[pa] * sigma[pb])
            model[..., pa, :, pb, :] = 2 * (
                quantized_correlation(sigma[pa], v.real, sigma_b=sigma[pb])
                + 1j * quantized_correlation(sigma[pa], v.imag, sigma_b=sigma[pb])
            )
    return model


def wola_deviation():
    """The largest deviation from 1 of Σ_b w[t - b H] w[t + m - b H] over the overlap-add blocks b
    (hop H) that hold both samples, for lags m <= `NUM_LAGS`: the window's change of the
    covariance."""
    n = np.arange(WOLA_SIZE)
    w = np.sin(np.pi * (n + 0.5) / WOLA_SIZE)
    worst = 0.0
    t = np.arange(WOLA_HOP)
    for m in range(NUM_LAGS + 1):
        total = np.zeros(WOLA_HOP)
        for b in range(-2, 2):
            a, c = t - b * WOLA_HOP, t + m - b * WOLA_HOP
            both = (a >= 0) & (a < WOLA_SIZE) & (c >= 0) & (c < WOLA_SIZE)
            total[both] += w[a[both]] * w[c[both]]
        worst = max(worst, np.abs(total - 1).max())
    return worst


def check_source(voltage, var, config, values, results):
    """Covariances of a noise source between the inputs of a subset of dishes, autocorrelation and
    stationarity, with errors from the scatter between segments of `SEGMENT` samples."""
    source = var["noise_sources"][0]
    sigma = var["noise_rms"]
    channels = value(config, "frequency_channels")
    rho = fengine_autocorrelation(fengine_shape(config))
    dishes = source_dishes(config, source["direction"])
    num_rows = voltage.data.shape[0]
    num_segments = num_rows // SEGMENT
    num_freqs, num_pols, num_dishes = len(channels), 2, len(dishes)
    num_inputs = num_pols * num_dishes

    deviation = wola_deviation()
    require(
        deviation < 1e-5,
        f"overlap-add window changes the covariance by {deviation:.1e}",
    )
    results.append(
        f"overlap-add window: covariance at lags 0 to 3 within {deviation:.1e}"
    )

    # Models: the source covariance, per component standard deviation, after rounding
    vis = source_visibility(config, source, dishes)  # [F, P, D, P, D]
    source_power = np.array(
        [vis[0, p, 0, p, 0].real / 2 for p in range(num_pols)]
    )  # per component
    sig = np.sqrt(sigma**2 + source_power)
    model = quantized_covariance(vis, sig).reshape(num_freqs, num_inputs, num_inputs)
    # The same without bandwidth decorrelation: the full correlation at the channel centre
    pos, _ = dish_positions(config)
    delay = geometric_delay(config, direction_vector(source["direction"]), pos[dishes])
    pol = np.array(source["pol"], dtype=float)
    nu = sky_frequency(config, channels)
    narrow = (
        2
        * source["snr"]
        * sigma**2
        * np.exp(-2j * np.pi * nu[:, None, None] * (delay[:, None] - delay[None, :]))
    )
    narrow = narrow[:, None, :, None, :] * (
        pol[:, None, None, None] * pol[None, None, :, None]
    )
    model_narrow = quantized_covariance(narrow, sig).reshape(model.shape)

    # Pairs a < b, and their groups: polarization pair, delay bin, dish
    ia, ib = np.triu_indices(num_inputs, 1)
    pa, pb = ia // num_dishes, ib // num_dishes
    da, db = ia % num_dishes, ib % num_dishes
    pair_class = pa + pb  # 0: pol 0 pair, 1: cross-polarization, 2: pol 1 pair
    baseline = np.abs(delay[da] - delay[db]) * abs(
        sky_frequency(config, 1) - sky_frequency(config, 0)
    )
    edges = np.quantile(baseline[da != db], np.linspace(0, 1, NUM_DELAY_BINS + 1))
    delay_bin = np.clip(
        np.searchsorted(edges, baseline, side="right") - 1, 0, NUM_DELAY_BINS - 1
    )
    groups = np.zeros((len(ia), 3 + NUM_DELAY_BINS + num_dishes))
    groups[np.arange(len(ia)), pair_class] = 1
    groups[np.arange(len(ia)), 3 + delay_bin] = da != db
    groups[np.arange(len(ia)), 3 + NUM_DELAY_BINS + da] = 1
    groups[np.arange(len(ia)), 3 + NUM_DELAY_BINS + db] = 1

    # Per segment and channel: Σ conj(model) R over each group (R the covariance estimate),
    # for the model and the narrow-band model; autocorrelation per polarization and lag
    numer = np.zeros((num_segments, num_freqs, groups.shape[1]), complex)
    numer_narrow = np.zeros((num_segments, num_freqs, groups.shape[1]), complex)
    lags = np.zeros((num_segments, num_pols, NUM_LAGS + 1))
    data = voltage.data[: num_segments * SEGMENT][..., dishes]  # [T, F, P, D]
    for f0 in range(0, num_freqs, 8):
        x = decode_int4x2(data[:, f0 : f0 + 8]).astype(np.complex64)
        x = x.reshape(num_segments * SEGMENT, -1, num_inputs)  # [T, f, I]
        xs = x.reshape(num_segments, SEGMENT, x.shape[1], num_inputs)
        cov = (
            np.matmul(xs.transpose(0, 2, 3, 1), xs.conj().transpose(0, 2, 1, 3))
            / SEGMENT
        )
        pairs = cov[:, :, ia, ib]  # [S, f, pairs]
        m = model[f0 : f0 + 8, ia, ib]
        numer[:, f0 : f0 + 8] = (m.conj() * pairs) @ groups
        m = model_narrow[f0 : f0 + 8, ia, ib]
        numer_narrow[:, f0 : f0 + 8] = (m.conj() * pairs) @ groups
        for lag in range(NUM_LAGS + 1):
            prod = (x[: len(x) - lag] * x[lag:].conj()).real
            prod = np.concatenate([prod, np.zeros((lag, *prod.shape[1:]))])
            prod = prod.reshape(num_segments, SEGMENT, x.shape[1], num_pols, num_dishes)
            lags[:, :, lag] += prod.sum(axis=(1, 2, 4))
    # The last segment lacks `lag` products
    lags /= SEGMENT * num_freqs * num_dishes
    lags[-1] *= SEGMENT / (SEGMENT - np.arange(NUM_LAGS + 1))
    denom = (np.abs(model[:, ia, ib]) ** 2) @ groups  # [F, groups]
    denom_narrow = (np.abs(model_narrow[:, ia, ib]) ** 2) @ groups

    def gain(numerator, denominator, label, segments=None):
        mean, err = segment_stats(numerator / denominator, segments)
        compare(values, f"{label} gain", mean.real, 1, err)
        compare(values, f"{label} phase", mean.imag, 0, err)
        return mean, err

    classes = ["pol 0 pairs", "cross-polarization", "pol 1 pairs"]
    line = []
    for c in range(3):
        mean, err = gain(numer[:, :, c].sum(axis=1), denom[:, c].sum(), classes[c])
        line.append(f"{classes[c]} {mean.real:.5f} ± {err:.5f}")
    results.append("source gain: " + ", ".join(line))
    every = numer[:, :, :3].sum(axis=2)  # [S, F]
    ratios = []
    for f in range(num_freqs):
        mean, err = gain(every[:, f], denom[f, :3].sum(), f"channel {channels[f]}")
        ratios.append(mean)
    ratios = np.array(ratios)
    results.append(
        f"per channel: gain {ratios.real.min():.4f} to {ratios.real.max():.4f}, phase "
        f"{np.degrees(np.angle(ratios)).min():+.2f} to {np.degrees(np.angle(ratios)).max():+.2f} deg "
        f"in {num_freqs} channels"
    )

    # The gain of each delay bin relative to the bin of the shortest delays, in which the
    # realized source power, common to all pairs, cancels
    def bin_gain(numerator, denominator, q):
        return numerator[:, :, 3 + q].sum(axis=1) / denominator[:, 3 + q].sum()

    line = []
    for q in range(NUM_DELAY_BINS):
        g = 3 + q
        decorrelation = (np.abs(model[:, ia, ib]) * groups[:, g]).sum() / (
            np.abs(model_narrow[:, ia, ib]) * groups[:, g]
        ).sum()
        if q == 0:
            mean, err = gain(
                numer[:, :, g].sum(axis=1), denom[:, g].sum(), "delay bin 0"
            )
            line.append(
                f"Δν Δτ {edges[q]:.3f}-{edges[q + 1]:.3f}: |model/narrow| {decorrelation:.5f}, "
                f"gain {mean.real:.5f} ± {err:.5f}"
            )
            continue
        ratio = bin_gain(numer, denom, q) / bin_gain(numer, denom, 0)
        mean, err = gain(ratio, 1, f"delay bin {q} relative to bin 0")
        narrow, _ = segment_stats(
            bin_gain(numer_narrow, denom_narrow, q)
            / bin_gain(numer_narrow, denom_narrow, 0)
        )
        line.append(
            f"Δν Δτ {edges[q]:.3f}-{edges[q + 1]:.3f}: |model/narrow| {decorrelation:.5f}, "
            f"relative gain {mean.real:.5f} ± {err:.5f} (narrow-band model {narrow.real:.5f}, "
            f"{(narrow.real - 1) / err:+.1f}σ)"
        )
    results.append("bandwidth decorrelation by baseline delay: " + "; ".join(line))
    dish_gains = []
    for i in range(num_dishes):
        g = 3 + NUM_DELAY_BINS + i
        mean, _ = gain(
            numer[:, :, g].sum(axis=1), denom[:, g].sum(), f"dish {dishes[i]}"
        )
        dish_gains.append(mean)
    dish_gains = np.array(dish_gains)
    results.append(
        f"per dish ({num_dishes} dishes): gain {dish_gains.real.min():.4f} to "
        f"{dish_gains.real.max():.4f}"
    )

    # Autocorrelation: receiver noise ρ̂[m] plus the source
    line = []
    for p in range(num_pols):
        for lag in range(NUM_LAGS + 1):
            src = (
                source_visibility(config, source, dishes[:1], lag)[0, p, 0, p, 0].real
                / 2
            )
            c = sigma**2 * rho[lag] + src
            if lag == 0:
                expected = 2 * rounding_variance(sig[p])
            else:
                expected = 2 * quantized_correlation(sig[p], c / sig[p] ** 2)
            mean, err = segment_stats(lags[:, p, lag])
            compare(values, f"pol {p} lag {lag}", mean, expected, err)
            if lag == 0:
                var0 = mean
                line.append(
                    f"pol {p}: rms {math.sqrt(mean / 2):.4f} (model {math.sqrt(expected / 2):.4f})"
                )
            else:
                line.append(f"lag {lag} {mean / var0:+.5f} ({expected / var0:+.5f})")
    results.append("autocorrelation of source and receiver noise: " + ", ".join(line))

    # Stationarity: variance and covariance gain against the position within the blocks
    seq = voltage.fpga_seq_num - value(config, "first_fpga_seq_num")
    position = ((seq + np.arange(num_segments) * SEGMENT) % WOLA_HOP) // SEGMENT
    overall = every.sum(axis=1) / denom[:, :3].sum()
    spread = []
    for k in range(NUM_POSITION_BINS):
        segments = np.nonzero(position == k)[0]
        mean, _ = gain(overall, 1, f"position bin {k}", segments)
        variance = []
        for p in range(num_pols):
            expected = 2 * rounding_variance(sig[p])
            v, err = segment_stats(lags[:, p, 0], segments)
            compare(values, f"position bin {k} pol {p} variance", v, expected, err)
            variance.append(v / expected)
        spread.append([mean.real, *variance])
    spread = np.array(spread)
    results.append(
        f"over {NUM_POSITION_BINS} positions of {SEGMENT} samples within the {WOLA_HOP}-sample hop: "
        f"gain {spread[:, 0].min():.4f} to {spread[:, 0].max():.4f}, variance/model "
        f"{spread[:, 1:].min():.4f} to {spread[:, 1:].max():.4f}"
    )


def rounded_moments(sigma):
    """E[Q(x)²] and E[Q(x)⁴] for int4 rounding Q (to [-7, 7]) of a Gaussian x with standard
    deviation `sigma` [...] (the moments of `rounding_variance`, vectorized)."""
    sigma = np.asarray(sigma, dtype=float)
    k = np.arange(-7, 8)
    edges = np.concatenate([[-np.inf], k[:-1] + 0.5, [np.inf]])
    cdf = normal_cdf(np.moveaxis(np.divide.outer(edges, sigma), 0, -1))  # [..., 16]
    prob = np.diff(cdf, axis=-1)
    return prob @ k**2.0, prob @ k**4.0


def pulse_power_bins(voltage, slots, num_bins, dishes):
    """The power per component [len(slots), num_bins], averaged over both polarizations of
    `dishes` and over bins of `PULSE_BIN` samples, of the frequency slots `slots`."""
    power = np.zeros((len(slots), num_bins))
    for i, f in enumerate(slots):
        x = voltage.data[: num_bins * PULSE_BIN, f][..., dishes]  # [T, P, D']
        re = (x >> 4).astype(np.int16) - 8
        im = (x & 0xF).astype(np.int16) - 8
        p = (re**2 + im**2).mean(axis=(1, 2)) / 2
        power[i] = p.reshape(num_bins, PULSE_BIN).mean(axis=1)
    return power


def bin_means(x, num_bins):
    return (
        np.asarray(x)[: num_bins * PULSE_BIN].reshape(num_bins, PULSE_BIN).mean(axis=1)
    )


def spaced_slots(channels, spacing=5):
    """Slots of channels at least `spacing` apart, which share no lines (|j| <= 2)."""
    slots, last = [], None
    for f, c in enumerate(channels):
        if last is None or c - last >= spacing:
            slots.append(f)
            last = c
    return slots


def check_pulse(voltage, var, config, values, results):
    """`pulse`: power per bin, fluence and covariances near the peak against the model."""
    pulse = var["pulses"][0]
    sigma = var["noise_rms"]
    channels = value(config, "frequency_channels")
    seq0 = var["first_fpga_seq_num"]
    num_bins = voltage.data.shape[0] // PULSE_BIN
    seqs = seq0 + np.arange(num_bins * PULSE_BIN)
    _, exists = dish_positions(config)
    dishes = np.nonzero(exists)[0]
    slots = spaced_slots(channels)

    # Without dispersion the pulse power is the same in every channel
    p = pulse_power(config, pulse, channels[slots[0]], seqs)
    model = bin_means(rounded_moments(np.sqrt(sigma**2 + p))[0], num_bins)
    floor = rounding_variance(sigma)
    power = pulse_power_bins(voltage, slots, num_bins, dishes)
    mean, err = mean_error(power.T)
    for b in range(num_bins):
        compare(values, f"pulse power bin {b}", mean[b], model[b], err[b])
    fluence, fluence_err = mean_error((power - floor).sum(axis=1)[None, :])
    compare(values, "pulse fluence", fluence[0], (model - floor).sum(), fluence_err[0])
    peak = np.argmax(model)
    results.append(
        f"pulse: {len(slots)} channels, peak bin {mean[peak]:.4f} (model {model[peak]:.4f}, "
        f"noise {floor:.4f}), fluence {fluence[0]:.2f} (model {(model - floor).sum():.2f}) "
        f"LSB² bins"
    )

    # Deliberate error: the pulse one bin later
    shifted = np.roll(model, 1)
    beyond = np.sum(np.abs(mean - shifted) / err > sigma_threshold(len(values)))
    require(beyond > 0, "pulse: a shift by one bin is not detected")
    results.append(f"pulse one bin late: {beyond} bins beyond the threshold")

    # Covariances near the peak: pol 0 of `NUM_PULSE_DISHES` dishes
    sel = source_dishes(config, PULSE_DIRECTION)
    if len(sel) > NUM_PULSE_DISHES:
        sel = sel[np.round(np.linspace(0, len(sel) - 1, NUM_PULSE_DISHES)).astype(int)]
    window = np.nonzero(np.abs(seqs - pulse["peak_seq"]) <= pulse["fwhm_samples"] / 2)[
        0
    ]
    unit = source_visibility(
        config, dict(pulse, snr=1.0), dishes=sel
    )  # [F, P, D', P, D']
    points = window[
        np.round(np.linspace(0, len(window) - 1, PULSE_VIS_POINTS)).astype(int)
    ]
    a, b = np.triu_indices(len(sel), 1)
    residual = np.zeros((len(slots), len(a)), complex)
    for i, f in enumerate(slots):
        v = decode_int4x2(voltage.data[window, f, 0][:, sel])  # [W, D']
        measured = (v.T @ v.conj())[a, b] / len(window)
        model_vis = 0
        for t in points:
            s = math.sqrt(sigma**2 + p[t])
            model_vis = model_vis + quantized_covariance(
                unit[f] * p[t] / sigma**2, [s, s]
            )[0, a, 0, b] / len(points)
        residual[i] = measured - model_vis
    worst = []
    for part, name in [(residual.real, "re"), (residual.imag, "im")]:
        res_mean, res_err = mean_error(part.T)
        for k in range(len(a)):
            label = f"pulse covariance dishes {sel[a[k]]}-{sel[b[k]]} {name}"
            compare(values, label, res_mean[k], 0, res_err[k])
        worst.append(f"{np.abs(res_mean / res_err).max():.1f}σ ({name})")
    results.append(
        f"pulse covariances: {len(a)} dish pairs over {len(window)} samples near the peak, "
        "largest residual " + ", ".join(worst)
    )


def check_pulse_dm(voltage, var, config, values, results):
    """`pulse_dm`: power per bin of the adjacent channels against the dispersed model."""
    pulse = var["pulses"][0]
    sigma = var["noise_rms"]
    channels = value(config, "frequency_channels")
    seq0 = var["first_fpga_seq_num"]
    num_bins = voltage.data.shape[0] // PULSE_BIN
    seqs = seq0 + np.arange(num_bins * PULSE_BIN)
    _, exists = dish_positions(config)
    dishes = np.nonzero(exists)[0]
    num_inputs = 2 * len(dishes)
    end, step = low_end(config)
    slots = [
        f
        for f, c in enumerate(channels)
        if step * (c - end) >= 0
        and step * (c - end) < PULSE_DM_CHANNELS
        and all(end + step * k in channels for k in range(step * (c - end) + 1))
    ]
    power = pulse_power_bins(voltage, slots, num_bins, dishes)
    # The correlation of the F-engine output between samples, for the error of a bin mean
    rho = fengine_autocorrelation(fengine_shape(config))
    correlation = rho[0] ** 2 + 2 * (rho[1:] ** 2).sum()

    # The pulse power [slot, T] and its power in `PULSE_SUBBANDS` sub-bands [slot, K, T]
    _, _, size = pulse_blocks(config)
    k = np.arange(size)
    band = (
        (np.where(k < size // 2, k, k - size) / size + 0.5) * PULSE_SUBBANDS
    ).astype(int)
    masks = (band[None, :] == np.arange(PULSE_SUBBANDS)[:, None]).astype(float)
    p_bands = np.array(
        [pulse_power(config, pulse, channels[f], seqs, masks) for f in slots]
    )
    p_true = p_bands.sum(axis=1)
    s2 = sigma**2 + p_true
    q2, q4 = rounded_moments(np.sqrt(s2))
    # The gain of int4 rounding for small signals (Bussgang) per sample: Σ_θ φ(θ/s)/s
    s = np.sqrt(s2)
    beta = normal_pdf(np.divide.outer(INT4_THRESHOLDS, s)).sum(axis=0) / s
    # The variance of a bin mean of the input mean of |v|²/2: the rounded power of each input,
    # correlated over the F-engine filter, and the pulse common to all inputs. At any time the
    # dispersed pulse fills a narrow sub-band, so its coherence time is long: Σ_L |R(t, t + L)|²
    # ≈ K Σ_k p_k(t)² over K sub-bands of power p_k, each white within itself.
    own = 2 * (q4 - q2**2) / (4 * num_inputs) * correlation
    common = (
        (num_inputs - 1)
        / num_inputs
        * beta**4
        * PULSE_SUBBANDS
        * (p_bands**2).sum(axis=1)
    )
    err = np.sqrt(np.array([bin_means(v, num_bins) for v in own + common]) / PULSE_BIN)
    model = np.array([bin_means(q, num_bins) for q in q2])
    for i, f in enumerate(slots):
        for b in range(num_bins):
            compare(
                values,
                f"pulse_dm channel {channels[f]} bin {b}",
                power[i, b],
                model[i, b],
                err[i, b],
            )
    chi2 = (((power - model) / err) ** 2).mean()
    centre = bin_means(seqs, num_bins)
    excess = model - model.min(axis=1, keepdims=True)
    lit = excess.sum(axis=1) > 0.01 * excess.sum(axis=1).max()
    results.append(
        f"pulse_dm: χ²/dof {chi2:.3f} over {power.size} bins; arrival (model centroid, frames "
        "after the first sample) "
        + ", ".join(
            f"{channels[f]}: "
            f"{((centre * excess[i]).sum() / excess[i].sum() - seq0) / value(config, 'num_times'):.3f}"
            for i, f in enumerate(slots)
            if lit[i]
        )
    )

    # Deliberate errors: DM reversed, no sweep within a channel
    threshold = sigma_threshold(len(values))
    for label, kwargs, change in [
        ("DM reversed", {}, {"dm": -pulse["dm"]}),
        ("no sweep within a channel", {"chirp": False}, {}),
    ]:
        wrong = np.array(
            [
                bin_means(
                    rounded_moments(
                        np.sqrt(
                            sigma**2
                            + pulse_power(
                                config,
                                dict(pulse, **change),
                                channels[f],
                                seqs,
                                **kwargs,
                            )
                        )
                    )[0],
                    num_bins,
                )
                for f in slots
            ]
        )
        beyond = int(np.sum(np.abs(power - wrong) / err > threshold))
        require(beyond > 0, f"pulse_dm: the model with {label} is not rejected")
        results.append(f"pulse_dm with {label}: {beyond} bins beyond {threshold:.2f}σ")


def check_track(data, seq, var, config, values, results):
    """The coherent average of every input over each half frame at a tracked tone."""
    num_times = value(config, "num_times")
    num_rows, num_inputs = data.shape
    sigma = var["noise_rms"]
    source = var["sources"][0]
    half = num_times // 2
    num_halves = num_rows // half
    delta = source["tone_cycles_per_frame"] / num_times
    freqs = [delta + n / half for n in [0] + OFF_BINS]
    t = seq - var["first_fpga_seq_num"] + np.arange(num_rows)
    coherent = np.zeros((num_halves, len(freqs), num_inputs), complex)
    for t0, re, im in chunks(data):
        e = np.empty((min(CHUNK, num_rows - t0), num_inputs), np.complex64)
        e.real, e.imag = re[: len(e)], im[: len(e)]
        u = np.exp(-2j * np.pi * np.outer(t[t0 : t0 + len(e)], freqs)).astype(
            np.complex64
        )
        coherent[t0 // half] += u.T @ e
    coherent /= half
    _, exists = dish_positions(config)

    def coefficient(s):
        return track_coefficient(config, source, s)[..., exists].reshape(-1)

    # The model per half frame: the average of β(|g|) g over the samples, g linear in time
    amplitudes = np.linspace(0, 1.6 * source["amplitude"], 401)
    gains = tone_gain(amplitudes, sigma)
    model = np.zeros((num_halves, num_inputs), complex)
    constant = np.zeros((num_halves, num_inputs), complex)
    for h in range(num_halves):
        frame = seq + (h // 2) * num_times
        g0, g1 = coefficient(frame), coefficient(frame + num_times)
        for u in (np.arange(16) + 0.5) / 32 + (h % 2) / 2:
            g = g0 + u * (g1 - g0)
            model[h] += np.interp(np.abs(g), amplitudes, gains) * g / 16
        centre = track_direction(source["track"], frame + num_times // 2)
        g = tone_coefficient(config, dict(source, direction=centre))[
            ..., exists
        ].reshape(-1)
        constant[h] = np.interp(np.abs(g), amplitudes, gains) * g
    measured = coherent[:, 0]
    # The noise variance of a coherent average from the off-tone bins ±n: their sum cancels the
    # leakage of the tone's linear change within a half frame
    probes = (
        coherent[:, 1 : 1 + len(OFF_BINS) // 2]
        + coherent[:, len(OFF_BINS) : len(OFF_BINS) // 2 : -1]
    )
    noise = (np.abs(probes) ** 2).mean() / 2
    on = np.abs(model).max(axis=0) > 0
    dof = 2 * on.sum() * num_halves
    chi2 = (np.abs(measured - model)[:, on] ** 2).sum() / (noise / 2)
    chi2_err = dof * math.sqrt(2 / dof + 1 / probes.size)
    compare(
        values,
        f"track χ² over {on.sum()} inputs and {num_halves} half frames",
        chi2,
        dof,
        chi2_err,
    )
    chi2_constant = (np.abs(measured - constant)[:, on] ** 2).sum() / (noise / 2)
    line = []
    for h in range(num_halves):
        ratio, err = gain_ratio(model[h], measured[h], noise)
        compare(values, f"track half frame {h} gain", ratio.real, 1, err)
        compare(values, f"track half frame {h} phase", ratio.imag, 0, err)
        line.append(f"{ratio.real:.5f}{ratio.imag:+.5f}i")
    turns = np.abs(np.angle(model[1::2, on] / model[::2, on])).max() / (2 * np.pi)
    results.append(
        f"track: χ²/dof {chi2 / dof:.4f} over {on.sum()} inputs and {num_halves} half frames "
        f"(with the coefficient at the frame centre instead of interpolated: "
        f"{chi2_constant / dof:.2f}); gain per half frame {', '.join(line)} (± {err:.5f}); "
        f"phase change between half frames up to {turns:.3f} turns"
    )


def check_tracking_beams(out_dir, var, config, results):
    """Every written frame of the BB beam positions holds the fixed beams as configured and the
    tracking beams at kit.grid_track for the centre of its lifetime, within float32 rounding.
    """
    seq0 = var["first_fpga_seq_num"]
    lifetime = MODEL_LIFETIME_FRAMES * value(config, "num_times")
    fixed = var["bb_beam_layout"]["fixed_beams"]
    tracking = var["bb_tracking_beams"]
    positions = read_output(out_dir, "bb_beam_positions")
    seqs = frame_seq_nums(positions)
    require(
        np.array_equal(seqs, seq0 + lifetime * np.arange(len(seqs))),
        f"bb_beam_positions: fpga_seq_num {seqs.tolist()}, expected seq0 + k {lifetime}",
    )
    pos = positions.data.reshape(len(seqs), -1, 2)
    ids = read_output(out_dir, "bb_beam_ids").data.reshape(len(seqs), -1)
    expected = [b["id"] for b in fixed + tracking]
    require(
        np.all(ids == expected), f"bb_beam_ids: {ids[0].tolist()}, expected {expected}"
    )
    fixed_pos = np.array(
        [[b["x_dir_grid"], b["y_dir_grid"]] for b in fixed], np.float32
    )
    require(
        np.all(pos[:, : len(fixed)] == fixed_pos),
        "bb_beam_positions: the fixed beams differ from the configured ones",
    )
    results.append(
        f"bb_beam_positions, bb_beam_ids: {len(seqs)} frames at seq0 + k {lifetime}, "
        f"{len(fixed)} fixed beams as configured, ids as configured"
    )
    # The telescope must sit at the configured array centre. CHIMETelescope reads the site from
    # inst_lat and inst_long, and is at 0, 0 without them.
    tel = config["telescope"]
    site = (tel["origin_itrs_lat_deg"], tel["origin_itrs_lon_deg"])
    written = (
        float(positions.attr("itrs_lat_deg")),
        float(positions.attr("itrs_lon_deg")),
    )
    require(
        np.allclose(written, site, rtol=0, atol=1e-9),
        f"bb_beam_positions: the telescope is at latitude, longitude {written}, not at "
        f"origin_itrs_lat_deg, origin_itrs_lon_deg {site} ({tel['name']} reads "
        f"{'inst_lat and inst_long' if tel['name'] == 'CHIMETelescope' else 'other keys'})",
    )
    results.append(f"telescope site {written[0]}, {written[1]} deg as configured")
    for b, beam in enumerate(tracking):
        measured = pos[:, len(fixed) + b].astype(float)
        ra, dec = beam["ra_cirs_deg"], beam["dec_cirs_deg"]
        model = grid_track(config, ra, dec, seqs + lifetime // 2)
        ulp = np.spacing(np.abs(model).astype(np.float32)).astype(float)
        worst = (np.abs(measured - model) / ulp).max()
        at_start = (np.abs(measured - grid_track(config, ra, dec, seqs)) / ulp).max()
        line = (
            f"tracking beam {beam['id']} (RA {ra:.4f}, Dec {dec:.4f} deg): moves by "
            f"{np.abs(model[-1] - model[0]).max():.2e} over {len(seqs)} lifetimes; written "
            f"positions equal kit.grid_track at the lifetime centres within {worst:.2f} float32 "
            f"ulp (at the lifetime starts: {at_start:.0f} ulp)"
        )
        require(worst <= 1, f"bb_beam_positions: {line}")
        results.append(line)
    return pos[0]


def check_models(out_dir, var, config):
    """`models`: BB tracking beams against kit.grid_track, the tone on the first tracking beam,
    and unit checks of kit.frb2_weights and kit.array_factor."""
    results = []
    positions = check_tracking_beams(out_dir, var, config, results)

    # The tone on the first tracking beam must peak in it (T2's criterion)
    bb = read_output(out_dir, "bb_beams")
    channels = np.array(value(config, "frequency_channels"))
    audit(bb, first_seq=var["first_fpga_seq_num"], frequency_channels=channels)
    source = var["sources"][0]
    f_tone = source["tone_cycles_per_frame"] / value(config, "num_times")
    nu = sky_frequency(config, channels, f_tone)
    centre = bb.fpga_seq_num + bb.data.shape[0] * value(config, "num_times") // 2
    phases = geometric_phases(config, track_direction(source["track"], centre), nu)
    results.append(
        bb_peak_line(bb.data, positions, config, phases, f_tone, check_phases.AMPLITUDE)
    )

    # kit.frb2_frequencies gives as many frequencies as each cudaCalcFRB2Weights command has
    # (kotekan checks its own count against them)
    for command in [
        c
        for stage in find_stages(config, "cudaProcess")
        for c in stage.get("commands", [])
        if c["name"] == "cudaCalcFRB2Weights"
    ]:
        schedule = command.get("upchannelization_schedule_name", "/").strip("/") or None
        count = len(frb2_frequencies(config, schedule))
        expected = value(
            dict(config, frb2_num_frequencies=command["frb2_num_frequencies"]),
            "frb2_num_frequencies",
        )
        require(
            count == expected,
            f"kit.frb2_frequencies: {count} frequencies for schedule {schedule}, "
            f"frb2_num_frequencies is {expected}",
        )
        results.append(
            f"kit.frb2_frequencies: {count} frequencies for schedule {schedule or 'top level'}"
        )

    # At an FRB1 beam, 2θ_M = p and 2θ_N = q are integers, and the weights pick that beam alone
    M, N = (
        value(config, "frb1_num_beams_P") // 2,
        value(config, "frb1_num_beams_Q") // 2,
    )
    nu = frb2_frequencies(config)[:: max(1, value(config, "num_frequencies") // 8)]
    tel = config["telescope"]
    axis_M = 1 if frb1_swap_MN(config) else 0
    sep = [float(tel["dish_separation_x_m"]), float(tel["dish_separation_y_m"])]
    p, q = 3, 2
    direction = np.zeros((len(nu), 2))
    # the FRB2 weights take the separations times -zone_sign
    sep = [-zone_sign(config) * s for s in sep]
    direction[:, axis_M] = p / 2 / M * C0 / nu / sep[axis_M]
    direction[:, 1 - axis_M] = q / 2 / N * C0 / nu / sep[1 - axis_M]
    w2 = np.array([frb2_weights(config, [d], [f])[0, 0] for d, f in zip(direction, nu)])
    one_hot = np.zeros_like(w2, dtype=float)
    one_hot[:, q, p] = 1
    worst = np.abs(w2 - one_hot).max()
    require(worst <= 2e-3, f"kit.frb2_weights: off the FRB1 beam by {worst:.1e}")
    results.append(
        f"kit.frb2_weights: one-hot at FRB1 beam (p, q) = ({p}, {q}) within {worst:.1e} "
        f"at {len(nu)} frequencies"
    )

    # The array factor is the BB beam of the geometric phases (kit.bb_peak_line, T2), and the
    # existing dishes at the beam direction
    _, exists = dish_positions(config)
    beam = (0.1, 0.05)
    directions = [beam, (0.3, -0.25), (0.103, 0.048)]
    af = array_factor(config, directions, beam, nu)  # [F, 3]
    bb_model = np.stack(
        [
            (
                geometric_phases(config, n, nu)
                * geometric_phases(config, beam, nu).conj()
            ).sum(1)
            for n in directions
        ],
        axis=1,
    )
    worst = np.abs(af - bb_model).max() / exists.sum()
    require(
        worst < 1e-9 and np.allclose(af[:, 0], exists.sum()),
        f"kit.array_factor differs from the BB beam model by {worst:.1e}",
    )
    results.append(
        f"kit.array_factor: equals the BB beam model within {worst:.0e}, {exists.sum()} at the beam"
    )
    return results


def check(out_dir, var, config):
    if "bb_tracking_beams" in var:
        return check_models(out_dir, var, config)
    voltage = read_output(out_dir, "voltage")
    channels = value(config, "frequency_channels")
    audit(voltage, first_seq=var["first_fpga_seq_num"], frequency_channels=channels)
    _, exists = dish_positions(config)
    data = voltage.data[..., exists]  # [T, F, P, D]
    data = data.reshape(data.shape[0], -1)
    results = []
    values = []
    if var.get("pulses"):
        if var["pulses"][0]["dm"] == 0:
            check_pulse(voltage, var, config, values, results)
        else:
            check_pulse_dm(voltage, var, config, values, results)
    elif var.get("noise_sources"):
        check_source(voltage, var, config, values, results)
    elif var.get("sources") and "track" in var["sources"][0]:
        check_track(data, voltage.fpga_seq_num, var, config, values, results)
    elif var.get("sources"):
        check_tones(data, voltage.fpga_seq_num, var, config, values, results)
    else:
        check_noise(data, var, config, values, results)
        check_repetition(data, var, config, values, results)
    if "rfi_S012tilde" in var["outputs"]:
        ms = generator_rate(out_dir)
        if ms:
            results.append(
                f"inventVoltage: {ms:.1f} ms/frame ({1000 / ms:.1f} frames/s), including "
                "the waits for the pipeline"
            )
    return verdict(values, results)
