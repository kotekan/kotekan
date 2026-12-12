"""T13 beam sensitivity and FRB2 beam shape: a source must reach the BB, FRB1 and FRB2 beams
with the power that the array factor and the T12 efficiencies predict, FRB2 (and HFB2) beams
must respond as beams steered at their positions, and the noise in the FRB1, FRB2 and HFB1
intensities must have the predicted mean, variance and correlation between beams.

Variants:
- `noise`: noise of `NOISE` LSB with the F-engine channel shape, without repetition. FRB1 (and
  HFB1 on CHIME): every beam has the same mean; the variance over time is that of a χ² of the
  upchannelized samples a beam sums (Tds samples with the autocorrelation of the
  upchannelizer output, 2 polarizations, the fourth cumulant of the int4 output, float16
  accumulation); neighbouring beams are correlated by |γ|², γ the FRB1 beam overlap. FRB2: the
  mean Σ W2 times that of FRB1, the variance and the correlation of neighbouring beams from
  W2 G W2ᵀ, G the FRB1 intensity correlation.
- `zenith`, `far`: a correlated noise source (kit.source_visibility) with S/SEFD `WEAK_SNR` / D
  at zenith and far from zenith (`FAR`), in the linear regime. One BB and one FRB2 beam point at
  the source, and further beams sit midway between the production beams around it. BB: per
  beam the voltage rms and the product of the two polarizations (the source power) against
  check_loading.bb_model with the source spectrum (bandwidth smearing; calcBBPhase uses one
  phase per coarse channel). FRB1: the intensity of every beam and fine channel, relative to
  the mean over beams, is 1 + x (B / D - 1), with x the source correlation after the
  upchannelizer (the T12 chain, check_loading.upchan_source_model) and B the source power in
  the beam (|AF|² of the FRB1 grid averaged over the source spectrum in the fine channel).
  FRB2: W2 (kit.frb2_weights at the sky frequencies of the fine channels) applied to this.
- `shape`: weak tones in noise, one per FRB2 fine channel (`channels`), at a grid of positions
  around one FRB2 beam far from zenith (`FAR`), in units of the FRB1 beam spacing at the tone
  frequency, and midway between this beam and its neighbours. FRB1: A |F|² + N per fine channel
  (A and N fitted, F from kit.frb1_field with the PFB response to all tones in the channel).
  FRB2: A (W2 |F|²) + N Σ W2, without free parameters. Reported: the peak position per fine
  channel (the shift of the steered beam,
  kit.frb2_response, that fits the FRB2 beams), the deviation between FRB1 grid points, and the
  response midway between production FRB2 beams.
- `shape_hfb` (CHIME): as `shape` for HFB1 and HFB2 around one production HFB2 beam, with tones
  only in the fine channels u < 64 of U = 128 (the U = 128 image of fine channel u + 64 then
  holds no tone).

A value passes within kit.sigma_threshold of the number of values compared.

See docs/integration-tests/T13-beam-shape.md.
"""

import math

import numpy as np

from check_loading import (
    InputModel,
    bb_equal_phase,
    bb_model,
    bb_parameters,
    rounded_product,
    segment_stats,
    simulate,
    simulated_moments,
    upchan_source_model,
)
from check_upchan import (
    centres,
    output_noise,
    pass_rule,
    scalar,
    upchan_gains,
)
from kit import (
    C0,
    NUM_TAPS,
    CheckFailed,
    audit,
    decode_bb,
    dish_positions,
    direction_vector,
    fengine_autocorrelation,
    fengine_response,
    fengine_shape,
    fine_channels,
    frb1_field,
    frb1_grid,
    frb1_swap_MN,
    frb2_beam_positions,
    frb2_frequencies,
    frb2_response,
    frb2_weights,
    geometric_delay,
    geometric_phases,
    grid_beam_direction,
    has_bb,
    hfb_upchan_factors,
    input_factor,
    large_seq,
    quantized_correlation,
    read_output,
    require,
    rounded_gaussian,
    rounding_probabilities,
    sky_frequency,
    upchan_response,
    upchan_t_star,
    upchan_window,
    value,
    wola_frequencies,
)

NOISE = 2.8  # input rms per component (LSB)
FENGINE_NUM_TAPS = 4
WEAK_SNR = (
    0.5  # the source has S/SEFD WEAK_SNR / D per input: D·snr = 0.5 in a beam on it
)
# Far from zenith: about 30° (pathfinder, CHORD), 58° north (CHIME, near its last FRB2 row)
FAR = {
    "pathfinder": (0.35, 0.35),
    "chord": (0.35, 0.35),
    "chime": (0.0, math.sin(math.radians(58))),
}
HFB2_CENTRE = (
    0.0,
    math.sin(math.radians(40)),
)  # the HFB2 beam of `shape_hfb` is nearest this
# `shape` tones: amplitude TONE_AMPLITUDE / sqrt(U) LSB (about 0.17 of the output noise rms in
# every U), offsets in FRB1 beam spacings along M and N, assigned to fine channels with a stride
TONE_AMPLITUDE = 0.4
FRB1_OFFSETS = np.arange(-1, 1.001, 0.25)
OFFSET_STRIDE = 37
SHAPE_BEAMS = 25  # the FRB2 (HFB2) beams nearest the shape beam that are checked
BB_FRAMES = 16
HFB2_SAMPLES = 8
NUM_SEGMENTS = 128  # time segments, for the statistical errors
LINE_BINS = 32  # bins per channel width of the source spectrum lines
# The relative variance of one float16 rounding, averaged over the mantissa (log-uniform):
# spacing²/12 with spacing 2^-10 / m, E[m^-2] = 3 / (8 ln 2)
FLOAT16_ROUNDING = 2.0**-20 / 12 * 3 / (8 * math.log(2))
NOISE_BEAMS = 4  # `noise`: FRB2 beams checked, with their neighbours in +x and +y


def variants(config):
    names = ["noise", "zenith", "far", "shape"]
    return names + ["shape_hfb"] * bool(hfb_upchan_factors(config))


################################################################################
# Beams and tones


def beam_list(positions):
    return [
        {"id": b, "x_dir_grid": float(x), "y_dir_grid": float(y)}
        for b, (x, y) in enumerate(positions)
    ]


def neighbours(b0, num_x, num_beams, diagonal=True):
    """The beams next to beam b0 of a grid with `num_x` beams along x (index bx + num_x by)."""
    bx, by = b0 % num_x, b0 // num_x
    steps = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    if diagonal:
        steps += [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    return [
        bx + dx + num_x * (by + dy)
        for dx, dy in steps
        if 0 <= bx + dx < num_x and 0 <= bx + dx + num_x * (by + dy) < num_beams
    ]


def layout(positions, num_x, direction, midway, diagonal=True):
    """Beams at `positions` [R, 2] (a grid with `num_x` beams along x) moved so that one beam
    sits on `direction`: the beam nearest it if it lies within the beams' extent, else the beam
    nearest their centre, unless that moves beams below the horizon (CHIME's BB column); then
    the beam nearest `direction`. With `midway`, the beams farthest from it are replaced by beams
    midway to its neighbours. Returns the positions, the beam on `direction`, its neighbours and
    the midway beams."""
    original = np.array(positions, dtype=float)
    inside = np.all(
        (original.min(axis=0) <= direction) & (direction <= original.max(axis=0))
    )
    for anchor in [direction if inside else original.mean(axis=0), direction]:
        b0 = int(np.argmin(np.hypot(*(original - anchor).T)))
        positions = original + (np.asarray(direction) - original[b0])
        if np.all(np.hypot(*positions.T) < 1):
            break
    nbrs = neighbours(b0, num_x, len(positions), diagonal)
    mid = []
    if midway:
        far = np.argsort(np.hypot(*(positions - positions[b0]).T))[::-1]
        mid = sorted(far[: len(nbrs)].tolist())
        positions[mid] = (positions[b0] + positions[nbrs]) / 2
    return positions, b0, nbrs, mid


def frb2_layout(config, direction, midway):
    return layout(
        frb2_beam_positions(config),
        value(config, "frb2_num_beams_x"),
        direction,
        midway,
    )


def bb_layout(config, direction):
    num_x, num_y = value(config, "bb_num_beams_x"), value(config, "bb_num_beams_y")
    grid = [
        grid_beam_direction(config, "bb", bx, by)
        for by in range(num_y)
        for bx in range(num_x)
    ]
    return layout(grid, num_x, direction, True, diagonal=False)


def hfb2_layout(config):
    """The production HFB2 beams, the beam nearest HFB2_CENTRE and its neighbours."""
    num_x, num_y = value(config, "hfb2_num_beams_x"), value(config, "hfb2_num_beams_y")
    grid = [
        grid_beam_direction(config, "hfb2", bx, by)
        for by in range(num_y)
        for bx in range(num_x)
    ]
    positions, b0, nbrs, _ = layout(grid, num_x, HFB2_CENTRE, False)
    return np.array(grid), b0, nbrs


def frb1_spacing(config, nu):
    """The FRB1 beam spacing c / (2 M σ_M ν) along M and N in direction cosines, as vectors
    [2, 2] in the grid frame (rows M, N)."""
    tel = config["telescope"]
    sep = np.array([tel["dish_separation_x_m"], tel["dish_separation_y_m"]], float)
    num = np.array([value(config, "num_dishes_x"), value(config, "num_dishes_y")])
    step = np.diag(C0 / (2 * num * sep * nu))
    return step[::-1] if frb1_swap_MN(config) else step


def shape_tones(config, centre, nbr_positions, schedule=None, hfb=False):
    """One tone per fine channel of `schedule` (HFB: only u < U/2): at a fine-channel centre,
    restricted to its coarse channel, at an offset from `centre` of FRB1_OFFSETS FRB1 beam
    spacings along M and N, or midway to one of `nbr_positions`, assigned with OFFSET_STRIDE.
    Returns the tones, their fine channel indices, and their offsets ((o_M, o_N) or the
    neighbour index)."""
    num_times = value(config, "num_times")
    offsets = [(o_m, o_n) for o_m in FRB1_OFFSETS for o_n in FRB1_OFFSETS]
    offsets += list(range(len(nbr_positions)))
    nus = frb2_frequencies(config, schedule)
    tones, slots, kinds = [], [], []
    for f, (chan, U, u) in enumerate(fine_channels(config, schedule)):
        if hfb and u >= U // 2:
            continue
        offset = offsets[len(tones) * OFFSET_STRIDE % len(offsets)]
        if isinstance(offset, tuple):
            n = np.asarray(centre) + np.array(offset) @ frb1_spacing(config, nus[f])
        else:
            n = (np.asarray(centre) + nbr_positions[offset]) / 2
        delta = (u - (U - 1) / 2) / U
        tones.append(
            {
                "amplitude": TONE_AMPLITUDE / math.sqrt(U),
                "direction": [float(n[0]), float(n[1])],
                "tone_cycles_per_frame": round(delta * num_times),
                "channels": [int(chan)],
            }
        )
        slots.append(f)
        kinds.append(offset)
    return tones, slots, kinds


def source_direction(tel, variant):
    return [0.0, 0.0] if variant == "zenith" else list(FAR[tel])


def variables(tel, config, variant):
    var = {
        "first_fpga_seq_num": large_seq(config),
        "input_kind": "sky",
        "noise_period_frames": 0,
        "noise_rms": NOISE,
    }
    write = {"frb1_beams": 1, "frb2_beams": 1, "frb2_beam_positions": 1}
    if variant == "noise":
        var["fengine_num_taps"] = FENGINE_NUM_TAPS
        if hfb_upchan_factors(config):
            write["hfb1_beams"] = 1
    elif variant in ["zenith", "far"]:
        snr = WEAK_SNR / value(config, "num_dishes")
        direction = source_direction(tel, variant)
        var["noise_rms"] = NOISE / math.sqrt(1 + snr)
        var["fengine_num_taps"] = FENGINE_NUM_TAPS
        var["noise_sources"] = [{"snr": snr, "direction": direction, "pol": [1, 1]}]
        positions, *roles = frb2_layout(config, direction, True)
        var["frb2_beam_layout"] = {"mode": "manual", "beams": beam_list(positions)}
        var["beam_roles"] = {"frb2": roles}
        if has_bb(config):
            positions, *roles = bb_layout(config, direction)
            var["bb_beam_layout"] = {
                "fixed_mode": "manual",
                "fixed_beams": beam_list(positions),
            }
            var["beam_roles"]["bb"] = roles
            write.update({"bb_beams": BB_FRAMES, "bb_phase": 1, "bb_scale": 1})
    elif variant == "shape":
        positions, *roles = frb2_layout(config, FAR[tel], False)
        b0, nbrs, _ = roles
        var["frb2_beam_layout"] = {"mode": "manual", "beams": beam_list(positions)}
        var["beam_roles"] = {"frb2": roles}
        var["sources"] = shape_tones(config, positions[b0], positions[nbrs])[0]
    else:
        positions, b0, nbrs = hfb2_layout(config)
        var["sources"] = shape_tones(
            config, positions[b0], positions[nbrs], "upchan_hfb", hfb=True
        )[0]
        # HFB1 for the samples of HFB2, from which A and N are fitted
        write = {
            "hfb1_beams": HFB2_SAMPLES,
            "hfb2_beams": HFB2_SAMPLES,
            "hfb2_beam_positions": 1,
        }
    var["outputs"] = list(write)
    var["write_frames"] = write
    return var


def configured_frb2(var):
    """The configured FRB2 beam positions [R, 2] and the roles (the beam on the source or the
    shape centre, its neighbours, the midway beams) that `variables` assigned."""
    beams = var["frb2_beam_layout"]["beams"]
    positions = np.array([[b["x_dir_grid"], b["y_dir_grid"]] for b in beams])
    return (positions, *var["beam_roles"]["frb2"])


################################################################################
# Models


def input_model(config, var, direction=None):
    """The input statistics (check_loading.InputModel) of a generated variant."""
    sources = var.get("noise_sources", [])
    snr = sources[0]["snr"] if sources else 0.0
    r = snr / (1 + snr)
    shape = fengine_shape(config)
    rho = fengine_autocorrelation(shape) if shape else [1.0]
    channels = value(config, "frequency_channels")
    phases = geometric_phases(
        config, direction or [0.0, 0.0], sky_frequency(config, channels)
    )
    return InputModel(var["noise_rms"] * math.sqrt(1 + snr), rho, r, r, phases)


def rounded_k4(sigma):
    """The fourth cumulant per component of a Gaussian of `sigma`, rounded to int4."""
    p = rounding_probabilities(sigma)
    k = np.arange(-7, 8)
    m2 = (p * k**2).sum()
    return (p * k**4).sum() - 3 * m2**2


def noise_terms(config, model, U, downsampling, num_cells, hfb):
    """Variance and adjacent-time covariance of one FRB1 or HFB1 integration.

    Each output sums B adjacent fine channels and T time samples. Account for
    their unequal powers and the PFB overlap across both frequency and time.
    S is the sum of squared voltage covariances, K the fourth cumulant term,
    in units of the squared mean component variance. C1 is the correlation
    between consecutive integrations.
    """
    I = U if hfb else input_factor(config, U)
    B, T = I // U, downsampling // I
    if I == 1:
        taps = np.ones((1, 1, 1))
    else:
        gains = upchan_gains(config, f"upchan_U{I}")
        window = upchan_window(4, I)
        phase = np.exp(-2j * np.pi * np.outer(centres(I), np.arange(len(window))))
        taps = (phase * window * gains[:, None] / I).reshape(U, B, -1)
    auto = model.autocovariance()
    # R_uv(m) = sum_{s,t} h_u(s) h_v(t)* R_x(m I + t - s).
    length = taps.shape[-1]
    cov = np.zeros((U, B, B, 5), complex)
    for m in range(cov.shape[-1]):
        for lag in range(1 - len(auto), len(auto)):
            k = m * I - lag
            if abs(k) < length:
                left = taps[..., max(0, k) : length + min(0, k)]
                right = taps[..., max(0, -k) : length - max(0, k)]
                cov[..., m] += auto[abs(lag)] * (left @ right.conj().swapaxes(1, 2))
    sigma = np.sqrt(np.diagonal(cov[..., 0], axis1=1, axis2=2).real)
    terms = []
    for u in range(U):
        q = np.array([rounded_gaussian(s)[0] ** 2 for s in sigma[u]])
        k4 = sum(rounded_k4(s) for s in sigma[u])
        power = np.zeros(cov.shape[-1])
        for i, a in enumerate(sigma[u]):
            for j, b in enumerate(sigma[u]):
                r = cov[u, i, j] / (a * b)
                re = quantized_correlation(a, r.real, sigma_b=b)
                im = quantized_correlation(a, r.imag, sigma_b=b)
                if i == j:
                    re[0] = q[i]
                power += re**2 + im**2
        power /= q.mean() ** 2
        lags = np.arange(1, len(power))
        s = T * power[0] + 2 * np.maximum(T - lags, 0) @ power[1:]
        k = T * k4 / (2 * num_cells * q.mean() ** 2)
        c1 = np.maximum(T - abs(T - lags), 0) @ power[1:] / (s + k)
        terms.append((s, k, c1))
    return terms


def frb1_overlap(config):
    """|γ|² [Q, P] of the FRB1 beams at a beam offset (Δq, Δp) (circular), for unit weights on
    the cells with existing dishes, and the number of these cells."""
    _, valid = frb1_grid(config)
    N, M = valid.shape
    gamma = np.fft.ifft2(valid.astype(float), s=(2 * N, 2 * M)) * 4 * M * N
    return np.abs(gamma / valid.sum()) ** 2, int(valid.sum())


def convolve(image, kernel):
    """The circular convolution Σ_{k'} kernel[k - k'] image[..., k'] over the last two axes."""
    return np.fft.ifft2(np.fft.fft2(image) * np.fft.fft2(kernel)).real


def line_power(config, factors):
    """The source spectrum in a coarse channel as lines (see `source_lines`), by factor U in
    `factors`: the power [U, J, B] of the alias lines j = -2..2 (F-engine channel shape) in
    LINE_BINS bins per channel width in every fine channel (U = 1: the coarse channel), Σ over
    the noise-source bins δ_k of a bin of H(δ_k + j)² |R_u(δ_k)|², normalized per fine
    channel."""
    shape = fengine_shape(config)
    delta = wola_frequencies()
    k = np.rint(delta * len(delta)).astype(int)
    bins = ((delta + 0.5) * LINE_BINS).astype(int)
    h2 = np.ones((1, len(delta)))
    if shape:
        h2 = np.array([fengine_response(shape, delta + j) ** 2 for j in range(-2, 3)])
    powers = {}
    for U in factors:
        r2 = np.ones((1, len(delta)))
        if U > 1:
            response = np.fft.ifft(upchan_window(4, U), len(delta)) * len(delta) / U
            shifts = ((np.arange(U) - (U - 1) / 2) * len(delta) // U).astype(int)
            r2 = np.abs(response[(k[None, :] - shifts[:, None]) % len(delta)]) ** 2
        power = np.array(
            [[np.bincount(bins, r * h, LINE_BINS) for h in h2] for r in r2]
        )
        powers[U] = power / power.sum(axis=(1, 2), keepdims=True)
    return powers


def source_lines(config, chan, power):
    """The sky frequencies [J, B] of the source lines of `line_power` (`power` [U, J, B]) in
    coarse channel `chan`: line j at the bin centres δ is at ν_{chan+j}(δ)."""
    lines = np.arange(-2, 3) if power.shape[1] > 1 else np.zeros(1, int)
    centre = (np.arange(LINE_BINS) + 0.5) / LINE_BINS - 0.5
    return np.array([sky_frequency(config, chan + j, centre) for j in lines])


################################################################################
# Measurements


def segments(n, num=NUM_SEGMENTS):
    return np.array_split(np.arange(n), min(num, n))


def frb_slots(output):
    """coarse_freq, freq_upchan_factor and freq_upchan_index of the used slots of an FRB1,
    HFB1, FRB2 or HFB2 output."""
    num = len(np.atleast_1d(output.attr("coarse_freq")))
    return [
        np.atleast_1d(output.attr(k))[:num]
        for k in ["coarse_freq", "freq_upchan_factor", "freq_upchan_index"]
    ]


def check_slots(name, output, config, schedule):
    """The used slots of `output` must be the fine channels of kit.fine_channels."""
    expected = np.array(fine_channels(config, schedule)).T
    measured = np.array(frb_slots(output))
    require(
        measured.shape == expected.shape and np.all(measured == expected),
        f"{name}: slots (coarse_freq, freq_upchan_factor, freq_upchan_index) differ from "
        "kit.fine_channels",
    )


################################################################################
# `noise`


def ratio_stats(num, den):
    """The ratio of the means of the segment values `num` and `den` [S, ...] and its error
    (linearized)."""
    r = num.mean(axis=0) / den.mean(axis=0)
    return r, (num - r * den).std(axis=0) / (math.sqrt(len(num)) * den.mean(axis=0))


def noise_model(stats, tds, num_t):
    """From the χ² terms (S, K, C1): Var(I) / E[I]² of one intensity sample, with the float16
    accumulation, the factor (1 - (1 + 2 C1) / n) of the variance estimated around the mean of
    n = `num_t` samples, and the float16 term in the units of S."""
    s, k, c1 = stats
    rounding = FLOAT16_ROUNDING * tds / 3
    return (
        (s + k) / (2 * tds**2) + rounding,
        1 - (1 + 2 * c1) / num_t,
        2 * tds**2 * rounding,
    )


def check_noise_intensity(
    name, data, config, model, prefix, slot_keys, downsampling, points, results
):
    """FRB1 or HFB1 intensities [T, Fbar, Q, P] of noise, whose slots hold the fine channels
    `slot_keys` (U, u) of the upchannelizers `<prefix>_U<U>` and sum `downsampling` / U samples:
    the mean of every beam relative to the mean over beams (1, with the error of the χ²
    model), and per (U, u) the variance over time against the χ² model and the correlation of
    neighbouring beams in p and q, with errors from the time segments of all coarse channels.
    Returns the χ² terms (S, K, C1) per (U, u) and |γ|²."""
    overlap, num_cells = frb1_overlap(config)
    num_t = data.shape[0]
    segs = segments(num_t)
    stats = {}
    for U in sorted(set(U for U, u in slot_keys)):
        terms = noise_terms(
            config, model, U, downsampling, num_cells, prefix == "upchan_hfb"
        )
        for u, term in enumerate(terms):
            stats[U, u] = term
    uniform = np.zeros((len(slot_keys),) + data.shape[2:])
    uniform_e = np.zeros(len(slot_keys))
    per = {}
    for f, (U, u) in enumerate(slot_keys):
        x = data[:, f].astype(np.float64)
        mu = x.mean(axis=0)
        uniform[f] = mu / mu.mean()
        v1 = noise_model(stats[U, u], downsampling // U, num_t)[0]
        uniform_e[f] = math.sqrt(v1 * (1 + 2 * stats[U, u][2]) / num_t)
        dev = (x - mu) / mu
        products = [
            dev**2,
            dev * np.roll(dev, -1, axis=2),
            dev * np.roll(dev, -1, axis=1),
        ]
        per.setdefault((U, u), []).append(
            [[p[seg].mean() for seg in segs] for p in products]
        )
    num_q, num_p = data.shape[2:]
    points.append(
        (
            f"{name} beam mean / mean over beams",
            uniform,
            np.ones(uniform.shape),
            np.broadcast_to(uniform_e[:, None, None], uniform.shape),
            np.ones(uniform.shape, bool),
            [
                ("Fbar", np.arange(len(uniform))),
                ("q", np.arange(num_q)),
                ("p", np.arange(num_p)),
            ],
        )
    )
    keys = sorted(per)
    measured = np.zeros((3, len(keys)))
    errors = np.zeros((3, len(keys)))
    expected = np.zeros((3, len(keys)))
    for i, key in enumerate(keys):
        values = np.concatenate(per[key], axis=1)  # [3, slots × segments]
        measured[0, i], errors[0, i] = segment_stats(values[0])
        for j in (1, 2):
            measured[j, i], errors[j, i] = ratio_stats(values[j], values[0])
        v1, bias, rounding = noise_model(stats[key], downsampling // key[0], num_t)
        s, k, _ = stats[key]
        expected[0, i] = v1 * bias
        expected[1, i] = (s * overlap[0, 1] + k) / (s + k + rounding)
        expected[2, i] = (s * overlap[1, 0] + k) / (s + k + rounding)
    axes = [("(U, u)", np.arange(len(keys)))]
    ok = np.ones(len(keys), bool)
    for j, label in enumerate(
        [
            "variance / mean²",
            "correlation of neighbours in p",
            "correlation of neighbours in q",
        ]
    ):
        points.append(
            (f"{name} {label}", measured[j], expected[j], errors[j], ok, axes)
        )
    ratio = measured[0] / expected[0]
    dof = [2 * (downsampling // U) ** 2 / stats[U, u][0] for U, u in keys]
    results.append(
        f"{name}: beam means uniform (largest deviation {np.abs(uniform - 1).max():.2e}, "
        f"{uniform.size} values); variance / mean² x{ratio.min():.4f} to x{ratio.max():.4f} "
        f"of the χ² model (degrees of freedom {min(dof):.1f} to {max(dof):.1f} for U = "
        f"{sorted(set(k[0] for k in keys))}); neighbour correlation p "
        f"{measured[1].mean():.4f} (model {expected[1].mean():.4f}, |γ|² {overlap[0, 1]:.4f}), "
        f"q {measured[2].mean():.4f} (model {expected[2].mean():.4f}, |γ|² "
        f"{overlap[1, 0]:.4f})"
    )
    return stats, overlap


def check_noise(out_dir, var, config, results, points):
    model = input_model(config, var)
    seq0 = var["first_fpga_seq_num"]
    t_star = upchan_t_star(config)
    frb1 = read_output(out_dir, "frb1_beams")
    audit(frb1, first_seq=seq0 + t_star)
    check_slots("frb1_beams", frb1, config, None)
    _, factor, index = frb_slots(frb1)
    data = frb1.data[:, : len(factor)]
    slot_keys = list(zip(factor.tolist(), index.tolist()))
    downsampling = value(config, "frb_downsampling_factor")
    stats, overlap = check_noise_intensity(
        "frb1_beams",
        data,
        config,
        model,
        "upchan",
        slot_keys,
        downsampling,
        points,
        results,
    )
    check_noise_frb2(
        out_dir, var, config, data, slot_keys, stats, overlap, points, results
    )
    del data
    if "hfb1_beams" in var["outputs"]:
        hfb1 = read_output(out_dir, "hfb1_beams")
        audit(hfb1, first_seq=seq0 + upchan_t_star(config))
        check_slots("hfb1_beams", hfb1, config, "upchan_hfb")
        _, factor, index = frb_slots(hfb1)
        check_noise_intensity(
            "hfb1_beams",
            hfb1.data[:, : len(factor)],
            config,
            model,
            "upchan_hfb",
            list(zip(factor.tolist(), index.tolist())),
            value(config, "hfb_downsampling_factor"),
            points,
            results,
        )


def check_noise_frb2(
    out_dir, var, config, frb1, slot_keys, stats, overlap, points, results
):
    """FRB2 of noise, for NOISE_BEAMS beams and their +x and +y neighbours: per beam and fine
    channel the mean over the FRB1 mean against Σ W2; per beam and U the variance over the
    squared FRB1 mean, summed over the fine channels, against v1 W2 G W2ᵀ, and per neighbour
    pair and U the correlation against W2_r G W2_sᵀ (normalized), with G = (S |γ|² + K) /
    (S + K) plus the float16 accumulation."""
    seq0 = var["first_fpga_seq_num"]
    frb2 = read_output(out_dir, "frb2_beams")  # [1, R, Fbar, T]
    audit(frb2, first_seq=seq0 + upchan_t_star(config))
    positions = read_output(out_dir, "frb2_beam_positions").data.reshape(
        -1, frb2.data.shape[1], 2
    )[0]
    num_x = value(config, "frb2_num_beams_x")
    num_beams = len(positions)
    beams = np.linspace(0, num_beams - num_x - 2, NOISE_BEAMS).astype(int).tolist()
    beams[0] = num_beams // 2 + num_x // 2
    pairs = [(b, b + 1) for b in beams] + [(b, b + num_x) for b in beams]
    selected = sorted(set(b for pair in pairs for b in pair))
    first = [selected.index(a) for a, b in pairs]
    second = [selected.index(b) for a, b in pairs]
    nus = frb2_frequencies(config)
    num_f = len(nus)
    x2 = frb2.data[0][selected][:, :num_f].astype(np.float64)  # [R, F, T]
    num_t = x2.shape[2]
    segs = segments(num_t)
    downsampling = value(config, "frb_downsampling_factor")
    mean_m = np.zeros((num_f, len(selected)))
    mean_e = np.zeros((num_f, len(selected)))
    mean_s = np.zeros((num_f, len(selected)))
    sums = {}
    for f0 in range(0, num_f, 64):
        weights = frb2_weights(config, positions[selected], nus[f0 : f0 + 64])
        for f in range(f0, min(f0 + 64, num_f)):
            U, u = slot_keys[f]
            s, k, c1 = stats[U, u]
            tds = downsampling // U
            _, bias, rounding = noise_model(stats[U, u], tds, num_t)
            w = weights[f - f0].astype(np.float64)  # [R, Q, P]
            total = w.sum(axis=(1, 2))
            conv = convolve(w, overlap)
            # Σ_kl W2_rk W2_sl Cov(I1_k, I1_l) / E[I1]², for the beams and the pairs
            scale = bias / (2 * tds**2)
            model = [
                scale
                * (
                    s * (w[i] * conv[j]).sum()
                    + k * total[i] * total[j]
                    + rounding * (w[i] * w[j]).sum()
                )
                for i, j in list(zip(range(len(selected)), range(len(selected))))
                + list(zip(first, second))
            ]
            y = x2[:, f] / frb1[:, f].astype(np.float64).mean()  # [R, T]
            mean_m[f], mean_e[f] = segment_stats(
                np.array([y[:, seg].mean(axis=1) for seg in segs])
            )
            mean_s[f] = total
            dev = y - y.mean(axis=1, keepdims=True)
            per = np.array(
                [
                    np.concatenate(
                        [
                            (dev[:, seg] ** 2).mean(axis=1),
                            (dev[first][:, seg] * dev[second][:, seg]).mean(axis=1),
                        ]
                    )
                    for seg in segs
                ]
            )
            # per segment, the measured over the model variance of every beam, and the
            # covariance of every pair over the product of the model standard deviations
            model = np.array(model)
            norm = np.concatenate(
                [model[: len(selected)], np.sqrt(model[first] * model[second])]
            )
            sums.setdefault(U, [[], []])[0].append(per / norm)
            sums[U][1].append(model[len(selected) :] / norm[len(selected) :])
    axes = [("Fbar", np.arange(num_f)), ("beam", np.array(selected))]
    points.append(
        (
            "frb2_beams mean / FRB1 mean",
            mean_m,
            mean_s,
            mean_e,
            np.ones(mean_m.shape, bool),
            axes,
        )
    )
    factors = sorted(sums)
    num_r = len(selected)
    variance, variance_e, corr, corr_e, corr_model = [], [], [], [], []
    for U in factors:
        per = np.concatenate(sums[U][0])  # [slots × segments, beams + pairs]
        m, e = segment_stats(per[:, :num_r])
        variance.append(m)
        variance_e.append(e)
        # The correlation: the mean covariance over the geometric mean of the mean variances
        cov, var_a, var_b = per[:, num_r:], per[:, first], per[:, second]
        m_a, m_b = var_a.mean(axis=0), var_b.mean(axis=0)
        m = cov.mean(axis=0) / np.sqrt(m_a * m_b)
        residual = cov / np.sqrt(m_a * m_b) - m / 2 * (var_a / m_a + var_b / m_b)
        e = residual.std(axis=0) / math.sqrt(len(per))
        corr.append(m)
        corr_e.append(e)
        corr_model.append(np.mean(sums[U][1], axis=0))
    variance = np.array(variance)
    points.append(
        (
            "frb2_beams variance / W2 G W2ᵀ",
            variance,
            np.ones(variance.shape),
            np.array(variance_e),
            np.ones(variance.shape, bool),
            [("U", np.array(factors)), ("beam", np.array(selected))],
        )
    )
    points.append(
        (
            "frb2_beams correlation of neighbours",
            np.array(corr),
            np.array(corr_model),
            np.array(corr_e),
            np.ones((len(factors), len(pairs)), bool),
            [("U", np.array(factors)), ("pair", np.arange(len(pairs)))],
        )
    )
    results.append(
        f"frb2_beams ({num_r} beams, {len(pairs)} neighbour pairs): mean / FRB1 mean "
        f"{mean_m.mean():.5f} (Σ W2 {mean_s.mean():.5f}); variance x{variance.min():.4f} to "
        f"x{variance.max():.4f} of W2 G W2ᵀ per U and beam; neighbour correlation "
        f"{np.mean(corr):.4f} (model {np.mean(corr_model):.4f}), per U "
        + ", ".join(f"{U}: {np.mean(c):.3f}" for U, c in zip(factors, corr))
    )


################################################################################
# `zenith` and `far`


def frb1_source_model(config, model, factor, index, coarse, direction, sims):
    """The FRB1 intensity relative to the mean over beams, 1 + x (B / D - 1) [Fbar, Q, P], for
    the source of `model` from `direction`, and x [Fbar]. B / D is
    the source power in the beam (kit.frb1_field averaged over the source lines of the fine
    channel, source_lines) over the number D of cells with dishes; x the source correlation of
    two inputs after the upchannelizer (check_loading.upchan_source_model) over the per-input
    variance."""
    _, valid = frb1_grid(config)
    num_cells = valid.sum()
    x = np.zeros(len(factor))
    line_weights = {}
    for U in sorted(set(factor.tolist())):
        sel = factor == U
        if U == 1:
            x[sel] = quantized_correlation(model.sigma, model.r_same) / model.variance
            continue
        I = input_factor(config, U)
        chain = f"upchan_U{I}"
        gains = upchan_gains(config, chain)
        counts, hist = sims[chain]
        sigma_z = output_noise(I, gains, model.autocovariance(), np.zeros(1))[0]
        _, model_same, _, _ = upchan_source_model(model, I, gains, hist, sigma_z)
        q = simulated_moments(counts)[0][1]
        # Add powers before forming the source fraction of an output channel.
        signal = model_same.reshape(U, -1)
        noise = 2 * q.reshape(U, -1).sum(axis=1)
        line_weights[U] = signal / signal.sum(axis=1, keepdims=True)
        x[sel] = (signal.sum(axis=1) / noise)[index[sel]]
    beam = np.zeros((len(factor),) + tuple(2 * np.array(valid.shape)))
    if direction == [0.0, 0.0]:
        beam[:] = np.abs(frb1_field(config, [1.0], direction)[0]) ** 2
    else:
        powers = line_power(
            config, {input_factor(config, U) for U in set(factor.tolist())}
        )
        for chan, U in sorted(set(zip(coarse.tolist(), factor.tolist()))):
            power = powers[input_factor(config, U)]
            if U > 1:
                power = np.einsum(
                    "ub,ubjl->ujl",
                    line_weights[U],
                    power.reshape(U, -1, *power.shape[1:]),
                )
            nus = source_lines(config, chan, power)
            field = np.abs(frb1_field(config, nus.ravel(), direction)) ** 2
            sel = (coarse == chan) & (factor == U)
            beam[sel] = np.einsum(
                "ul,lqp->uqp", power.reshape(U, -1)[index[sel]], field
            )
    return 1 + x[:, None, None] * (beam / num_cells - 1), x, beam / num_cells


def check_frb_sensitivity(
    out_dir, var, config, model, direction, sims, points, results
):
    seq0 = var["first_fpga_seq_num"]
    t_star = upchan_t_star(config)
    frb1 = read_output(out_dir, "frb1_beams")
    audit(frb1, first_seq=seq0 + t_star)
    check_slots("frb1_beams", frb1, config, None)
    coarse, factor, index = frb_slots(frb1)
    num_f = len(factor)
    expected, x, beam = frb1_source_model(
        config, model, factor, index, coarse, direction, sims
    )
    segs = segments(frb1.data.shape[0])
    measured = np.zeros(expected.shape)
    error = np.zeros(expected.shape)
    mu1 = np.zeros((num_f, len(segs)))
    # The least-squares factor of the source pattern x (B/D - 1) per U, per segment: the errors
    # of neighbouring beams are correlated
    fits = {U: [np.zeros(len(segs)), 0.0] for U in set(factor.tolist())}
    for f in range(num_f):
        data = frb1.data[:, f].astype(np.float64)
        per = np.array([data[seg].mean(axis=0) for seg in segs])
        mu1[f] = per.mean(axis=(1, 2))
        per /= mu1[f][:, None, None]
        measured[f], error[f] = segment_stats(per)
        # Weights from the model: the variance of an intensity is proportional to its mean
        # squared, and weights from the measured errors would favour low fluctuations
        pattern = x[f] * (beam[f] - 1) / expected[f] ** 2
        fits[factor[f]][0] += ((per - 1) * pattern).sum(axis=(1, 2))
        fits[factor[f]][1] += (x[f] * (beam[f] - 1) * pattern).sum()
    points.append(
        (
            "frb1_beams intensity / mean over beams",
            measured,
            expected,
            error,
            np.ones(expected.shape, bool),
            [
                ("Fbar", np.arange(num_f)),
                ("q", np.arange(expected.shape[1])),
                ("p", np.arange(expected.shape[2])),
            ],
        )
    )
    # The source correlation x per U against the T12 chain
    lines = []
    for U in sorted(fits):
        sel = factor == U
        fitted, fitted_e = segment_stats(fits[U][0] / fits[U][1])
        points.append(
            scalar(
                f"frb1_beams source correlation U={U} / T12 chain",
                fitted,
                fitted_e,
            )
        )
        x_hat = fitted * x[sel].mean()
        peak = beam[sel].max(axis=(1, 2)).mean()
        lines.append(
            f"U={U} x{fitted:.4f} ± {fitted_e:.4f} of the T12 chain (x = {x_hat:.5f}, "
            f"η {x_hat / model.r_same:.4f}; strongest beam B/D {peak:.2f}, S/N "
            f"{x_hat * peak / (1 - x_hat):.4f})"
        )
    results.append(
        f"frb1_beams: intensity / mean over beams against 1 + x (B/D - 1), {measured.size} "
        "values; source correlation per U: " + "; ".join(lines)
    )
    return frb1, expected, mu1, segs


def check_frb2_sensitivity(
    out_dir, var, config, direction, frb1_model, mu1, segs, points, results
):
    """FRB2 against W2 (kit.frb2_weights at the sky frequencies) applied to the FRB1 model, for
    the beam on the source, its neighbours and the beams midway between them, and the steered
    beam (kit.frb2_response)."""
    seq0 = var["first_fpga_seq_num"]
    frb2 = read_output(out_dir, "frb2_beams")
    audit(frb2, first_seq=seq0 + upchan_t_star(config))
    positions = read_output(out_dir, "frb2_beam_positions").data.reshape(
        -1, frb2.data.shape[1], 2
    )[0]
    expected_positions, b0, nbrs, mid = configured_frb2(var)
    require(
        np.allclose(positions, expected_positions, atol=1e-6),
        "frb2_beam_positions: not the configured layout",
    )
    selected = [b0] + nbrs + mid
    nus = frb2_frequencies(config)
    num_f = len(nus)
    x2 = frb2.data[0][selected][:, :num_f].astype(np.float64)  # [R, F, T]
    measured = np.zeros((num_f, len(selected)))
    error = np.zeros((num_f, len(selected)))
    for f in range(num_f):
        per = np.array([x2[:, f, seg].mean(axis=1) for seg in segs]) / mu1[f][:, None]
        measured[f], error[f] = segment_stats(per)
    expected = np.zeros_like(measured)
    for f0 in range(0, num_f, 64):
        fs = slice(f0, f0 + 64)
        w2 = frb2_weights(config, positions[selected], nus[fs]).astype(np.float64)
        expected[fs] = np.einsum("frqp,fqp->fr", w2, frb1_model[fs])
    groups = [
        ("on the source", [0]),
        ("neighbours", list(range(1, 1 + len(nbrs)))),
        ("midway", list(range(1 + len(nbrs), len(selected)))),
    ]
    summary = [
        f"{name} {measured[:, cols].mean():.5f} (model {expected[:, cols].mean():.5f})"
        for name, cols in groups
        if cols
    ]
    results.append("frb2_beams / FRB1 mean: " + ", ".join(summary))
    points.append(
        (
            "frb2_beams intensity / FRB1 mean",
            measured,
            expected,
            error,
            np.ones(measured.shape, bool),
            [("Fbar", np.arange(num_f)), ("beam", np.array(selected))],
        )
    )
    results[-1] += f"; χ²/n {np.mean(((measured - expected) / error)**2):.3f}"


def bb_lines(config, direction):
    """The BB source lines (check_loading.bb_model): weights [F, L] and phases [F, L, D]."""
    channels = value(config, "frequency_channels")
    pos, exists = dish_positions(config)
    delay = geometric_delay(config, direction_vector(direction), pos)
    weights, phases = [], []
    power = line_power(config, [1])[1]
    for chan in channels:
        nus = source_lines(config, chan, power)
        weights.append(power[0].ravel())
        phases.append(np.exp(-2j * np.pi * np.outer(nus.ravel(), delay)) * exists)
    return np.array(weights), np.array(phases)


def check_bb_sensitivity(out_dir, var, config, model, direction, points, results):
    """BB per beam: rms² per polarization and the polarization product (the source power)
    against check_loading.bb_model with the source lines (Gaussian beams; the exact lattice for
    beams with equal phases), and the source power over the noise power in the beam on the
    source."""
    seq0 = var["first_fpga_seq_num"]
    channels = np.array(value(config, "frequency_channels"))
    num_dishes = value(config, "num_dishes")
    bb = read_output(out_dir, "bb_beams")  # [Thi, B, F, P, T]
    audit(bb, first_seq=seq0, frequency_channels=channels)
    a, scale, limit = bb_parameters(out_dir, config, bb)
    keep = np.arange(len(channels))
    b0, nbrs, mid = var["beam_roles"]["bb"]
    num_beams = bb.data.shape[1]
    lines = bb_lines(config, direction)
    (m_mean, m_square, m_clip), cov, sigma, bias, fraction = bb_model(
        model, a, scale, keep, limit, lines
    )
    narrow = bb_model(model, a, scale, keep, limit)[1]
    m_products = np.zeros(cov.shape, complex)
    for f in range(cov.shape[0]):
        for b in range(num_beams):
            if limit == 127:
                m_products[f, b] = cov[f, b]
                continue
            s0, s1 = sigma[f, 0, b], sigma[f, 1, b]
            mu0, mu1 = bias[f, 0, b], bias[f, 1, b]
            re = 2 * rounded_product(s0, s1, cov[f, b].real / 2, mu0, mu1)
            im = rounded_product(
                s0, s1, cov[f, b].imag / 2, mu0, mu1
            ) - rounded_product(s0, s1, -cov[f, b].imag / 2, mu0, mu1)
            m_products[f, b] = re + 1j * im
    exact = []
    cache = {}
    for b in range(num_beams):
        same = np.all(a[:, :, b] == a[:, :, b, :1], axis=-1) & (a[:, :, b, 0].imag == 0)
        if not same.all():
            continue
        exact.append(b)
        for f in range(a.shape[0]):
            m = []
            for pol in range(2):
                key = (int(a[f, pol, b, 0].real), int(scale[f, pol, b]))
                if key not in cache:
                    cache[key] = bb_equal_phase(model, *key, num_dishes, limit)
                (
                    (m_mean[f, pol, b], m_square[f, pol, b], m_clip[f, pol, b]),
                    mk,
                    wk,
                ) = cache[key]
                m.append(mk)
            m_products[f, b] = 2 * (wk * m[0] * m[1]).sum()
    data = np.moveaxis(bb.data, 4, 1)  # [Thi, T, B, F, P]
    data = data.reshape(-1, *data.shape[2:])
    squares = np.zeros((NUM_SEGMENTS, num_beams, 2))
    products = np.zeros((NUM_SEGMENTS, num_beams), complex)
    for s, rows in enumerate(segments(data.shape[0])):
        j = decode_bb(data[rows])  # [t, B, F, P]
        squares[s] = (np.abs(j) ** 2).mean(axis=(0, 2)) / 2
        products[s] = (j[..., 0] * j[..., 1].conj()).mean(axis=(0, 2))
    square, square_e = segment_stats(squares)
    product, _ = segment_stats(products)
    product_e = np.hypot(
        segment_stats(products.real)[1], segment_stats(products.imag)[1]
    ) / math.sqrt(2)
    axes = [("beam", np.arange(num_beams)), ("pol", np.arange(2))]
    points.append(
        (
            "bb_beams rms²",
            square,
            m_square.mean(axis=0).T,
            square_e,
            np.ones((num_beams, 2), bool),
            axes,
        )
    )
    points.append(
        (
            "bb_beams polarization product",
            product,
            m_products.mean(axis=0),
            product_e,
            np.ones(num_beams, bool),
            [("beam", np.arange(num_beams))],
        )
    )

    def snr(p, sq):
        return p.real / (2 * sq.mean() - p.real)

    ratio = product[b0].real / m_products[:, b0].mean().real
    smear = (cov[:, b0].real / narrow[:, b0].real).mean()
    measured_snr = snr(product[b0], square[b0])
    model_snr = snr(m_products[:, b0].mean(), m_square[:, :, b0].mean(axis=0))
    mid_line = ""
    if mid:
        mid_line = (
            f"; midway beams product / on-source {np.mean(product[mid].real) / product[b0].real:.4f} "
            f"(model {np.mean(m_products[:, mid].mean(axis=0).real) / m_products[:, b0].mean().real:.4f})"
        )
    results.append(
        f"bb_beams: on-source beam {b0}: source / noise power {measured_snr:.4f} (model "
        f"{model_snr:.4f}; D·snr {num_dishes * model.r_same / (1 - model.r_same):.4f}, "
        f"η {measured_snr / (num_dishes * model.r_same / (1 - model.r_same)):.4f}), product "
        f"x{ratio:.4f} ± {product_e[b0] / abs(product[b0].real):.4f} of the model; bandwidth "
        f"smearing of the source power before rounding x{smear:.5f}"
        + mid_line
        + (f"; exact lattice model for beams {exact}" if exact else "")
    )


def check_sensitivity(out_dir, var, config, results, points):
    direction = var["noise_sources"][0]["direction"]
    model = input_model(config, var, direction)
    if "bb_beams" in var["outputs"]:
        check_bb_sensitivity(out_dir, var, config, model, direction, points, results)
    upchans = [
        (f"upchan_U{U}", U, upchan_gains(config, f"upchan_U{U}"))
        for U in config["upchan_factors"]
    ]
    sims = simulate(model.sigma, model.rho, upchans, seed=13)
    frb1, frb1_model, mu1, segs = check_frb_sensitivity(
        out_dir, var, config, model, direction, sims, points, results
    )
    del frb1, sims
    check_frb2_sensitivity(
        out_dir, var, config, direction, frb1_model, mu1, segs, points, results
    )


################################################################################
# `shape` and `shape_hfb`


def pooled_errors(samples, tone):
    """The errors of the means of `samples` [S, beams] from a model of their variance, noise²
    plus the product of tone and noise, a + b × tone power (`tone` [beams]), fitted over the
    beams. Unlike the error of each beam, this does not correlate with the measured mean, so
    it gives unbiased fit weights."""
    design = np.stack([np.ones(len(tone)), np.abs(tone)], axis=1)
    variance = samples.var(axis=0, ddof=1)
    coef = np.linalg.lstsq(design, variance, rcond=None)[0].clip(0)
    return np.sqrt((design @ coef).clip(variance.mean() * 1e-3) / len(samples))


def tone_power(config, schedule, slots, fields):
    """Beam power for simultaneous tones. In a coarse channel the tones advance by
    the same phase each PFB step, so their voltages add coherently in each bin.
    Normalize by the response to the tone in the output channel itself."""
    labels = fine_channels(config, schedule)
    power = np.full(fields.shape, np.nan)
    responses = {}
    for i, slot in enumerate(slots):
        _, U, u = labels[slot]
        if u:
            continue
        if U == 1:
            power[i] = np.abs(fields[i]) ** 2
            continue
        # shape_hfb populates the lower half of each coarse channel.
        count = U // 2 if schedule else U
        if U not in responses:
            I = U if schedule else input_factor(config, U)
            B = I // U
            delta = centres(U)[:count]
            start = upchan_t_star(config) - (NUM_TAPS - 1) * I // 2
            r = upchan_response(I, np.arange(count * B)[:, None], delta)
            r *= np.exp(2j * np.pi * start * delta)
            if B > 1:
                r *= upchan_gains(config, f"upchan_U{I}")[: count * B, None]
            r = r.reshape(count, B, count)
            own = r[np.arange(count), :, np.arange(count)]
            responses[U] = r / np.linalg.norm(own, axis=1)[:, None, None]
        section = slice(i, i + count)
        mixed = responses[U] @ fields[section].reshape(count, -1)
        power[section] = (np.abs(mixed) ** 2).sum(axis=1).reshape(fields[section].shape)
    return power


def fit_tones(name, data, config, schedule, slots, tone_dirs, nus, points, results):
    """Fit A and N in A |F|² + N per fine channel of FRB1 or HFB1."""
    segs = segments(data.shape[0])
    field = tone_power(
        config, schedule, slots, frb1_field(config, nus[slots], tone_dirs)
    )
    amp = np.zeros(len(slots))
    floor = np.zeros(len(slots))
    measured = np.zeros(field.shape)
    error = np.zeros(field.shape)
    expected = np.zeros(field.shape)
    for i, f in enumerate(slots):
        x = data[:, f].astype(np.float64)
        # HFB1 has 160 samples. Use them directly so all get equal weight.
        per = x if schedule else np.array([x[seg].mean(axis=0) for seg in segs])
        measured[i] = per.mean(axis=0)
        tone = field[i].ravel()
        error[i] = pooled_errors(per.reshape(len(per), -1), tone).reshape(
            field.shape[1:]
        )
        w = error[i].ravel() ** -2
        design = np.stack([tone, np.ones_like(tone)], axis=1)
        normal = design.T @ (design * w[:, None])
        amp[i], floor[i] = np.linalg.solve(normal, design.T @ (w * measured[i].ravel()))
        expected[i] = amp[i] * field[i] + floor[i]
    points.append(
        (
            f"{name} A |F|² + N",
            measured,
            expected,
            error,
            np.ones(measured.shape, bool),
            [
                ("slot", np.array(slots)),
                ("q", np.arange(field.shape[1])),
                ("p", np.arange(field.shape[2])),
            ],
        )
    )
    require(
        (amp > 0).all() and (floor > 0).all(), f"{name}: missing tone or noise floor"
    )
    peak = (amp[:, None, None] * field).max(axis=(1, 2)) / floor
    chi2 = np.mean(((measured - expected) / error) ** 2)
    results.append(
        f"{name}: {len(slots)} tones, A |F|² + N per fine channel, {measured.size} values, χ²/n "
        f"{chi2:.3f}; peak tone power over the noise {peak.min():.2f} to {peak.max():.2f}"
    )
    return amp, floor, field


def check_beams_shape(
    name,
    per,
    errors,
    config,
    schedule,
    positions,
    beams,
    b0,
    nbrs,
    slots,
    kinds,
    tone_dirs,
    amp,
    floor,
    field,
    points,
    results,
):
    """FRB2 or HFB2, the means of time segments `per` [S, slot, beam] with the errors of their
    mean [slot, beam], against A (W2 |F|²) + N Σ W2 with W2 at the sky frequencies; the peak shift per fine channel,
    with its error from the segments; the deviation between FRB1 grid points; the response
    midway to the neighbours."""
    means = per.mean(axis=0)
    nus = frb2_frequencies(config, schedule)[slots]
    expected = np.zeros_like(means)
    for f0 in range(0, len(slots), 64):
        fs = slice(f0, f0 + 64)
        w2 = frb2_weights(config, positions[beams], nus[fs]).astype(np.float64)
        expected[fs] = amp[fs, None] * np.einsum("frqp,fqp->fr", w2, field[fs]) + floor[
            fs, None
        ] * w2.sum(axis=(2, 3))
    axes = [("slot", np.array(slots)), ("beam", np.array(beams))]
    chi2 = np.mean(((means - expected) / errors) ** 2)
    # Compare with an isolated tone and use its slope to estimate the peak shift.
    steered = frb2_response(config, positions[beams], nus, tone_dirs, nus)  # [slot, R]
    num_cells = int(frb1_grid(config)[1].sum())
    interp = np.abs(expected - amp[:, None] * steered - floor[:, None]).max(axis=1) / (
        amp * num_cells**2
    )
    # The beams moved by Δ: the W2 model plus the change of the steered beam; Gauss-Newton from
    # Δ = 0 (all fine channels at once), then one more step per fine channel
    step = 1e-3 * np.abs(frb1_spacing(config, nus.mean())).max()

    def moved(delta, index):
        """The model [slot, R] and its derivatives [2, slot, R] for the beams moved by
        `delta`, for the fine channels `index`."""
        args = (nus[index], tone_dirs[index], nus[index])
        response = [frb2_response(config, positions[beams] + delta, *args)]
        for d in np.eye(2) * step:
            response += [
                frb2_response(config, positions[beams] + delta + sign * d, *args)
                for sign in (1, -1)
            ]
        a = amp[index, None]
        model = expected[index] + a * (response[0] - steered[index])
        return (
            model,
            a * (np.array(response[1::2]) - np.array(response[2::2])) / (2 * step),
        )

    shift = np.zeros((len(slots), 2))
    shift_e = np.zeros((len(slots), 2))
    model, slope = moved(np.zeros(2), slice(None))
    for i in range(len(slots)):
        jac = slope[:, i].T / errors[i][:, None]
        shift[i] = np.linalg.solve(
            jac.T @ jac, jac.T @ ((means[i] - model[i]) / errors[i])
        )
    for i in range(len(slots)):
        model_i, slope_i = moved(shift[i], [i])
        jac = slope_i[:, 0].T / errors[i][:, None]
        fit = np.linalg.solve(jac.T @ jac, jac.T) / errors[i]  # [2, R]
        # Neighbouring beams share FRB1 noise, so the error comes from the segments
        step_i, shift_e[i] = segment_stats((per[:, i] - model_i[0]) @ fit.T)
        shift[i] += step_i
    mean_shift = (shift / shift_e**2).sum(axis=0) / (1 / shift_e**2).sum(axis=0)
    mean_shift_e = 1 / np.sqrt((1 / shift_e**2).sum(axis=0))
    z0 = np.sum((shift / shift_e) ** 2) / shift.size
    # Tones at least a quarter of a beam spacing from every FRB1 beam along M or N
    frac = np.array(
        [d @ np.linalg.inv(frb1_spacing(config, nu)) for d, nu in zip(tone_dirs, nus)]
    )
    between = np.nonzero(np.abs(frac - np.rint(frac)).max(axis=1) >= 0.25)[0]
    midway = [i for i, k in enumerate(kinds) if not isinstance(k, tuple)]
    b0_col = beams.index(b0)
    coverage = (means[midway, b0_col] - floor[midway]) / (amp[midway] * num_cells**2)
    coverage_model = (expected[midway, b0_col] - floor[midway]) / (
        amp[midway] * num_cells**2
    )
    dev_between = np.abs((means - expected) / errors)[between].max()
    spacing = np.abs(frb1_spacing(config, nus.mean())).max()
    results.append(
        f"{name} ({len(beams)} beams nearest beam {b0}): χ²/n {chi2:.3f} with the sky frequencies"
        f"; W2 |F|² differs from an isolated tone by up to {interp.max():.1e} of the peak; peak shift "
        f"(fit of the steered beam) {mean_shift.round(7).tolist()} ± "
        f"{mean_shift_e.round(7).tolist()} mean Δn "
        f"(FRB1 spacing {spacing:.2e}), χ²/n {z0:.3f} against 0; between FRB1 grid points "
        f"{len(between)} tones within {dev_between:.2f}σ; midway to the neighbours {len(midway)} "
        f"tones: response {coverage.mean():.4f} (model {coverage_model.mean():.4f}, "
        f"{coverage_model.min():.4f} to {coverage_model.max():.4f}) of the peak"
    )
    points.append(
        (
            f"{name} A W2 |F|² + N",
            means,
            expected,
            errors,
            np.ones(means.shape, bool),
            axes,
        )
    )


def nearest(positions, b0, num):
    return np.argsort(np.hypot(*(positions - positions[b0]).T), kind="stable")[
        :num
    ].tolist()


def check_shape(out_dir, var, config, results, points):
    seq0 = var["first_fpga_seq_num"]
    t_star = upchan_t_star(config)
    positions, b0, nbrs, _ = configured_frb2(var)
    _, slots, kinds = shape_tones(config, positions[b0], positions[nbrs])
    tone_dirs = np.array([s["direction"] for s in var["sources"]])
    nus = frb2_frequencies(config)
    frb1 = read_output(out_dir, "frb1_beams")
    audit(frb1, first_seq=seq0 + t_star)
    check_slots("frb1_beams", frb1, config, None)
    amp, floor, field = fit_tones(
        "frb1_beams", frb1.data, config, None, slots, tone_dirs, nus, points, results
    )
    del frb1
    frb2 = read_output(out_dir, "frb2_beams")
    audit(frb2, first_seq=seq0 + t_star)
    written = read_output(out_dir, "frb2_beam_positions").data.reshape(
        -1, frb2.data.shape[1], 2
    )[0]
    require(
        np.allclose(written, positions, atol=1e-6),
        "frb2_beam_positions: not the configured layout",
    )
    beams = nearest(positions, b0, SHAPE_BEAMS)
    x2 = frb2.data[0][beams][:, slots].astype(np.float64)  # [R, slot, T]
    segs = segments(x2.shape[2])
    per = np.array([x2[:, :, seg].mean(axis=2) for seg in segs])  # [S, R, slot]
    # The noise of a beam depends on where it interpolates the FRB1 grid (W2 G W2ᵀ), so each
    # beam gets its own error
    means, errors = segment_stats(per)
    check_beams_shape(
        "frb2_beams",
        per.transpose(0, 2, 1),
        errors.T,
        config,
        None,
        positions,
        beams,
        b0,
        nbrs,
        slots,
        kinds,
        tone_dirs,
        amp,
        floor,
        field,
        points,
        results,
    )


def check_shape_hfb(out_dir, var, config, results, points):
    seq0 = var["first_fpga_seq_num"]
    t_star = upchan_t_star(config)
    positions, b0, nbrs = hfb2_layout(config)
    _, slots, kinds = shape_tones(
        config, positions[b0], positions[nbrs], "upchan_hfb", hfb=True
    )
    tone_dirs = np.array([s["direction"] for s in var["sources"]])
    nus = frb2_frequencies(config, "upchan_hfb")
    hfb1 = read_output(out_dir, "hfb1_beams")
    audit(hfb1, first_seq=seq0 + t_star)
    check_slots("hfb1_beams", hfb1, config, "upchan_hfb")
    hfb1_data = hfb1.data
    amp, floor, field = fit_tones(
        "hfb1_beams",
        hfb1_data,
        config,
        "upchan_hfb",
        slots,
        tone_dirs,
        nus,
        points,
        results,
    )
    del hfb1
    hfb2 = read_output(out_dir, "hfb2_beams")  # [samples, R, Fbar, 1]
    audit(hfb2, first_seq=seq0 + t_star)
    written = read_output(out_dir, "hfb2_beam_positions").data.reshape(
        -1, hfb2.data.shape[1], 2
    )[0]
    require(
        np.allclose(written, positions, atol=1e-6),
        "hfb2_beam_positions: not the production grid",
    )
    beams = nearest(positions, b0, SHAPE_BEAMS)
    # HFB2 is W2 applied to the average of hfb_second_downsampling_factor HFB1 samples. Its
    # few samples give poor errors, so the error of the mean of each beam is that of W2 (at the
    # sky frequencies) applied to the HFB1 samples
    x2 = hfb2.data[:, beams][:, :, slots, 0].astype(np.float64)  # [S, R, slot]
    errors = np.zeros(x2.shape[1:])
    for f0 in range(0, len(slots), 64):
        w2 = frb2_weights(config, positions[beams], nus[slots[f0 : f0 + 64]])
        for i in range(f0, min(f0 + 64, len(slots))):
            y = hfb1_data[:, slots[i]].astype(np.float64).reshape(len(hfb1_data), -1)
            y = y @ w2[i - f0].astype(np.float64).reshape(len(beams), -1).T  # [T, R]
            errors[:, i] = segment_stats(y)[1]
    check_beams_shape(
        "hfb2_beams",
        x2.transpose(0, 2, 1),
        errors.T,
        config,
        "upchan_hfb",
        positions,
        beams,
        b0,
        nbrs,
        slots,
        kinds,
        tone_dirs,
        amp,
        floor,
        field,
        points,
        results,
    )


def check(out_dir, var, config):
    results, points = [], []
    try:
        if "noise_sources" in var:
            check_sensitivity(out_dir, var, config, results, points)
        elif "hfb2_beams" in var["outputs"]:
            check_shape_hfb(out_dir, var, config, results, points)
        elif "sources" in var:
            check_shape(out_dir, var, config, results, points)
        else:
            check_noise(out_dir, var, config, results, points)
        return results + pass_rule(points)
    except CheckFailed as error:
        raise CheckFailed("\n    ".join(results + [str(error)]))
