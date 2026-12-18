"""T23 sky structure and foregrounds in N2: the visibilities of an extended source, a polarized
point, sixteen drifting line sources with fringe stopping, and weak H I lines against a bright
continuum must equal their models.

Input: the coarse channels 3058, 3068, 3070, 3071, 3072 and 3084 on the pathfinder and CHORD,
505–520 on CHIME (3072 and 512 at 600 MHz), in the slots of the nearest configured channels;
the other slots hold receiver noise only. Noise sources (lib/testing/testSkySignal.hpp) with the
F-engine channel shape, receiver noise for `NOISE` LSB per component in total, RFI excision off,
and N2 bins of `SUBINTEGRATIONS` correlation frames, `NUM_BINS` of them complete. Polarization 0
lies along the grid x axis (east), 1 along y (north); the position angle runs from north
through east, and 2 Im(X conj(Y)) / I is positive for right-handed (IEEE) circular
polarization.

Variants:
- `gaussian`: an unpolarized elliptical Gaussian (`GAUSSIAN`) in the 600 MHz channel only, fixed
  in grid coordinates, fringe stopping off, made of the Gauss–Hermite nodes on its principal
  axes. The orders are the lowest whose sum misses the analytic visibility
  S exp(-2π² qᵀΣq) exp(2πi z q·μ) by less than `QUADRATURE_TOL` S on every baseline checked.
  The nodes emit in the dishes checked (`analysis_dishes`) only.
- `polarized`: a point with T17's ellipse (`POLARIZED`), fringe stopping off.
- `multiple`: `NUM_POINTS` points within 2° of zenith at transit, fixed in CIRS (`track`), with
  Gaussian lines of σ = 0.5 MHz between 597 and 603 MHz in four groups of nearby points with
  similar lines; fringe stopping on. Runs centred `TRANSIT_OFFSET` before and after transit,
  each with seeds 1 and 2.
- `foreground`: the points of `multiple` with power-law continua (total snr `FOREGROUND_SNR`),
  run with and without their lines (peaks `CONTRAST` of the continuum) for `PAIRS` seeds; the
  continuum and the receiver noise are the same within a pair.

Model. The covariance C of the inputs (kit.sky_visibility, the spectrum and the channel shape
summed over `MODEL_BINS` bins), at the start and end of each bin and linear in between; per
correlation frame its int4 rounding Q (kit.quantized_correlation on the real and imaginary
parts, per input standard deviation from C), with fringe stopping rotated by P_a P_b*
(check_fringestop.phase_centre_drift) and averaged over the bin, plus the truncation of the
rotated sums towards zero (−½ Σ_j erf(m_j / √(2 j σ_p²)) per component, check_fringestop).

Checks. The written bins, channels and products exactly. Per channel the mean residual
data − model of the same-polarization and the cross-polarization products in quartiles of
baseline length (and for `multiple` on the baselines on which two bright points nearly cancel
or add) and of the autocorrelations. Their errors follow from the rounded covariance of the
inputs (Isserlis), which includes the fluctuations of the sky that all products share; the
check reports the ratio of the scatter over bins to them. Thresholds from kit.sigma_threshold,
for the fits widened for the degrees of freedom of their scatter over bins or pairs.
`gaussian` fits flux, centre, size and orientation to the rounding-corrected visibilities;
`polarized` recovers 2 Im(X conj(Y)) / I and U / I from the same-dish products; `multiple`
compares cross products of visibilities of two frequencies from the two seeds; `foreground`
fits the line scale a in Q(C + a H) − Q(C) to the pair differences (a = 1) and to the continuum
runs alone (a = 0). Deliberate errors that must fail: a conjugated cross product (all), two
adjacent frequency planes swapped and a 1 % gain step above 600 MHz (`multiple`), the lines
left out of the prediction (`foreground`).

See docs/integration-tests/T23-sky-structure.md.
"""

import math

import numpy as np
from numpy.polynomial.hermite_e import hermegauss

from check_boundaries import band_ranges
from check_fringestop import array_site, phase_centre_drift
from check_inputs import rounding_variance
from kit import (
    C0,
    cirs_position,
    dish_positions,
    fengine_autocorrelation,
    fengine_shape,
    grid_track,
    large_seq,
    line_responses,
    n2_inputs,
    output_alignment,
    quantized_correlation,
    read_n2,
    require,
    rounding_probabilities,
    sigma_threshold,
    sky_frequency,
    sky_visibility,
    value,
    wola_frequencies,
    zone_sign,
)

VARIANTS = ["gaussian", "polarized", "multiple", "foreground"]
CHANNELS = [3058, 3068, 3070, 3071, 3072, 3084]
CHIME_CHANNELS = list(range(505, 521))
NOISE = 2.8  # LSB per component, receiver noise plus sky
FENGINE_NUM_TAPS = 4
SUBINTEGRATIONS = 8  # correlation frames per N2 bin
NUM_BINS = 8  # complete bins used
MODEL_BINS = 256  # frequency bins per line of the model
TERMS = 41  # Mehler's expansion

GAUSSIAN = {
    "snr": 0.5,
    "centre": [0.004, -0.003],
    "fwhm_deg": [0.6, 0.3],
    "angle_deg": 30.0,  # of the major axis from the x axis
}
QUADRATURE_TOL = 1e-4  # of S

# T17's ellipse: 80 % linear at position angle 20°, 2 Im(X conj(Y)) / I = +0.6
POLARIZED = {"snr": 0.5, "direction": [0.02, 0.01], "linear": 0.8, "circular": 0.6}
POLARIZED["angle_deg"] = 20.0

NUM_POINTS = 16
POINT_RADIUS_DEG = 2.0
LINE_SIGMA = 0.5e6  # Hz
LINE_SNR = 0.03  # the peak of the faintest line; the others up to 4 times it
TRANSIT_OFFSET = 60.0  # s
SEEDS = [1, 2]

FOREGROUND_SNR = 0.3  # the total continuum at 600 MHz
FOREGROUND_INDEX = -2.7
CONTRAST = 0.05
PAIRS = 8

ERROR_GAIN = 0.01


def compared_runs(variant):
    if variant == "multiple":
        return [
            f"multiple_{side}_{seed}" for seed in SEEDS for side in ["before", "after"]
        ]
    if variant == "foreground":
        return [
            f"foreground_{kind}_{seed}"
            for seed in range(1, PAIRS + 1)
            for kind in ["continuum", "lines"]
        ]
    return None


################################################################################
# Layout


def is_chime(config):
    return config["telescope"]["name"] == "CHIMETelescope"


def test_channels(config):
    return CHIME_CHANNELS if is_chime(config) else CHANNELS


def centre_channel(config):
    return 512 if is_chime(config) else 3072


def placed_channels(config, wanted=None):
    """The configured channels with each test channel (or each of `wanted`) in the slot of the
    nearest configured one of its band, so that every band keeps its number of slots."""
    channels = list(value(config, "frequency_channels"))
    wanted = test_channels(config) if wanted is None else wanted
    for c in wanted:
        if c in channels:
            continue
        ((lo, hi),) = [r for r in band_ranges(config) if r[0] <= c < r[1]]
        free = [x for x in channels if x not in wanted and lo <= x < hi]
        require(free, f"no slot of the band [{lo}, {hi}) is free for channel {c}")
        channels.remove(min(free, key=lambda x: abs(x - c)))
        channels.append(c)
    return sorted(channels)


def analysis_dishes(config):
    """The dishes whose products are checked: about 60 dishes with baselines up to 75 m (grid
    x < 7 and y < 8, or every 8th CHIME feed below 120 on all cylinders)."""
    _, exists = dish_positions(config)
    dishes = []
    for dish in config["telescope"]["dish_inputs"]:
        d, x, y = dish["dish_idx"], dish["grid_x_idx"], dish["grid_y_idx"]
        keep = y % 8 == 0 and y < 120 if is_chime(config) else x < 7 and y < 8
        if exists[d] and keep:
            dishes.append(d)
    return sorted(dishes)


def baselines(config, dishes):
    """The baseline vectors r_a - r_b [D', D', 3] of `dishes` (m)."""
    pos, _ = dish_positions(config)
    pos = pos[dishes]
    return pos[:, None, :] - pos[None, :, :]


def channel_edges(config, channel):
    """The sky frequencies (Hz) of the outer edges of the lines that channel `channel` holds."""
    return np.abs(sky_frequency(config, [channel - 2.5, channel + 2.5]))


################################################################################
# Sources


def gaussian_axes():
    """The standard deviations [2] and the unit vectors [2, 2] of the principal axes."""
    sigma = np.radians(GAUSSIAN["fwhm_deg"]) / (2 * math.sqrt(2 * math.log(2)))
    a = math.radians(GAUSSIAN["angle_deg"])
    return sigma, np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])


def gaussian_visibility(q, snr, centre, sigma, angle, z):
    """S exp(-2π² qᵀΣq) exp(2πi z q·μ) for baselines q [..., 2] in wavelengths."""
    axes = np.array(
        [[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]]
    )
    qa = q @ axes.T  # along the principal axes
    width = (qa[..., 0] * sigma[0]) ** 2 + (qa[..., 1] * sigma[1]) ** 2
    return snr * np.exp(
        -2 * math.pi**2 * width + 2j * math.pi * z * (q @ np.asarray(centre))
    )


def quadrature_orders(config, dishes):
    """The lowest Gauss–Hermite orders along the two axes whose product rule misses the
    analytic visibility by less than QUADRATURE_TOL / 2 of S on every baseline of `dishes` at
    the outer edges of the lines in the 600 MHz channel."""
    sigma, axes = gaussian_axes()
    r = baselines(config, dishes)[..., :2].reshape(-1, 2)
    nu = channel_edges(config, centre_channel(config)).max()
    orders = []
    for k in range(2):
        q = np.unique(np.round(np.abs(r @ axes[k]) * nu / C0, 6))
        for n in range(1, 101):
            x, w = hermegauss(n)
            w = w / w.sum()
            rule = np.exp(2j * math.pi * np.outer(q, sigma[k] * x)) @ w
            exact = np.exp(-2 * math.pi**2 * (sigma[k] * q) ** 2)
            if np.abs(rule - exact).max() < QUADRATURE_TOL / 2:
                orders.append(n)
                break
        else:
            require(
                False, "T23: no Gauss–Hermite order up to 100 reaches QUADRATURE_TOL"
            )
    return orders


def gaussian_sources(config):
    """The Gauss–Hermite nodes of the Gaussian as unpolarized noise sources in the 600 MHz
    channel, active in `analysis_dishes`."""
    dishes = analysis_dishes(config)
    sigma, axes = gaussian_axes()
    orders = quadrature_orders(config, dishes)
    rules = [hermegauss(n) for n in orders]
    active = [[d, p] for p in range(2) for d in dishes]
    sources = []
    for x0, w0 in zip(*rules[0]):
        for x1, w1 in zip(*rules[1]):
            n = (
                np.asarray(GAUSSIAN["centre"])
                + sigma[0] * x0 * axes[0]
                + sigma[1] * x1 * axes[1]
            )
            sources.append(
                {
                    "snr": GAUSSIAN["snr"] * w0 * w1 / (2 * math.pi),
                    "direction": [float(n[0]), float(n[1])],
                    "unpolarized": True,
                    "channels": [centre_channel(config)],
                    "active_inputs": active,
                }
            )
    return sources


def polarization_weights():
    """pol [w_0, w_1] and pol_phase of `POLARIZED` with w_0² + w_1² = 2: X = east, Y = north,
    Q = |Y|² − |X|² = L cos 2χ, U = 2 Re(X Y*) = L sin 2χ, 2 Im(X Y*) = V on the sky."""
    chi = math.radians(POLARIZED["angle_deg"])
    lin, circ = POLARIZED["linear"], POLARIZED["circular"]
    q = lin * math.cos(2 * chi)
    w0, w1 = math.sqrt(1 - q), math.sqrt(1 + q)  # w_0² + w_1² = 2
    phase = math.atan2(-circ, lin * math.sin(2 * chi))  # X Y* = w0 w1 exp(-i phase)
    return [w0, w1], phase


def polarized_sources(config):
    pol, phase = polarization_weights()
    return [
        {
            "snr": POLARIZED["snr"],
            "direction": POLARIZED["direction"],
            "pol": pol,
            "pol_phase": phase,
            "channels": [centre_channel(config)],
        }
    ]


def point_layout():
    """The grid directions at transit [N, 2] and line centres [N] (Hz) of the points: four
    groups of four points within 1° with similar lines, the groups 1.2° from zenith."""
    rng = np.random.default_rng(23)
    directions, centres = [], []
    for g in range(4):
        a = math.pi / 4 + g * math.pi / 2
        group = math.sin(math.radians(1.2)) * np.array([math.cos(a), math.sin(a)])
        for k in range(4):
            offset = math.sin(math.radians(1.0)) * (rng.random(2) - 0.5)
            directions.append(group + offset)
            centres.append(597.75e6 + 1.5e6 * g + 0.15e6 * k)
    directions = np.array(directions)
    require(
        np.hypot(*directions.T).max() < math.sin(math.radians(POINT_RADIUS_DEG)),
        "T23: a point is more than POINT_RADIUS_DEG from zenith",
    )
    return directions, np.array(centres)


def transit_seq(config):
    """The FPGA sample of transit, an alignment step past large_seq + 1000 frames."""
    step = math.lcm(value(config, "num_times"), output_alignment(config))
    seq = large_seq(config) + 1000 * value(config, "num_times")
    return -(-seq // step) * step


def sample_seconds(config):
    return value(config, "num_samples_per_frame") / value(config, "adc_frequency")


def bin_length(config):
    return SUBINTEGRATIONS * value(config, "n2k_samples_per_data_set")


def run_start(config, side):
    """The first FPGA sample of a run whose bins are centred TRANSIT_OFFSET before or after
    transit, aligned to the voltage alignment and to N2 bins."""
    step = math.lcm(
        value(config, "num_times"), output_alignment(config), bin_length(config)
    )
    centre = transit_seq(config) + (1 if side == "after" else -1) * round(
        TRANSIT_OFFSET / sample_seconds(config)
    )
    start = centre - NUM_BINS * bin_length(config) // 2
    return start // step * step


def point_tracks(config, start):
    """The tracks of the points, fixed in CIRS at their transit positions, with a point at every
    bin boundary of the run from `start`."""
    directions, _ = point_layout()
    seqs = start + bin_length(config) * np.arange(-1, NUM_BINS + 4)
    site = array_site(config)
    tracks = []
    for n in directions:
        ra, dec = cirs_position(config, n, transit_seq(config), site)
        path = grid_track(config, ra, dec, seqs, site)
        tracks.append([[int(s), float(x), float(y)] for s, (x, y) in zip(seqs, path)])
    return tracks


def line_sources(config, start):
    """The points with their lines, distinct fluxes from LINE_SNR to 4 LINE_SNR."""
    _, centres = point_layout()
    tracks = point_tracks(config, start)
    sources = []
    for k, (track, centre) in enumerate(zip(tracks, centres)):
        flux = LINE_SNR * (1 + 3 * k / (NUM_POINTS - 1))
        sources.append(
            {
                "snr": flux,
                "track": track,
                "unpolarized": True,
                "spectrum": {"lines": [[1.0, float(centre), LINE_SIGMA]]},
                "channels": test_channels(config),
            }
        )
    return sources


def foreground_sources(config, start, lines):
    """The continua of the points (listed first, so their noise does not change when the lines
    are added), then with `lines` their lines at CONTRAST of the continuum."""
    _, centres = point_layout()
    tracks = point_tracks(config, start)
    nu0 = 600e6
    weights = 1 + np.arange(NUM_POINTS) / NUM_POINTS
    weights = weights / weights.sum()
    sources = [
        {
            "snr": FOREGROUND_SNR * float(w),
            "track": track,
            "unpolarized": True,
            "spectrum": {"continuum": [1.0, nu0, FOREGROUND_INDEX]},
            "channels": test_channels(config),
        }
        for w, track in zip(weights, tracks)
    ]
    if lines:
        for w, track, centre in zip(weights, tracks, centres):
            continuum = (centre / nu0) ** FOREGROUND_INDEX
            sources.append(
                {
                    "snr": FOREGROUND_SNR * float(w) * CONTRAST * continuum,
                    "track": track,
                    "unpolarized": True,
                    "spectrum": {"lines": [[1.0, float(centre), LINE_SIGMA]]},
                    "channels": test_channels(config),
                }
            )
    return sources


def run_parts(name):
    """(variant, side or kind, seed) of a run name."""
    parts = name.split("_")
    if len(parts) == 1:
        return parts[0], None, 1
    return parts[0], parts[1], int(parts[2])


def variables(tel, config, variant):
    kind, side, seed = run_parts(variant)
    channels = placed_channels(config)
    var = {
        "input_kind": "sky",
        "seed": seed,
        "noise_period_frames": 0,
        "fengine_num_taps": FENGINE_NUM_TAPS,
        "frequency_channels": channels,
        "rfi_excision_enabled": False,
        "n2_num_subintegrations_per_bin": SUBINTEGRATIONS,
        "outputs": ["n2_vis"],
        "write_frames": {"n2_vis": NUM_BINS * len(channels)},
    }
    if kind in ("gaussian", "polarized"):
        var["first_fpga_seq_num"] = large_seq(config)
        var["do_fringestop"] = False
        sources = (
            gaussian_sources(config)
            if kind == "gaussian"
            else polarized_sources(config)
        )
        snr = GAUSSIAN["snr"] if kind == "gaussian" else POLARIZED["snr"]
    else:
        start = run_start(config, side if kind == "multiple" else "before")
        var["first_fpga_seq_num"] = start
        var["do_fringestop"] = True
        if kind == "multiple":
            sources = line_sources(config, start)
            snr = 4 * LINE_SNR * 4  # a group of overlapping lines at its peak
        else:
            sources = foreground_sources(config, start, side == "lines")
            snr = FOREGROUND_SNR
    var["noise_sources"] = sources
    var["noise_rms"] = NOISE / math.sqrt(1 + snr)
    return var


################################################################################
# Reading


class Products:
    """The written products among the inputs of `analysis_dishes`: their indices, the inputs (a,
    b) of each in station order (a written first), and those inputs as local elements i = p D'
    + k of the k-th analysis dish."""

    def __init__(self, config):
        self.dishes = analysis_dishes(config)
        D = value(config, "num_dishes")
        Dl = len(self.dishes)
        inputs = np.array([p * D + d for p in range(2) for d in self.dishes])
        local = {e: i for i, e in enumerate(inputs)}
        stations = n2_inputs(config)
        E = len(stations)
        where = np.empty(E, int)
        where[stations] = np.arange(E)
        s = np.sort(where[inputs])
        i, j = np.triu_indices(len(s))
        si, sj = s[i], s[j]
        self.index = si * E - si * (si - 1) // 2 + (sj - si)
        self.a = np.array([local[e] for e in stations[si]])
        self.b = np.array([local[e] for e in stations[sj]])
        self.auto = self.a == self.b
        same = (self.a // Dl) == (self.b // Dl)
        self.cross = same & ~self.auto
        self.xpol = ~same
        self.num_local = 2 * Dl
        r = baselines(config, self.dishes)
        self.length = np.hypot(*r[self.a % Dl, self.b % Dl, :2].T)


def read_bins(out_dir, config, products):
    """The NUM_BINS complete bins of n2_vis: [bin, channel slot, product] of the analysis
    products, their starts, and the channels."""
    channels = list(value(config, "frequency_channels"))
    L = bin_length(config)
    integrations = read_n2(out_dir, "n2_vis")
    complete = []
    for start, entries in integrations.items():
        if len(entries) != len(channels):
            continue
        attrs = [e[1] for e in entries]
        if all(int(a["n_valid_fpga_ticks"]) == L for a in attrs):
            require(
                [e[0] for e in entries] == channels,
                f"n2_vis: bin {start} has channels {[e[0] for e in entries][:4]}..., "
                f"expected {channels[:4]}...",
            )
            require(
                all(int(a["frame_length_fpga_ticks"]) == L for a in attrs)
                and all(int(a["n_rfi_fpga_ticks"]) == 0 for a in attrs),
                f"n2_vis: bin {start}: unexpected length or RFI samples",
            )
            complete.append(start)
    require(
        len(complete) >= NUM_BINS,
        f"n2_vis: {len(complete)} complete bins, expected at least {NUM_BINS}",
    )
    complete = complete[:NUM_BINS]
    require(
        np.all(np.diff(complete) == L), "n2_vis: the complete bins are not consecutive"
    )
    slots = [channels.index(c) for c in test_channels(config)]
    data = np.array(
        [
            [
                integrations[start][f][2][products.index, 0]
                + 1j * integrations[start][f][2][products.index, 1]
                for f in slots
            ]
            for start in complete
        ]
    )
    fringestop = {
        bool(integrations[start][f][1]["fringestop_enabled"])
        for start in complete
        for f in slots
    }
    return data, np.array(complete), fringestop


################################################################################
# Model


def quantized(cov, terms=TERMS):
    """E[Q(x_a) Q(x_b)*] [E, E] of int4 rounding of circular Gaussian inputs with the
    covariance `cov` [E, E]: 2 g(ρ_re) + 2i g(ρ_im), g = kit.quantized_correlation for the
    standard deviations σ_a, σ_b per component, ρ = C_ab / (2 σ_a σ_b); 2 Var(Q) on the
    diagonal."""
    sigma = np.sqrt(cov.diagonal().real / 2)
    levels = np.unique(np.round(sigma, 9))
    level = np.searchsorted(levels, np.round(sigma, 9))
    out = np.zeros_like(cov)
    for i, sa in enumerate(levels):
        for j, sb in enumerate(levels):
            rows, cols = level == i, level == j
            if sa == 0 or sb == 0:
                continue
            r = cov[np.ix_(rows, cols)] / (2 * sa * sb)
            out[np.ix_(rows, cols)] = 2 * (
                quantized_correlation(sa, r.real, terms, sigma_b=sb)
                + 1j * quantized_correlation(sa, r.imag, terms, sigma_b=sb)
            )
    np.fill_diagonal(out, [2 * rounding_variance(x) if x > 0 else 0 for x in sigma])
    return out


def covariances(config, var, products, seqs, channels=None):
    """The covariance [S, F, E, E] of the local elements at the FPGA samples `seqs` in the test
    channels (or `channels`), with the noise sources' directions at those samples."""
    channels = test_channels(config) if channels is None else channels
    subset = dict(config, frequency_channels=channels)
    sources = var["noise_sources"]
    out = []
    for seq in seqs:
        cov = sky_visibility(subset, sources, products.dishes, seq=seq, bins=MODEL_BINS)
        out.append(cov.reshape(cov.shape[0], products.num_local, products.num_local))
    return np.array(out)


def bin_models(config, var, products, starts, cov_fn=None, channels=None):
    """The model [bin, F, product] for the bins at `starts` in the test channels (or
    `channels`): Q of the covariance per correlation frame (linear between the bin boundaries),
    rotated by the fringe-stopping phases and averaged, plus the truncation; and the rounded
    covariance [bin, F, E, E] averaged over each bin. `cov_fn(seqs)` overrides `covariances`.
    """
    channels = test_channels(config) if channels is None else channels
    S = value(config, "n2k_samples_per_data_set")
    L = bin_length(config)
    n = L // S
    seqs = np.append(starts, starts[-1] + L)
    cov = (cov_fn or (lambda s: covariances(config, var, products, s, channels)))(seqs)
    pos, _ = dish_positions(config)
    pos = np.tile(pos[products.dishes], (2, 1))  # [E, 3]
    nu = np.abs(sky_frequency(config, channels))
    site = array_site(config)
    models, rounded = [], []
    for k, start in enumerate(starts):
        drift = (
            phase_centre_drift(config, start, L, S, site)
            if var["do_fringestop"]
            else None
        )
        frames = []
        for i in range(n):
            u = (i + 0.5) / n
            c = cov[k] + u * (cov[k + 1] - cov[k])  # [F, E, E]
            frames.append([quantized(c[f]) for f in range(len(nu))])
        frames = np.array(frames)  # [n, F, E, E]
        rounded.append(frames.mean(axis=0))
        m = frames[:, :, products.a, products.b]  # [n, F, X]
        if drift is not None:
            k_nu = 2 * math.pi * nu / C0
            shift = drift @ pos.T  # [n, E]
            r = shift[:, products.a] - shift[:, products.b]  # [n, X]
            m = m * np.exp(
                -1j * zone_sign(config) * k_nu[None, :, None] * r[:, None, :]
            )
            m = m.mean(axis=0) + truncation(m, frames, products, S)
        else:
            m = m.mean(axis=0)
        models.append(m)
    return np.array(models), np.array(rounded)


def truncation(m, frames, products, S):
    """The bias [F, X] of the int32 sums of rotated frames: after each pair j of frames the
    running sum, N(m_j, j σ_p²) per component with σ_p² = S V_aa V_bb, is truncated towards
    zero, which adds −½ E[sign] = −½ erf(m_j / √(2 j σ_p²)); per sample of the bin."""
    n = m.shape[0]
    auto = frames[
        :, :, np.arange(frames.shape[2]), np.arange(frames.shape[2])
    ].real.mean(0)
    sp = np.sqrt(S * auto[:, products.a] * auto[:, products.b])  # [F, X]
    running = S * np.cumsum(m, axis=0)[1::2]  # [P, F, X]
    erf = np.vectorize(math.erf)
    bias = 0
    for j, mj in enumerate(running, start=1):
        scale = math.sqrt(2 * j) * sp
        bias = bias - 0.5 * (erf(mj.real / scale) + 1j * erf(mj.imag / scale))
    return bias / (n * S)


################################################################################
# Statistics


def t_threshold(num_values, dof):
    """The threshold of Student's t with `dof` degrees of freedom whose two-sided tail is that of
    kit.sigma_threshold(num_values) for a normal value."""
    p = math.erfc(sigma_threshold(num_values) / math.sqrt(2))
    x = np.linspace(0, 200, 400001)
    log_c = (
        math.lgamma((dof + 1) / 2)
        - math.lgamma(dof / 2)
        - 0.5 * math.log(dof * math.pi)
    )
    pdf = np.exp(log_c - (dof + 1) / 2 * np.log1p(x**2 / dof))
    tail = 2 * (
        0.5 - np.concatenate([[0], np.cumsum((pdf[1:] + pdf[:-1]) / 2 * np.diff(x))])
    )
    return float(x[np.argmax(tail < p)])


def mean_z(samples):
    """The mean of `samples` [n, ...] over its first axis, its standard error from their scatter,
    and the t value."""
    n = samples.shape[0]
    mean = samples.mean(axis=0)
    error = samples.std(axis=0, ddof=1) / math.sqrt(n)
    return mean, error, mean / error


class Verdict:
    """Named t values; they pass within the threshold for the number of values with their
    degrees of freedom (None: normal). `scatter` collects the ratios of the scatter over bins to its model.
    """

    def __init__(self):
        self.values = []  # (label, t, dof)
        self.lines = []
        self.scatter = []

    def add(self, label, mean, error, dof, scale=1.0, unit="", quiet=False):
        """Adds a value; `quiet` leaves it out of `lines` unless it fails."""
        t = mean / error
        self.values.append((label, t, dof))
        if not quiet:
            self.lines.append(
                f"{label}: {mean * scale:+.3g} ± {error * scale:.2g}{unit} ({t:+.2f}σ)"
            )

    def threshold(self, dof):
        """The threshold for the values with `dof` degrees of freedom, for their number."""
        num = sum(d == dof for _, _, d in self.values)
        if dof is None:
            return sigma_threshold(num)
        return t_threshold(num, dof)

    def failures(self):
        return [
            f"{label}: {t:+.2f}σ beyond {self.threshold(dof):.2f}σ"
            for label, t, dof in self.values
            if abs(t) > self.threshold(dof)
        ]


def effective_samples(config):
    """The independent samples of an N2 bin: its samples over 1 + 2 Σ_{m>0} ρ_m², the variance of
    a mean of products of inputs with the F-engine autocorrelation ρ over that of white ones.
    """
    rho = fengine_autocorrelation(fengine_shape(config))
    return bin_length(config) / (1 + 2 * (rho[1:] ** 2).sum())


def statistic_variance(cov, weights, samples):
    """Var(Re s) and Var(Im s) of s = Σ_ab W_ab V̂_ab, V̂_ab the mean of x_a x_b* over `samples`
    independent samples of circular Gaussian inputs with the covariance C = `cov` [E, E]
    (Isserlis): E|δs|² = Σ W_ab W*_a'b' C_aa' C*_bb' / N, E[δs²] = Σ W_ab W_a'b' C_ab' C_a'b / N.
    For samples correlated in time `cov` is [M, E, E], C(m) = E[x(n) x(n + m)^H] at the lags m
    where it is not 0, and the sums run over m with C*_bb'(m) and C*_ba'(m) in place of C*_bb'
    and C_a'b. The products of a common sky share its fluctuations, which a jackknife over
    inputs misses."""
    stack = cov if cov.ndim == 3 else cov[None]
    s1 = sum(np.sum(c * (weights @ c.conj() @ weights.conj().T)).real for c in stack)
    s2 = sum(np.sum(c * (weights @ c.conj() @ weights)).real for c in stack)
    return (s1 + s2) / (2 * samples), (s1 - s2) / (2 * samples)


def group_weights(products, sel, values=None):
    """W [E, E]: 1/n, or `values` [X] / n, on the n products `sel`."""
    weights = np.zeros((products.num_local, products.num_local), complex)
    weights[products.a[sel], products.b[sel]] = (
        1.0 if values is None else values[sel]
    ) / sel.sum()
    return weights


def group_residuals(
    verdict,
    label,
    residual,
    cov,
    per_bin,
    products,
    groups,
    names,
    parts=("Re", "Im"),
    quiet=False,
):
    """Adds the mean over the bins of `residual` [K, X] in every group of products, Re and Im,
    with its error from the rounded covariance `cov` [E, E] for `per_bin` independent samples per
    bin (`statistic_variance`), and the ratio of its scatter over the bins to that model.
    """
    K = residual.shape[0]
    for g, name in enumerate(names):
        sel = groups == g
        if not sel.any():
            continue
        var = statistic_variance(cov, group_weights(products, sel), per_bin)
        per_sample = residual[:, sel].mean(axis=1)
        for part, values, v in zip(
            ("Re", "Im"), (per_sample.real, per_sample.imag), var
        ):
            if part not in parts:
                continue
            error = math.sqrt(v / K)
            verdict.add(
                f"{label} {name} {part}",
                values.mean(),
                error,
                None,
                unit=" LSB²",
                quiet=quiet,
            )
            verdict.scatter.append(values.var(ddof=1) / v)


def length_groups(products, sel):
    """Quartiles of the baseline length of the products `sel`; -1 elsewhere."""
    groups = np.full(len(products.index), -1)
    lengths = products.length[sel]
    edges = np.quantile(lengths, [0.25, 0.5, 0.75])
    groups[sel] = np.searchsorted(edges, lengths)
    return groups


LENGTH_NAMES = [
    "shortest quarter",
    "second quarter",
    "third quarter",
    "longest quarter",
]


def residual_checks(
    verdict, label, data, model, rounded, per_bin, products, f, extra=None, quiet=False
):
    """The residuals [K] of channel slot f in length groups of the same-polarization cross
    products and of the cross-polarization products, in the groups `extra`, and of the
    autocorrelations, with errors from the rounded covariance [K, F, E, E]."""
    residual = data[:, f] - model[:, f]
    cov = rounded[:, f].mean(axis=0)
    args = (verdict, label, residual, cov, per_bin, products)
    for name, sel in [("cross", products.cross), ("cross-pol", products.xpol)]:
        groups = length_groups(products, sel)
        group_residuals(
            *args[:1],
            f"{label} {name}",
            *args[2:],
            groups,
            LENGTH_NAMES,
            quiet=quiet,
        )
    if extra is not None:
        groups, names = extra
        group_residuals(
            *args[:1], f"{label} cross", *args[2:], groups, names, quiet=quiet
        )
    groups = np.where(products.auto, 0, -1)
    group_residuals(
        *args[:1],
        f"{label} auto",
        *args[2:],
        groups,
        ["all"],
        parts=("Re",),
        quiet=quiet,
    )


def caught(residual, products, sel, num_values, cov, per_bin):
    """Whether a deliberate error with the residual [K, X] fails in a length group of the
    products `sel` or in the autocorrelations, with errors as in `group_residuals`."""
    K = residual.shape[0]
    mean = residual.mean(axis=0)
    groups = length_groups(products, sel)
    threshold = sigma_threshold(num_values)
    for chosen in [groups == g for g in range(4)] + [products.auto]:
        var = statistic_variance(cov, group_weights(products, chosen), per_bin)
        m = mean[chosen].mean()
        if abs(m.real) > threshold * math.sqrt(var[0] / K):
            return True
        if abs(m.imag) > threshold * math.sqrt(var[1] / K) and var[1] > 0:
            return True
    return False


################################################################################
# Checks


def check(out_dir, var=None, config=None):
    if var is None:
        runs = out_dir
        kind = run_parts(next(iter(runs)))[0]
        return check_multiple(runs) if kind == "multiple" else check_foreground(runs)
    kind = (
        "gaussian"
        if any(s.get("unpolarized") for s in var["noise_sources"])
        else "polarized"
    )
    return check_fixed(out_dir, var, config, kind)


def check_fixed(out_dir, var, config, kind):
    """`gaussian` and `polarized`: the residuals in the test channels, the fits, and a
    conjugated cross product."""
    products = Products(config)
    data, starts, fringestop = read_bins(out_dir, config, products)
    require(fringestop == {False}, "n2_vis: fringe stopping is on")
    model, rounded = bin_models(config, var, products, starts)
    per_bin = effective_samples(config)
    verdict = Verdict()
    f0 = test_channels(config).index(centre_channel(config))
    for f, channel in enumerate(test_channels(config)):
        residual_checks(
            verdict, f"{channel}", data, model, rounded, per_bin, products, f
        )
    results = [
        f"{len(starts)} bins of {bin_length(config)} samples, {len(products.index)} products"
    ]
    if kind == "gaussian":
        results += fit_gaussian(config, var, products, data[:, f0], verdict)
    else:
        results += polarization(config, var, products, data[:, f0], verdict)

    # A conjugated cross product must fail
    sel = products.cross | products.xpol
    wrong = data[:, f0].copy()
    wrong[:, sel] = wrong[:, sel].conj()
    require(
        caught(
            wrong - model[:, f0],
            products,
            sel,
            len(verdict.values),
            rounded[:, f0].mean(axis=0),
            per_bin,
        ),
        f"{kind}: a conjugated cross product is not detected",
    )
    results.append("a conjugated cross product fails")
    return finish(verdict, results)


def finish(verdict, results):
    failures = verdict.failures()
    lines = results + verdict.lines
    require(not failures, "\n  ".join(failures + lines))
    dofs = {dof for _, _, dof in verdict.values}
    limits = ", ".join(
        f"{verdict.threshold(d):.2f}σ ({'normal' if d is None else f'{d} dof'})"
        for d in sorted(dofs, key=lambda d: -1 if d is None else d)
    )
    scatter = np.array(verdict.scatter)
    return lines + [
        f"scatter over bins / model variance: mean {scatter.mean():.3f} over "
        f"{len(scatter)} groups",
        f"{len(verdict.values)} values within the thresholds {limits}",
    ]


def invert_rounding(vis, sigma):
    """The Gaussian covariance whose int4 rounding gives `vis` (complex): the inverse of
    2 g(ρ) per part, by interpolation."""
    r = np.linspace(-0.6, 0.6, 2401)
    g = 2 * quantized_correlation(sigma, r, TERMS)
    return 2 * sigma**2 * (np.interp(vis.real, g, r) + 1j * np.interp(vis.imag, g, r))


def fit_gaussian(config, var, products, data, verdict):
    """Fits S, μ, σ and the angle to the rounding-corrected cross products of the 600 MHz
    channel per bin, with the analytic visibility averaged over the channel's power response.
    """
    subset = dict(config, frequency_channels=[centre_channel(config)])
    cov = sky_visibility(subset, var["noise_sources"], products.dishes, bins=MODEL_BINS)
    sigma_in = math.sqrt(cov[0].reshape(products.num_local, -1).diagonal().real[0] / 2)
    sel = products.cross
    a, b = products.a[sel], products.b[sel]
    Dl = len(products.dishes)
    r = baselines(config, products.dishes)[a % Dl, b % Dl, :2]  # [X, 2]
    # The power response of the channel per frequency, as kit.source_visibility weights it
    gen = config["generate_voltage"]
    response = line_responses(
        value(config, "num_samples_per_frame"),
        gen["fengine_num_taps"],
        gen.get("fengine_window", "hamming"),
        MODEL_BINS,
    )
    weight = response[2] ** 2 / (response**2).sum()
    nu = np.abs(
        sky_frequency(config, centre_channel(config), wola_frequencies(MODEL_BINS))
    )
    z = zone_sign(config)
    noise = 2 * var["noise_rms"] ** 2

    def model(theta):
        snr, mx, my, s0, s1, angle = theta
        q = r[None] * (nu / C0)[:, None, None]  # [K, X, 2]
        v = gaussian_visibility(q, 1.0, [mx, my], [s0, s1], angle, z)
        return 2 * snr * (var["noise_rms"] ** 2) * (weight[:, None] * v).sum(0)

    sigma, _ = gaussian_axes()
    truth = np.array(
        [
            GAUSSIAN["snr"],
            *GAUSSIAN["centre"],
            *sigma,
            math.radians(GAUSSIAN["angle_deg"]),
        ]
    )
    scales = np.array([1, 1e-3, 1e-3, 1e-3, 1e-3, 1])
    # Start away from the truth: 10 % less flux, the centre off by half a width, 20 % wider,
    # turned by 0.2 rad
    start = truth * [0.9, 1, 1, 1.2, 1.2, 1] + [
        0,
        sigma[0] / 2,
        sigma[1] / 2,
        0,
        0,
        0.2,
    ]
    fits = []
    for k in range(data.shape[0]):
        v = invert_rounding(data[k, sel], sigma_in)
        theta = start.copy()
        for _ in range(50):
            m0 = model(theta)
            jac = []
            for i in range(len(theta)):
                step = np.zeros_like(theta)
                step[i] = 1e-4 * scales[i]
                jac.append((model(theta + step) - m0) / step[i])
            jac = np.array(jac).T  # [X, 6]
            A = np.concatenate([jac.real, jac.imag])
            y = np.concatenate([(v - m0).real, (v - m0).imag])
            update = np.linalg.lstsq(A, y, rcond=None)[0]
            theta = theta + update
            if np.all(np.abs(update) < 1e-6 * scales):
                break
        fits.append(theta)
    fits = np.array(fits)
    mean, error, _ = mean_z(fits)
    dof = fits.shape[0] - 1
    names = ["flux S", "centre x", "centre y", "sigma major", "sigma minor", "angle"]
    units = ["", "", "", "", "", " rad"]
    results = [
        f"Gauss–Hermite orders {quadrature_orders(config, products.dishes)}, "
        f"{len(var['noise_sources'])} nodes; receiver noise {noise:.3f} LSB² per input"
    ]
    for i, name in enumerate(names):
        verdict.add(
            f"fit {name} − true", mean[i] - truth[i], error[i], dof, unit=units[i]
        )
    results.append(
        "fit: S {:.4f}, μ ({:+.5f}, {:+.5f}), σ ({:.5f}, {:.5f}), angle {:.2f}°".format(
            mean[0], mean[1], mean[2], mean[3], mean[4], math.degrees(mean[5])
        )
    )
    return results


def invert_auto(power):
    """The standard deviation per component whose int4 rounding has the power `power`
    (2 Var Q)."""
    grid = np.linspace(0.3, 8.0, 3081)
    return np.interp(power, [2 * rounding_variance(x) for x in grid], grid)


def polarization(config, var, products, data, verdict):
    """Q / I, U / I and V / I = 2 Im(X Y*) / I on the sky per bin from the same-dish products
    with the rounding undone (`invert_auto`, kit.quantized_correlation), the receiver noise
    removed, and the conjugation of even Nyquist zones undone."""
    Dl = len(products.dishes)
    auto = np.zeros((data.shape[0], products.num_local))
    auto[:, products.a[products.auto]] = data[:, products.auto].real
    sx = invert_auto(auto[:, :Dl].mean(axis=1))  # [bins]
    sy = invert_auto(auto[:, Dl:].mean(axis=1))
    same_dish = products.xpol & (products.a % Dl == products.b % Dl)
    x_first = products.a[same_dish] < Dl
    xy = np.where(x_first, data[:, same_dish], data[:, same_dish].conj()).mean(axis=1)
    noise = 2 * var["noise_rms"] ** 2
    stokes = []
    for k in range(data.shape[0]):
        r = np.linspace(-0.95, 0.95, 3801)
        g = 2 * quantized_correlation(sx[k], r, TERMS, sigma_b=sy[k])
        rho = np.interp(xy[k].real, g, r) + 1j * np.interp(xy[k].imag, g, r)
        v_xy = 2 * sx[k] * sy[k] * rho
        px, py = 2 * sx[k] ** 2 - noise, 2 * sy[k] ** 2 - noise
        i = px + py
        stokes.append(
            [(py - px) / i, 2 * v_xy.real / i, zone_sign(config) * 2 * v_xy.imag / i]
        )
    stokes = np.array(stokes)
    chi = math.radians(POLARIZED["angle_deg"])
    expected = [
        POLARIZED["linear"] * math.cos(2 * chi),
        POLARIZED["linear"] * math.sin(2 * chi),
        POLARIZED["circular"],
    ]
    mean, error, _ = mean_z(stokes)
    results = []
    for n, name in enumerate(["Q / I", "U / I", "V / I"]):
        verdict.add(
            f"{name} − {expected[n]:+.4f}",
            mean[n] - expected[n],
            error[n],
            len(stokes) - 1,
        )
        results.append(
            f"{name} on the sky: {mean[n]:+.4f} ± {error[n]:.4f}, expected {expected[n]:+.4f}"
        )
    return results


def run_data(runs, name, fringestop=True):
    """The data [bin, F, product], bin starts, variables, config and products of run `name`."""
    out_dir, var, config = runs[name]
    products = Products(config)
    data, starts, enabled = read_bins(out_dir, config, products)
    require(enabled == {fringestop}, f"{name}: fringestop_enabled is {enabled}")
    return data, starts, var, config, products


def pair_groups(config, var, products, seq):
    """The same-polarization cross products on which the two brightest points nearly cancel
    (|V_1 + V_2| < (|V_1| + |V_2|) / 4) or add (> 0.9 of it), in the test channel where both
    are bright: groups [X] (0 cancel, 1 add, -1 neither), names, and the channel slot.
    """
    from kit import noise_spectrum, source_visibility

    bright = sorted(var["noise_sources"], key=lambda src: src["snr"])[-2:]
    nu = np.abs(sky_frequency(config, test_channels(config)))
    f = int(np.argmax(np.minimum(*[noise_spectrum(src, nu) for src in bright])))
    subset = dict(config, frequency_channels=[test_channels(config)[f]])
    v = [
        source_visibility(subset, src, products.dishes, seq=seq, bins=MODEL_BINS)[
            0
        ].reshape(products.num_local, -1)[products.a, products.b]
        for src in bright
    ]
    total = np.abs(v[0]) + np.abs(v[1])
    ratio = np.abs(v[0] + v[1]) / np.where(total > 0, total, 1)
    groups = np.full(len(products.index), -1)
    groups[products.cross & (ratio < 0.25)] = 0
    groups[products.cross & (ratio > 0.9)] = 1
    return groups, ["cancelling pair", "adding pair"], f


def caught_any(residual, products, num_values, rounded, per_bin):
    """Whether a deliberate error with the residual [K, F, X] fails in some channel."""
    return any(
        caught(
            residual[:, f],
            products,
            products.cross,
            num_values,
            rounded[:, f].mean(axis=0),
            per_bin,
        )
        for f in range(residual.shape[1])
    )


def check_multiple(runs):
    """`multiple`: the residuals of both intervals pooled over the seeds, the cross products of
    neighbouring test channels from the two seeds, and three deliberate errors."""
    verdict = Verdict()
    results = []
    sides = {}
    for name in runs:
        _, side, seed = run_parts(name)
        data, starts, var, config, products = run_data(runs, name)
        model, rounded = bin_models(config, var, products, starts)
        sides.setdefault(side, {})[seed] = (data, model, rounded, var, starts)
    channels = test_channels(config)
    per_bin = effective_samples(config)
    for side, seeds in sides.items():
        data, model, rounded = (
            np.concatenate([seeds[s][i] for s in SEEDS]) for i in range(3)
        )
        var, starts = seeds[SEEDS[0]][3], seeds[SEEDS[0]][4]
        groups, names, fp = pair_groups(config, var, products, int(starts.mean()))
        results.append(
            f"{side}: {len(starts)} bins per seed from {starts[0]}; in {channels[fp]} the two "
            f"brightest points cancel on {(groups == 0).sum()} and add on {(groups == 1).sum()} "
            "products"
        )
        for f, channel in enumerate(channels):
            residual_checks(
                verdict,
                f"{side} {channel}",
                data,
                model,
                rounded,
                per_bin,
                products,
                f,
                (groups, names) if f == fp else None,
            )
        # Cross products of neighbouring channels from independent seeds: x = d1 d2* − m1 m2*
        # ≈ n1 m2* + m1 n2*, with the noise n of each seed
        (d1, m1, r1), (d2, m2, r2) = (seeds[s][:3] for s in SEEDS)
        sel = products.cross
        K = d1.shape[0]
        for f in range(len(channels) - 1):
            x = (d1[:, f] * d2[:, f + 1].conj() - m1[:, f] * m2[:, f + 1].conj()).mean(
                0
            )
            w1 = group_weights(products, sel, m2[:, f + 1].mean(axis=0).conj())
            w2 = group_weights(products, sel, m1[:, f].mean(axis=0).conj())
            v1 = statistic_variance(r1[:, f].mean(axis=0), w1, K * per_bin)
            v2 = statistic_variance(r2[:, f + 1].mean(axis=0), w2, K * per_bin)
            mean = x[sel].mean()
            for part, m, v in [
                ("Re", mean.real, v1[0] + v2[0]),
                ("Im", mean.imag, v1[1] + v2[1]),
            ]:
                verdict.add(
                    f"{side} {channels[f]} × {channels[f + 1]} {part}",
                    m,
                    math.sqrt(v),
                    None,
                    unit=" LSB⁴",
                )

    # Deliberate errors in the first interval
    data, model, rounded = (
        np.concatenate([sides["before"][s][i] for s in SEEDS]) for i in range(3)
    )
    num = len(verdict.values)
    wrong = data.copy()
    sel = products.cross | products.xpol
    wrong[:, :, sel] = wrong[:, :, sel].conj()
    errors = {"a conjugated cross product": wrong}
    # The neighbouring channels whose models differ most
    adjacent = [
        f for f in range(len(channels) - 1) if channels[f + 1] == channels[f] + 1
    ]
    f = max(adjacent, key=lambda f: np.abs(model[:, f] - model[:, f + 1]).mean())
    wrong = data.copy()
    wrong[:, [f, f + 1]] = wrong[:, [f + 1, f]]
    errors[f"swapped planes {channels[f]} and {channels[f + 1]}"] = wrong
    above = np.abs(sky_frequency(config, channels)) > 600e6
    wrong = data.copy()
    wrong[:, above] *= 1 + ERROR_GAIN
    errors[f"a {ERROR_GAIN:.0%} gain step above 600 MHz"] = wrong
    for label, wrong in errors.items():
        require(
            caught_any(wrong - model, products, num, rounded, per_bin),
            f"multiple: {label} is not detected",
        )
        results.append(f"{label} fails")
    return finish(verdict, results)


def fit_scale(diff, p, q, sel):
    """The a that minimizes Σ |diff − a p − a² q|² over the products `sel` (Newton from 1)."""
    d, p, q = diff[..., sel], p[..., sel], q[..., sel]
    a = 1.0
    for _ in range(50):
        r = d - a * p - a * a * q
        g = p + 2 * a * q
        grad = -2 * np.vdot(g, r).real
        hess = 2 * (np.vdot(g, g).real - 2 * np.vdot(q, r).real)
        step = grad / hess
        a -= step
        if abs(step) < 1e-10:
            break
    return a


def check_foreground(runs):
    """`foreground`: the line scale a from the pair differences (1) and from the continuum runs
    (0), the residuals of both kinds of run pooled over the seeds, and the prediction without
    lines."""
    from kit import source_visibility

    verdict = Verdict()
    data = {}
    for name in runs:
        _, kind, seed = run_parts(name)
        d, starts, var, config, products = run_data(runs, name)
        data[kind, seed] = d
        if kind == "lines":
            lines_var = var
    sources = lines_var["noise_sources"]
    continuum, lines = sources[:NUM_POINTS], sources[NUM_POINTS:]
    subset = dict(config, frequency_channels=test_channels(config))
    seqs = np.append(starts, starts[-1] + bin_length(config))
    E = products.num_local

    def stack(cov):
        return np.array(cov).reshape(len(seqs), len(test_channels(config)), E, E)

    C = stack(
        [
            sky_visibility(subset, continuum, products.dishes, seq=s, bins=MODEL_BINS)
            for s in seqs
        ]
    )
    H = stack(
        [
            sum(
                source_visibility(subset, src, products.dishes, seq=s, bins=MODEL_BINS)
                for src in lines
            )
            for s in seqs
        ]
    )
    fits = [
        bin_models(config, lines_var, products, starts, cov_fn=lambda _, a=a: C + a * H)
        for a in (0, 1, 2)
    ]
    M = [m for m, _ in fits]
    q = (M[2] - 2 * M[1] + M[0]) / 2
    p = M[1] - M[0] - q
    sel = products.cross
    a_pair = np.array(
        [
            fit_scale(data["lines", k] - data["continuum", k], p, q, sel)
            for k in range(1, PAIRS + 1)
        ]
    )
    a_cont = np.array(
        [fit_scale(data["continuum", k] - M[0], p, q, sel) for k in range(1, PAIRS + 1)]
    )
    results = [
        f"{PAIRS} pairs of {len(starts)} bins; lines at {CONTRAST:.0%} of the continuum",
        "a per pair: " + ", ".join(f"{a:.3f}" for a in a_pair),
    ]
    mean, error, _ = mean_z(a_pair)
    verdict.add("a (pairs) − 1", mean - 1, error, PAIRS - 1)
    lines_t = mean / error
    mean, error, _ = mean_z(a_cont)
    verdict.add("a (continuum runs)", mean, error, PAIRS - 1)

    # The individual runs, pooled over the seeds
    per_bin = effective_samples(config)
    for kind, (model, rounded) in [("continuum", fits[0]), ("lines", fits[1])]:
        d = np.concatenate([data[kind, k] for k in range(1, PAIRS + 1)])
        m = np.concatenate([model] * PAIRS)
        r = np.concatenate([rounded] * PAIRS)
        for f, channel in enumerate(test_channels(config)):
            residual_checks(verdict, f"{kind} {channel}", d, m, r, per_bin, products, f)
    sigma = invert_auto(data["lines", 1][:, :, products.auto].real.mean())
    clipped = rounding_probabilities(sigma)[[0, -1]].sum()
    results.append(
        f"inputs {sigma:.3f} LSB per component; {clipped:.2%} of the components at ±7"
    )
    threshold = verdict.threshold(PAIRS - 1)
    require(
        abs(lines_t) > threshold,
        f"foreground: the prediction without lines (a = 0) is not excluded ({lines_t:.1f}σ)",
    )
    results.append(f"the prediction without lines fails at {lines_t:.1f}σ")
    return finish(verdict, results)
