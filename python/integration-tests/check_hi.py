"""T19 H I emission-line spectroscopy in N2: the flux, centre and width of a line, fitted to the
visibilities through each telescope's channel response, must equal the injected ones; on the
pathfinder also in the U=8 N2 (n2_U8_vis), from which the coarse visibilities must follow, and
the velocity gradient of a cloud.

Input: one unpolarized point (`POINT` at transit, fixed in CIRS, fringe stopping on, the run
centred on transit) with a flat continuum (snr `CONTINUUM_SNR`, listed first so that its noise
is the same with and without the lines) and Gaussian lines of peak snr `LINE_SNR` in their own
channels: redshifted H I (σ = 0.5 MHz) in the coarse channels 3064, 3068, 3072, 3073, 3076 and
3080 on the pathfinder and CHORD, 505–520 on CHIME, and Galactic H I (from 1420.405751 MHz) in
7269–7276 on the pathfinder and CHORD. Receiver noise for `NOISE` LSB per component in total,
RFI excision off, N2 bins of 8 correlation frames, `NUM_BINS` of them in common between n2_vis
and n2_U8_vis. Noise sources as in T23 (lib/testing/testSkySignal.hpp).

Variants, each three runs with the same seed and so the same continuum and receiver noise:
- `place_<k>`, k = 0, 1, 2: the redshifted line at 600, 600.09765625 and 600.1953125 MHz (the
  centre of 3072 and of CHIME 512, the 3072/3073 edge, the CHIME 511/512 edge), the Galactic line
  in the centre of fine channel 7 of 7272, on the edge of fine channels 6 and 7, and on the edge
  of 7272 and 7273. Runs `lines_<k>` (12 km/s FWHM Galactic line), `alt_<k>` (the redshifted
  line 10 % wider at the same integrated flux, the Galactic line 3 km/s wide) and
  `continuum_<k>` (no lines).
- `gradient` (pathfinder): `CLOUD_POINTS` points along `CLOUD_LENGTH_DEG` with 12 km/s lines
  from −10 to +10 km/s along it, and a 30 km/s component at +40 km/s `OFFSET_DEG` to the side,
  in runs centred `TRANSIT_OFFSET` before and after transit.

Model. The coarse visibilities as in T23 (check_sky.bin_models). The fine ones: the covariance
of the inputs at the coarse lags l (kit.source_visibility with the overlap-add factor, plus the
receiver noise with the F-engine autocorrelation), rounded per lag (Mehler), through the U=8
PFB with its gains, (G_u/U)² Σ_l C(l) A(l - mU) exp(2πi c_u (l - mU)) for fine lag m, and
rounded again; at the bin boundaries, linear in between, rotated by the fringe-stopping phases
and averaged with the truncation of the int32 sums (S = 1024 fine samples per frame).

Checks.
1. The bins and channels: every bin of both outputs holds exactly the configured channels (fine:
   the 768 of the U=8 chain, `freq_upchan_factor` 8, `freq_MHz` (f + (u + ½)/8 − ½) Δf), all
   samples valid, consecutive; the fine bins are coarse bins (matched by `fpga_start_tick`).
2. Residuals data − model of every run, coarse and fine, as in T23 (quartiles of baseline length,
   cross-polarization, autocorrelations), with errors from the rounded covariance (Isserlis;
   for the fine channels with their lags).
3. Line fits. Per channel and bin the statistic Re Σ V_ab conj(u_ab) over the same-polarization
   cross products, u the phase of the model; as a function of the source power P in the channel
   it is the run's own model plus the change along the quadratic through the models of the
   line run with the sources scaled by 0, 1 and 2. P(θ) =
   c A + F G(ν0, σ) sums the spectrum over the generator's bins and aliased lines with the
   channel response (and |R_u|² for fine channels). Per bin, Gauss–Newton fits from a perturbed
   start; the mean over the bins, with its scatter, must equal the injected values
   (redshifted: c, F, ν0, σ; Galactic coarse: c, F with the injected profile, and the residual
   power per channel; Galactic fine: c, F, ν0 and σ, or c, F, ν0 for the 3 km/s line). The 10 %
   wider line must differ from the other one, at the same flux. The continuum-only runs fit no
   line flux, and the differences of the line and continuum runs give the line scale a = 1,
   not 0.
4. The coarse Galactic statistics follow from the fine fit and the coarse response.
5. `gradient`: per fine channel the flux F = Re Σ V conj(u_c) / n and the offset along the cloud
   D / F, D = Σ Im(V conj(u_c)) β / Σ β², on the products shorter than `SHORT_BASELINE` (u_c the
   phase of the cloud centre, β the phase per offset along the cloud), the same way on the data
   and the model; the slope of the offset against velocity must be the model's and not that of
   the reversed gradient, and the flux of the cloud and of the offset component must be the
   model's.

Deliberate errors that must fail: conjugated visibilities, two adjacent frequency planes swapped
(coarse and fine), a missing channel at the band edge, and the fine bins one frame late.

See docs/integration-tests/T19-hi-emission.md.
"""

import glob
import math
import os

import h5py
import numpy as np

from check_fringestop import array_site, phase_centre_drift
from check_inputs import rounding_variance
from check_sky import (
    SUBINTEGRATIONS,
    TERMS,
    Products,
    Verdict,
    bin_length,
    bin_models,
    caught,
    effective_samples,
    finish,
    group_weights,
    mean_z,
    placed_channels,
    residual_checks,
    sample_seconds,
    statistic_variance,
    transit_seq,
    truncation,
)
from check_upchan import centres, upchan_gains
from kit import (
    C0,
    NUM_TAPS,
    WOLA_SIZE,
    CheckFailed,
    cirs_position,
    direction_vector,
    dish_positions,
    fengine_autocorrelation,
    fengine_shape,
    geometric_delay,
    grid_track,
    line_responses,
    output_alignment,
    quantized_correlation,
    require,
    sky_frequency,
    source_visibility,
    upchan_response,
    upchan_window,
    value,
    wola_frequencies,
    zone_sign,
)

REDSHIFT_CHANNELS = [3064, 3068, 3072, 3073, 3076, 3080]
GALACTIC_CHANNELS = list(range(7269, 7277))
CHIME_CHANNELS = list(range(505, 521))
NOISE = 2.8  # LSB per component, receiver noise plus sky
FENGINE_NUM_TAPS = 4
NUM_BINS = 16  # common bins used
MODEL_BINS = 256  # frequency bins per line of the model
POINT = [0.004, 0.003]  # grid direction at transit
CONTINUUM_SNR = 0.1
LINE_SNR = 0.3  # the peak
REDSHIFT_SIGMA = 0.5e6  # Hz
REDSHIFT_CENTRES = [600e6, 600.09765625e6, 600.1953125e6]
WIDER = 1.1
HI_REST = 1420.405751e6  # Hz
C_KMS = C0 / 1e3
WIDE_KMS = 12.0  # FWHM
NARROW_KMS = 3.0
# The Galactic line centres: a coarse channel and an offset in it, in channel widths (the
# centre of fine channel 7, the edge of fine channels 6 and 7, the edge of the coarse channel)
GALACTIC_PLACES = [(7272, 0.4375), (7272, 0.375), (7272, 0.5)]
PLACES = 3
KINDS = ["lines", "alt", "continuum"]
U = 8
FINE_CHAIN = "upchan_n2_U8"
FINE_LAGS = NUM_TAPS  # fine lags ±m with overlapping PFB windows, for the errors

CLOUD_POINTS = 32
CLOUD_LENGTH_DEG = 1.0
CLOUD_ANGLE_DEG = 30.0  # of the cloud's axis from grid x
CLOUD_KMS = (-10.0, 10.0)
CLOUD_SNR = 0.015  # the peak of each point
OFFSET_KMS = 40.0
OFFSET_FWHM_KMS = 30.0
OFFSET_DEG = 0.5
OFFSET_SNR = 0.2
TRANSIT_OFFSET = 60.0  # s
SHORT_BASELINE = 11.0  # m
SLOPE_KMS = (
    15.0  # fine channels within this velocity of the cloud's centre give the slope
)


################################################################################
# Layout


def is_chime(config):
    return config["telescope"]["name"] == "CHIMETelescope"


def has_fine(config):
    return "n2k_U8_schedule" in config


def redshift_channels(config):
    return CHIME_CHANNELS if is_chime(config) else REDSHIFT_CHANNELS


def galactic_channels(config):
    return [] if is_chime(config) else GALACTIC_CHANNELS


def test_channels(config):
    return redshift_channels(config) + galactic_channels(config)


def fine_keys(config):
    """The (coarse channel, fine index) of the fine channels checked."""
    if not has_fine(config):
        return []
    return [(c, u) for c in GALACTIC_CHANNELS for u in range(U)]


def fine_frequency(config, c, u):
    """The sky frequency (Hz) of the centre of fine channel u of coarse channel c."""
    return float(abs(sky_frequency(config, c, (u + 0.5) / U - 0.5)))


def kms_frequency(v):
    """The sky frequency of H I at the radio velocity v (km/s)."""
    return HI_REST * (1 - v / C_KMS)


def frequency_kms(nu):
    return C_KMS * (1 - nu / HI_REST)


def kms_sigma(fwhm):
    """The standard deviation (Hz) of a line of FWHM `fwhm` (km/s)."""
    return HI_REST * fwhm / C_KMS / (2 * math.sqrt(2 * math.log(2)))


def galactic_centre(config, k):
    channel, offset = GALACTIC_PLACES[k]
    return float(abs(sky_frequency(config, channel, offset)))


def variants(config):
    places = [f"place_{k}" for k in range(PLACES)]
    return places + (["gradient"] if has_fine(config) else [])


def compared_runs(variant):
    if variant == "gradient":
        return ["gradient_before", "gradient_after"]
    k = variant.split("_")[1]
    return [f"{kind}_{k}" for kind in KINDS]


################################################################################
# Sources


def run_start(config, offset):
    """The first FPGA sample of a run of NUM_BINS + 1 bins centred `offset` seconds after
    transit, aligned to the voltage alignment and to N2 bins."""
    L = bin_length(config)
    step = math.lcm(value(config, "num_times"), output_alignment(config), L)
    centre = transit_seq(config) + round(offset / sample_seconds(config))
    start = centre - (NUM_BINS + 1) * L // 2
    return start // step * step


def fixed_track(config, direction, start):
    """The track of the CIRS point at grid `direction` at transit, with a point at every bin
    boundary of the run from `start`."""
    seqs = start + bin_length(config) * np.arange(-1, NUM_BINS + 6)
    site = array_site(config)
    ra, dec = cirs_position(config, direction, transit_seq(config), site)
    path = grid_track(config, ra, dec, seqs, site)
    return [[int(s), float(x), float(y)] for s, (x, y) in zip(seqs, path)]


def line_source(track, snr, centre, sigma, channels):
    return {
        "snr": float(snr),
        "track": track,
        "unpolarized": True,
        "spectrum": {"lines": [[1.0, float(centre), float(sigma)]]},
        "channels": channels,
    }


def place_lines(config, kind, k):
    """The (snr, centre, sigma, channels) of the lines of run `kind`_k."""
    if kind == "continuum":
        return []
    sigma = REDSHIFT_SIGMA * (WIDER if kind == "alt" else 1)
    lines = [
        (
            LINE_SNR * REDSHIFT_SIGMA / sigma,
            REDSHIFT_CENTRES[k],
            sigma,
            redshift_channels(config),
        )
    ]
    if galactic_channels(config):
        fwhm = NARROW_KMS if kind == "alt" else WIDE_KMS
        lines.append(
            (
                LINE_SNR,
                galactic_centre(config, k),
                kms_sigma(fwhm),
                galactic_channels(config),
            )
        )
    return lines


def place_sources(config, kind, k, start):
    track = fixed_track(config, POINT, start)
    sources = [
        {
            "snr": CONTINUUM_SNR,
            "track": track,
            "unpolarized": True,
            "channels": test_channels(config),
        }
    ]
    return sources + [
        line_source(track, *line) for line in place_lines(config, kind, k)
    ]


def cloud_axes():
    a = math.radians(CLOUD_ANGLE_DEG)
    return np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])


def cloud_layout(reverse=False):
    """The grid directions at transit [N, 2], velocities [N] (km/s), FWHM [N] and peak snr [N]
    of the cloud's points and the offset component (last)."""
    axis, normal = cloud_axes()
    t = (np.arange(CLOUD_POINTS) + 0.5) / CLOUD_POINTS - 0.5
    lo, hi = CLOUD_KMS
    v = lo + (hi - lo) * (t + 0.5)
    if reverse:
        v = -v
    directions = np.asarray(POINT) + math.sin(
        math.radians(CLOUD_LENGTH_DEG)
    ) * np.outer(t, axis)
    offset = np.asarray(POINT) + math.sin(math.radians(OFFSET_DEG)) * normal
    return (
        np.vstack([directions, offset]),
        np.append(v, OFFSET_KMS),
        np.append(np.full(CLOUD_POINTS, WIDE_KMS), OFFSET_FWHM_KMS),
        np.append(np.full(CLOUD_POINTS, CLOUD_SNR), OFFSET_SNR),
    )


def gradient_sources(config, start, reverse=False):
    directions, v, fwhm, snr = cloud_layout(reverse)
    return [
        line_source(
            fixed_track(config, n, start),
            s,
            kms_frequency(vel),
            kms_sigma(w),
            GALACTIC_CHANNELS,
        )
        for n, vel, w, s in zip(directions, v, fwhm, snr)
    ]


def variables(tel, config, name):
    kind, part = name.split("_")
    channels = placed_channels(config, test_channels(config))
    fine = value(config, "n2k_U8_num_frequencies") if has_fine(config) else 0
    var = {
        "input_kind": "sky",
        "noise_period_frames": 0,
        "fengine_num_taps": FENGINE_NUM_TAPS,
        "frequency_channels": channels,
        "rfi_excision_enabled": False,
        "do_fringestop": True,
        "n2_num_subintegrations_per_bin": SUBINTEGRATIONS,
        "outputs": ["n2_vis"] + (["n2_U8_vis"] if fine else []),
        # The U=8 chain starts a frame late, so its first bin is the second one
        "write_frames": {"n2_vis": (NUM_BINS + (1 if fine else 0)) * len(channels)},
        "noise_rms": NOISE / math.sqrt(1 + CONTINUUM_SNR + LINE_SNR),
    }
    if fine:
        var["write_frames"]["n2_U8_vis"] = NUM_BINS * fine
    if kind == "gradient":
        start = run_start(config, (1 if part == "after" else -1) * TRANSIT_OFFSET)
        var["seed"] = 1
        var["noise_sources"] = gradient_sources(config, start)
    else:
        k = int(part)
        start = run_start(config, 0.0)
        var["seed"] = k + 1
        var["noise_sources"] = place_sources(config, kind, k, start)
    var["first_fpga_seq_num"] = start
    return var


################################################################################
# Reading


def read_stream(out_dir, name, wanted, products):
    """The integrations of output `name`: {fpga_start_tick: {(freq_id, freq_upchan_index):
    (attrs, vis)}}, vis [product] of `products` for the keys in `wanted`, else None."""
    integrations = {}
    for filename in sorted(glob.glob(os.path.join(out_dir, name + ".*.h5"))):
        with h5py.File(filename, "r") as f:
            attrs = dict(f.attrs)
            key = (int(attrs["freq_id"]), int(attrs.get("freq_upchan_index", 0)))
            vis = None
            if key in wanted:
                v = f["vis"][()]
                vis = v[products.index, 0] + 1j * v[products.index, 1]
        integrations.setdefault(int(attrs["fpga_start_tick"]), {})[key] = (attrs, vis)
    require(integrations, f"{name}: no output files")
    return dict(sorted(integrations.items()))


def stream_bins(config, stream, keys, name, factor=1):
    """The bin starts of `stream` after checking that every bin holds exactly the frequencies
    `keys`, all samples valid, and (`factor` > 1) the fine-channel labels."""
    L = bin_length(config)
    starts = list(stream)
    for start in starts:
        entries = stream[start]
        require(
            sorted(entries) == sorted(keys),
            f"{name}: bin {start} holds {len(entries)} frequencies, expected {len(keys)}",
        )
        for (c, u), (a, _) in entries.items():
            require(
                int(a["n_valid_fpga_ticks"]) == L
                and int(a["frame_length_fpga_ticks"]) == L
                and int(a["n_rfi_fpga_ticks"]) == 0,
                f"{name}: bin {start}, channel {c}/{u}: unexpected length, valid or RFI "
                "samples",
            )
            if factor > 1:
                mhz = fine_frequency(config, c, u) / 1e6
                require(
                    int(a["freq_upchan_factor"]) == factor
                    and abs(float(a["freq_MHz"]) - mhz) < 1e-6,
                    f"{name}: channel {c}/{u} labelled U={a['freq_upchan_factor']}, "
                    f"{float(a['freq_MHz']):.6f} MHz, expected {mhz:.6f} MHz",
                )
    require(
        len(starts) > 0 and np.all(np.diff(starts) == L),
        f"{name}: the bins are not consecutive",
    )
    return starts


def common_bins(config, coarse, fine):
    """The starts of the NUM_BINS bins in both outputs (fine None: the first NUM_BINS)."""
    channels = list(value(config, "frequency_channels"))
    starts = stream_bins(config, coarse, [(c, 0) for c in channels], "n2_vis")
    if fine is None:
        require(len(starts) >= NUM_BINS, f"n2_vis: {len(starts)} bins")
        return starts[:NUM_BINS]
    lo = value(config, "n2k_U8_min_channel")
    hi = value(config, "n2k_U8_max_channel")
    keys = [(c, u) for c in channels[lo:hi] for u in range(U)]
    fine_starts = stream_bins(config, fine, keys, "n2_U8_vis", U)
    require(
        len(fine_starts) == NUM_BINS and set(fine_starts) <= set(starts),
        f"n2_U8_vis: bins from {fine_starts[0]} are not among the n2_vis bins from "
        f"{starts[0]}",
    )
    return fine_starts


def stack(stream, starts, keys):
    return np.array([[stream[s][k][1] for k in keys] for s in starts])


def load(out_dir, var, config, products):
    coarse_keys = [(c, 0) for c in test_channels(config)]
    coarse = read_stream(out_dir, "n2_vis", set(coarse_keys), products)
    fine = None
    if has_fine(config):
        fine = read_stream(out_dir, "n2_U8_vis", set(fine_keys(config)), products)
    starts = common_bins(config, coarse, fine)
    enabled = {
        bool(coarse[s][k][0]["fringestop_enabled"]) for s in starts for k in coarse_keys
    }
    require(enabled == {True}, f"n2_vis: fringestop_enabled is {enabled}")
    return {
        "coarse": coarse,
        "fine": fine,
        "starts": np.array(starts),
        "data": stack(coarse, starts, coarse_keys),
        "fine_data": (
            stack(fine, starts, fine_keys(config)) if fine is not None else None
        ),
    }


################################################################################
# Fine-channel model


def quantized_lags(cov, zero):
    """E[Q(x_a(n)) Q(x_b(n + l))*] [L, E, E] of int4 rounding of circular Gaussian inputs with
    the covariance `cov` [L, E, E] at lags l (lag 0 at index `zero`): 2 g(ρ_re) + 2i g(ρ_im)
    as check_sky.quantized, 2 Var(Q) on the diagonal at lag 0."""
    sigma = np.sqrt(cov[zero].diagonal().real / 2)
    levels = np.unique(np.round(sigma, 9))
    level = np.searchsorted(levels, np.round(sigma, 9))
    out = np.zeros_like(cov)
    for i, sa in enumerate(levels):
        for j, sb in enumerate(levels):
            rows, cols = np.nonzero(level == i)[0], np.nonzero(level == j)[0]
            if sa == 0 or sb == 0:
                continue
            r = cov[:, rows[:, None], cols] / (2 * sa * sb)
            out[:, rows[:, None], cols] = 2 * (
                quantized_correlation(sa, r.real, TERMS, sigma_b=sb)
                + 1j * quantized_correlation(sa, r.imag, TERMS, sigma_b=sb)
            )
    E = cov.shape[1]
    out[zero, np.arange(E), np.arange(E)] = [2 * rounding_variance(s) for s in sigma]
    return out


class FineModel:
    """The rounded covariance of the U=8 output of the analysis inputs."""

    def __init__(self, config, products):
        self.config = config
        self.products = products
        self.gains = upchan_gains(config, FINE_CHAIN)
        window = upchan_window(NUM_TAPS, U)
        self.span = len(window)
        self.corr = np.correlate(window, window, "full")  # A(k) at k + span - 1
        self.rho = fengine_autocorrelation(fengine_shape(config))

    def kernel(self, lags, m):
        """(G_u/U)² A(l − mU) exp(2πi c_u (l − mU)) [U, L]."""
        k = lags - m * U
        ok = np.abs(k) < self.span
        a = np.where(
            ok, self.corr[np.clip(k + self.span - 1, 0, len(self.corr) - 1)], 0
        )
        return (
            (self.gains / U)[:, None] ** 2
            * a[None, :]
            * np.exp(2j * np.pi * np.outer(centres(U), k))
        )

    def coarse_lags(self, sources, channel, seq, lags):
        """The covariance [L, E, E] of the inputs in `channel` at the coarse lags `lags`."""
        config, products = self.config, self.products
        subset = dict(config, frequency_channels=[channel])
        E = products.num_local
        cov = np.zeros((len(lags), E, E), complex)
        for src in sources:
            if src["snr"] == 0:
                continue
            cov += source_visibility(
                subset, src, products.dishes, lag=lags, seq=seq, bins=MODEL_BINS
            )[:, 0].reshape(len(lags), E, E)
        sigma2 = 2 * config["generate_voltage"]["noise_rms"] ** 2
        noise = [
            sigma2 * self.rho[abs(l)] if abs(l) < len(self.rho) else 0 for l in lags
        ]
        return cov + np.multiply.outer(noise, np.eye(E))

    def rounded(self, sources, channel, seq, max_lag=0):
        """The rounded covariance [U, 2 max_lag + 1, E, E] of the fine channels of `channel` at
        the fine lags -max_lag..max_lag."""
        reach = max_lag * U + self.span - 1
        lags = np.arange(-reach, reach + 1)
        cq = quantized_lags(self.coarse_lags(sources, channel, seq, lags), reach)
        cq = cq.reshape(len(lags), -1)
        E = self.products.num_local
        fine = np.array(
            [
                (self.kernel(lags, m) @ cq).reshape(U, E, E)
                for m in range(-max_lag, max_lag + 1)
            ]
        )  # [M, U, E, E]
        return np.array([quantized_lags(fine[:, u], max_lag) for u in range(U)])


def fine_models(config, var, products, starts, fm):
    """The fine model [bin, slot, product] of `fine_keys` for the bins at `starts`, as
    check_sky.bin_models with the rounded fine covariance at the bin boundaries."""
    sources = var["noise_sources"]
    S = value(config, "n2k_samples_per_data_set")
    S_fine = value(config, "n2k_U8_num_times")
    L = bin_length(config)
    n = L // S
    seqs = np.append(starts, starts[-1] + L)
    bounds = np.array(
        [
            np.concatenate(
                [fm.rounded(sources, c, seq)[:, 0] for c in GALACTIC_CHANNELS]
            )
            for seq in seqs
        ]
    )  # [S, slot, E, E]
    pos, _ = dish_positions(config)
    pos = np.tile(pos[products.dishes], (2, 1))  # [E, 3]
    nu = np.array([fine_frequency(config, c, u) for c, u in fine_keys(config)])
    site = array_site(config)
    models = []
    for k, start in enumerate(starts):
        drift = phase_centre_drift(config, start, L, S, site)
        u = (np.arange(n) + 0.5) / n
        frames = bounds[k][None] + u[:, None, None, None] * (bounds[k + 1] - bounds[k])
        m = frames[:, :, products.a, products.b]  # [n, slot, X]
        k_nu = 2 * math.pi * nu / C0
        shift = drift @ pos.T  # [n, E]
        r = shift[:, products.a] - shift[:, products.b]
        m = m * np.exp(-1j * zone_sign(config) * k_nu[None, :, None] * r[:, None, :])
        models.append(m.mean(axis=0) + truncation(m, frames, products, S_fine))
    return np.array(models)


def fine_errors(config, var, products, starts, fm):
    """The rounded fine covariance [slot, 2 FINE_LAGS + 1, E, E] at the middle of the run, for
    the errors (check_sky.statistic_variance)."""
    seq = int(starts[len(starts) // 2])
    return np.concatenate(
        [fm.rounded(var["noise_sources"], c, seq, FINE_LAGS) for c in GALACTIC_CHANNELS]
    )


def fine_samples(config):
    """The fine samples of an N2 bin."""
    S = value(config, "n2k_samples_per_data_set")
    return bin_length(config) // S * value(config, "n2k_U8_num_times")


################################################################################
# Spectra and fits


class Powers:
    """The source power P(θ) = c A + F G(ν0, σ) [slot] of the slots `keys` (coarse channel, fine
    index or 0) relative to 2 noise_rms², summed over the generator's bins and lines with the
    channel response H² (times |R_u|² for fine channels): A for a flat continuum in
    `cont_channels`, G for a Gaussian line of unit integrated flux in `line_channels`.
    """

    def __init__(self, config, keys, cont_channels, line_channels, fine=False):
        gen = config["generate_voltage"]
        response = line_responses(
            value(config, "num_samples_per_frame"),
            gen["fengine_num_taps"],
            gen.get("fengine_window", "hamming"),
            WOLA_SIZE,
        )
        weight = response.astype(np.float32).astype(float) ** 2
        weight = weight / (response**2).sum()
        delta = wola_frequencies()
        js = np.arange(-2, 3)
        A, W, NU = [], [], []
        for c, u in keys:
            w = weight * (np.abs(upchan_response(U, u, delta)) ** 2 if fine else 1)
            nu = np.abs(np.array([sky_frequency(config, c + j, delta) for j in js]))
            A.append((w * np.isin(c + js, cont_channels)[:, None]).sum())
            W.append((w * np.isin(c + js, line_channels)[:, None]).ravel())
            NU.append(nu.ravel())
        self.A, self.W, self.NU = np.array(A), np.array(W), np.array(NU)

    def __call__(self, theta):
        c, flux, centre, sigma = theta
        g = np.exp(-((self.NU - centre) ** 2) / (2 * sigma**2))
        return c * self.A + flux / (sigma * math.sqrt(2 * math.pi)) * (self.W * g).sum(
            axis=1
        )


def truth(lines, k, kind, galactic):
    """The injected (c, F, ν0, σ) of the redshifted or `galactic` line of run `kind`_k
    (F = 0 without lines, with the profile of `lines`)."""
    snr, centre, sigma, _ = lines[1 if galactic else 0]
    flux = snr * sigma * math.sqrt(2 * math.pi)
    return np.array(
        [CONTINUUM_SNR, 0.0 if kind == "continuum" else flux, centre, sigma]
    )


def gauss_newton(fun, x0, scale, label, iterations=40):
    """The x that minimizes |fun(x)|² from x0, and the covariance of x for unit errors."""
    x = np.array(x0, dtype=float)
    scale = np.asarray(scale, dtype=float)

    def jacobian(x):
        return np.array(
            [
                (fun(x + h * e) - fun(x - h * e)) / (2 * h)
                for h, e in zip(scale * 1e-3, np.eye(len(x)))
            ]
        ).T

    for _ in range(iterations):
        J = jacobian(x)
        step = np.linalg.lstsq(J, -fun(x), rcond=None)[0]
        x = x + step
        if np.all(np.abs(step) < 1e-7 * scale):
            break
    else:
        raise CheckFailed(f"{label}: the fit does not converge (step {step})")
    J = jacobian(x)
    return x, np.linalg.inv(J.T @ J)


class Statistic:
    """Per slot the statistic Re Σ W_ab V_ab, W = conj(u)/n on the same-polarization cross
    products, u the phase of the mean of `model` [bin, slot, X]; its variance per bin.
    """

    def __init__(self, products, model, covs, samples):
        sel = products.cross
        mean = model.mean(axis=0)
        u = mean / np.where(np.abs(mean) > 0, np.abs(mean), 1)
        self.weights = np.where(sel, u.conj(), 0) / sel.sum()  # [slot, X]
        self.var = np.array(
            [
                statistic_variance(
                    cov, group_weights(products, sel, u[f].conj()), samples
                )[0]
                for f, cov in enumerate(covs)
            ]
        )

    def __call__(self, vis):
        return (vis * self.weights).sum(axis=-1).real  # [..., slot]


class Mapping:
    """The statistic as a function of the source power P relative to that of the run with the
    lines, r = P / P_lines: the quadratic M0 + p r + q r² [bin, slot] through the models with
    the sources scaled by 0, 1 and 2, used from a run's own model at its r (`at`)."""

    def __init__(self, stat, models):
        m0, m1, m2 = (stat(m) for m in models)
        self.q = (m2 - 2 * m1 + m0) / 2
        self.p = m1 - m0 - self.q

    def at(self, stat, model, r0):
        """The statistic g(r, k) of bin k from `model` [bin, slot, X] of the sources with r0
        [slot]: stat(model) + (p + 2 q r0) (r − r0) + q (r − r0)²."""
        m = stat(model)

        def g(r, k):
            x = r - r0
            return m[k] + (self.p[k] + 2 * self.q[k] * r0) * x + self.q[k] * x * x

        return g


def fit_bins(d, stat, g, powers, reference, theta0, free, label):
    """Per bin the fit of the parameters `free` (indices into θ = (c, F, ν0, σ)) to the
    statistics d [bin, slot] with the model g(r, k) (`Mapping.at`), the others at theta0;
    [bin, free]."""
    p_ref = powers(reference)
    x0 = np.asarray(theta0, dtype=float)
    start = x0 * np.array([1.05, 0.95, 1, 0.9])
    start[2] += 0.2 * x0[3]
    if x0[1] == 0:
        start[1] = 0.1 * reference[1]
    scale = np.array(
        [0.01, 0.01 * reference[1], 0.01 * reference[3], 0.01 * reference[3]]
    )
    fits = []
    for k in range(d.shape[0]):

        def residual(x):
            theta = x0.copy()
            theta[free] = x
            return (d[k] - g(powers(theta) / p_ref, k)) / np.sqrt(stat.var)

        x, _ = gauss_newton(residual, start[free], scale[free], f"{label} bin {k}")
        fits.append(x)
    return np.array(fits)


PARAMS = [
    ("c", 1.0, ""),
    ("F", 1e-6, " MHz"),
    ("ν0", 1e-3, " kHz"),
    ("σ", 1e-3, " kHz"),
]


def add_fit(verdict, label, fits, theta, free):
    """Adds the mean fitted parameters minus the injected ones, with the scatter over bins."""
    for i, f in enumerate(free):
        name, scale, unit = PARAMS[f]
        mean, error, _ = mean_z(fits[:, i] - theta[f])
        verdict.add(
            f"{label} {name} − injected", mean, error, len(fits) - 1, scale, unit
        )


################################################################################
# Checks


def check(runs):
    if next(iter(runs)).startswith("gradient"):
        return check_gradient(runs)
    return check_place(runs)


def label_errors(config, loaded, results):
    """A missing band-edge channel and fine bins a frame late must be refused."""
    coarse, fine = loaded["coarse"], loaded["fine"]
    edge = value(config, "frequency_channels")[0]
    first = next(iter(coarse))
    wrong = dict(coarse)
    wrong[first] = {k: v for k, v in coarse[first].items() if k[0] != edge}
    errors = {f"a missing channel {edge}": (wrong, fine)}
    if fine is not None:
        late = {s + value(config, "num_times"): e for s, e in fine.items()}
        errors["the fine bins a frame late"] = (coarse, late)
    for label, (c, f) in errors.items():
        try:
            common_bins(config, c, f)
        except CheckFailed:
            results.append(f"{label} is refused")
            continue
        raise CheckFailed(f"{label} is not detected")


def residual_summary(verdict, start, label):
    t = [abs(v[1]) for v in verdict.values[start:]]
    return f"{label}: {len(t)} residuals, largest {max(t):.2f}σ"


def check_place(runs):
    verdict = Verdict()
    results = []
    names = list(runs)
    k = int(names[0].split("_")[1])
    config = runs[names[0]][2]
    products = Products(config)
    loaded = {}
    for name, (out_dir, var, cfg) in runs.items():
        loaded[name.split("_")[0]] = load(out_dir, var, cfg, products)
    starts = loaded["lines"]["starts"]
    for kind in KINDS:
        require(
            np.array_equal(loaded[kind]["starts"], starts),
            f"{kind}: bins differ from the lines run",
        )
    var = {kind: runs[f"{kind}_{k}"][1] for kind in KINDS}
    channels = test_channels(config)
    fine = has_fine(config)
    results.append(
        f"{len(starts)} bins of {bin_length(config)} samples from {starts[0]}, "
        f"{len(products.index)} products, {len(channels)} coarse and "
        f"{len(fine_keys(config))} fine channels"
    )
    label_errors(config, loaded["lines"], results)

    def scaled(v, alpha):
        return dict(
            v,
            noise_sources=[dict(s, snr=alpha * s["snr"]) for s in v["noise_sources"]],
        )

    # Coarse models: the runs, and the lines run with the sources scaled by 0 and 2
    per_bin = effective_samples(config)
    coarse = {
        kind: bin_models(config, var[kind], products, starts, channels=channels)
        for kind in KINDS
    }
    scaled_coarse = [
        bin_models(
            config, scaled(var["lines"], a), products, starts, channels=channels
        )[0]
        for a in (0, 2)
    ]
    for kind in KINDS:
        begin = len(verdict.values)
        model, rounded = coarse[kind]
        for f, channel in enumerate(channels):
            residual_checks(
                verdict,
                f"{kind} {channel}",
                loaded[kind]["data"],
                model,
                rounded,
                per_bin,
                products,
                f,
                quiet=True,
            )
        results.append(residual_summary(verdict, begin, f"{kind} coarse"))

    # Fine models
    if fine:
        fm = FineModel(config, products)
        fine_model = {
            kind: fine_models(config, var[kind], products, starts, fm) for kind in KINDS
        }
        fine_cov = {
            kind: fine_errors(config, var[kind], products, starts, fm) for kind in KINDS
        }
        scaled_fine = [
            fine_models(config, scaled(var["lines"], a), products, starts, fm)
            for a in (0, 2)
        ]
        samples = fine_samples(config)
        for kind in KINDS:
            begin = len(verdict.values)
            for f, (c, u) in enumerate(fine_keys(config)):
                residual_checks(
                    verdict,
                    f"{kind} {c}/{u}",
                    loaded[kind]["fine_data"],
                    fine_model[kind],
                    fine_cov[kind][None],
                    samples,
                    products,
                    f,
                    quiet=True,
                )
            results.append(residual_summary(verdict, begin, f"{kind} fine"))

    # Line fits
    lines = {kind: place_lines(config, kind, k) for kind in KINDS}
    all_free, cont_free = [0, 1, 2, 3], [0, 1]
    groups = [
        (
            "redshifted",
            [channels.index(c) for c in redshift_channels(config)],
            False,
            {"lines": all_free, "alt": all_free, "continuum": cont_free},
        )
    ]
    if galactic_channels(config):
        groups.append(
            (
                "Galactic coarse",
                [channels.index(c) for c in GALACTIC_CHANNELS],
                True,
                {"lines": cont_free, "alt": cont_free, "continuum": cont_free},
            )
        )
    fitted = {}
    for label, slots, galactic, free in groups:
        keys = [(channels[f], 0) for f in slots]
        line_channels = GALACTIC_CHANNELS if galactic else redshift_channels(config)
        powers = Powers(config, keys, channels, line_channels)
        model, rounded = coarse["lines"]
        stat = Statistic(
            products,
            model[:, slots],
            rounded[:, slots].mean(axis=0),
            per_bin,
        )
        mapping = Mapping(
            stat,
            [scaled_coarse[0][:, slots], model[:, slots], scaled_coarse[1][:, slots]],
        )
        fitted[label] = fit_group(
            verdict,
            results,
            label,
            {kind: loaded[kind]["data"][:, slots] for kind in KINDS},
            {kind: coarse[kind][0][:, slots] for kind in KINDS},
            stat,
            mapping,
            powers,
            lines,
            k,
            galactic,
            free,
        )
        fitted[label + " parts"] = (powers, stat, fitted[label][1])
    if fine:
        keys = fine_keys(config)
        powers = Powers(config, keys, channels, GALACTIC_CHANNELS, fine=True)
        stat = Statistic(
            products, fine_model["lines"], fine_cov["lines"], fine_samples(config)
        )
        mapping = Mapping(stat, [scaled_fine[0], fine_model["lines"], scaled_fine[1]])
        fits, _ = fit_group(
            verdict,
            results,
            "Galactic fine",
            {kind: loaded[kind]["fine_data"] for kind in KINDS},
            fine_model,
            stat,
            mapping,
            powers,
            lines,
            k,
            True,
            {"lines": all_free, "alt": [0, 1, 2], "continuum": cont_free},
        )
        coarse_from_fine(
            verdict,
            results,
            fits,
            fitted["Galactic coarse parts"],
            {kind: loaded[kind]["data"] for kind in KINDS},
            [channels.index(c) for c in GALACTIC_CHANNELS],
            lines,
            k,
        )

    # Deliberate errors in the data
    num = len(verdict.values)
    data = loaded["lines"]["data"]
    model, rounded = coarse["lines"]
    f0 = channels.index(min(redshift_channels(config), key=lambda c: abs(c - 3072.5)))
    if is_chime(config):
        f0 = channels.index(512)
    sel = products.cross | products.xpol
    wrong = data[:, f0].copy()
    wrong[:, sel] = wrong[:, sel].conj()
    require(
        caught(
            wrong - model[:, f0], products, sel, num, rounded[:, f0].mean(0), per_bin
        ),
        "conjugated visibilities are not detected",
    )
    results.append(f"conjugated visibilities in {channels[f0]} fail")
    keys = [(c, 0) for c in channels]
    pair = swapped_pair(model, keys, products)
    require(
        swap_caught(data, model, pair, products, num, rounded.mean(axis=0), per_bin),
        "swapped coarse planes are not detected",
    )
    results.append(f"swapped planes {channels[pair[0]]} and {channels[pair[1]]} fail")
    if fine:
        keys = fine_keys(config)
        pair = swapped_pair(fine_model["lines"], keys, products)
        require(
            swap_caught(
                loaded["lines"]["fine_data"],
                fine_model["lines"],
                pair,
                products,
                num,
                fine_cov["lines"],
                fine_samples(config),
            ),
            "swapped fine planes are not detected",
        )
        (c0, u0), (c1, u1) = keys[pair[0]], keys[pair[1]]
        results.append(f"swapped fine planes {c0}/{u0} and {c1}/{u1} fail")
    return finish(verdict, results)


def swapped_pair(model, keys, products):
    """The neighbouring slots (fine indices u, u + 1 of a coarse channel, or the last of a coarse
    channel c and the first of c + 1) whose models [bin, slot, X] differ most on the cross
    products."""
    pairs = [
        (f, f + 1)
        for f in range(len(keys) - 1)
        if keys[f + 1] in [(keys[f][0], keys[f][1] + 1), (keys[f][0] + 1, 0)]
    ]
    mean = model.mean(axis=0)[:, products.cross]
    return max(pairs, key=lambda p: np.abs(mean[p[0]] - mean[p[1]]).mean())


def swap_caught(data, model, pair, products, num, covs, samples):
    """Whether the data [bin, slot, X] with the slots `pair` swapped fail in either slot."""
    return any(
        caught(
            data[:, other] - model[:, f],
            products,
            products.cross,
            num,
            covs[f],
            samples,
        )
        for f, other in [pair, pair[::-1]]
    )


def fit_group(
    verdict,
    results,
    label,
    data,
    models,
    stat,
    mapping,
    powers,
    lines,
    k,
    galactic,
    free,
):
    """The fits of every run of a place to the statistics of `data` {kind: [bin, slot, X]},
    each with the mapping from its own model in `models` {kind: [bin, slot, X]}; the fits and
    those mappings {kind: g}."""
    reference = truth(lines["lines"], k, "lines", galactic)
    p_ref = powers(reference)
    fits, maps = {}, {}
    for kind in KINDS:
        theta = truth(lines[kind] or lines["lines"], k, kind, galactic)
        g = mapping.at(stat, models[kind], powers(theta) / p_ref)
        maps[kind] = g
        d = stat(data[kind])
        fits[kind] = fit_bins(
            d, stat, g, powers, reference, theta, free[kind], f"{label} {kind}"
        )
        add_fit(verdict, f"{label} {kind}", fits[kind], theta, free[kind])
        if free[kind] == [0, 1] and kind != "continuum":
            # The power per channel after the fit with the injected profile
            residual = np.array(
                [
                    d[b] - g(powers(np.r_[fits[kind][b], theta[2:]]) / p_ref, b)
                    for b in range(d.shape[0])
                ]
            )
            for i in range(d.shape[1]):
                mean, error, _ = mean_z(residual[:, i])
                verdict.add(
                    f"{label} {kind} slot {i} after the fit",
                    mean,
                    error,
                    d.shape[0] - 1,
                    unit=" LSB²",
                    quiet=True,
                )
    lines_fit = fits["lines"]
    results.append(
        f"{label}: lines run "
        + ", ".join(
            f"{PARAMS[f][0]} {lines_fit[:, i].mean() * PARAMS[f][1]:.5g}{PARAMS[f][2]}"
            for i, f in enumerate(free["lines"])
        )
    )
    # The 10 % wider line at the same flux
    if label == "redshifted":
        width = fits["alt"][:, 3] / fits["lines"][:, 3]
        mean, error, t = mean_z(width - 1)
        verdict.add(
            f"{label} σ(alt) / σ(lines) − {WIDER}",
            mean + 1 - WIDER,
            error,
            len(width) - 1,
        )
        threshold = verdict.threshold(len(width) - 1)
        require(
            abs(t) > threshold,
            f"{label}: a {WIDER - 1:.0%} wider line is not distinguished ({t:.1f}σ)",
        )
        results.append(f"{label}: the {WIDER - 1:.0%} wider line differs at {t:.0f}σ")
        mean, error, _ = mean_z(fits["alt"][:, 1] / fits["lines"][:, 1] - 1)
        verdict.add(f"{label} F(alt) / F(lines) − 1", mean, error, len(width) - 1)
    # The line scale from the differences of the line and continuum runs
    d_lines, d_cont = stat(data["lines"]), stat(data["continuum"])
    dm = stat(models["lines"]) - stat(models["continuum"])  # [bin, slot]
    w = 1 / stat.var
    a = np.sum(w * (d_lines - d_cont) * dm, axis=1) / np.sum(w * dm * dm, axis=1)
    mean, error, t = mean_z(a)
    verdict.add(f"{label} line scale a − 1", mean - 1, error, len(a) - 1)
    require(
        abs(t) > verdict.threshold(len(a) - 1),
        f"{label}: the prediction without lines (a = 0) is not excluded ({t:.1f}σ)",
    )
    results.append(f"{label}: a = {mean:.4f} ± {error:.4f}; a = 0 fails at {t:.0f}σ")
    return fits, maps


def coarse_from_fine(verdict, results, fits, parts, data, slots, lines, k):
    """The coarse Galactic statistics predicted from the fine fits of each run with lines."""
    powers, stat, maps = parts
    p_ref = powers(truth(lines["lines"], k, "lines", True))
    worst = 0.0
    for kind in ["lines", "alt"]:
        theta = truth(lines[kind], k, kind, True)
        free = [0, 1, 2, 3] if kind == "lines" else [0, 1, 2]
        d = stat(data[kind][:, slots])
        predicted = []
        for b, x in enumerate(fits[kind]):
            t = theta.copy()
            t[free] = x
            predicted.append(maps[kind](powers(t) / p_ref, b))
        diff = d - np.array(predicted)
        for i, c in enumerate(GALACTIC_CHANNELS):
            mean, error, z = mean_z(diff[:, i])
            verdict.add(
                f"{kind} {c} from the fine fit", mean, error, len(diff) - 1, quiet=True
            )
            worst = max(worst, abs(z))
    results.append(f"coarse 7269–7276 from the fine fits: largest {worst:.2f}σ")


################################################################################
# Velocity gradient


def cloud_statistics(config, products, vis, starts):
    """Per bin and fine slot the flux F at the cloud's centre and its offset along the cloud
    D / F (degrees), and the flux at the offset component, from the short products."""
    short = products.cross & (products.length < SHORT_BASELINE)
    pos, _ = dish_positions(config)
    pos = np.tile(pos[products.dishes], (2, 1))
    nu = np.array([fine_frequency(config, c, u) for c, u in fine_keys(config)])
    seq = int(starts[len(starts) // 2])
    site = array_site(config)
    axis, _ = cloud_axes()
    directions, *_ = cloud_layout()

    def phases(n):
        ra, dec = cirs_position(config, n, transit_seq(config), site)
        now = grid_track(config, ra, dec, [seq], site)[0]
        tau = geometric_delay(config, direction_vector(now), pos)
        return np.exp(-2j * np.pi * np.outer(nu, tau[products.a] - tau[products.b]))

    centre = np.asarray(POINT)
    u_c = phases(centre)  # [slot, X]
    eps = 1e-4
    beta = (
        np.angle(phases(centre + eps * axis) * u_c.conj())
        - np.angle(phases(centre - eps * axis) * u_c.conj())
    ) / (
        2 * math.degrees(eps)
    )  # per degree
    u_o = phases(directions[-1])
    n = short.sum()
    flux = (vis * u_c.conj())[..., short].real.sum(axis=-1) / n
    moment = (vis * u_c.conj())[..., short].imag * beta[:, short]
    offset = moment.sum(axis=-1) / (beta[:, short] ** 2).sum(axis=-1)
    flux_o = (vis * u_o.conj())[..., short].real.sum(axis=-1) / n
    return flux, offset / np.where(flux != 0, flux, 1), flux_o


def slopes(offset, flux, v):
    """The weighted slope (degrees per km/s) of the offset against velocity per bin, over the
    fine slots within SLOPE_KMS of zero."""
    use = np.abs(v) <= SLOPE_KMS
    out = []
    for o, f in zip(offset[:, use], flux[:, use]):
        w = f**2
        vm = np.sum(w * v[use]) / w.sum()
        om = np.sum(w * o) / w.sum()
        out.append(
            np.sum(w * (v[use] - vm) * (o - om)) / np.sum(w * (v[use] - vm) ** 2)
        )
    return np.array(out)


def check_gradient(runs):
    verdict = Verdict()
    results = []
    for name, (out_dir, var, config) in runs.items():
        side = name.split("_")[1]
        products = Products(config)
        loaded = load(out_dir, var, config, products)
        starts = loaded["starts"]
        fm = FineModel(config, products)
        model = fine_models(config, var, products, starts, fm)
        reversed_var = dict(
            var,
            noise_sources=gradient_sources(config, var["first_fpga_seq_num"], True),
        )
        reversed_model = fine_models(config, reversed_var, products, starts, fm)
        cov = fine_errors(config, var, products, starts, fm)
        data = loaded["fine_data"]
        begin = len(verdict.values)
        for f, (c, u) in enumerate(fine_keys(config)):
            residual_checks(
                verdict,
                f"{side} {c}/{u}",
                data,
                model,
                cov[None],
                fine_samples(config),
                products,
                f,
                quiet=True,
            )
        results.append(residual_summary(verdict, begin, f"{side} fine"))
        v = np.array(
            [frequency_kms(fine_frequency(config, c, u)) for c, u in fine_keys(config)]
        )
        stats = {
            label: cloud_statistics(config, products, x, starts)
            for label, x in [
                ("data", data),
                ("model", model),
                ("reversed", reversed_model),
            ]
        }
        s = {label: slopes(o, f, v) for label, (f, o, _) in stats.items()}
        mean, error, _ = mean_z(s["data"] - s["model"])
        verdict.add(
            f"{side} slope − model", mean, error, len(starts) - 1, 1e3, " mdeg/(km/s)"
        )
        _, _, t = mean_z(s["data"] - s["reversed"])
        threshold = verdict.threshold(len(starts) - 1)
        require(
            abs(t) > threshold,
            f"{side}: the reversed gradient is not excluded ({t:.1f}σ)",
        )
        results.append(
            f"{side}: offset slope {s['data'].mean() * 1e3:+.3f} mdeg/(km/s) (model "
            f"{s['model'].mean() * 1e3:+.3f}, reversed {s['reversed'].mean() * 1e3:+.3f}, "
            f"which fails at {t:.0f}σ)"
        )
        cloud = np.abs(v) <= 25
        offset = (v > 25) & (v <= 75)
        for label, sel, i in [("cloud", cloud, 0), ("offset component", offset, 2)]:
            x = stats["data"][i][:, sel].sum(axis=1)
            m = stats["model"][i][:, sel].sum(axis=1)
            mean, error, _ = mean_z(x / m - 1)
            verdict.add(f"{side} {label} flux / model − 1", mean, error, len(x) - 1)

        # Deliberate error: conjugated visibilities
        f = int(np.argmax(np.abs(model.mean(0)[:, products.cross]).mean(axis=1)))
        sel = products.cross | products.xpol
        wrong = data[:, f].copy()
        wrong[:, sel] = wrong[:, sel].conj()
        require(
            caught(
                wrong - model[:, f],
                products,
                sel,
                len(verdict.values),
                cov[f],
                fine_samples(config),
            ),
            f"{side}: conjugated fine visibilities are not detected",
        )
        results.append(f"{side}: conjugated visibilities in fine slot {f} fail")
    return finish(verdict, results)
