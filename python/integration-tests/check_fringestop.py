"""T15 fringe stopping and drift: the N2 bins of drifting sources must equal the model
visibilities of their correlation frames, rotated by the fringe-stopping phases and averaged; a
BB tracking beam must keep the power of the source it tracks, and fixed BB beams and FRB2 beams
must see it drift through their response.

Input: complex Gaussian noise of `NOISE` LSB per component without repetition and two weak tones
on `track`s that follow fixed CIRS positions (kit.cirs_position, kit.grid_track, with the site
`origin_itrs_lat_deg`, `origin_itrs_lon_deg`, the array centre): A on polarization 0, at the
middle of the run on an FRB2 beam 0.01 north of zenith (the phase centre); B on polarization 1,
far from it. RFI excision is off. The run starts 3 alignment steps before a boundary of
240-frame bins.

Variants:
- `fs`: fringe stopping on, bins of 24 frames (every 10th written); BB with a tracking beam on A
  and fixed beams on a line through its path; FRB2.
- `fs_long`: bins of 240 frames, in which the fringe rotation is large: a wrong sign or a
  doubled rotation loses up to all of the amplitude on the longest baselines.
- `nofs`: fringe stopping off, bins of 240 frames.
- `rest`: as `nofs`, with fringe stopping switched on by a POST to /fringestop_enabled
  (`fringestop_updatable_config`) halfway through the preceding bin. Check the flag and the
  rotation in the visibilities from bin `SWITCH_BIN`.
- `site` (CHIME): as `fs_long` with the telescope site keys of config/fengine (`inst_lat`,
  `inst_long`) instead of those of the test copy.

N2 model. Element e = p D + d carries the tone coefficient c_e(t) (kit.tone_coefficient at the
track direction, linear within a frame as the generator makes it) times the int4 tone gain β
(kit.tone_gain). N2Accumulate multiplies the correlation frame centred at t by the
fringe-stopping phases and sums; with P_e(t) = exp(−i s z k r_e·(n(t) − n0)), z = kit.zone_sign,
n(t) the direction at t of the CIRS point at the phase centre n0 (zenith) at the bin centre
(kit.grid_track), k = 2π ν / c at the channel centre, the bin is

    M_ab = (1/n) Σ_i ⟨Y_a Y_b*⟩_i,   Y_e = β c_e P_e,

the average over the n frames i of the bin, by 2-point Gauss-Legendre within each frame. s = +1
cancels the drift of V_ab ∝ exp(i z k r_ab·n) (T2: V_ab = E_a conj(E_b)); s = −1 doubles it; s = 0
is no rotation. With rotation, N2Accumulate adds the rotated floats of each pair of frames into
int32 (T6), which truncates towards zero: −½ E[sign(S_j)] per component after pair j,
S_j ~ N(m_j, j σ_p²) the running sum, σ_p² = S V_aa V_bb for frames of S samples. For a weak
source E[sign] = √(2/π) m_j / (√j σ_p), so the bias is Σ_i h_i ⟨Y_a Y_b*⟩_i with
h_i = −√(S / 2π) H_j / (N √(V_aa V_bb)), H_j = Σ_{k>=j} k^(-1/2) over the pairs, N the samples
of the bin. The check requires the source to be weak enough that the erf is linear (x <= 0.35).

Checks: per bin and frequency the least-squares complex gain Σ w M* V̂ / Σ w |M|² with
w = 2N / (V̂_aa V̂_bb) (white noise: Var V̂_ab = V_aa V_bb / 2N per component), over the
same-polarization cross products of each polarization (one source each) in quartiles of the
drift phase k |r_ab·Δn| over a bin. The gains of the bins with fringe stopping (by their
`fringestop_enabled`) and of those without are averaged over bins and frequencies, with errors
from their weighted scatter. The expected model (s = +1, or s = 0 without fringe stopping) must
give gains 1 within kit.sigma_threshold; each alternative must be excluded where the expected
model predicts that it would be (by twice the threshold). `rest` also checks the switch bin and
reports the best model per bin; `site` adds the alternatives at latitude and longitude 0.

BB (`fs`): the coherent tone power in polarization 0 of every written BB frame and beam, averaged
over frequencies, against (β_out t)² with t = G β a |Σ_d exp(2πi (ν_c n_b − ν n_A)·r_d / c)|,
G = bb_gain / sqrt(D), ν_c the channel centre (calcBBPhase), n_b the beam position (the
tracking beam at kit.grid_track for the centre of its phase lifetime), β_out the tone gain of
the output rounding for the beam noise G² D Var(Q). The written tracking beam positions must
equal kit.grid_track (T0).

FRB2 (`fs`): in the fine channel of tone A in every coarse channel, the mean of each written
frame in the FRB2 beams of A's row around its path against A R_A + B R_B + N, R the steered beam
(kit.frb2_response) at a tone's direction at the frame centre, A, B and N fitted per fine
channel (B shares A's slot without upchannelization, where its grating lobes reach A's row).

See docs/integration-tests/T15-fringe-stop.md.
"""

import math
import os
import re

import h5py
import numpy as np

from check_beamshape import pooled_errors
from check_inputs import rounding_variance
from check_upchan import pass_rule
from kit import (
    C0,
    CheckFailed,
    cirs_position,
    decode_bb,
    dish_positions,
    n2_inputs,
    fine_channels,
    frame_files,
    frame_seq_nums,
    frb2_beam_positions,
    frb2_frequencies,
    frb2_response,
    grid_track,
    has_bb,
    output_alignment,
    read_frame,
    read_output,
    require,
    sigma_threshold,
    sky_frequency,
    telescope_site,
    tone_coefficient,
    tone_gain,
    track_direction,
    value,
    zone_sign,
)

NOISE = 2.8  # LSB per component
# LSB per input, by telescope: the truncation stays linear (x <= 0.32 in 240-frame bins), BB
# well below saturation
AMPLITUDE = {"CHORDTelescope": 0.06, "CHIMETelescope": 0.05}
DELTA = {"A": 0.3, "B": -0.3}  # tone offsets in channel widths
B_DIRECTION = (0.25, -0.2)  # B at the middle of the run
A_NORTH = 0.01  # A's row: the FRB2 row nearest this n_y
LONG = 240  # frames per bin of the long bins
BINS = {"fs": 180, "fs_long": 12, "nofs": 8, "rest": 10, "site": 8}
SUBINTEGRATIONS = {"fs": 24}  # default LONG
FS_N2_DECIMATION = 10  # `fs`: every 10th bin is written
SWITCH_BIN = 5  # `rest`
BB_DECIMATION = 120  # `fs`: one BB frame in 120 (5 s)
FRB2_WRITTEN = 6  # `fs`: FRB2 frames written, evenly over the run
FRB2_CUT = 4  # FRB2 beams beyond A's path on either side
NUM_GROUPS = 4  # quartiles of the drift phase
LINEAR_LIMIT = 0.35


def variants(config):
    names = ["fs", "fs_long", "nofs", "rest"]
    return names + ["site"] * (config["telescope"]["name"] == "CHIMETelescope")


################################################################################
# Geometry and inputs


def array_site(config):
    """The array centre (`origin_itrs_lat_deg`, `origin_itrs_lon_deg`), where the telescope
    should be; CHIMETelescope reads `inst_lat` and `inst_long` (kit.telescope_site)."""
    tel = config["telescope"]
    return tel["origin_itrs_lat_deg"], tel["origin_itrs_lon_deg"]


def frame_length(config):
    return value(config, "num_times")


def first_seq(config):
    """3 alignment steps before a boundary of LONG-frame bins near 2**33."""
    step = math.lcm(frame_length(config), output_alignment(config))
    long_bin = LONG * value(config, "n2k_samples_per_data_set")
    return -(-(2**33) // long_bin) * long_bin - 3 * step


def bin_length(config, variant):
    return SUBINTEGRATIONS.get(variant, LONG) * value(
        config, "n2k_samples_per_data_set"
    )


def first_bin(config):
    return first_seq(config) + 3 * math.lcm(
        frame_length(config), output_alignment(config)
    )


def run_length(config, variant):
    return BINS[variant] * bin_length(config, variant)


def a_position(config):
    """A at the middle of the run: on the FRB2 beam nearest (0, A_NORTH)."""
    beams = frb2_beam_positions(config)
    return [float(v) for v in beams[np.argmin(np.hypot(*(beams - [0, A_NORTH]).T))]]


def source_positions(config, variant):
    """The CIRS RA and Dec (degrees) of A and B: at `a_position` and `B_DIRECTION` at the middle
    of the run."""
    mid = first_bin(config) + run_length(config, variant) // 2
    site = array_site(config)
    return {
        "A": cirs_position(config, a_position(config), mid, site),
        "B": cirs_position(config, B_DIRECTION, mid, site),
    }


def sources(config, variant):
    T = frame_length(config)
    seq0 = first_seq(config)
    seqs = np.arange(
        seq0, first_bin(config) + run_length(config, variant) + 200 * T, 100 * T
    )
    out = []
    for name, pol in [("A", [1, 0]), ("B", [0, 1])]:
        ra, dec = source_positions(config, variant)[name]
        track = grid_track(config, ra, dec, seqs, array_site(config))
        out.append(
            {
                "amplitude": AMPLITUDE[config["telescope"]["name"]],
                "track": [
                    [int(s), float(x), float(y)] for s, (x, y) in zip(seqs, track)
                ],
                "tone_cycles_per_frame": round(DELTA[name] * T),
                "pol": pol,
            }
        )
    return out


def bb_layout(config, variant):
    """Fixed BB beams on A's row across the span of its path and two beam widths at the highest
    frequency on either side, and a tracking beam on A."""
    pos, exists = dish_positions(config)
    nu = np.abs(sky_frequency(config, value(config, "frequency_channels"))).max()
    width = C0 / nu / np.ptp(pos[exists, 0])
    ra, dec = source_positions(config, variant)["A"]
    seqs = first_bin(config) + np.array([0, run_length(config, variant)])
    path = grid_track(config, ra, dec, seqs, array_site(config))
    lo, hi = path[:, 0].min() - 2 * width, path[:, 0].max() + 2 * width
    num_fixed = value(config, "bb_num_beams") - 1
    y = a_position(config)[1]
    fixed = [
        {
            "id": b,
            "x_dir_grid": float(lo + (hi - lo) * b / (num_fixed - 1)),
            "y_dir_grid": y,
        }
        for b in range(num_fixed)
    ]
    tracking = [{"id": 1000, "ra_cirs_deg": ra, "dec_cirs_deg": dec}]
    return fixed, tracking


def production_site():
    """`inst_lat` and `inst_long` of config/fengine/include/fengine_chime.j2, or None."""
    path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "config",
        "fengine",
        "include",
        "fengine_chime.j2",
    )
    text = open(path).read()
    keys = [
        re.search(rf"^\s*{k}:\s*([-+0-9.eE]+)", text, re.M)
        for k in ["inst_lat", "inst_long"]
    ]
    return [float(k.group(1)) for k in keys] if all(keys) else None


def variables(tel, config, variant):
    T = frame_length(config)
    F = value(config, "num_frequencies")
    num_bins = BINS[variant]
    var = {
        "t15_variant": variant,
        "first_fpga_seq_num": first_seq(config),
        "input_kind": "sky",
        "noise_rms": NOISE,
        "noise_period_frames": 0,
        "sources": sources(config, variant),
        "rfi_excision_enabled": False,
        "do_fringestop": variant not in ["nofs", "rest"],
        "n2_num_subintegrations_per_bin": SUBINTEGRATIONS.get(variant, LONG),
        "outputs": ["n2_vis"],
        "write_frames": {"n2_vis": num_bins * F},
    }
    if variant == "fs":
        var["write_decimation"] = {"n2_vis": [F, FS_N2_DECIMATION * F]}
        frames = run_length(config, variant) // T
        if has_bb(config):
            fixed, tracking = bb_layout(config, variant)
            var["bb_beam_layout"] = {"fixed_mode": "manual", "fixed_beams": fixed}
            var["bb_tracking_beams"] = tracking
            lifetime = value(config, "bb_phase_lifetime_in_samples") // T
            var["outputs"] += ["bb_beams", "bb_beam_positions"]
            var["write_frames"]["bb_beams"] = frames
            var["write_frames"]["bb_beam_positions"] = frames // lifetime
            var["write_decimation"]["bb_beams"] = [1, BB_DECIMATION]
        frb2_frames = frames * T // frb2_frame_length(config)
        var["outputs"].append("frb2_beams")
        var["write_frames"]["frb2_beams"] = frb2_frames
        var["write_decimation"]["frb2_beams"] = [1, frb2_frames // FRB2_WRITTEN]
    if variant == "rest":
        var["fringestop_rest"] = True
    if variant == "site":
        var["inst_site"] = production_site()
    return var


def posts(tel, config, variant):
    if variant != "rest":
        return []
    L = bin_length(config, variant)
    seq = first_bin(config) + SWITCH_BIN * L - L // 2
    dt_ns = round(
        1e9 * value(config, "num_samples_per_frame") / value(config, "adc_frequency")
    )
    t_ns = int(config["gps_time"]["frame0_nano"]) + seq * dt_ns
    return [(0, "/fringestop_enabled", {"enabled": True, "valid_at_time_ns": t_ns})]


def frb2_frame_length(config):
    return value(config, "frb_num_output_times") * value(
        config, "frb_downsampling_factor"
    )


################################################################################
# N2


class Elements:
    """The elements e = p D + d of existing dishes, their positions, and the same-polarization
    cross products a < b (N2 order) by polarization."""

    def __init__(self, config):
        pos, exists = dish_positions(config)
        D = len(exists)
        self.pos = np.tile(pos, (2, 1))  # [E, 3]
        on = np.tile(exists, 2)
        stations = n2_inputs(config)
        ia, ib = (stations[i] for i in np.triu_indices(len(stations)))
        self.index = np.nonzero(on[ia] & on[ib])[0]  # into the written products
        keep = on[ia] & on[ib]
        ia, ib = ia[keep], ib[keep]
        self.autos = np.full(2 * D, -1)
        self.autos[ia[ia == ib]] = np.nonzero(ia == ib)[0]
        same = (ia != ib) & (ia // D == ib // D)
        self.cross = np.nonzero(same)[0]  # into the kept products
        self.a, self.b = ia[same], ib[same]
        self.pol = self.a // D


def tone_gains(config, var):
    """The int4 tone gain β [E] of every element: each carries one tone."""
    D = value(config, "num_dishes")
    beta = np.zeros(2 * D)
    for src in var["sources"]:
        g = tone_gain(src["amplitude"], var["noise_rms"])[0]
        for p, w in enumerate(src["pol"]):
            if w:
                beta[p * D : (p + 1) * D] = g
    return beta


def boundary_coefficients(config, var, seqs):
    """The tone coefficients [S, F, E] of all sources at the frame boundaries `seqs`."""
    out = []
    for s in seqs:
        c = sum(
            tone_coefficient(
                config, dict(src, direction=track_direction(src["track"], s))
            )
            for src in var["sources"]
        )
        out.append(c.reshape(c.shape[0], -1))
    return np.array(out)


def phase_centre_drift(config, start, length, S, site):
    """Δn [n, 3] = n(t_i) − n0 at the centres t_i of the frames of the bin [start, start +
    length), n(t) the direction at t of the CIRS point at the phase centre n0 (zenith) at the
    bin centre."""
    ra, dec = cirs_position(config, [0, 0], start + length // 2, site)
    centres = start + S * np.arange(length // S) + S // 2
    n = grid_track(config, ra, dec, centres, site)
    return np.column_stack([n, np.sqrt(1 - (n**2).sum(axis=1)) - 1])


GAUSS = 0.5 + np.array([-1, 1]) / (2 * math.sqrt(3))  # 2-point Gauss-Legendre on [0, 1]


class BinModel:
    """The model visibilities of one bin for rotations s with the phase-centre drift at a
    site, with and without the truncation."""

    def __init__(self, config, var, elements, start, length, v0):
        S = value(config, "n2k_samples_per_data_set")
        n = length // S
        self.n = n
        bounds = boundary_coefficients(
            config, var, start + S * np.arange(n + 1)
        )  # [n+1, F, E]
        c = [bounds[:-1] + u * (bounds[1:] - bounds[:-1]) for u in GAUSS]
        self.c = np.stack(c, axis=1) * tone_gains(config, var)  # [n, q, F, E]
        self.nu = sky_frequency(config, value(config, "frequency_channels"))  # [F]
        self.pos = elements.pos
        self.zone_sign = zone_sign(config)
        self.config, self.start, self.length, self.S = config, start, length, S
        self.drift = {}
        # The truncation: h_i per frame i, of pair j = i // 2 + 1 of P pairs
        P = n // 2
        H = np.cumsum((1 / np.sqrt(np.arange(1, P + 1)))[::-1])[::-1]  # H_j, j = 1..P
        self.trunc = (
            -math.sqrt(S / (2 * math.pi)) * H[np.arange(n) // 2] / (length * v0)
        )
        self.v0 = v0

    def y(self, f, s, site):
        """Y [E, n q] = β c P for frequency f and rotation s."""
        c = self.c[:, :, f, :]  # [n, q, E]
        if s:
            if site not in self.drift:
                self.drift[site] = phase_centre_drift(
                    self.config, self.start, self.length, self.S, site
                )
            k = 2 * math.pi * self.nu[f] / C0
            p = np.exp(
                -1j * s * self.zone_sign * k * self.drift[site] @ self.pos.T
            )  # [n, E]
            c = c * p[:, None, :]
        return c.reshape(-1, c.shape[-1]).T

    def model(self, f, s, site, truncation=True):
        y = self.y(f, s, site)
        omega = np.full(self.n, 1 / self.n)
        if s and truncation:
            omega = omega + self.trunc
        omega = np.repeat(omega, len(GAUSS)) / len(GAUSS)
        return (y * omega) @ y.conj().T

    def linearity(self, f):
        """x = √N |M| / V_aa, the largest argument of the erf of the truncation at the end of
        the bin (|M| <= max |Y|²)."""
        return math.sqrt(self.length) * (np.abs(self.c[:, :, f]) ** 2).max() / self.v0


def drift_groups(config, elements, length, site):
    """The quartile [F, products] of the drift phase k |r_ab·Δn| over a bin, per polarization."""
    S = value(config, "n2k_samples_per_data_set")
    dn = phase_centre_drift(config, first_bin(config), length, S, site)
    span = dn[-1] - dn[0]
    nu = np.abs(sky_frequency(config, value(config, "frequency_channels")))
    r = elements.pos[elements.a] - elements.pos[elements.b]
    phase = np.outer(2 * np.pi * nu / C0, np.abs(r @ span))  # [F, X]
    groups = np.zeros(phase.shape, int)
    for p in range(2):
        sel = elements.pol == p
        edges = np.quantile(phase[:, sel], np.linspace(0, 1, NUM_GROUPS + 1)[1:-1])
        groups[:, sel] = p * NUM_GROUPS + np.searchsorted(edges, phase[:, sel])
    return groups, phase


def complex_bincount(index, weights, length):
    return np.bincount(index, weights.real, length) + 1j * np.bincount(
        index, weights.imag, length
    )


def read_bins(out_dir, config, variant):
    """The written N2 frame numbers and files, after checking that all frequencies of every
    written bin are there."""
    F = value(config, "num_frequencies")
    files = frame_files(out_dir, "n2_vis")
    frames = sorted(files)
    step = FS_N2_DECIMATION if variant == "fs" else 1
    expected = [
        k * step * F + f for k in range(BINS[variant] // step) for f in range(F)
    ]
    require(
        frames == expected,
        f"n2_vis: frames {frames[:4]}... written, expected all frequencies of every "
        f"{step}th bin",
    )
    return frames, files


def check_n2(out_dir, var, config, variant, results):
    F = value(config, "num_frequencies")
    channels = list(value(config, "frequency_channels"))
    L = bin_length(config, variant)
    elements = Elements(config)
    frames, files = read_bins(out_dir, config, variant)
    site = array_site(config)
    kotekan_site = telescope_site(config)
    rotations = [("+1", 1, site), ("-1", -1, site), ("0", 0, site)]
    if tuple(kotekan_site) != tuple(site):
        rotations += [("+1 at 0,0", 1, kotekan_site), ("-1 at 0,0", -1, kotekan_site)]
    groups, drift = drift_groups(config, elements, L, site)
    G = 2 * NUM_GROUPS
    step = FS_N2_DECIMATION if variant == "fs" else 1
    bins = []
    switch_num = np.zeros(BINS[variant])
    switch_den = np.zeros(BINS[variant])
    linearity = 0.0
    for k in range(0, BINS[variant], step):
        start = first_bin(config) + k * L
        vis, auto, attrs = [], [], []
        for f in range(F):
            with h5py.File(files[frames[k // step * F + f]], "r") as h5:
                a = dict(h5.attrs)
                v = h5["vis"][()][elements.index]
            attrs.append(a)
            v = v[:, 0].astype(np.float64) + 1j * v[:, 1]
            auto.append(v[elements.autos].real)
            vis.append(v[elements.cross])
        require(
            all(int(a["fpga_start_tick"]) == start for a in attrs)
            and all(int(a["frame_length_fpga_ticks"]) == L for a in attrs)
            and [int(a["freq_id"]) for a in attrs] == channels,
            f"n2_vis: bin {k} starts at {int(attrs[0]['fpga_start_tick'])}, expected {start}",
        )
        N = np.array([float(a["n_valid_fpga_ticks"]) for a in attrs])
        require(
            np.all(N == L) and all(int(a["n_rfi_fpga_ticks"]) == 0 for a in attrs),
            f"n2_vis: bin {k}: n_valid {N.min():.0f} to {N.max():.0f} of {L}, or RFI samples",
        )
        enabled = {bool(a["fringestop_enabled"]) for a in attrs}
        require(
            len(enabled) == 1,
            f"n2_vis: bin {k}: fringestop_enabled differs between frequencies",
        )
        enabled = enabled.pop()
        want = var["do_fringestop"] or (variant == "rest" and k >= SWITCH_BIN)
        require(
            enabled == want,
            f"n2_vis: bin {k} has fringestop_enabled {enabled}, expected {want}"
            + (
                f" (the POST applies from bin {SWITCH_BIN})"
                if variant == "rest"
                else ""
            ),
        )
        auto = np.array(auto)  # [F, E]
        v0 = float(auto.mean())
        model = BinModel(config, var, elements, start, L, v0)
        num = np.zeros((F, len(rotations) + 1, G), complex)
        den = np.zeros((F, len(rotations) + 1, G))
        cross = np.zeros((F, len(rotations) + 1, G), complex)
        chi2 = 0.0
        for f in range(F):
            w = 2 * N[f] / (auto[f, elements.a] * auto[f, elements.b])
            ms = []
            for s_label, s, s_site in rotations:
                m = model.model(f, s, s_site)
                ms.append(m[elements.a, elements.b])
            # The expected sign without the truncation
            ms.append(model.model(f, 1, site, truncation=False)[elements.a, elements.b])
            expect = ms[0] if enabled else ms[2]
            if variant == "rest":
                # Fit V = M_off + a (M_on - M_off) independently of the recorded flag.
                delta = ms[0] - ms[2]
                switch_num[k] += np.vdot(w * delta, vis[f] - ms[2]).real
                switch_den[k] += np.vdot(w * delta, delta).real
            for j, m in enumerate(ms):
                num[f, j] = complex_bincount(groups[f], w * m.conj() * vis[f], G)
                den[f, j] = np.bincount(groups[f], w * np.abs(m) ** 2, G)
                cross[f, j] = complex_bincount(groups[f], w * m.conj() * expect, G)
            chi2 += (w * np.abs(vis[f] - expect) ** 2).sum()
            linearity = max(linearity, model.linearity(f))
        bins.append(
            {
                "k": k,
                "enabled": enabled,
                "num": num,
                "den": den,
                "cross": cross,
                "chi2": chi2 / (2 * F * len(elements.a)),
            }
        )
    require(
        linearity <= LINEAR_LIMIT,
        f"model: the running N2 sums reach x = {linearity:.2f} > {LINEAR_LIMIT}, where the "
        "linear truncation model fails",
    )
    labels = [r[0] for r in rotations] + ["+1 without truncation"]
    failures = evaluate(bins, labels, results, linearity, drift, groups)
    if variant == "rest":
        results.append(check_switch(switch_num, switch_den))
    return failures


def check_switch(num, den):
    """Check the rotation in each bin and on each side of the REST update.
    Some arrays only resolve the change after combining several bins."""
    require(np.all(np.isfinite(den) & (den > 0)), "rest: no measurable rotation")
    before, after = slice(None, SWITCH_BIN), slice(SWITCH_BIN, None)
    num = np.append(num, [num[before].sum(), num[after].sum()])
    den = np.append(den, [den[before].sum(), den[after].sum()])
    expected = np.arange(len(num) - 2) >= SWITCH_BIN
    fraction = num / den
    z = np.abs(fraction - np.append(expected, [0, 1])) * np.sqrt(den)
    i = int(np.argmax(z))
    where = (
        f"bin {i}"
        if i < len(expected)
        else ("before" if i == len(expected) else "after")
    )
    require(
        z[i] <= sigma_threshold(len(z)),
        f"rest: {where} deviates by {z[i]:.1f}σ from a switch at bin {SWITCH_BIN}",
    )
    return (
        f"rest: rotation per bin {fraction[:-2].round(3).tolist()} "
        f"(± {max(1 / np.sqrt(den[:-2])):.3f} or less), "
        f"before bin {SWITCH_BIN} {fraction[-2]:.3f} ± {1 / math.sqrt(den[-2]):.3f}, "
        f"after {fraction[-1]:.3f} ± {1 / math.sqrt(den[-1]):.3f}"
    )


def set_gains(bins, j):
    """The gains [G] of model j over `bins` and frequencies, their errors per component from
    the weighted scatter of the gains per bin and frequency, and the gains that the expected
    model predicts for model j."""
    num = np.concatenate([b["num"][:, j] for b in bins])  # [n, G]
    den = np.concatenate([b["den"][:, j] for b in bins])
    cross = np.concatenate([b["cross"][:, j] for b in bins])
    require(
        ((den > 0).sum(axis=0) > 1).all(),
        "n2_vis: insufficient samples for a drift group",
    )
    g = num.sum(axis=0) / den.sum(axis=0)
    # Frequencies without products in a group have den = 0 and do not count
    per = num / np.where(den > 0, den, 1)
    n = (den > 0).sum(axis=0)
    var_re = (den**2 * (per.real - g.real) ** 2).sum(axis=0) / den.sum(axis=0) ** 2
    var_im = (den**2 * (per.imag - g.imag) ** 2).sum(axis=0) / den.sum(axis=0) ** 2
    sigma = np.sqrt((var_re + var_im) / 2 * n / (n - 1))
    white = 1 / np.sqrt(den.sum(axis=0))
    return g, sigma, cross.sum(axis=0) / den.sum(axis=0), white


def z_max(g, sigma):
    require(
        np.isfinite(sigma).all() and (sigma > 0).all(), "n2_vis: invalid gain error"
    )
    z = np.maximum(np.abs(g.real - 1), np.abs(g.imag)) / sigma
    return float(np.max(np.nan_to_num(z, nan=np.inf)))


def gain_text(g, sigma):
    return (
        ", ".join(f"{x.real:.4f}{x.imag:+.4f}i" for x in g)
        + f" (± {sigma.min():.4f} to {sigma.max():.4f})"
    )


def misfit(name, enabled, g, sigma, fits):
    """The failure message when the expected model does not fit, naming the model that does."""
    line = (
        f"{name}: the expected model deviates by {z_max(g, sigma):.1f}σ (gains "
        f"{gain_text(g, sigma)}); models that fit: {sorted(fits, key=fits.get) or 'none'}"
    )
    if not enabled or not fits:
        return line
    best = min(fits, key=fits.get)
    causes = []
    if best.startswith("-1"):
        causes.append(
            "N2 fringe stopping doubles the rotation instead of cancelling it: the "
            "fringe-stopped bins fit V_ab exp(i zone_sign k r_ab·(n(t) - n0)). "
            "N2Accumulate multiplies V_ab by exp(i(φ_a - φ_b)) with the phases of "
            "Telescope::fill_fringestop_phases_1d, which must be "
            "φ_e = -zone_sign k r_e·(n(t) - n0) for V_ab ∝ exp(i zone_sign k r_ab·n) (T2)"
        )
    if "0,0" in best:
        causes.append(
            "the telescope fringe-stops for latitude and longitude 0: CHIMETelescope reads "
            "its site from inst_lat and inst_long"
        )
    if best == "0":
        causes.append("the bins with fringestop_enabled are not rotated")
    return "; ".join(causes) + f" (s = {best} fits). " + line


def evaluate(bins, labels, results, linearity, drift, groups):
    """The pass rule for the expected model of each set of bins (with and without fringe
    stopping), the exclusion of the alternatives, and the report."""
    failures = []
    results.append(
        f"n2_vis: {len(bins)} bins; drift phase per bin up to {drift.max():.3f} rad, quartile "
        f"edges (pol 0) {np.quantile(drift[groups < NUM_GROUPS], [0.25, 0.5, 0.75]).round(4).tolist()}; "
        f"truncation linear (x <= {linearity:.3f}); χ²/dof of the expected model "
        f"{min(b['chi2'] for b in bins):.4f} to {max(b['chi2'] for b in bins):.4f}"
    )
    expected_index = {True: 0, False: 2}
    sets = {
        True: [b for b in bins if b["enabled"]],
        False: [b for b in bins if not b["enabled"]],
    }
    num_values = 2 * 2 * NUM_GROUPS * sum(bool(s) for s in sets.values())
    threshold = sigma_threshold(num_values)
    for enabled, members in sets.items():
        if not members:
            continue
        name = "with fringe stopping" if enabled else "without fringe stopping"
        e = expected_index[enabled]
        lines = []
        fits = {}
        excluded = []
        for j, label in enumerate(labels):
            if not enabled and (j != e and label.startswith("+1 without")):
                continue
            g, sigma, predicted, white = set_gains(members, j)
            z = z_max(g, sigma)
            z_pred = z_max(predicted, sigma)
            if z <= threshold:
                fits[label] = z
            if j == e:
                expected = (g, sigma)
                tag = "expected"
            elif z_pred <= 2 * threshold:
                tag = f"not resolved (predicted {z_pred:.1f}σ)"
            else:
                tag = f"predicted {z_pred:.1f}σ"
            lines.append(
                f"  s = {label}: largest deviation {z:.1f}σ [{tag}]; gains {gain_text(g, sigma)}; "
                f"errors / white-noise errors {np.median(sigma / white):.3f}"
            )
            if j != e and z_pred > 2 * threshold and z <= threshold:
                excluded.append(
                    f"{name}: model s = {label} fits ({z:.1f}σ), predicted to be excluded at "
                    f"{z_pred:.1f}σ"
                )
        if enabled:
            t_label = "+1 without truncation"
            g0, s0, p0, _ = set_gains(members, labels.index(t_label))
            shift = expected[0] - g0
            lines.append(
                f"  truncation: changes the gain by {shift.real.min():+.2e} to "
                f"{shift.real.max():+.2e} ({np.abs(shift.real / expected[1]).max():.1f}σ)"
            )
        results.append(
            f"n2_vis {name} ({len(members)} bins, threshold {threshold:.2f}σ for "
            f"{num_values} values):"
        )
        results += lines
        g, sigma = expected
        if z_max(g, sigma) > threshold:
            failures.append(misfit(name, enabled, g, sigma, fits))
        failures += excluded
    return failures


################################################################################
# BB


def check_bb(out_dir, var, config, results, points):
    T = frame_length(config)
    seq0 = var["first_fpga_seq_num"]
    channels = np.array(value(config, "frequency_channels"))
    fixed = var["bb_beam_layout"]["fixed_beams"]
    beam = var["bb_tracking_beams"][0]
    lifetime = value(config, "bb_phase_lifetime_in_samples")
    # The written positions: fixed as configured, tracking at kit.grid_track (T0)
    positions = read_output(out_dir, "bb_beam_positions")
    seqs = frame_seq_nums(positions)
    pos = positions.data.reshape(len(seqs), -1, 2).astype(float)
    model = grid_track(
        config, beam["ra_cirs_deg"], beam["dec_cirs_deg"], seqs + lifetime // 2
    )
    ulp = np.spacing(np.abs(model).astype(np.float32)).astype(float)
    worst = (np.abs(pos[:, len(fixed)] - model) / ulp).max()
    fixed_pos = np.array(
        [[b["x_dir_grid"], b["y_dir_grid"]] for b in fixed], np.float32
    )
    require(
        np.all(pos[:, : len(fixed)] == fixed_pos) and worst <= 1,
        f"bb_beam_positions: fixed beams as configured {np.all(pos[:, :len(fixed)] == fixed_pos)}, "
        f"tracking beam within {worst:.1f} float32 ulp of kit.grid_track",
    )
    source = var["sources"][0]
    k_tone = source["tone_cycles_per_frame"]
    dpos, exists = dish_positions(config)
    nu_c = sky_frequency(config, channels)
    nu_t = sky_frequency(config, channels, k_tone / T)
    gain = value(config, "bb_gain") / math.sqrt(exists.sum())
    beta = tone_gain(source["amplitude"], var["noise_rms"])[0]
    sigma_bb = gain * math.sqrt(exists.sum() * rounding_variance(var["noise_rms"]))
    # The output tone gain on a grid of tone amplitudes up to that of the on-source beam
    amps = np.linspace(0, 1.01 * gain * beta * source["amplitude"] * exists.sum(), 256)
    # At int8 resolution even the strongest tone is more than ten sigma from clipping.
    int8 = value(config, "host_bb_beams_buffer")["value_type"] == "int8"
    out_gain = np.ones_like(amps) if int8 else tone_gain(amps, sigma_bb)
    measured, modelled, errors, labels = [], [], [], []
    track_ratio = []
    for frame, filename in sorted(frame_files(out_dir, "bb_beams").items()):
        out = read_frame(filename, "bb_beams")
        seq = out.fpga_seq_num
        require(seq == seq0 + frame * T, f"bb_beams: frame {frame} at {seq}")
        j = decode_bb(out.data[0, :, :, 0, :])  # [B, F, T] polarization 0
        carrier = np.exp(-2j * np.pi * k_tone * (np.arange(T) + seq - seq0) / T)
        amp = j @ carrier / T  # [B, F]
        s2 = ((np.abs(j) ** 2).mean(axis=-1) - np.abs(amp) ** 2) / (2 * T)
        power = np.abs(amp) ** 2 - 2 * s2
        sigma = np.sqrt(4 * np.abs(amp) ** 2 * s2 + 4 * s2**2)
        n_src = np.array(track_direction(source["track"], seq + T // 2))
        life = (seq - seq0) // lifetime
        beams = np.vstack(
            [
                fixed_pos.astype(float),
                grid_track(
                    config,
                    beam["ra_cirs_deg"],
                    beam["dec_cirs_deg"],
                    [seq0 + life * lifetime + lifetime // 2],
                ),
            ]
        )  # [B, 2]
        nb = np.column_stack([beams, np.sqrt(1 - (beams**2).sum(axis=1))])
        ns = np.append(n_src, math.sqrt(1 - (n_src**2).sum()))
        phase = (
            np.multiply.outer(nu_c, nb @ dpos[exists].T)
            - (nu_t[:, None] * (dpos[exists] @ ns))[:, None, :]
        )
        af = np.abs(np.exp(2j * np.pi * phase / C0).sum(axis=-1)).T  # [B, F]
        t = gain * beta * source["amplitude"] * af
        model = (np.interp(t, amps, out_gain) * t) ** 2
        measured.append(power.mean(axis=1))
        modelled.append(model.mean(axis=1))
        errors.append(np.sqrt((sigma**2).sum(axis=1)) / power.shape[1])
        labels.append(frame)
        track_ratio.append(power[-1].mean() / model[-1].mean())
    measured, modelled, errors = map(np.array, (measured, modelled, errors))
    points.append(
        (
            "bb_beams tone power",
            measured,
            modelled,
            errors,
            np.ones(measured.shape, bool),
            [
                ("frame", np.array(labels, float)),
                ("beam", np.arange(measured.shape[1], dtype=float)),
            ],
        )
    )
    peak = modelled[:, :-1].max(axis=0) / modelled[:, -1].mean()
    results.append(
        f"bb_beams: {len(labels)} frames, tracking beam positions within {worst:.2f} ulp of "
        f"kit.grid_track; tracking beam power / model {min(track_ratio):.4f} to "
        f"{max(track_ratio):.4f} (± {np.median(errors[:, -1] / modelled[:, -1]):.4f}), model "
        f"{modelled[:, -1].min():.4f} to {modelled[:, -1].max():.4f} LSB²; fixed beams peak at "
        f"{peak.min():.3f} to {peak.max():.3f} of the tracking beam as A passes"
    )


################################################################################
# FRB2


def check_frb2(out_dir, var, config, results, points):
    T = frame_length(config)
    source = var["sources"][0]
    delta = source["tone_cycles_per_frame"] / T
    positions = frb2_beam_positions(config)
    a_pos = a_position(config)
    row = np.nonzero(np.abs(positions[:, 1] - a_pos[1]) < 1e-9)[0]
    path = np.array(
        [
            track_direction(source["track"], s)
            for s in [first_bin(config), first_bin(config) + run_length(config, "fs")]
        ]
    )
    xs = positions[row, 0]
    spacing = np.min(np.diff(np.unique(xs))) if len(np.unique(xs)) > 1 else 1.0
    near = (xs >= path[:, 0].min() - FRB2_CUT * spacing) & (
        xs <= path[:, 0].max() + FRB2_CUT * spacing
    )
    beams = row[near]
    slots_all = fine_channels(config)
    nus = frb2_frequencies(config)
    slots = []
    for chan in value(config, "frequency_channels"):
        cand = [i for i, (c, U, u) in enumerate(slots_all) if c == chan]
        target = sky_frequency(config, chan, delta)
        slots.append(cand[int(np.argmin(np.abs(nus[cand] - target)))])
    slots = np.array(slots)
    tone_nus = [
        sky_frequency(
            config,
            np.array(value(config, "frequency_channels")),
            src["tone_cycles_per_frame"] / T,
        )
        for src in var["sources"]
    ]
    length = frb2_frame_length(config)
    means, errs, resp, frames = [], [], [], []
    for frame, filename in sorted(frame_files(out_dir, "frb2_beams").items()):
        with h5py.File(filename, "r") as h5:
            dset = h5["frb2_beams"]
            seq = int(dset.attrs["fpga_seq_num"])
            data = dset[0, beams.min() : beams.max() + 1][beams - beams.min()][
                :, slots
            ]  # [R, S, Tt]
        data = data.astype(np.float64)
        require(np.all(np.isfinite(data)), "frb2_beams: NaN or Inf")
        # A, and B, which shares A's slot without upchannelization (U = 1) and whose grating
        # lobes can reach A's row there
        r = np.stack(
            [
                frb2_response(
                    config,
                    positions[beams],
                    nus[slots],
                    track_direction(src["track"], seq + length // 2),
                    nu,
                )
                for src, nu in zip(var["sources"], tone_nus)
            ]
        )  # [2, S, R]
        m = data.mean(axis=-1).T  # [S, R]
        e = np.array(
            [
                pooled_errors(data[:, i].T, m[i] - np.median(m[i]))
                for i in range(len(slots))
            ]
        )
        means.append(m)
        errs.append(e)
        resp.append(r)
        frames.append(frame)
    means, errs = map(np.array, (means, errs))  # [frame, S, R]
    resp = np.array(resp)  # [frame, 2, S, R]
    fitted = np.zeros(means.shape)
    amps, b_share = [], []
    for i in range(len(slots)):
        x = resp[:, :, i].transpose(1, 0, 2).reshape(2, -1)
        y = means[:, i].ravel()
        w = errs[:, i].ravel() ** -1
        design = np.column_stack([x[0], x[1], np.ones_like(y)])
        coef = np.linalg.lstsq(design * w[:, None], y * w, rcond=None)[0]
        fitted[:, i] = (design @ coef).reshape(fitted[:, i].shape)
        amps.append(coef[0] * resp[:, 0, i].max() / coef[2])
        b_share.append(
            np.abs(coef[1] * resp[:, 1, i]).max() / (coef[0] * resp[:, 0, i].max())
        )
    require(
        np.isfinite(amps).all() and min(amps) > 0, "frb2_beams: missing tracking tone"
    )
    points.append(
        (
            "frb2_beams A R_A + B R_B + N",
            means,
            fitted,
            errs,
            np.ones(means.shape, bool),
            [
                ("frame", np.array(frames, float)),
                ("slot", slots.astype(float)),
                ("beam", beams.astype(float)),
            ],
        )
    )
    chi2 = np.mean(((means - fitted) / errs) ** 2)
    results.append(
        f"frb2_beams: {len(frames)} frames, {len(beams)} beams of A's row (n_y {a_pos[1]:.5f}, "
        f"spacing {spacing:.2e}) as A drifts by {np.ptp(path[:, 0]):.2e}, {len(slots)} fine "
        f"channels: χ²/n {chi2:.3f} for A R_A + B R_B + N; peak tone power over the floor "
        f"{min(amps):.2f} to {max(amps):.2f}; B's largest power in A's row "
        f"{max(b_share):.3f} of A's peak"
    )


################################################################################


def check(out_dir, var, config):
    variant = var["t15_variant"]
    results = []
    failures = check_n2(out_dir, var, config, variant, results)
    if variant == "fs":
        points = []
        if has_bb(config):
            check_bb(out_dir, var, config, results, points)
        check_frb2(out_dir, var, config, results, points)
        try:
            results += [f"bb, frb2: {line}" for line in pass_rule(points)]
        except CheckFailed as error:
            failures.append(f"bb, frb2: {error}")
    require(not failures, "\n    ".join(failures + results))
    return results
