"""T16 frequency boundaries: the response must not change across a change of spectral
resolution. At each first channel c of a band, the channels c - 1 and c take the last and the
first slot of the two bands, so that they are adjacent on the sky but processed differently.

- `tones`: tones of `AMPLITUDE` LSB in noise, one per group of inputs (T11's golden-ratio
  offsets, so that every fine channel sees offsets over the whole channel), from `DIRECTION`,
  so that every input
  carries a known geometric delay. For each upchannelizer and each boundary slot, the coherent
  average of every fine channel, divided by T11's model of the tone (kit.tone_coefficient with
  the geometric delay, the upchannelizer response R_u, the gain G_u and the int4 gains of input
  and output), gives one complex factor per slot. The factors of c - 1 and c must agree, and a
  delay fitted to the phases of all boundary slots must be zero. Each deliberate error, applied
  to the measured factor of every upper slot, must fail: a gain step of
  `ERROR_GAIN`, a phase step of `ERROR_PHASE` rad, a shift by one output sample, and the labels
  of c - 1 and c swapped.

- `n2` (pathfinder, with the U=8 N2 chain): a noise source from `DIRECTION` with first-stage RFI
  excision and fringe stopping off. At the start of the U=8 chain, the baseline phases of the
  coarse visibilities of c - 1 and c and of the U fine visibilities of c, each after removing
  the phase of the model visibility (the geometric delays weighted by the channel shape and,
  for a fine channel, by |R_u|²), must agree. A phase step of `ERROR_PHASE` rad in c must fail.

- `pulse`: `PULSES` pulses without dispersion (T0's model, 4 ms FWHM, independent noise) at the
  position of the FRB2 beam nearest zenith, spread over the frames written, with first-stage RFI excision off. FRB2 holds the U=1 band as well, so every
  boundary is checked. Per coarse channel (the FRB2 bins of its fine channels):
  - the noise mean between the pulses over Σ W2 (kit.frb2_weights), against the rounded power of
    the upchannelized (or, for U=1, coarse) samples, averaged over the samples a bin combines
    (frb.jl's I is the mean power);
  - in the beam on the pulse, the fluence over the noise mean against |AF|² / (Σ W2 · cells)
    (kit.frb2_response) times the pulse fluence and the fraction of the pulse power that each
    int4 rounding keeps (Bussgang);
  - the arrival time, the centroid of the excess, against the peak.
  For each boundary the ratio of the noise levels and the differences of fluence and arrival
  time of c - 1 and c must vanish, and the bins must tile the band in sky-frequency order. A
  gain step of `ERROR_GAIN`, a shift by one output sample and swapped labels must each fail.

- `pulse_hfb` (CHIME): pulses `HFB_PULSE_FWHM_FRAMES` frames wide at zenith, one in every other
  HFB2 sample. HFB1 (the FRB1 beam grid, beam (0, 0) on the pulses) and HFB2 (steered, the beam
  nearest zenith) get the same checks as FRB2, without arrival times in HFB2, and the HFB bins
  must tile the FRB bins, eight to one.
- FRB3 (in `pulse` and `pulse_dm`): every code reconstructs FRB2 within half a step
  (kit.check_codes), the labels equal FRB2's, and the noise level and arrival times of the
  reconstruction pass the same comparisons. Its fluence is not compared: the bright pulses clip.
- `pulse_dm`: `PULSES` pulses per boundary with DM = `PULSE_DM` pc cm⁻³ (T18), referred to the
  edge between c - 1 and c, emitted only by the lines c - 3 .. c + 2 that reach these two
  channels, so that the pulses of different boundaries do not cross. The same checks for the
  channels of each boundary, with the arrival of each bin at the dispersion delay of its centre
  and the noise taken away from every pulse's sweep.

The boundaries are those of the FRB output bands, or with a single band (CHIME) the coarse-channel
boundaries `ADJACENT_PAIRS`, (`frb_output_schedule`), which include the
changes of upchannelization factor, and on the pathfinder the start of the U=8 N2 chain. The
tones check the boundaries where both slots pass through an upchannelizer; the pulse variants
check the FRB outputs, including the direct U=1 band.

See docs/integration-tests/T16-frequency-boundaries.md.
"""

import math
import os

import h5py
import numpy as np

from check_upchan import (
    FENGINE_NUM_TAPS,
    NOISE,
    centres,
    chains,
    coherent_means,
    group_inputs,
    input_autocovariance,
    input_model,
    num_groups,
    offset,
    output_covariance,
    output_noise,
    read_chain,
    upchan_gains,
)
from kit import (
    CheckFailed,
    check_reconstruction,
    dish_positions,
    dispersion_delay,
    direction_vector,
    fengine_autocorrelation,
    fengine_response,
    fengine_shape,
    fine_channels,
    frame_files,
    frb1_field,
    frb1_grid,
    frb2_beam_positions,
    frb2_frequencies,
    frb2_response,
    frb2_weights,
    frb3_codes,
    geometric_delay,
    hfb_upchan_factors,
    input_factor,
    large_seq,
    n2_inputs,
    read_n2,
    read_output,
    require,
    rounded_gaussian,
    sigma_threshold,
    sky_frequency,
    tone_gain,
    upchan_response,
    upchan_t_star,
    value,
)

# A brighter tone than T11's, so that a 1 % gain step between two slots is significant
AMPLITUDE = 1.0
DIRECTION = [0.3, 0.2]
NUM_FRAMES = 8  # frames written of each upchannelizer
# With a single FRB output band (CHIME): the upper channels c of adjacent pairs (c - 1, c)
ADJACENT_PAIRS = [218, 513, 956]
GAIN_GRID = 65  # amplitudes at which the output tone gain is computed
ERROR_GAIN = 0.01
ERROR_PHASE = 0.05
NUM_TAPS_LAGS = 4  # the zero lag in output_covariance (lags -taps .. taps)
# `n2`: the noise source, the integration length in frames, the integrations written and the
# bins per channel of the model visibility
N2_SOURCE = {"snr": 0.5, "direction": DIRECTION}
N2_SUBINTEGRATIONS = 8
N2_INTEGRATIONS = 2
N2_MODEL_BINS = 1024
# `pulse`: the pulses (S/SEFD per input, PULSE_BEAM_SNR / D), FWHM in intensity (s), FRB2 frames
# written, the window around a peak (FWHMs), the beams whose noise is measured, and the time
# segments for the errors of the noise means
PULSES = 8
PULSE_DM = 100
PULSE_BEAM_SNR = 2.0
PULSE_FWHM = 4e-3
PULSE_FRAMES = 2
PULSE_REACH = 3.0
PULSE_NOISE_BEAMS = 16
PULSE_SEGMENTS = 32
# `pulse_hfb`: the HFB2 samples written (a pulse in every other one) and the FWHM of the pulses
# in HFB1 samples (frames), long enough for HFB1 to resolve them
HFB2_SAMPLES = 8
HFB_PULSE_FWHM_FRAMES = 2


def variants(config):
    return (
        ["tones", "pulse", "pulse_dm"]
        + ["n2"] * ("n2k_U8_schedule" in config)
        + ["pulse_hfb"] * bool(hfb_upchan_factors(config))
    )


def pulse_beam(config):
    """The FRB2 beam nearest zenith and its position."""
    positions = frb2_beam_positions(config)
    beam = int(np.argmin((positions**2).sum(axis=1)))
    return beam, [float(x) for x in positions[beam]]


def pulse_dm_sources(config):
    """The pulses of `pulse_dm`: those of `pulse` for every boundary c, dispersed, referred to
    the edge between c - 1 and c and emitted by the lines c - 3 .. c + 2. `boundary` is for the
    check (testSkySignal ignores it)."""
    _, boundaries = boundary_channels(config)
    return [
        dict(
            pulse,
            dm=PULSE_DM,
            reference_frequency=float(sky_frequency(config, c, -0.5)),
            channels=list(range(c - 3, c + 3)),
            boundary=c,
        )
        for c in boundaries
        for pulse in pulse_sources(config)
    ]


def hfb_pulse_sources(config):
    """The pulses of `pulse_hfb`: at zenith (HFB1 beam (0, 0)), `HFB_PULSE_FWHM_FRAMES` frames
    wide, one in the middle of every other HFB2 sample."""
    num_times = value(config, "num_times")
    per_hfb2 = value(config, "hfb_second_downsampling_factor") * num_times
    start = large_seq(config) + upchan_t_star(config)
    return [
        {
            "snr": PULSE_BEAM_SNR / value(config, "num_dishes"),
            "direction": [0.0, 0.0],
            "peak_seq": start + (2 * k) * per_hfb2 + per_hfb2 // 2,
            "fwhm_samples": HFB_PULSE_FWHM_FRAMES * num_times,
            "dm": 0,
        }
        for k in range(HFB2_SAMPLES // 2)
    ]


def pulse_sources(config):
    """The pulses of `pulse`, each at the centre of an FRB2 sample, evenly spaced over the frames
    written."""
    _, direction = pulse_beam(config)
    ds = value(config, "frb_downsampling_factor")
    spacing = PULSE_FRAMES * value(config, "frb_num_output_times") // PULSES
    first = large_seq(config) + upchan_t_star(config) + ds // 2
    fwhm = (
        PULSE_FWHM
        * value(config, "adc_frequency")
        / value(config, "num_samples_per_frame")
    )
    return [
        {
            "snr": PULSE_BEAM_SNR / value(config, "num_dishes"),
            "direction": direction,
            "peak_seq": first + (spacing // 2 + k * spacing) * ds,
            "fwhm_samples": round(fwhm),
            "dm": 0,
        }
        for k in range(PULSES)
    ]


def band_ranges(config):
    """The FRB output bands [lo, hi) in global channels, split where the pathfinder's U=8 N2
    chain (`n2k_U8_schedule`) starts."""
    ranges = sorted(config["frb_output_schedule"]["upchan_channel_ranges"].values())
    if "n2k_U8_schedule" in config:
        ((start, _),) = config["n2k_U8_schedule"]["upchan_channel_ranges"].values()
        ranges = sorted(
            part
            for lo, hi in ranges
            for part in ([[lo, start], [start, hi]] if lo < start < hi else [[lo, hi]])
        )
    return ranges


def boundary_channels(config):
    """The configured channels with c - 1 in the last slot of a band and c in the first slot of
    the next one, for every first channel c of a band that follows another one, and the
    boundaries c."""
    channels = list(value(config, "frequency_channels"))
    boundaries = []
    ranges = band_ranges(config)
    if len(ranges) == 1:
        # Each pair replaces the two configured channels nearest it
        placed = {c + d for c in ADJACENT_PAIRS for d in (-1, 0)}
        for pair in sorted(placed - set(channels)):
            free = [x for x in channels if x not in placed]
            channels.remove(min(free, key=lambda x: abs(x - pair)))
            channels.append(pair)
        boundaries = list(ADJACENT_PAIRS)
        channels.sort()
        require(
            len(set(channels)) == len(value(config, "frequency_channels")),
            "T16: the adjacent pairs do not fit the channels",
        )
        return channels, boundaries
    for (lo0, hi0), (lo1, hi1) in zip(ranges, ranges[1:]):
        below = [i for i, ch in enumerate(channels) if lo0 <= ch < hi0]
        above = [i for i, ch in enumerate(channels) if lo1 <= ch < hi1]
        if hi0 != lo1 or not below or not above:
            continue
        channels[below[-1]] = lo1 - 1
        channels[above[0]] = lo1
        boundaries.append(lo1)
    require(
        channels == sorted(set(channels)),
        "T16: the boundary channels do not keep the list sorted and unique",
    )
    return channels, boundaries


def odd_cycles(delta, num_times):
    """The odd number of tone cycles per frame nearest δ (cycles per sample) in [-T/2, T/2). In
    every upchannelizer the tone then turns by an odd multiple of U / T per output sample, so
    its phases repeat only after T / U >= 128 samples: the int4 tone gain (kit.tone_gain)
    averages over all phases, which a tone at 0 or ±1/4 cycle per output sample does not
    visit. Near the int4 clamp the gain of such a tone depends on its phase."""
    cycles = 2 * math.floor(delta * num_times / 2) + 1
    return cycles if cycles < num_times // 2 else cycles - 2


def variables(tel, config, variant):
    num_times = value(config, "num_times")
    channels, _ = boundary_channels(config)
    if variant == "pulse_hfb":
        return {
            "first_fpga_seq_num": large_seq(config),
            "input_kind": "sky",
            "noise_rms": NOISE,
            "noise_period_frames": 0,
            "fengine_num_taps": FENGINE_NUM_TAPS,
            "frequency_channels": channels,
            "pulses": hfb_pulse_sources(config),
            "rfi_excision_enabled": False,
            "outputs": ["hfb1_beams", "hfb2_beams", "hfb2_beam_positions"],
            "write_frames": {
                # A frame of HFB1 holds hfb_second_downsampling_factor samples
                "hfb1_beams": HFB2_SAMPLES,
                "hfb2_beams": HFB2_SAMPLES,
                "hfb2_beam_positions": 1,
            },
        }
    if variant in ("pulse", "pulse_dm"):
        return {
            "first_fpga_seq_num": large_seq(config),
            "input_kind": "sky",
            "noise_rms": NOISE,
            "noise_period_frames": 0,
            "fengine_num_taps": FENGINE_NUM_TAPS,
            "frequency_channels": channels,
            "pulses": (
                pulse_sources(config)
                if variant == "pulse"
                else pulse_dm_sources(config)
            ),
            "rfi_excision_enabled": False,
            "outputs": ["frb2_beams", "frb3_beams", "frb3_beams_offsetscale"],
            "write_frames": {
                name: PULSE_FRAMES
                for name in ["frb2_beams", "frb3_beams", "frb3_beams_offsetscale"]
            },
        }
    if variant == "n2":
        fine = value(config, "n2k_U8_num_frequencies")
        return {
            "first_fpga_seq_num": large_seq(config),
            "input_kind": "sky",
            "noise_rms": NOISE,
            "noise_period_frames": 0,
            "fengine_num_taps": FENGINE_NUM_TAPS,
            "frequency_channels": channels,
            "noise_sources": [N2_SOURCE],
            "rfi_excision_enabled": False,
            "do_fringestop": False,
            "n2_num_subintegrations_per_bin": N2_SUBINTEGRATIONS,
            "outputs": ["n2_vis", "n2_U8_vis"],
            "write_frames": {
                "n2_vis": N2_INTEGRATIONS * len(channels),
                "n2_U8_vis": N2_INTEGRATIONS * fine,
            },
        }
    names = [f"{chain}_voltage" for chain, _, _ in chains(config)]
    num = num_groups(config)
    sources = [
        {
            "amplitude": AMPLITUDE,
            "direction": DIRECTION,
            "tone_cycles_per_frame": odd_cycles(offset("offsets", k), num_times),
            "active_inputs": group_inputs(config, k, num),
        }
        for k in range(num)
    ]
    return {
        "first_fpga_seq_num": large_seq(config),
        "input_kind": "sky",
        "noise_rms": NOISE,
        "noise_period_frames": 0,
        "fengine_num_taps": FENGINE_NUM_TAPS,
        "frequency_channels": channels,
        "sources": sources,
        "outputs": names,
        "write_frames": {name: NUM_FRAMES for name in names},
    }


def read_means(out_dir, var, config, chain, U, t_star, cycles):
    """The coherent averages M [slot, U, I] of `chain` (T11), the slots' indices into
    frequency_channels and the number of output samples."""
    data, slots, rel = read_chain(out_dir, var, config, chain, U, t_star)
    means = coherent_means(data, rel, cycles, value(config, "num_times"))
    return means, slots, len(rel)


def output_gain(amplitude, sigma):
    """kit.tone_gain β_out [U, ...] of the int4 output for tones of `amplitude` [U, ...] in noise
    of `sigma` [U], interpolated between `GAIN_GRID` amplitudes per fine channel: the tones
    reach the clamp at ±7, where β_out bends."""
    beta = np.empty(amplitude.shape)
    for u, s in enumerate(sigma):
        grid = np.linspace(0, max(amplitude[u].max(), 1e-3), GAIN_GRID)
        beta[u] = np.interp(amplitude[u], grid, tone_gain(grid, s))
    return beta


def slot_factors(config, chain, U, means, num_rows, m, cycles, autocov):
    """The complex factor of measured over modelled tone [slot] of every slot of `chain`, its
    error per component, and the tone's turn in one output sample [slot]: the least-squares fit
    over the fine channels u and the inputs i of M_{s,u,i} m_{s,i}* / (G_u |m_{s,i}|²) to
    β_out R_u(δ_i), with M the coherent average and m = β_in g [slot, I] the input tone (T11).
    β_out is that of the tone's amplitude in each slot."""
    gains = upchan_gains(config, chain)
    delta = cycles / value(config, "num_times")  # [I]
    response = upchan_response(U, np.arange(U)[:, None], delta[None, :])  # [U, I]
    power = np.abs(m) ** 2  # [slot, I]
    sigma_out, _, spectrum = output_noise(U, gains, autocov, delta * U)  # [U, I]
    on = power > 0
    safe = np.where(on, power, 1)
    measured = means * m.conj()[:, None, :] / (gains[None, :, None] * safe[:, None, :])
    amplitude = (
        gains[:, None, None] * np.sqrt(power)[None] * np.abs(response)[:, None, :]
    )
    beta_out = np.moveaxis(output_gain(amplitude, sigma_out), 0, 1)  # [slot, U, I]
    model = beta_out * response[None]
    # The variance per component of each measured value
    var_meas = spectrum[None] / (
        2 * num_rows * safe[:, None, :] * gains[None, :, None] ** 2
    )
    weight = np.where(on[:, None, :], np.abs(model) ** 2 / var_meas, 0)
    total = weight.sum(axis=(1, 2))
    require(np.all(total > 0), f"{chain}: a slot without tones")
    factor = (
        np.where(on[:, None, :], model.conj() * measured / var_meas, 0).sum(axis=(1, 2))
        / total
    )
    # The data one output sample late: the tone of input i turns by -2π δ_i U
    turn = (weight * np.exp(-2j * np.pi * delta * U)[None, None, :]).sum(
        axis=(1, 2)
    ) / total
    return factor, 1 / np.sqrt(total), turn


def model_visibility(config, channel, U=1, u=0):
    """The visibility [E, E] (elements in the N2 order) of `N2_SOURCE` per unit power in coarse
    `channel` or its fine channel u of U: Σ_j Σ_δ W(δ) exp(-2πi ν_{c+j}(δ) (τ_a - τ_b)) with
    W = H(δ + j)² (the lines |j| <= 2 aliased into the channel) times |R_u(δ)|² for U > 1.
    """
    shape = fengine_shape(config)
    pos, exists = dish_positions(config)
    tau = geometric_delay(config, direction_vector(N2_SOURCE["direction"]), pos)
    tau = np.tile(np.where(exists, tau, np.nan), 2)[n2_inputs(config)]  # [E]
    delta = (np.arange(N2_MODEL_BINS) + 0.5) / N2_MODEL_BINS - 0.5
    fine = 1 if U == 1 else np.abs(upchan_response(U, u, delta)) ** 2
    vis = 0
    for j in range(-2, 3):
        w = fengine_response(shape, delta + j) ** 2 * fine
        phase = np.exp(
            -2j * np.pi * np.outer(sky_frequency(config, channel + j, delta), tau)
        )
        vis = vis + (phase * w[:, None]).T @ phase.conj()
    return vis


def n2_entries(out_dir, name):
    """The entries of the last N2 integration of output `name` whose samples are all valid:
    {(freq_id, freq_upchan_index): vis [product]}."""
    integrations = read_n2(out_dir, name)
    for start in reversed(list(integrations)):
        entries = integrations[start]
        attrs = entries[0][1]
        if all(
            e[1]["n_valid_fpga_ticks"] == attrs["frame_length_fpga_ticks"]
            for e in entries
        ):
            return {
                (e[0], int(e[1].get("freq_upchan_index", 0))): e[2][:, 0]
                + 1j * e[2][:, 1]
                for e in entries
            }
    require(False, f"{name}: no integration with all samples valid")


def check_n2(out_dir, var, config):
    """`n2`: the baseline phases at the start of the U=8 chain against the model."""
    ((start, _),) = config["n2k_U8_schedule"]["upchan_channel_ranges"].values()
    U = int(config["n2k_U8_schedule"]["upchan_factors"][0])
    coarse = n2_entries(out_dir, "n2_vis")
    fine = n2_entries(out_dir, "n2_U8_vis")
    _, exists = dish_positions(config)
    on = np.tile(exists, 2)[n2_inputs(config)]
    ia, ib = np.triu_indices(len(on))
    use = on[ia] & on[ib] & (ia != ib)

    a, b = ia[use], ib[use]
    inputs = np.nonzero(on)[0]

    def residual(vis, model):
        """The mean baseline phase of vis after the model, and its error: the baselines share
        the noise of their inputs, so the error is the jackknife over inputs, each left out
        with all of its baselines."""
        d = np.angle(vis[use] * model[a, b].conj())
        total = np.bincount(a, d, len(on)) + np.bincount(b, d, len(on))
        count = np.bincount(a, None, len(on)) + np.bincount(b, None, len(on))
        left_out = (d.sum() - total[inputs]) / (d.size - count[inputs])
        n = len(inputs)
        error = math.sqrt((n - 1) / n * ((left_out - left_out.mean()) ** 2).sum())
        return d.mean(), error

    sides = [
        (f"{start - 1}", coarse[(start - 1, 0)], model_visibility(config, start - 1))
    ]
    sides.append((f"{start}", coarse[(start, 0)], model_visibility(config, start)))
    for u in range(U):
        sides.append(
            (
                f"{start} fine {u}",
                fine[(start, u)],
                model_visibility(config, start, U, u),
            )
        )
    phases = {label: residual(vis, model) for label, vis, model in sides}
    reference, ref_err = phases[f"{start - 1}"]
    values = []
    results = []
    for label, (phase, err) in phases.items():
        if label == f"{start - 1}":
            continue
        error = math.hypot(err, ref_err)
        values.append((f"{start - 1} / {label}", (phase - reference) / error))
        wrong = (phase + ERROR_PHASE - reference) / error
        results.append(
            f"n2 {start - 1} / {label}: phase step {phase - reference:+.5f} ± {error:.5f} rad "
            f"(with a {ERROR_PHASE} rad step: {wrong:+.1f}σ)"
        )
    results.append(
        f"n2: {use.sum()} baselines, phase after the model in {start - 1}: "
        f"{reference:+.5f} ± {ref_err:.5f} rad"
    )
    threshold = sigma_threshold(len(values))
    for label, z in values:
        require(
            abs(z) <= threshold,
            f"n2 {label}: {z:+.2f}σ beyond {threshold:.2f}σ\n  " + "\n  ".join(results),
        )
    caught = sum(
        abs(
            (phases[label][0] + ERROR_PHASE - reference)
            / math.hypot(phases[label][1], ref_err)
        )
        > threshold
        for label in phases
        if label != f"{start - 1}"
    )
    require(
        caught == len(values),
        "n2: a phase step of ERROR_PHASE is not detected everywhere",
    )
    results.append(f"{len(values)} values within {threshold:.2f}σ")
    return results


def bin_noise_model(config, schedule=None):
    """Per bin of FRB2 (or of `schedule`, such as `upchan_hfb`): the noise mean of FRB1 (HFB1) up
    to a common factor, the mean over the fine channels it combines of q, the rounded variance
    per component (U=1: of the coarse samples), and the fraction of the pulse's excess over the
    noise that the int4 roundings keep: Σ_b β_out² β_in² σ̃_b² / Σ_b q_b, with σ̃_b² the variance
    of the combined fine channel b for input noise before rounding, β the Bussgang gains
    (kit.tone_gain at zero amplitude); for U=1 β_in² σ² / q_in."""
    rho = fengine_autocorrelation(fengine_shape(config))
    q_in = rounded_gaussian(NOISE)[0] ** 2
    beta_in = float(tone_gain(0.0, NOISE)[0])
    rounded = input_autocovariance(config)
    exact = NOISE**2 * rho
    per_pfb = {}
    noise, keep = [], []
    for chan, U, u in fine_channels(config, schedule):
        if U == 1:
            noise.append(q_in)
            keep.append(beta_in**2 * NOISE**2 / q_in)
            continue
        I = U if schedule else input_factor(config, U)
        if I not in per_pfb:
            gains = upchan_gains(config, f"upchan_U{I}")
            sigma, q, _ = output_noise(I, gains, rounded, np.zeros(1))
            pre = output_covariance(I, gains, exact)[:, NUM_TAPS_LAGS].real / 2
            beta_out = np.array([tone_gain(0.0, s)[0] for s in sigma])
            per_pfb[I] = (q, beta_out**2 * beta_in**2 * pre)
        q, kept = per_pfb[I]
        B = I // U
        fine = slice(u * B, (u + 1) * B)
        noise.append(q[fine].mean())
        keep.append(kept[fine].sum() / q[fine].sum())
    return np.array(noise), np.array(keep)


SLOT_KEYS = ["coarse_freq", "freq_upchan_factor", "freq_upchan_index"]


def read_output_beams(out_dir, name, beams, num_f):
    """Output `name` as [T, beam, Fbar] for the beams `beams` (sorted) and the first `num_f`
    bins, the FPGA sample at the centre of every sample [T], and the (coarse_freq,
    freq_upchan_factor, freq_upchan_index) of the bins. FRB2 and HFB2 are per-frame files
    [Thi, R, Fbar, Tlo]; HFB1 is one file [T, Fbar, Q, P], whose beams are q P + p."""
    data, labels, slots = [], [], None
    if name == "hfb1_beams":
        files = {0: os.path.join(out_dir, name + ".h5")}
    else:
        files = frame_files(out_dir, name)
    for _, filename in files.items():
        with h5py.File(filename, "r") as f:
            dset = f[name]
            seq = int(dset.attrs["fpga_seq_num"])
            step = int(dset.attrs["time_downsampling_fpga"])
            if slots is None:
                slots = list(
                    zip(
                        *(
                            np.atleast_1d(dset.attrs[k])[:num_f].tolist()
                            for k in SLOT_KEYS
                        )
                    )
                )
            if name == "hfb1_beams":
                x = dset[:, :num_f]  # [T, F, Q, P]
                x = x.reshape(len(x), num_f, -1)[:, :, beams].transpose(0, 2, 1)
            else:
                x = np.moveaxis(dset[0, beams, :num_f, :], 2, 0)  # [Tlo, beam, F]
                step //= len(x)  # the attribute spans the frame
        data.append(x.astype(np.float64))
        labels.append(seq + step * np.arange(len(x)) + (step - 1) / 2)
    require(data, f"{name}: no output files")
    return np.concatenate(data), np.concatenate(labels), slots


def frb3_beams(out_dir, beams, num_f):
    """FRB3 reconstructed as offset + scale q, [T, beam, Fbar] for the beams `beams`, and
    whether every code reconstructs FRB2 (kit.check_codes) is checked by the caller."""
    q, offset, scale, nodata, qmin, qmax = frb3_codes(out_dir, num_f)
    q, offset, scale = q[:, beams], offset[:, beams], scale[:, beams]
    if nodata == 0:
        # CHIME: one offset and scale per 16 frequencies and 16 samples
        shape = (*q.shape[:2], q.shape[2] // 16, 16, 16, 16)
        x = offset[:, :, :, None, :, None] + scale[:, :, :, None, :, None] * q.reshape(
            shape
        )
        x = x.reshape(q.shape)
    else:
        x = offset + scale * q
    valid = q != nodata
    return (
        np.moveaxis(np.where(valid, x, np.nan), 3, 1).reshape(-1, len(beams), num_f),
        (q, offset, scale, nodata, qmin, qmax),
    )


def tiling_errors(config, slots, results=None, name="frb2"):
    """The number of bins (coarse, U, u) in Fbar order that are not in sky-frequency order,
    or, within adjacent coarse channels, not next to the previous one by half the sum of their
    widths."""
    width = abs(sky_frequency(config, 1) - sky_frequency(config, 0))
    nu = np.array(
        [float(sky_frequency(config, c, (u + 0.5) / U - 0.5)) for c, U, u in slots]
    )
    w = np.array([width / U for _, U, _ in slots])
    sign = np.sign(nu[-1] - nu[0])
    step = sign * np.diff(nu)
    expected = (w[1:] + w[:-1]) / 2
    channels = np.array([c for c, _, _ in slots])
    # Adjacent coarse channels must tile; across a gap of channels the bins only increase
    adjacent = np.abs(np.diff(channels)) <= 1
    bad = (step <= 0) | (adjacent & ~np.isclose(step, expected, rtol=1e-9, atol=1e-6))
    if results is not None:
        results.append(
            f"{name} bins: {len(nu)} in sky-frequency order, {adjacent.sum()} adjacent pairs "
            "tile"
        )
    return int(bad.sum())


def check_labels(config, name, written, slots, boundaries, results):
    """The bin labels of output `name` as configured (`slots`) and tiling the band. Returns the
    tiling violations with the bins at the first boundary swapped (a deliberate error).
    """
    require(
        [tuple(int(v) for v in w) for w in written] == [tuple(s) for s in slots],
        f"{name}: the bin labels differ from kit.fine_channels",
    )
    require(tiling_errors(config, written, results, name) == 0, f"{name}: no tiling")
    coarse = np.array([c for c, _, _ in written])
    i = int(np.nonzero(coarse == boundaries[0])[0][0])
    swapped = list(written)
    swapped[i - 1], swapped[i] = swapped[i], swapped[i - 1]
    return tiling_errors(config, swapped)


def pulse_windows(config, pulses, labels, slots, nus, step):
    """For samples [T] of bins with the labels `slots` and centre frequencies `nus` [F]: which
    samples hold a pulse the bin measures (`on`), which hold none (`off`), the time from the
    arrival of the bin's nearest own pulse (`t`), and the number of own pulses per bin. A pulse
    with `boundary` is measured only by the channels c - 1 and c; one with `channels` reaches
    only the bins within two channels of them."""
    coarse = np.array([c for c, _, _ in slots])
    arrival = np.array(
        [
            p["peak_seq"] + dispersion_delay(config, p, nus.astype(np.float64))
            for p in pulses
        ]
    )
    own = np.array(
        [
            (
                np.isin(coarse, [p["boundary"] - 1, p["boundary"]])
                if "boundary" in p
                else np.ones(len(coarse), bool)
            )
            for p in pulses
        ]
    )
    # The window around an arrival: the pulse, its sweep within a bin, and two samples
    width = abs(float(sky_frequency(config, 1) - sky_frequency(config, 0)))
    bin_width = np.array([width / U for _, U, _ in slots])
    sweep = np.abs(
        np.array(
            [
                dispersion_delay(config, p, nus - bin_width / 2)
                - dispersion_delay(config, p, nus + bin_width / 2)
                for p in pulses
            ]
        )
    ).max(axis=0)
    # The margin is two output samples, at most the pulse's own reach (HFB2 samples are long)
    pulse_reach = PULSE_REACH * pulses[0]["fwhm_samples"]
    reach = pulse_reach + sweep + 2 * min(step, pulse_reach)  # [F]
    reaches = np.array(
        [
            (
                np.isin(coarse[:, None] + np.arange(-2, 3)[None, :], p["channels"]).any(
                    axis=1
                )
                if "channels" in p
                else np.ones(len(coarse), bool)
            )
            for p in pulses
        ]
    )
    dt = labels[None, :, None] - arrival[:, None, :]  # [K, T, F]
    near = (np.abs(dt) <= reach[None, None, :]) & reaches[:, None, :]
    on = (near & own[:, None, :]).any(axis=0)  # [T, F]
    off = ~near.any(axis=0)
    owned = np.where(own[:, None, :], np.abs(dt), np.inf)
    t = np.take_along_axis(dt, owned.argmin(axis=0)[None], axis=0)[0]  # [T, F]
    return on, off, t, own.sum(axis=0)


def pulse_stats(name, x, r0, windows, slots, weights, noise_model, model_fluence, step):
    """Per coarse channel of the bins `slots`, from x [T, beam, F]: the noise level (the mean off
    the pulses over `weights` [F, beam], over `noise_model` [F]) and its error from equal
    segments of the samples off the pulses, and in beam r0 the fluence of the excess over the
    noise mean (over `model_fluence` [F], or absolute if None) and its arrival (in samples of
    `step` FPGA samples), with errors from the relative variance off the pulses scaled by the
    intensity: {coarse: (level, error, fluence, error, arrival, error)}."""
    on, off, t, _ = windows
    require(
        on.any(axis=0).all(), f"{name}: a bin without its pulse in the samples written"
    )
    n_off = off.sum(axis=0)
    require((n_off >= 2).all(), f"{name}: too few samples off the pulses")
    segments = min(PULSE_SEGMENTS, int(n_off.min()))
    level = np.zeros((segments, x.shape[2]))
    for f in range(x.shape[2]):
        for k, seg in enumerate(np.array_split(np.nonzero(off[:, f])[0], segments)):
            level[k, f] = (x[seg, :, f].mean(axis=0) / weights[f]).mean()
    level_mean = level.mean(axis=0) / noise_model
    level_err = level.std(axis=0, ddof=1) / math.sqrt(segments) / noise_model
    y = x[:, r0]  # [T, F]
    mean0 = np.where(off, y, 0).sum(axis=0) / n_off
    rel_var = np.where(off, (y - mean0) ** 2, 0).sum(axis=0) / (n_off - 1) / mean0**2
    excess = np.where(on, y / mean0 - 1, 0)
    var_t = np.where(on, rel_var * (1 + excess) ** 2, 0)
    coarse = np.array([c for c, _, _ in slots])
    stats = {}
    for c in sorted(set(coarse.tolist())):
        f = coarse == c
        lv = level_mean[f].mean()
        lv_err = math.sqrt((level_err[f] ** 2).sum()) / f.sum()
        flu = excess[:, f].sum()
        flu_err = math.sqrt(var_t[:, f].sum())
        model = 1.0 if model_fluence is None else model_fluence[f].sum()
        arr = (t[:, f] * excess[:, f]).sum() / flu
        arr_err = math.sqrt(((t[:, f] - arr) ** 2 * var_t[:, f]).sum()) / flu
        stats[c] = (
            lv,
            lv_err,
            flu / model,
            flu_err / model,
            arr / step,
            arr_err / step,
        )
    return stats, excess.max()


def boundary_values(
    name, stats, boundaries, values, results, caught, parts, shift=True
):
    """The comparisons across each boundary c of the per-channel `stats` of `pulse_stats`, for
    the `parts` (a subset of "level", "fluence", "arrival"; "model": the fluence against its
    model per channel), appended to `values` as (label, z); and per deliberate error the
    boundaries where it would fail, appended to `caught` as (kind, label, z); without `shift`
    the arrival times are compared, but a one-sample shift is tested elsewhere."""
    for c in boundaries:
        lv0, lv0e, fl0, fl0e, ar0, ar0e = stats[c - 1]
        lv1, lv1e, fl1, fl1e, ar1, ar1e = stats[c]
        ratio = lv1 / lv0
        ratio_err = ratio * math.hypot(lv0e / lv0, lv1e / lv1)
        fl_err = math.hypot(fl0e, fl1e)
        ar_err = math.hypot(ar0e, ar1e)
        line = [f"{name} {c - 1}/{c}:"]
        if "level" in parts:
            values.append((f"{name} {c - 1}/{c} noise level", (ratio - 1) / ratio_err))
            caught.append(("gain", name, abs(ratio * (1 + ERROR_GAIN) - 1) / ratio_err))
            line.append(f"noise level ratio {ratio:.5f} ± {ratio_err:.5f},")
        if "fluence" in parts:
            values.append((f"{name} {c - 1}/{c} fluence", (fl1 - fl0) / fl_err))
            line.append(f"fluence {fl0:.4f} / {fl1:.4f} (± {fl_err:.4f}),")
        if "arrival" in parts:
            values.append((f"{name} {c - 1}/{c} arrival", (ar1 - ar0) / ar_err))
            if shift:
                caught.append(("sample", name, abs(ar1 - ar0 + 1) / ar_err))
            line.append(f"arrival {ar0:+.3f} / {ar1:+.3f} (± {ar_err:.3f}) samples")
        results.append(" ".join(line).rstrip(","))
    for c, (lv, lve, fl, fle, ar, are) in stats.items():
        if "model" in parts:
            values.append((f"{name} {c} fluence / model", (fl - 1) / fle))
        if "arrival" in parts:
            values.append((f"{name} {c} arrival", ar / are))


def verdict(values, caught, labels_caught, results):
    """Every value within kit.sigma_threshold of their number, and every deliberate error beyond
    it wherever it applies."""
    threshold = sigma_threshold(len(values))
    failures = []
    for kind in sorted({k for k, _, _ in caught}):
        zs = [z for k, _, z in caught if k == kind]
        n = sum(z > threshold for z in zs)
        results.append(
            f"deliberate error {kind}: {n} of {len(zs)} comparisons beyond threshold"
        )
        if n != len(zs):
            failures.append(f"the deliberate error `{kind}` is not detected everywhere")
    for name, n in labels_caught.items():
        results.append(f"deliberate error labels ({name}): {n} tiling violations")
        if n == 0:
            failures.append(f"swapped {name} labels are not detected")
    bad = [f"{label}: {z:+.2f}σ" for label, z in values if not abs(z) <= threshold]
    if bad:
        failures.append(f"{len(bad)} values beyond {threshold:.2f}σ: " + ", ".join(bad))
    results.append(f"{len(values)} values, threshold {threshold:.2f}σ")
    require(not failures, "; ".join(failures) + "\n  " + "\n  ".join(results))
    return results


def check_pulse(out_dir, var, config):
    """`pulse`, `pulse_dm`: FRB2 and FRB3."""
    _, boundaries = boundary_channels(config)
    pulses = var["pulses"]
    slots = fine_channels(config)
    num_f = len(slots)
    coarse_all = np.array([c for c, _, _ in slots])
    channels = sorted({b - 1 for b in boundaries} | set(boundaries))
    an = np.nonzero(np.isin(coarse_all, channels))[
        0
    ]  # the bins of the boundary channels
    an_slots = [slots[i] for i in an]
    nus = frb2_frequencies(config)[an]
    ds = value(config, "frb_downsampling_factor")
    results, values, caught, labels_caught = [], [], [], {}

    beam, direction = pulse_beam(config)
    positions = frb2_beam_positions(config)
    noise_beams = sorted(
        set(np.linspace(0, len(positions) - 1, PULSE_NOISE_BEAMS).astype(int).tolist())
        | {beam}
    )
    r0 = noise_beams.index(beam)
    x, labels, written = read_output_beams(out_dir, "frb2_beams", noise_beams, num_f)
    labels_caught["frb2"] = check_labels(
        config, "frb2_beams", written, slots, boundaries, results
    )
    windows = pulse_windows(config, pulses, labels, an_slots, nus, ds)
    w2 = (
        frb2_weights(config, positions[noise_beams], nus)
        .astype(np.float64)
        .sum(axis=(2, 3))
    )  # [F, R']
    noise_model, keep = (m[an] for m in bin_noise_model(config))
    af2 = frb2_response(config, [direction], nus, [direction], nus)[:, 0]
    _, valid = frb1_grid(config)
    fluence_fpga = pulses[0]["fwhm_samples"] * math.sqrt(math.pi / (4 * math.log(2)))
    model_fluence = (
        windows[3]
        * pulses[0]["snr"]
        * fluence_fpga
        / ds
        * af2
        / (w2[:, r0] * valid.sum())
        * keep
    )
    stats, peak = pulse_stats(
        "frb2", x[:, :, an], r0, windows, an_slots, w2, noise_model, model_fluence, ds
    )
    results.append(
        f"frb2 beam {beam} at {direction} on the pulses, peak S/N per sample {peak:.2f}"
    )
    boundary_values(
        "frb2",
        stats,
        boundaries,
        values,
        results,
        caught,
        ["level", "fluence", "arrival", "model"],
    )

    # FRB3: every code reconstructs FRB2; the same noise levels and arrival times
    x3, codes = frb3_beams(out_dir, noise_beams, num_f)
    q, offset, scale, nodata, qmin, qmax = codes
    frb2 = np.moveaxis(x.reshape(q.shape[0], q.shape[3], len(noise_beams), num_f), 1, 3)
    valid = np.isfinite(frb2).all(axis=1, keepdims=True)  # per sample, for all beams
    results.append(check_reconstruction(frb2, valid, codes))
    # A shift by one sample between FRB2 and FRB3 must fail the reconstruction
    try:
        check_reconstruction(np.roll(frb2, 1, axis=3), valid, codes)
        shifted = 0.0
    except CheckFailed:
        shifted = math.inf
    caught.append(("sample", "frb3", shifted))
    with h5py.File(next(iter(frame_files(out_dir, "frb3_beams").values())), "r") as f:
        written3 = list(
            zip(
                *(
                    np.atleast_1d(f["frb3_beams"].attrs[k])[:num_f].tolist()
                    for k in SLOT_KEYS
                )
            )
        )
    require(written3 == written, "frb3_beams: the bin labels differ from frb2_beams")
    stats3, _ = pulse_stats(
        "frb3", x3[:, :, an], r0, windows, an_slots, w2, noise_model, None, ds
    )
    boundary_values(
        "frb3",
        stats3,
        boundaries,
        values,
        results,
        caught,
        ["level", "arrival"],
        shift=False,
    )
    return verdict(values, caught, labels_caught, results)


def check_pulse_hfb(out_dir, var, config):
    """`pulse_hfb` (CHIME): HFB1 and HFB2, and the HFB bins against the FRB bins."""
    _, boundaries = boundary_channels(config)
    pulses = var["pulses"]
    slots = fine_channels(config, "upchan_hfb")
    num_f = len(slots)
    nus = frb2_frequencies(config, "upchan_hfb")
    results, values, caught, labels_caught = [], [], [], {}
    noise_model, keep = bin_noise_model(config, "upchan_hfb")
    fluence_fpga = pulses[0]["fwhm_samples"] * math.sqrt(math.pi / (4 * math.log(2)))
    _, valid = frb1_grid(config)

    # Eight HFB bins tile each FRB bin
    width = abs(float(sky_frequency(config, 1) - sky_frequency(config, 0)))
    hfb_edges = {}
    for c, U, u in slots:
        hfb_edges.setdefault(c, []).append(
            sorted(float(sky_frequency(config, c, (u + d) / U - 0.5)) for d in (0, 1))
        )
    mismatch = 0
    for c, U, u in fine_channels(config):
        lo, hi = sorted(
            float(sky_frequency(config, c, (u + d) / U - 0.5)) for d in (0, 1)
        )
        inside = [e for e in hfb_edges[c] if lo - 1e-3 <= e[0] and e[1] <= hi + 1e-3]
        if len(inside) != 8 or abs(sum(e[1] - e[0] for e in inside) - (hi - lo)) > 1e-3:
            mismatch += 1
    require(
        mismatch == 0, f"hfb: {mismatch} FRB bins are not covered by eight HFB bins"
    )
    results.append(
        f"hfb: eight HFB bins tile each of {len(fine_channels(config))} FRB bins"
    )

    # HFB1: the FRB1 beam grid; the beam on the pulses at zenith is (q, p) = (0, 0)
    field = frb1_field(config, nus, pulses[0]["direction"])  # [F, Q, P]
    num_beams = field.shape[1] * field.shape[2]
    beams = sorted(
        set(np.linspace(0, num_beams - 1, PULSE_NOISE_BEAMS).astype(int)) | {0}
    )
    x1, labels1, written1 = read_output_beams(out_dir, "hfb1_beams", beams, num_f)
    labels_caught["hfb1"] = check_labels(
        config, "hfb1_beams", written1, slots, boundaries, results
    )
    step1 = int(round(labels1[1] - labels1[0]))
    windows1 = pulse_windows(config, pulses, labels1, slots, nus, step1)
    model1 = (
        windows1[3]
        * pulses[0]["snr"]
        * fluence_fpga
        / step1
        * np.abs(field.reshape(num_f, -1)[:, 0]) ** 2
        / valid.sum()
        * keep
    )
    stats1, peak1 = pulse_stats(
        "hfb1",
        x1,
        0,
        windows1,
        slots,
        np.ones((num_f, len(beams))),
        noise_model,
        model1,
        step1,
    )
    results.append(f"hfb1 beam (0, 0) on the pulses, peak S/N per sample {peak1:.2f}")
    boundary_values(
        "hfb1",
        stats1,
        boundaries,
        values,
        results,
        caught,
        ["level", "fluence", "arrival", "model"],
    )

    # HFB2: steered beams like FRB2, one sample per hfb_second_downsampling_factor frames
    positions = read_output(out_dir, "hfb2_beam_positions").data
    positions = positions.reshape(-1, value(config, "hfb2_num_beams"), 2)[0].astype(
        float
    )
    beam2 = int(np.argmin(((positions - pulses[0]["direction"]) ** 2).sum(axis=1)))
    beams2 = sorted(
        set(np.linspace(0, len(positions) - 1, PULSE_NOISE_BEAMS).astype(int).tolist())
        | {beam2}
    )
    x2, labels2, written2 = read_output_beams(out_dir, "hfb2_beams", beams2, num_f)
    labels_caught["hfb2"] = check_labels(
        config, "hfb2_beams", written2, slots, boundaries, results
    )
    step2 = int(round(labels2[1] - labels2[0]))
    windows2 = pulse_windows(config, pulses, labels2, slots, nus, step2)
    w2 = (
        frb2_weights(config, positions[beams2], nus).astype(np.float64).sum(axis=(2, 3))
    )
    r2 = beams2.index(beam2)
    af2 = frb2_response(config, [positions[beam2]], nus, [pulses[0]["direction"]], nus)[
        :, 0
    ]
    model2 = (
        windows2[3]
        * pulses[0]["snr"]
        * fluence_fpga
        / step2
        * af2
        / (w2[:, r2] * valid.sum())
        * keep
    )
    stats2, _ = pulse_stats(
        "hfb2", x2, r2, windows2, slots, w2, noise_model, model2, step2
    )
    boundary_values(
        "hfb2",
        stats2,
        boundaries,
        values,
        results,
        caught,
        ["level", "fluence", "model"],
    )
    return verdict(values, caught, labels_caught, results)


def check(out_dir, var, config):
    if "hfb1_beams" in var["outputs"]:
        return check_pulse_hfb(out_dir, var, config)
    if "pulses" in var:
        return check_pulse(out_dir, var, config)
    if "noise_sources" in var:
        return check_n2(out_dir, var, config)
    channels = list(value(config, "frequency_channels"))
    _, boundaries = boundary_channels(config)
    sources = var["sources"]
    g, cycles, group = input_model(config, sources)
    # The int4 tone gain of every input in every channel, for the tone's amplitude there
    grid = np.linspace(0, np.abs(g).max(), 33)
    beta_in = np.interp(np.abs(g), grid, tone_gain(grid, NOISE))
    tone = beta_in * (group >= 0) * g  # [F, I]
    autocov = input_autocovariance(config)
    # The other side of each boundary channel
    partner = {}
    for c in boundaries:
        partner[c - 1], partner[c] = c, c - 1

    # Per boundary channel in an upchannelizer: (chain, factor, error, turn, swapped factor)
    fits = {}
    scatter = []
    for chain, U, t_star in chains(config):
        means, slots, num_rows = read_means(
            out_dir, var, config, chain, U, t_star, cycles
        )
        factor, error, turn = slot_factors(
            config, chain, U, means, num_rows, tone[slots], cycles, autocov
        )
        # Swapped labels: each slot fitted with the tone of its partner
        others = np.array(
            [channels.index(partner.get(channels[s], channels[s])) for s in slots]
        )
        swapped, _, _ = slot_factors(
            config, chain, U, means, num_rows, tone[others], cycles, autocov
        )
        # The scatter of the factors of all slots of the chain around their mean: a boundary is
        # compared with the slot-to-slot variation (Birge ratio, if above 1)
        z = np.concatenate([(p - p.mean()) / error for p in (factor.real, factor.imag)])
        birge = max(1.0, math.sqrt(z @ z / (len(z) - 2))) if len(slots) > 2 else 1.0
        error = error * birge
        scatter.append(f"{chain} {birge:.2f} over {len(slots)} slots")
        for i, s in enumerate(slots):
            if channels[s] in partner:
                fits[channels[s]] = (chain, factor[i], error[i], turn[i], swapped[i])

    results = []
    values = []  # (label, z)
    errors = {"gain": [], "phase": [], "sample": [], "labels": []}
    phases = []  # (sky frequency, phase, error) of every boundary slot
    for c in boundaries:
        if c - 1 not in fits or c not in fits:
            sides = [f"{x} ({fits[x][0]})" for x in (c - 1, c) if x in fits]
            results.append(
                f"{c - 1}/{c}: not in the upchannelizer outputs"
                + (f" (only {sides[0]})" if sides else "")
            )
            continue
        (chain0, f0, e0, _, s0), (chain1, f1, e1, turn1, s1) = fits[c - 1], fits[c]
        err = math.hypot(e0, e1)
        diff = f1 - f0
        values.append((f"{c - 1}/{c} re", diff.real / err))
        values.append((f"{c - 1}/{c} im", diff.imag / err))
        ratio = f1 / f0
        results.append(
            f"{c - 1} ({chain0}) / {c} ({chain1}): gain {abs(f0):.5f} / {abs(f1):.5f} "
            f"(ratio {abs(ratio):.5f} ± {err:.5f}), phase step {np.angle(ratio):+.5f} rad"
        )
        for x, f, e in [(c - 1, f0, e0), (c, f1, e1)]:
            phases.append((float(sky_frequency(config, x)), np.angle(f), e / abs(f)))
        # Deliberate errors on the upper side
        for kind, wrong0, wrong1 in [
            ("gain", f0, f1 * (1 + ERROR_GAIN)),
            ("phase", f0, f1 * np.exp(1j * ERROR_PHASE)),
            ("sample", f0, f1 * turn1),
            ("labels", s0, s1),
        ]:
            d = wrong1 - wrong0
            errors[kind] += [abs(d.real) / err, abs(d.imag) / err]

    require(values, "T16: no boundary has both sides in an upchannelizer")
    results.append("slot scatter over the errors (applied): " + ", ".join(scatter))

    # A delay common to the boundary slots: the phase slope over sky frequency
    nu, phase, err = (np.array(x) for x in zip(*phases))
    w = 1 / err**2
    nu0 = (w * nu).sum() / w.sum()
    slope = (w * (nu - nu0) * phase).sum() / (w * (nu - nu0) ** 2).sum()
    slope_err = 1 / math.sqrt((w * (nu - nu0) ** 2).sum())
    values.append(("residual delay", slope / slope_err))
    results.append(
        f"residual delay {slope / (2 * math.pi) * 1e9:+.4f} ± "
        f"{slope_err / (2 * math.pi) * 1e9:.4f} ns over {len(nu)} slots"
    )

    threshold = sigma_threshold(len(values))
    bad = [f"{label}: {z:+.2f}σ" for label, z in values if not abs(z) <= threshold]
    for kind, z in errors.items():
        caught = int(np.sum(np.array(z) > threshold))
        results.append(
            f"deliberate error {kind}: {caught} of {len(z)} values beyond threshold"
        )
        require(caught > 0, f"T16: the deliberate error `{kind}` is not detected")
    results.append(f"{len(values)} values within {threshold:.2f}σ")
    require(
        not bad,
        f"{len(bad)} values beyond {threshold:.2f}σ: "
        + ", ".join(bad)
        + "\n  "
        + "\n  ".join(results),
    )
    return results
