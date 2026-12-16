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

The boundaries are those of the FRB output bands (`frb_output_schedule`), which include the
changes of upchannelization factor, and on the pathfinder the start of the U=8 N2 chain. The
tones check the boundaries where both slots pass through an upchannelizer; the pulse variants
check the FRB outputs, including the direct U=1 band.

See docs/integration-tests/T16-frequency-boundaries.md.
"""

import math

import numpy as np

from check_upchan import (
    FENGINE_NUM_TAPS,
    NOISE,
    chains,
    coherent_means,
    group_inputs,
    input_autocovariance,
    input_gains,
    input_model,
    num_groups,
    offset,
    output_gains,
    output_noise,
    read_chain,
    upchan_gains,
)
from kit import (
    large_seq,
    require,
    sigma_threshold,
    sky_frequency,
    upchan_response,
    value,
)

VARIANTS = ["tones"]
# A brighter tone than T11's, so that a 1 % gain step between two slots is significant
AMPLITUDE = 1.0
DIRECTION = [0.3, 0.2]
NUM_FRAMES = 8  # frames written of each upchannelizer
ERROR_GAIN = 0.01
ERROR_PHASE = 0.05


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


def variables(tel, config, variant):
    num_times = value(config, "num_times")
    channels, _ = boundary_channels(config)
    names = [f"{chain}_voltage" for chain, _, _ in chains(config)]
    num = num_groups(config)
    sources = [
        {
            "amplitude": AMPLITUDE,
            "direction": DIRECTION,
            "tone_cycles_per_frame": round(offset("offsets", k) * num_times),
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


def slot_factors(config, chain, U, means, num_rows, m, cycles, autocov):
    """The complex factor of measured over modelled tone [slot] of every slot of `chain`, its
    error per component, and the tone's turn in one output sample [slot]: the least-squares fit
    over the fine channels u and the inputs i of M_{s,u,i} m_{s,i}* / (G_u |m_{s,i}|²) to
    β_out R_u(δ_i), with M the coherent average and m = β_in g [slot, I] the input tone (T11).
    """
    gains = upchan_gains(config, chain)
    delta = cycles / value(config, "num_times")  # [I]
    response = upchan_response(U, np.arange(U)[:, None], delta[None, :])  # [U, I]
    power = np.abs(m) ** 2  # [slot, I]
    sigma_out, _, spectrum = output_noise(U, gains, autocov, delta * U)  # [U, I]
    on = power > 0
    safe = np.where(on, power, 1)
    measured = means * m.conj()[:, None, :] / (gains[None, :, None] * safe[:, None, :])
    amplitude = gains[:, None] * np.sqrt(power.mean(axis=0))[None, :] * np.abs(response)
    model = output_gains(amplitude, sigma_out) * response  # [U, I]
    # The variance per component of each measured value
    var_meas = spectrum[None] / (
        2 * num_rows * safe[:, None, :] * gains[None, :, None] ** 2
    )
    weight = np.where(on[:, None, :], np.abs(model[None]) ** 2 / var_meas, 0)
    total = weight.sum(axis=(1, 2))
    require(np.all(total > 0), f"{chain}: a slot without tones")
    factor = (
        np.where(on[:, None, :], model.conj()[None] * measured / var_meas, 0).sum(
            axis=(1, 2)
        )
        / total
    )
    # The data one output sample late: the tone of input i turns by -2π δ_i U
    turn = (weight * np.exp(-2j * np.pi * delta * U)[None, None, :]).sum(
        axis=(1, 2)
    ) / total
    return factor, 1 / np.sqrt(total), turn


def check(out_dir, var, config):
    channels = list(value(config, "frequency_channels"))
    _, boundaries = boundary_channels(config)
    sources = var["sources"]
    g, cycles, group = input_model(config, sources)
    beta_in = input_gains(g, group, len(sources))
    tone = beta_in[group] * (group >= 0) * g  # [F, I]
    autocov = input_autocovariance(config)
    # The other side of each boundary channel
    partner = {}
    for c in boundaries:
        partner[c - 1], partner[c] = c, c - 1

    # Per boundary channel in an upchannelizer: (chain, factor, error, turn, swapped factor)
    fits = {}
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
        f"{len(bad)} values beyond {threshold:.2f}σ:\n    " + "\n    ".join(bad),
    )
    return results
