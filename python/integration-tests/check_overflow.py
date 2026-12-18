"""T4 overflow: full-scale coherent input must saturate the outputs without wraparound, sign
flips, NaN or Inf.

Input, without noise (lib/testing/testSkySignal.hpp):
- `full_scale`: 7 + 7i on every input, constant, i.e. a coherent source at zenith at the centre
  of every coarse channel.
- `full_scale_tone`: an amplitude-7 tone from T2's BB source beam, at 1/128 cycles per sample (a
  fine-channel centre for U=64). The input repeats every 128 samples.

First-stage RFI excision is off: a signal of constant power has spectral kurtosis 0 and would be
flagged entirely, and the correlator would sum nothing.

Checks:
- n2k_correlation: V_ij = Σ_t E_i conj(E_j) over the sub-integration, exactly.
- Upchannelizer: wherever the predicted component exceeds ±(6.5 + UPCHAN_MARGIN) the output is
  ±7, wherever it exceeds 0.5 + UPCHAN_MARGIN in magnitude the output has its sign, and there
  is no -8. Away from rounding ties the output is the predicted value, rounded and clamped.
- BB: equal to the integer beamformer applied to the written phases A and scales S, exactly.
- FRB1: finite and at most the bound for int4 input (lib/stages/frb1IntensityBound.hpp).
- FRB2, FRB3 offset and scale: finite; FRB3: no no-data code (4 bits: -8, 8 bits: 0).

See docs/integration-tests/T4-overflow.md.
"""

import numpy as np

import check_phases
from kit import (
    NUM_TAPS,
    audit,
    decode_int4x2,
    frb1_weight,
    frb3_codes,
    check_reconstruction,
    input_factor,
    has_bb,
    large_seq,
    read_output,
    require,
    upchan_t_star,
    upchan_window,
    used_channels,
    value,
)

VARIANTS = ["full_scale", "full_scale_tone"]
PERIOD = 128  # input period in samples (both variants)
# The upchannelizer computes in float16; predictions within this margin of a rounding
# threshold are not checked
UPCHAN_MARGIN = 0.02
# The float16 rounding allowance of lib/stages/frb1IntensityBound.hpp
FRB1_TOLERANCE = 0.01


def variables(tel, config, variant):
    if variant == "full_scale":
        source = {
            "amplitude": 7 * np.sqrt(2),
            "phase": np.pi / 4,
            "direction": [0, 0],
            "tone_cycles_per_frame": 0,
        }
    else:
        source = {
            "amplitude": 7,
            "direction": check_phases.source_direction(config, "bb"),
            "tone_cycles_per_frame": value(config, "num_times") // PERIOD,
        }
    outputs = [f"upchan_U{U}_voltage" for U in config["upchan_factors"]]
    outputs += ["n2k_correlation"]
    outputs += ["bb_beams", "bb_phase", "bb_scale"] * has_bb(config)
    outputs += [
        "frb1_beams",
        "frb2_beams",
        "frb3_beams",
        "frb3_beams_offsetscale",
    ]
    if variant == "full_scale_tone":
        outputs.append("voltage")
    return {
        "first_fpga_seq_num": large_seq(config),
        "input_kind": "sky",
        "sources": [source],
        "rfi_excision_enabled": False,
        "outputs": outputs,
        "write_frames": {name: 1 for name in outputs},
    }


def input_period(out_dir, var, config):
    """One period of the input, E[t, F, P, D] for FPGA samples SEQ0 + t, t < PERIOD."""
    num_freqs = len(value(config, "frequency_channels"))
    num_dishes = value(config, "num_dishes")
    if "voltage" not in var["outputs"]:
        return np.full((PERIOD, num_freqs, 2, num_dishes), 7 + 7j)
    voltage = read_output(out_dir, "voltage")
    audit(voltage, first_seq=var["first_fpga_seq_num"])
    periods = voltage.data.reshape(-1, PERIOD, *voltage.data.shape[1:])
    require(
        np.all(periods == periods[:1]),
        f"voltage: the input does not repeat every {PERIOD} samples",
    )
    require(not np.any(int4_components(periods[0]) == -8), "voltage: -8")
    return decode_int4x2(periods[0])


def check_correlator(out_dir, e, results, failures):
    """V_ij = Σ_t E_i conj(E_j), stations i = p D + d, stored as 16x16 tiles of the lower
    triangle: [Tc, F, tile, ilo, jlo, re/im] with tile = ihi (ihi + 1) / 2 + jhi, ihi >= jhi
    (external/n2k/include/n2k/Correlator.hpp)."""
    corr = read_output(out_dir, "n2k_correlation")
    audit(corr)
    vis = corr.data.astype(np.int64)  # [Tc, F, tile, 16, 16, 2]
    num_times = corr.time_downsampling
    stations = e.reshape(PERIOD, e.shape[1], -1)  # [t, F, i]
    v = np.einsum("tfi,tfj->fij", stations, stations.conj()) * (num_times // PERIOD)
    num_blocks = stations.shape[2] // 16
    ihi, jhi = np.tril_indices(num_blocks)
    tiles = v.reshape(v.shape[0], num_blocks, 16, num_blocks, 16)[:, ihi, :, jhi]
    tiles = tiles.transpose(1, 0, 2, 3)  # [F, tile, ilo, jlo]
    predicted = np.stack([tiles.real, tiles.imag], axis=-1).round().astype(np.int64)
    wrong = vis != predicted[None]
    line = (
        f"n2k_correlation: {wrong.sum()} of {wrong.size} values differ from Σ E_i conj(E_j) "
        f"over {num_times} samples; |V| <= {np.abs(vis).max()} "
        f"(int32 limit {2 ** 31 - 1})"
    )
    if wrong.any():
        index = np.argwhere(wrong)[0]
        line += (
            f"  <- e.g. {vis[tuple(index)]} instead of {predicted[tuple(index[1:])]} "
            f"at [Tc, F, tile, ilo, jlo, c] = {index.tolist()}"
        )
        failures.append("n2k_correlation")
    results.append(line)


def components(z):
    return np.stack([z.real, z.imag])


def int4_components(data):
    """Real and imaginary parts [2, ...] of int4x2_swapped_withoffset bytes, as int8."""
    data = np.asarray(data, dtype=np.uint8)
    return np.stack([(data >> 4).astype(np.int8) - 8, (data & 0xF).astype(np.int8) - 8])


def check_upchan(out_dir, var, config, e, results, failures):
    """Ē_u(L) = (G_u/U) Σ_s W(s) exp(-2πi (u - (U-1)/2) s/U) E(L - (M-1) U/2 + s)."""
    SEQ0 = var["first_fpga_seq_num"]
    t_star = upchan_t_star(config)
    channels = list(value(config, "frequency_channels"))
    # Full-scale input is uniform across the array. Keep the actual quantized
    # power of one period for the independent FRB1 normalization check.
    powers = {1: np.array([98.0])}
    for U in config["upchan_factors"]:
        name = f"upchan_U{U}_voltage"
        out = read_output(out_dir, name)
        audit(out, upchan_factor=U, first_seq=SEQ0 + t_star)
        ebar = int4_components(used_channels(out, 1))  # [C, Tbar, Fbar, P, D]
        coarse = np.atleast_1d(out.attr("coarse_freq"))
        num_coarse = len(coarse) // U
        local = [channels.index(c) for c in coarse.reshape(num_coarse, U)[:, 0]]

        gain = np.array(
            value(config, f"run_set_upchan_U{U}_gain")["upchan_gain"], dtype=float
        )
        s = np.arange(NUM_TAPS * U)
        c = np.arange(U) - (U - 1) / 2
        kernel = (
            np.float16(gain).astype(float)[:, None]
            / U
            * upchan_window(NUM_TAPS, U)[None, :]
            * np.exp(-2j * np.pi * np.outer(c, s) / U)
        )  # [U, MU]
        # The output repeats every PERIOD / U samples
        num_out = PERIOD // U
        start = out.fpga_seq_num - (NUM_TAPS - 1) * U // 2 - SEQ0
        window = (start + U * np.arange(num_out)[:, None] + s[None, :]) % PERIOD
        predicted = np.einsum("us,jsfpd->jfupd", kernel, e[:, local][window])
        predicted = components(predicted)[:, None]  # [C, 1, j, F, U, P, D]
        measured = ebar.reshape(2, -1, num_out, num_coarse, U, *ebar.shape[3:])

        if var["sources"][0]["tone_cycles_per_frame"] == 0:
            sample = measured[:, 0, :, 0, :, 0, 0].astype(float)
            powers[U] = (sample**2).sum(axis=0).mean(axis=0)
        nodata = np.count_nonzero(measured == -8)
        high = predicted > 6.5 + UPCHAN_MARGIN
        low = predicted < -6.5 - UPCHAN_MARGIN
        signed = np.abs(predicted) > 0.5 + UPCHAN_MARGIN
        tie = np.abs(np.abs(predicted) % 1 - 0.5) < UPCHAN_MARGIN
        num_bad_high = np.count_nonzero(high & (measured != 7))
        num_bad_low = np.count_nonzero(low & (measured != -7))
        num_flipped = np.count_nonzero(
            signed & (np.sign(measured) != np.sign(predicted))
        )
        num_unrounded = np.count_nonzero(
            ~tie & (measured != np.clip(np.rint(predicted), -7, 7))
        )
        size = measured.size
        num_high = np.count_nonzero(np.broadcast_to(high | low, measured.shape))
        line = (
            f"{name}: {num_high / size:.1%} predicted beyond ±{6.5 + UPCHAN_MARGIN} "
            f"(max |pred| {np.abs(predicted).max():.1f}), "
            f"{np.count_nonzero(np.abs(measured) == 7) / size:.1%} at ±7; "
            f"{num_bad_high + num_bad_low} not saturated, {num_flipped} sign flips, "
            f"{nodata} -8, {num_unrounded} not clamp(round(pred)) away from ties"
        )
        if num_bad_high or num_bad_low or num_flipped or nodata or num_unrounded:
            line += "  <- wrong saturation or rounding"
            failures.append(name)
        results.append(line)

    return powers


def check_bb(out_dir, var, config, e, results):
    """Compare both components to the fixed-point beamformer, including ties and clipping."""
    bb = read_output(out_dir, "bb_beams")
    phase = read_output(out_dir, "bb_phase")
    scale = read_output(out_dir, "bb_scale")
    for out in (bb, phase, scale):
        audit(out, first_seq=var["first_fpga_seq_num"])
    a = phase.data[0, ..., 0].astype(float) + 1j * phase.data[0, ..., 1]
    norm = np.sqrt((a.real**2 + a.imag**2).sum(axis=-1))
    require((norm > 0).all(), "bb_phase: zero weights")
    expected = np.rint(value(config, "bb_gain") * 2**24 / norm)
    require(
        np.array_equal(scale.data[0], expected), "bb_scale: wrong gain normalization"
    )
    total = components(np.einsum("fpbd,tfpd->tfpb", a, e)).astype(np.int64)
    raw = (total * scale.data[0] + 2**23) >> 24
    limit = 127 if bb.data.dtype == np.int8 else 7
    predicted = np.clip(raw, -limit, limit)
    data = np.moveaxis(bb.data, -1, 0) if limit == 127 else int4_components(bb.data)
    measured = data.transpose(0, 1, 5, 3, 4, 2).reshape(2, -1, PERIOD, *raw.shape[2:])
    wrong = np.count_nonzero(measured != predicted[:, None])
    require(wrong == 0, f"bb_beams: {wrong} components differ from integer prediction")
    results.append(
        f"bb_beams: exact, {(np.abs(raw) > limit).mean():.2%} clamped at ±{limit}"
    )


def direct_limits(power, samples):
    """Bound the U=1 kernel's half-precision sum of identical powers (frb.jl)."""
    # Bound each FFT result before the time sum. Each muladd rounds to half once.
    limits = np.float16(power * np.array([1 - FRB1_TOLERANCE, 1 + FRB1_TOLERANCE]))
    increment = limits.astype(float) * float(np.float16(1 / samples))
    total = np.zeros(2)
    for _ in range(samples):
        total = (total + increment).astype(np.float16).astype(float)
    return total


def check_full_scale(intensity, expected, direct, samples):
    """The uniform full-scale signal adds coherently at the origin of the spatial FFT."""
    require((expected > 0).any(), "frb1_beams: no predicted signal")
    peak = intensity[:, :, 0, 0]
    lo = expected * (1 - FRB1_TOLERANCE)
    hi = expected * (1 + FRB1_TOLERANCE)
    if direct.any():
        lo[direct], hi[direct] = direct_limits(expected[direct][0], samples)
    wrong = (peak < lo - 2**-23) | (peak > hi + 2**-23)
    require(
        np.isfinite(peak).all() and not wrong.any(),
        f"frb1_beams: full-scale zenith power differs from prediction in {wrong.sum()} samples",
    )


def check_illuminated(data, illuminated):
    """Require power in a beam at every illuminated frequency and time."""
    require(illuminated.any(), "frb2_beams: no illuminated frequencies")
    peak = data.max(axis=1)[:, illuminated, :]
    require((peak > 0).all(), "frb2_beams: missing response in an illuminated slot")


def check_frb(out_dir, var, config, powers, results, failures):
    SEQ0 = var["first_fpga_seq_num"]
    t_star = upchan_t_star(config)

    # FRB1 [Ttilde, Fbar, beamQ, beamP]. For weights of magnitude w on the D dishes of an M x N
    # grid and |E| <= 7 sqrt(2), I <= 98 / (4 M N) · P · (w D)²  (lib/stages/frb1IntensityBound.hpp).
    # w is |`kit.frb1_weight`|.
    frb1 = read_output(out_dir, "frb1_beams")
    audit(frb1, first_seq=SEQ0 + t_star)
    intensity = used_channels(frb1, 1).astype(np.float64)
    M, N = intensity.shape[3] // 2, intensity.shape[2] // 2
    num_dishes = len(config["telescope"]["dish_inputs"])
    weight = abs(complex(*frb1_weight(config)))
    bound = 98 / (4 * M * N) * 2 * (num_dishes * weight) ** 2
    peak = intensity.max()
    line = f"frb1_beams: max I {peak:.1f}, bound {bound:.1f} (ratio {peak / bound:.4f})"
    if not peak <= bound * (1 + FRB1_TOLERANCE):
        line += "  <- above the bound"
        failures.append("frb1_beams")
    results.append(line)

    require(peak > 0, "frb1_beams: no power")
    constant = var["sources"][0]["tone_cycles_per_frame"] == 0
    if constant:
        factor = np.atleast_1d(frb1.attr("freq_upchan_factor"))
        index = np.atleast_1d(frb1.attr("freq_upchan_index"))
        expected = np.empty(len(factor))
        for u in np.unique(factor):
            group = powers[input_factor(config, u)].reshape(u, -1).mean(axis=1)
            expected[factor == u] = group[index[factor == u]] * bound / 98
        check_full_scale(
            intensity, expected, factor == 1, value(config, "frb_downsampling_factor")
        )

    frb2 = read_output(out_dir, "frb2_beams")
    audit(frb2, first_seq=SEQ0 + t_star)
    data = used_channels(frb2, 2)
    coarse = np.atleast_1d(frb2.attr("coarse_freq"))
    if constant:
        check_illuminated(data, expected > 0)
    for channel in np.unique(coarse):
        require(
            (data[:, :, coarse == channel].max(axis=(1, 2)) > 0).all(),
            f"frb2_beams: no signal in coarse channel {channel}",
        )
    results.append(check_reconstruction(data, True, frb3_codes(out_dir, len(coarse))))


def check(out_dir, var, config):
    results = []
    failures = []
    e = input_period(out_dir, var, config)
    check_correlator(out_dir, e, results, failures)
    powers = check_upchan(out_dir, var, config, e, results, failures)
    if "bb_beams" in var["outputs"]:
        check_bb(out_dir, var, config, e, results)
    check_frb(out_dir, var, config, powers, results, failures)
    require(
        not failures,
        f"{len(failures)} outputs wrong:\n    " + "\n    ".join(results),
    )
    return results
