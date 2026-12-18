"""Shared helpers for the X-engine integration tests.

Reads the HDF5 files written by ``hdf5FileWrite`` (see
docs/sphinx/user/file_formats/hdf5_frames.rst), decodes kotekan's element types, and labels
samples with their FPGA sequence numbers.
"""

import ast
import functools
import glob
import math
import operator
import os

import h5py
import hdf5plugin  # noqa: F401 (registers the bitshuffle filter used by hdf5FileWrite)
import numpy as np


class CheckFailed(Exception):
    pass


def require(condition, message):
    """Fail the check with `message` unless `condition` holds."""
    if not condition:
        raise CheckFailed(message)


class Output:
    """One written buffer: the frames' data, dimension names and per-frame attributes.

    `data` holds all frames concatenated along axis 0. For a single file the attributes are
    stored once; for per-frame files `frame_attrs` lists every frame's attributes.
    """

    def __init__(self, name, data, attrs, frame_attrs):
        self.name = name
        self.data = data
        self.attrs = attrs
        self.frame_attrs = frame_attrs
        self.dim_names = [str(n) for n in attrs["dim_names"]]
        self.type = str(attrs["type"])

    def attr(self, key):
        return self.attrs[key]

    @property
    def fpga_seq_num(self):
        return int(self.attrs["fpga_seq_num"])

    @property
    def time_downsampling(self):
        return int(self.attrs["time_downsampling_fpga"])


def _str(value):
    return value.decode() if isinstance(value, bytes) else value


def _read_attrs(dset):
    attrs = {}
    for key, value in dset.attrs.items():
        if isinstance(value, np.ndarray) and value.dtype.kind in "SO":
            value = [_str(v) for v in value]
        attrs[key] = _str(value)
    return attrs


def read_output(out_dir, name):
    """Read output `name` from `out_dir`, as a single file or as per-frame files."""
    single = os.path.join(out_dir, name + ".h5")
    if os.path.exists(single):
        files = [single]
    else:
        files = list(frame_files(out_dir, name).values())
    require(files, f"{name}: no output files in {out_dir}")
    datas = []
    frame_attrs = []
    for filename in files:
        with h5py.File(filename, "r") as f:
            dset = f[name]
            datas.append(dset[()])
            frame_attrs.append(_read_attrs(dset))
    data = datas[0] if len(datas) == 1 else np.concatenate(datas, axis=0)
    return Output(name, data, frame_attrs[0], frame_attrs)


def frame_files(out_dir, name):
    """The per-frame files of output `name` by frame number, the number of the frame among all
    frames the writer received (hdf5FileWrite names them `<name>.<frame>.h5`)."""
    files = glob.glob(os.path.join(out_dir, name + ".[0-9]*.h5"))
    frames = dict(sorted((int(f.rsplit(".", 2)[1]), f) for f in files))
    require(len(frames) == len(files), f"{name}: duplicate frame number")
    return frames


def read_frame(filename, name):
    """One per-frame file of output `name`, as an `Output` of one frame."""
    with h5py.File(filename, "r") as f:
        dset = f[name]
        attrs = _read_attrs(dset)
        return Output(name, dset[()], attrs, [attrs])


def read_n2(out_dir, name="n2_vis"):
    """The N2 integrations (`<name>.<k>.h5`, `name` n2_vis or n2_U8_vis) by `fpga_start_tick`:
    lists of (freq_id, attrs, vis, weight, flags), sorted by freq_id; vis is [product, 2] (real,
    imaginary)."""
    integrations = {}
    for filename in sorted(glob.glob(os.path.join(out_dir, name + ".*.h5"))):
        with h5py.File(filename, "r") as f:
            attrs = dict(f.attrs)
            entry = (
                int(attrs["freq_id"]),
                attrs,
                f["vis"][()],
                f["weight"][()],
                f["flags"][()],
            )
        integrations.setdefault(int(attrs["fpga_start_tick"]), []).append(entry)
    require(integrations, f"{name}: no output files")
    return {k: sorted(v, key=lambda e: e[0]) for k, v in sorted(integrations.items())}


def used_channels(output, axis):
    """`output.data` restricted to the frequency slots listed in `coarse_freq`. Buffers are
    sized for the largest channel count; the remaining slots hold no data."""
    num = len(np.atleast_1d(output.attr("coarse_freq")))
    return output.data[(slice(None),) * axis + (slice(num),)]


def decode_int4x2(data):
    """Decode int4x2_swapped_withoffset bytes: real in the high nibble, imaginary in the low,
    both offset by 8 (so 0x00 is -8-8i, the no-data value)."""
    data = np.asarray(data, dtype=np.uint8)
    re = (data >> 4).astype(np.int8) - 8
    im = (data & 0xF).astype(np.int8) - 8
    return re + 1j * im


def decode_bb(data):
    """BB has an explicit component axis for int8 and packed nibbles for int4."""
    if data.dtype == np.int8:
        require(data.shape[-1] == 2, "bb_beams: missing component axis")
        return data[..., 0].astype(np.float32) + 1j * data[..., 1]
    return decode_int4x2(data)


def frame_seq_nums(output):
    """The first FPGA sequence number of every frame (per-frame files only)."""
    return np.array([int(a["fpga_seq_num"]) for a in output.frame_attrs])


def audit(output, upchan_factor=None, first_seq=None, frequency_channels=None):
    """Metadata checks that apply to every output."""
    name = output.name
    if output.type.startswith("float"):
        require(np.all(np.isfinite(output.data)), f"{name}: contains NaN or Inf")
    if len(output.frame_attrs) > 1:
        seqs = frame_seq_nums(output)
        step = (
            output.data.shape[0] // len(output.frame_attrs) * output.time_downsampling
        )
        require(
            np.all(np.diff(seqs) == step),
            f"{name}: frames are not contiguous: fpga_seq_num {seqs.tolist()}",
        )
    if first_seq is not None:
        require(
            output.fpga_seq_num == first_seq,
            f"{name}: first fpga_seq_num is {output.fpga_seq_num}, expected {first_seq}",
        )
    if "coarse_freq" in output.attrs and frequency_channels is not None:
        coarse = np.atleast_1d(output.attr("coarse_freq"))
        valid = coarse[coarse >= 0]
        require(
            np.all(np.isin(valid, frequency_channels)),
            f"{name}: coarse_freq {sorted(set(valid.tolist()) - set(frequency_channels))} "
            "are not configured channels",
        )
    if upchan_factor is not None and "freq_upchan_factor" in output.attrs:
        factor = np.atleast_1d(output.attr("freq_upchan_factor"))
        index = np.atleast_1d(output.attr("freq_upchan_index"))
        used = factor > 0
        require(
            np.all(factor[used] == upchan_factor),
            f"{name}: freq_upchan_factor {sorted(set(factor[used].tolist()))} != {upchan_factor}",
        )
        require(
            np.all((0 <= index[used]) & (index[used] < upchan_factor)),
            f"{name}: freq_upchan_index out of range [0, {upchan_factor})",
        )


def output_channels(config, name):
    """Ordered metadata for the populated slots, independent of the files being checked."""
    channels = value(config, "frequency_channels")
    if name.endswith(("_positions", "_ids")):
        return None
    if name.startswith("hfb"):
        return fine_channels(config, "upchan_hfb")
    if name.startswith("upchan_U"):
        u = int(name.split("_")[1][1:])
        lo, hi = config["upchan_channel_ranges"][u]
        factor = u if name.endswith("voltage") else 1
        return [(c, factor, j) for c in channels if lo <= c < hi for j in range(factor)]
    if name.startswith("frb1_U"):
        u = int(name.split("_")[1][1:])
        return [slot for slot in fine_channels(config) if slot[1] == u]
    if name.startswith("frb"):
        return fine_channels(config)
    if name in (
        "voltage",
        "bb_beams",
        "bb_phase",
        "bb_scale",
        "pl_mask",
        "pl_expanded_mask",
        "bb_pl_mask",
    ):
        return [(c, 1, 0) for c in channels]
    return None


def audit_frame(name, attrs, seq, step, channels):
    for key, expected in (("fpga_seq_num", seq), ("time_downsampling_fpga", step)):
        require(
            key in attrs and attrs[key] == expected,
            f"{name}: {key} is {attrs.get(key)}, expected {expected}",
        )
    if channels is not None:
        for key, expected in zip(
            ("coarse_freq", "freq_upchan_factor", "freq_upchan_index"), channels
        ):
            require(
                key in attrs and np.array_equal(np.atleast_1d(attrs[key]), expected),
                f"{name} at {seq}: wrong or missing {key}",
            )


def audit_files(directory, var, config):
    """Audit the writer schedule before any checker uses the recorded metadata as labels."""
    for name in var["outputs"]:
        writer = config["write_data"]["write_" + name]
        count = int(writer["max_frames"])
        x, y = writer.get("write_x_frames", 1), writer.get("per_y_frames", 1)
        frames = [k for k in range(count) if k % y < x]
        files = frame_files(directory, name)
        single = writer.get("create_single_file", True)
        path = os.path.join(directory, name + ".h5")
        require(
            bool(frames)
            and single == os.path.exists(path)
            and list(files) == ([] if single else frames),
            f"{name}: missing or unexpected frames",
        )
        start = var["first_fpga_seq_num"]
        if name in ("n2_vis", "n2_U8_vis"):
            (accumulate,) = [
                s
                for s in find_stages(config, "N2Accumulate")
                if s["out_buf"] == writer["in_buf"]
            ]
            length = accumulate["num_subintegrations_per_bin"] * value(
                config, "n2k_samples_per_data_set"
            )
            channels = value(config, "frequency_channels")
            fine = [0] * len(channels)
            if name == "n2_U8_vis":
                # The fine channels of the U=8 chain, which starts one frame later
                lo, hi = value(config, "n2k_U8_min_channel"), value(
                    config, "n2k_U8_max_channel"
                )
                channels = [c for c in channels[lo:hi] for _ in range(8)]
                fine = list(range(8)) * (hi - lo)
                start += value(config, "num_times")
            first = -(-start // length) * length
            for k, filename in files.items():
                with h5py.File(filename, "r") as f:
                    require(
                        f.attrs["freq_id"] == channels[k % len(channels)]
                        and f.attrs.get("freq_upchan_index", 0)
                        == fine[k % len(channels)]
                        and f.attrs["fpga_start_tick"]
                        == first + k // len(channels) * length
                        and f.attrs["frame_length_fpga_ticks"] == length,
                        f"{name}: wrong frequency or integration at frame {k}",
                    )
            continue
        if name.startswith(("upchan_", "frb", "hfb")):
            start += upchan_t_star(config)
        buf = value(config, writer["in_buf"])
        if "extents" in buf:
            shape = tuple(int(expression(config, n)) for n in buf["extents"])
            scales = tuple(int(expression(config, n)) for n in buf["dimscalings"])
        else:
            # Upchannelized PL masks are byte-packed standard buffers.
            u = int(name.split("_")[1][1:])
            shape = (
                value(config, "num_times") // (64 * u),
                value(config, f"upchannelizer_U{u}_max_num_channels"),
                value(config, "num_polarizations"),
                value(config, "num_dishes") // 8,
                8,
            )
            scales = (64 * u, 1, 1, 8, 8 * u)
        if name == "frb2_beams":
            tds = value(config, "frb_downsampling_factor")
            require(
                shape[-1] == 256 and scales == (256 * tds, 1, 1, tds),
                "frb2_beams: wrong time strides in config",
            )
        step = scales[0]
        stride = step * shape[0]
        if name.endswith(("_positions", "_ids")):
            lifetime = (
                "bb_phase_lifetime_in_samples"
                if name.startswith("bb")
                else name.split("_")[0] + "_weights_lifetime_in_samples"
            )
            step = stride = value(config, lifetime)
        slots = output_channels(config, name)
        if name == "frb_pl_mask":
            # cudaPLMaskFRB1 labels every allocated slot, including the unused tail.
            require(len(slots) <= shape[1], "frb_pl_mask: too few frequency slots")
            slots += [(-1, -1, -1)] * (shape[1] - len(slots))
        labels = np.asarray(slots).T if slots is not None else None
        for k, filename in ({0: path} if single else files).items():
            with h5py.File(filename, "r") as f:
                d = f[name]
                expected_shape = (shape[0] * count, *shape[1:]) if single else shape
                require(
                    d.shape == expected_shape,
                    f"{name}: shape {d.shape}, expected {expected_shape}",
                )
                attrs = _read_attrs(d)
                if "extents" in buf:
                    require(
                        np.array_equal(attrs["dim_scalings"], scales)
                        and attrs["dim_names"] == buf["dimnames"],
                        f"{name}: incorrect dimension labels or strides",
                    )
                if name == "bb_pointing":
                    continue
                audit_frame(name, attrs, start + k * stride, step, labels)
                if single and count > 1:
                    group = f["frame_metadata"]
                    keys = ["fpga_seq_num", "time_downsampling_fpga"]
                    if labels is not None:
                        keys += [
                            "coarse_freq",
                            "freq_upchan_factor",
                            "freq_upchan_index",
                        ]
                    for key in keys:
                        column = group[key.upper()]
                        require(
                            len(column) == count,
                            f"{name}: wrong number of rows for {key}",
                        )
                        for i in range(0, count, 32):
                            rows = column[i : i + 32]
                            expected = (
                                start + stride * np.arange(i, i + len(rows))
                                if key == "fpga_seq_num"
                                else attrs[key]
                            )
                            require(
                                np.array_equal(
                                    rows, np.broadcast_to(expected, rows.shape)
                                ),
                                f"{name}: wrong {key} at frames {i} to {i+len(rows)-1}",
                            )


def power_centroid(labels, power):
    """The power-weighted mean of the sample labels, and the labels with non-zero power."""
    total = power.sum()
    require(total > 0, "no signal power")
    return float((labels * power).sum() / total), labels[power > 0]


C0 = 299792458.0  # speed of light [m/s]


NUM_TAPS = 4  # kotekan::upchan_default_num_taps


def output_alignment(config):
    """The upchannelizer output alignment `upchan_output_alignment` (default 1, CHIME: 3 frames),
    in FPGA samples."""
    return (
        value(config, "upchan_output_alignment")
        if "upchan_output_alignment" in config
        else 1
    )


def upchan_t_star(config):
    """The upchannelizer output offset T* = (taps - 1) U_max / 2, rounded up to a multiple of
    the output alignment (`upchan_output_offset`)."""
    align = output_alignment(config)
    t_star = (NUM_TAPS - 1) * value(config, "max_upchannelization_factor") // 2
    return -(-t_star // align) * align


def hfb_upchan_factors(config):
    """The upchannelization factors of the HFB chain (CHIME: [128]; none elsewhere)."""
    return config.get("upchan_hfb", {}).get("upchan_factors", [])


def n2_inputs(config):
    """Beamformer input indices in the order N2Accumulate writes the stations."""
    d = value(config, "num_dishes")
    inputs = np.arange(2 * d)
    if find_stages(config, "N2Accumulate")[0].get("output_order") == "CHIMECylinder":
        feeds = value(config, "num_dishes_y")
        return inputs.reshape(2, -1, feeds).transpose(1, 0, 2).ravel()
    return inputs


def input_factor(config, output_factor):
    """PFB factor feeding an FRB output band. The U=1 path bypasses the PFB."""
    if output_factor == 1:
        return 1
    start, end = config["frb_output_schedule"]["upchan_channel_ranges"][output_factor]
    matches = [
        u
        for u, (lo, hi) in config["upchan_channel_ranges"].items()
        if lo <= start and end <= hi and u % output_factor == 0
    ]
    require(len(matches) == 1, f"no unique PFB for U={output_factor}")
    return matches[0]


def large_seq(config):
    """A large start FPGA sequence number. N2Accumulate needs frames to start at multiples of
    the frame length, and the voltage stream must start at a multiple of the upchannelizer
    output alignment; 7 frames past 2**33, rounded up to both, aligns it with no lifetime or
    integration."""
    step = math.lcm(value(config, "num_times"), output_alignment(config))
    return -(-(2**33 + 7 * value(config, "num_times")) // step) * step


def value(config, key, block=None):
    """A top-level config value, or one in the top-level `block`; kotekan arithmetic expressions
    such as `5.0 / 4` that refer to other top-level values are evaluated. A key that is not at
    the top level is looked up in the top-level blocks (CHIME's `FRB`), and expressions there
    refer to that block first."""
    scope = config if block is None else config[block]
    if key not in scope and block is None:
        blocks = [b for b, v in config.items() if isinstance(v, dict) and key in v]
        require(blocks, f"config: no value {key}")
        return value(config, key, blocks[0])
    v = scope[key]
    return expression(config, v, block)


def expression(config, v, block=None):
    if not isinstance(v, str):
        return v

    # Kotekan divides integer operands as integers, including nested block counts.
    def evaluate(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name):
            scope = block if block is not None and node.id in config[block] else None
            return value(config, node.id, scope)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -evaluate(node.operand)
        if isinstance(node, ast.BinOp):
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Div):
                ratio = left / right
                return (
                    int(ratio)
                    if isinstance(left, int) and isinstance(right, int)
                    else ratio
                )
            op = {
                ast.Add: operator.add,
                ast.Sub: operator.sub,
                ast.Mult: operator.mul,
            }.get(type(node.op))
            if op is not None:
                return op(left, right)
        raise CheckFailed(f"unsupported config expression {v}")

    return evaluate(ast.parse(v, mode="eval").body)


def has_bb(config):
    """Whether the config has the baseband beamformer."""
    return "host_bb_beams_buffer" in config


def frb1_swap_MN(config):
    """Whether FRB1 beam axis P (M) runs along grid y instead of x (CHIME)."""
    return value(config, "frb1_num_beams_P") != 2 * value(config, "num_dishes_x")


def has_value(config, key):
    """Whether `key` is a top-level value or one in a top-level block (see `value`)."""
    return key in config or any(
        isinstance(v, dict) and key in v for v in config.values()
    )


def has_command(config, name):
    """Whether any cudaProcess stage of the config runs the GPU command `name`."""
    if isinstance(config, dict):
        return config.get("name") == name or any(
            has_command(v, name) for v in config.values()
        )
    if isinstance(config, list):
        return any(has_command(v, name) for v in config)
    return False


def find_stages(config, kotekan_stage):
    """The config blocks of every stage of type `kotekan_stage`, at any depth."""
    found = []
    for v in config.values():
        if isinstance(v, dict):
            if v.get("kotekan_stage") == kotekan_stage:
                found.append(v)
            found += find_stages(v, kotekan_stage)
    return found


def frb1_weight(config):
    """The FRB1 weight [re, im] of every dish: `frb1_input_scale` (setFRB1Phase), or for CHIME
    the default feed gain of loadFeedGains (the tests have no gain files) times the
    `scaling_factor` of processFRBFeedGains."""
    gains = find_stages(config, "loadFeedGains")
    if not gains:
        return [value(config, "frb1_input_scale"), 0.0]
    stage = config["run_process_frb1_U16_phase"]
    scale = stage.get("scaling_factor", 1.0)
    if isinstance(scale, str):
        scale = expression(config, scale)
    re, im = gains[0]["default_gains"]
    return [scale * re, scale * (-im if stage.get("conjugate_gains", False) else im)]


def dish_positions(config):
    """Dish positions [D, 3] in the grid frame, and which dishes exist, from
    `telescope.dish_inputs`. Dishes listed with `type: Missing` do not exist."""
    tel = config["telescope"]
    num_dishes = value(config, "num_dishes")
    dx = float(tel["dish_separation_x_m"])
    dy = float(tel["dish_separation_y_m"])
    pos = np.zeros((num_dishes, 3))
    exists = np.zeros(num_dishes, dtype=bool)
    for dish in tel["dish_inputs"]:
        if dish["type"] == "Missing":
            continue
        d = dish["dish_idx"]
        disp = dish["feed_pos_disp_m"]
        pos[d] = [
            dx * dish["grid_x_idx"] + disp[0],
            dy * dish["grid_y_idx"] + disp[1],
            disp[2],
        ]
        exists[d] = True
    return pos, exists


def channel_width(config):
    return value(config, "adc_frequency") / value(config, "num_samples_per_frame")


def sky_frequency(config, channels, f_tone=0):
    """The sky frequency (Hz) of `f_tone` cycles per sample in coarse `channels`. As in
    `Telescope`, Nyquist zone z (`telescope.nyquist_zone`, default 1) starts at floor(z/2) times
    the ADC frequency and counts up in odd and down in even zones (CHIME)."""
    zone = config["telescope"].get("nyquist_zone", 1)
    sign = 1 if zone % 2 else -1
    return zone // 2 * value(config, "adc_frequency") + sign * (
        np.asarray(channels) + f_tone
    ) * channel_width(config)


def direction_vector(direction):
    nx, ny = direction
    return np.array([nx, ny, np.sqrt(1 - nx**2 - ny**2)])


def zone_sign(config):
    """+1 in odd and -1 in even Nyquist zones (`telescope.nyquist_zone`, default 1). A source in
    direction n has the voltages exp(+zone_sign 2πi ν n·r / c), see Telescope::nyquist_zone.
    """
    return 1 if config["telescope"].get("nyquist_zone", 1) % 2 else -1


def geometric_delay(config, directions, pos):
    """The delay τ = -zone_sign n·r / c (s) [..., D] of sources in `directions` [..., 3] (unit
    vectors) at the dishes at `pos` [D, 3]: their voltages are exp(-2πi ν τ), as
    lib/testing/testSkySignal.hpp generates them."""
    return -zone_sign(config) * (np.asarray(directions) @ pos.T) / C0


def geometric_phases(config, direction, frequencies):
    """exp(-2πi ν τ_d) (`geometric_delay`) for frequencies [F] (Hz) and all dishes: [F, D].
    Missing dishes get 0."""
    pos, exists = dish_positions(config)
    delay = geometric_delay(config, direction_vector(direction), pos)
    return np.exp(-2j * np.pi * np.outer(frequencies, delay)) * exists


def array_factor(config, directions, beam_direction, frequencies, weights=None):
    """The response AF = Σ_d w_d exp(2πi ν (τ_d(n_b) - τ_d(n))) [F, N] of a beam steered at
    `beam_direction` n_b (calcBBPhase) to a unit tone from each of `directions` [N, 2] at
    `frequencies` [F] (Hz), with the delays of `geometric_delay`. The weights w_d [D] default to
    1; Missing dishes get 0."""
    pos, exists = dish_positions(config)
    w = exists * (1.0 if weights is None else np.asarray(weights))
    n = np.array([direction_vector(d) for d in np.atleast_2d(directions)])  # [N, 3]
    delay = geometric_delay(
        config, direction_vector(beam_direction), pos
    ) - geometric_delay(
        config, n, pos
    )  # [N, D]
    nus = np.atleast_1d(np.asarray(frequencies, dtype=float))
    return np.array([np.exp(2j * np.pi * nu * delay) @ w for nu in nus])


def grid_beam_direction(config, prefix, bx, by):
    """The position of beam (bx, by) of a `grid_degrees` beam grid (setBBBeams, setFRBBeams)
    with `<prefix>_num_beams_x`, `<prefix>_beam_separation_x` etc."""
    angles = []
    for b, axis in [(bx, "x"), (by, "y")]:
        num = value(config, f"{prefix}_num_beams_{axis}")
        sep = value(config, f"{prefix}_beam_separation_{axis}")
        angles.append(np.radians(-sep * (num - 1) / 2 + sep * b))
    return [float(np.sin(a)) for a in angles]


def frb2_beam_positions(config):
    """The FRB2 beam positions [R, 2] that setFRBBeams produces for its `grid_degrees` or
    `manual` mode."""
    stage = find_stages(config, "setFRBBeams")[0]
    if stage["mode"] == "manual":
        return np.array([[b["x_dir_grid"], b["y_dir_grid"]] for b in stage["beams"]])
    num_x, num_y = value(config, "frb2_num_beams_x"), value(config, "frb2_num_beams_y")
    return np.array(
        [
            grid_beam_direction(config, "frb2", bx, by)
            for by in range(num_y)
            for bx in range(num_x)
        ]
    )


def fine_channels(config, schedule=None):
    """(coarse channel, U, u) of every FRB2 fine channel in the order of cudaCalcFRB2Weights for
    upchannelization schedule `schedule` (a top-level block such as `upchan_hfb`, default: the
    top level): for each coarse channel, in local order, u = 0..U-1 for each factor U, or
    (channel, 1, 0) without upchannelization."""
    block = (
        config.get("frb_output_schedule", config)
        if schedule is None
        else config[schedule]
    )
    ranges = {int(U): r for U, r in block["upchan_channel_ranges"].items()}
    slots = []
    for chan in value(config, "frequency_channels"):
        upchan = [
            U for U in block["upchan_factors"] if ranges[U][0] <= chan < ranges[U][1]
        ]
        slots += [(chan, U, u) for U in upchan for u in range(U)] or [(chan, 1, 0)]
    return slots


def frb2_frequencies(config, schedule=None):
    """Sky frequency at each output bin centre, in baseband order."""
    return np.array(
        [
            sky_frequency(config, chan, (u + 0.5) / U - 0.5)
            for chan, U, u in fine_channels(config, schedule)
        ],
        dtype=np.float32,
    )


def frb2_ufunc(M, theta):
    """U(p, M, θ) [..., 2M] (float32) for p = 0..2M-1 and θ [...] (float32) as
    cudaCalcFRB2WeightsKernel.cu computes it: (1/M) Σ_{s=0..M} A_s cos(π (2θ - p) s / M) with
    A_0 = A_M = 1/2 and A_s = 1 otherwise, by the cosine recurrence in float32 (fmaf emulated in
    float64)."""
    f32 = np.float32
    x = (
        f32(2) * np.asarray(theta, f32)[..., None] - np.arange(2 * M, dtype=f32)
    ) / f32(M)
    c1 = np.cos(np.pi * x.astype(float)).astype(f32)
    two_c1 = (2 * c1).astype(float)
    cprev, ccur = np.ones_like(c1), c1
    acc = np.full_like(c1, 0.5)
    for _ in range(1, M):
        acc = acc + ccur
        cprev, ccur = ccur, (two_c1 * ccur - cprev).astype(f32)
    return (acc + f32(0.5) * ccur) / f32(M)


def frb2_weights(config, beam_positions, frequencies):
    """The FRB2 weights W2 [F, R, Q, P] (float16) of cudaCalcFRB2Weights for beams at
    `beam_positions` [R, 2] and `frequencies` [F] (Hz): W2 = U(p, M, θ_M) U(q, N, θ_N) with
    θ_M = M (n·σ_M) ν / c (float32), σ_M the dish separation along M (grid x, or grid y with
    `frb1_swap_MN`) times -zone_sign, and U (`frb2_ufunc`) as the kernel computes it. The result has F R P Q
    elements: pass subsets of the beams or frequencies for large arrays."""
    tel = config["telescope"]
    sep = [
        np.float32(-zone_sign(config) * tel["dish_separation_x_m"]),
        np.float32(-zone_sign(config) * tel["dish_separation_y_m"]),
    ]
    num = [value(config, "num_dishes_x"), value(config, "num_dishes_y")]
    axis_M, axis_N = (1, 0) if frb1_swap_MN(config) else (0, 1)
    positions = np.asarray(beam_positions, dtype=np.float32)
    wavelength = np.float32(C0) / np.asarray(frequencies, dtype=np.float32)  # [F]

    def u_func(axis):
        theta = (
            np.float32(num[axis])
            * (positions[:, axis] * sep[axis])
            / wavelength[:, None]
        )
        return frb2_ufunc(num[axis], theta)  # [F, R, 2M]

    up, uq = u_func(axis_M), u_func(axis_N)
    return (uq[..., :, None] * up[..., None, :]).astype(np.float16)


def frb1_cells(config):
    """The dish at every FRB1 grid cell [N, M], placed as setFRB1Phase places them
    (kotekan::frb_dish_index_at_location): ArrayDishes at their grid indices, the other dishes
    in the empty cells in order, padding (>= num_dishes) after them. M runs along grid x, or
    along grid y with `frb1_swap_MN` (CHIME)."""
    M = value(config, "num_dishes_x")
    N = value(config, "num_dishes_y")
    D = value(config, "num_dishes")
    cell = np.full((N, M), -1)
    for dish in config["telescope"]["dish_inputs"]:
        if dish["type"] == "ArrayDish":
            cell[dish["grid_y_idx"], dish["grid_x_idx"]] = dish["dish_idx"]
    placed = set(cell[cell >= 0].tolist())
    surplus = (d for d in range(M * N) if d not in placed)
    for m in range(M):
        for n in range(N):
            if cell[n, m] < 0:
                cell[n, m] = next(surplus)
    require(
        sorted(cell.ravel().tolist())[:D] == list(range(D)),
        "frb1 cells: dishes missing",
    )
    return cell.T if frb1_swap_MN(config) else cell


def frb1_grid(config):
    """The cell positions g [N, M, 3] that the FRB1 and FRB2 beamformers assume (m σ_M + n σ_N
    in the grid frame), and which cells hold an existing dish [N, M]."""
    tel = config["telescope"]
    cell = frb1_cells(config)
    pos, exists = dish_positions(config)
    valid = cell < len(exists)
    valid[valid] = exists[cell[valid]]
    sep = np.diag(
        [float(tel["dish_separation_x_m"]), float(tel["dish_separation_y_m"]), 0]
    )
    sigma_M, sigma_N = (sep[1], sep[0]) if frb1_swap_MN(config) else (sep[0], sep[1])
    n, m = np.indices(cell.shape)
    return m[..., None] * sigma_M + n[..., None] * sigma_N, valid


def frb1_field(config, frequencies, directions):
    """The FRB1 beam voltages F [L, Q, P] for unit plane waves from `directions` [L, 2] (or one
    direction) at `frequencies` [L] (Hz) in every existing dish, with unit weights W: the
    spatial FFT of the FRB1 kernels, F[q, p] = Σ_{n,m} exp(iπ (p m / M + q n / N))
    exp(-2πi ν τ_d), τ_d the delay (`geometric_delay`) of the dish in cell (n, m)
    (`frb1_cells`). Beam p peaks at -zone_sign 2θ_M mod 2M (check_phases)."""
    cell = frb1_cells(config)
    pos, _ = dish_positions(config)
    _, valid = frb1_grid(config)
    N, M = cell.shape
    nus = np.atleast_1d(np.asarray(frequencies, dtype=float))
    n = np.array([direction_vector(d) for d in np.atleast_2d(directions)])
    delay = np.zeros((len(n), N, M))
    delay[:, valid] = geometric_delay(config, n, pos[cell[valid]])
    field = valid * np.exp(-2j * np.pi * nus[:, None, None] * delay)  # [L, N, M]
    return np.fft.ifft2(field, s=(2 * N, 2 * M)) * (4 * M * N)


def frb2_response(config, beam_positions, beam_frequencies, directions, frequencies):
    """The response |AF|² [F, R] of FRB2 beams at `beam_positions` [R, 2] to unit plane waves
    from `directions` [F, 2] (or one direction) at `frequencies` [F] (Hz) in every existing
    dish: a beam steered at n_b on the FRB1 grid with unit weights,
    AF = Σ_cells exp(2πi (ν_b n_b·g - ν n·r_d) / c), g the cell position (`frb1_grid`), r_d the
    dish position, ν_b `beam_frequencies` [F], the frequencies the FRB2 weights use. FRB2
    interpolates FRB1 exactly up to the float16 weights, so this is its response."""
    cell = frb1_cells(config)
    pos, _ = dish_positions(config)
    grid, valid = frb1_grid(config)
    beams = np.array([direction_vector(b) for b in np.atleast_2d(beam_positions)])
    steer = beams @ grid[valid].T / C0  # [R, C]
    nus = np.atleast_1d(np.asarray(frequencies, dtype=float))
    n = np.array([direction_vector(d) for d in np.atleast_2d(directions)])
    source = np.broadcast_to(n @ pos[cell[valid]].T / C0, (len(nus), steer.shape[1]))
    out = []
    for nu_b, nu, tau in zip(np.atleast_1d(beam_frequencies), nus, source):
        phase = np.exp(2j * np.pi * (nu_b * steer - nu * tau))
        out.append(np.abs(phase.sum(axis=1)) ** 2)
    return np.array(out)


def grid_point(lo, hi, n, i):
    """Point `i` of `n` points spaced uniformly over [lo, hi], as `Beams::grid_point` computes it
    (lib/utils/beamUtil.cpp); a single point sits at the midpoint."""
    if n == 1:
        return (lo + hi) / 2
    return (lo * (n - i - 1) + hi * i) / (n - 1)


# A source whose strongest predicted BB beam has less than this fraction of the on-source power
# is far from the BB beams
BB_FAR_SOURCE = 0.1


def bb_peak_line(bb_data, positions, config, phases, delta, amplitude):
    """Compare coherent tone powers with steering at the coarse-channel centres."""
    # A weak off-axis tone can be smaller than fluctuations of the total noise power.
    t = np.arange(value(config, "num_times"))
    mixer = np.exp(-2j * np.pi * delta * t).astype(np.complex64)
    power = []
    for beam in np.moveaxis(bb_data, 1, 0):
        tone = decode_bb(beam) @ mixer / len(t)
        power.append((np.abs(tone) ** 2).mean(axis=(0, 2)))
    power = np.array(power)
    require(
        np.isfinite(power).all() and (power.max(axis=0) > 0).all(),
        "bb_beams: no finite positive peak",
    )
    gain = value(config, "bb_gain") / np.sqrt((np.abs(phases[0]) > 0).sum())
    centres = sky_frequency(config, value(config, "frequency_channels"))
    predicted = np.stack(
        [
            (
                amplitude
                * gain
                * np.abs(
                    (phases * geometric_phases(config, pos, centres).conj()).sum(axis=1)
                )
            )
            ** 2
            for pos in positions
        ]
    )  # [B, F]
    ranked = np.sort(predicted, axis=0)
    on_source = (amplitude * gain * np.abs(phases).sum(axis=1)) ** 2  # [F]
    if np.all(ranked[-1] < BB_FAR_SOURCE * on_source):
        return (
            f"bb_beams: source far from the BB beams (strongest beam at most "
            f"{(ranked[-1] / on_source).max():.1%} of the on-source power), peak not checked"
        )
    clear = (ranked[-1] >= 1.25 * ranked[-2]) & (ranked[-1] - ranked[-2] >= 1)
    require(clear.any(), "bb_beams: no frequency with an unambiguous predicted peak")
    wrong = clear & (power.argmax(axis=0) != predicted.argmax(axis=0))
    require(
        not wrong.any(),
        f"bb_beams: peak in beam {power.argmax(axis=0)[wrong][:8].tolist()} instead of "
        f"{predicted.argmax(axis=0)[wrong][:8].tolist()} for {wrong.sum()} of {clear.sum()} frequencies",
    )
    beams = np.unique(predicted.argmax(axis=0)[clear]).tolist()
    return (
        f"bb_beams: peak in the predicted beam for all {clear.sum()} unambiguous frequencies "
        f"(beams {beams})"
    )


def tone_slots(frb2, delta):
    """The output fine channel containing the injected baseband tone in each coarse channel."""
    coarse, factor, index = [
        np.atleast_1d(frb2.attr(key))
        for key in ("coarse_freq", "freq_upchan_factor", "freq_upchan_index")
    ]
    slots = np.flatnonzero(index == np.floor((0.5 + delta) * factor))
    require(
        len(slots) and np.array_equal(np.sort(coarse[slots]), np.unique(coarse)),
        "frb2_beams: missing or duplicate tone channels",
    )
    return slots


def frb2_tone_power(frb2, delta):
    slots = tone_slots(frb2, delta)
    coarse = np.atleast_1d(frb2.attr("coarse_freq"))
    power = used_channels(frb2, 2).sum(axis=(0, 3), dtype=np.float64)
    power -= np.median(power, axis=0)
    peak = power.max(axis=0)
    for slot in slots:
        require(
            peak[slot] >= peak[coarse == coarse[slot]].max(),
            f"frb2_beams: misplaced tone in coarse channel {coarse[slot]}",
        )
    return power[:, slots]


def peak_line(tone, expected_beam):
    """Allow grating lobes within 2% of a finite, positive peak in every channel."""
    require(
        tone.size and np.isfinite(tone).all(),
        "frb2_beams: empty or nonfinite tone power",
    )
    peak = tone.max(axis=0)
    require(
        (peak > 0).all(),
        f"frb2_beams: no excess power in channels {np.flatnonzero(peak <= 0)[:8]}",
    )
    near = tone >= 0.98 * peak
    bad = ~near[expected_beam]
    require(
        not bad.any(),
        f"frb2_beams: beam {expected_beam} below 98% of peak in {bad.sum()} channels",
    )
    return f"frb2_beams: beam {expected_beam} holds the peak in all {len(peak)} channels ({(near.sum(axis=0) > 1).sum()} ties)"


def frb2_peak_line(frb2, expected_beam, delta):
    return peak_line(frb2_tone_power(frb2, delta), expected_beam)


def frb3_codes(out_dir, num):
    """FRB3 codes q, [Ttildehi256, R, Fbar, Ttildelo256] and chunk offsets and scales for the first
    `num` frequencies, and the codes for no data and the lowest and highest values. A value is
    encoded as offset + scale q.
    - 4 bits (cudaQuantize4): int4x2, two's complement, the earlier sample in the low nibble;
      no data -8, values -7 to 7; offset and scale per 256 samples [Ttilde256, R, Fbar, 2].
    - 8 bits (cudaQuantize8, CHIME): [Ttilde256, R4, Fbar64, Ttilde16_lo16, Rlo4, Fbar16_lo4,
      Fbarlo16, Ttildelo16], Fbarlo16 in input order; no data 0, values 1 to 254; offset
      and scale per 16 frequencies and 16 samples [Ttilde256, R4, Fbar64, Ttilde16_lo16, Rlo4,
      Fbar16_lo4, 2]. The codes are returned in FRB2's frequency order."""
    frb3 = read_output(out_dir, "frb3_beams").data
    offsetscale = read_output(out_dir, "frb3_beams_offsetscale").data
    if frb3.ndim == 4:
        frb3 = frb3[:, :, :num]
        offsetscale = offsetscale[:, :, :num].astype(np.float64)
        q = np.stack([frb3 & 0xF, frb3 >> 4], axis=-1).reshape(*frb3.shape[:3], -1)
        q = (q.astype(np.int8) ^ 8) - 8
        return q, offsetscale[..., 0:1], offsetscale[..., 1:2], -8, -7, 7
    n, groups, packets = frb3.shape[:3]
    q = frb3.transpose(0, 1, 4, 2, 5, 6, 3, 7).reshape(
        n, groups * 4, packets * 64, 256
    )[:, :, :num]
    offsetscale = offsetscale.transpose(0, 1, 4, 2, 5, 3, 6).reshape(
        n, groups * 4, packets * 4, 16, 2
    )
    require(num % 16 == 0, "frb3_beams: incomplete CHIME frequency chunk")
    offsetscale = offsetscale[:, :, : num // 16].astype(np.float64)
    return q, offsetscale[..., 0], offsetscale[..., 1], 0, 1, 254


def check_codes(x, valid, q, offset, scale, nodata, qmin, qmax):
    """Check stored codes against FRB2 in physical units, including constant chunks."""
    require(x.shape == q.shape and x.size > 0, "frb3_beams: empty or mismatched shapes")
    require(
        np.isfinite(offset).all() and np.isfinite(scale).all() and (scale >= 0).all(),
        "frb3_beams: invalid offset or scale",
    )
    ok = np.broadcast_to(valid, q.shape)
    require(
        np.array_equal(q == nodata, ~ok), "frb3_beams: no-data code disagrees with mask"
    )
    require(not (ok & ((q < qmin) | (q > qmax))).any(), "frb3_beams: reserved code")
    require(np.isfinite(x[ok]).all(), "frb2_beams: nonfinite valid power")
    # The kernels quantize in float32 using the stored half-precision parameters.
    # Allow rounding of the subtraction, reciprocal and product, including ties.
    error = x - (offset + scale * q)
    margin = 4 * np.finfo(np.float32).eps * (np.abs(x) + np.abs(offset) + scale * qmax)
    limit = 0.5 * scale + margin
    wrong = ((q != qmax) & (error > limit)) | ((q != qmin) & (error < -limit))
    # A scale rounded to half-precision zero can hide at most half a subnormal step per code.
    constant = scale == 0
    wrong = np.where(
        constant, (np.abs(error) > qmax * 2.0**-25) | (q != max(0, qmin)), wrong
    )
    require(
        not (ok & wrong).any(),
        f"frb3_beams: {(ok & wrong).sum()} codes do not reconstruct FRB2",
    )
    return int(ok.sum())


def check_reconstruction(frb2, valid, codes):
    """Check small groups of beams to limit the working set."""
    q, offset, scale, nodata, qmin, qmax = codes
    require(frb2.shape == q.shape, "frb3_beams: wrong shape")
    count = 0
    for i in range(0, q.shape[1], 8):
        b = slice(i, i + 8)
        x, codes = frb2[:, b].astype(float), q[:, b]
        a, s = offset[:, b], scale[:, b]
        mask = np.broadcast_to(valid, codes.shape)
        if nodata == 0:
            # Keep one offset and scale per 16 x 16 CHIME chunk.
            shape = (*codes.shape[:2], codes.shape[2] // 16, 16, 16, 16)
            x, codes, mask = (data.reshape(shape) for data in (x, codes, mask))
            a = a[:, :, :, None, :, None]
            s = s[:, :, :, None, :, None]
            empty = ~mask.any(axis=(3, 5), keepdims=True)
        else:
            empty = ~mask.any(axis=-1, keepdims=True)
        require(
            not (empty & ((a != 0) | (s != 0))).any(),
            "frb3_beams: nonzero parameters for empty chunk",
        )
        count += check_codes(x, mask, codes, a, s, nodata, qmin, qmax)
    require(count > 0, "frb3_beams: no valid samples")
    return f"frb3_beams: {count} valid samples agree with FRB2, {q.size-count} invalid"


def upchan_window(num_taps, U):
    """The sinc-Hanning PFB window of the upchannelizer, without the 1/U factor
    (julia/kernels/upchan.jl, `Wkernel`)."""
    s = np.arange(num_taps * U)
    x = (2 * s - (num_taps * U - 1)) / (2 * num_taps * U)
    return np.cos(np.pi * x) ** 2 * np.sinc(num_taps * x)


def upchan_response(U, u, delta, num_taps=NUM_TAPS):
    """The complex response R_u(δ) = (1/U) Σ_s W(s) exp(2πi (δ - (u - (U-1)/2) / U) s) of fine
    channel `u` of the upchannelizer of factor U to a tone of `delta` cycles per coarse sample,
    without `upchan_gain`, with the phase of the tone at the first sample of the input window
    (W: `upchan_window`). `u` and `delta` broadcast."""
    s = np.arange(num_taps * U)
    x = np.asarray(delta, dtype=float) - (np.asarray(u) - (U - 1) / 2) / U
    return np.exp(2j * np.pi * np.multiply.outer(x, s)) @ upchan_window(num_taps, U) / U


def histogram(data, offset):
    """Counts of the int4 values -8..7 (index value + 8) over both nibbles of the bytes `data`,
    offset-encoded (int4x2_swapped_withoffset) or two's complement (int4x2)."""
    counts = np.bincount(np.asarray(data, dtype=np.uint8).ravel(), minlength=256)
    nibbles = [np.arange(256) >> 4, np.arange(256) & 0xF]
    hist = np.zeros(16)
    for nibble in nibbles:
        code = nibble if offset else nibble ^ 8
        hist += np.bincount(code, weights=counts, minlength=16)
    return hist


def rounding_probabilities(sigma):
    """The probabilities of the values -7..7 of a Gaussian with standard deviation `sigma`,
    rounded to the nearest integer and clamped to [-7, 7]."""
    k = np.arange(-7, 8)
    edges = np.concatenate([[-np.inf], k[:-1] + 0.5, [np.inf]])
    cdf = np.array([0.5 * (1 + math.erf(x / (sigma * math.sqrt(2)))) for x in edges])
    return np.diff(cdf)


def rounded_gaussian(sigma):
    """rms, fraction of zeros and fraction at ±7 of a Gaussian with standard deviation `sigma`,
    rounded to the nearest integer and clamped to [-7, 7]."""
    p = rounding_probabilities(sigma)
    return math.sqrt((p * np.arange(-7, 8) ** 2).sum()), p[7], p[0] + p[-1]


# The rounding thresholds of int4 quantization to [-7, 7]
INT4_THRESHOLDS = np.arange(-6.5, 7)


def normal_pdf(u):
    return np.exp(-0.5 * np.square(u)) / math.sqrt(2 * math.pi)


def normal_cdf(u):
    return 0.5 * (1 + np.vectorize(math.erf)(np.asarray(u) / math.sqrt(2)))


def tone_gain(amplitude, sigma):
    """The coherent gain β of int4 rounding (to [-7, 7]) for a sinusoid of `amplitude` in
    Gaussian noise with standard deviation `sigma`, per component: the expected output is
    m(y) = E[Q(y + x)] = -7 + Σ_θ Φ((y - θ)/σ) over the thresholds θ, and
    β = (1/(π c)) ∫ m(c cos ψ) cos ψ dψ for c = `amplitude`. For c -> 0 this is Bussgang's gain
    Σ_θ φ(θ/σ)/σ."""
    amplitude = np.atleast_1d(np.asarray(amplitude, dtype=float))
    psi = 2 * np.pi * np.arange(256) / 256
    y = np.multiply.outer(amplitude, np.cos(psi))  # [A, ψ]
    m = -7 + normal_cdf(np.subtract.outer(y, INT4_THRESHOLDS) / sigma).sum(axis=-1)
    small = normal_pdf(INT4_THRESHOLDS / sigma).sum() / sigma
    with np.errstate(invalid="ignore", divide="ignore"):
        beta = 2 * (m * np.cos(psi)).mean(axis=1) / amplitude
    return np.where(amplitude > 0, beta, small)


def int4_hermite(sigma, terms, power=1):
    """The Hermite coefficients a_n = E[Q(σu)^power He_n(u)], n < `terms`, of int4 rounding Q (to
    [-7, 7]) of a Gaussian with standard deviation `sigma`, for `power` 1 or 2. Q^power is a step
    function that jumps by J_θ (1 for Q, 2θ for Q²) at the thresholds θ, so by parts
    a_n = Σ_θ J_θ He_{n-1}(θ/σ) φ(θ/σ) for n >= 1; a_0 = E[Q^power]."""
    u = INT4_THRESHOLDS / sigma
    jumps = np.ones_like(u) if power == 1 else 2 * INT4_THRESHOLDS
    he = [np.ones_like(u), u]  # He_0, He_1
    for n in range(2, terms):
        he.append(u * he[n - 1] - (n - 1) * he[n - 2])
    mean = (rounding_probabilities(sigma) * np.arange(-7, 8) ** power).sum()
    return np.array(
        [mean] + [(jumps * he[n - 1] * normal_pdf(u)).sum() for n in range(1, terms)]
    )


def mehler(a, b, r):
    """Σ_n a_n b_n r^n / n!: E[f(x) g(y)] for Gaussian x, y of correlation `r` and the Hermite
    coefficients a_n of f, b_n of g (`int4_hermite`)."""
    factorial = np.array([math.factorial(n) for n in range(len(a))], dtype=float)
    return np.polynomial.polynomial.polyval(r, np.multiply(a, b) / factorial)


def quantized_correlation(sigma, r, terms=41, sigma_b=None):
    """E[Q(x) Q(y)] for int4 rounding Q (to [-7, 7]) of Gaussian x and y with standard deviations
    `sigma` and `sigma_b` (default: `sigma`) and correlation `r` (Mehler's expansion):
    Σ_{n odd} a_n(σ_x) a_n(σ_y) r^n / n!, with a_n(σ) = E[Q(σu) He_n(u)] = Σ_θ He_{n-1}(θ/σ)
    φ(θ/σ) over the thresholds θ (`int4_hermite`). Converges quickly for |r| well below 1.
    """
    a = int4_hermite(sigma, terms)
    a[0] = 0  # Q is odd
    b = a if sigma_b is None else int4_hermite(sigma_b, terms)
    b[0] = 0
    return mehler(a, b, r)


def quantized_product_moments(sigma_a, sigma_b, r_re, r_im, terms=41):
    """E[(Re z)²] and E[(Im z)²] of the product z = Q(x_a) Q(x_b)* of circular complex Gaussian
    inputs with standard deviations σ_a and σ_b per component and E[x_a x_b*] =
    2 σ_a σ_b (r_re + i r_im), each component rounded to int4 (Q). With x = r + i i, the pairs
    (r_a, r_b) and (i_a, i_b) have the correlation r_re, (i_a, r_b) r_im and (r_a, i_b) -r_im, so

        E[(Re z)²] = 2 M(r_re) + 2 T,   E[(Im z)²] = 2 M(r_im) - 2 T,

    with M(r) = E[Q(x)² Q(y)²] (`mehler` of the coefficients of Q²) and T = E[Q(r_a) Q(r_b) Q(i_a)
    Q(i_b)], the expansion over the cycle r_a - r_b - i_a - i_b - r_a of correlations:

        T = Σ a_{k1+k4} b_{k1+k2} a_{k2+k3} b_{k3+k4} r_re^{k1+k3} r_im^{k2} (-r_im)^{k4}
            / (k1! k2! k3! k4!)

    (a, b the coefficients of Q for σ_a and σ_b), summed to the total degree `terms` - 1.
    `r_re` and `r_im` broadcast; converges for |r| well below 1."""
    a, b = int4_hermite(sigma_a, terms), int4_hermite(sigma_b, terms)
    a[0] = b[0] = 0
    deg = terms - 1
    k1, k2, k3, k4 = (k.ravel() for k in np.indices((terms,) * 4))
    keep = k1 + k2 + k3 + k4 <= deg
    k1, k2, k3, k4 = k1[keep], k2[keep], k3[keep], k4[keep]
    inv_fact = 1 / np.array([math.factorial(k) for k in range(terms)], dtype=float)
    coeff = (
        a[k1 + k4]
        * b[k1 + k2]
        * a[k2 + k3]
        * b[k3 + k4]
        * (-1.0) ** k4
        * inv_fact[k1]
        * inv_fact[k2]
        * inv_fact[k3]
        * inv_fact[k4]
    )
    poly = np.zeros((terms, terms))  # [degree in r_re, degree in r_im]
    np.add.at(poly, (k1 + k3, k2 + k4), coeff)
    t = np.polynomial.polynomial.polyval2d(r_re, r_im, poly)
    c = int4_hermite(sigma_a, terms, power=2)
    d = int4_hermite(sigma_b, terms, power=2)
    return 2 * mehler(c, d, r_re) + 2 * t, 2 * mehler(c, d, r_im) - 2 * t


def sigma_threshold(num_values):
    """The threshold in standard deviations for `num_values` compared values: the probability
    that any of them exceeds it by chance is that of a single value beyond 3σ (two-sided).
    """
    p = math.erfc(3 / math.sqrt(2)) / num_values
    lo, hi = 0.0, 40.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if math.erfc(mid / math.sqrt(2)) > p else (lo, mid)
    return lo


def fengine_prototype(num_chan, num_taps, window="hamming"):
    """The F-engine PFB prototype, as `pfb_prototype` (lib/utils/pfbPrototype.cpp): a sinc with
    its cutoff at the channel spacing times `window`, scaled to sum to `num_chan`, as float32.
    """
    length = num_chan * num_taps
    r = np.arange(length)
    t = r / (length - 1)
    windows = {
        "rect": np.ones(length),
        "hann": 0.5 - 0.5 * np.cos(2 * np.pi * t),
        "hamming": 0.54 - 0.46 * np.cos(2 * np.pi * t),
        "blackman": 0.42 - 0.5 * np.cos(2 * np.pi * t) + 0.08 * np.cos(4 * np.pi * t),
    }
    h = np.sinc((r - (length - 1) / 2) / num_chan) * windows[window]
    return (h * num_chan / h.sum()).astype(np.float32)


def fengine_shape(config):
    """The F-engine prototype and channel count that `inventVoltage` uses (`fengine_num_taps`,
    `fengine_window`, `num_samples_per_frame`), or None without the channel shape."""
    gen = config["generate_voltage"]
    num_taps = gen.get("fengine_num_taps", 0)
    if num_taps == 0:
        return None
    num_chan = value(config, "num_samples_per_frame")
    window = gen.get("fengine_window", "hamming")
    return fengine_prototype(num_chan, num_taps, window), num_chan


def fengine_response(shape, x):
    """The channel response H(x) of the PFB `shape` (prototype h of length L, N channels; see
    `fengine_shape`) at `x` channel widths from the channel centre, without the prototype's
    delay: H(x) = Σ_r h[r] cos(2π x (r - (L-1)/2) / N) / Σ_r h[r], so H(0) = 1."""
    h, num_chan = shape
    h = np.asarray(h, dtype=np.float64)
    r = np.arange(len(h)) - (len(h) - 1) / 2
    return np.cos(2 * np.pi * np.multiply.outer(x, r) / num_chan) @ h / h.sum()


def fengine_autocorrelation(shape):
    """ρ[m] / ρ[0] with ρ[m] = Σ_r h[r] h[r + m N] for 0 <= m < taps: the autocorrelation of
    the F-engine output noise at a lag of m coarse samples."""
    h, num_chan = shape
    h = np.asarray(h, dtype=np.float64)
    rho = [
        np.dot(h[: len(h) - shift], h[shift:]) for shift in range(0, len(h), num_chan)
    ]
    return np.array(rho) / rho[0]


def fengine_spectrum(shape, delta):
    """The noise spectrum P(δ) = Σ_j H(δ + j)² of the F-engine output at δ channel widths from
    the channel centre, normalized to ∫ P = 1 over a channel: Σ_m ρ̂[m] exp(2πi m δ)."""
    rho = fengine_autocorrelation(shape)
    m = np.arange(1, len(rho))
    return rho[0] + 2 * np.cos(2 * np.pi * np.multiply.outer(delta, m)) @ rho[1:]


def active_inputs(config, inputs):
    """[P, D] flags of the inputs listed as [dish, polarization] in `inputs`, or all if None."""
    flags = np.zeros(
        (value(config, "num_polarizations"), value(config, "num_dishes")), bool
    )
    if inputs is None:
        flags[:] = True
    for d, p in inputs or []:
        flags[p, d] = True
    return flags


def tone_coefficient(config, source):
    """The coefficient [F, P, D] of a tone `source` (an entry of `sources`) in every input, as
    lib/testing/testSkySignal.hpp computes it: A w_p exp(iφ) exp(-2πi ν_f τ_d), or with the
    F-engine channel shape A w_p exp(iφ) Σ_{|j|<=2} H(δ + j) exp(-2πi ν_{f+j} τ_d) (τ_d from
    `geometric_delay`),
    where δ = k / T and ν_{f+j} is the sky frequency of offset δ in coarse channel f + j. With
    `channels`, only the lines in the listed coarse channels exist. Missing dishes and inputs
    that are not active get 0."""
    gen = config["generate_voltage"]
    shape = fengine_shape(config)
    channels = np.array(value(config, "frequency_channels"))
    delta = source["tone_cycles_per_frame"] / value(config, "num_times")
    pos, exists = dish_positions(config)
    delay = geometric_delay(config, direction_vector(source["direction"]), pos)  # [D]
    coeff = np.zeros((len(channels), len(delay)), complex)
    max_alias = 0 if shape is None else 2
    for j in range(-max_alias, max_alias + 1):
        lines = channels + j
        listed = np.isin(lines, source.get("channels", lines))
        response = 1 if shape is None else fengine_response(shape, delta + j)
        nu = sky_frequency(config, lines, delta)
        coeff += listed[:, None] * response * np.exp(-2j * np.pi * np.outer(nu, delay))
    pol = np.array(source.get("pol", [1, 1]), dtype=float)
    on = exists & active_inputs(config, gen.get("active_inputs"))
    on &= active_inputs(config, source.get("active_inputs"))
    phase = np.exp(1j * source.get("phase", 0))
    return (
        source["amplitude"] * phase * pol[None, :, None] * coeff[:, None, :] * on[None]
    )


def track_direction(track, seq):
    """The direction [n_x, n_y] of a `track` (list of [seq, n_x, n_y]) at FPGA sample `seq`:
    linear between the points, held at the first and the last point outside them."""
    track = np.asarray(track, dtype=float)
    return [float(np.interp(seq, track[:, 0], track[:, i])) for i in (1, 2)]


def track_coefficient(config, source, seq):
    """The coefficient [F, P, D] of a tone `source` with a `track` at FPGA sample `seq`, as
    testSkySignal computes it: `tone_coefficient` for the directions at the start and the end of
    the frame that holds `seq`, interpolated linearly."""
    num_times = value(config, "num_times")
    first = value(config, "first_fpga_seq_num")
    start = first + (seq - first) // num_times * num_times
    g0, g1 = (
        tone_coefficient(
            config, dict(source, direction=track_direction(source["track"], s))
        )
        for s in (start, start + num_times)
    )
    return g0 + (seq - start) / num_times * (g1 - g0)


def telescope_site(config):
    """The latitude and longitude (degrees) that the telescope uses: `origin_itrs_lat_deg` and
    `origin_itrs_lon_deg` (CHORDTelescope), or `inst_lat` and `inst_long` (CHIMETelescope and
    ICETelescope); 0 if absent, as in kotekan."""
    tel = config["telescope"]
    if tel["name"] in ["CHIMETelescope", "ICETelescope"]:
        return tel.get("inst_lat", 0.0), tel.get("inst_long", 0.0)
    return tel.get("origin_itrs_lat_deg", 0.0), tel.get("origin_itrs_lon_deg", 0.0)


def grid_frame(config, seqs, site=None):
    """The rotations [S, 3, 3] from CIRS to the grid frame (rows: `grid_x_axis`, `grid_y_axis`
    and their cross product, given in the topocentric (east, north, up) frame) at the FPGA
    samples `seqs` [S], computed with erfa: UT1 = UTC and no polar motion, as kotekan without
    an EOP table. Sample s is at the UNIX time `gps_time.frame0_nano` + s Δt; the site is
    `site` (latitude, longitude in degrees, default `telescope_site`)."""
    import erfa
    from astropy.time import Time

    tel = config["telescope"]
    lat, lon = np.radians(telescope_site(config) if site is None else site)
    dt_ns = round(
        1e9 * value(config, "num_samples_per_frame") / value(config, "adc_frequency")
    )
    t_ns = (
        int(config["gps_time"]["frame0_nano"])
        + np.asarray(seqs, dtype=np.int64) * dt_ns
    )
    t = Time(t_ns // 10**9, (t_ns % 10**9) * 1e-9, format="unix", scale="utc")
    # CIRS to ITRS: the Earth rotation angle only, no polar motion
    rc2t = erfa.c2tcio(np.eye(3), erfa.era00(t.jd1, t.jd2), np.eye(3))  # [S, 3, 3]
    east = [-np.sin(lon), np.cos(lon), 0]
    north = [-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)]
    up = [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
    x, y = (np.array(tel[k], dtype=float) for k in ["grid_x_axis", "grid_y_axis"])
    axes = np.array([x, y, np.cross(x, y)])
    return axes @ np.array([east, north, up]) @ rc2t


def grid_track(config, ra_deg, dec_deg, seqs, site=None):
    """The grid-frame direction [S, 2] (n_x, n_y) of the CIRS position (`ra_deg`, `dec_deg`) at
    the FPGA samples `seqs` [S] (`grid_frame`)."""
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    n_cirs = [np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]
    return (grid_frame(config, seqs, site) @ n_cirs)[..., :2]


def cirs_position(config, direction, seq, site=None):
    """The CIRS RA and Dec (degrees) of the grid direction `direction` [n_x, n_y] at FPGA
    sample `seq`: the inverse of `grid_track`."""
    n = grid_frame(config, [seq], site)[0].T @ direction_vector(direction)
    return math.degrees(math.atan2(n[1], n[0])) % 360, math.degrees(math.asin(n[2]))


WOLA_SIZE = 4096  # the block size of testSkySignal's noise sources


def wola_frequencies(size=WOLA_SIZE):
    """The frequencies δ_k of the `size` bins of a noise source block (default: as generated),
    in channel widths, in [-1/2, 1/2)."""
    k = np.arange(size)
    return np.where(k < size // 2, k, k - size) / size


def noise_spectrum(source, nu):
    """The relative power S(ν) of noise source `source` at the sky frequencies `nu` (Hz), as
    lib/testing/testSkySignal.hpp computes it: S_0 (ν/ν_0)^α + Σ_l S_l exp(-(ν - ν_l)²/(2σ_l²))
    from its `spectrum`, or 1 without one."""
    nu = np.asarray(nu, dtype=float)
    spectrum = source.get("spectrum")
    if spectrum is None:
        return np.ones_like(nu)
    s0, nu0, alpha = spectrum.get("continuum", [0.0, 1.0, 0.0])
    power = s0 * (nu / nu0) ** alpha
    for s, centre, sigma in spectrum.get("lines", []):
        power = power + s * np.exp(-((nu - centre) ** 2) / (2 * sigma**2))
    return power


def source_direction(source, seq=None):
    """The direction [n_x, n_y] of a source: its `direction`, or along its `track` at FPGA
    sample `seq`."""
    if "track" in source:
        require(seq is not None, "a tracked source needs the sample of its direction")
        return track_direction(source["track"], seq)
    return source["direction"]


@functools.lru_cache(maxsize=None)
def line_responses(num_chan, num_taps, window, bins):
    """H(δ_k + j) [5, bins] of the F-engine channel shape for the lines |j| <= 2 on the bins
    of `wola_frequencies(bins)`."""
    shape = fengine_prototype(num_chan, num_taps, window), num_chan
    delta = wola_frequencies(bins)
    return np.array([fengine_response(shape, delta + j) for j in range(-2, 3)])


def wola_lag_factor(lags):
    """The factor (2/N) Σ_{t < N - l} w(t) w(t + l) [L] by which the overlap-add of blocks of
    N = WOLA_SIZE samples with the window w(t) = sin(π (t + ½) / N) and hop N/2 scales the
    covariance of a noise source at lag l."""
    w = np.sin(np.pi * (np.arange(WOLA_SIZE) + 0.5) / WOLA_SIZE)
    return np.array(
        [2 * np.dot(w[: WOLA_SIZE - abs(l)], w[abs(l) :]) / WOLA_SIZE for l in lags]
    )


def source_visibility(config, source, dishes=None, lag=0, seq=None, bins=WOLA_SIZE):
    """The covariance E[x_a[t] x_b[t + lag]*] [F, P, D', P, D'] of noise source `source` (an
    entry of `noise_sources`) between all inputs of the dishes `dishes` (default: all), as
    lib/testing/testSkySignal.hpp generates it:

        2 snr σ² w_pa conj(w_pb) Σ_k Σ_j H(δ_k + j)² S(ν_{f+j}(δ_k))
            exp(-2πi ν_{f+j}(δ_k) (τ_a - τ_b) - 2πi δ_k lag) / Σ_k Σ_j H(δ_k + j)²

    over the bins δ_k of a block and the lines |j| <= 2 (only j = 0 and H = 1 without the
    channel shape) that emit (`channels`), with σ = `noise_rms`, S from `noise_spectrum`, τ_d
    from `geometric_delay` for the direction at `seq` (`source_direction`), w_0 = pol[0] and
    w_1 = pol[1] exp(i z pol_phase) (z = `zone_sign`). `unpolarized` sources have no
    cross-polarization. The overlap-add window changes this by less than 3e-6 for lags up to
    3; for a list of lags the result is [L, F, P, D', P, D'] and includes it
    (`wola_lag_factor`). `bins` < WOLA_SIZE sums groups of WOLA_SIZE / `bins` bins at their
    power-weighted frequency (exact to second order in the phase across a group); groups with
    less than 1e-12 of the largest weight are left out. Missing dishes and inputs that are not
    active get 0. The receiver noise is not included."""
    lags = np.atleast_1d(lag)
    gen = config["generate_voltage"]
    shape = fengine_shape(config)
    channels = np.array(value(config, "frequency_channels"))
    pos, exists = dish_positions(config)
    dishes = np.arange(len(exists)) if dishes is None else np.asarray(dishes)
    delay = geometric_delay(
        config, direction_vector(source_direction(source, seq)), pos[dishes]
    )  # [D']
    delta = wola_frequencies()
    lines = range(-2, 3) if shape else [0]
    if shape is None:
        response = np.ones((1, WOLA_SIZE))
    else:
        response = line_responses(
            value(config, "num_samples_per_frame"),
            gen["fengine_num_taps"],
            gen.get("fengine_window", "hamming"),
            WOLA_SIZE,
        )
    weight = response.astype(np.float32).astype(float) ** 2  # [J, K]
    power = (response**2).sum()
    group = WOLA_SIZE // bins
    D = len(dishes)
    vis = np.zeros((len(lags), len(channels), D, D), complex)
    for f, chan in enumerate(channels):
        line_channels = chan + np.array(list(lines))
        listed = np.isin(line_channels, source.get("channels", line_channels))
        if not listed.any():
            continue
        nu = np.array([sky_frequency(config, chan + j, delta) for j in lines])  # [J, K]
        w = weight * noise_spectrum(source, np.abs(nu)) * listed[:, None]
        # Groups of bins at their power-weighted frequency
        w_g = w.reshape(len(w), bins, group).sum(axis=2)
        d_g = (w * delta).reshape(len(w), bins, group).sum(axis=2)
        d_mean = delta.reshape(bins, group).mean(axis=1)
        d_g = np.where(w_g > 0, d_g / np.where(w_g > 0, w_g, 1), d_mean)
        nu_g = np.array(
            [sky_frequency(config, chan + j, d_g[i]) for i, j in enumerate(lines)]
        )
        keep = w_g > 1e-12 * w_g.max()
        if not keep.any():
            continue
        w_g, d_g, nu_g = w_g[keep], d_g[keep], nu_g[keep]  # [R]
        phase = np.exp(-2j * np.pi * nu_g[:, None] * delay)  # [R, D']
        if len(lags) == 1:
            w_l = w_g * np.exp(-2j * np.pi * d_g * lags[0])
            vis[0, f] = (phase * w_l[:, None]).T @ phase.conj()
        else:
            outer = (phase[:, :, None] * phase.conj()[:, None, :]).reshape(len(w_g), -1)
            w_l = w_g * np.exp(-2j * np.pi * np.outer(lags, d_g))  # [L, R]
            vis[:, f] = (w_l @ outer).reshape(len(lags), D, D)
    if len(lags) > 1:
        vis *= wola_lag_factor(lags)[:, None, None, None]
    pol = np.array(source.get("pol", [1, 1]), dtype=complex)
    pol[1] *= np.exp(1j * zone_sign(config) * source.get("pol_phase", 0))
    on = exists[dishes] & active_inputs(config, gen.get("active_inputs"))[:, dishes]
    on &= active_inputs(config, source.get("active_inputs"))[:, dishes]
    w = pol[:, None] * on  # [P, D']
    vis *= 2 * source["snr"] * gen["noise_rms"] ** 2 / power
    vis = vis[:, :, None, :, None, :] * w[:, :, None, None] * w.conj()
    if source.get("unpolarized", False):
        P = len(pol)
        vis *= np.eye(P)[:, None, :, None]
    return vis if np.ndim(lag) else vis[0]


def sky_visibility(config, sources, dishes=None, seq=None, bins=WOLA_SIZE):
    """The zero-lag covariance [F, P, D', P, D'] of the noise sources `sources`
    (`source_visibility`) plus the receiver noise 2 σ² of every input that has it."""
    gen = config["generate_voltage"]
    channels = value(config, "frequency_channels")
    pos, exists = dish_positions(config)
    dishes = np.arange(len(exists)) if dishes is None else np.asarray(dishes)
    vis = sum(source_visibility(config, s, dishes, seq=seq, bins=bins) for s in sources)
    on = exists[dishes] & active_inputs(config, gen.get("active_inputs"))[:, dishes]
    noise = np.diag(2 * gen["noise_rms"] ** 2 * on.ravel().astype(float))
    P = on.shape[0]
    D = len(dishes)
    return vis + np.broadcast_to(noise.reshape(P, D, P, D), (len(channels), P, D, P, D))


# The dispersion constant of basebandApiManager (lib/core/basebandApiManager.hpp), in
# Hz² s / (pc cm⁻³)
K_DM = (
    1.6021766208e-19**2
    / 2
    / math.pi
    / 4
    / math.pi
    / 8.854187817620389e-12
    / 9.10938356e-31
    / C0
    * (3.0856775813057292e16 / 1e-6)
)
PULSE_MARGIN = 2048  # testSkySignal's samples beyond the residual delays of a pulse
PULSE_REFERENCE_FREQUENCY = 715e6  # the default `reference_frequency` of a pulse [Hz]


def dispersion_delay(config, pulse, nu):
    """The dispersion delay (coarse samples) of `pulse` (an entry of `pulses`) at sky
    frequencies `nu` (Hz): K_DM dm (ν⁻² - ν_ref⁻²) times the sample rate."""
    ref = pulse.get("reference_frequency", PULSE_REFERENCE_FREQUENCY)
    nu = np.asarray(nu, dtype=float)
    return K_DM * pulse.get("dm", 0) * (nu**-2 - ref**-2) * channel_width(config)


def pulse_blocks(config):
    """testSkySignal's overlap-save blocks for the pulses: (samples discarded before the valid
    outputs, after them, block size N_p), from the largest residual dispersion delays within a
    line over all pulses and configured channels (with their aliases)."""
    gen = config["generate_voltage"]
    lines = np.add.outer(value(config, "frequency_channels"), np.arange(-2, 3)).ravel()
    if fengine_shape(config) is None:
        lines = np.asarray(value(config, "frequency_channels"))
    before = after = 0.0
    for pulse in gen["pulses"]:
        centre = dispersion_delay(config, pulse, sky_frequency(config, lines))
        for x in (-0.5, 0.5):
            residual = dispersion_delay(config, pulse, sky_frequency(config, lines, x))
            residual = residual - centre
            before = max(before, residual.max())
            after = max(after, (-residual).max())
    before = math.ceil(before) + PULSE_MARGIN
    after = math.ceil(after) + PULSE_MARGIN
    size = 4096
    while size < 2 * (before + after):
        size *= 2
    return before, after, gen.get("pulse_block_size", size)


def fengine_response_grid(shape, size, lines):
    """H(δ_k + j) [J, size] of the PFB `shape` (`fengine_response`) on the bins δ_k of a block
    of `size` (in [-1/2, 1/2), FFT order) for the lines j in `lines`, by the chirp-z transform:
    x = m / size, H(x) = Re Σ_r h[r] W^{r m} W^{-m (L-1)/2} / Σ_r h[r], W = exp(2πi / (N size)),
    with r m = (r² + m² - (m - r)²) / 2 (Bluestein). The exponents are reduced exactly.
    """
    h, num_chan = shape
    h = np.asarray(h, dtype=np.float64)
    length = len(h)
    period = 2 * num_chan * size  # W^{k/2} = exp(iπ k / (N size)) repeats after this
    lines = list(lines)
    m0 = (min(lines) * size) - size // 2
    num = (max(lines) - min(lines) + 1) * size

    def w_half(k):
        """W^{k/2} for integers k."""
        return np.exp(
            1j * np.pi * (np.asarray(k, dtype=np.int64) % period) / (num_chan * size)
        )

    r = np.arange(length, dtype=np.int64)
    n = np.arange(num, dtype=np.int64)
    a = h * w_half(2 * ((r * (m0 % period)) % period))  # h[r] W^{r m0}
    b = a * w_half(r * r)
    k = np.arange(-(length - 1), num, dtype=np.int64)
    c = w_half(-(k * k))
    fft_len = 1 << (len(b) + len(c) - 2).bit_length()
    conv = np.fft.ifft(np.fft.fft(b, fft_len) * np.fft.fft(c, fft_len))
    x = w_half(n * n) * conv[length - 1 : length - 1 + num]  # Σ_r h[r] W^{r (m0 + n)}
    m = m0 + n
    centre = w_half(-((m % period) * (length - 1)))  # W^{-m (L-1)/2}
    response = (x * centre).real / h.sum()
    # Rows by line, columns in FFT order of δ_k
    rows = response.reshape(len(lines), size)
    return np.roll(rows, -(size // 2), axis=1)


def pulse_filters(config, pulse, channel, chirp=True):
    """The lines |j| <= 2 (j = 0 only without the channel shape) of `pulse` in coarse `channel`,
    as testSkySignal filters them: the integer delay k_j (samples) applied to the emitted
    samples of line channel + j, and the response R_j[k] [J, N_p] on the bins δ_k of a block,

        H(δ_k + j) exp(-i Φ(δ_k) - 2πi δ_k ε_j),   Φ(δ) = 2π z_s K_DM dm (-x² / (ν_c² (ν_c + x))),

    with x = δ Δν (negative in even zones), ν_c the line centre and ε_j the fractional delay. Its
    impulse response is g_j[m] = Σ_k R_j[k] exp(2πi δ_k m) / N_p (`pulse_impulse`). Without
    the geometric delay of the dishes. Lines missing from the pulse's `channels` have R_j = 0.
    With `chirp` false, Φ is left out (a deliberate error)."""
    shape = fengine_shape(config)
    _, _, size = pulse_blocks(config)
    k = np.arange(size)
    delta = np.where(k < size // 2, k, k - size) / size
    zone = 1 if config["telescope"].get("nyquist_zone", 1) % 2 else -1
    lines = range(-2, 3) if shape else [0]
    grid = None if shape is None else fengine_response_grid(shape, size, lines)
    shifts, responses = [], []
    for i, j in enumerate(lines):
        nu_c = float(sky_frequency(config, channel + j))
        delay = float(dispersion_delay(config, pulse, nu_c))
        shift = int(np.rint(delay))  # llround for |delay| < 2^52; ties do not occur
        x = delta * zone * channel_width(config)
        phi = (
            2
            * math.pi
            * zone
            * K_DM
            * pulse.get("dm", 0)
            * (-(x**2) / (nu_c**2 * (nu_c + x)))
        )
        h = 1.0 if shape is None else grid[i]
        h = np.asarray(h, dtype=np.float32).astype(float)
        if channel + j not in pulse.get("channels", [channel + j]):
            h = 0 * h  # the line does not emit
        phase = -2 * np.pi * delta * (delay - shift) - (phi if chirp else 0)
        responses.append(h * np.exp(1j * phase))
        shifts.append(shift)
    return np.array(shifts), np.array(responses)


def pulse_impulse(response):
    """The impulse responses g_j[m] [J, N_p] of the responses R_j[k] of `pulse_filters`, at the
    lags m = 0, 1, ..., N_p - 1 (lags from N_p / 2 on stand for m - N_p)."""
    return np.fft.ifft(response, axis=-1)


def pulse_amplitude(config, pulse):
    """The rms a (per component) of the emitted samples of `pulse` at its peak: σ sqrt(snr / P)
    with P = Σ_j Σ_k H(δ_k + j)² / N_p, as testSkySignal scales it."""
    shape = fengine_shape(config)
    _, _, size = pulse_blocks(config)
    if shape is None:
        power = 1.0
    else:
        grid = fengine_response_grid(shape, size, range(-2, 3))
        power = (grid.astype(np.float32).astype(float) ** 2).sum() / size
    return config["generate_voltage"]["noise_rms"] * math.sqrt(pulse["snr"] / power)


def pulse_envelope(pulse, seqs):
    """The intensity I(s - s_p) = exp(-4 ln 2 ((s - s_p) / fwhm)²) of `pulse` at emitted FPGA
    samples `seqs`, zero beyond 4 fwhm as in testSkySignal."""
    u = np.asarray(seqs, dtype=float) - pulse["peak_seq"]
    reach = math.ceil(4 * pulse["fwhm_samples"])
    return np.where(
        np.abs(u) > reach,
        0.0,
        np.exp(-4 * math.log(2) * (u / pulse["fwhm_samples"]) ** 2),
    )


def pulse_power(config, pulse, channel, seqs, response=None, chirp=True):
    """The expected power per component (LSB²) of `pulse` in coarse `channel` at the FPGA samples
    `seqs` (consecutive) of an input with polarization weight 1, before int4 rounding and without
    the receiver noise: a² Σ_j Σ_m |g_j[m]|² I(s - m - k_j), with a from `pulse_amplitude` and
    g_j, k_j from `pulse_filters` (and its `chirp`). `response` [N_p] multiplies every R_j;
    with several rows [R, N_p] the result has one row per response."""
    shifts, filters = pulse_filters(config, pulse, channel, chirp)
    responses = (
        np.ones((1, filters.shape[1])) if response is None else np.asarray(response)
    )
    seqs = np.asarray(seqs)
    first = int(seqs[0])
    size = filters.shape[1]
    half = size // 2
    n = 1 << (len(seqs) + 2 * size - 3).bit_length()
    # The intensity at the emitted samples first - k_j - (N_p/2 - 1) ... last - k_j + N_p/2
    envelopes = [
        np.fft.rfft(
            pulse_envelope(
                pulse,
                np.arange(first - shift - half + 1, int(seqs[-1]) - shift + half + 1),
            ),
            n,
        )
        for shift in shifts
    ]
    power = np.zeros((len(responses), len(seqs)))
    for r, resp in enumerate(np.atleast_2d(responses)):
        # |g_j|² at the lags -N_p/2 .. N_p/2 - 1, in order
        g2 = np.roll(np.abs(pulse_impulse(filters * resp)) ** 2, half, axis=1)
        for envelope, kernel in zip(envelopes, g2):
            # The valid part of the linear convolution, by FFT
            conv = np.fft.irfft(envelope * np.fft.rfft(kernel, n), n)
            power[r] += conv[size - 1 : size - 1 + len(seqs)]
    power *= pulse_amplitude(config, pulse) ** 2
    return power[0] if response is None or np.ndim(response) == 1 else power
