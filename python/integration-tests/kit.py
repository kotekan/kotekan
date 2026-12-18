"""Shared helpers for the X-engine integration tests.

Reads the HDF5 files written by ``hdf5FileWrite`` (see
docs/sphinx/user/file_formats/hdf5_frames.rst), decodes kotekan's element types, and labels
samples with their FPGA sequence numbers.
"""

import ast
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


def read_n2(out_dir):
    """The N2 integrations (`n2_vis.<k>.h5`) by `fpga_start_tick`: lists of (freq_id, attrs, vis,
    weight, flags), sorted by freq_id; vis is [product, 2] (real, imaginary)."""
    integrations = {}
    for filename in sorted(glob.glob(os.path.join(out_dir, "n2_vis.*.h5"))):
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
    require(integrations, "n2_vis: no output files")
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
    if name.startswith("frb") and not name.endswith(("_positions", "_ids")):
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
        if name == "n2_vis":
            channels = value(config, "frequency_channels")
            length = find_stages(config, "N2Accumulate")[0][
                "num_subintegrations_per_bin"
            ] * value(config, "n2k_samples_per_data_set")
            first = -(-start // length) * length
            for k, filename in files.items():
                with h5py.File(filename, "r") as f:
                    require(
                        f.attrs["freq_id"] == channels[k % len(channels)]
                        and f.attrs["fpga_start_tick"]
                        == first + k // len(channels) * length
                        and f.attrs["frame_length_fpga_ticks"] == length,
                        f"n2_vis: wrong frequency or integration at frame {k}",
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
                else "frb2_weights_lifetime_in_samples"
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
