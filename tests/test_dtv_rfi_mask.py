"""Test DTV mask routing and correlator counts with synthetic inputs."""

import copy
import json
import struct

import numpy as np
import pytest
import yaml
from jinja2 import Environment, FileSystemLoader

from test_pilotproxy_integration import Pipeline, ROOT, reference, runtime

pytestmark = pytest.mark.serial
# Six frames wrap the four-frame buffers and ring buffers.
T, F, D, FRAMES = 8192, 4, 64, 6


def buffer(size):
    return dict(
        kotekan_buffer="standard",
        num_frames=4,
        frame_size=size,
        metadata_pool="main_pool",
    )


def dump(name):
    return dict(
        kotekan_stage="rawFileWrite",
        in_buf=f"host_{name}_buffer",
        file_name=name,
        file_ext="raw",
        prefix_hostname=False,
        num_frames_per_file=1,
        allow_ndarray=True,
        exit_after_n_files=FRAMES,
    )


def send(name, size):
    return {
        "gpu_0": dict(
            kotekan_stage="cudaProcess",
            gpu_id=0,
            in_buffers={f"host_{name}_buffer": f"host_{name}_buffer"},
            out_buffers={f"host_{name}_ringbuffer": f"host_{name}_ringbuffer"},
            commands=[
                dict(
                    name="cudaCopyToRingbuffer",
                    input_size=size,
                    ring_buffer_size=4 * size,
                    in_buf=f"host_{name}_buffer",
                    signal_buf=f"host_{name}_ringbuffer",
                    gpu_mem_output=f"{name}_buffer",
                )
            ],
        )
    }


def raw_payload(path, shape):
    with path.open("rb") as stream:
        offset = struct.unpack("<I", stream.read(4))[0] + 4
    return np.memmap(path, mode="r+", dtype=np.uint8, offset=offset, shape=shape)


def setup_pipeline(tmp_path, runtime, *, num_times=T, reject_finite=False):
    """Write the voltage and masks of FRAMES frames, then configure the detector and DtvRfiMask.

    freq_ids[0] is at the reject-all limit, freq_ids[2] is a bound channel with a fine
    decision v3 word, and the other two are unbound. The word of freq_ids[2] flags every
    noise block with reject_finite and keeps every block with a decision otherwise.
    """
    T = num_times
    pipeline = Pipeline(tmp_path, runtime)
    pipeline.calibrate()
    freq_ids = pipeline.generator["manual_freq_ids"]
    rows = {
        row.get("receiver_channel_id", row.get("chord_channel_id")): row
        for row in pipeline.bundle["profiles"]
    }
    # The reject-all limit needs no word.
    rows[freq_ids[0]]["fine_calibration"]["status"] = "pending_campaign"
    word = (1 << 14) if reject_finite else (1 << 40)
    rows[freq_ids[2]]["fine_calibration"]["cfar_multiplier_q16"] = word
    cfg = pipeline.config
    cfg.update(num_dishes=D, num_frequencies=F, num_times=T)
    pipeline.generator["array_shape"] = [T, F, 2, D]
    # The voltages are drawn below with numpy: testDataGen's random fill takes about
    # 0.5 s a frame at this size.
    pipeline.generator.update(type="const_offset", value=0)
    # The input files with metadata are generated first. Reproducible packet loss
    # and masks are then written into them, and the files are replayed through the
    # actual production stages.
    for name, size, shape, dims, scales, quantity, period in (
        (
            "rfi_RFImask",
            T * F // 8,
            [T // 1024, F, 128],
            ["T8hi128", "F", "T8lo128"],
            [1024, 1, 8],
            "RFImask",
            4096,
        ),
        (
            "pl_expanded_mask",
            T * F * 2 * D // 64,
            [T // 64, F, 2, 8, 8],
            ["Thi64", "F", "P", "D8", "Tlo64"],
            [64, 1, 1, 8, 8],
            "pl_mask_exp",
            256,
        ),
    ):
        cfg[f"host_{name}_buffer"] = buffer(size)
        cfg[f"gen_{name}"] = dict(
            kotekan_stage="testDataGen",
            out_buf=f"host_{name}_buffer",
            type="const1x8",
            value=0,
            name=quantity,
            array_shape=shape,
            dim_name=dims,
            dim_scaling=scales,
            first_frame_index=17,
            samples_per_data_set=T * 4,
            num_frames=FRAMES,
            wait=False,
            manual_freq_ids=freq_ids,
            meta_time_downsample_factor=period,
        )
        cfg[f"dump_{name}"] = dump(name)
    full = copy.deepcopy(cfg)
    for key in (
        "run_send_voltage",
        "run_dtv_detector",
        "dump_dtv_mask",
        "dump_dtv_stat",
        "host_voltage_ringbuffer",
        "host_dtv_mask_buffer",
        "host_dtv_stat_buffer",
        "frame_arrival_period",
        "pilot_profiles_path",
        "weights_path",
        "num_frequencies",
    ):
        cfg.pop(key, None)
    code, log = pipeline.run()
    assert code == 0, log[-10000:]
    (tmp_path / "input").mkdir()
    for path in (tmp_path / "out").glob("*.raw"):
        path.rename(tmp_path / "input" / path.name)
    keep_masks, pl_masks = [], []
    for index in range(FRAMES):

        def source(name):
            return sorted((tmp_path / "input").glob(f"{name}_*.raw"))[index]

        # Nonuniform in both time and frequency, with accepted and rejected
        # samples on both sides of every 1024-sample layout boundary.
        t, f = np.indices((T, F))
        keep = (t + 3 * f + index) % 11 > 1
        keep[1023:1025, index % F] = False
        raw_payload(source("rfi_RFImask"), (T // 1024, F, 128))[:] = np.packbits(
            keep.reshape(T // 1024, 1024, F).transpose(0, 2, 1),
            axis=-1,
            bitorder="little",
        )
        t, f, group = np.indices((T, F, 16))
        pl = (t // 32 + 5 * f + group + index) % 7 != 0
        # wholly absent input groups and a wholly absent time block
        pl[:, 0, 3] = False
        pl[4096:4160] = False
        raw_payload(source("pl_expanded_mask"), (T // 64, F, 2, 8, 8))[:] = np.packbits(
            pl.reshape(T // 64, 64, F, 2, 8).transpose(0, 2, 3, 4, 1),
            axis=-1,
            bitorder="little",
        )
        voltage = raw_payload(source("voltage"), (T, F, 128))
        # random offset-binary samples in [-7, 7], as testDataGen's random_signed_offset
        nibbles = np.random.default_rng(index).integers(
            1, 16, (2,) + voltage.shape, dtype=np.uint8
        )
        voltage[:] = (nibbles[0] << 4) | nibbles[1]
        voltage[~np.repeat(pl, 8, axis=2)] = 0x88  # offset-binary complex zero
        if index == 4:
            # a silent block has d_rho = 0 and no decision, which DtvRfiMask rejects
            voltage[:, 2, :] = 0x88
        keep_masks.append(keep)
        pl_masks.append(pl)
    pipeline.config = cfg = full
    for name in ("voltage", "rfi_RFImask", "pl_expanded_mask"):
        cfg.pop(f"gen_{name}", None)
        cfg.pop(f"dump_{name}", None)
        cfg[f"read_{name}"] = dict(
            kotekan_stage="rawFileRead",
            buf=f"host_{name}_buffer",
            base_dir="input",
            file_name=name,
            file_ext="raw",
            prefix_hostname=False,
            end_interrupt=False,
        )
    cfg.pop("samples_per_data_set")
    cfg.pop("num_gen_frames")
    for name in ("dtv_mask", "dtv_stat", "dtv_fine_support"):
        cfg[f"dump_{name}"] = dump(name)
    gpu = cfg["run_dtv_detector"]["gpu_0"]
    gpu["out_buffers"]["host_dtv_fine_support"] = "host_dtv_fine_support_buffer"
    gpu["commands"][0].update(
        dtv_fine_support_name="dtv_fine_support",
        permanent_mask_freq_ids=[freq_ids[0]],
    )
    gpu["commands"].append(
        dict(
            name="cudaOutputData",
            cuda_stream=4,
            gpu_mem="dtv_fine_support_buffer",
            out_buf="host_dtv_fine_support",
        )
    )
    cfg["host_dtv_RFImask_buffer"] = buffer(T * F // 8)
    # the production wiring of config/fengine/include/dtv_chord.j2
    cfg["combine"] = dict(
        kotekan_stage="DtvRfiMask",
        num_local_freq=F,
        rfi_buf="host_rfi_RFImask_buffer",
        dtv_buf="host_dtv_mask_buffer",
        stat_buf="host_dtv_stat_buffer",
        fine_support_buf="host_dtv_fine_support_buffer",
        out_buf="host_dtv_RFImask_buffer",
        permanent_mask_freq_ids=[freq_ids[0]],
        require_fine_freq_ids=[freq_ids[2]],
    )
    for name, dtype, extents, quantity, dims, scales in (
        (
            "rfi_RFImask",
            "uint1x8",
            [T // 1024, F, 128],
            "RFImask",
            ["T8hi128", "F", "T8lo128"],
            [1024, 1, 8],
        ),
        (
            "dtv_RFImask",
            "uint1x8",
            [T // 1024, F, 128],
            "RFImask",
            ["T8hi128", "F", "T8lo128"],
            [1024, 1, 8],
        ),
        ("dtv_mask", "int8", [1, F], "dtv_mask", ["T", "F"], [1, 1]),
        ("dtv_stat", "uint64", [1, F, 2], "dtv_stat", ["T", "F", "S"], [1, 1, 1]),
        (
            "dtv_fine_support",
            "int32",
            [1, F, 2],
            "dtv_fine_support",
            ["T", "F", "S"],
            [1, 1, 1],
        ),
    ):
        cfg[f"host_{name}_buffer"] = dict(
            kotekan_buffer="ndarray",
            num_frames=4,
            value_type=dtype,
            extents=extents,
            quantity_name=quantity,
            dimnames=dims,
            dimscalings=scales,
            metadata_pool="main_pool",
        )
    cfg["dump_combined"] = dump("dtv_RFImask")
    cfg["host_rficounts_buffer"] = dict(
        kotekan_buffer="ndarray",
        num_frames=4,
        value_type="int32",
        extents=[1, F],
        quantity_name="RFImask_counts",
        dimnames=["Tc", "F"],
        dimscalings=[T, 1],
        metadata_pool="main_pool",
    )
    cfg["count_rfi"] = dict(
        kotekan_stage="RfiMaskSum",
        num_local_freq=F,
        samples_per_data_set=T,
        sub_integration_ntime=T,
        rfi_downsampling_factor=1,
        in_buf="host_dtv_RFImask_buffer",
        out_buf="host_rficounts_buffer",
    )
    cfg["dump_rficounts"] = dump("rficounts")
    for name, size in (
        ("dtv_RFImask", T * F // 8),
        ("pl_expanded_mask", T * F * 2 * D // 64),
    ):
        cfg[f"host_{name}_ringbuffer"] = dict(
            kotekan_buffer="ring", ring_buffer_size=4 * size, metadata_pool="main_pool"
        )
        cfg[f"send_{name}"] = send(name, size)
    for product, command, input_name, size in (
        ("n2k_correlation", "cudaCorrelator", "voltage", F * 36 * 16 * 16 * 2 * 4),
        ("n2k_counts", "cudaPL1bitCorrelator", "pl_expanded_mask", F * 3 * 8 * 8 * 4),
    ):
        cfg[f"host_{product}_buffer"] = buffer(size)
        cmd = dict(
            name=command,
            num_elements=128,
            num_local_freq=F,
            sub_integration_ntime=T,
            rfi_RFImask_name="dtv_RFImask",
            **{f"{input_name}_name": input_name, f"{product}_name": product},
        )
        if command == "cudaPL1bitCorrelator":
            cmd.pop("num_elements")
            cmd.pop("num_local_freq")
        cfg[f"run_{product}"] = {
            "gpu_0": dict(
                kotekan_stage="cudaProcess",
                gpu_id=0,
                in_buffers={
                    f"host_{input_name}_ringbuffer": f"host_{input_name}_ringbuffer",
                    "host_dtv_RFImask_ringbuffer": "host_dtv_RFImask_ringbuffer",
                },
                out_buffers={f"host_{product}_buffer": f"host_{product}_buffer"},
                commands=[
                    cmd,
                    dict(name="cudaSyncOutput"),
                    dict(
                        name="cudaOutputData",
                        gpu_mem=f"{product}_buffer",
                        out_buf=f"host_{product}_buffer",
                    ),
                ],
            )
        }
        cfg[f"dump_{product}"] = dump(product)
    return pipeline, keep_masks, pl_masks, word


def triangles(matrix, block):
    n = matrix.shape[-1] // block
    return np.stack(
        [
            matrix[..., i * block : (i + 1) * block, j * block : (j + 1) * block]
            for i in range(n)
            for j in range(i + 1)
        ],
        axis=-3,
    )


def test_mask_visibility_and_counts_across_ring_wrap(
    tmp_path, runtime, num_times=T, reject_finite=False
):
    """The detector, DtvRfiMask and both correlators agree across ring wraps."""
    from pilot_proxy.fine_decision import fine_keep_v3

    T = num_times
    bundle = json.loads((runtime[1] / "pilot_profiles.json").read_text())
    if bundle["profiles"][0]["weight_bank_nbytes"] // 3 * 128 != T:
        pytest.skip(f"requires a bundle whose detector block is {T} samples")
    pipeline, masks, packet_masks, word = setup_pipeline(
        tmp_path, runtime, num_times=T, reject_finite=reject_finite
    )
    code, log = pipeline.run()
    assert code == 0, log[-12000:]

    def read(folder, name, size):
        result = reference.read_raw_frames(
            str(tmp_path / folder / f"{name}_*.raw"), size
        )
        assert len(result) == FRAMES
        return result

    voltage = read("input", "voltage", T * F * 128)
    combined = read("out", "dtv_RFImask", T * F // 8)
    vis = read("out", "n2k_correlation", F * 36 * 16 * 16 * 2 * 4)
    counts = read("out", "n2k_counts", F * 3 * 8 * 8 * 4)
    rficounts = read("out", "rficounts", F * 4)
    # the detector decides nothing: DtvRfiMask applies the word to the statistic
    assert not any(r.payload.any() for r in read("out", "dtv_mask", F))
    support_frames = read("out", "dtv_fine_support", F * 2 * 4)
    assert all((r.payload.view("<i4") == -1).all() for r in support_frames)
    stat_frames = read("out", "dtv_stat", F * 2 * 8)
    stats = [frame.payload.view("<u8").reshape(F, 2) for frame in stat_frames]
    assert all(
        frame.fpga_seq_num == (17 + i) * T * 4 and frame.time_downsampling_fpga == T * 4
        for i, frame in enumerate(stat_frames)
    )
    # freq_ids[0] is permanently masked and 1 and 3 are unbound: none is evaluated
    for stat in stats:
        assert stat[[0, 1, 3]].tolist() == [[0, 2**64 - 1]] * 3
    # the silent block has no decision
    assert stats[4][2].tolist() == [0, 0]
    kept = [fine_keep_v3(int(stat[2, 0]), int(stat[2, 1]), word) for stat in stats]
    if reject_finite:
        assert 0 in kept
    else:
        assert kept == [1, 1, 1, 1, None, 1]
    for index in range(FRAMES):
        good = masks[index].copy()
        good[:, 0] = False
        if kept[index] != 1:
            good[:, 2] = False
        packed = np.packbits(
            good.reshape(T // 1024, 1024, F).transpose(0, 2, 1),
            axis=-1,
            bitorder="little",
        )
        np.testing.assert_array_equal(
            combined[index].payload.reshape(T // 1024, F, 128), packed
        )
        np.testing.assert_array_equal(
            rficounts[index].payload.view("<i4"), (~good).sum(axis=0)
        )
        for product, period in ((combined, 4096), (vis, T * 4), (counts, T * 4)):
            assert product[index].fpga_seq_num == (17 + index) * T * 4
            assert product[index].time_downsampling_fpga == period
        raw = voltage[index].payload.reshape(T, F, 128).astype(np.int16)
        z = ((raw >> 4) - 8 + 1j * ((raw & 15) - 8)).astype(np.complex64)
        z *= good[:, :, None]
        expected_vis = np.stack([z[:, f].T @ z[:, f].conj() for f in range(F)])
        got_vis = vis[index].payload.view("<i4").reshape(F, 36, 16, 16, 2)
        want_vis = triangles(expected_vis, 16)
        np.testing.assert_array_equal(got_vis[..., 0], want_vis.real)
        np.testing.assert_array_equal(got_vis[..., 1], want_vis.imag)
        p = (packet_masks[index] & good[:, :, None]).astype(np.float64)
        expected_counts = np.stack([p[:, f].T @ p[:, f] for f in range(F)])
        got_counts = counts[index].payload.view("<i4").reshape(F, 3, 8, 8)
        np.testing.assert_array_equal(got_counts, triangles(expected_counts, 8))
        # Products without accepted samples have no measured visibility.
        assert np.any(expected_counts == 0)


@pytest.mark.parametrize("apply", [False, True])
def test_template_routes_both_correlators_and_rfi_counts(apply):
    env = Environment(loader=FileSystemLoader(str(ROOT / "config/fengine")))
    source = env.get_template("chord.j2").render(dtv_apply_mask=apply)
    cfg = yaml.safe_load(source)
    name = "dtv_RFImask" if apply else "rfi_RFImask"
    for stage in ("run_n2k_correlation", "run_n2k_counts"):
        gpu = cfg[stage]["gpu_0"]
        assert gpu["commands"][0]["rfi_RFImask_name"] == name
        assert f"host_{name}_ringbuffer" in gpu["in_buffers"]
    assert cfg["run_n2_counting"]["count_rfi_mask"]["in_buf"] == f"host_{name}_buffer"
    assert ("run_combine_dtv_mask" in cfg) is apply
    accumulate = cfg["run_N2_accumulate"].get("dtv_mask_enabled_updatable_config")
    if apply:
        assert (
            cfg["run_combine_dtv_mask"]["fine_support_buf"]
            == "host_dtv_fine_support_buffer"
        )
        # both stages follow one switch, so the recorded mask fraction is right
        assert (
            cfg["run_combine_dtv_mask"]["enabled_updatable_config"]
            == accumulate
            == "/dtv_mask_enabled"
        )
        assert cfg["dtv_mask_enabled"]["enabled"] is True
    else:
        assert accumulate is None and "dtv_mask_enabled" not in cfg


def test_template_passes_the_same_reject_all_limit_to_both_stages():
    env = Environment(loader=FileSystemLoader(str(ROOT / "config/fengine")))
    cfg = yaml.safe_load(
        env.get_template("chord.j2").render(
            dtv_apply_mask=True,
            dtv_permanent_mask_freq_ids=[4000],
            dtv_require_fine_freq_ids=[2408],
        )
    )
    detector = cfg["run_dtv_detector"]["gpu_0"]["commands"][0]
    combine = cfg["run_combine_dtv_mask"]
    assert (
        detector["permanent_mask_freq_ids"]
        == combine["permanent_mask_freq_ids"]
        == [4000]
    )
    assert combine["require_fine_freq_ids"] == [2408]
    assert detector["dtv_fine_support_name"] == "dtv_fine_support"


def test_chime_detector_is_diagnostic_in_each_numa_domain():
    env = Environment(loader=FileSystemLoader(str(ROOT / "config/chime")))
    template = env.get_template("chime_upgrade_2numa.j2")
    base = yaml.safe_load(template.render())
    cfg = yaml.safe_load(template.render(dtv_enabled=True, dtv_write_enabled=True))
    detect_only = yaml.safe_load(template.render(dtv_enabled=True))
    assert "run_dtv_detector" not in base["numa_0"]
    assert "run_dtv_detector" in detect_only["numa_0"]
    assert "write_dtv" not in detect_only["numa_0"]
    for numa in (0, 1):
        domain = cfg[f"numa_{numa}"]
        stage = domain["run_dtv_detector"]
        detector = stage["commands"][0]
        assert detector["receiver_channel_id_namespace"] == "chime_freq_id"
        assert detector["voltage_name"] == "xposed_voltage"
        assert detector["bf_mask_name"] == "bf_mask"
        assert stage["in_buffers"]["host_xposed_voltage_ringbuffer"].endswith(
            f"_n{numa}"
        )
        assert stage["in_buffers"]["host_bf_mask_ringbuffer"].endswith(f"_n{numa}")
        assert all(
            row["kotekan_stage"] == "rawFileWrite"
            and row["file_name"].endswith(f"_n{numa}")
            for row in domain["write_dtv"].values()
        )
        added = set(domain) - set(base[f"numa_{numa}"])
        assert added == {
            f"host_dtv_mask_buffer_n{numa}",
            f"host_dtv_stat_buffer_n{numa}",
            "run_dtv_detector",
            "write_dtv",
        }
        assert list(domain["write_dtv"]) == ["mask", "stat"]
        # a restart numbers on, and a missing output directory is created
        for name in ("mask", "stat"):
            raw = domain["write_dtv"][name]
            assert raw["continue_numbering"] is True and raw["create_base_dir"] is True


def test_chime_calibration_mode_writes_every_product():
    env = Environment(loader=FileSystemLoader(str(ROOT / "config/chime")))
    template = env.get_template("chime_upgrade_2numa.j2")
    cfg = yaml.safe_load(
        template.render(
            dtv_enabled=True, dtv_write_enabled=True, dtv_calibration_mode=True
        )
    )
    for numa in (0, 1):
        domain = cfg[f"numa_{numa}"]
        assert sorted(domain["write_dtv"]) == [
            "fine_powers",
            "fine_support",
            "mask",
            "powers",
            "stat",
        ]
        row = domain["write_dtv"]["fine_powers"]
        assert row["kotekan_stage"] == "hdf5FileWrite"
        assert row["file_name"] == f"dtv_fine_powers_n{numa}"
        detector = domain["run_dtv_detector"]["commands"][0]
        assert detector["dtv_fine_powers_rows"] == "num_freq_gpu_buf"
        # a restart keeps the previous run's files
        assert row["acq_dir"] is True
        for name in ("mask", "powers", "fine_support", "stat"):
            raw = domain["write_dtv"][name]
            assert raw["continue_numbering"] is True and raw["create_base_dir"] is True


def test_chime_detector_mask_visibility_and_counts_across_ring_wrap(tmp_path, runtime):
    """The K128 detector, DtvRfiMask and both correlators agree, with a word that
    flags the noise blocks."""
    test_mask_visibility_and_counts_across_ring_wrap(
        tmp_path, runtime, num_times=16384, reject_finite=True
    )
