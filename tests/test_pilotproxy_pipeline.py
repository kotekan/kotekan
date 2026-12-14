"""Checks for complete, correctly timestamped PilotProxy captures."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "verify_pilotproxy_pipeline", ROOT / "tests/verify_pilotproxy_pipeline.py"
)
verifier = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = verifier
spec.loader.exec_module(verifier)


def capture():
    start, downsampling = 557056, 4
    voltage, masks, powers = [], [], []
    for i in range(8):
        sequence = start + i * verifier.NUM_TIMES * downsampling
        for frames, factor in (
            (voltage, downsampling),
            (masks, downsampling * verifier.BLOCK_SAMPLES),
            (powers, downsampling * verifier.BLOCK_SAMPLES),
        ):
            frames.append(verifier.RawFrame(np.zeros(1, np.uint8), sequence, factor))
    return voltage, masks, powers


def test_complete_capture_preserves_epoch_and_downsampling():
    assert verifier.validate_frames(*capture(), 8) == 8


@pytest.mark.parametrize(
    "counts", [(8, 1, 1), (1, 1, 1), (8, 7, 8), (8, 8, 7), (9, 8, 8), (0, 0, 0)]
)
def test_incomplete_or_extra_frames_are_rejected(counts):
    frames = capture()
    selected = [
        items[:count] if count <= 8 else items + items[:1]
        for items, count in zip(frames, counts)
    ]
    with pytest.raises(ValueError, match="expected 8 voltage"):
        verifier.validate_frames(*selected, 8)


@pytest.mark.parametrize("product", [0, 1, 2])
@pytest.mark.parametrize("field", ["fpga_seq_num", "time_downsampling_fpga"])
def test_incorrect_frame_timing_is_rejected(product, field):
    frames = capture()
    setattr(frames[product][2], field, 0)
    with pytest.raises(ValueError, match="FPGA timing"):
        verifier.validate_frames(*frames, 8)


def raw_frame(
    sequence=557056, downsampling=4, payload=b"abcd", freq_ids=verifier.FREQ_IDS
):
    # layout of the chordMetadata.cpp serializer, with the complete metadata tail
    metadata = bytearray(148888)
    struct.pack_into("<7i", metadata, 0, 10, 24, 24, 12288, 128, 8, 17)
    struct.pack_into("<q", metadata, 32, sequence)
    struct.pack_into("<q", metadata, 40, downsampling)
    # nfreq, then coarse_freq
    struct.pack_into("<i", metadata, 528, len(freq_ids))
    struct.pack_into(f"<{len(freq_ids)}i", metadata, 532, *freq_ids)
    return struct.pack("<I", len(metadata)) + metadata + payload


def test_reads_timing_for_every_frame_in_a_file(tmp_path):
    path = tmp_path / "voltage_0000000.raw"
    path.write_bytes(raw_frame() + raw_frame(589824))
    frames = verifier.read_raw_frames(str(path), 4)
    assert [f.fpga_seq_num for f in frames] == [557056, 589824]
    assert [f.time_downsampling_fpga for f in frames] == [4, 4]
    assert frames[0].payload.tobytes() == b"abcd"


def test_reads_full_width_sequence(tmp_path):
    path = tmp_path / "voltage_0000000.raw"
    sequence = (1 << 40) + 557056
    path.write_bytes(raw_frame(sequence, 32768))
    frame = verifier.read_raw_frames(str(path), 4)[0]
    assert frame.fpga_seq_num == sequence
    assert frame.time_downsampling_fpga == 32768


@pytest.mark.parametrize("field", range(6))
def test_incompatible_metadata_limits_are_rejected(tmp_path, field):
    data = bytearray(raw_frame())
    struct.pack_into("<i", data, 4 + 4 * field, -1)
    path = tmp_path / "voltage_0000000.raw"
    path.write_bytes(data)
    with pytest.raises(ValueError, match="unsupported CHORD metadata layout"):
        verifier.read_raw_frames(str(path), 4)


@pytest.mark.parametrize("size", [28, 44, 148887, 148889])
def test_incompatible_metadata_size_is_rejected(tmp_path, size):
    prefix = raw_frame()[4:48]
    metadata = (prefix + bytes(size))[:size]
    path = tmp_path / "voltage_0000000.raw"
    path.write_bytes(struct.pack("<I", size) + metadata + b"abcd")
    with pytest.raises(ValueError, match="unsupported CHORD metadata size"):
        verifier.read_raw_frames(str(path), 4)


@pytest.mark.parametrize(
    "data",
    [
        b"x",
        struct.pack("<I", 148888),
        raw_frame()[:-10],
        raw_frame()[:-1],
        raw_frame(-1),
        raw_frame(downsampling=0),
    ],
    ids=[
        "one-byte",
        "size-only",
        "truncated-metadata",
        "truncated-payload",
        "negative-seq",
        "zero-downsampling",
    ],
)
def test_truncated_frames_or_missing_timing_are_rejected(tmp_path, data):
    path = tmp_path / "voltage_0000000.raw"
    path.write_bytes(data)
    with pytest.raises(ValueError):
        verifier.read_raw_frames(str(path), 4)


def test_reads_frequency_identity(tmp_path):
    path = tmp_path / "dtv_stat_0000000.raw"
    path.write_bytes(raw_frame() + raw_frame(freq_ids=[7, 5]))
    frames = verifier.read_raw_frames(str(path), 4)
    assert frames[0].coarse_freq == tuple(verifier.FREQ_IDS)
    assert frames[1].coarse_freq == (7, 5)


def write_capture(tmp_path, channel_key="receiver_channel_id", fault=None, ids=None):
    """A one-block capture whose bundle binds FREQ_IDS[0] (physical channel 14).

    ids maps a product (voltage, mask, stat) to the coarse IDs in its metadata.
    """
    ids = ids or {}
    bundle = {
        "input_preprocessing": {"time_reverse_detector_windows_before_kernel": False},
        "profiles": [
            {
                channel_key: verifier.FREQ_IDS[0],
                "physical_channel": 14,
                "weight_bank_offset_bytes": 0,
                "weight_bank_nbytes": 3 * verifier.K,
            }
        ],
    }
    verifier.synthetic_calibration(bundle)
    if fault == "uncalibrated":
        bundle["profiles"][0]["fine_calibration"]["status"] = "pending_campaign"
    elif fault == "no_receiver":
        bundle["profiles"][0][channel_key] = None
    elif fault == "unbound":
        bundle["profiles"][0][channel_key] = 1
    (tmp_path / "pilot_profiles.json").write_text(json.dumps(bundle))
    (tmp_path / "weights.bin").write_bytes(bytes([0x11]) * 3 * verifier.K)
    voltage_size = (
        verifier.NUM_TIMES * verifier.NUM_FREQ * verifier.NUM_POL * verifier.NUM_DISHES
    )
    (tmp_path / "voltage_0.raw").write_bytes(
        raw_frame(
            payload=bytes([0x88]) * voltage_size,
            freq_ids=ids.get("voltage", verifier.FREQ_IDS),
        )
    )
    masks = bytearray(verifier.NUM_FREQ)
    stats = bytearray(verifier.NUM_FREQ * 2 * 8)
    if fault == "mask":
        masks[0] = 1
    if fault == "stat":
        stats[0] = 1
    (tmp_path / "dtv_mask_0.raw").write_bytes(
        raw_frame(
            downsampling=4 * verifier.BLOCK_SAMPLES,
            payload=masks,
            freq_ids=ids.get("mask", verifier.FREQ_IDS),
        )
    )
    if fault != "missing":
        (tmp_path / "dtv_stat_0.raw").write_bytes(
            raw_frame(
                sequence=0 if fault == "timing" else 557056,
                downsampling=4 * verifier.BLOCK_SAMPLES,
                payload=stats,
                freq_ids=ids.get("stat", verifier.FREQ_IDS),
            )
        )


def run_verifier(tmp_path, monkeypatch, capsys, pilots=(), uncalibrated=False):
    """Run the CLI on a capture with a mocked reference; return (status, output)."""
    # The GPU integration tests check the reference arithmetic. Keep CLI checks
    # independent of the optional PilotProxy package used by those tests.
    reference = Mock(
        return_value=(
            np.zeros(verifier.NUM_FREQ, dtype=np.uint8),
            np.zeros((verifier.NUM_FREQ, 2), dtype=np.uint64),
            np.zeros((verifier.NUM_FREQ, 2), dtype=np.int32),
            np.zeros((verifier.NUM_FREQ, 3, 256), dtype=np.uint64),
        )
    )
    if uncalibrated:
        reference.side_effect = ValueError("physical channel 14 is not calibrated")
    monkeypatch.setattr(verifier, "expected_products", reference)
    argv = ["verify_pilotproxy_pipeline.py", "--bundle-dir", str(tmp_path)]
    argv += ["--dump-dir", str(tmp_path), "--num-input-frames", "1"]
    if pilots:
        argv += ["--pilots"] + [str(p) for p in pilots]
    monkeypatch.setattr(sys, "argv", argv)
    status = verifier.main()
    return status, capsys.readouterr().out


@pytest.mark.parametrize("channel_key", ["chord_channel_id", "receiver_channel_id"])
@pytest.mark.parametrize(
    "fault",
    [None, "mask", "stat", "timing", "missing", "uncalibrated", "no_receiver"],
)
def test_verifier_cli_checks_capture_products(
    tmp_path, monkeypatch, capsys, channel_key, fault
):
    write_capture(tmp_path, channel_key, fault)
    status, out = run_verifier(
        tmp_path,
        monkeypatch,
        capsys,
        pilots=[verifier.FREQ_IDS[0]],
        uncalibrated=fault == "uncalibrated",
    )
    assert status == (0 if fault is None else 1)
    assert ("PASS:" if fault is None else "FAIL:") in out
    if fault is None:
        assert "pilot ch 14 (freq_id 2408): 1 blocks compared, 0 mismatching" in out
        assert "1 pilot(s) tested" in out


@pytest.mark.parametrize(
    "fault, pilots",
    [
        (None, ()),
        (None, [verifier.FREQ_IDS[2]]),
        (None, [verifier.FREQ_IDS[0], verifier.FREQ_IDS[2]]),
        ("unbound", [verifier.FREQ_IDS[0]]),
    ],
    ids=["no-pilots-given", "other-pilot", "extra-pilot", "nothing-bound"],
)
def test_verifier_requires_the_expected_pilots(
    tmp_path, monkeypatch, capsys, fault, pilots
):
    # a capture that binds no pilot, or not the expected ones, is not a pass
    write_capture(tmp_path, fault=fault)
    status, out = run_verifier(tmp_path, monkeypatch, capsys, pilots=pilots)
    assert status == 1
    assert "FAIL:" in out and "PASS:" not in out


@pytest.mark.parametrize("product", ["voltage", "mask", "stat"])
@pytest.mark.parametrize(
    "ids",
    [verifier.FREQ_IDS[::-1], verifier.FREQ_IDS[:3], [-1, 0, 0, 0]],
    ids=["reversed", "short", "unset"],
)
def test_verifier_compares_frequency_labels(
    tmp_path, monkeypatch, capsys, product, ids
):
    # values and timing are correct; only the frequency labels of one product differ
    write_capture(tmp_path, ids={product: ids})
    status, out = run_verifier(
        tmp_path, monkeypatch, capsys, pilots=[verifier.FREQ_IDS[0]]
    )
    assert status == 1
    assert f"FAIL: {product} frame 0: coarse frequencies" in out


def test_all_unbound_capture_is_the_fallback():
    # with no bound frequency the reference is the detector's fallback: no decision and
    # the not-evaluated statistic on every row
    bundle = {
        "input_preprocessing": {"time_reverse_detector_windows_before_kernel": False},
        "profiles": [{"receiver_channel_id": 1, "physical_channel": 14}],
    }
    block = np.zeros(
        verifier.NUM_TIMES * verifier.NUM_FREQ * verifier.NUM_POL * verifier.NUM_DISHES,
        dtype=np.uint8,
    )
    masks, stats, support, powers = verifier.expected_products(
        block, verifier.FREQ_IDS, bundle, b""
    )
    assert not masks.any() and not powers.any()
    assert stats.tolist() == [[0, np.iinfo(np.uint64).max]] * verifier.NUM_FREQ
    assert support.tolist() == [[-1, -1]] * verifier.NUM_FREQ


def test_verifier_cli_calibration_restamps_all_bundle_digests(tmp_path, monkeypatch):
    bundle = {"profiles": [{"physical_channel": 14}, {"physical_channel": 15}]}
    (tmp_path / "pilot_profiles.json").write_text(json.dumps(bundle))
    (tmp_path / "weights.manifest.json").write_text("{}")
    (tmp_path / "detector_contract.json").write_text("{}")
    (tmp_path / "weights.bin").write_bytes(bytes([0x11]) * 3 * verifier.K)
    monkeypatch.setattr(
        sys,
        "argv",
        ["verify_pilotproxy_pipeline.py", "--calibrate", "--bundle-dir", str(tmp_path)],
    )
    assert verifier.main() == 0
    profiles = json.loads((tmp_path / "pilot_profiles.json").read_text())
    manifest = json.loads((tmp_path / "weights.manifest.json").read_text())
    digest = verifier.file_sha256(tmp_path / "weights.bin")
    assert profiles["weights_sha256"] == manifest["weights_sha256"] == digest
    assert all(
        row["fine_calibration"]["status"] == "calibrated"
        for row in profiles["profiles"]
    )
    lines = (tmp_path / "sha256sums.txt").read_text().splitlines()
    assert len(lines) == len(verifier.BUNDLE_FILES)
    for line in lines:
        digest, name = line.split()
        assert digest == verifier.file_sha256(tmp_path / name)


def test_default_chord_template_leaves_detector_disabled():
    jinja2 = pytest.importorskip("jinja2")
    yaml = pytest.importorskip("yaml")
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(ROOT / "config/fengine"))
    config = yaml.safe_load(env.get_template("chord.j2").render())
    assert "run_dtv_detector" not in config
    assert "host_dtv_mask_buffer" not in config
    assert "host_dtv_stat_buffer" not in config


def test_pathfinder_sends_what_recv_expects():
    jinja2 = pytest.importorskip("jinja2")
    yaml = pytest.importorskip("yaml")
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(ROOT / "config/chord"))
    config = yaml.safe_load(env.get_template("pathfinder.j2").render())
    recv = yaml.safe_load(env.get_template("recv.j2").render())
    # the fine_decision_v3 statistic is sent with the mask
    products = ["mask", "stat"]
    assert sorted(recv["buffer_recv_dtv"]) == sorted(products)
    assert sorted(recv["write_dtv"]) == sorted(products)
    assert sorted(k[: -len("_0")] for k in config["send_dtv"] if k.endswith("_0")) == (
        sorted(products)
    )
    detector = config["run_dtv_detector"]["gpu_0"]["commands"][0]
    assert "dtv_fine_powers_name" not in detector
    # DtvRfiMask reads the fine support and the statistic.
    assert "host_dtv_fine_support_buffer_0" in config
    merge = config["merge_dtv_mask"]["half_0"]
    assert merge["stat_buf"] == "host_dtv_stat_buffer_0"
    assert detector["dtv_stat_name"] == "dtv_stat"
    for product in products:
        sent = config[f"host_dtv_{product}_send_buffer_0"]["extents"]
        sent = [config[e] if isinstance(e, str) else e for e in sent]
        assert recv[f"dtv_{product}_buffer"]["extents"] == sent
        assert recv["buffer_recv_dtv"][product]["listen_port"] == (
            config["send_dtv"][f"{product}_0"]["server_port"]
        )
    # every stage of the recv node listens on its own port (11039 is the incoherent beam on chord)
    ports = list(_values(recv, "listen_port"))
    assert len(ports) == len(set(ports)), sorted(ports)


def _values(tree, key):
    """Every value of key anywhere in a rendered config."""
    if isinstance(tree, dict):
        for k, v in tree.items():
            if k == key:
                yield v
            else:
                yield from _values(v, key)
    elif isinstance(tree, list):
        for v in tree:
            yield from _values(v, key)


def test_pathfinder_dtv_switches():
    jinja2 = pytest.importorskip("jinja2")
    yaml = pytest.importorskip("yaml")
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(ROOT / "config/chord"))
    config = yaml.safe_load(env.get_template("pathfinder.j2").render())
    # The detector runs, and both endpoints start off.
    assert "run_dtv_detector" in config
    assert config["dtv_mask_enabled"]["enabled"] is False
    assert config["dtv_write_enabled"]["enabled"] is False
    merge = config["merge_dtv_mask"]["half_0"]
    assert merge["enabled_updatable_config"] == "/dtv_mask_enabled"
    accumulate = config["n2_accumulate"]
    assert accumulate["dtv_mask_enabled_updatable_config"] == "/dtv_mask_enabled"
    n2k = config["run_n2k"]["gpu_0"]["commands"]
    assert [c["rfi_RFImask_name"] for c in n2k if "rfi_RFImask_name" in c] == [
        "dtv_RFImask"
    ]


def test_pathfinder_without_dtv():
    jinja2 = pytest.importorskip("jinja2")
    yaml = pytest.importorskip("yaml")
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(ROOT / "config/chord"))
    config = yaml.safe_load(env.get_template("pathfinder.j2").render(dtv_enabled=False))
    recv = yaml.safe_load(env.get_template("recv.j2").render(dtv_enabled=False))
    assert not [key for key in list(config) + list(recv) if "dtv" in key]
    assert "dtv_mask_enabled_updatable_config" not in config["n2_accumulate"]
    # The correlator reads the SK mask itself.
    n2k = config["run_n2k"]["gpu_0"]["commands"]
    assert [c["rfi_RFImask_name"] for c in n2k if "rfi_RFImask_name" in c] == [
        "rfi_RFImask"
    ]


@pytest.mark.parametrize("apply_mask", [False, True])
def test_dtv_diagnostics_preserve_per_frame_metadata(apply_mask):
    jinja2 = pytest.importorskip("jinja2")
    yaml = pytest.importorskip("yaml")
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(ROOT / "config/fengine"))
    config = yaml.safe_load(
        env.get_template("chord.j2").render(
            dtv_enabled=not apply_mask, dtv_apply_mask=apply_mask
        )
    )
    for name in ("write_dtv_mask", "write_dtv_stat"):
        assert config["write_data"][name]["create_single_file"] is False


@pytest.mark.parametrize("apply_mask", [False, True])
def test_detector_runs_on_its_own_cuda_streams(apply_mask):
    jinja2 = pytest.importorskip("jinja2")
    yaml = pytest.importorskip("yaml")
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(ROOT / "config/fengine"))
    off = yaml.safe_load(env.get_template("chord.j2").render())
    on = yaml.safe_load(
        env.get_template("chord.j2").render(
            dtv_enabled=not apply_mask, dtv_apply_mask=apply_mask
        )
    )
    detector = on["run_dtv_detector"]["gpu_0"]
    assert detector["num_cuda_streams"] == 5
    commands = [(c["name"], c["cuda_stream"]) for c in detector["commands"]]
    assert commands[:2] == [("cudaPilotProxyDetector", 3), ("cudaSyncOutput", 4)]
    assert commands[2:] == [("cudaOutputData", 4)] * 3

    # Every other stage keeps the default streams 0 to 2, so 3 and 4 are free.
    def stream_keys(node, path=""):
        if isinstance(node, list):
            node = dict(enumerate(node))
        if not isinstance(node, dict):
            return []
        found = [f"{path}/{key}" for key in node if "cuda_stream" in str(key)]
        for key, value in node.items():
            if path or key != "run_dtv_detector":
                found += stream_keys(value, f"{path}/{key}")
        return found

    assert stream_keys(on) == stream_keys(off) == []


# A first relay run: channel 29's keep bit from its pilot node to one other node by
# unicast, for one sister bin of 29 there.
RELAY_UNICAST = {
    "dtv_gate": True,
    "dtv_relay": True,
    "dtv_relay_bundle_hash": "84303834080af931",
    "dtv_relay_multicast": False,
    "dtv_relay_fanout": {"29": ["10.10.0.2"]},
    "dtv_relay_sister_freq_ids": [2870],
}


def test_pathfinder_relay_unicast():
    jinja2 = pytest.importorskip("jinja2")
    yaml = pytest.importorskip("yaml")
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(ROOT / "config/chord"))
    template = env.get_template("pathfinder.j2")
    # without the two keys the relay is multicast
    multicast = dict(RELAY_UNICAST)
    del multicast["dtv_relay_multicast"], multicast["dtv_relay_fanout"]
    multicast = yaml.safe_load(template.render(**multicast))
    for half in multicast["send_dtv_relay"].values():
        assert "relay_multicast" not in half and "relay_fanout" not in half
    assert "relay_multicast" not in multicast["receive_dtv_relay"]["half_0"]

    config = yaml.safe_load(template.render(**RELAY_UNICAST))
    for n in ("half_0", "half_1"):
        sender = config["send_dtv_relay"][n]
        assert sender["relay_multicast"] is False
        assert sender["relay_fanout"] == {"29": ["10.10.0.2"]}
        receiver = config["receive_dtv_relay"][n]
        assert receiver["relay_multicast"] is False
        assert receiver["relay_sister_freq_ids"] == [2870]
        assert "relay_fanout" not in receiver


CHIME_BUNDLE = ROOT / "config/chime/dtv_bundles/chime-fixed-word-5a180a8b"


def chime_relay_unicast():
    """RELAY_UNICAST for the installed CHIME bundle: its hash, and a sister bin of 29."""
    profiles = (CHIME_BUNDLE / "pilot_profiles.json").read_bytes()
    weights = (CHIME_BUNDLE / "weights.bin").read_bytes()
    pilot = next(
        row["receiver_channel_id"]
        for row in json.loads(profiles)["profiles"]
        if row["physical_channel"] == 29
    )
    sister = pilot - 1
    # CHIME bin k spans 800 - 400 (k + 1/2) / 1024 to 800 - 400 (k - 1/2) / 1024 MHz, and
    # channel 29 is 560 to 566 MHz
    assert 560 <= 800 - 400 * (sister + 0.5) / 1024 < 800 - 400 * (sister - 0.5) / 1024
    assert 800 - 400 * (sister - 0.5) / 1024 <= 566
    return dict(
        RELAY_UNICAST,
        dtv_enabled=True,
        dtv_runtime_bundle_dir=str(CHIME_BUNDLE),
        dtv_relay_bundle_hash=hashlib.sha256(profiles + weights).hexdigest()[:16],
        dtv_relay_sister_freq_ids=[sister],
    )


def test_chime_relay_unicast():
    jinja2 = pytest.importorskip("jinja2")
    yaml = pytest.importorskip("yaml")
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(ROOT / "config/chime"))
    template = env.get_template("chime_upgrade_2numa.j2")
    settings = chime_relay_unicast()
    # channel 29 is at 614 in the installed bundle
    assert settings["dtv_relay_sister_freq_ids"] == [613]
    assert settings["dtv_relay_bundle_hash"] == "f16bb6067923862c"
    multicast = dict(settings)
    del multicast["dtv_relay_multicast"], multicast["dtv_relay_fanout"]
    multicast = yaml.safe_load(template.render(**multicast))
    config = yaml.safe_load(template.render(**settings))
    for numa in ("numa_0", "numa_1"):
        assert "relay_multicast" not in multicast[numa]["receive_dtv_relay"]
        assert "relay_multicast" not in multicast[numa]["send_dtv_relay"]
        assert "relay_fanout" not in multicast[numa]["send_dtv_relay"]
        sender = config[numa]["send_dtv_relay"]
        assert sender["relay_multicast"] is False
        assert sender["relay_fanout"] == {"29": ["10.10.0.2"]}
        receiver = config[numa]["receive_dtv_relay"]
        assert receiver["relay_multicast"] is False
        assert receiver["relay_sister_freq_ids"] == [613]
        assert receiver["relay_bundle_hash"] == "f16bb6067923862c"
        assert receiver["pilot_profiles_path"] == str(
            CHIME_BUNDLE / "pilot_profiles.json"
        )
        assert "relay_fanout" not in receiver


TIMING = {
    "ahead_frames": 4,
    "timeout_frames": 1.5,
    "link_down_frames": 5,
    "alarm_s": 2.0,
}


def test_relay_timing_reaches_every_receiver():
    jinja2 = pytest.importorskip("jinja2")
    yaml = pytest.importorskip("yaml")
    sites = (
        ("config/chord", "pathfinder.j2", RELAY_UNICAST),
        ("config/chime", "chime_upgrade_2numa.j2", chime_relay_unicast()),
    )
    for directory, name, settings in sites:
        env = jinja2.Environment(loader=jinja2.FileSystemLoader(ROOT / directory))
        template = env.get_template(name)
        plain = yaml.safe_load(template.render(**settings))
        config = yaml.safe_load(template.render(**settings, dtv_relay_timing=TIMING))
        receivers = [
            s for s in _stages(config) if s.get("kotekan_stage") == "DtvRelayReceiver"
        ]
        assert len(receivers) == 2
        for receiver in receivers:
            assert {k: receiver[k] for k in TIMING} == TIMING
        assert not [
            k
            for s in _stages(plain)
            if s.get("kotekan_stage") == "DtvRelayReceiver"
            for k in TIMING
            if k in s
        ]


RELAY_SITES = {
    "pathfinder": ("config/chord/pathfinder.j2", RELAY_UNICAST),
    "chime": ("config/chime/chime_upgrade_2numa.j2", chime_relay_unicast()),
}


def _load(site, **settings):
    """A site config as the kotekan loader reads it (render, then YAML)."""
    pytest.importorskip("jinja2")
    pytest.importorskip("yaml")
    from kotekan import config as kotekan_config

    path, defaults = RELAY_SITES[site]
    options = json.dumps(dict(defaults, **settings))
    return kotekan_config.load_config_file(
        str(ROOT / path), return_dict=True, jinja_options=options
    )


def _receivers(config):
    return [s for s in _stages(config) if s.get("kotekan_stage") == "DtvRelayReceiver"]


@pytest.mark.parametrize("site", sorted(RELAY_SITES))
def test_relay_timing_keeps_shadow_mode_and_gate(site):
    plain = _load(site, dtv_relay_mode="shadow")
    config = _load(site, dtv_relay_mode="shadow", dtv_relay_timing=TIMING)
    receivers = _receivers(config)
    assert len(receivers) == 2
    for receiver in receivers:
        assert receiver["relay_mode"] == "shadow"
        assert receiver["timeout_frames"] == 1.5
        for key in TIMING:
            del receiver[key]
    # apart from the timing keys the config, gate buffers included, is unchanged
    assert config == plain


@pytest.mark.parametrize("site", sorted(RELAY_SITES))
@pytest.mark.parametrize(
    "timing",
    [{"relay_mode": "apply"}, {"timeout_frame": 1.5}, {"ahead_frames": 4, "mode": 1}],
)
def test_relay_timing_refuses_other_keys(site, timing):
    jinja2 = pytest.importorskip("jinja2")
    bad = next(k for k in timing if k not in TIMING)
    with pytest.raises(jinja2.exceptions.UndefinedError, match=f"unknown key {bad}"):
        _load(site, dtv_relay_mode="shadow", dtv_relay_timing=timing)


def _stages(tree):
    """Every block of a rendered config that names a kotekan_stage."""
    if isinstance(tree, dict):
        if "kotekan_stage" in tree:
            yield tree
        for v in tree.values():
            yield from _stages(v)


GATE_ONLY = {
    "pathfinder": ("config/chord", "pathfinder.j2", {}),
    "chime": ("config/chime", "chime_upgrade_2numa.j2", {"dtv_enabled": True}),
    "fengine": ("config/fengine", "chord.j2", {"dtv_apply_mask": True}),
}


@pytest.mark.parametrize("site", sorted(GATE_ONLY))
def test_gate_without_relay(site):
    jinja2 = pytest.importorskip("jinja2")
    yaml = pytest.importorskip("yaml")
    directory, name, settings = GATE_ONLY[site]
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(ROOT / directory))
    config = yaml.safe_load(env.get_template(name).render(dtv_gate=True, **settings))
    # DtvRfiMask writes each gate buffer and N2Accumulate reads it, with no relay between
    written = sorted(_values(config, "out_dtv_gate_buf"))
    assert written and written == sorted(_values(config, "in_dtv_gate_buf"))
    assert not [s for s in _values(config, "kotekan_stage") if s.startswith("DtvRelay")]


def check_config(template, settings):
    """Run kotekan --check-config on a site template with these variables.

    The site configs need a build with DPDK and CUDA. The GPU job names its binary in
    PILOTPROXY_TEST_BINARY and must run the check; any other build without those stages
    reports the check as unsupported.
    """
    pytest.importorskip("jinja2")
    binary = os.environ.get("PILOTPROXY_TEST_BINARY")
    required = bool(binary)
    if not binary:
        from kotekan import runner

        binary = runner.KotekanRunner.kotekan_binary()
    if not binary or not Path(binary).exists():
        message = "unsupported: no kotekan binary"
        if required:
            pytest.fail(message)
        pytest.skip(message)
    version = json.loads(subprocess.check_output([binary, "--version-json"]))
    missing = {"dpdkCore", "cudaProcess"} - set(version.get("available_stages", []))
    if missing:
        message = f"unsupported: {template} needs a build with {sorted(missing)}"
        if required:
            pytest.fail(message)
        pytest.skip(message)
    command = [binary, "--check-config", "-c", str(ROOT / template)]
    command += ["-e", json.dumps(settings)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


def test_pathfinder_relay_unicast_check_config():
    check_config("config/chord/pathfinder.j2", RELAY_UNICAST)


def test_chime_relay_unicast_check_config():
    check_config("config/chime/chime_upgrade_2numa.j2", chime_relay_unicast())
