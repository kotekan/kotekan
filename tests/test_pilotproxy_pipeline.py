"""Checks for complete, correctly timestamped PilotProxy captures."""

import importlib.util
import json
from pathlib import Path
import struct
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


def raw_frame(sequence=557056, downsampling=4, payload=b"abcd"):
    # layout of the chordMetadata.cpp serializer, with the complete metadata tail
    metadata = bytearray(148888)
    struct.pack_into("<7i", metadata, 0, 10, 24, 24, 12288, 128, 8, 17)
    struct.pack_into("<q", metadata, 32, sequence)
    struct.pack_into("<q", metadata, 40, downsampling)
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


@pytest.mark.parametrize("channel_key", ["chord_channel_id", "receiver_channel_id"])
@pytest.mark.parametrize(
    "fault", [None, "mask", "stat", "timing", "missing", "uncalibrated", "no_receiver"],
)
def test_verifier_cli_checks_capture_products(
    tmp_path, monkeypatch, capsys, channel_key, fault
):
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
    if fault == "uncalibrated":
        reference.side_effect = ValueError("physical channel 14 is not calibrated")
    monkeypatch.setattr(verifier, "expected_products", reference)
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
    (tmp_path / "pilot_profiles.json").write_text(json.dumps(bundle))
    (tmp_path / "weights.bin").write_bytes(bytes([0x11]) * 3 * verifier.K)
    voltage_size = (
        verifier.NUM_TIMES * verifier.NUM_FREQ * verifier.NUM_POL * verifier.NUM_DISHES
    )
    (tmp_path / "voltage_0.raw").write_bytes(
        raw_frame(payload=bytes([0x88]) * voltage_size)
    )
    masks = bytearray(verifier.NUM_FREQ)
    stats = bytearray(verifier.NUM_FREQ * 2 * 8)
    if fault == "mask":
        masks[0] = 1
    if fault == "stat":
        stats[0] = 1
    (tmp_path / "dtv_mask_0.raw").write_bytes(
        raw_frame(downsampling=4 * verifier.BLOCK_SAMPLES, payload=masks)
    )
    if fault != "missing":
        (tmp_path / "dtv_stat_0.raw").write_bytes(
            raw_frame(
                sequence=0 if fault == "timing" else 557056,
                downsampling=4 * verifier.BLOCK_SAMPLES,
                payload=stats,
            )
        )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "verify_pilotproxy_pipeline.py",
            "--bundle-dir",
            str(tmp_path),
            "--dump-dir",
            str(tmp_path),
            "--num-input-frames",
            "1",
        ],
    )
    assert verifier.main() == (0 if fault is None else 1)
    assert ("PASS:" if fault is None else "FAIL:") in capsys.readouterr().out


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
    assert "host_dtv_powers_buffer" not in config


@pytest.mark.parametrize("template", ["fengine/chord.j2", "chord/pathfinder.j2"])
@pytest.mark.parametrize("switches", [{"dtv_enabled": True}, {"dtv_apply_mask": True}])
def test_legacy_chord_detector_is_refused(template, switches):
    """The CHORD detector paths read powers, and the detector writes the v3 statistic."""
    jinja2 = pytest.importorskip("jinja2")
    folder, name = template.split("/")
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(ROOT / "config" / folder))
    with pytest.raises(
        jinja2.UndefinedError, match="are not supported in this template"
    ):
        env.get_template(name).render(**switches)
