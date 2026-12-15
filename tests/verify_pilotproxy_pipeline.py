#!/usr/bin/env python3
"""Compare recorded detector outputs with CPU calculations from the input voltages.

The raw array layouts and frequency IDs match config/tests/verify_pilotproxy_pipeline.yaml,
and the timing is read from the frame metadata. The channel
bindings, preprocessing, weights, and fine calibration are read from the runtime
bundle. The fine decision v3 statistics are computed with the matching PilotProxy
reference package. The detector makes no decision, so every mask row is 0.

Usage:
    python3 tests/verify_pilotproxy_pipeline.py --calibrate \
        --bundle-dir fake_data/pilotproxy_bundle
    python3 tests/verify_pilotproxy_pipeline.py --pilots 2408 2623 \
        --dump-dir fake_data/pilotproxy_verify --bundle-dir fake_data/pilotproxy_bundle

With --calibrate, a synthetic fine calibration for this test is written into
the bundle, and the bundle digests checked by the stage at load are restamped.
Without it, the script returns 0 when all expected captures and detector
products agree and 1 otherwise. --pilots names the frequency IDs the bundle must
bind; the check fails unless the bundle binds exactly those, so a pass always
compares at least one pilot. Every frame of every product must carry the
coarse frequency IDs of --freq-ids, in order, before any value is compared.
"""

import argparse
from dataclasses import dataclass
import glob
import hashlib
import json
import os
import struct
import sys

import numpy as np

# Geometry defaults. These must match verify_pilotproxy_pipeline.yaml.
NUM_TIMES = 8192
BLOCK_SAMPLES = 8192
NUM_FREQ = 4
NUM_POL = 2
NUM_DISHES = 8
K = 64
FREQ_IDS = [2408, 1600, 2623, 4000]
NUM_INPUT_FRAMES = 8

# Current chordMetadataFormat on the little-endian, 64-bit capture hosts.
CHORD_METADATA_SIZE = 148888
CHORD_METADATA_LIMITS = (10, 24, 24, 12288, 128, 8)
CHORD_METADATA_PREFIX = struct.Struct("<7i4xqq")
# The fields up to nfreq: name, type, dims, dim, dim_name, dim_scaling, stride, offset,
# nfreq. coarse_freq (int32[max_freq]) follows directly.
CHORD_METADATA_HEAD = struct.Struct("<7i4xqq24s2i10i240s10q10qqi")
COARSE_FREQ_UNSET = -1


@dataclass
class RawFrame:
    payload: np.ndarray
    fpga_seq_num: int
    time_downsampling_fpga: int
    coarse_freq: tuple = None  # ordered coarse frequency IDs, None when unset


def read_raw_frames(pattern, frame_size):
    """Read rawFileWrite dumps and keep the timing and frequency fields of chordMetadataFormat.

    Each frame is stored as a u32 metadata_size, the metadata, and the frame bytes.
    """
    frames = []
    for path in sorted(glob.glob(pattern)):
        with open(path, "rb") as f:
            data = f.read()
        offset = 0
        while offset < len(data):
            if len(data) - offset < 4:
                raise ValueError(
                    f"{path}: truncated metadata length at offset {offset}"
                )
            (metadata_size,) = struct.unpack_from("<I", data, offset)
            offset += 4
            metadata = data[offset : offset + metadata_size]
            if len(metadata) != metadata_size:
                raise ValueError(f"{path}: missing or truncated timing metadata")
            if metadata_size != CHORD_METADATA_SIZE:
                raise ValueError(
                    f"{path}: unsupported CHORD metadata size {metadata_size}"
                )
            # Six layout limits, frame counter, ABI padding, then FPGA timing.
            prefix = CHORD_METADATA_PREFIX.unpack_from(metadata)
            if prefix[:6] != CHORD_METADATA_LIMITS:
                raise ValueError(f"{path}: unsupported CHORD metadata layout")
            sequence, downsampling = prefix[-2:]
            if sequence < 0 or downsampling <= 0:
                raise ValueError(f"{path}: missing or invalid FPGA timing")
            nfreq = CHORD_METADATA_HEAD.unpack_from(metadata)[-1]
            if not 0 <= nfreq <= CHORD_METADATA_LIMITS[3]:
                raise ValueError(f"{path}: invalid nfreq {nfreq}")
            coarse_freq = struct.unpack_from(
                f"<{nfreq}i", metadata, CHORD_METADATA_HEAD.size
            )
            if not coarse_freq or coarse_freq[0] == COARSE_FREQ_UNSET:
                coarse_freq = None
            offset += metadata_size
            frame = data[offset : offset + frame_size]
            if len(frame) != frame_size:
                raise ValueError(f"{path}: truncated frame at offset {offset}")
            frames.append(
                RawFrame(
                    np.frombuffer(frame, dtype=np.uint8),
                    sequence,
                    downsampling,
                    coarse_freq,
                )
            )
            offset += frame_size
    return frames


def validate_frames(voltage, masks, stats, expected_input_frames, freq_ids=None):
    """Require a complete capture with matching absolute frame identities.

    With freq_ids, every frame of every product must also carry exactly these
    coarse frequency IDs, in this order.
    """
    frames_per_block = BLOCK_SAMPLES // NUM_TIMES
    if (
        expected_input_frames <= 0
        or BLOCK_SAMPLES % NUM_TIMES
        or expected_input_frames % frames_per_block
    ):
        raise ValueError("input frame count must contain whole detector blocks")
    num_blocks = expected_input_frames // frames_per_block
    if (len(voltage), len(masks), len(stats)) != (
        expected_input_frames,
        num_blocks,
        num_blocks,
    ):
        raise ValueError(
            f"expected {expected_input_frames} voltage / {num_blocks} mask / "
            f"{num_blocks} stat frames; got {len(voltage)} / {len(masks)} / {len(stats)}"
        )
    start = voltage[0].fpga_seq_num
    downsampling = voltage[0].time_downsampling_fpga
    for index, frame in enumerate(voltage):
        if (
            frame.fpga_seq_num != start + index * NUM_TIMES * downsampling
            or frame.time_downsampling_fpga != downsampling
        ):
            raise ValueError(f"voltage frame {index}: discontinuous FPGA timing")
    for name, frames in (("mask", masks), ("stat", stats)):
        for block, frame in enumerate(frames):
            expected_sequence = start + block * BLOCK_SAMPLES * downsampling
            if (
                frame.fpga_seq_num != expected_sequence
                or frame.time_downsampling_fpga != BLOCK_SAMPLES * downsampling
            ):
                raise ValueError(
                    f"{name} frame {block}: FPGA timing does not match voltage "
                    f"(expected {expected_sequence}, {BLOCK_SAMPLES * downsampling}; "
                    f"got {frame.fpga_seq_num}, {frame.time_downsampling_fpga})"
                )
    if freq_ids is not None:
        for name, frames in (("voltage", voltage), ("mask", masks), ("stat", stats)):
            for index, frame in enumerate(frames):
                if frame.coarse_freq != tuple(freq_ids):
                    raise ValueError(
                        f"{name} frame {index}: coarse frequencies {frame.coarse_freq} "
                        f"are not the expected {tuple(freq_ids)}"
                    )
    return num_blocks


def sign_extend_nibble_twos(nibble):
    """Two's-complement 4-bit sign extension of an unsigned nibble array."""
    return ((nibble.astype(np.int16) & 0xF) ^ 8) - 8


def detector_rows_from_voltage(
    block_bytes,
    freq_index,
    time_reverse_windows,
    *,
    num_freq=NUM_FREQ,
    num_dishes=NUM_DISHES,
    window_samples=K,
):
    """Decode [T, F, P, D] offset-binary bytes into (re, im) int16 detector rows.

    The arrays have shape [rows, K] in the row-major, stream-major order of the kernel.
    """
    block_samples = 128 * window_samples
    arr = block_bytes.reshape(block_samples, num_freq, NUM_POL, num_dishes)
    channel = arr[:, freq_index, :, :]  # [T, P, D]
    # streams [S, T] with s = p * D + d, then rows [S * W, K]
    streams = channel.transpose(1, 2, 0).reshape(NUM_POL * num_dishes, block_samples)
    rows = streams.reshape(-1, 128, window_samples).reshape(-1, window_samples)
    if time_reverse_windows:
        rows = rows[:, ::-1]  # adapter flip assumed by the weight templates
    real = ((rows.astype(np.int16) >> 4) & 0xF) - 8  # offset-binary decode
    imag = (rows.astype(np.int16) & 0xF) - 8
    return real, imag


def expected_row_projections(real, imag, weights_packed):
    """Exact complex projections [terms, rows, 2], computed on the CPU."""
    w = np.frombuffer(weights_packed, dtype=np.uint8).reshape(3, real.shape[1])
    w_real = sign_extend_nibble_twos(w >> 4)
    w_imag = sign_extend_nibble_twos(w)
    projections = []
    for term in range(3):
        # row . conj(w): re = xr*wr + xi*wi, im = xi*wr - xr*wi
        z_real = (real * w_real[term] + imag * w_imag[term]).sum(axis=1, dtype=np.int64)
        z_imag = (imag * w_real[term] - real * w_imag[term]).sum(axis=1, dtype=np.int64)
        projections.append(np.stack((z_real, z_imag), axis=-1))
    return np.stack(projections)


def synthetic_calibration(bundle):
    """Write a synthetic fine decision v3 word into every bundle profile.

    The words alternate between a quarter and four (Q16), so some blocks keep and
    some are flagged. Physical channel 37 keeps the status ``control``, as the
    detector requires. The calibration is for tests only.
    """
    for index, row in enumerate(bundle["profiles"]):
        row["fine_calibration"] = {
            "status": "control" if row.get("physical_channel") == 37 else "calibrated",
            "decision_version": "fine_decision_v3",
            "cfar_multiplier_q16": (1 << 14) if index % 2 == 0 else (4 << 16),
            "provenance": {
                "note": "Synthetic test calibration; not for deployment.",
                # lets DtvRfiMask switch the mask on in the tests
                "mask_qualification": {
                    "test_report_sha256": "0" * 64,
                    "reviewer": "synthetic test",
                },
            },
        }


BUNDLE_FILES = (
    "detector_contract.json",
    "pilot_profiles.json",
    "weights.bin",
    "weights.manifest.json",
)


def file_sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def write_sha256sums(bundle_dir):
    """Rewrite sha256sums.txt for the bundle files that exist."""
    lines = [
        f"{file_sha256(os.path.join(bundle_dir, name))}  {name}"
        for name in BUNDLE_FILES
        if os.path.exists(os.path.join(bundle_dir, name))
    ]
    with open(os.path.join(bundle_dir, "sha256sums.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


def seal_bundle(bundle_dir, pilot_profiles):
    """Write pilot_profiles.json and restamp the digests the stage checks at load.

    weights_sha256 in pilot_profiles.json and weights.manifest.json is set to
    the digest of weights.bin, then sha256sums.txt is rewritten.
    """
    weights = os.path.join(bundle_dir, "weights.bin")
    digest = file_sha256(weights) if os.path.exists(weights) else ""
    pilot_profiles["weights_sha256"] = digest
    with open(os.path.join(bundle_dir, "pilot_profiles.json"), "w") as f:
        json.dump(pilot_profiles, f, indent=2)
    manifest_path = os.path.join(bundle_dir, "weights.manifest.json")
    with open(manifest_path) as f:
        manifest = json.load(f)
    manifest["weights_sha256"] = digest
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    write_sha256sums(bundle_dir)


def expected_products(
    block_bytes, freq_ids, bundle, weight_bank, *, num_dishes=NUM_DISHES
):
    """Reference masks, v3 statistics, fine support and fine powers for one detector block.

    The statistics are computed with the fixed-point Python FFT and the integer
    references of PilotProxy. No GPU output is used to construct the expected
    products. The detector makes no decision, so every mask row is 0 and every
    support row (-1, -1). A row the detector does not evaluate holds
    [0, 2^64 - 1]. The fine powers [F, 3, 256] are zero for a frequency without
    a profile.
    """
    profiles = {
        row.get("receiver_channel_id", row.get("chord_channel_id")): row
        for row in bundle["profiles"]
    }
    reverse = bundle["input_preprocessing"][
        "time_reverse_detector_windows_before_kernel"
    ]
    stats = np.zeros((len(freq_ids), 2), dtype=np.uint64)
    stats[:, 1] = np.iinfo(np.uint64).max
    masks = np.zeros(len(freq_ids), dtype=np.uint8)
    support = np.full((len(freq_ids), 2), -1, dtype=np.int32)
    fine_powers = np.zeros((len(freq_ids), 3, 256), dtype=np.uint64)
    for index, freq_id in enumerate(freq_ids):
        profile = profiles.get(freq_id)
        if profile is None:
            continue
        from pilot_proxy.fine_decision import FINE_DECISION_VERSION, fine_stat_v3
        from pilot_proxy.fxfft import fine_power_fx

        offset = profile["weight_bank_offset_bytes"]
        weights = weight_bank[offset : offset + profile["weight_bank_nbytes"]]
        real, imag = detector_rows_from_voltage(
            block_bytes,
            index,
            reverse,
            num_freq=len(freq_ids),
            num_dishes=num_dishes,
            window_samples=profile["weight_bank_nbytes"] // 3,
        )
        projections = expected_row_projections(real, imag, weights)
        fine = fine_power_fx(projections, num_streams=NUM_POL * num_dishes)
        fine_powers[index] = fine
        calibration = profile["fine_calibration"]
        if calibration["status"] not in ("calibrated", "control"):
            raise ValueError(
                f"physical channel {profile['physical_channel']} is not calibrated"
            )
        if calibration["decision_version"] != FINE_DECISION_VERSION:
            raise ValueError(
                f"physical channel {profile['physical_channel']} is not "
                f"{FINE_DECISION_VERSION}"
            )
        stat = fine_stat_v3(fine)
        stats[index] = (stat.n_peak, stat.d_rho)
    return masks, stats, support, fine_powers


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dump-dir", default="fake_data/pilotproxy_verify")
    parser.add_argument("--bundle-dir", default="fake_data/pilotproxy_bundle")
    parser.add_argument(
        "--num-input-frames",
        type=int,
        default=NUM_INPUT_FRAMES,
        help="expected voltage frame count (default: %(default)s)",
    )
    parser.add_argument(
        "--freq-ids",
        type=int,
        nargs=NUM_FREQ,
        default=FREQ_IDS,
        help="coarse frequency IDs of the capture, in order (default: %(default)s)",
    )
    parser.add_argument(
        "--pilots",
        type=int,
        nargs="+",
        help="frequency IDs the bundle must bind as pilots; required to compare",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="write a synthetic fine calibration into the bundle and exit",
    )
    args = parser.parse_args()

    profiles_path = os.path.join(args.bundle_dir, "pilot_profiles.json")
    with open(profiles_path) as f:
        pilot_profiles = json.load(f)
    if args.calibrate:
        synthetic_calibration(pilot_profiles)
        seal_bundle(args.bundle_dir, pilot_profiles)
        print(f"wrote synthetic fine calibration to {profiles_path}")
        return 0
    with open(os.path.join(args.bundle_dir, "weights.bin"), "rb") as f:
        weight_bank = f.read()
    time_reverse_windows = bool(
        pilot_profiles["input_preprocessing"][
            "time_reverse_detector_windows_before_kernel"
        ]
    )
    print(
        "bundle input_preprocessing: time_reverse_detector_windows_before_kernel =",
        time_reverse_windows,
    )
    profiles_by_id = {
        row.get("receiver_channel_id", row.get("chord_channel_id")): row
        for row in pilot_profiles["profiles"]
        if row.get("receiver_channel_id", row.get("chord_channel_id")) is not None
    }
    if not args.pilots:
        print("FAIL: give the expected pilot bindings with --pilots")
        return 1
    freq_ids = list(args.freq_ids)
    bound = [freq_id for freq_id in freq_ids if freq_id in profiles_by_id]
    if sorted(bound) != sorted(args.pilots):
        print(
            f"FAIL: the bundle binds {bound} of the capture's frequencies {freq_ids}; "
            f"expected {sorted(args.pilots)}"
        )
        return 1

    voltage_size = NUM_TIMES * NUM_FREQ * NUM_POL * NUM_DISHES
    try:
        voltage = read_raw_frames(
            os.path.join(args.dump_dir, "voltage_*.raw"), voltage_size
        )
        masks = read_raw_frames(os.path.join(args.dump_dir, "dtv_mask_*.raw"), NUM_FREQ)
        stats = read_raw_frames(
            os.path.join(args.dump_dir, "dtv_stat_*.raw"), NUM_FREQ * 2 * 8
        )
        num_blocks = validate_frames(
            voltage, masks, stats, args.num_input_frames, freq_ids
        )
    except (OSError, ValueError) as exc:
        print(f"FAIL: {exc}")
        return 1

    frames_per_block = BLOCK_SAMPLES // NUM_TIMES
    failures = 0
    compared = {freq_id: [0, 0] for freq_id in bound}  # [blocks, mismatches]
    for block in range(num_blocks):
        block_bytes = np.concatenate(
            [
                frame.payload
                for frame in voltage[
                    block * frames_per_block : (block + 1) * frames_per_block
                ]
            ]
        )
        got_mask = masks[block].payload
        got_stats = (
            np.frombuffer(stats[block].payload.tobytes(), dtype="<u8")
            .reshape(NUM_FREQ, 2)
            .tolist()
        )
        try:
            want_masks, want_block_stats, _, _ = expected_products(
                block_bytes, freq_ids, pilot_profiles, weight_bank
            )
        except ValueError as exc:
            print(f"FAIL: {exc}")
            return 1
        for f, freq_id in enumerate(freq_ids):
            profile = profiles_by_id.get(freq_id)
            want_stat = want_block_stats[f].tolist()
            want_mask = int(want_masks[f])
            ok_stat = got_stats[f] == want_stat
            ok_mask = int(got_mask[f]) == want_mask
            status = "ok" if (ok_stat and ok_mask) else "MISMATCH"
            label = (
                f"pilot ch {profile['physical_channel']}" if profile else "non-pilot"
            )
            print(
                f"block {block} f={f} (freq_id {freq_id}, {label}): "
                f"mask got={int(got_mask[f])} want={want_mask}; stat "
                f"got={got_stats[f]} want={want_stat} -> {status}"
            )
            if not (ok_stat and ok_mask):
                failures += 1
            if freq_id in compared:
                compared[freq_id][0] += 1
                compared[freq_id][1] += not (ok_stat and ok_mask)

    for freq_id, (blocks, mismatches) in compared.items():
        channel = profiles_by_id[freq_id]["physical_channel"]
        print(
            f"pilot ch {channel} (freq_id {freq_id}): {blocks} blocks compared, "
            f"{mismatches} mismatching"
        )
    if failures:
        print(f"FAIL: {failures} mismatching channel-block(s)")
        return 1
    print(
        f"PASS: {num_blocks} blocks x {NUM_FREQ} channels bit-exact, "
        f"{len(compared)} pilot(s) tested"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
