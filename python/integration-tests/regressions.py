"""CPU controls for the integration checks. Run with python regressions.py."""

import hashlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
import yaml

import check_badfeeds
import check_beams
import check_beamshape
import check_fringestop
import check_inputs
import check_loading
import check_longrun
import check_overflow
import check_packetloss
import check_upchan
import kit
import run


class Checks(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)

    def test_frames(self):
        name = "frb2_beams"
        var = dict(first_fpga_seq_num=20, outputs=[name])
        writer = dict(in_buf="buf", create_single_file=False, max_frames=2)
        buf = dict(
            extents=[1, 4, 2, 256],
            dimnames=["T", "R", "F", "t"],
            dimscalings=[49152, 1, 1, 192],
        )
        config = dict(
            frequency_channels=[0],
            upchan_factors=[2],
            upchan_channel_ranges={2: [0, 1]},
            max_upchannelization_factor=2,
            frb_downsampling_factor=192,
            buf=buf,
            write_data={"write_" + name: writer},
        )
        for k in range(2):
            path = self.path / f"{name}.{k}.h5"
            with h5py.File(path, "w") as f:
                d = f.create_dataset(name, shape=buf["extents"], dtype="f2")
                d.attrs.update(
                    dim_names=buf["dimnames"],
                    dim_scalings=buf["dimscalings"],
                    fpga_seq_num=23 + k * 49152,
                    time_downsampling_fpga=49152,
                    coarse_freq=[0, 0],
                    freq_upchan_factor=[2, 2],
                    freq_upchan_index=[0, 1],
                )
        args = self.path, var, config
        kit.audit_files(*args)
        for key, wrong in [
            ("time_downsampling_fpga", 1),
            ("dim_scalings", [49152, 1, 1, 1]),
            ("freq_upchan_index", [0, 0]),
            ("coarse_freq", [0, 1]),
            ("fpga_seq_num", 23),
        ]:
            with h5py.File(path, "r+") as f:
                attrs = f[name].attrs
                old = attrs[key]
                attrs[key] = wrong
                with self.assertRaisesRegex(kit.CheckFailed, "wrong|expected|strides"):
                    kit.audit_files(*args)
                attrs[key] = old
        duplicate = self.path / f"{name}.01.h5"
        duplicate.write_bytes(path.read_bytes())
        with self.assertRaisesRegex(kit.CheckFailed, "duplicate"):
            kit.audit_files(*args)
        duplicate.unlink()
        path.unlink()
        with self.assertRaisesRegex(kit.CheckFailed, "missing"):
            kit.audit_files(*args)

    def test_hfb_positions(self):
        name = "hfb2_beam_positions"
        var = dict(first_fpga_seq_num=20, outputs=[name])
        writer = dict(in_buf="buf", create_single_file=False, max_frames=1)
        buf = dict(extents=[4, 2], dimnames=["R", "X/Y"], dimscalings=[1, 1])
        config = dict(
            frequency_channels=[0],
            max_upchannelization_factor=2,
            frb2_weights_lifetime_in_samples=64,
            hfb2_weights_lifetime_in_samples=128,
            buf=buf,
            write_data={"write_" + name: writer},
        )
        with h5py.File(self.path / f"{name}.0.h5", "w") as f:
            d = f.create_dataset(name, shape=buf["extents"], dtype="f4")
            d.attrs.update(
                dim_names=buf["dimnames"],
                dim_scalings=buf["dimscalings"],
                fpga_seq_num=23,
                time_downsampling_fpga=128,
            )
        kit.audit_files(self.path, var, config)
        config["hfb2_weights_lifetime_in_samples"] = 64
        with self.assertRaisesRegex(kit.CheckFailed, "time_downsampling_fpga"):
            kit.audit_files(self.path, var, config)

    def test_quarter_wave(self):
        prefix = self.path / "pathfinder_phases_n2"
        prefix.mkdir()
        config = dict(
            num_dishes=2,
            num_times=4,
            num_samples_per_frame=8,
            adc_frequency=8,
            frequency_channels=[1],
            n2k_samples_per_data_set=4,
            write_data=dict(write_n2_vis=dict(create_single_file=False, max_frames=1)),
            n2=dict(kotekan_stage="N2Accumulate", num_subintegrations_per_bin=1),
        )
        source = dict(tone_cycles_per_frame=1, direction=[0.5, 0], amplitude=1)
        # Independent sky frequencies, voltage ratios and upper-triangle products.
        for zone, nu, voltage, product in [(1, 1.25, 1j, -1j), (2, 6.75, -1j, 1j)]:
            for sign in (1, -1):
                config["telescope"] = dict(
                    nyquist_zone=zone,
                    dish_separation_x_m=sign * kit.C0 / (2 * nu),
                    dish_separation_y_m=1,
                    dish_inputs=[
                        dict(
                            type="ArrayDish",
                            dish_idx=i,
                            grid_x_idx=i,
                            grid_y_idx=0,
                            feed_pos_disp_m=[0] * 3,
                        )
                        for i in (0, 1)
                    ],
                )
                self.assertEqual(kit.sky_frequency(config, 1, 0.25), nu)
                g = kit.geometric_phases(config, source["direction"], [nu])[0]
                np.testing.assert_allclose(g, [1, sign * voltage], atol=1e-12)
                self.assertAlmostEqual(g[1].conjugate(), sign * product)
                a, b = np.triu_indices(4)
                vis = np.where(
                    a % 2 == b % 2, 1, np.where(a % 2, -sign * product, sign * product)
                )
                path = prefix / "n2_vis.0.h5"
                var = dict(first_fpga_seq_num=0, outputs=["n2_vis"], sources=[source])
                prefix.with_suffix(".yaml").write_text(yaml.safe_dump(config))
                prefix.with_suffix(".json").write_text(json.dumps(var))
                with h5py.File(path, "w") as f:
                    f.attrs.update(
                        freq_id=1,
                        fpga_start_tick=0,
                        n_valid_fpga_ticks=4,
                        frame_length_fpga_ticks=4,
                    )
                    f["vis"] = np.stack([vis.real, vis.imag], axis=1)
                self.recheck(0, "PASS")
                with h5py.File(path, "r+") as f:
                    f["vis"][:, 1] = -vis.imag
                self.recheck(1, "phase of V_ab")

    def test_tone(self):
        attrs = dict(
            coarse_freq=[4, 4, 7, 7],
            freq_upchan_factor=[2] * 4,
            freq_upchan_index=[0, 1, 0, 1],
            dim_names=[],
            type="float32",
        )
        x = np.zeros((1, 5, 4, 8))
        x[0, 1, 1::2] = 100
        x[0, 2, 1::2] = 99
        frb = kit.Output("frb2_beams", x.copy(), attrs, [attrs])
        kit.frb2_peak_line(frb, 2, 0.1)
        for bad in (np.zeros_like(x), x[:, :, ::-1]):
            frb.data = bad
            with self.assertRaisesRegex(kit.CheckFailed, "no excess|misplaced"):
                kit.frb2_peak_line(frb, 2, 0.1)
        for value in (0, 90, np.nan):
            frb.data = x.copy()
            frb.data[0, 2, 3] = value
            if value == 0:
                frb.data[0, 1, 3] = 0
            with self.assertRaisesRegex(
                kit.CheckFailed, "no excess|misplaced|below 98%|nonfinite"
            ):
                kit.frb2_peak_line(frb, 2, 0.1)

    def test_codes(self):
        for invalid, low, high in [(-8, -7, 7), (0, 1, 254)]:

            def check(x, q, scale=1, offset=10):
                return kit.check_codes(
                    np.array(x),
                    np.array([True, True, False]),
                    np.array(q),
                    np.array(offset),
                    np.array(scale),
                    invalid,
                    low,
                    high,
                )

            code = [2, 3, invalid]
            self.assertEqual(check([12, 13, 0], code), 2)
            check([low - 10, high + 20, 0], [low, high, invalid])
            const = [max(0, low)] * 2 + [invalid]
            check([10, 10, 0], const, 0)
            for x, q, scale, offset in [
                ([10, 11, 0], const, 0, 10),
                ([12, 13, 0], code, 1, 15),
                ([12, 13, 0], code, -1, 10),
                ([12, 13, 0], code, 1, np.nan),
                ([12, 13, 0], [2, 3, 1], 1, 10),
                ([12, 13, 0], [2, high + 1, invalid], 1, 10),
            ]:
                with self.assertRaisesRegex(kit.CheckFailed, "frb3_beams"):
                    check(x, q, scale, offset)

    def test_empty_chunk(self):
        power = np.array([[[[0.0, 0.0], [0.0, 1.0]]]])
        q = np.array([[[[-8, -8], [0, 1]]]])
        scale = np.array([[[[0.0], [1.0]]]])
        offset = np.zeros_like(scale)
        codes = (q, offset, scale, -8, -7, 7)
        kit.check_reconstruction(power, q != -8, codes)
        offset[0, 0, 0, 0] = 1
        with self.assertRaisesRegex(kit.CheckFailed, "empty chunk"):
            kit.check_reconstruction(power, q != -8, codes)

    def test_chime_order(self):
        data = np.zeros((1, 1, 1, 16, 4, 4, 16, 16), np.uint8)
        data[...] = np.arange(1, 65).reshape(4, 16, 1)
        params = np.zeros(data.shape[:-2] + (2,), np.float16)
        params[..., 1] = 1
        x = np.broadcast_to(np.arange(1, 65)[None, None, :, None], (1, 4, 64, 256))
        for name, samples in [("frb3_beams", data), ("frb3_beams_offsetscale", params)]:
            with h5py.File(self.path / (name + ".h5"), "w") as f:
                d = f.create_dataset(name, data=samples)
                d.attrs.update(dim_names=["T"], type="uint8")
        labels = np.array([(f, 16, i) for f in range(4) for i in range(16)]).T
        for flip_data, flip_labels in [
            (False, False),
            (True, False),
            (False, True),
            (True, True),
        ]:
            with h5py.File(self.path / "frb3_beams.h5", "r+") as f:
                d = f["frb3_beams"]
                d[...] = data[..., ::-1, :] if flip_data else data
                d.attrs.update(
                    fpga_seq_num=0,
                    time_downsampling_fpga=1,
                    coarse_freq=labels[0],
                    freq_upchan_factor=labels[1],
                    freq_upchan_index=labels[2, ::-1] if flip_labels else labels[2],
                )
                attrs = kit._read_attrs(d)

            def verify():
                kit.audit_frame("frb3_beams", attrs, 0, 1, labels)
                kit.check_reconstruction(x, True, kit.frb3_codes(self.path, 64))

            if flip_data or flip_labels:
                with self.assertRaisesRegex(kit.CheckFailed, "wrong|reconstruct"):
                    verify()
            else:
                verify()

    def test_overflow(self):
        peak = np.array([16, 12])
        data = np.tile(peak[None, :, None, None], (2, 1, 1, 1))
        check_overflow.check_full_scale(data, peak, np.array([False, False]), 192)
        lo, hi = check_overflow.direct_limits(98 * 512**2 / (2 * 24**2), 192)
        self.assertLessEqual(lo, 21792)
        self.assertGreaterEqual(hi, 21792)
        for factor in (0, 0.75):
            with self.assertRaisesRegex(kit.CheckFailed, "zenith"):
                check_overflow.check_full_scale(
                    data * factor, peak, np.array([True, False]), 192
                )

    def test_missing_slot(self):
        data = np.ones((1, 2, 3, 4))
        illuminated = np.array([True, True, False])
        data[:, :, 2, :] = 0
        check_overflow.check_illuminated(data, illuminated)
        data[:, :, 1, -1] = 0
        with self.assertRaisesRegex(kit.CheckFailed, "missing response"):
            check_overflow.check_illuminated(data, illuminated)

    def test_lifetimes(self):
        noise = np.tile([0.001, 0, -0.001, 0], 4)

        def check(levels):
            check_beams.continuity(
                "tone", np.repeat(levels, 4) + noise, [4, 8, 12], "tone"
            )

        check([1, 1, 1, 1])
        for levels in ([1, 0.5, 0.01, 0.01], [1, 1, 1j, 1], [1, 1.003, 1.006, 1.009]):
            with self.assertRaisesRegex(kit.CheckFailed, "step or drift"):
                check(levels)

    def test_updates(self):
        positions = np.array([[0, 60, 2], [0, 30, 2], [0, 60, 2]])
        seqs = np.array([10, 30, 50])
        states = check_beams.pointing_states(positions, seqs, 10, 20)
        for k, state in enumerate(states):
            check_beams.check_response(np.array([0, 1, state]), state, seqs[k])
        with self.assertRaisesRegex(kit.CheckFailed, "wrong pointing"):
            check_beams.check_response(np.array([0, 1, 0]), states[1], 30)
        positions[1, 1] = 60
        with self.assertRaisesRegex(kit.CheckFailed, "expected"):
            check_beams.pointing_states(positions, seqs, 10, 20)

    def test_products(self):
        vis = np.ones(3, complex)
        weight = np.ones(3)
        check_packetloss.check_n2_values(vis, weight)
        for bad in (np.nan, np.inf):
            for v, w in [
                (np.full(3, bad, complex), weight),
                (np.full(3, complex(1, bad)), weight),
                (vis, weight * bad),
                (vis[:0], weight[:0]),
            ]:
                with self.assertRaisesRegex(kit.CheckFailed, "empty or nonfinite"):
                    check_packetloss.check_n2_values(v, w)

    def test_injection(self):
        config = dict(num_times=8, num_frequencies=2, num_dishes=8, num_polarizations=2)
        for mode in ("full", "half"):
            var = dict(
                first_fpga_seq_num=0,
                bf_seed=3,
                bf_random_count=[2, 2],
                bf_change_frames=1,
                bf_manual_bad_feeds=list(range(0, 16, 2)) if mode == "half" else [],
                write_frames={"voltage": 2},
            )
            sched = check_badfeeds.Schedule(var, config)
            clean = np.zeros((8, 16), np.uint8)
            for seq in (0, 8):
                good = sched.good(seq)
                sample = clean.copy()
                for t in range(8):
                    for i in np.flatnonzero(~good):
                        sample[t, i] = (
                            check_badfeeds.splitmix64((seq + t) * 32 + int(i)) >> 56
                        )
                check_badfeeds.check_injection(sample, clean, sched, seq)
                with self.assertRaisesRegex(kit.CheckFailed, "poison"):
                    check_badfeeds.check_injection(clean, clean, sched, seq)
                for bad, error in [(good, "good input"), (~good, "poison")]:
                    changed = sample.copy()
                    changed[0, np.flatnonzero(bad)[-1]] ^= 1
                    with self.assertRaisesRegex(kit.CheckFailed, error):
                        check_badfeeds.check_injection(changed, clean, sched, seq)

    def test_memory(self):
        for count, expected in [(7, ["memory"]), (8, [])]:
            samples = [[30 * i, 1024, None] for i in range(count)]
            (self.path / "memory.json").write_text(json.dumps(samples))
            failures = []
            check_longrun.check_memory(self.path, [], failures, True)
            self.assertEqual(failures, expected)

    def test_deadline(self):
        args = SimpleNamespace(
            tel="chime",
            kotekan=shutil.which("true"),
            cwd=self.path,
            port=1,
            timeout=0.4,
        )

        def launch(posts):
            return run.run_kotekan(args, {}, str(self.path / "test.log"), posts)[0]

        updates = [(0, "/test", {})]
        with patch.object(run, "render_yaml", return_value="{}"), patch(
            "urllib.request.urlopen"
        ) as url:
            self.assertEqual(launch([]), 0)
            url.assert_not_called()
            url.return_value.__enter__.return_value.read.return_value = (
                b'{"running":true,"starting":true}'
            )
            self.assertIn("exited", launch(updates))
            script = self.path / "wait"
            script.write_text("#!/bin/sh\nexec sleep 30\n")
            script.chmod(0o700)
            args.kotekan = script
            self.assertEqual(launch(updates), "timeout")
            self.assertTrue(
                all(call.args[0].endswith("/status") for call in url.call_args_list)
            )

    def recheck(self, code, message):
        def hashes():
            return {
                p: hashlib.sha256(p.read_bytes()).digest()
                for p in self.path.rglob("*")
                if p.is_file()
            }

        argv = [
            "run.py",
            "--tel",
            "pathfinder",
            "--test",
            "phases",
            "--variant",
            "n2",
            "--out",
            str(self.path),
            "--check-only",
        ]
        before = hashes()
        with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()) as out:
            self.assertEqual(run.main(), code)
        self.assertIn(message, out.getvalue())
        self.assertEqual(hashes(), before)

    def test_statistical_checks(self):
        # A single NaN must not hide the worst residual of a whole array.
        ok = np.ones(2, bool)
        samples = np.ones(2)
        for value in (np.nan, np.inf, -np.inf):
            data = np.array([value, 100.0])
            with self.assertRaises(kit.CheckFailed):
                check_upchan.pass_rule([("gain", data, samples, samples, ok, [])])
            with self.assertRaises(kit.CheckFailed):
                check_inputs.verdict([("gain", value, 1, 1)], [])
        for error in (0.0, np.inf, -1.0, np.nan):
            with self.assertRaises(kit.CheckFailed):
                check_upchan.pass_rule([check_upchan.scalar("gain", 2, error)])
        with self.assertRaises(kit.CheckFailed):
            check_upchan.pass_rule([])
        check_upchan.pass_rule([check_upchan.scalar("gain", 1, 0)])
        with self.assertRaises(kit.CheckFailed):
            check_upchan.pass_rule([check_upchan.scalar("gain", 1 + 5j, 1)])

    def test_grouped_channels(self):
        for tel, sign in (("chime", -1), ("chord", 1), ("pathfinder", 1)):
            config = run.render_config(tel, {})
            channels = check_upchan.adjacent_channels(config)
            self.assertEqual(
                len(channels), len(kit.value(config, "frequency_channels"))
            )
            self.assertTrue(np.all(np.diff(channels) > 0))
            slots = kit.fine_channels(config)
            freqs = kit.frb2_frequencies(config)
            for i, (chan, u, j) in enumerate(slots):
                if j:
                    self.assertEqual(np.sign(freqs[i] - freqs[i - 1]), sign)
            factors = {u: kit.input_factor(config, u) for u in set(t[1] for t in slots)}
            if sign == -1:
                self.assertEqual(factors, {16: 128})
                self.assertEqual(len(check_upchan.chains(config)), 1)
            else:
                self.assertEqual(
                    factors, {1: 1, 2: 16, 4: 32, 8: 64, 16: 64, 32: 64, 64: 64}
                )

    def test_rest_rotation(self):
        switch = check_fringestop.SWITCH_BIN
        den = np.full(2 * switch, 100.0)
        num = den.copy()
        num[:switch] = 0
        check_fringestop.check_switch(num, den)
        num[switch] = 0
        with self.assertRaisesRegex(kit.CheckFailed, f"bin {switch} deviates"):
            check_fringestop.check_switch(num, den)
        # The missing rotation is only significant across several noisy bins.
        with self.assertRaisesRegex(kit.CheckFailed, "after deviates"):
            check_fringestop.check_switch(np.zeros_like(num), np.full_like(den, 4))
        with self.assertRaises(kit.CheckFailed):
            check_fringestop.check_switch(num, np.zeros_like(den))

    def test_coherent_tones(self):
        # Direct convolution of four simultaneous tones in one coarse channel.
        fields = np.array([1j, -2, 0.5j, 1 + 1j])
        for I in (4, 8):
            gains = np.linspace(1, 2, I, dtype=np.float16)
            config = dict(
                frequency_channels=[10],
                upchan_channel_ranges={I: [10, 11]},
                frb_output_schedule=dict(
                    upchan_factors=[4], upchan_channel_ranges={4: [10, 11]}
                ),
                max_upchannelization_factor=I,
                upchan_output_alignment=16,
            )
            config[f"run_set_upchan_U{I}_gain"] = dict(upchan_gain=gains)
            start = 16 - 3 * I // 2
            t = np.arange(4 * I)
            waves = np.exp(2j * np.pi * np.outer(t + start, [-3, -1, 1, 3]) / 8)
            expected = []
            for u in range(4):
                signal = reference = 0
                for i in range(u * I // 4, (u + 1) * I // 4):
                    phase = np.exp(-2j * np.pi * (i - (I - 1) / 2) * t / I)
                    taps = kit.upchan_window(4, I) * phase * gains[i]
                    signal += abs(taps @ (waves @ fields)) ** 2
                    reference += abs(taps @ waves[:, u]) ** 2
                expected.append(signal / reference)
            actual = check_beamshape.tone_power(config, None, range(4), fields)
            np.testing.assert_allclose(actual, expected, atol=1e-12)

    def test_frb1_frequency_sum(self):
        config = dict(
            frequency_channels=[10],
            upchan_channel_ranges={4: [10, 11]},
            frb_output_schedule=dict(upchan_channel_ranges={2: [10, 11]}),
            max_upchannelization_factor=4,
            frb1_input_scale=1,
            frb_downsampling_factor=8,
        )
        attrs = dict(
            dim_names=[],
            type="float16",
            fpga_seq_num=6,
            coarse_freq=[10, 10],
            freq_upchan_factor=[2, 2],
            freq_upchan_index=[0, 1],
        )
        # Two time samples of two adjacent input bins per output.
        power = np.arange(1, 17, dtype=float).reshape(4, 1, 4)
        total = np.array([[3.5, 5.5], [11.5, 13.5]])
        beams = np.broadcast_to(total[:, :, None, None] / 4, (2, 2, 2, 2))

        def check(data):
            out = kit.Output("frb1_beams", data, attrs, [attrs])
            points = []
            with patch.object(check_loading, "read_output", return_value=out):
                check_loading.check_frb1(
                    self.path,
                    {"first_fpga_seq_num": 0},
                    config,
                    None,
                    {4: (power, np.array([0]))},
                    [],
                    points,
                    {},
                )
            check_upchan.pass_rule(points)

        check(beams)
        with self.assertRaises(kit.CheckFailed):
            check(beams[:, ::-1])

    def test_bb_rounding(self):
        # With one real unit weight, scale 1/2 rounds each odd sum towards +infinity.
        model = SimpleNamespace(r_same=0.0, sigma=2.0)
        p = kit.rounding_probabilities(model.sigma)
        for scale in (2**23, 4 * 2**24):
            for limit in (7, 127):
                moments, _, _ = check_loading.bb_equal_phase(
                    model, 1, scale, 1, limit, nodes=3
                )
                j = np.clip(
                    np.floor(np.arange(-7, 8) * scale / 2**24 + 0.5), -limit, limit
                )
                np.testing.assert_allclose(
                    moments, [p @ j, p @ (j**2), p @ (np.abs(j) == limit)], atol=1e-5
                )

    def test_saved_variants(self):
        config = {"upchan_hfb": {"upchan_factors": [128]}}
        (self.path / "chime_beamshape_shape_hfb.yaml").write_text(
            yaml.safe_dump(config)
        )
        args = [
            "run.py",
            "--tel",
            "chime",
            "--test",
            "beamshape",
            "--out",
            str(self.path),
            "--check-only",
        ]
        with patch.object(sys, "argv", args), patch.object(
            run, "render_config", side_effect=AssertionError
        ), patch.object(run, "run_variant", return_value=True) as variant:
            self.assertEqual(run.main(), 0)
            self.assertEqual(
                [call.args[-1] for call in variant.call_args_list],
                ["noise", "zenith", "far", "shape", "shape_hfb"],
            )

    def test_mirror(self):
        # Steering the wrong way swaps the two off-axis beams.
        config = dict(
            num_dishes=2,
            num_times=4,
            num_samples_per_frame=4,
            adc_frequency=4,
            frequency_channels=[1],
            bb_gain=4,
            telescope=dict(
                dish_separation_x_m=kit.C0 / 2,
                dish_separation_y_m=1,
                dish_inputs=[
                    dict(
                        type="ArrayDish",
                        dish_idx=i,
                        grid_x_idx=i,
                        grid_y_idx=0,
                        feed_pos_disp_m=[0] * 3,
                    )
                    for i in (0, 1)
                ],
            ),
        )
        positions = [(0.5, 0), (-0.5, 0)]
        phases = np.array([[1, 1j]])
        data = np.zeros((1, 2, 1, 2, 4, 2), np.int8)
        data[:, 0, ..., 0] = 4
        kit.bb_peak_line(data, positions, config, phases, 0, 1)
        with self.assertRaisesRegex(kit.CheckFailed, "peak in beam"):
            kit.bb_peak_line(data[:, ::-1], positions, config, phases, 0, 1)


if __name__ == "__main__":
    unittest.main()
