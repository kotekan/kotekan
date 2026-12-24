#!/usr/bin/env python3
"""nav_symbol_anchor: a stream's satellite-time index and sign from a decoded message.

Synthetic streams: random symbols with a message placed at a known stream index, the whole
stream times a sign. The anchor must find that index's satellite time and the sign, and must
refuse a mark that does not line up with what the stream holds.
"""

import datetime
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import galileo_fnav
import galileo_inav
import gnss_ephemeris as ge
import nav_symbol_anchor as na

WK = 2446  # GPS week
T0 = 1795540000.0  # a stream's start, UTC


def utc_of_gpst(t):
    return (ge.GPS_EPOCH + datetime.timedelta(seconds=t - ge.GPS_UTC_LEAP)).timestamp()


class TestIndex(unittest.TestCase):
    def test_gps_l2c(self):
        # A CNAV TOW counts to the next message: a 12 s L2C message with TOW n starts at 6n - 12.
        n = 40000
        mark = {
            "signal": "GPS_L2C_CNAV",
            "tow": n,
            "t_host": utc_of_gpst(WK * 604800 + 6 * n - 12 + 0.07),
        }
        self.assertEqual(
            na.sv_index(mark, "G", 0.02), round((WK * 604800 + 6 * n - 12) / 0.02)
        )

    def test_beidou_is_bdt(self):
        # B-CNAV2 SOW 3n is BDT: 14 s behind GPST, so 2800 B2a symbols lower than the GPST count.
        n = 100000
        t_gpst = WK * 604800 + 3 * n + 14.0
        mark = {
            "signal": "BDS_B2A_BCNAV2",
            "tow": n,
            "t_host": utc_of_gpst(t_gpst + 0.07),
        }
        self.assertEqual(na.sv_index(mark, "C", 0.005), round(t_gpst / 0.005) - 2800)


class TestSign(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def stream(self, n, k, held, sign):
        s = self.rng.choice([-1, 1], n).astype(np.int8)
        s[k : k + len(held)] = held
        return (s * sign).astype(np.int8)

    def test_fnav_sync(self):
        sync = 1 - 2 * np.array(galileo_fnav.SYNC)
        buf = self.stream(1500, 700, sync, -1)
        mark = {"t_host": T0 + (1000 + 700) * 0.02}
        self.assertEqual(
            na.mark_sign(mark, "GAL_E5AI_FNAV", buf, 1000, T0, 0.02), (1700, -1, 0)
        )
        mark["t_host"] += 0.02  # one symbol late: no sync there
        self.assertIsNone(na.mark_sign(mark, "GAL_E5AI_FNAV", buf, 1000, T0, 0.02))

    def test_cnav_reencoded(self):
        # Two messages encoded continuously, on air (G2 not inverted); the mark is the second's.
        prev = self.rng.integers(0, 2, 300)
        msg = self.rng.integers(0, 2, 300)
        sym = galileo_inav.conv_encode(np.concatenate([prev, msg]), flush=False).astype(
            int
        )
        sym[1::2] ^= 1
        sym = 1 - 2 * sym
        buf = np.concatenate([self.rng.choice([-1, 1], 200), sym]).astype(np.int8)
        k = 1000 + 200 + 600
        bits = "%075x" % int("".join(str(b) for b in msg), 2)
        mark = {"t_host": T0 + k * 0.02, "bits": bits}
        self.assertEqual(
            na.mark_sign(mark, "GPS_L2C_CNAV", buf, 1000, T0, 0.02), (k, 1, 0)
        )
        self.assertEqual(
            na.mark_sign(mark, "GPS_L2C_CNAV", -buf, 1000, T0, 0.02), (k, -1, 0)
        )
        mark["t_host"] -= 2 * 0.02  # a bit early
        self.assertIsNone(na.mark_sign(mark, "GPS_L2C_CNAV", buf, 1000, T0, 0.02))

    def test_bcnav3_preamble_within_slack(self):
        # B-CNAV3's marks are on the combiner's grid: the frame start is found up to 3 symbols off.
        pat = 1 - 2 * na.beidou_bcnav3.preamble_for(25).astype(int)
        buf = self.stream(3000, 1200, pat, -1)
        mark = {"prn": 25, "t_host": T0 + (1000 + 1202) * 0.001}  # 2 symbols late
        self.assertEqual(
            na.mark_sign(mark, "BDS_B2B_BCNAV3", buf, 1000, T0, 0.001), (2200, -1, 0)
        )
        mark["t_host"] += 0.002  # 4 symbols late: beyond the slack
        self.assertIsNone(na.mark_sign(mark, "BDS_B2B_BCNAV3", buf, 1000, T0, 0.001))

    def test_d1_subframe(self):
        # A B3I D1 mark: its SOW is the BDT second its subframe starts, 50 symbols a second;
        # the 11-bit preamble gives the sign, a mark 2 subframes old is carried 600 symbols on.
        sow = 187200
        t_gpst = WK * 604800 + sow + 14.0
        mark = {"signal": "BDS_B3I_D1", "prn": 21, "tow": sow, "t_host": utc_of_gpst(t_gpst + 0.07)}
        self.assertEqual(na.sv_index(mark, "C", 0.02), round(t_gpst / 0.02) - 700)
        pat = 1 - 2 * np.array(na.bds_d1_predictor.PREAMBLE)
        buf = self.stream(1500, 100, pat, -1)  # subframes start at stream 5100, 5400, ...
        for k in range(400, 1500 - 11, 300):
            buf[k : k + len(pat)] = -pat
        m = {"prn": 21, "t_host": T0 + (5100 - 600 + 1) * 0.02}  # one symbol late, 2 subframes early
        self.assertEqual(na.mark_sign(m, "BDS_B3I_D1", buf, 5000, T0, 0.02), (5100, -1, 600))

    def test_glonass_l2of_time_mark(self):
        # GLONASS L2OF at 10 ms: 2 s strings of 85 data bits (two equal symbols each) then the
        # 30-chip time mark times the tracker code's meander. A string start is an even GPST
        # second; the time mark after its data gives the sign, a mark a string early carried on.
        sow = 411652
        t_gpst = WK * 604800 + sow
        mark = {"signal": "GLO_L2OF", "prn": 24, "tow": sow, "t_host": utc_of_gpst(t_gpst + 0.07)}
        self.assertEqual(na.sv_index(mark, "R", 0.01), round(t_gpst / 0.01))
        tm = 1 - 2 * np.array([int(c) for c in "111110001101110101000010010110"])
        held = tm * np.array([1, -1] * 15)
        buf = np.repeat(self.rng.choice([-1, 1], 750), 2).astype(np.int8)  # 15 s of data bits
        for k in range(150 + 170, 1500 - 30, 200):  # strings start at stream 5150, 5350, ...
            buf[k : k + 30] = held
        buf = -buf
        m = {"prn": 24, "t_host": T0 + (4950 + 1) * 0.01}  # one symbol late, before the window
        self.assertEqual(na.mark_sign(m, "GLO_L2OF", buf, 5000, T0, 0.01), (5150, -1, 200))
        m["t_host"] = T0 + 5350 * 0.01
        self.assertEqual(na.mark_sign(m, "GLO_L2OF", buf, 5000, T0, 0.01), (5350, -1, 0))
        m["t_host"] += 0.02  # two symbols late: beyond the slack
        self.assertIsNone(na.mark_sign(m, "GLO_L2OF", buf, 5000, T0, 0.01))

    def test_old_mark_carried_by_whole_frames(self):
        # A B-CNAV3 mark 5 frames before the window: its frame start carried 5000 symbols into
        # it, the satellite-time index with it.
        pat = 1 - 2 * na.beidou_bcnav3.preamble_for(23).astype(int)
        buf = self.stream(1500, 300, pat, 1)  # frame starts at stream 10300 and 11300
        buf[1300 : 1300 + len(pat)] = pat
        mark = {
            "prn": 23,
            "t_host": T0 + 5301 * 0.001,
        }  # one symbol off, 5 frames early
        self.assertEqual(
            na.mark_sign(mark, "BDS_B2B_BCNAV3", buf, 10000, T0, 0.001),
            (10300, 1, 5000),
        )

    def test_anchor_of_a_status_row(self):
        pre = 1 - 2 * np.array(na.beidou_bcnav2.PREAMBLE)
        buf = self.stream(1500, 900, pre, -1)
        n_sym = 5000
        k = n_sym - 1500 + 900
        n = 100000
        t_sym_start = WK * 604800 + 3 * n + 14.0
        mark = {
            "signal": "BDS_B2A_BCNAV2",
            "prn": 25,
            "tow": n,
            "t_host": T0 + k * 0.005,
        }
        # the stream's receive grid puts symbol k at the mark's time; the satellite time is 3n
        row = {
            "prn": 25,
            "n_sym": n_sym,
            "t0": T0,
            "stream_id": int(T0 * 1000),
            "nav_obs": {
                "br": 5,
                "rec_dt": 0.001,
                "bits": [[i, int(s)] for i, s in enumerate(buf)],
            },
        }
        old = na.sv_index
        na.sv_index = lambda m, s, t: round((t_sym_start - 14.0) / 0.005)
        try:
            got = na.anchor_of(row, [mark], "BDS_B2A_BCNAV2", "C", 0.005)
        finally:
            na.sv_index = old
        self.assertEqual(got, (k, round((t_sym_start - 14.0) / 0.005), -1))

    def test_marks_on_a_drifted_stream(self):
        # An exact-edge B2b-I stream hours long: its newest symbol is 10 symbols before the grid
        # from t0. Placed from t0 the mark's window misses the frame start and catches the
        # preamble's inverted alias 8 symbols before it; placed from t_last it finds the start.
        pat = 1 - 2 * na.beidou_bcnav3.preamble_for(27).astype(int)
        buf = self.stream(3000, 1200, pat, 1)
        buf[1192:1200] = -pat[:8]
        n_sym = 2880400
        k = n_sym - 3000 + 1200
        t_last = T0 + (n_sym - 1 - 10) * 0.001
        mark = {"signal": "BDS_B2B_BCNAV3", "prn": 27, "t_host": t_last - (n_sym - 1 - k) * 0.001}
        row = {
            "prn": 27,
            "n_sym": n_sym,
            "t0": T0,
            "stream_id": int(T0 * 1000),
            "nav_obs": {"br": 1, "rec_dt": 0.001, "bits": [[i, int(s)] for i, s in enumerate(buf)]},
        }
        old = na.sv_index
        na.sv_index = lambda m, s, t: 1481492125000
        try:
            self.assertEqual(
                na.anchor_of(row, [mark], "BDS_B2B_BCNAV3", "C", 0.001), (k - 8, 1481492125000, -1)
            )
            row["t_last"] = t_last
            self.assertEqual(
                na.anchor_of(row, [mark], "BDS_B2B_BCNAV3", "C", 0.001), (k, 1481492125000, 1)
            )
        finally:
            na.sv_index = old


class TestConfirmsBirth(unittest.TestCase):
    """confirms_birth: a new stream's anchor stands once a mark of another message agrees."""

    KEY = (8, 4, 1797450530368)
    OLD = (1171, 148148576000, 1, False)  # index - symbol = 148148574829

    def test_another_string_agreeing_confirms(self):
        young = {self.KEY: 148148576000}
        self.assertFalse(na.confirms_birth(young, self.KEY, (1171, 148148576000, 1), self.OLD))
        self.assertTrue(na.confirms_birth(young, self.KEY, (1371, 148148576200, 1), self.OLD))
        self.assertEqual(young, {})
        # once confirmed, later marks are ordinary
        self.assertFalse(na.confirms_birth(young, self.KEY, (1571, 148148576400, 1), self.OLD))

    def test_disagreeing_marks_do_not_confirm(self):
        young = {self.KEY: 148148576000}
        self.assertFalse(na.confirms_birth(young, self.KEY, (1371, 148148576200, -1), self.OLD))
        self.assertFalse(na.confirms_birth(young, self.KEY, (1372, 148148576200, 1), self.OLD))
        self.assertFalse(na.confirms_birth(young, self.KEY, (1371, 148148576200, 1), None))
        self.assertIn(self.KEY, young)


class TestFlipHold(unittest.TestCase):
    """flip_hold: a re-anchored satellite stays held until its marks agree for need symbols with
    no gap over gap symbols (GLONASS strings: a mark every 200 symbols)."""

    SP = (8, 5)
    SV = 148151110600
    GAP, NEED = 600, 3000

    def hold(self, holds, sv, event):
        return na.flip_hold(holds, self.SP, sv, event, self.GAP, self.NEED)

    def test_agreeing_marks_release(self):
        holds = {}
        self.assertFalse(self.hold(holds, self.SV, "agree"))  # never held
        self.assertFalse(self.hold(holds, self.SV, "move"))
        for n in range(1, 15):
            self.assertFalse(self.hold(holds, self.SV + 200 * n, "agree"))
        self.assertFalse(self.hold(holds, self.SV + 2800, "agree"))  # the same mark again
        self.assertTrue(self.hold(holds, self.SV + 3000, "agree"))
        self.assertEqual(holds, {})

    def test_gap_birth_and_move_start_again(self):
        holds = {}
        self.hold(holds, self.SV, "move")
        self.hold(holds, self.SV + 2000, "agree")  # 20 s without a mark
        self.assertEqual(holds[self.SP], [self.SV + 2000, self.SV + 2000])
        self.hold(holds, self.SV + 2600, "agree")  # 6 s: no gap
        self.hold(holds, self.SV + 2800, "birth")  # a re-acquired stream
        self.assertEqual(holds[self.SP], [self.SV + 2800, self.SV + 2800])
        self.hold(holds, self.SV + 4000, "agree")
        self.hold(holds, self.SV + 4200, "move")
        for sv in range(4800, 7200, 600):  # 6 s apart: no gap
            self.assertFalse(self.hold(holds, self.SV + sv, "agree"))
        self.assertEqual(holds[self.SP], [self.SV + 4200, self.SV + 6600])
        self.assertTrue(self.hold(holds, self.SV + 7200, "agree"))

    def test_birth_unheld_starts_nothing(self):
        holds = {}
        self.assertFalse(self.hold(holds, self.SV, "birth"))
        self.assertEqual(holds, {})


class TestGlonassMarks(unittest.TestCase):
    """nav_decode.timemarks: every dated GLONASS string is a mark, each ending in the time mark."""

    def test_every_string(self):
        import types

        import nav_decode

        f0 = 1797450000.0  # a frame start on the host clock, 2 s grid
        st = types.SimpleNamespace(
            utc_off=0.0,
            strings={f0 + 2.0 * (m - 1): (m, None, 0.0) for m in range(1, 16)},
            edges={f0 + 2.0 * (m - 1): f0 + 2.0 * (m - 1) + 0.07 for m in range(1, 16)},
        )
        src = {"signal": "GLO_L2OF", "dec": types.SimpleNamespace(_p={4: st})}
        marks = nav_decode.timemarks([src])
        self.assertEqual(sorted(m["type"] for m in marks), list(range(1, 16)))
        tows = sorted(m["tow"] for m in marks)
        self.assertEqual([b - a for a, b in zip(tows, tows[1:])], [2] * 14)
        st.utc_off = None  # not dated yet: none
        self.assertEqual(nav_decode.timemarks([src]), [])


class TestHeldMove(unittest.TestCase):
    """held_move: a mark that moves a stream's index waits for a mark of another frame."""

    KEY = (2, 40, 1797450346818)
    OLD = (100, 5100, -1, True)  # index - symbol = 5000

    def test_agreeing_and_first_marks_pass(self):
        pending = {}
        self.assertFalse(na.held_move(pending, self.KEY, (1100, 6100, 1), self.OLD))
        self.assertFalse(na.held_move(pending, self.KEY, (1100, 6113, 1), None))
        self.assertEqual(pending, {})

    def test_move_needs_another_frame(self):
        pending = {}
        self.assertTrue(na.held_move(pending, self.KEY, (1087, 6100, 1), self.OLD))
        self.assertTrue(na.held_move(pending, self.KEY, (1087, 6100, 1), self.OLD))  # same frame
        self.assertTrue(na.held_move(pending, self.KEY, (2090, 7100, 1), self.OLD))  # another move
        self.assertEqual(pending[self.KEY], (5010, 7100))
        self.assertFalse(na.held_move(pending, self.KEY, (3090, 8100, 1), self.OLD))  # agrees
        self.assertEqual(pending, {})

    def test_mark_at_the_anchor_drops_a_move(self):
        pending = {}
        self.assertTrue(na.held_move(pending, self.KEY, (1087, 6100, 1), self.OLD))
        self.assertFalse(na.held_move(pending, self.KEY, (2100, 7100, -1), self.OLD))
        self.assertTrue(na.held_move(pending, self.KEY, (3087, 8100, 1), self.OLD))


class TestLabel(unittest.TestCase):
    """label_offset on marks whose error gnss_skytime.measure would give is their "err" field."""

    NOW = T0 + 3600.0

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.measure = na.gnss_skytime.measure
        na.gnss_skytime.measure = lambda marks, orbits, site: [
            (m["signal"], m["prn"], m["err"]) for m in marks
        ]

    def tearDown(self):
        na.gnss_skytime.measure = self.measure
        shutil.rmtree(self.dir)

    def label(self, sats, t_run=0.0, extra=()):
        """label_offset over 10 marks a satellite, each sats[i] with up to 1 ms of spread."""
        marks = list(extra)
        for i, err in enumerate(sats):
            for j in range(10):
                t = self.NOW - 30.0 * (j + 1)
                marks.append(
                    {"signal": "S", "prn": i, "t_host": t, "err": err + 1e-4 * j}
                )
        with open(os.path.join(self.dir, "timemarks_x.json"), "w") as fh:
            json.dump({"marks": marks}, fh)
        return na.label_offset(self.dir, None, None, self.NOW, t_run)

    def test_median_over_satellites(self):
        # One satellite a whole 20 ms symbol off does not move it.
        label, n, agree = self.label([5e-3, 5.5e-3, 6e-3, 4.5e-3, 5.2e-3, 25e-3])
        self.assertAlmostEqual(label, 5.35e-3 + 4.5e-4, places=6)
        self.assertEqual((n, agree), (6, 5))

    def test_too_few_satellites(self):
        self.assertIsNone(self.label([5e-3] * 5)[0])

    def test_satellites_disagree(self):
        self.assertIsNone(self.label([5e-3] * 4 + [10e-3] * 4)[0])

    def test_marks_of_an_earlier_run_left_out(self):
        # Marks before the run's start carry its labels, here 7 ms off, for minutes after.
        t_run = self.NOW - 400.0
        old = [
            {"signal": "S", "prn": i, "t_host": t_run - 5.0, "err": 12e-3}
            for i in range(20)
        ]
        label, n, _ = self.label([5e-3] * 6, t_run, old)
        self.assertAlmostEqual(label, 5e-3 + 4.5e-4, places=6)
        self.assertEqual(n, 6)


class TestLabelOfEdges(unittest.TestCase):
    """label_of_edges: the label from anchored streams' newest edges, which an old stream's range
    rate does not move (its marks' host times drift ~1e-6 of its age, 12-21)."""

    LABEL = 0.57e-3
    TAU = 0.07

    def setUp(self):
        self.lt, self.be = na.light_time, na.ge.best_eph
        na.light_time = lambda e, t_rx, rx, sysc: (self.TAU, 0.0)
        na.ge.best_eph = lambda recs, t: {} if recs else None

    def tearDown(self):
        na.light_time, na.ge.best_eph = self.lt, self.be

    def edge(self, sysc, t_sym, k, sv, n_sym, err=0.0):
        """A status row's edge whose newest symbol's host label is late by LABEL + err."""
        t_tx = (sv + n_sym - 1 - k) * t_sym - (ge.BDT_GPST if sysc == "C" else 0.0)
        return (sysc, t_sym, n_sym, utc_of_gpst(t_tx + self.TAU + self.LABEL + err))

    def streams(self, errs, sysc="G", resolved=True):
        edges, anchors, recs = {}, {}, {}
        for i, err in enumerate(errs):
            key = (3, i + 1, 100 + i)
            sv = 148112730600 + 1000 * i
            edges[key] = self.edge(sysc, 0.01, 50, sv, 360000 + i, err)
            anchors[key] = (50, sv, 1, resolved)
            recs[(sysc, i + 1)] = [{}]
        return edges, anchors, recs

    def test_every_system_on_its_own_scale(self):
        for sysc in "GECR":
            label, n, agree = na.label_of_edges(*self.streams([0.0] * 6, sysc), None)
            self.assertAlmostEqual(label, self.LABEL, places=6, msg=sysc)
            self.assertEqual((n, agree), (6, 6))

    def test_unresolved_or_unanchored_left_out(self):
        edges, anchors, recs = self.streams([0.0] * 6, resolved=False)
        self.assertEqual(na.label_of_edges(edges, anchors, recs, None)[1], 0)
        edges, anchors, recs = self.streams([0.0] * 6)
        self.assertEqual(na.label_of_edges(edges, {}, recs, None)[1], 0)

    def test_no_orbit_left_out(self):
        edges, anchors, recs = self.streams([0.0] * 7)
        del recs[("G", 7)]
        self.assertEqual(na.label_of_edges(edges, anchors, recs, None)[1], 6)

    def test_satellites_disagree(self):
        self.assertIsNone(na.label_of_edges(*self.streams([0.0] * 4 + [10e-3] * 4), None)[0])


class TestDecode(unittest.TestCase):
    """GuoWang: a stream's anchor from its own decoded 3 s periods."""

    def row(self, label_s=0.0):
        gn = na.guowang1202_nav
        rng = np.random.default_rng(5)
        self.sow = 522309  # BDT second of week, a period start
        # BDT week 1092; GPST = BDT + 14 s, BDT's epoch GPS week 1356
        self.t_gpst = (1356 + 1092) * 604800 + self.sow + 14
        stream = list(rng.choice([-1, 1], 137))
        for n in range(2):
            sow = self.sow + 3 * n
            page = (sow // 3) % 4 + 1
            head = [int(b) for b in format(page, "03b") + format(sow, "020b")]
            head += list(rng.integers(0, 2, gn.PAYLOAD_BITS))
            bits = head + [int(b) for b in format(gn.crc24q(head), "024b")]
            stream += list(gn._preamble_symbols().astype(int))
            stream += list(gn.conv_encode(bits))
        stream = [-s for s in stream]  # the stream's sign: -1
        # the first period's start arrives 5 ms (light time) after it left, labelled label_s late
        t_first = utc_of_gpst(self.t_gpst + 0.005) + label_s
        t0 = t_first - 137 * 0.004
        return {
            "prn": 203,
            "stream_id": int(t0 * 1000),
            "t0": t0,
            "n_sym": len(stream),
            "nav_obs": {
                "utc_ref": t0,
                "rec_dt": 0.001,
                "br": 4,
                "bits": [[i, int(s)] for i, s in enumerate(stream)],
            },
        }

    def test_newest_period(self):
        # The newest period: symbol 137 + 750, its second of week sow + 3.
        k, sv, sign = na.decode_anchor(self.row(), 0.004)
        self.assertEqual((k, sign), (137 + 750, -1))
        self.assertEqual(sv, round((self.t_gpst + 3) / 0.004))

    def test_label_off_by_seconds_refused(self):
        # A host label 10 s off puts the second of week far from the receive time.
        self.assertIsNone(na.decode_anchor(self.row(label_s=10.0), 0.004))


class TestSbas(unittest.TestCase):
    """SBAS L5: a stream's anchor from its DFMC messages on one lattice, on a whole GPS second."""

    def row(self, label_s=0.0, n_msg=4):
        import galileo_inav
        import sbas_l5_predictor as P

        rng = np.random.default_rng(7)
        self.t_gpst = 1481076343.0  # message 1's start at transmit, a whole GPS second
        bits = []
        for pre in ((0, 1, 0, 1), (0, 0, 1, 1), (0, 1, 1, 0), (1, 0, 0, 1))[:n_msg]:
            m = list(pre) + list(rng.integers(0, 2, P.CRC_AT - 4))
            bits += m + P._crc_bits(m)
        bits += list(rng.integers(0, 2, 40))
        tx = 1 - 2 * galileo_inav.conv_encode(bits, flush=False).astype(int)
        tx[1::2] = -tx[1::2]  # G2 as GPS CNAV sends it
        stream = list(rng.choice([-1, 1], 37)) + list(-tx)  # the stream's sign: -1
        # message 1 (symbol 37 + 500) leaves on the second t_gpst and arrives 0.128 s later
        t0 = utc_of_gpst(self.t_gpst + 0.128) + label_s - (37 + 500) * 0.002
        return {
            "prn": 133,
            "stream_id": 1,
            "t0": t0,
            "n_sym": len(stream),
            "nav_obs": {"rec_dt": 0.001, "br": 2, "bits": [[i, int(v)] for i, v in enumerate(stream)]},
        }

    def anchor(self, row):
        best_eph, light_time = na.ge.best_eph, na.light_time
        na.ge.best_eph = lambda recs, t: {}
        na.light_time = lambda e, t, rx, sysc: (0.128, 0.0)
        try:
            return na.sbas_anchor(row, 0.002, {}, (0.0, 0.0, 0.0), 0.0)
        finally:
            na.ge.best_eph, na.light_time = best_eph, light_time

    def test_newest_message_on_the_lattice(self):
        # Messages 0-2 decode (3's tail is too short): the newest, message 2, two seconds after 0.
        k, sv, sign, resid = self.anchor(self.row())
        self.assertEqual((k, sv, sign), (37 + 1000, round((self.t_gpst + 1) / 0.002), -1))
        self.assertAlmostEqual(resid, 0.0, places=6)

    def test_a_grid_offset_keeps_the_second(self):
        # A grid labelling the symbols 1.4 ms late moves the edge, not the second it is on.
        k, sv, sign, resid = self.anchor(self.row(label_s=1.4e-3))
        self.assertEqual(sv, round((self.t_gpst + 1) / 0.002))
        self.assertAlmostEqual(resid, 1.4e-3, places=6)

    def test_too_few_messages_refused(self):
        self.assertIsNone(self.anchor(self.row(n_msg=3)))


class TestGwLead(unittest.TestCase):
    """GuoWang: a stream's message time against its transmit time by the table record."""

    T = 0.004
    RX = (6378137.0, 0.0, 0.0)
    TAU = 1.2e6 / ge.C_LIGHT  # the record's satellite, 1200 km overhead
    T_TX = 1482106934.0  # symbol K's transmit time, GPST, on the symbol grid
    K, N_SYM = 344, 1500

    def rec(self, t0=None, up_m=1.2e6, clk_s=-950e-6):
        t0 = self.T_TX - 300.0 if t0 is None else t0
        pos = [self.RX[0] + up_m, 0.0, 0.0]
        return {"name": "DIGUI-188", "catnum": 100357, "t0_gpst": t0, "t1_gpst": t0 + 600.0, "dt": 10.0,
                "pos": [pos] * 61, "clk_s": clk_s}

    def row(self, label_s=0.0, clk_s=-950e-6):
        # symbol K leaves at T_TX by the record's clock; the newest symbol is N_SYM - 1
        t_rx = self.T_TX + self.TAU - clk_s + (self.N_SYM - 1 - self.K) * self.T
        return {"t_last": utc_of_gpst(t_rx) + label_s, "n_sym": self.N_SYM}

    def lead(self, sv, recs, **kw):
        return na.gw_lead(self.row(**kw), self.K, sv, self.T, recs, self.RX)

    def test_on_system_time(self):
        lead, rec = self.lead(round(self.T_TX / self.T), [self.rec()], label_s=0.8e-3)
        self.assertAlmostEqual(lead, -0.8e-3, places=6)
        self.assertEqual(rec["catnum"], 100357)

    def test_message_ahead(self):
        # the period claims a time 124 symbols after it left
        lead, _ = self.lead(round(self.T_TX / self.T) + 124, [self.rec()], label_s=0.8e-3)
        self.assertAlmostEqual(lead, 0.496 - 0.8e-3, places=6)

    def test_clock_correction(self):
        rec = dict(self.rec(clk_s=0.0), corr={"clk_s": -950e-6})
        self.assertAlmostEqual(self.lead(round(self.T_TX / self.T), [rec])[0], 0.0, places=6)

    def test_past_the_record_end(self):
        sv = round(self.T_TX / self.T)
        near = self.rec(t0=self.T_TX - 600.0 - 30.0)  # ended 30 s before
        self.assertAlmostEqual(self.lead(sv, [near])[0], 0.0, places=6)
        far = self.rec(t0=self.T_TX - 600.0 - 90.0)
        lead, rec = self.lead(sv, [far])
        self.assertIsNone(rec)
        self.assertAlmostEqual(lead, -(self.TAU + 950e-6), places=6)  # against the receive time

    def test_smallest_lead_of_two(self):
        other = dict(self.rec(up_m=3.0e6), catnum=66000)  # 6 ms more light time
        lead, rec = self.lead(round(self.T_TX / self.T), [other, self.rec()])
        self.assertEqual(rec["catnum"], 100357)
        self.assertAlmostEqual(lead, 0.0, places=6)

    def test_symbols_ahead(self):
        rec = self.rec()
        self.assertEqual(na.gw_symbols_ahead(0.496 - 0.8e-3, rec, -0.8e-3, self.T), 124)
        self.assertEqual(na.gw_symbols_ahead(0.495 - 0.8e-3, rec, -0.8e-3, self.T), 124)  # edges 1 ms off
        self.assertEqual(na.gw_symbols_ahead(-0.6e-3, rec, -0.8e-3, self.T), 0)
        # a label 3 ms off moves nothing once the satellites on system time show it
        self.assertEqual(na.gw_symbols_ahead(-3.0e-3, rec, -3.1e-3, self.T), 0)

    def test_symbols_ahead_without_the_label(self):
        rec = self.rec()
        self.assertEqual(na.gw_symbols_ahead(-3.0e-3, rec, None, self.T), 0)
        self.assertEqual(na.gw_symbols_ahead(0.496, rec, None, self.T), 124)

    def test_symbols_ahead_without_a_record(self):
        self.assertEqual(na.gw_symbols_ahead(-8e-3, None, -0.8e-3, self.T), 0)
        self.assertIsNone(na.gw_symbols_ahead(-0.484, None, -0.8e-3, self.T))

    def test_table(self):
        d = tempfile.mkdtemp()
        try:
            path = os.path.join(d, "gw_ephem.json")
            sentinel = {"prn": 0, "pos": [[0.0, 0.0, 0.0]]}
            with open(path, "w") as fh:
                json.dump({"records": [sentinel], "records_corr": [dict(self.rec(), prn=188)]}, fh)
            self.assertEqual(list(na.load_gw_table(path)), [188])
        finally:
            shutil.rmtree(d)


class CarriedSv0Test(unittest.TestCase):
    """carried_sv0: a restarted GuoWang stream inherits the old stream's index only on its grid."""

    T = 0.004
    # the old stream: symbol 100 at index 5000; its newest symbol 900 started at t_last
    REF = (100, 5000, 900, 1000.0)

    def test_on_the_grid(self):
        # 25 symbols after the old stream's newest, 3 us off the grid (range-rate drift)
        self.assertEqual(na.carried_sv0(self.REF, 1000.0 + 25 * self.T + 3e-6, self.T), 5000 - 100 + 900 + 25)

    def test_half_a_symbol_off_is_not_carried(self):
        # a pairing change moves the grid one 2 ms period
        self.assertIsNone(na.carried_sv0(self.REF, 1000.0 + 25.5 * self.T, self.T))

    def test_just_inside_and_outside_the_tolerance(self):
        self.assertIsNotNone(na.carried_sv0(self.REF, 1000.0 + (25 + 0.09) * self.T, self.T))
        self.assertIsNone(na.carried_sv0(self.REF, 1000.0 + (25 + 0.11) * self.T, self.T))

    def test_too_old_or_not_after(self):
        self.assertIsNone(na.carried_sv0(self.REF, 1000.0 + na.CARRY_MAX_S + 1.0, self.T))
        self.assertIsNone(na.carried_sv0(self.REF, 1000.0 - 25 * self.T, self.T))
        self.assertIsNone(na.carried_sv0(self.REF, 1000.0, self.T))

    def test_sign_log_lines(self):
        d = tempfile.mkdtemp()
        try:
            path = os.path.join(d, "sub", "gw_stream_sign.jsonl")
            na.sign_log(path, "carried", (9, 1145, 1797180000123), 123456, None)
            na.sign_log(path, "resolved", (9, 1145, 1797180000123), 123456, -1)
            lines = [json.loads(x) for x in open(path)]
            self.assertEqual([x["event"] for x in lines], ["carried", "resolved"])
            self.assertEqual(lines[1]["true"], -1)
            self.assertEqual(lines[0]["stream_id_u32"], 1797180000123 % 2**32)
            self.assertEqual(lines[0]["provisional"], 1)
        finally:
            shutil.rmtree(d)


if __name__ == "__main__":
    unittest.main(verbosity=2)
