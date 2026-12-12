"""Readers: incremental tails, regexes on lines cut from the site's 2026-12-09 logs, dating."""
import json
import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import census_inputs as I  # noqa: E402

FIX = os.path.join(HERE, "fixtures")


def read_all(tail, path, max_bytes=1 << 30):
    return b"".join(tail.chunks(path, max_bytes))


class TailTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.p = os.path.join(self.d, "f.log")

    def test_split_reads_equal_one_read(self):
        lines = [b"line %d %s\n" % (i, b"x" * (i % 7)) for i in range(500)]
        whole = b"".join(lines)
        with open(self.p, "wb") as fh:
            fh.write(whole[:1234])
        tail = I.Tail()
        got = read_all(tail, self.p)
        for cut in (2345, 2346, 4000, len(whole)):
            with open(self.p, "wb") as fh:
                fh.write(whole[:cut])
            tail = I.Tail(tail.st)  # as a new run would, from the saved state
            got += read_all(tail, self.p)
        self.assertEqual(got, whole)
        self.assertTrue(tail.at_eof)

    def test_budget_and_partial_line(self):
        with open(self.p, "wb") as fh:
            fh.write(b"a\nbb\nccc\npartial")
        tail = I.Tail()
        self.assertEqual(read_all(tail, self.p, max_bytes=5), b"a\nbb\n")
        self.assertEqual(read_all(tail, self.p), b"ccc\n")
        self.assertEqual(tail.st["off"], 9)

    def test_truncation_and_new_inode(self):
        with open(self.p, "wb") as fh:
            fh.write(b"one\ntwo\n")
        tail = I.Tail()
        read_all(tail, self.p)
        with open(self.p, "wb") as fh:  # truncated in place: start again
            fh.write(b"x\n")
        self.assertEqual(read_all(tail, self.p), b"x\n")
        os.remove(self.p)
        with open(self.p, "wb") as fh:  # a new file of the same name
            fh.write(b"new1\nnew2\n")
        self.assertEqual(read_all(tail, self.p), b"new1\nnew2\n")

    def test_fresh_start_offset(self):
        with open(self.p, "wb") as fh:
            fh.write(b"0123456789\n" * 10)
        tail = I.Tail()
        self.assertEqual(len(read_all(tail, self.p, 1 << 20)), 110)
        tail = I.Tail()
        got = b"".join(tail.chunks(self.p, 1 << 20, I.newest(33)))
        self.assertEqual(len(got), 33)


class ObsTest(unittest.TestCase):
    def test_parse_fixture_rows(self):
        with open(os.path.join(FIX, "gw_1202_rows.jsonl"), "rb") as fh:
            data = fh.read()
        rows = I.parse_obs(data)
        self.assertEqual(len(rows["t"]), 1)  # the locked row only; not the probe, not the unlocked one
        ref = json.loads(data.split(b"\n")[0])
        for k in I.OBS_KEYS:
            self.assertAlmostEqual(float(rows[k][0]), float(ref[k]), places=3)

    def test_offset_for_time(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "gw_1202_20261209.jsonl")
        with open(p, "w") as fh:
            for i in range(20000):
                fh.write('{"t":%.3f,"prn":5,"pad":"%s"}\n' % (1000.0 + i, "y" * 20))
        size = os.path.getsize(p)
        off = I.offset_for_time(p, size, 15000.5)
        with open(p, "rb") as fh:
            fh.seek(off)
            first = I.first_t(fh.readline())
        self.assertLessEqual(first, 15000.5)
        self.assertGreater(first, 15000.5 - 3000)  # within one bisection block of rows

    def test_reader_follows_day_files(self):
        d = tempfile.mkdtemp()
        with open(os.path.join(FIX, "gw_1202_rows.jsonl"), "rb") as fh:
            locked = fh.readline()
        for day in ("20261208", "20261209"):
            with open(os.path.join(d, "gw_1202_%s.jsonl" % day), "wb") as fh:
                fh.write(locked * 3)
        r = I.ObsReader(d, start_t=I.parse_iso("2026-12-08T00:00:00"))
        rows, h = r.read(now=2e9, max_bytes=1 << 30)
        self.assertEqual(len(rows["t"]), 6)
        self.assertEqual(h, 2e9)
        rows, _ = r.read(now=2e9, max_bytes=1 << 30)
        self.assertEqual(len(rows["t"]), 0)


class BrokerTest(unittest.TestCase):
    def test_regex_on_fixture(self):
        with open(os.path.join(FIX, "broker_lines.log"), "rb") as fh:
            data = fh.read()
        m = list(I.NARROW_RE.finditer(data))
        self.assertEqual(len(m), 3)  # gw_1202's narrowed search, not gps_l5's
        self.assertEqual(m[0].group(1, 2, 3), (b"00", b"55", b"32.437"))
        glued = b"[broker bds_b3i 13:32:57.161] narrowed search: 16 hints +-500 Hz (bias solved) -> 0/0 detectors" + data.split(b"\n")[0] + b"\n"
        m = list(I.NARROW_RE.finditer(glued))
        self.assertEqual(len(m), 1)
        self.assertEqual(m[0].group(5, 6), (b"1", b"1"))

    def test_midnight_anchor(self):
        tods = np.array([86390.0, 86395.0, 5.0, 10.0])
        anchor = I.parse_iso("2026-12-10T00:00:15")
        t = I.date_tods(tods, anchor)
        self.assertEqual(I.iso(t[0]), "2026-12-09T23:59:50Z")
        self.assertEqual(I.iso(t[-1]), "2026-12-10T00:00:10Z")
        self.assertTrue(np.all(np.diff(t) > 0))
        # anchored at mtime: a last line just after the mtime's time of day belongs to the day before
        t = I.date_tods(np.array([43000.0]), I.parse_iso("2026-12-10T11:00:00"))
        self.assertEqual(I.iso(t[0]), "2026-12-09T11:56:40Z")

    def test_reader_alive_and_down(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "sa-broker.log")
        with open(p, "wb") as fh:
            fh.write(b"[broker gw_1202 10:00:00.000] narrowed search: 3 hints +-500 Hz (bias solved) -> 1/1 detectors\n"
                     b"[broker gw_1202 10:00:10.000] narrowed search: 3 hints +-500 Hz (bias solved) -> 0/1 detectors\n")
        mt = I.parse_iso("2026-12-09T10:05:00")
        os.utime(p, (mt, mt))
        alive, h = I.BrokerReader(p).read(now=mt, max_bytes=1 << 20)
        self.assertEqual([I.iso(x) for x in alive], ["2026-12-09T10:00:00Z"])
        self.assertEqual(h, mt)


class KotekanTest(unittest.TestCase):
    def test_detections_and_hop_time(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "sa-kotekan.log")
        with open(os.path.join(FIX, "kotekan_lines.log"), "rb") as fi, open(p, "wb") as fo:
            fo.write(fi.read())
        det, _ = I.KotekanReader(p, os.path.join(FIX, "gw_1202.log")).read(now=2e9, max_bytes=1 << 20)
        self.assertEqual(det.shape, (4, 4))  # gw_search detections only: not the pass summary, NHPROF or l5_search
        self.assertEqual(list(det[:, 1]), [1606, 1606, 1243, 1243])
        self.assertAlmostEqual(det[0, 2], 7.7)
        self.assertAlmostEqual(det[0, 3], -17631.0)
        self.assertAlmostEqual(det[0, 0], 1795132800.0 + 3239997696000 * 64 / 122.88e6, places=3)


class ConfigTest(unittest.TestCase):
    def test_gw_search_block(self):
        c = I.gw_search_config(os.path.join(FIX, "gw_search.yaml"))
        self.assertIn(1836, c["prns"])
        self.assertNotIn(928, c["prns"])
        self.assertEqual(c["acquire_snr"], 6.0)  # the block's own, not a later block's
        self.assertEqual(c["acquire_windows"], 10)
        self.assertEqual(c["hint_ttl_s"], 30.0)
        self.assertEqual(c["pass_interval_s"], 2.0)


CHORD_LINE = {"schema": "gw-census-chord-crossing/1", "catnum": 67065, "name": "DIGUI-125", "t_ca_utc": "2026-12-09T14:07:40Z",
              "sep_deg": 2.9, "outcome": "no_power", "prn": None, "lane_coh": None, "floors": 0.97, "floors_baseline": 0.98,
              "elements": "gp_hulianwang_20261209T130814Z.csv", "method": "rf_chan band 1201.0-1203.1 MHz", "source": "rail recorder",
              "written_utc": "2026-12-09T14:43:41Z"}


class PeerTest(unittest.TestCase):
    def test_chord_schema(self):
        c = I.chord_crossing(dict(CHORD_LINE, name="HULIANWANG DIGUI-125", ambiguous_with=[67063]))
        self.assertEqual(c["name"], "DIGUI-125")
        self.assertEqual(c["ambiguous"], [67063])
        self.assertTrue(c["baseline"])
        self.assertIsNone(I.chord_crossing(dict(CHORD_LINE, schema="gw-census-chord-crossing/2")))
        self.assertIsNone(I.chord_crossing(dict(CHORD_LINE, outcome="maybe")))
        self.assertIsNone(I.chord_crossing({k: v for k, v in CHORD_LINE.items() if k != "sep_deg"}))
        self.assertFalse(I.chord_crossing(dict(CHORD_LINE, floors_baseline=None))["baseline"])

    def test_inbox_incremental_and_bad_lines(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "chord_crossings_20261209T1443Z.jsonl")
        with open(p, "w") as fh:
            fh.write(json.dumps(CHORD_LINE) + "\nnot json\n")
        box = I.Inbox(d, "chord_crossings_*.jsonl")
        self.assertEqual(len(box.read()), 1)
        self.assertEqual(box.bad, 1)
        with open(p, "a") as fh:
            fh.write(json.dumps(CHORD_LINE) + "\n{\"half\":")
        self.assertEqual(len(I.Inbox(d, "chord_crossings_*.jsonl", box.state()).read()), 1)

    def test_gx10_code_day(self):
        g = I.gx10_code_day({"schema": "gw-census-gx10-code-day/1", "day": "2026-12-05", "g2_phase": 1157, "prn": 1158,
                             "n_rows": 5321, "first_utc": "2026-12-05T12:47:10Z", "last_utc": "2026-12-05T20:37:55Z",
                             "runs": [["12:47:10", "12:58:40", 690, 38.1]],
                             "attributed": [{"catnum": 67064, "name": "DIGUI-124", "rows": 4100, "method": "sender_key"}]})
        self.assertEqual(g["runs"], [(I.parse_iso("2026-12-05T12:47:10"), I.parse_iso("2026-12-05T12:58:40"))])
        self.assertEqual(g["attributed"], [(67064, "DIGUI-124")])
        self.assertIsNone(I.gx10_code_day({"schema": "other"}))

    def test_site_discover(self):
        line = {"schema": "gw-census-site-discover/1", "made_utc": "2026-12-12T21:04:10Z", "catnum": 101322,
                "name": "DIGUI-234", "g2_phase": 776, "prn": 777, "first_utc": "2026-12-12T21:01:08Z",
                "last_utc": "2026-12-12T21:03:09Z", "snr": [12.1, 11.0, 13.4], "offset_hz": 412.0, "rechecks": "2/2",
                "chance_p": 1.2e-11}
        g = I.site_discover(line)
        self.assertEqual((g["g2"], g["prn"], g["day"], g["rechecks"]), (776, 777, "2026-12-12", "2/2"))
        self.assertEqual(g["runs"], [(I.parse_iso("2026-12-12T21:01:08"), I.parse_iso("2026-12-12T21:03:09"))])
        self.assertEqual(g["attributed"], [(101322, "DIGUI-234")])
        self.assertIsNone(I.site_discover(dict(line, schema="gw-census-gx10-code-day/1")))
        self.assertIsNone(I.site_discover({k: v for k, v in line.items() if k != "chance_p"}))
        self.assertIsNone(I.site_discover(dict(line, g2_phase="x")))


class ElementsTest(unittest.TestCase):
    def test_newest_at_or_before_with_fallback(self):
        a, b = tempfile.mkdtemp(), tempfile.mkdtemp()
        for d, stamps in ((a, ["20261209T100000Z", "20261209T120000Z"]), (b, ["20261208T100000Z"])):
            for s in stamps:
                open(os.path.join(d, "gp_hulianwang_%s.csv" % s), "w").close()
        self.assertTrue(I.elements_path(I.parse_iso("2026-12-09T11:00:00"), a, b).endswith("20261209T100000Z.csv"))
        self.assertTrue(I.elements_path(I.parse_iso("2026-12-08T12:00:00"), a, b).endswith("20261208T100000Z.csv"))
        self.assertIsNone(I.elements_path(I.parse_iso("2026-12-01T00:00:00"), a, b))


if __name__ == "__main__":
    unittest.main()
