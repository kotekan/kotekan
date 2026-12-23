"""The feed's reader over 00:00Z, and its row trim. Run: python3 test_gw_pass_feed.py"""
import json
import os
import sys
import tempfile
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import gw_pass_feed as F  # noqa: E402

MIDNIGHT = 1797984000.0  # 2026-12-23T00:00:00Z


def row(t, prn=928):
    r = dict.fromkeys(F.ROW_KEYS, 1.0)
    r.update(t=t, prn=prn, prompt_lock=True, noise_probe=False, rec_hop=1, cp_rec_chips=0.0, dop_rec_hz=0.0)
    return json.dumps(r, separators=(",", ":")) + "\n"


class TestMidnight(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.obs, F.G.OBS = F.G.OBS, self.tmp.name
        self.feed = F.Feed(types.SimpleNamespace(state=os.path.join(self.tmp.name, "none.json")))

    def tearDown(self):
        F.G.OBS = self.obs
        self.tmp.cleanup()

    def write(self, day, text):
        with open(os.path.join(self.tmp.name, "gw_1202_%s.jsonl" % day), "a") as fh:
            fh.write(text)

    def test_each_row_once(self):
        """Two days' logs read in turn for two minutes: no row is read twice."""
        for t in range(-600, 0, 10):
            self.write("20261222", row(MIDNIGHT + t))
        self.feed.read(MIDNIGHT - 1)
        for t in range(0, 300, 10):
            self.write("20261223", row(MIDNIGHT + t))
            self.feed.read(MIDNIGHT + t + 1)
        t = self.feed.rows[928]["t"]
        self.assertEqual(t, sorted(set(t)))
        self.assertEqual(len(t), 90)

    def test_trim_unordered(self):
        """Rows out of order are trimmed too, every column alike."""
        now = MIDNIGHT + 7200
        ts = [now - 10, now - F.KEEP_ROWS_S - 5, now - 20]
        self.write("20261223", "".join(row(t) for t in ts))
        self.feed.read(now)
        d = self.feed.rows[928]
        self.assertEqual(d["t"], [now - 10, now - 20])
        self.assertEqual({len(d[k]) for k in F.ROW_KEYS}, {2})
        self.feed.read(now + 2 * F.KEEP_ROWS_S)
        self.assertNotIn(928, self.feed.rows)

    def test_clock_follows_new_rows(self):
        """A bin's clock is redone when a row is added to it, and gone when its rows are."""
        def l5(t, prn, m):
            return json.dumps(dict(t=t, prn=prn, code_resid_m=m, code_resid_src="trk", noise_probe=False,
                                   fleet_present=True, code_resid_sign="meas-model"), separators=(",", ":")) + "\n"

        def write(text):
            with open(os.path.join(self.tmp.name, "gps_l5_20261223.jsonl"), "a") as fh:
                fh.write(text)

        t, b = MIDNIGHT + 1000, int((MIDNIGHT + 1000) // F.G.CLK_BIN_S)
        write("".join(l5(t, prn, 30.0) for prn in (1, 2, 3)))
        self.feed.read(t)
        self.assertNotIn(b, self.feed.clock())  # three satellites are too few
        write(l5(t, 4, 30.0))
        self.feed.read(t)
        self.assertAlmostEqual(self.feed.clock()[b], 30.0 / F.G.C * 1e9)
        write("".join(l5(t, prn, 36.0) for prn in (5, 6, 7, 8)))
        self.feed.read(t)
        self.assertAlmostEqual(self.feed.clock()[b], 33.0 / F.G.C * 1e9)
        self.feed.read(t + 2 * F.KEEP_CLK_S)
        self.assertEqual(self.feed.clock(), {})


if __name__ == "__main__":
    unittest.main()
