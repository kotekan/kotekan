"""The feed's clock checks, its reader over 00:00Z, and its row trim. Run: python3 test_gw_pass_feed.py"""
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import gw_pass_feed as F  # noqa: E402

MIDNIGHT = 1797984000.0  # 2026-12-23T00:00:00Z


def row(t, prn=928):
    r = dict.fromkeys(F.ROW_KEYS, 1.0)
    r.update(t=t, prn=prn, prompt_lock=True, noise_probe=False, rec_hop=1, cp_rec_chips=0.0, dop_rec_hz=0.0)
    return json.dumps(r, separators=(",", ":")) + "\n"


class TestSatChecks(unittest.TestCase):
    """Each sender's broadcast-clock error: where its last two passes agree on it."""

    T0 = MIDNIGHT - F.G.GPS_EPOCH + F.G.GPS_UTC  # GPST

    def setUp(self):
        self.f = types.SimpleNamespace(state={"sat_passes": {}}, issue_mma={})

    def seen(self, hour, errs, cat=62973, rows=300):
        """A pass from `hour` on, an issue every 5 minutes, and the checks a minute after it."""
        now = MIDNIGHT + 3600.0 * hour + 300.0 * len(errs) + 60.0
        for i, e in enumerate(errs):
            self.f.issue_mma[(cat, round(self.T0 + 3600 * hour + 300 * i))] = (now, e, rows, 5)
        return self.checks(now)

    def checks(self, now, ref=0.0):
        return {k["catnum"]: (k["arc_err_us"], k["n_issues"]) for k in F.Feed.sat_checks(self.f, ref, now)}

    def test_two_passes_that_agree(self):
        self.assertEqual(self.seen(0.0, [1.50, 1.52, 1.54]), {})
        self.assertEqual(self.seen(1.8, [1.45]), {})
        self.assertEqual(self.seen(1.8, [1.45, 1.47]), {62973: (1.46, 5)})
        # the same pass goes on
        self.assertEqual(self.seen(1.8, [1.45, 1.47, 1.47]), {62973: (1.47, 6)})
        # over the next pass's first issue the check stands
        self.assertEqual(self.seen(3.6, [1.6]), {62973: (1.47, 6)})

    def test_a_jump_is_not_put_on_the_next_pass(self):
        # DIGUI-102, 12-26: -187.6 us from 06:57Z, after passes on time
        self.seen(5.0, [0.0, 0.01, 0.0])
        self.assertEqual(self.seen(6.95, [-187.5, -187.6, -187.5]), {})
        self.assertEqual(self.seen(8.75, [-187.5, -187.5]), {62973: (-187.5, 5)})
        # back on time: no check from its second issue on
        self.assertEqual(self.seen(28.5, [0.0, 0.01]), {})

    def test_issues_of_a_pass_that_disagree(self):
        # DIGUI-109, 12-24: one issue -1.11 us, the next +0.02
        self.seen(0.0, [1.5, 1.5])
        self.assertEqual(self.seen(1.8, [1.5, 1.5]), {62973: (1.5, 4)})
        self.assertEqual(self.seen(3.6, [-1.11, 0.02]), {})
        self.assertEqual(self.seen(5.4, [1.5, 1.5]), {})
        self.assertEqual(self.seen(7.2, [1.5, 1.5]), {62973: (1.5, 4)})

    def test_too_few_rows(self):
        self.seen(0.0, [1.5, 1.5])
        self.assertEqual(self.seen(1.8, [1.5, 1.5], rows=99), {})

    def test_kept_after_its_issues_are_gone_then_dropped(self):
        self.seen(0.0, [1.5, 1.5])
        self.seen(1.8, [1.5, 1.5])
        self.f.issue_mma.clear()
        self.assertEqual(self.checks(MIDNIGHT + 40 * 3600.0), {62973: (1.5, 4)})
        self.assertEqual(self.checks(MIDNIGHT + 51 * 3600.0), {})
        self.assertEqual(self.f.state["sat_passes"], {})


class TestSatClock(unittest.TestCase):
    """The satellite's clock from its newest rows, whatever issue they fall on."""

    def test_the_newest_rows(self):
        f = types.SimpleNamespace(arcs={7: [dict(toe_gpst=1000.0, prn=5), dict(toe_gpst=1300.0, prn=5)]},
                                  issue_mma={}, sat_clk={})
        n = 60
        P = dict(g=1100.0 + 10.0 * np.arange(n))
        # the first issue's clock is right, the second's 976 us; the satellite's is 2.7 us
        issue = np.repeat([0, 1], n // 2)
        clk = np.where(issue == 0, 2.7, 976.0)
        T = dict(m=np.arange(n), issue=issue, clk_us=clk, mma=clk - 2.7 + 0.07)
        with mock.patch.object(F.G, "arc_truth", return_value=T):
            F.Feed.update_ref(f, P, 7, 50.0)
        g, c, prn = f.sat_clk[7]
        self.assertEqual((g, prn), (float(np.median(P["g"][-F.CLOCK_ROWS:])), 5))
        self.assertAlmostEqual(c + 0.07, 2.7)
        self.assertAlmostEqual(f.issue_mma[(7, 1300)][1], 973.37)


class TestSeekTime(unittest.TestCase):
    def test_no_line_at_or_after_the_time_is_skipped(self):
        with tempfile.TemporaryFile() as fh:
            t = [1000.0 + 0.1 * (i // 7) for i in range(20000)]
            for x in t:
                fh.write(json.dumps(dict(payload="01" * 40, t_unix=x)).encode() + b"\n")
            fh.flush()
            for want in (0.0, 1000.0, 1000.1, 1100.0, 1285.0, 1285.7, 9999.0):
                F.G.seek_time(fh, want)
                got = [json.loads(line)["t_unix"] for line in fh]
                self.assertEqual(got, t[len(t) - len(got):])
                self.assertEqual([x for x in got if x >= want], [x for x in t if x >= want])
                self.assertLess(sum(x < want for x in got), 1500)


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
