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


class TestSatChecks(unittest.TestCase):
    """Each sender's broadcast-clock error over its issues, and how long it is kept."""

    def feed(self, issues):
        f = types.SimpleNamespace(state={}, issue_mma={(c, toe): (t, m, n, 5) for c, toe, t, m, n in issues})
        return f, lambda ref, now: F.Feed.sat_checks(f, ref, now)

    def test_median_of_the_issues_with_enough_rows(self):
        now = MIDNIGHT
        f, checks = self.feed([(62973, 100, now - 600, 1.51, 300), (62973, 400, now - 300, 1.56, 150),
                               (62973, 700, now - 100, 9.0, 50),  # too few rows
                               (67244, 100, now - 500, 0.09, 400)])
        got = {k["catnum"]: k for k in checks(0.07, now)}
        self.assertAlmostEqual(got[62973]["arc_err_us"], 1.465, places=3)
        self.assertEqual((got[62973]["n_issues"], got[62973]["t_unix"]), (2, now - 300))
        self.assertEqual((got[67244]["n_issues"], got[67244]["arc_err_us"]), (1, 0.02))

    def test_one_issue_off_is_left_out(self):
        now = MIDNIGHT
        f, checks = self.feed([(62973, 100, now - 900, 1.50, 300), (62973, 400, now - 600, 0.2, 300),
                               (62973, 700, now - 300, 1.52, 300)])
        (got,) = checks(0.0, now)
        self.assertEqual((got["arc_err_us"], got["n_issues"], got["t_unix"]), (1.51, 2, now - 300))

    def test_two_issues_that_disagree_give_no_check(self):
        # DIGUI-109, 12-24: one issue -1.11 us, the next +0.02
        now = MIDNIGHT
        f, checks = self.feed([(66919, 100, now - 600, -1.175, 425), (66919, 400, now - 300, -0.047, 322)])
        self.assertEqual(checks(-0.065, now), [])
        # and take away a check made before
        f.state["sat_checks"] = {"66919": dict(catnum=66919, prn=5, arc_err_us=-0.5466, n_issues=2, t_unix=now - 300)}
        self.assertEqual(checks(-0.065, now), [])

    def test_a_single_issue_does_not_replace_a_check_of_several(self):
        now = MIDNIGHT
        f, checks = self.feed([(62973, 100, now - 600, 1.5, 300), (62973, 400, now - 300, 1.5, 300)])
        checks(0.0, now)
        f.issue_mma.clear()
        f.issue_mma[(62973, 900)] = (now + 5 * 3600, 0.4, 300, 5)  # the next pass's first issue
        (got,) = checks(0.0, now + 5 * 3600)
        self.assertEqual((got["arc_err_us"], got["n_issues"]), (1.5, 2))
        f.issue_mma[(62973, 1200)] = (now + 5 * 3600 + 300, 0.45, 300, 5)
        (got,) = checks(0.0, now + 5 * 3600 + 300)
        self.assertEqual((got["arc_err_us"], got["n_issues"]), (0.425, 2))

    def test_kept_after_its_issues_are_gone_then_dropped(self):
        now = MIDNIGHT
        f, checks = self.feed([(62973, 100, now - 600, 1.5, 300), (62973, 400, now - 300, 1.5, 300)])
        checks(0.0, now)
        f.issue_mma.clear()
        self.assertEqual([k["catnum"] for k in checks(0.0, now + 40 * 3600)], [62973])
        self.assertEqual(checks(0.0, now + 49 * 3600), [])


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
