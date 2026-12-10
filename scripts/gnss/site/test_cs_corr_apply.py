#!/usr/bin/env python3
"""cs_corr_apply: which term each record gets, and that the written table reads back through
gnss_ephemeris with the clock and the shift applied."""

import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "python", "scripts", "gnss"))
sys.path.insert(0, HERE)

import cs_corr_apply as ca  # noqa: E402
import gnss_ephemeris as ge  # noqa: E402

L1 = "1 69582U 26001A   26339.50000000  .00000000  00000-0  00000-0 0  9990"
EPOCH_GPST = ca.gpst_of_unix(ca.tle_epoch_unix(L1))
T0 = ca.unix_of_iso("2026-12-08T04:40:00Z")  # a pass one repeat after the 12-07 04:20Z pass
REPEAT = 86400 + 21.3 * 60


def rec(catnum, name, t0_unix, clk_s=-268.98e-6, epoch=EPOCH_GPST):
    g0 = ca.gpst_of_unix(t0_unix)
    n = 61
    pos = [[7.3e6, 100.0 * k, 50.0 * k] for k in range(n)]
    vel = [[0.0, 10.0, 5.0] for _ in range(n)]
    return dict(prn=25 if catnum < 70000 else 1365, g2_phase=24, clk_s=clk_s, theta_measured=True, name=name,
                catnum=catnum, t0_gpst=g0, t1_gpst=g0 + 600.0, dt=10.0, toe_gpst=g0 + 300.0, tca_unix=t0_unix + 300.0,
                tle_epoch_gpst=epoch, pos=pos, vel=vel)


def staging():
    return dict(schema="chord-gnss-gw-ephem/0", created_unix=1.0, transits=[dict(catnum=69582, t0_gpst=1.0)],
                records=[rec(69582, "CS05 69582 P1", T0), rec(79582, "CS05 69582 P2", T0),
                         rec(69582, "CS05 69582 P1", T0 + 6500.0), rec(69999, "CS05 69999 P1", T0)])


def prior():
    t1 = T0 + 300.0 - REPEAT
    return dict(schema="gx10-cs-orbit/1", generated_utc="2026-12-07T15:50:14Z", dt_repeat_s=REPEAT, satellites={
        "69582": dict(status="ok", elements=["CENTISPACE-1 G05 69582", L1, "2 69582"],
                      frame=dict(dR_m=-252.0, dN_m=-89.0, held=True),
                      clock=dict(theta_us=270.0, t_ref_unix=T0, rate_ns_s=1.0),
                      passes=[dict(t_utc=ca.iso(t1), t_unix=t1, dt_s=-0.207, dt_err_s=0.004),
                              dict(t_utc=ca.iso(t1 + 6600), t_unix=t1 + 6600, dt_s=-0.150, dt_err_s=0.004),
                              dict(t_utc=ca.iso(t1 + 20000), t_unix=t1 + 20000, dt_s=-0.04, dt_err_s=0.004)])})


def live(**kw):
    e = dict(norad=69582, confirmed_utc=ca.iso(T0 + 90), dt_halves_flag=False, dt_s=-0.18, dt_err_s=0.01, n_rows=80,
             clk_off_us=0.25, fit_window_utc=[ca.iso(T0 + 40), ca.iso(T0 + 90)],
             elements=dict(tle_epoch="26339.50000000", line1=L1), frame=dict(dR_m=-252.0, dN_m=-89.0),
             clock_line=dict(theta_us=270.0, t_ref_unix=T0, rate_ns_s=1.0))
    e.update(kw)
    return dict(schema="gx10-cs-live/1", generated_utc=ca.iso(T0 + 91), satellites={"69582": e})


DB = dict(satellites={"CS05 69582 P1": dict(theta_us=268.98), "CS05 69582 P2": dict(theta_us=268.98),
                      "CS05 69999 P1": dict(theta_us=10.0)})


class TestApply(unittest.TestCase):
    def test_prior_per_pass(self):
        doc, counts = ca.apply(staging(), prior(), None, DB, prior_terms=True)
        r = doc["records_corr"]
        # both codes of the satellite get the dt of the same pass one repeat earlier
        self.assertEqual([x["corr"]["along_dt_s"] for x in r[:2]], [-0.207, -0.207])
        self.assertEqual(r[2]["corr"]["along_dt_s"], -0.150)
        self.assertEqual(r[0]["clk_s"], 0.0)  # the builder's theta is out
        self.assertAlmostEqual(r[0]["corr"]["clk_s"], -270e-6)
        self.assertAlmostEqual(r[0]["corr"]["clk_rate"], -1e-9)
        self.assertNotIn("corr", r[3])  # no product: untouched
        self.assertEqual(r[3]["clk_s"], -268.98e-6)
        self.assertEqual(doc["transits"], staging()["transits"])

    def test_poor_prior_is_used_and_marked(self):
        # a "poor" line still beats the base clock; a suspected step is not used
        pr = prior()
        pr["satellites"]["69582"]["status"] = "poor"
        r = ca.apply(staging(), pr, None, DB, prior_terms=True)[0]["records_corr"]
        self.assertAlmostEqual(r[0]["corr"]["clk_s"], -270e-6)
        self.assertEqual(r[0]["corr"]["prior_status"], "poor")
        pr["satellites"]["69582"]["status"] = "clock_step_suspect"
        r = ca.apply(staging(), pr, None, DB, prior_terms=True)[0]["records_corr"]
        self.assertNotIn("corr", r[0])
        self.assertEqual(r[0]["clk_s"], -268.98e-6)

    def test_prior_age(self):
        r = ca.apply(staging(), prior(), None, DB, prior_terms=True)[0]["records_corr"]
        self.assertIn("prior_age_h", r[0]["corr"])
        pr = prior()
        for q in pr["satellites"]["69582"]["passes"]:
            q["t_unix"] -= 80 * 3600.0
        r = ca.apply(staging(), pr, None, DB, prior_terms=True)[0]["records_corr"]
        self.assertNotIn("corr", r[0])  # older than MAX_PRIOR_AGE_H: the base clock stays

    def test_live_takes_its_pass_only(self):
        doc, _ = ca.apply(staging(), prior(), live(), DB, prior_terms=True)
        r = doc["records_corr"]
        self.assertEqual([x["corr"]["src"] for x in r[:3]], ["live", "live", "prior"])
        self.assertEqual(r[0]["corr"]["along_dt_s"], -0.18)
        self.assertAlmostEqual(r[0]["corr"]["clk_s"], -270.25e-6)

    def test_live_refused(self):
        for kw, why in ((dict(dt_halves_flag=True), "halves disagree"), (dict(confirmed_utc=None), "not confirmed"),
                        (dict(dt_err_s=0.05), "dt error"), (dict(elements=dict(line1=L1.replace("339.5", "340.5"))), "elements")):
            doc, _ = ca.apply(staging(), prior(), live(**kw), DB, prior_terms=True)
            c = doc["records_corr"][0]["corr"]
            self.assertEqual(c["src"], "prior")
            self.assertIn(why, c["live_not_used"])

    def test_other_elements_untouched(self):
        s = staging()
        s["records"][0]["tle_epoch_gpst"] += 86400.0
        doc, counts = ca.apply(s, prior(), live(), DB, prior_terms=True)
        self.assertNotIn("corr", doc["records_corr"][0])
        self.assertEqual(doc["records_corr"][0]["clk_s"], -268.98e-6)
        self.assertEqual(counts["uncorrected: elements differ"], 1)

    def test_baked_theta_without_db(self):
        doc, counts = ca.apply(staging(), prior(), None, None, prior_terms=True)
        self.assertNotIn("corr", doc["records_corr"][0])
        self.assertIn("uncorrected: clk_s holds a baked theta (give --db)", counts)

    def test_reads_back(self):
        doc, _ = ca.apply(staging(), prior(), live(), DB, prior_terms=True)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t.json")
            ca.write_atomic(p, json.dumps(doc))
            eph = ge.load_gw_table(p, sys="X")
            e = eph[("X", 25)][0]
            t = e["t0_gpst"] + 100.0
            self.assertAlmostEqual(ge.sat_pos_clk(e, t)[2], -(270.25e-6 + 1e-9 * 100.0), delta=1e-13)
            self.assertNotEqual(ge._gw_state(e, t), ge._gw_grid(e, t))
            self.assertEqual(len(ge.load_gw_table(p, transits=True)), 1)
            # a reader without "corr" reads "records" and must fail in a way its callers catch
            with self.assertRaises(ValueError):
                [int(r["prn"]) for r in ca.load_json(p)["records"]]

    def test_prior_follows_the_daily_drift(self):
        # two pairs of passes a repeat apart, each 0.04 s more negative the second day: the pass
        # one repeat on gets yesterday's dt less 0.04
        pr = prior()
        t1 = T0 + 300.0 - REPEAT
        mk = lambda t, d: dict(t_utc=ca.iso(t), t_unix=t, dt_s=d, dt_err_s=0.004)
        pr["satellites"]["69582"]["passes"] = [
            mk(t1 - REPEAT, -0.160), mk(t1 - REPEAT + 6600, -0.110), mk(t1, -0.200), mk(t1 + 6600, -0.150)]
        doc, _ = ca.apply(staging(), pr, None, DB, prior_terms=True)
        c = doc["records_corr"][0]["corr"]
        self.assertAlmostEqual(c["along_dt_s"], -0.240, places=3)
        self.assertIn("drift", c["dt_from"])
        # one pair only: no drift taken
        pr["satellites"]["69582"]["passes"] = [mk(t1 - REPEAT, -0.160), mk(t1, -0.200)]
        self.assertAlmostEqual(ca.apply(staging(), pr, None, DB, prior_terms=True)[0]["records_corr"][0]["corr"]["along_dt_s"], -0.200, places=3)

    def test_live_needs_high_rows(self):
        doc, _ = ca.apply(staging(), prior(), live(dt_basis="all"), DB, prior_terms=True)
        c = doc["records_corr"][0]["corr"]
        self.assertEqual(c["src"], "prior")
        self.assertIn("high-elevation", c["live_not_used"])

    def test_train_dt_for_a_missing_pass(self):
        # 69582 has no pass on the orbit of the third record; two followers do, and 69582 runs
        # 0.10 s behind them where all three were measured
        pr = prior()
        t1 = T0 + 300.0 - REPEAT
        pr["satellites"]["69582"]["passes"] = [dict(t_utc=ca.iso(t1), t_unix=t1, dt_s=-0.207, dt_err_s=0.004)]
        for n, a, b in (("69583", -0.107, -0.050), ("69588", -0.109, -0.054)):
            pr["satellites"][n] = dict(status="ok", elements=["x", L1, "2"], frame=dict(dR_m=0.0, dN_m=0.0),
                                       clock=dict(theta_us=1.0, t_ref_unix=T0, rate_ns_s=0.0),
                                       passes=[dict(t_utc=ca.iso(t1 + 660), t_unix=t1 + 660, dt_s=a, dt_err_s=0.004),
                                               dict(t_utc=ca.iso(t1 + 7100), t_unix=t1 + 7100, dt_s=b, dt_err_s=0.004)])
        doc, counts = ca.apply(staging(), pr, None, DB, prior_terms=True)
        c = doc["records_corr"][2]["corr"]
        self.assertAlmostEqual(c["along_dt_s"], -0.052 - 0.099, places=3)
        self.assertTrue(c["dt_from"].startswith("train of 2 + 1 repeats"))
        self.assertEqual(counts["prior (train dt)"], 1)

    def test_rewrite_only_on_change(self):
        a = ca.apply(staging(), prior(), live(), DB, prior_terms=True)[0]
        b = ca.apply(staging(), prior(), dict(live(), generated_utc="2026-12-08T04:50:00Z"), DB, prior_terms=True)[0]
        self.assertEqual(ca.content_key(a), ca.content_key(b))
        c = ca.apply(staging(), prior(), live(dt_s=-0.17), DB, prior_terms=True)[0]
        self.assertNotEqual(ca.content_key(a), ca.content_key(c))

    def test_prior_retired_by_default(self):
        doc, counts = ca.apply(staging(), prior(), live(clk_err_us=0.012, rms_us=0.04), DB)
        r = doc["records_corr"]
        # the live pass gets its term and a sigma under half a chip; the rest get no clock
        self.assertEqual([("corr" in x) and x["corr"]["src"] for x in r[:3]], ["live", "live", False])
        s = (0.012e-6 ** 2 + 0.04e-6 ** 2 + (0.01 * ca.LIVE_RDOT_MPS / 299792458.0) ** 2) ** 0.5
        self.assertAlmostEqual(r[0]["clk_sigma_s"], s, places=10)  # written to 0.1 ns
        self.assertLess(r[0]["clk_sigma_s"] * 2.046e6, 0.5)
        self.assertEqual(r[2]["clk_sigma_s"], ca.NO_CLOCK_SIGMA_S)
        self.assertTrue(all("clk_sigma_s" in x for x in r))
        self.assertTrue(any(k.startswith("no live term") for k in counts))


if __name__ == "__main__":
    unittest.main()
