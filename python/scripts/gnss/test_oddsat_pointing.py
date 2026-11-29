#!/usr/bin/env python3
"""gnss_oddsat_pointing: TLE-derived R and C records, read back through gnss_ephemeris.

* parse_rinex_nav reads every record, with the GLONASS channel and BDT toe written.
* sat_pos_clk on a record follows SGP4 within 100 m over +-5 min of its epoch (GLONASS: the
  ICD integrator from the state; BeiDou: the Kepler model from the osculating elements),
  with no clock beyond the relativistic term.
* Every record reads back with the pointing clock sigma, which predict_all passes on.
* A satellite with a decoded ephemeris is left out.
* A GLONASS satellite with decoded records (gx10's of R25, 2026-11-27/28) gets records predicted
  from its newest one, at the epochs after it: they match its later decodes 6.5 and 20.5 h
  ahead to 70 and 165 m, the clock to 15 and 50 ns, and read back with the predicted clock
  sigma (within half an L2OF chip) and marked unhealthy, so they seed but enter no shared
  estimate. The ICD integrator from a predicted record follows the long-arc model. Past
  PREDICT_MAX_AGE_S the TLE's records come back; C58's records are unchanged.
* A BeiDou satellite with a relayed clock (gx10_clock.json) carries it in its records, at each
  record's epoch, and reads back with the relay's sigma, which predict_all passes on; the other
  satellites keep the pointing sigma. Past valid_until_bdt the clock is dropped.
"""

import json
import os
import sys
import tempfile
import unittest

import numpy as np
from sgp4.api import Satrec

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gnss_ephemeris as ge  # noqa: E402
import gnss_oddsat_pointing as op  # noqa: E402

TLES = {
    32275: (
        "1 32275U 07052A   26331.21719277 -.00000027  00000+0  00000+0 0  9992",
        "2 32275  65.4791 310.4333 0005516 246.7309 113.2065  2.13104031148532",
    ),
    40748: (
        "1 40748U 15037A   26331.01896694 -.00000046  00000+0  00000+0 0  9996",
        "2 40748  54.7243 296.4217 0011883 272.6970  87.1520  1.86232040 77154",
    ),
}
NOW = 1795805000.0  # 2026-11-27 UTC, near the TLE epochs
# gx10's decodes of R25 (gx10_decoded_2026331/332.rnx): the newest of the 11-27 evening pass,
# the newest of the 11-28 morning pass, and two of the 11-28 afternoon pass to check against.
DECODED = """\
     3.04           N: GNSS NAV DATA    M: MIXED            RINEX VERSION / TYPE
                                                            END OF HEADER
R25 2026 11 27 19 45 00-1.209098845720E-04-9.094947017729E-13 5.025300000000E+05
     4.224718750000E+03-1.825449943542E+00-9.313225746155E-10 1.000000000000E+00
     1.134545703125E+04 2.476972579956E+00 4.656612873077E-09 8.000000000000E+00
     2.245648925781E+04-9.090881347656E-01 0.000000000000E+00 0.000000000000E+00
R25 2026 11 28 10 15 00-1.209918409586E-04-9.094947017729E-13 5.555400000000E+05
     4.719024414062E+03-1.739730834961E-01-9.313225746155E-10 1.000000000000E+00
    -2.254515332031E+04 1.503677368164E+00-9.313225746155E-10 8.000000000000E+00
    -1.094374707031E+04-3.171685218811E+00 3.725290298462E-09 0.000000000000E+00
R25 2026 11 28 16 15 00-1.210262998939E-04-9.094947017729E-13 5.776500000000E+05
     1.967003027344E+04-2.044144630432E+00 0.000000000000E+00 1.000000000000E+00
     6.475751464844E+03-1.345853805542E-01 0.000000000000E+00 8.000000000000E+00
     1.490640527344E+04 2.755985260010E+00-2.793967723846E-09 0.000000000000E+00
R25 2026 11 28 17 45 00-1.210356131196E-04-9.094947017729E-13 5.816700000000E+05
     5.091713867188E+03-2.916793823242E+00-2.793967723846E-09 1.000000000000E+00
     9.328508789062E+03 1.260180473328E+00 9.313225746155E-10 8.000000000000E+00
     2.319467138672E+04 1.326198577881E-01-9.313225746155E-10 0.000000000000E+00
"""
T_RISE = 1795881000.0  # 2026-11-28 15:50 UTC, before the afternoon pass
CHORD = (49.3199845, -119.62262691, 528.4)


class TestPointing(unittest.TestCase):
    def setUp(self):
        self._tle = op.tle
        op.tle = lambda norad, now=None: TLES[norad]
        sats = op.parse_sats("R25:32275:8,R28:32275:7,C58:40748")
        self.text, self.held = op.build(sats, NOW, 600.0)
        self.d = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.d.name, "p.rnx")
        op.write(self.path, self.text)
        self.eph = ge.parse_rinex_nav(self.path)

    def tearDown(self):
        op.tle = self._tle
        self.d.cleanup()

    def test_records(self):
        n = len(op.epochs(NOW, 600.0))
        self.assertEqual(self.held, [("R", 25), ("R", 28), ("C", 58)])
        for key in (("R", 25), ("R", 28), ("C", 58)):
            self.assertEqual(len(self.eph[key]), n, key)
        self.assertEqual({e["k"] for e in self.eph[("R", 25)]}, {8})
        self.assertEqual({e["k"] for e in self.eph[("R", 28)]}, {7})
        g = ge.gpst_of_utc(op.epochs(NOW, 600.0)[0])
        self.assertAlmostEqual(self.eph[("C", 58)][0]["toe_gpst"], g, places=3)
        self.assertAlmostEqual(self.eph[("R", 25)][0]["toe_gpst"], g, places=3)

    def test_follows_sgp4(self):
        for key, norad in ((("R", 25), 32275), (("C", 58), 40748)):
            sat = Satrec.twoline2rv(*TLES[norad])
            for e in self.eph[key][::7]:
                for dt in (-300.0, 0.0, 300.0):
                    t_utc = e["toe_gpst"] + dt - (ge.gpst_of_utc(0.0) - 0.0)
                    pos, _, clk = ge.sat_pos_clk(e, e["toe_gpst"] + dt)
                    want, _ = op.ecef_state(sat, t_utc)
                    self.assertLess(
                        np.linalg.norm(np.array(pos) - want), 100.0, (key, dt)
                    )
                    self.assertLess(abs(clk), 1e-8)  # the relativistic term only

    def test_clock_unknown(self):
        for recs in self.eph.values():
            self.assertEqual(
                {e["clk_sigma_s"] for e in recs}, {ge.POINTING_CLK_SIGMA_S}
            )
        t_utc = self.eph[("C", 58)][20]["toe_gpst"] - ge.gpst_of_utc(0.0)
        pred = ge.predict_all(self.eph, 45.0, -75.0, 100.0, t_utc, mask_deg=-90.0)
        self.assertEqual(pred[("C", 58)]["clk_sigma_s"], ge.POINTING_CLK_SIGMA_S)

    def test_decoded_left_out(self):
        sats = op.parse_sats("R25:32275:8,C58:40748")
        _, held = op.build(sats, NOW, 600.0, skip={("C", 58)})
        self.assertEqual(held, [("R", 25)])


class TestPredicted(unittest.TestCase):
    def setUp(self):
        self._tle = op.tle
        op.tle = lambda norad, now=None: TLES[norad]
        self.sats = op.parse_sats("R25:32275:8,C58:40748")
        self.d = tempfile.TemporaryDirectory()
        self.hist = os.path.join(self.d.name, "gx10_decoded.rnx")
        with open(self.hist, "w") as f:
            f.write(DECODED)
        self.dec = list(ge.parse_rinex_nav(self.hist)[("R", 25)])
        self.utc0 = ge.gpst_of_utc(0.0)

    def tearDown(self):
        op.tle = self._tle
        self.d.cleanup()

    def built(self, sources, now=T_RISE):
        text, held = op.build(self.sats, now, 600.0, sources=sources)
        path = os.path.join(self.d.name, "p.rnx")
        op.write(path, text)
        return ge.parse_rinex_nav(path), text, held

    def check_against(self, src, tol_m, tol_ns):
        eph, _, held = self.built({("R", 25): src})
        self.assertEqual(held, [("R", 25), ("C", 58)])
        recs = eph[("R", 25)]
        self.assertGreater(recs[0]["toe_gpst"], src["toe_gpst"] + 900.0)
        self.assertEqual({e["clk_sigma_s"] for e in recs}, {ge.PREDICTED_CLK_SIGMA_S})
        self.assertTrue(all(e["predicted"] and e["k"] == 8 for e in recs))
        for want in self.dec[2:]:
            e = ge.best_eph(recs, want["toe_gpst"], ge.GLONASS_MAX_AGE_S)
            pos, _, clk = ge.sat_pos_clk(e, want["toe_gpst"])
            err = np.linalg.norm(np.array(pos) - want["pos"])
            self.assertLess(err, tol_m)
            self.assertLess(abs(clk - want["af0"]), tol_ns * 1e-9)

    def test_next_pass(self):
        src = op.history_sources([self.hist], self.sats, T_RISE)
        self.assertEqual(list(src), [("R", 25)])
        self.assertEqual(src[("R", 25)]["toe_gpst"], self.dec[1]["toe_gpst"])
        self.check_against(self.dec[1], 100.0, 30.0)  # 6.5-7.5 h ahead

    def test_day_ahead(self):
        self.check_against(self.dec[0], 250.0, 70.0)  # 20.5-22 h ahead

    def test_icd_follows_prediction(self):
        eph, _, _ = self.built({("R", 25): self.dec[1]})
        e = eph[("R", 25)][10]
        ts = [e["toe_gpst"] - 300.0, e["toe_gpst"] + 300.0]
        model = op.predict_states(self.dec[1], ts)
        for t in ts:
            pos, _, _ = ge.sat_pos_clk(e, t)
            self.assertLess(np.linalg.norm(np.array(pos) - model[t][0]), 1.0)

    def test_row_seeds_but_shares_nothing(self):
        eph, text, _ = self.built({("R", 25): self.dec[1]})
        self.assertIn("%s: R25" % ge.PREDICTED_MARK, text)
        for e in eph[("R", 25)]:
            e[
                "health"
            ] = 0.0  # a healthy satellite's prediction is kept out all the same
        t = self.dec[2]["toe_gpst"] - self.utc0
        row = ge.predict_all(eph, *CHORD, t, mask_deg=-90.0, health_gate=False)[
            ("R", 25)
        ]
        self.assertTrue(row["unhealthy"])
        self.assertLessEqual(row["clk_sigma_s"] * 0.511e6, 0.5)  # L2OF
        self.assertGreater(row["clk_sigma_s"] * 5.11e6, 0.5)
        self.assertNotIn(("R", 25), ge.predict_all(eph, *CHORD, t, mask_deg=-90.0))

    def test_stale_history_gets_the_tle(self):
        late = self.dec[-1]["toe_gpst"] - self.utc0 + op.PREDICT_MAX_AGE_S + 600.0
        self.assertEqual(op.history_sources([self.hist], self.sats, late), {})
        eph, text, _ = self.built({}, now=late)
        self.assertNotIn(ge.PREDICTED_MARK, text)
        self.assertEqual(
            {e["clk_sigma_s"] for e in eph[("R", 25)]}, {ge.POINTING_CLK_SIGMA_S}
        )

    def test_pointing_is_not_history(self):
        _, text, _ = self.built({})
        path = os.path.join(self.d.name, "p.rnx")
        self.assertEqual(op.history_sources([path], self.sats, T_RISE), {})

    def test_c58_unchanged(self):
        def c58(text):
            return text[text.index("C58 ") :]

        _, with_r25, _ = self.built({("R", 25): self.dec[1]})
        _, without, _ = self.built({})
        self.assertEqual(c58(with_r25), c58(without))
        eph, _, _ = self.built({("R", 25): self.dec[1]})
        self.assertEqual(
            {e["clk_sigma_s"] for e in eph[("C", 58)]}, {ge.POINTING_CLK_SIGMA_S}
        )


class TestRelayedClock(unittest.TestCase):
    # C58's clock as the gx10 would relay it, toc mid-way through the records.
    CLOCK = {
        "written_utc": "2026-11-27T12:00:00Z",
        "sats": {
            "C58": {
                "toc_bdt": "2026-11-27T11:00:00",
                "af0_s": -0.0123456,
                "af1": -1.7e-10,
                "sigma_s": 2.0e-5,
                "af1_sigma": 1.5e-10,
                "valid_until_bdt": "2026-11-29T11:00:00",
            }
        },
    }

    def setUp(self):
        self._tle = op.tle
        op.tle = lambda norad, now=None: TLES[norad]
        self.sats = op.parse_sats("R25:32275:8,C58:40748")
        self.d = tempfile.TemporaryDirectory()

    def tearDown(self):
        op.tle = self._tle
        self.d.cleanup()

    def built(self, clock, now=NOW):
        path = os.path.join(self.d.name, "gx10_clock.json")
        with open(path, "w") as f:
            json.dump(clock, f)
        clocks = op.relayed_clocks(path, self.sats, now)
        text, _ = op.build(self.sats, now, 600.0, clocks=clocks)
        rnx = os.path.join(self.d.name, "p.rnx")
        op.write(rnx, text)
        return ge.parse_rinex_nav(rnx), clocks

    def test_carried(self):
        eph, clocks = self.built(self.CLOCK)
        self.assertEqual(list(clocks), [("C", 58)])
        c = self.CLOCK["sats"]["C58"]
        toc = op._bdt_seconds(c["toc_bdt"]) - ge.BDT_GPST  # GPST seconds
        for e in eph[("C", 58)]:
            want = c["af0_s"] + c["af1"] * (e["toc_gpst"] - toc)
            self.assertAlmostEqual(e["af0"], want, delta=1e-12)
            self.assertEqual(e["af1"], c["af1"])
            # sigma_s grown by af1_sigma to the file's last epoch: 2.0e-5 -> 2.14e-5 here
            self.assertAlmostEqual(
                e["clk_sigma_s"], clocks[("C", 58)]["sigma"], delta=1e-7
            )
            self.assertTrue(2.0e-5 < e["clk_sigma_s"] < 3.0e-5)
        self.assertEqual(
            {e["clk_sigma_s"] for e in eph[("R", 25)]}, {ge.POINTING_CLK_SIGMA_S}
        )
        e = eph[("C", 58)][20]
        pred = ge.predict_all(
            eph, 45.0, -75.0, 100.0, e["toe_gpst"] - ge.gpst_of_utc(0.0), mask_deg=-90.0
        )
        self.assertEqual(pred[("C", 58)]["clk_sigma_s"], e["clk_sigma_s"])
        self.assertAlmostEqual(pred[("C", 58)]["sat_clk_s"], e["af0"], delta=1e-7)

    def test_expired(self):
        late = (
            op._bdt_seconds("2026-11-29T12:00:00") - ge.BDT_GPST - ge.gpst_of_utc(0.0)
        )
        eph, clocks = self.built(self.CLOCK, now=late)
        self.assertEqual(clocks, {})
        self.assertEqual(
            {e["clk_sigma_s"] for e in eph[("C", 58)]}, {ge.POINTING_CLK_SIGMA_S}
        )
        self.assertEqual({e["af0"] for e in eph[("C", 58)]}, {0.0})


if __name__ == "__main__":
    unittest.main()
