#!/usr/bin/env python3
"""The GLONASS propagator, pinned against an orbit it did not come from.

What each check guards:
  * The parse. An R record is four lines, not eight, and the state vector is in km; a wrong
    line count or unit would still produce a dict. The pin is one real record from
    BRDC00WRD_R day 284, with its epoch in UTC and its channel number k.
  * The integration, against GFZ0MGXRAP_20262840000 (the MGEX rapid orbit, ITRF, centre of
    mass), Lagrange-interpolated (9 points of the 5 min grid, mm-accurate) to the record's tb
    and tb +- 600 s. The propagator sits a few metres off the SP3 (under the 10 m bound): the
    record's own offset (phase centre vs centre of mass, plus the broadcast error). That
    offset must not grow over the 10 min, which is what tells an integrator from a drift.
  * The sky. predict_all must place the satellite where the SP3 does: R02 near the top of a
    78.9 deg pass over the station, with az/el taken from the SP3 position in an independent
    ENU computation.
  * The range contract. A record is meant for +-15 min about tb; further is allowed and
    warns, so a stale sky is visible rather than silently wrong.
"""
import math
import os
import sys
import tempfile
import unittest
import warnings
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gnss_ephemeris as ge

HEADER = (
    "     3.04           N: GNSS NAV DATA    M: MIXED            RINEX VERSION / TYPE\n"
    "                                                            END OF HEADER\n"
)
R02_1215 = (
    "R02 2026 10 11 12 15 00 1.171696931120E-05 0.000000000000E+00 4.320000000000E+04\n"
    "     1.865880078130E+04 4.694385528560E-01 3.725290298460E-09 0.000000000000E+00\n"
    "     1.701093505860E+04 1.790657043460E-01-1.862645149230E-09-4.000000000000E+00\n"
    "     3.359197753910E+03-3.564683914180E+00-1.862645149230E-09 0.000000000000E+00\n"
)
R02_2215 = (
    "R02 2026 10 11 22 15 00 1.171696931124E-05 0.000000000000E+00 7.920000000000E+04\n"
    "    -1.193832763672E+04-7.385950088501E-01-1.862645149231E-09 0.000000000000E+00\n"
    "    -1.427417285156E+04-2.272885322571E+00 0.000000000000E+00-4.000000000000E+00\n"
    "     1.744660546875E+04-2.377678871155E+00-2.793967723846E-09 0.000000000000E+00\n"
)
TB_1215 = datetime(2026, 10, 11, 12, 15, tzinfo=timezone.utc)
# GFZ0MGXRAP_20262840000_01D_05M_ORB.SP3, interpolated to tb - 600 s, tb, tb + 600 s (m).
SP3_1215 = {
    -600.0: (18321121.951, 16832115.368, 5480339.411),
    0.0: (18658803.659, 17010935.041, 3359198.934),
    600.0: (18879713.274, 17050134.835, 1208904.110),
}
# R02 at the SP3 epoch 22:05:00 GPST = 22:04:42 UTC, az/el from the SP3 position at the
# station (49.32075144444, -119.62081125, 545.0).
LAT, LON, ALT = 49.32075144444, -119.62081125, 545.0
PASS_UTC = datetime(2026, 10, 11, 22, 4, 42, tzinfo=timezone.utc)
PASS_AZ, PASS_EL = 262.9597, 78.9016


def _parse(text):
    with tempfile.NamedTemporaryFile("w", suffix=".rnx", delete=False) as f:
        f.write(HEADER + text)
    try:
        return ge.parse_rinex_nav(f.name)
    finally:
        os.unlink(f.name)


def _dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


class TestParse(unittest.TestCase):
    def test_record_fields(self):
        eph = _parse(R02_1215)
        self.assertEqual(list(eph), [("R", 2)])
        e = eph[("R", 2)][0]
        self.assertEqual(e["k"], -4)
        self.assertEqual(e["health"], 0.0)
        self.assertAlmostEqual(e["pos"][0], 18658800.7813, places=3)
        self.assertAlmostEqual(e["vel"][2], -3564.68391418, places=6)
        self.assertAlmostEqual(e["acc"][0], 3.72529029846e-06, places=15)
        self.assertAlmostEqual(e["af0"], 1.171696931120e-05, places=17)
        # the epoch is UTC: 18 s of leap seconds between it and the GPST the sky runs on
        self.assertEqual(e["toe_gpst"], ge.gpst_of_utc(TB_1215))
        self.assertEqual(e["toc_gpst"], e["toe_gpst"])


class TestPropagation(unittest.TestCase):
    def setUp(self):
        self.e = _parse(R02_1215)[("R", 2)][0]
        self.tb = self.e["toe_gpst"]

    def test_against_sp3_at_plus_minus_10_min(self):
        d = {}
        for dt, ref in SP3_1215.items():
            pos, _vel = ge.glonass_state(self.e, self.tb + dt)
            d[dt] = _dist(pos, ref)
            self.assertLess(d[dt], 10.0, "dt=%+.0f: %.2f m off the SP3" % (dt, d[dt]))
        # the offset is the record's, not the integrator's: it must not grow over 10 min
        self.assertLess(abs(d[600.0] - d[0.0]), 1.0)
        self.assertLess(abs(d[-600.0] - d[0.0]), 1.0)

    def test_tb_returns_the_record(self):
        pos, vel = ge.glonass_state(self.e, self.tb)
        self.assertEqual(pos, self.e["pos"])
        self.assertEqual(vel, self.e["vel"])

    def test_velocity_is_the_integrated_state(self):
        """sat_pos_clk hands back the integrated velocity, consistent with the position's
        own time derivative to the mm/s the Doppler hints need."""
        t = self.tb + 300.0
        _pos, vel, clk = ge.sat_pos_clk(self.e, t)
        pp = ge._pos_only(self.e, t + 0.5)
        pm = ge._pos_only(self.e, t - 0.5)
        for k in range(3):
            self.assertAlmostEqual(vel[k], pp[k] - pm[k], places=3)
        self.assertAlmostEqual(clk, self.e["af0"], places=17)

    def test_beyond_15_min_warns(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            ge.glonass_state(self.e, self.tb + 901.0)
        self.assertEqual(len(w), 1)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            ge.glonass_state(self.e, self.tb + 900.0)
        self.assertEqual(len(w), 0)


class TestSky(unittest.TestCase):
    def test_known_pass_over_the_station(self):
        eph = _parse(R02_2215)
        pa = ge.predict_all(eph, LAT, LON, ALT, PASS_UTC, mask_deg=-90.0)
        v = pa[("R", 2)]
        self.assertAlmostEqual(v["el"], PASS_EL, delta=0.01)
        self.assertAlmostEqual(v["az"], PASS_AZ, delta=0.02)
        self.assertAlmostEqual(v["toe_age_s"], -618.0)
        self.assertGreater(v["el"], 75.0)


# R19 on 11-28 from BRDC00WRD_S day 332: three consecutive records, 30 min apart.
R19_0415 = (
    "R19 2026 11 28 04 15 00 7.651746273041e-05 1.818989403546e-12 5.328000000000e+05\n"
    "    -2.544313134766e+04 3.068141937256e-01-1.862645149231e-09 0.000000000000e+00\n"
    "    -1.472749023438e+02 1.299543380737e-01 1.862645149231e-09 3.000000000000e+00\n"
    "     2.208515625000e+03 3.537173271179e+00-2.793967723846e-09 0.000000000000e+00\n"
)
R19_0445 = (
    "R19 2026 11 28 04 45 00 7.652118802071e-05 1.818989403546e-12 5.346000000000e+05\n"
    "    -2.411302978516e+04 1.155259132385e+00-9.313225746155e-10 1.000000000000e+00\n"
    "    -5.181103515625e+01-6.165695190430e-02 1.862645149231e-09 3.000000000000e+00\n"
    "     8.408351074219e+03 3.306944847107e+00-2.793967723846e-09 0.000000000000e+00\n"
)
R19_0515 = (
    "R19 2026 11 28 05 15 00 7.652491331100e-05 1.818989403546e-12 5.364000000000e+05\n"
    "    -2.137259472656e+04 1.857165336609e+00 0.000000000000e+00 0.000000000000e+00\n"
    "    -4.905781250000e+02-4.542131423950e-01 9.313225746155e-10 3.000000000000e+00\n"
    "     1.396013134766e+04 2.821732521057e+00-2.793967723846e-09 0.000000000000e+00\n"
)


def _reversed_velocity(rec):
    """The record with its velocity negated: the Doppler flip a corrupt record gave R19."""
    lines = rec.splitlines(True)
    for i in (1, 2, 3):
        v = lines[i][23:42]
        lines[i] = (
            lines[i][:23]
            + ("-" + v[1:] if v[0] == " " else " " + v[1:])
            + lines[i][42:]
        )
    return "".join(lines)


class TestGate(unittest.TestCase):
    """_glonass_gate drops a record that contradicts both neighbours, or the newest one when
    its neighbour is confirmed by the record before; it cannot arbitrate between two."""

    def _tbs(self, text):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            eph = _parse(text)
        hours = [
            round((e["toe_gpst"] - eph[("R", 19)][0]["toe_gpst"]) / 3600.0, 1)
            for e in eph[("R", 19)]
        ]
        return hours, [str(x.message) for x in w if "dropped" in str(x.message)]

    def test_consistent_records_are_kept(self):
        hours, dropped = self._tbs(R19_0415 + R19_0445 + R19_0515)
        self.assertEqual(hours, [0.0, 0.5, 1.0])
        self.assertEqual(dropped, [])

    def test_bad_middle_record_is_dropped(self):
        hours, dropped = self._tbs(R19_0415 + _reversed_velocity(R19_0445) + R19_0515)
        self.assertEqual(hours, [0.0, 1.0])
        self.assertEqual(len(dropped), 1)
        self.assertIn("R19 record tb 2026-11-28 04:45 dropped", dropped[0])

    def test_bad_newest_record_is_dropped(self):
        hours, dropped = self._tbs(R19_0415 + R19_0445 + _reversed_velocity(R19_0515))
        self.assertEqual(hours, [0.0, 0.5])
        self.assertEqual(len(dropped), 1)

    def test_two_records_are_not_arbitrated(self):
        hours, dropped = self._tbs(R19_0415 + _reversed_velocity(R19_0445))
        self.assertEqual(hours, [0.0, 0.5])
        self.assertEqual(dropped, [])

    def test_pointing_records_are_not_gated(self):
        d = tempfile.mkdtemp()
        try:
            brdc, point = os.path.join(d, "brdc.rnx"), os.path.join(d, "pointing.rnx")
            with open(brdc, "w") as f:
                f.write(HEADER + R19_0415 + R19_0515)
            with open(point, "w") as f:
                f.write(
                    HEADER.replace(
                        "                                                            END",
                        "%-60sCOMMENT\n" % ge.POINTING_MARK
                        + "                                                            END",
                    )
                    + _reversed_velocity(R19_0445)
                )
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                recs = ge.parse_rinex_nav([brdc, point])[("R", 19)]
        finally:
            for p in os.listdir(d):
                os.unlink(os.path.join(d, p))
            os.rmdir(d)
        self.assertEqual(len(recs), 3)
        self.assertEqual(sum("clk_sigma_s" in e for e in recs), 1)
        self.assertEqual([x for x in w if "dropped" in str(x.message)], [])


if __name__ == "__main__":
    unittest.main()
