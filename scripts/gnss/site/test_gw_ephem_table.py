#!/usr/bin/env python3
"""gw_ephem_table.py (elements -> table) and gnss_ephemeris's GuoWang records (table -> predict_all),
against skyfield's SGP4 directly, on DIGUI-79's pass of 2026-11-02 18:00Z (beam-dump window 4)."""

import json
import math
import os
import sys
import tempfile
import time
import unittest
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gw_ephem_table as gw  # noqa: E402

import gnss_ephemeris as ge  # noqa: E402  (on the path via gw_ephem_table)
import guowang_passes as gp  # noqa: E402

TLE = (
    "HULIANWANG DIGUI-79",
    "1 65311U 25187G   26306.12552535 -.00000115  00000+0  19775-4 0  9994",
    "2 65311  50.0042  71.4246 0000980 153.3883 206.7040 13.29324674 58048",
)
T_PASS = 1793642447.0  # 2026-11-02 18:00:47Z, DIGUI-79's closest approach (0.64 deg)


def skyfield():
    try:
        from skyfield.api import EarthSatellite, load, wgs84
    except ImportError:
        sys.exit(77)
    ts = load.timescale(builtin=True)
    sat = EarthSatellite(TLE[1], TLE[2], TLE[0], ts)
    site = wgs84.latlon(gp.SITE["lat"], gp.SITE["lon"], elevation_m=gp.SITE["h"])
    return ts, sat, site


class TestTable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ts, cls.sat, cls.site = skyfield()
        cls.records, cls.unknown = gw.build(
            [cls.sat],
            cls.ts,
            T_PASS - 900.0,
            T_PASS + 900.0,
            {"DIGUI-79": (2027, -16.578e-6)},
        )

    def test_one_segment_around_the_pass(self):
        self.assertEqual(len(self.records), 1)
        r = self.records[0]
        self.assertEqual((r["prn"], r["name"], r["catnum"]), (2028, "DIGUI-79", 65311))
        self.assertLess(r["min_sep_deg"], 1.0)
        self.assertLess(r["t0_gpst"], ge.gpst_of_utc(T_PASS))
        self.assertLess(ge.gpst_of_utc(T_PASS), r["t1_gpst"])
        self.assertEqual(self.unknown, [])

    def test_unknown_satellites_are_listed_not_tabled(self):
        records, unknown = gw.build(
            [self.sat], self.ts, T_PASS - 900.0, T_PASS + 900.0, {}
        )
        self.assertEqual(records, [])
        self.assertEqual([u["name"] for u in unknown], ["DIGUI-79"])

    def test_interpolation_is_sgp4_off_the_grid(self):
        from skyfield.framelib import itrs

        r = self.records[0]
        worst_p = worst_v = 0.0
        t = r["t0_gpst"] + 3.7
        while t < r["t1_gpst"]:
            p, v = ge._gw_state(dict(r, sys="W"), t)
            unix = t - ge.GPS_UTC_LEAP + ge.GPS_EPOCH.timestamp()
            pp, vv = self.sat.at(gp.ts_unix(self.ts, unix)).frame_xyz_and_velocity(itrs)
            worst_p = max(worst_p, math.dist(p, pp.m))
            worst_v = max(worst_v, math.dist(v, vv.m_per_s))
            t += 7.3
        self.assertLess(worst_p, 0.5)  # m
        self.assertLess(worst_v, 0.02)  # m/s: 0.08 Hz at 1202 MHz

    def test_predict_all_against_skyfield(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "gw.json")
            with open(path, "w") as fh:
                json.dump(dict(records=self.records), fh)
            eph = ge.load_gw_table(path)
        self.assertEqual(list(eph), [("W", 2028)])
        for dt in (-60.0, -17.3, 0.0, 41.9):
            unix = T_PASS + dt
            got = ge.predict_all(
                eph, gp.SITE["lat"], gp.SITE["lon"], gp.SITE["h"], unix
            )
            g = got[("W", 2028)]
            # predict_all evaluates the satellite at the transmit time (light time ~4 ms, which
            # moves the range rate by ~0.15 m/s at this pass's acceleration): so does this
            # reference. Sagnac (~2 m) is the remaining difference.
            tx = unix - g["range_m"] / ge.C_LIGHT
            topo = (self.sat - self.site).at(gp.ts_unix(self.ts, tx))
            alt, az, dist, _, _, rr = topo.frame_latlon_and_rates(self.site)
            self.assertAlmostEqual(g["el"], alt.degrees, delta=0.01)
            self.assertAlmostEqual(g["range_m"], dist.m, delta=5.0)
            self.assertAlmostEqual(g["range_rate_mps"], rr.m_per_s, delta=0.03)
            self.assertEqual(g["sat_clk_s"], 16.578e-6)  # -theta
        # outside the segment the satellite is not predicted
        far = ge.predict_all(
            eph, gp.SITE["lat"], gp.SITE["lon"], gp.SITE["h"], T_PASS + 3600.0
        )
        self.assertNotIn(("W", 2028), far)

    def test_a_shared_prn_has_one_satellite_at_a_time(self):
        """A second satellite on DIGUI-79's code, on the same track 120 s later: each keeps
        the half of the overlap where it is closer to the boresight."""
        a = self.records[0]
        b = dict(a, name="DIGUI-X", catnum=1)
        for k in ("t0_gpst", "t1_gpst", "toe_gpst"):
            b[k] = a[k] + 120.0
        other = dict(a, prn=7, g2_phase=6, name="DIGUI-Y", catnum=2)
        out, cut = gw.one_per_prn([b, a, other])
        self.assertEqual(cut, ["DIGUI-79", "DIGUI-X"])
        self.assertIn(other, out)
        first, second = [r for r in out if r["prn"] == 2028]
        self.assertEqual((first["name"], second["name"]), ("DIGUI-79", "DIGUI-X"))
        self.assertEqual(first["t0_gpst"], a["t0_gpst"])
        self.assertEqual(second["t1_gpst"], b["t1_gpst"])
        # the handover is half way between the two closest approaches, one step uncovered
        self.assertEqual(second["t0_gpst"] - first["t1_gpst"], a["dt"])
        self.assertLess(abs(first["t1_gpst"] - (a["toe_gpst"] + 60.0)), 20.0)
        # a trimmed record interpolates as the full one did
        t = second["t0_gpst"] + 23.0
        p, v = ge._gw_state(dict(second, sys="W"), t)
        pb, vb = ge._gw_state(dict(b, sys="W"), t)
        self.assertLess(math.dist(p, pb), 1e-6)
        self.assertLess(math.dist(v, vb), 1e-9)

    def test_a_shared_prn_goes_to_the_transmitting_satellite(self):
        """The silent satellite of a pair keeps only the time the other has no segment."""
        a = self.records[0]
        b = dict(a, name="DIGUI-X", catnum=1)
        for k in ("t0_gpst", "t1_gpst", "toe_gpst"):
            b[k] = a[k] + 120.0
        for silent, whole in (({"DIGUI-79"}, b), ({"DIGUI-X"}, a)):
            out, _ = gw.one_per_prn([b, a], silent)
            got = {r["name"]: r for r in out}
            self.assertEqual(got[whole["name"]]["t0_gpst"], whole["t0_gpst"])
            self.assertEqual(got[whole["name"]]["t1_gpst"], whole["t1_gpst"])

    def test_a_sweep_steps_theta_with_a_gap_between_steps(self):
        a = self.records[0]
        other = dict(a, prn=7, g2_phase=6, name="DIGUI-Y", catnum=2)
        thetas = [k * 1e-6 for k in range(5)]
        out = gw.sweep([a, other], {"DIGUI-79"}, thetas, 30.0)
        self.assertIn(other, out)
        steps = [r for r in out if r["name"] == "DIGUI-79"]
        self.assertGreaterEqual(len(steps), 5)
        off = zlib.crc32(b"DIGUI-79")
        for r, nxt in zip(steps, steps[1:]):
            s = r["sweep_step"]
            self.assertEqual(r["t0_gpst"], s * 30.0)
            self.assertEqual(r["t1_gpst"], s * 30.0 + 20.0)
            self.assertEqual(len(r["pos"]), 3)
            self.assertEqual(r["clk_s"], -thetas[(s + off) % 5])
            self.assertEqual(nxt["t0_gpst"] - r["t1_gpst"], 10.0)
            # the step's points are the full record's
            j = int(round((r["t0_gpst"] - a["t0_gpst"]) / a["dt"]))
            self.assertEqual(r["pos"][0], a["pos"][j])
        # the gap predicts nothing, so the broker drops the seed and seeds the next step afresh
        recs = [dict(r, sys="W", health=0) for r in steps]
        self.assertIsNone(ge.best_eph(recs, steps[3]["t1_gpst"] + 5.0))
        self.assertIs(ge.best_eph(recs, steps[3]["t1_gpst"] - 5.0)["clk_s"], steps[3]["clk_s"])

    def test_sweep_order_tries_the_dense_middle_first_and_remembers(self):
        thetas = [k * 1e-6 for k in range(-4, 5)]  # -4 .. +4 us
        order = gw.prior_order(thetas, [-1.0, -1.2, -0.8, -1.1, 3.0])
        self.assertEqual(round(order[0] * 1e6), -1)
        self.assertEqual(sorted(order), thetas)
        step_s = 30.0
        now = 1000 * step_s
        cyc = lambda n, s: 4e-6
        # a new satellite: future steps take distinct thetas, densest first; a past step keeps the cycle's
        so = gw.SweepOrder(order, {}, set(), {}, now, step_s, cycle_s=cyc)
        self.assertAlmostEqual(so.theta_s("A", 999), 4e-6)
        got = [round(so.theta_s("A", s) * 1e6, 4) for s in range(1002, 1011)]
        # +4 is pending on step 999 (not yet judged), so it goes last and the next round starts over
        self.assertEqual(got, [round(t * 1e6, 4) for t in order if t != 4e-6] + [round(order[0] * 1e6, 4)])
        # a second run: the same steps keep their thetas
        so2 = gw.SweepOrder(order, {}, set(), so.assign, now, step_s, cycle_s=cyc)
        self.assertEqual([round(so2.theta_s("A", s) * 1e6, 4) for s in range(1002, 1011)], got)
        # tried thetas go last; a judged step that was not tried frees its theta
        tried = {"B": [-1.0, -2.0]}
        judged = {("B", 1005)}
        so3 = gw.SweepOrder(order, tried, judged, {"B": {"1005": 0.0}}, now, step_s)
        first = [round(so3.theta_s("B", s) * 1e6, 4) for s in range(1010, 1017)]
        self.assertNotIn(-1.0, first)
        self.assertNotIn(-2.0, first)
        self.assertIn(0.0, first)
        # every theta used once: the next round starts again at the densest
        self.assertEqual(round(so3.theta_s("B", 1017) * 1e6, 4), -1.0)

    def test_live_pages_age_from_their_own_transmit_time(self):
        now = 1793923300.0  # 2026-11-06 00:01:40 UTC
        sow_now = (now + 4 - 1136073600) % 604800
        pages = ["0" * 79] * 4
        live = {
            "FRESH": dict(nav_pages=pages, utc="2026-11-01T00:00:00Z",
                          sow={str(k): sow_now - 100 - 3 * k for k in range(1, 5)}),
            "STALE": dict(nav_pages=pages, utc="2026-11-06T00:01:00Z",
                          sow={str(k): sow_now - 400 - 3 * k for k in range(1, 5)}),
            "NOSOW": dict(nav_pages=pages, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now - 60))),
        }
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "live.json")
            with open(path, "w") as fh:
                json.dump(live, fh)
            got = gw.load_live_pages(path, 180.0, now=now)
        self.assertEqual(sorted(got), ["FRESH", "NOSOW"])
        # the week boundary: SOW 604790 seen at SOW 20 of the next week is 30 s old
        t = gw.page_tx_unix(604790, gw.BDT_EPOCH_UNIX + 1087 * 604800 + 20 - 4)
        self.assertAlmostEqual(gw.BDT_EPOCH_UNIX + 1087 * 604800 + 20 - 4 - t, 30.0)

    def test_segments_merge_and_pad(self):
        unix = list(range(0, 100, 10))
        sep = [30, 20, 10, 20, 30, 30, 20, 30, 30, 30]
        segs = gw.segments(unix, sep, 25.0, 5.0)
        self.assertEqual(
            [(s[0], s[1], s[2], s[3]) for s in segs],
            [(5, 35, 10, 20), (55, 65, 20, 60)],
        )
        self.assertEqual(len(gw.segments(unix, sep, 25.0, 20.0)), 1)

    def test_transits_cover_every_second_inside_the_radius(self):
        """DIGUI-79's code plays no part: its transit is keyed by catalogue number, covers
        every second it spends within the radius, and reads back through load_gw_table and
        predict_all on skyfield's track. The code-keyed records are unchanged beside it."""
        tr = gw.transits([self.sat], self.ts, T_PASS - 900.0, T_PASS + 900.0, 10.0)
        self.assertEqual(len(tr), 1)
        r = tr[0]
        self.assertEqual((r["name"], r["catnum"], r["dt"]), ("DIGUI-79", 65311, 30.0))
        self.assertNotIn("prn", r)
        self.assertLess(r["min_sep_deg"], 1.0)
        unix = [T_PASS - 120.0 + k for k in range(241)]
        bore = gp.enu_unit(gp.BORESIGHT["az"], gp.BORESIGHT["el"])
        sep = gw.separation_deg(self.sat, self.site, gp.ts_unix(self.ts, unix), bore)
        inside = [u for u, s in zip(unix, sep) if s < 10.0]
        self.assertGreater(len(inside), 30)
        self.assertLessEqual(r["t0_gpst"], ge.gpst_of_utc(inside[0]))
        self.assertGreaterEqual(r["t1_gpst"], ge.gpst_of_utc(inside[-1]))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "gw.json")
            with open(path, "w") as fh:
                json.dump(dict(records=self.records, transits=tr), fh)
            eph = ge.load_gw_table(path, transits=True)
            self.assertEqual(list(ge.load_gw_table(path)), [("W", 2028)])
        self.assertEqual(list(eph), [("W", 65311)])
        for u, s in [(u, s) for u, s in zip(unix, sep) if s < 10.0][::7]:
            g = ge.predict_all(
                eph, gp.SITE["lat"], gp.SITE["lon"], gp.SITE["h"], u, mask_deg=-90.0
            )[("W", 65311)]
            c = gp.enu_unit(g["az"], g["el"]) @ bore
            got = math.degrees(math.acos(max(-1.0, min(1.0, c))))
            self.assertAlmostEqual(got, s, delta=0.01)


class TestMain(unittest.TestCase):
    def test_unreadable_extra_elements_still_write_the_table(self):
        skyfield()
        with tempfile.TemporaryDirectory() as d:
            tle, out = os.path.join(d, "gw.tle"), os.path.join(d, "gw.json")
            with open(tle, "w") as fh:
                fh.write("\n".join(TLE) + "\n")
            gw.main(
                ["--elements", tle, "--extra-elements", os.path.join(d, "none.tle")]
                + ["--hours", "0.1", "--out", out]
            )
            with open(out) as fh:
                doc = json.load(fh)
        self.assertEqual(doc["transit_deg"], 10.0)
        self.assertIn("transits", doc)
        self.assertIn("records", doc)


class TestElements(unittest.TestCase):
    def test_omm_and_tle_of_one_element_set_agree(self):
        """An OMM CSV and the TLE it was exported from place the satellite alike, under the
        catalogue's name with its spaces made hyphens, and the table reads either."""
        from sgp4 import exporter
        from sgp4.api import Satrec

        ts, sat, site = skyfield()
        fields = exporter.export_omm(Satrec.twoline2rv(TLE[1], TLE[2]), "HULIANWANG DIGUI 79")
        with tempfile.TemporaryDirectory() as d:
            csv_path, out = os.path.join(d, "gp_hulianwang_x.csv"), os.path.join(d, "gw.json")
            with open(csv_path, "w") as fh:
                fh.write(",".join(fields) + "\n" + ",".join(str(v) for v in fields.values()))
                fh.write("\n")
            (omm,) = gp.read_elements(csv_path, ts, "DIGUI")
            gw.main(["--elements", csv_path, "--hours", "0.1", "--out", out])
            with open(out) as fh:
                doc = json.load(fh)
        self.assertEqual(omm.name, "HULIANWANG DIGUI-79")
        self.assertEqual(int(omm.model.satnum), 65311)
        self.assertEqual(gp.batch(omm), "2025-187")
        t = gp.ts_unix(ts, T_PASS)
        d_km = omm.at(t).position.km - sat.at(t).position.km
        self.assertLess(math.sqrt(sum(x * x for x in d_km)), 1e-3)
        self.assertEqual(doc["elements"], csv_path)


class TestDatabase(unittest.TestCase):
    def test_every_satellite_has_a_phase_and_an_epoch(self):
        db, unknown = gw.load_db()
        self.assertGreaterEqual(len(db), 13)
        self.assertEqual(db["DIGUI-79"][0], 2027)
        # Library schema 3 (11-17): theta on UTC (schema 1's -16.55 us + the 9.81 us tag offset)
        # and free of the unstretched-replica bias.
        self.assertAlmostEqual(db["DIGUI-79"][1], -6.67e-6, delta=0.2e-6)
        self.assertTrue(all(0 <= ph < 2047 for ph, *_ in db.values()))
        self.assertTrue(all(th is not None and abs(th) < 1e-3 for _, th, *_ in db.values()))
        self.assertAlmostEqual(unknown, 0.74e-6, delta=0.5e-6)

    def test_an_unmeasured_epoch_takes_the_median(self):
        ts, sat, _ = skyfield()
        records, _ = gw.build(
            [sat],
            ts,
            T_PASS - 900.0,
            T_PASS + 900.0,
            {"DIGUI-79": (2027, None)},
            theta_unknown_s=-9.01e-6,
        )
        self.assertEqual(records[0]["clk_s"], 9.01e-6)
        self.assertFalse(records[0]["theta_measured"])


if __name__ == "__main__":
    unittest.main()
