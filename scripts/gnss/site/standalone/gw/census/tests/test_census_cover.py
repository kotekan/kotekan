"""Coverage model and pass outcomes (spec 2.4-2.6) on synthetic passes."""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import census_cover as K  # noqa: E402

BEAM = dict(az_step=10, el_step=5, elevation_curve_db={"gw_1202": [None] + [0.0] * 17},
            cells=[dict(az0=100, el0=40, n=30, resid_db=-3.0)], gw_cells=[dict(az0=100, el0=40, n=60, resid_db=-6.0),
                                                                        dict(az0=200, el0=40, n=20, resid_db=-9.0)],
            horizon_el_p01={"gw_1202": [10.0] * 36, "all": [5.0] * 36})


def a_pass(n=61, el=45.0, lat=40.0, **kw):
    """A 10 min pass, every sample owned, searched, alive and with the sky alive."""
    t = 1000.0 + K.STEP_S * np.arange(n)
    p = dict(name="X", t=t, az=np.full(n, 150.0), el=np.full(n, el), lat=np.full(n, lat), own=np.ones(n, bool),
             owner=[], code=100, cs="lib", prn=101, gate=None, off_station=False, a_db=45.0, track=None, short=None,
             dets=[], foreign=[], nav=[], sky=np.array([t[0]]))
    p.update(kw)
    return p


def ctx(**kw):
    c = dict(prns={101}, alive=1000.0 + K.STEP_S * np.arange(61), beam=K.BeamModel(BEAM), thr=40.0, model_ok=True,
             cover_min_s=60.0)
    c.update(kw)
    return c


class BeamTest(unittest.TestCase):
    def test_shape(self):
        b = K.BeamModel(BEAM)
        self.assertEqual(b.shape([150.0], [45.0])[0], 0.0)
        self.assertEqual(b.shape([105.0], [42.0])[0], -6.0)  # GuoWang cell with n >= 50
        self.assertEqual(b.shape([205.0], [42.0])[0], 0.0)  # GuoWang cell under 50 rows, no all-systems cell
        self.assertEqual(b.shape([150.0], [8.0])[0], -np.inf)  # below the tracked horizon

    def test_detection_threshold(self):
        self.assertAlmostEqual(K.c_det_db(1.0), 33.98, places=2)
        snr = 1 + 0.8 * 0.002 * 10 ** (40.0 / 10)
        self.assertAlmostEqual(float(K.eta_of(snr, 40.0)), 0.8)

    def test_wilson(self):
        lo, hi = K.wilson(0, 100)
        self.assertEqual(lo, 0.0)
        self.assertTrue(0.02 < hi < 0.03)
        lo, hi = K.wilson(100, 100)
        self.assertTrue(0.97 < lo < 0.98)


class JudgeTest(unittest.TestCase):
    def test_covered_miss(self):
        r = K.judge(a_pass(), ctx())
        self.assertEqual((r["out"], r["cov_s"]), ("C", 610.0))

    def test_track_and_support(self):
        self.assertEqual(K.judge(a_pass(track={"s": 300}), ctx())["out"], "A")
        self.assertEqual(K.judge(a_pass(short={"s": 20}), ctx())["out"], "U")
        self.assertEqual(K.judge(a_pass(dets=[(1100.0, 30.0)]), ctx())["out"], "U")
        self.assertEqual(K.judge(a_pass(foreign=[{"prn": 5}]), ctx())["out"], "U")

    def test_not_covered(self):
        r = K.judge(a_pass(code=None, cs="none"), ctx())
        self.assertEqual((r["out"], r["why"]), ("N", "nocode"))
        self.assertEqual(K.judge(a_pass(code=None, cs="none", off_station=True), ctx())["why"], "off_station")
        self.assertEqual(K.judge(a_pass(cs="slot_pred"), ctx())["why"], "notabled")
        self.assertEqual(K.judge(a_pass(), ctx(prns={5}))["why"], "prn_not_searched")
        n = 61
        r = K.judge(a_pass(own=np.zeros(n, bool), owner=["Y"] * n), ctx())
        self.assertEqual(r["why"], "owned:Y")
        self.assertEqual(K.judge(a_pass(own=np.zeros(n, bool)), ctx())["why"], "notabled")
        self.assertEqual(K.judge(a_pass(), ctx(alive=np.array([0.0])))["why"], "search_down")
        self.assertEqual(K.judge(a_pass(sky=np.array([-5000.0])), ctx())["why"], "sky_dead")
        self.assertEqual(K.judge(a_pass(el=8.0), ctx())["why"], "low_el")  # under the horizon
        self.assertEqual(K.judge(a_pass(), ctx(model_ok=False))["why"], "model")
        self.assertEqual(K.judge(a_pass(moved=True), ctx())["why"], "moved_elements")
        self.assertEqual(K.judge(a_pass(moved=True, track={"s": 300}), ctx())["out"], "A")  # a track stands

    def test_search_alive_window(self):
        r = K.judge(a_pass(), ctx(alive=np.array([1000.0 + 300.0])))  # one line: +-20 s of it
        self.assertEqual(r["cov_s"], 50.0)
        self.assertEqual(r["out"], "W")

    def test_ownership_partial(self):
        own = np.zeros(61, bool)
        own[:5] = True
        r = K.judge(a_pass(own=own), ctx())
        self.assertEqual((r["out"], r["own_s"]), ("W", 50.0))

    def test_threshold(self):
        self.assertEqual(K.judge(a_pass(a_db=39.9), ctx())["why"], "low_el")
        self.assertEqual(K.judge(a_pass(a_db=40.0), ctx())["out"], "C")

    def test_gate(self):
        gate = {"kind": "declared", "lat": 59.8}
        self.assertEqual(K.judge(a_pass(lat=45.0, gate=gate), ctx())["out"], "G")
        self.assertEqual(K.judge(a_pass(lat=62.0, gate=gate), ctx())["out"], "C")
        lat = np.where(np.arange(61) < 5, 62.0, 45.0)  # 50 s north: under cover_min
        r = K.judge(a_pass(lat=lat, gate=gate), ctx())
        self.assertEqual((r["out"], r["cov_s"]), ("G", 50.0))


class GeometryTest(unittest.TestCase):
    def test_find_passes(self):
        t = np.arange(0.0, 400.0, 10.0)
        el = np.full(len(t), -5.0)
        el[5:15] = [1, 5, 9, 12, 14, 12, 9, 5, 1, 0]  # sets at t = 140: in the window
        el[20:25] = [1, 3, 5, 3, 1]  # too low
        el[35:] = 20.0  # not yet set
        geo = {7: dict(el=el)}
        self.assertEqual(K.find_passes(t, geo, 100.0, 200.0), [(7, 5, 14)])
        self.assertEqual(K.find_passes(t, geo, 150.0, 400.0), [])

    def test_geodetic_lat(self):
        a, f = 6378137.0, 1 / 298.257223563
        e2 = f * (2 - f)
        lat, h = np.radians(59.8), 1.1e6
        n = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
        p = np.array([[(n + h) * np.cos(lat), 0.0, (n * (1 - e2) + h) * np.sin(lat)]])
        self.assertAlmostEqual(float(K.geodetic_lat(p)[0]), 59.8, places=6)

    def test_unheard_segments(self):
        t = 1000.0 + K.STEP_S * np.arange(30)
        loud = np.ones(30, bool)
        segs = K.unheard_segments(t, loud, {"t0": 1100.0, "t1": 1200.0}, 60.0)
        self.assertEqual(segs, [(0, 6), (24, 29)])
        self.assertEqual(K.unheard_segments(t, loud, None, 400.0), [])


if __name__ == "__main__":
    unittest.main()
