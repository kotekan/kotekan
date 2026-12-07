#!/usr/bin/env python3
"""A TLE-table record's correction (gnss_ephemeris._gw_state, _gw_clk; record key "corr").

A circular inertial orbit (CentiSpace-like: 960 km, 55 deg) is tabled in the rotating frame on
the table's 10 s grid. The corrected record must give the analytic orbit taken along_dt_s later, moved
dR_m along the radius and dN_m along the orbit normal, and seen in the rotating frame at t."""

import math
import unittest

import gnss_ephemeris as ge

W = ge.OMEGA_E["X"]
A = 6371e3 + 960e3
N = math.sqrt(3.986004418e14 / A**3)
INC = math.radians(55.0)


def inertial(t):
    u = N * t + 0.3
    cu, su, ci, si = math.cos(u), math.sin(u), math.cos(INC), math.sin(INC)
    p = (A * cu, A * su * ci, A * su * si)
    v = (-A * N * su, A * N * cu * ci, A * N * cu * si)
    return p, v


def rot(p, ang):
    c, s = math.cos(ang), math.sin(ang)
    return (p[0] * c - p[1] * s, p[0] * s + p[1] * c, p[2])


def truth(t, dt=0.0, dr=0.0, dn=0.0):
    """Rotating-frame position of the shifted, offset orbit at t."""
    p, v = inertial(t + dt)
    r = math.sqrt(sum(x * x for x in p))
    n = (p[1] * v[2] - p[2] * v[1], p[2] * v[0] - p[0] * v[2], p[0] * v[1] - p[1] * v[0])
    nn = math.sqrt(sum(x * x for x in n))
    p = tuple(p[i] + dr * p[i] / r + dn * n[i] / nn for i in range(3))
    return rot(p, -W * t)


def record(t0=1000.0, n=61, step=10.0):
    pos, vel = [], []
    for k in range(n):
        t = t0 + k * step
        p, v = inertial(t)
        vi = (v[0] + W * p[1], v[1] - W * p[0], v[2])  # v - omega x p
        pos.append(list(rot(p, -W * t)))
        vel.append(list(rot(vi, -W * t)))
    return dict(sys="X", prn=25, t0_gpst=t0, t1_gpst=t0 + (n - 1) * step, dt=step, toe_gpst=t0 + 300.0,
                clk_s=-268.98e-6, pos=pos, vel=vel)


def dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


class TestCorr(unittest.TestCase):
    def test_no_corr_is_the_grid(self):
        e = record()
        for t in (1003.0, 1297.5, 1555.1):
            self.assertLess(dist(ge._gw_state(e, t)[0], truth(t)), 0.02)
            self.assertEqual(ge._gw_state(e, t), ge._gw_grid(e, t))
            self.assertEqual(ge.sat_pos_clk(e, t)[2], -268.98e-6)

    def test_dt_is_an_inertial_shift(self):
        e = dict(record(), corr={"along_dt_s": -0.12})
        for t in (1003.0, 1297.5, 1555.1):
            p = ge._gw_state(e, t)[0]
            self.assertLess(dist(p, truth(t, dt=-0.12)), 0.02)
            # Reading the rotating grid dt later without turning it back is tens of metres off.
            self.assertGreater(dist(ge._gw_grid(e, t - 0.12)[0], truth(t, dt=-0.12)), 20.0)

    def test_dt_dr_dn(self):
        c = {"along_dt_s": 0.085, "dR_m": -252.0, "dN_m": -89.0}
        e = dict(record(), corr=c)
        for t in (1003.0, 1297.5, 1555.1):
            p, v = ge._gw_state(e, t)
            self.assertLess(dist(p, truth(t, 0.085, -252.0, -89.0)), 0.02)
            h = 0.05
            fd = tuple((a - b) / (2 * h) for a, b in zip(truth(t + h, 0.085, -252.0, -89.0),
                                                         truth(t - h, 0.085, -252.0, -89.0)))
            self.assertLess(dist(v, fd), 2e-3)

    def test_clock_line(self):
        e = dict(record(), corr={"clk_s": 0.4e-6, "clk_rate": -1.5e-9, "clk_ref_gpst": 1200.0})
        self.assertAlmostEqual(ge.sat_pos_clk(e, 1300.0)[2], -268.98e-6 + 0.4e-6 - 1.5e-9 * 100.0, delta=1e-15)
        self.assertEqual(ge._gw_state(e, 1300.0), ge._gw_grid(e, 1300.0))


if __name__ == "__main__":
    unittest.main()
