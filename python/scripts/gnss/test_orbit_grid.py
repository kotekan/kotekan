"""The integrated orbits (SBAS, GLONASS) taken from a shared grid of whole steps.

    python3 -m test_orbit_grid

The grid must be invisible: the same record and time give the same bits whatever was asked before
and by whichever thread, close to an integration from the epoch, without a step at a grid point.
"""

import math
import random
import threading
import unittest
import warnings

import gnss_ephemeris as ge

T0 = 1450000800.0
GEO = 42164000.0


def _sbas(k=0):
    a = math.radians(-120.0 + 3.0 * k)
    return dict(
        sys="S",
        prn=20 + k,
        af0=0.0,
        af1=0.0,
        toe_gpst=T0,
        toc_gpst=T0,
        health=0,
        pos=(GEO * math.cos(a), GEO * math.sin(a), 21000.0 + k),
        vel=(1.5, -2.25, 0.75),
        acc=(0.0, 0.0, 0.0),
    )


def _glo(k=0):
    r, inc, u = 25508000.0, math.radians(64.8), math.radians(40.0 + 15.0 * k)
    v = math.sqrt(ge.MU["R"] / r)
    w = ge.OMEGA_E["R"]
    p = (
        r * math.cos(u),
        r * math.sin(u) * math.cos(inc),
        r * math.sin(u) * math.sin(inc),
    )
    q = (
        -v * math.sin(u),
        v * math.cos(u) * math.cos(inc),
        v * math.cos(u) * math.sin(inc),
    )
    return dict(
        sys="R",
        prn=1 + k,
        af0=0.0,
        af1=0.0,
        toe_gpst=T0,
        toc_gpst=T0,
        health=0,
        pos=p,
        vel=(q[0] + w * p[1], q[1] - w * p[0], q[2]),
        acc=(9.3e-7, -1.9e-6, 0.0),
    )


def _whole(deriv, s, dt, step, arg_of):
    """The same integration from the epoch in equal steps of `step` or shorter."""
    n = max(1, int(math.ceil(abs(dt) / step)))
    for i in range(n):
        s = ge._rk4(deriv, s, dt / n, arg_of((i + 0.5) * dt / n))
    return s


def _state(e, t):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f = ge.sbas_state if e["sys"] == "S" else ge.glonass_state
        p, v = f(e, t)
    return p + v


class OrbitGrid(unittest.TestCase):
    def setUp(self):
        ge._grids.clear()

    def test_glonass_against_integration_from_the_epoch(self):
        # The limits are the error of the 60-s step itself (3.6 mm at 1.5 h, 29 mm at 11 h).
        e = _glo()
        for dt in (0.0, 0.07, 59.9, 60.0, 61.0, -60.0, -733.3, 899.0, 5400.5, 40000.0):
            a = _state(e, T0 + dt)
            b = _whole(
                ge._glonass_deriv, e["pos"] + e["vel"], dt, 20.0, lambda tau: e["acc"]
            )
            lim = 1e-3 if abs(dt) < 1000.0 else 5e-3 if dt < 6000.0 else 0.04
            self.assertLess(math.dist(a[:3], b[:3]), lim, dt)
            self.assertLess(math.dist(a[3:], b[3:]), 2e-4 * lim * 10, dt)

    def test_same_bits_whatever_was_asked_before(self):
        ts = [
            T0 + x
            for x in (0.0, 1.0, 59.999, 60.0, 60.001, 3599.93, 7200.0, 86000.0, -1800.5)
        ]
        for e in (_sbas(), _glo()):
            fresh = []
            for t in ts:
                ge._grids.clear()
                fresh.append(_state(e, t))
            rnd = random.Random(1)
            for _ in range(5):
                order = list(range(len(ts)))
                rnd.shuffle(order)
                ge._grids.clear()
                for i in order:
                    self.assertEqual(_state(e, ts[i]), fresh[i])

    def test_no_step_at_a_grid_point(self):
        for e in (_sbas(), _glo()):
            for k in (1, 7, 120):
                a, b = _state(e, T0 + 60.0 * k - 1e-6), _state(e, T0 + 60.0 * k + 1e-6)
                self.assertLess(
                    math.dist(a[:3], b[:3]), 0.02
                )  # 2e-6 s of at most 4 km/s
                self.assertLess(math.dist(a[3:], b[3:]), 1e-5)

    def test_a_second_call_makes_one_step(self):
        e, n = _sbas(), [0]
        _state(e, T0 + 80000.0)
        old = ge._perturbed_deriv

        def counted(s, bodies):
            n[0] += 1
            return old(s, bodies)

        ge._perturbed_deriv = counted
        try:
            _state(e, T0 + 80002.0)
        finally:
            ge._perturbed_deriv = old
        self.assertEqual(n[0], 4)

    def test_threads_get_the_same_bits(self):
        recs = [_sbas(k) for k in range(4)] + [_glo(k) for k in range(4)]
        ts = [T0 + 37.5 * i for i in range(200)]
        want = {}
        for i, e in enumerate(recs):
            for t in ts:
                want[i, t] = _state(e, t)
        ge._grids.clear()
        bad, go = [], threading.Barrier(8)

        def work(seed):
            jobs = list(want)
            random.Random(seed).shuffle(jobs)
            go.wait()
            bad.extend(j for j in jobs if _state(recs[j[0]], j[1]) != want[j])

        # warnings.catch_warnings is not for threads: silence once out here
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            threads = [threading.Thread(target=work, args=(k,)) for k in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        self.assertEqual(bad, [])

    def test_a_changed_record_is_another_record(self):
        e = _glo()
        a = _state(e, T0 + 600.0)
        self.assertNotEqual(a, _state(dict(e, acc=(0.0, 0.0, 0.0)), T0 + 600.0))
        self.assertNotEqual(a, _state(dict(e, toe_gpst=T0 + 30.0), T0 + 600.0))
        self.assertEqual(a, _state(dict(e), T0 + 600.0))

    def test_the_grids_are_bounded(self):
        for k in range(ge._GRIDS_MAX + 40):
            _state(dict(_glo(), pos=(25508000.0 + k, 0.0, 0.0)), T0 + 61.0)
        self.assertEqual(len(ge._grids), ge._GRIDS_MAX)

    def test_a_time_far_off_keeps_no_more_states(self):
        old = ge._GRID_STEPS
        for e in (_sbas(), _glo()):
            want = [_state(e, T0 + dt) for dt in (1230.0, -4000.5)]
            ge._grids.clear()
            ge._GRID_STEPS = 10
            try:
                got = [_state(e, T0 + dt) for dt in (1230.0, -4000.5)]
            finally:
                ge._GRID_STEPS = old
            self.assertEqual(got, want)
            self.assertTrue(all(len(g.states) == 11 for g in ge._grids.values()))


if __name__ == "__main__":
    unittest.main()
