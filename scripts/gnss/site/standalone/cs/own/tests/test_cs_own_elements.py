#!/usr/bin/env python3
"""cs_orbit_fit and cs_own_elements on made-up passes: a satellite with a burn, one without, rows as
the two receivers write them. python -I -B tests/test_cs_own_elements.py"""
import csv
import json
import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import cs_elements_fetch as fetch  # noqa: E402
import cs_orbit_fit as cf  # noqa: E402
import cs_own_elements as own  # noqa: E402

T0 = 1798000000.0  # the catalogue sets' epoch
COLS = "OBJECT_NAME,OBJECT_ID,EPOCH,MEAN_MOTION,ECCENTRICITY,INCLINATION,RA_OF_ASC_NODE,ARG_OF_PERICENTER,MEAN_ANOMALY,EPHEMERIS_TYPE,CLASSIFICATION_TYPE,NORAD_CAT_ID,ELEMENT_SET_NO,REV_AT_EPOCH,BSTAR,MEAN_MOTION_DOT,MEAN_MOTION_DDOT".split(",")
CHORD0 = 1797900000


def site(lat=0.8, lon=0.3):
    r = 6371e3
    up = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    return cf.Site(r * up, up)


def row(norad=69001, m=10.0, epoch=T0, n=13.8064):
    v = ["TEST %d" % norad, "2026-001A", own.omm_epoch(epoch), n, 0.001, 55.0, 120.0, 30.0, m, 0, "U", norad, 999, 1, 0.0, 0, 0]
    return dict(zip(COLS, map(str, v)))


def burn(s, t, dn):
    x = cf.at(s, t)
    x[0] += dn
    return cf.build(s, x, t)


def truth(s, new, tb):
    return lambda t: s if t < tb else new


def up_times(st, sat_at, t0, t1, el=15.0):
    t = np.arange(t0, t1, 2.0)
    e = np.array([st.elevation(sat_at(u[0]), u) for u in np.array_split(t, len(t) // 30)], dtype=object)
    return t[np.concatenate(list(e)).astype(float) > el]


def make_passes(st, sat_at, t0, t1, seed=1, wild=0.03):
    rng = np.random.RandomState(seed)
    t = up_times(st, sat_at, t0, t1)
    out = []
    for k in np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) > 600) + 1):
        if len(k) < 60:
            continue
        u = t[k]
        d = st.doppler(sat_at(u[0]), u) - 1.0 + 0.25 * rng.randn(len(u))
        bad = rng.rand(len(u)) < wild
        d[bad] += rng.uniform(-20, 20, bad.sum())
        out.append(cf.Pass(u, d + own.FOLD_HZ * rng.randint(-2, 3), own.FOLD_HZ, "chord"))
    return out


class FitTest(unittest.TestCase):
    def setUp(self):
        self.st, self.s = site(), cf.from_omm(row())

    def test_elements_move_with_time(self):
        for h in (0, 5, 30):
            t = T0 + 3600 * h
            b = cf.build(self.s, cf.at(self.s, t), t)
            u = t + np.arange(0, 7200, 600.0)
            a = self.s.sgp4_array(np.full(len(u), cf.JD_UNIX), u / 86400)[1]
            self.assertLess(np.linalg.norm(a - b.sgp4_array(np.full(len(u), cf.JD_UNIX), u / 86400)[1], axis=1).max(), 0.3)

    def test_quiet_satellite_stays_on_the_catalogue(self):
        P = make_passes(self.st, lambda t: self.s, T0, T0 + 86400)
        self.assertGreater(len(P), 3)
        for p in P:
            kind, miss = cf.judge(self.st, self.s, p)
            self.assertEqual(kind, "on")
            self.assertLess(abs(miss), 0.1)
        self.assertEqual(cf.decide(self.st, self.s, None, P, P[-1].t[-1]), (None, "catalogue on the orbit"))

    def test_burn_is_found_and_the_next_pass_predicted(self):
        for dn in (0.00056, 0.003, -0.0117):
            t = np.arange(T0, T0 + 86400, 60.0)
            seen = t[self.st.elevation(self.s, t) > 15]
            tb = seen[np.flatnonzero(np.diff(seen) > 3000)[1]] + 1500.0  # between two passes
            new = burn(self.s, tb, dn)
            P = make_passes(self.st, truth(self.s, new, tb), T0, T0 + 2 * 86400)
            after = [i for i, p in enumerate(P) if p.t[0] > tb]
            o, n_own = None, 0
            for i in after[:6]:
                if o is not None:
                    n_own += 1
                    # the first fit may lean on a pass from just before the burn
                    miss = abs(cf.shift_s(o["sat"], new, P[i].mid))
                    self.assertLess(miss, 0.5 if n_own == 1 else 0.1, "dn %g pass %d" % (dn, i))
                o, why = cf.decide(self.st, self.s, o, P[: i + 1], P[i].t[-1])
            self.assertIsNotNone(o, "dn %g: %s" % (dn, why))
            self.assertGreaterEqual(n_own, 2, "dn %g" % dn)
            self.assertAlmostEqual(o["dn"], dn, delta=0.00012)
            self.assertGreater(o["first"], tb)

    def test_no_verdict_is_not_called_the_orbit(self):
        far = cf.build(self.s, cf.at(self.s, T0) + np.array([0, 0, 0, 0, 0, 0.3]), T0)  # 5 min ahead
        P = make_passes(self.st, lambda t: self.s, T0, T0 + 40000)
        o, why = cf.decide(self.st, far, None, P, P[-1].t[-1])
        self.assertIsNone(o)
        self.assertNotIn("on the orbit", why)

    def test_catalogue_takes_over_when_it_is_on_the_orbit_again(self):
        tb = T0 + 40000.0
        new = burn(self.s, tb, 0.002)
        P = make_passes(self.st, truth(self.s, new, tb), T0, T0 + 2 * 86400)
        o, _ = cf.decide(self.st, self.s, None, P, P[-1].t[-1])
        self.assertIsNotNone(o)
        # a later set of the catalogue from before the burn: ours stays, on the passes already seen
        t1 = P[-1].t[-1] + 5000
        self.assertIsNotNone(cf.decide(self.st, cf.build(self.s, cf.at(self.s, t1), t1), o, P, t1)[0])
        # one that has the new orbit
        self.assertEqual(cf.decide(self.st, cf.build(new, cf.at(new, t1), t1), o, P, t1), (None, "catalogue on the orbit"))

    def test_a_set_nobody_can_check_is_dropped(self):
        o = dict(sat=self.s, checked=T0)
        self.assertIs(cf.decide(self.st, self.s, o, [], T0 + cf.MAX_AGE_S - 1)[0], o)
        self.assertIsNone(cf.decide(self.st, self.s, o, [], T0 + cf.MAX_AGE_S + 1)[0])


def write_rows(path, src, prn, st, sat_at, t0, t1, seed=2):
    """cs_1176 rows of one code as the receivers write them: labels late by 20-40 ms, the phase
    accumulated from the arc's first hop."""
    rng, S = np.random.RandomState(seed), own.SOURCES[src]
    hop0 = CHORD0 if src == "chord" else S["hop0"]
    step = 2.0 if src == "chord" else 1.0
    t = up_times(st, sat_at, t0, t1)
    n = 0
    with open(path, "a") as f:
        for arc, k in enumerate(np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) > 600) + 1)):
            if len(k) < 60:
                continue
            h = np.round((np.arange(t[k[0]], t[k[-1]], step) - hop0) * S["hz"])
            sat = sat_at(t[k[0]])
            rho = st._look(sat, hop0 + h / S["hz"])[0]
            ph = S["base"] * ((h - h[0]) / S["hz"]) - (rho - rho[0]) * cf.FC / cf.C + 0.02 * rng.randn(len(h))
            for hh, pp in zip(h, ph):
                r = dict(t=round(hop0 + hh / S["hz"] + rng.choice([0.021, 0.042]) * (src == "chord"), 3), prn=prn, noise_probe=False, s4_raw=0.2, rec_hop=int(hh))
                r.update(dict(fadr_hop=int(hh), fadr_cycles=pp, fadr_arc=arc, fadr_hop0=int(h[0])) if src == "chord" else dict(adr_cycles=pp, adr_arc=arc))
                f.write(json.dumps(r) + "\n")
                n += 1
            f.write(json.dumps(dict(t=1.0, prn=prn, s4_raw=0.8)) + "\n")
    return n


class RunTest(unittest.TestCase):
    """The program on two satellites that share a code: one burns, the other does not."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d, self.st = self.tmp.name, site()
        for n in ("cache", "chord", "site"):
            os.makedirs(os.path.join(self.d, n))
        self.cat = {69001: row(69001, 10.0), 69002: row(69002, 200.0)}
        self.write_cat("20261222T000000Z")
        with open(self.p("db.json"), "w") as f:
            json.dump({"satellites": {"G %d P1" % n: {"g2_phase": 24, "norad": n} for n in self.cat}}, f)
        self.s = {n: cf.from_omm(r) for n, r in self.cat.items()}
        self.tb = T0 + 30000.0
        self.new = burn(self.s[69001], self.tb, 0.0009)

    def tearDown(self):
        self.tmp.cleanup()

    def p(self, *a):
        return os.path.join(self.d, *a)

    def text(self):
        with open(self.p("cache", "own_elements.csv")) as f:
            return f.read()

    def write_cat(self, stamp):
        with open(self.p("cache", "gp_centispace_%s.csv" % stamp), "w") as f:
            w = csv.DictWriter(f, COLS, lineterminator="\n")
            w.writeheader()
            w.writerows(self.cat.values())

    def run_at(self, now):
        ap = type("A", (), dict(db=self.p("db.json"), out=self.p("cache", "own_elements.csv"), state=self.p("state"), cache_dir=self.p("cache"), rows=[("chord", self.p("chord")), ("site", self.p("site"))], back_h=60.0, dry_run=False))
        return own.run(ap, self.st, now, lambda m: None)

    def day(self, t):
        import time

        return time.strftime("%Y%m%d", time.gmtime(t))

    def test_the_burn_reaches_the_tle_file_and_leaves_it_again(self):
        t_end = T0 + 30 * 3600.0
        for src in ("chord", "site"):
            path = self.p(src, "cs_1176_%s.jsonl" % self.day(t_end))
            self.assertGreater(write_rows(path, src, 25, self.st, truth(self.s[69001], self.new, self.tb), T0, t_end), 500)
            write_rows(path, src, 25, self.st, lambda t: self.s[69002], T0, t_end, 5)
        now = t_end + 900.0
        while max(self.st.elevation(x, [now])[0] for x in (self.new, self.s[69001], self.s[69002])) > -2:
            now += 300.0
        status, ev, keep = self.run_at(now)
        self.assertEqual(sorted(keep), ["69001"], status)
        self.assertEqual([(e["norad"], e["kind"]) for e in ev], [(69001, "fitted")])
        got = cf.from_omm(keep["69001"]["omm"])
        for h in (0, 3, 6):
            self.assertLess(abs(cf.shift_s(got, self.new, now + 3600 * h)), 0.1)
        # the fetch puts it in place of the catalogue's, and only that one
        rows = fetch.merge_own(self.cat, self.p("cache", "own_elements.csv"))
        self.assertEqual([n for n in rows if rows[n] is not self.cat[n]], [69001])
        self.assertEqual(rows[69001]["ELEMENT_SET_NO"], "0")
        self.assertEqual(len(fetch.tle_lines(rows[69001])[0]), 69)
        # nothing new: nothing changes
        before = self.text()
        _, ev, keep = self.run_at(now + 600)
        self.assertEqual((ev, sorted(keep)), ([], ["69001"]))
        self.assertEqual(self.text(), before)
        # the catalogue's next set still has the old orbit: ours stays, with the later epoch
        t1 = now + 1200
        self.cat[69001] = own.omm_row(self.cat[69001], self.s[69001], t1)
        self.write_cat("20261224T000000Z")
        _, ev, keep = self.run_at(now + 1300)
        self.assertEqual((ev, sorted(keep)), ([], ["69001"]))
        self.assertGreater(keep["69001"]["omm"]["EPOCH"], self.cat[69001]["EPOCH"])
        # and then the new one: ours goes
        self.cat[69001] = own.omm_row(self.cat[69001], self.new, t1 + 60)
        self.write_cat("20261225T000000Z")
        _, ev, keep = self.run_at(now + 1400)
        self.assertEqual(([e["kind"] for e in ev], keep), (["dropped"], {}))
        # the line says how both sets did
        self.assertEqual({k for k, _ in ev[0]["catalogue"] + ev[0]["ours"]}, {"on"})
        self.assertIn("ours_epoch", ev[0])
        self.assertEqual(self.text().count("\n"), 1)

    def test_the_tle_file(self):
        """cs_elements_fetch.py end to end: our row under both catalogue numbers, marked by set number 0."""
        with open(self.p("cache", "own_elements.csv"), "w") as f:
            w = csv.DictWriter(f, COLS, lineterminator="\n")
            w.writeheader()
            w.writerow(own.omm_row(self.cat[69001], self.new, self.tb))
        with open(self.p("db.json"), "w") as f:
            json.dump({"satellites": {"G %d %s" % (n, c): {"g2_phase": 24, "norad": n} for n in self.cat for c in ("P1", "P2")}}, f)
        argv, sys.argv = sys.argv, ["x", "--db", self.p("db.json"), "--out", self.p("cs.tle"), "--cache-dir", self.p("cache"), "--min-age-s", "1e9"]
        try:
            self.assertEqual(fetch.main(), 0)
        finally:
            sys.argv = argv
        with open(self.p("cs.tle")) as f:
            l = f.read().splitlines()
        self.assertEqual(l[0::3], ["G 69001 P1", "G 69001 P2", "G 69002 P1", "G 69002 P2"])
        sets = [cf.Satrec.twoline2rv(a, b) for a, b in zip(l[1::3], l[2::3])]
        self.assertEqual([(x.satnum, x.elnum) for x in sets], [(69001, 0), (79001, 0), (69002, 999), (79002, 999)])
        for x in sets[:2]:
            self.assertLess(abs(cf.shift_s(x, self.new, self.tb + 7200)), 0.005)

    def test_a_broken_file_changes_nothing(self):
        with open(self.p("own.csv"), "w") as f:
            f.write("NORAD_CAT_ID,EPOCH\n69001,2027-01-01T00:00:00\n")
        self.assertEqual(fetch.merge_own(self.cat, self.p("own.csv")), self.cat)
        self.assertEqual(fetch.merge_own(self.cat, self.p("none.csv")), self.cat)

    def test_an_older_row_of_ours_gives_way(self):
        with open(self.p("own.csv"), "w") as f:
            w = csv.DictWriter(f, COLS, lineterminator="\n")
            w.writeheader()
            w.writerow(own.omm_row(self.cat[69001], self.new, T0 - 60))
        self.assertIs(fetch.merge_own(self.cat, self.p("own.csv"))[69001], self.cat[69001])


if __name__ == "__main__":
    unittest.main()
