"""code_discover.py on fixtures: a made-up site (not the receiver's), six GuoWang and four CentiSpace
objects of CelesTrak's 12-12 sets, and FakeStage, which serves get_pass and get_detections the way
GnssChannelizedSearch does for whatever transmitters a test puts in the sky.

    python3 -I -B -m unittest discover -s tests      (from scripts/gnss/site/standalone/discover)
"""
import datetime
import json
import math
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import code_discover as D  # noqa: E402

FIX = os.path.join(HERE, "fixtures")
SITE = "45.0,10.0,100.0"  # made up
T_GW = 1797136240.0  # DIGUI-126 (uncoded in the fixture library) rises through 53 deg to 89 deg
T_CS = 1797124660.0  # CENTISPACE-1 GROUP 05 OBJECT D (not in the fixture cs_db) at 40 deg, to 73 deg
DIGUI_126, DIGUI_166, DIGUI_49, DIGUI_214 = 67066, 68658, 65106, 100973
CS_A, CS_D = 69582, 69585


class FakeStage:
    """GnssChannelizedSearch as the daemon sees it: set_prns stages a map applied at the next pass,
    a hint for a staged PRN takes its slot with the swap, get_pass and get_detections serve the last
    pass. Transmitters: {prn: (catnum, dt_s, hz, snr, cp)}, the object's SGP4 Doppler at t + dt_s
    plus hz. noise_once: {prn: (snr, catnum, hz)}, one hit no transmitter makes, the first time
    the PRN is hinted, at the object's Doppler plus hz."""

    def __init__(self, fam, cat, windows=5, threshold=6.6, cells_per_bin=61440, seed=1):
        self.fam, self.cat = fam, cat
        self.map = list(range(1952, 2016)) if fam == "gw" else list(range(1100, 1164))
        self.pending, self.hints, self.staged = None, {}, {}
        self.tx, self.noise_once = {}, {}
        self.windows, self.threshold, self.cells = windows, threshold, cells_per_bin
        self.n, self.last, self.dets = 0, {"pass": 0}, []
        self.rng = np.random.default_rng(seed)
        self.posts = 0

    def set_prns(self, prns):
        assert len(prns) == 64 and len(set(prns)) == 64, prns
        self.posts += 1
        self.pending = list(prns) if prns != self.map else None
        self.staged = {k: v for k, v in self.staged.items() if k in prns}

    def set_hints(self, hints):
        for h in hints:
            if h["prn"] in self.map:
                self.hints[h["prn"]] = (h["doppler_hz"], h["margin_hz"])
            elif self.pending and h["prn"] in self.pending:
                self.staged[h["prn"]] = (h["doppler_hz"], h["margin_hz"])

    def get_pass(self):
        return self.last

    def get_detections(self):
        return self.dets

    def truth(self, prn, t):
        catnum, dt, hz, snr, cp = self.tx[prn]
        i = self.cat.by_cat[catnum]
        el, dop = self.cat.sky.curve(i, [t + dt])
        return el[0], dop[0] + hz, snr, cp

    def run_pass(self, t):
        if self.pending:
            for i, prn in enumerate(self.pending):
                if prn != self.map[i]:
                    self.hints.pop(self.map[i], None)
                    if prn in self.staged:
                        self.hints[prn] = self.staged[prn]
            self.map, self.pending, self.staged = self.pending, None, {}
        self.n += 1
        step = D.FAMILIES[self.fam]["step"]
        slots, dets = [], []
        for prn in self.map:
            h = self.hints.get(prn)
            s = dict(prn=prn, hinted=h is not None, bins=0, snr=0.0, doppler_hz=0.0, detected=False)
            if h:
                s["bins"] = int(2 * h[1] / step) + 1
                s["snr"] = float(self.rng.uniform(1.5, 0.8 * self.threshold))
                s["doppler_hz"] = float(h[0] + self.rng.uniform(-h[1], h[1]))
                cp = float(self.rng.uniform(0, 2046))
                if prn in self.tx:
                    el, dop, snr, cp0 = self.truth(prn, t)
                    if el > 0 and abs(dop - h[0]) <= h[1]:
                        s["snr"], s["doppler_hz"], cp = snr, dop + float(self.rng.normal(0, 40)), cp0
                if prn in self.noise_once:
                    snr, catnum, hz = self.noise_once.pop(prn)
                    s["snr"] = snr
                    s["doppler_hz"] = float(self.cat.sky.curve(self.cat.by_cat[catnum], [t])[1][0]) + hz
                if s["snr"] >= self.threshold:
                    s["detected"] = True
                    dets.append(dict(prn=prn, doppler_hz=s["doppler_hz"], snr=s["snr"], ref_hop=self.n * 1000,
                                     code_phase_chips=0.0, code_phase_at_ref_chips=cp, long_code_chips=2046.0))
            slots.append(s)
        self.last = dict(ref_hop=self.n * 1000, unix_done=t + 1.0, ms=1000.0, windows=self.windows,
                         threshold=self.threshold, ceiling=4.6, cells_per_bin=self.cells, alignments=1, slots=slots)
        self.last["pass"] = self.n
        self.dets = dets


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="code_discover_test_")
        self.cs_db = os.path.join(self.tmp, "cs_db.json")
        shutil.copy(os.path.join(FIX, "cs_db.json"), self.cs_db)
        self.inbox = os.path.join(self.tmp, "inbox")
        self.out = os.path.join(self.tmp, "out")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def args(self, families, *extra):
        return D.parse_args(["--site", SITE, "--families", families, "--gw-cache", os.path.join(FIX, "gw"),
                             "--cs-cache", os.path.join(FIX, "cs"), "--gw-db", os.path.join(FIX, "guowang_1202_db.json"),
                             "--cs-db", self.cs_db, "--out-dir", self.out, "--census-inbox", self.inbox] + list(extra))

    def daemon(self, families, t0, *extra, **stage_kw):
        a = self.args(families, *extra)
        clock = [t0]
        cats = {"gw": D.load_gw(D.newest(os.path.join(FIX, "gw", "*.csv")), a.gw_db, a.site),
                "cs": D.load_cs(D.newest(os.path.join(FIX, "cs", "*.csv")), a.cs_db, a.site)}
        kw = dict(gw=dict(), cs=dict(windows=16, threshold=3.4, cells_per_bin=30720))
        stages = {f: FakeStage(f, cats[f], **{**kw[f], **stage_kw}) for f in a.families}
        d = D.Daemon(a, stages=stages, clock=lambda: clock[0])
        return d, stages, clock

    def drive(self, d, stages, clock, t0, n_passes):
        t = t0
        for _ in range(n_passes):
            for st in stages.values():
                st.run_pass(t)
            clock[0] = t + 1.5
            d.step()
            t += 2.0
        return t

    def records(self, kind=None):
        p = os.path.join(self.out, "discoveries.jsonl")
        if not os.path.exists(p):
            return []
        with open(p) as fh:
            rows = [json.loads(ln) for ln in fh]
        return [r for r in rows if kind is None or r["kind"] == kind]


class TestSky(unittest.TestCase):
    def test_matches_skyfield(self):
        from skyfield.api import EarthSatellite, load, wgs84

        site = (45.0, 10.0, 100.0)
        cat = D.load_gw(D.newest(os.path.join(FIX, "gw", "*.csv")), os.path.join(FIX, "guowang_1202_db.json"), site)
        ts = load.timescale(builtin=True)
        topos = wgs84.latlon(site[0], site[1], elevation_m=site[2])
        t = T_GW + 100.0
        el, dop = cat.sky.look(t)
        tt = ts.from_datetime(datetime.datetime.fromtimestamp(t, datetime.timezone.utc))
        for i, o in enumerate(cat.objs):
            sat = EarthSatellite.from_satrec(o["rec"], ts)
            alt, _, _, _, _, rr = (sat - topos).at(tt).frame_latlon_and_rates(topos)
            self.assertAlmostEqual(el[i], alt.degrees, delta=0.01)
            self.assertAlmostEqual(dop[i], -rr.km_per_s * 1e3 / D.C_LIGHT * 1202.025e6, delta=2.0)


class TestChance(unittest.TestCase):
    def test_cell_tail_is_the_gamma_sf(self):
        from scipy.stats import gamma

        self.assertAlmostEqual(D.cell_tail(1, 5.0), math.exp(-5.0), places=12)
        for k, thr in ((5, 6.6), (16, 3.4), (50, 3.0)):
            self.assertAlmostEqual(D.cell_tail(k, thr) / gamma.sf(k * thr, k), 1.0, places=6)

    def test_rule(self):
        gp = dict(windows=5, threshold=6.6, cells_per_bin=61440, alignments=1)
        c = D.chance(gp, 250.0, 2000.0, 500.0, 3, 2)
        q = D.cell_tail(5, 6.6)
        self.assertAlmostEqual(c["p_hit"], -math.expm1(17 * 61440 * math.log1p(-q)), places=15)
        p = c["p_recheck"]
        self.assertAlmostEqual(c["p_rule"], 3 * p * p * (1 - p) + p ** 3, places=20)
        self.assertLess(c["per_sweep"], 1.0)  # the stage threshold: ~0.5 noise hits a sweep
        self.assertLess(c["per_sweep_rule"], 1e-6)
        two = D.chance(gp, 250.0, 2000.0, 500.0, 3, 2, n_models=2)
        self.assertGreater(two["p_rule"], c["p_rule"])
        self.assertLess(D.chance(gp, 250.0, 2000.0, 500.0, 3, 3)["p_rule"], c["p_rule"])

    def test_monte_carlo(self):
        # the largest of n Gamma(k)/k cells clears thr as p_any says (k 4, thr 2.5, n 200)
        rng = np.random.default_rng(3)
        x = rng.gamma(4, 1.0, size=(20000, 200)).max(axis=1) / 4.0
        self.assertAlmostEqual((x > 2.5).mean(), D.p_any(D.cell_tail(4, 2.5), 200), delta=0.02)


class TestTargetsAttribution(Base):
    def fam(self, t):
        d, stages, clock = self.daemon("gw", t)
        d.reload(t)
        return d.fams["gw"]

    def test_targets_uncoded_least_recently_swept_first(self):
        f = self.fam(T_GW)
        view = f.look(T_GW)
        names = [f.cat.obj(c)["name"] for c in f.eligible(T_GW, view)]
        self.assertEqual(names, ["DIGUI-126", "DIGUI-214", "DIGUI-242"])  # 53, 44, 31 deg; DIGUI-166 is coded
        f.st["last_swept"].update({str(DIGUI_126): T_GW - 1000, str(DIGUI_214): T_GW - 2000})
        names = [f.cat.obj(c)["name"] for c in f.eligible(T_GW, view)]
        self.assertEqual(names, ["DIGUI-242", "DIGUI-214", "DIGUI-126"])
        f.st["last_swept"][str(DIGUI_126)] = T_GW - 10
        f.st["found"][str(DIGUI_214)] = dict(codes=[5], t=T_GW, action="census")
        self.assertEqual([f.cat.obj(c)["name"] for c in f.eligible(T_GW, view)], ["DIGUI-242"])
        f.a.el_min = 60.0
        self.assertEqual(f.eligible(T_GW, view), [])

    def test_found_object_is_a_target_again(self):
        """An object found but still uncoded in its library is swept again after --found-keep-s."""
        d, stages, clock = self.daemon("gw", T_GW)
        d.reload(T_GW)
        f = d.fams["gw"]
        f.st["found"][str(DIGUI_126)] = dict(codes=[5], t=T_GW - 13 * 3600.0, action="census")
        f.st["found"][str(DIGUI_214)] = dict(codes=[5], t=T_GW - 11 * 3600.0, action="census")
        d.save(T_GW)
        names = [f.cat.obj(c)["name"] for c in f.eligible(T_GW, f.look(T_GW))]
        self.assertEqual(names, ["DIGUI-126", "DIGUI-242"])

    def test_attribution(self):
        f = self.fam(T_GW)
        view = f.look(T_GW)
        d126, d166, d49 = (float(view[c][1]) for c in (DIGUI_126, DIGUI_166, DIGUI_49))
        self.assertLess(abs(d166 - d126), 2500)  # DIGUI-166 (code 556) is 1.2 kHz from DIGUI-126
        # the owner of 556 at its Doppler: known, even nearer DIGUI-126's prediction
        self.assertEqual(f.attribute(556, d126 + 100, view), ("known", DIGUI_166))
        # another code near DIGUI-126: a candidate even though the nearby DIGUI-166 is coded
        self.assertEqual(f.attribute(777, d126 + 100, view), ("candidate", DIGUI_126))
        # 1375 is DIGUI-49's: a candidate for DIGUI-126 when DIGUI-49 is far in Doppler
        self.assertGreater(abs(d49 - d126), 2500)
        self.assertEqual(f.attribute(1375, d126, view), ("candidate", DIGUI_126))
        # a coded satellite on another code, nearest: other
        self.assertEqual(f.attribute(777, d166 + 50, view)[0], "other")
        self.assertEqual(f.attribute(777, 39000.0, view), ("none", None))
        # the owner silent: its code is a candidate, unless a transmitting owner is near too
        f.cat.obj(DIGUI_166)["silent"] = True
        self.assertEqual(f.attribute(556, d166, view), ("candidate", DIGUI_166))
        f.cat.obj(DIGUI_126)["codes"] = [556]
        self.assertEqual(f.attribute(556, d166, view), ("known", DIGUI_126))

    def test_shift_inverts_the_doppler_curve(self):
        f = self.fam(T_GW)
        i = f.cat.by_cat[DIGUI_126]
        dop_true = float(f.cat.sky.curve(i, [T_GW + 4.0])[1][0])
        self.assertAlmostEqual(f.shift(i, T_GW, dop_true), 4.0, delta=0.05)
        self.assertIsNone(f.shift(i, T_GW, 45000.0))  # beyond the curve: a constant offset only


class TestElements(Base):
    """The census's sets of 2026-12-22 (../gw/census/tests/fixtures/omm_moved): DIGUI-226 and
    DIGUI-133 in a manoeuvre, DIGUI-125 quiet."""

    MOVED = os.path.join(HERE, "..", "..", "gw", "census", "tests", "fixtures", "omm_moved")

    def test_a_set_far_from_the_one_before_it(self):
        a = self.args("gw")
        cat = D.load_gw(os.path.join(self.MOVED, "gp_hulianwang_20261222T123807Z.csv"), a.gw_db, a.site)
        o = {x["name"]: x for x in cat.objs}
        now = D.fetch_unix(cat.omm_path)
        self.assertAlmostEqual(o["DIGUI-226"]["moved_km"], 892.0, delta=3.0)
        self.assertLess(o["DIGUI-125"]["moved_km"], 1.0)
        self.assertEqual([D.element_doubt(o[n], now) for n in ("DIGUI-226", "DIGUI-133", "DIGUI-125")],
                         ["moved", "moved", None])
        self.assertEqual(D.element_doubt(o["DIGUI-125"], o["DIGUI-125"]["epoch"] + D.ELEM_STALE_S + 60.0), "stale")
        first = D.load_gw(os.path.join(self.MOVED, "gp_hulianwang_20261222T062805Z.csv"), a.gw_db, a.site)
        self.assertEqual([x["moved_km"] for x in first.objs], [None] * 3)  # no set before it in the cache

    def test_a_sweep_at_such_elements_is_no_negative(self):
        d, stages, clock = self.daemon("gw", T_GW)
        self.drive(d, stages, clock, T_GW, 1)
        fam = d.fams["gw"]
        o = fam.cat.obj(DIGUI_126)
        for epoch, km in ((T_GW, None), (T_GW, 900.0), (T_GW - D.ELEM_STALE_S - 60.0, 0.1)):
            o.update(epoch=epoch, moved_km=km)
            fam.st["target"] = DIGUI_126
            fam.st["progress"][str(DIGUI_126)] = dict(cursor=1, tried=D.N_CODES, best=None, t0=T_GW, t_last=T_GW, cands=0)
            fam.end_sweep(T_GW + 60.0, "done")
        got = [(r["negative"], r.get("elements")) for r in self.records("sweep") if r["catnum"] == DIGUI_126]
        self.assertEqual(got[-3:], [(True, None), (False, "moved"), (False, "stale")])


class TestRule(Base):
    def cand(self, f, results):
        return dict(id=1, catnum=DIGUI_126, name="DIGUI-126", code=777, t_hit=T_GW, dop_hit=0.0, snr_hit=9.0,
                    pred_hit=0.0, offset_hz=0.0, dt_shift=None, status="open", t_status=T_GW, source="t",
                    results=[[T_GW + 60 * (k + 1), ok, 9.0, 0, 0, None] for k, ok in enumerate(results)],
                    chance=dict(p_rule=1e-12, per_sweep_rule=1e-9))

    def judge(self, results):
        d, stages, clock = self.daemon("gw", T_GW)
        d.reload(T_GW)
        f = d.fams["gw"]
        c = self.cand(f, results)
        f.st["cands"].append(c)
        f.judge(T_GW + 300, c)
        # a GuoWang code confirmed for the first time is kept for its repeat
        return {"once": "confirmed"}.get(c["status"], c["status"])

    def test_two_of_three(self):
        self.assertEqual(self.judge([True, True]), "confirmed")
        self.assertFalse(os.path.exists(self.inbox))  # not in the census inbox before it repeats
        self.assertEqual(self.judge([True, False, True]), "confirmed")
        self.assertEqual(self.judge([False, False]), "rejected")
        self.assertEqual(self.judge([True, False, False]), "rejected")
        self.assertEqual(self.judge([True]), "open")
        self.assertEqual(self.judge([False, True]), "open")


class TestCsDb(Base):
    def test_apply_and_refuse(self):
        ok, why = D.cs_apply(self.cs_db, CS_D, "CS05", 1458, 231, T_CS)
        self.assertTrue(ok, why)
        db = load(self.cs_db)["satellites"]
        self.assertEqual(db["CS05 69585 P1"], {"g2_phase": 1457, "norad": CS_D})
        self.assertEqual(db["CS05 69585 P2"], {"g2_phase": 230, "norad": CS_D})
        self.assertIn("CS05 69582 P1", db)
        bak = self.cs_db + ".bak_%s_discover" % datetime.datetime.fromtimestamp(T_CS, datetime.timezone.utc).strftime("%Y%m%d")
        self.assertTrue(os.path.exists(bak))
        with open(bak) as fh:
            self.assertNotIn("69585", fh.read())
        self.assertFalse(D.cs_apply(self.cs_db, CS_D, "CS05", 900, 901, T_CS)[0])  # already there
        self.assertFalse(D.cs_apply(self.cs_db, 69999, "CS05", 25, 902, T_CS)[0])  # 25 is 69582's pilot
        pilots, pairs = read_pairs(self.cs_db)
        self.assertEqual(pairs[1458], 231)

    def test_single_then_its_data_code(self):
        ok, why = D.cs_apply(self.cs_db, 62577, "CS2018", 24, None, T_CS)
        self.assertTrue(ok, why)
        db = load(self.cs_db)["satellites"]
        self.assertEqual(db["CS2018 62577 P1"], {"g2_phase": 23, "norad": 62577})
        self.assertNotIn("CS2018 62577 P2", db)
        pilots, pairs = read_pairs(self.cs_db)
        self.assertIn(24, pilots)
        self.assertNotIn(24, pairs)
        self.assertFalse(D.cs_apply(self.cs_db, 62577, "CS2018", 24, None, T_CS)[0])  # same code again
        self.assertFalse(D.cs_apply(self.cs_db, 62578, "CS2018", 24, None, T_CS)[0])  # another's PRN
        self.assertFalse(D.cs_apply(self.cs_db, 62577, "CSx", 700, 701, T_CS)[0])  # a pair without its P1
        ok, why = D.cs_apply(self.cs_db, 62577, "CSx", 777, None, T_CS)  # a second single: its P2
        self.assertTrue(ok, why)
        db = load(self.cs_db)["satellites"]
        self.assertEqual(db["CS2018 62577 P2"], {"g2_phase": 776, "norad": 62577})  # the group stays
        self.assertEqual(read_pairs(self.cs_db)[1][24], 777)
        self.assertFalse(D.cs_apply(self.cs_db, 62577, "CS2018", 778, None, T_CS)[0])  # full now

    def test_pair_completes_a_single(self):
        self.assertTrue(D.cs_apply(self.cs_db, 68354, "CS2026-060", 1556, None, T_CS)[0])
        ok, why = D.cs_apply(self.cs_db, 68354, "CS2026-060", 1556, 484, T_CS)
        self.assertTrue(ok, why)
        self.assertEqual(read_pairs(self.cs_db)[1][1556], 484)

    def test_shared_code(self):
        """Two satellites of a plane on one pair of codes: the second goes in when its codes were
        heard at its own Doppler, and not otherwise."""
        self.assertTrue(D.cs_apply(self.cs_db, 68353, "CS2026-060", 823, 1209, T_CS)[0])
        self.assertFalse(D.cs_apply(self.cs_db, 68358, "CS2026-060", 823, 1209, T_CS)[0])
        ok, why = D.cs_apply(self.cs_db, 68358, "CS2026-060", 1209, 823, T_CS, shared=True)  # in 68353's order
        self.assertTrue(ok, why)
        db = load(self.cs_db)["satellites"]
        self.assertEqual(db["CS2026-060 68358 P1"], {"g2_phase": 822, "norad": 68358})
        self.assertEqual(db["CS2026-060 68353 P1"], {"g2_phase": 822, "norad": 68353})
        self.assertEqual(read_pairs(self.cs_db)[1][823], 1209)
        self.assertFalse(D.cs_apply(self.cs_db, 68358, "CS2026-060", 823, 1209, T_CS, shared=True)[0])

    def test_single_gate(self):
        class A:
            single_min_snr, single_max_offset_hz, need = 6.0, 1000.0, 2
        good = dict(snr_hit=25.8, offset_hz=-833.0, results=[(0, True, 43.5), (0, False, 2.0), (0, True, 22.9)])
        self.assertTrue(D.single_gate(good, A)[0])  # CS2 S10's 1320
        setting = dict(snr_hit=28.8, offset_hz=259.3, results=[(0, True, 17.3), (0, True, 5.6)])  # 1458 at CS7 01
        self.assertTrue(D.single_gate(setting, A)[0])
        weak = dict(snr_hit=3.7, offset_hz=0.0, results=[(0, True, 4.6), (0, True, 3.5)])  # CS1 S11's 299
        self.assertFalse(D.single_gate(weak, A)[0])
        once = dict(snr_hit=25.0, offset_hz=0.0, results=[(0, True, 5.2), (0, True, 3.7)])  # CS1 S8's 1504
        self.assertFalse(D.single_gate(once, A)[0])
        far = dict(good, offset_hz=1840.4)  # 484 at CS2 S1: S5's
        self.assertFalse(D.single_gate(far, A)[0])

    def test_group(self):
        cospar = {CS_A: "2026-138A", CS_D: "2026-138D", 68357: "2026-060H"}
        o = dict(name="CENTISPACE-1 GROUP 05 OBJECT D", cospar="2026-138D")
        self.assertEqual(D.cs_group(o, self.cs_db, cospar), "CS05")  # 69582's launch
        o = dict(name="CENTISPACE-1 GROUP 07 OBJECT B", cospar="2027-011B")
        self.assertEqual(D.cs_group(o, self.cs_db, cospar), "CS07")
        o = dict(name="CENTISPACE-2 S8", cospar="2026-060H")
        self.assertEqual(D.cs_group(o, self.cs_db, cospar), "CS2026-060")


def load(path):
    with open(path) as fh:
        return json.load(fh)


def read_pairs(path):
    """The broker's reading of cs_db.json (gnss_broker/prnmap.py read_pairs_db)."""
    sats = load(path)["satellites"]
    codes = {}
    for name, s in sats.items():
        role = name.split()[-1]
        if role in ("P1", "P2"):
            codes.setdefault(int(s["norad"]), {})[role] = int(s["g2_phase"]) + 1
    return {c["P1"] for c in codes.values() if "P1" in c}, {c["P1"]: c["P2"] for c in codes.values() if "P2" in c}


class TestReplay(Base):
    """The daemon against FakeStage, pass by pass."""

    def test_gw_discovery(self):
        d, stages, clock = self.daemon("gw", T_GW, "--repeat-s", "0")  # one confirmation is enough
        st = stages["gw"]
        st.tx[777] = (DIGUI_126, 3.0, 0.0, 40.0, 100.0)  # DIGUI-126 on code 777, 3 s along-track
        st.tx[556] = (DIGUI_166, 0.0, 0.0, 60.0, 50.0)  # DIGUI-166 on its own code
        self.drive(d, stages, clock, T_GW, 200)
        conf = self.records("confirmed")
        self.assertEqual([(r["catnum"], r["code"]) for r in conf], [(DIGUI_126, 777)])
        self.assertLess(conf[0]["chance_p"], 1e-6)
        self.assertEqual([r["catnum"] for r in self.records("hit_known")][:1], [DIGUI_166])
        self.assertEqual(self.records("candidate")[0]["code"], 777)
        lines = []
        for p in os.listdir(self.inbox):
            with open(os.path.join(self.inbox, p)) as fh:
                lines += [json.loads(ln) for ln in fh]
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0]["schema"], D.SCHEMA_CENSUS)
        self.assertEqual((lines[0]["catnum"], lines[0]["g2_phase"], lines[0]["prn"]), (DIGUI_126, 776, 777))
        # DIGUI-126 is no longer a target; the sweep went on to the next object
        self.assertIn(str(DIGUI_126), d.fams["gw"].st["found"])
        # the sweep (64 s) ends before the re-checks (2 min) confirm: one candidate in it
        first = self.records("sweep")[0]
        self.assertEqual((first["catnum"], first["codes_tried"], first["candidates"]), (DIGUI_126, D.N_CODES, 1))
        self.assertTrue(any(r["catnum"] == DIGUI_214 for r in self.records("target")))
        st_json = load(os.path.join(self.out, "state.json"))
        self.assertIn("gw", st_json["public"]["families"])

    def test_gw_silent_satellite_heard_again(self):
        """A satellite the library has as silent, back on its own code: reported at once."""
        d, stages, clock = self.daemon("gw", T_GW)
        d.reload(T_GW)
        d.fams["gw"].cat.obj(DIGUI_166)["silent"] = True
        stages["gw"].tx[556] = (DIGUI_166, 0.0, 0.0, 60.0, 50.0)
        self.drive(d, stages, clock, T_GW, 200)
        self.assertEqual([(r["catnum"], r["code"]) for r in self.records("confirmed")], [(DIGUI_166, 556)])
        self.assertTrue(os.listdir(self.inbox))

    def test_gw_repeat_rule(self):
        d, _, _ = self.daemon("gw", T_GW)
        d.reload(T_GW)
        f = d.fams["gw"]
        def cand(code, t, snr, off=100.0, alone=True):
            return dict(id=0, catnum=DIGUI_126, code=code, t_hit=t, snr_hit=snr, offset_hz=off, alone=alone, results=[], status="once")
        a, day = cand(777, T_GW, 40.0), 86400.0
        for second, extra, want in ((cand(777, T_GW + day, 30.0), [], True), (cand(777, T_GW + 3600, 30.0), [], False),
                                    (cand(777, T_GW + day, 30.0, off=900.0), [], False),
                                    (cand(777, T_GW + day, 30.0, alone=False), [], False),
                                    (cand(777, T_GW + day, 30.0), [cand(900, T_GW, 90.0)], False)):  # its data half's code
            f.st["cands"] = [a, second] + extra
            self.assertEqual(f.repeated(second), want)

    def test_gw_data_half_code_is_its_owners(self):
        d, _, _ = self.daemon("gw", T_GW)
        d.reload(T_GW)
        f = d.fams["gw"]
        f.cat.data = {556: 1120}
        view = f.look(T_GW)
        self.assertEqual(f.attribute(1120, float(view[DIGUI_126][1]) + 100, view), ("known", DIGUI_166))

    def test_gw_negative_sweep_and_false_hit(self):
        d, stages, clock = self.daemon("gw", T_GW)
        st = stages["gw"]
        st.noise_once[200] = (7.5, DIGUI_126, 300.0)  # one noise hit, at DIGUI-126's Doppler
        self.drive(d, stages, clock, T_GW, 45)
        cands = self.records("candidate")
        self.assertEqual([(r["catnum"], r["code"]) for r in cands], [(DIGUI_126, 200)])
        self.drive(d, stages, clock, T_GW + 90, 120)
        self.assertEqual([r["code"] for r in self.records("rejected")], [200])
        self.assertEqual(self.records("confirmed"), [])
        sweeps = [r for r in self.records("sweep") if r["catnum"] == DIGUI_126]
        self.assertEqual(sweeps[0]["codes_tried"], D.N_CODES)
        self.assertEqual(sweeps[0]["candidates"], 1)
        self.assertFalse(os.path.exists(self.inbox) and os.listdir(self.inbox))

    def test_cs_pair_applied(self):
        d, stages, clock = self.daemon("cs", T_CS)
        st = stages["cs"]
        st.tx[1458] = (CS_D, 2.0, 0.0, 30.0, 700.0)  # pilot
        st.tx[231] = (CS_D, 2.0, 0.0, 9.0, 700.6)  # data, at the pilot's code phase
        st.tx[25] = (CS_A, 0.0, 0.0, 40.0, 10.0)  # OBJECT A's own pilot
        self.drive(d, stages, clock, T_CS, 200)
        applied = self.records("applied")
        self.assertEqual(len(applied), 1, self.records())
        self.assertEqual((applied[0]["pilot_prn"], applied[0]["data_prn"], applied[0]["group"]), (1458, 231, "CS05"))
        db = load(self.cs_db)["satellites"]
        self.assertEqual(db["CS05 69585 P1"]["g2_phase"], 1457)
        self.assertEqual(db["CS05 69585 P2"]["g2_phase"], 230)
        self.assertEqual(read_pairs(self.cs_db)[1][1458], 231)

    def test_cs_single_applied_when_it_sets(self):
        d, stages, clock = self.daemon("cs", T_CS, "--max-wait-s", "60")
        st = stages["cs"]
        st.tx[1458] = (CS_D, 2.0, 0.0, 30.0, 700.0)  # the pilot alone, no data code heard
        self.drive(d, stages, clock, T_CS, 1200)
        got = self.records("applied_single")
        self.assertEqual(len(got), 1, [r["kind"] for r in self.records()][-20:])
        self.assertEqual(got[0]["prn"], 1458)
        db = load(self.cs_db)["satellites"]
        self.assertEqual(db["CS05 69585 P1"]["g2_phase"], 1457)
        self.assertNotIn("CS05 69585 P2", db)

    def test_cs_single_reported_with_no_apply_single(self):
        d, stages, clock = self.daemon("cs", T_CS, "--max-wait-s", "60", "--no-apply-single")
        stages["cs"].tx[1458] = (CS_D, 2.0, 0.0, 30.0, 700.0)
        self.drive(d, stages, clock, T_CS, 1200)
        self.assertEqual(len(self.records("applied_single")), 0)
        self.assertEqual(len(self.records("single")), 1, [r["kind"] for r in self.records()][-20:])
        self.assertNotIn("CS05 69585 P1", load(self.cs_db)["satellites"])

    def test_cs_code_phases_disagree(self):
        d, stages, clock = self.daemon("cs", T_CS, "--max-wait-s", "60")
        st = stages["cs"]
        st.tx[1458] = (CS_D, 2.0, 0.0, 30.0, 700.0)
        st.tx[231] = (CS_D, 2.0, 0.0, 9.0, 1500.0)  # 800 chips away: not one satellite's pair
        self.drive(d, stages, clock, T_CS, 200)
        self.assertEqual(self.records("applied"), [])
        self.assertEqual(sorted(r["code"] for r in self.records("confirmed")), [231, 1458])
        self.assertNotIn("CS05 69585 P1", load(self.cs_db)["satellites"])

    def test_stage_restart_and_late_swap(self):
        d, stages, clock = self.daemon("gw", T_GW)
        st = stages["gw"]
        st.tx[777] = (DIGUI_126, 3.0, 0.0, 40.0, 100.0)
        self.drive(d, stages, clock, T_GW, 10)
        # kotekan restarts: the config's map again, pass numbers from 1
        st.map, st.pending, st.hints, st.staged, st.n = list(range(1952, 2016)), None, {}, {}, 0
        self.drive(d, stages, clock, T_GW + 20, 190)
        self.assertEqual([(r["catnum"], r["code"]) for r in self.records("confirmed")], [(DIGUI_126, 777)])


if __name__ == "__main__":
    unittest.main()
