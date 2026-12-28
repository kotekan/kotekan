"""The census program: CHORD rules (spec 3.2), the implied list behind --apply-implied, the dry-run
guard, proposals, and the byte budget (spec 2.7)."""
import gzip
import json
import os
import random
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import census_cover as K  # noqa: E402
import census_state as S  # noqa: E402
import gw_census as C  # noqa: E402
from census_inputs import parse_iso  # noqa: E402

NOW = parse_iso("2026-12-09T15:00:00")
T_CA = parse_iso("2026-12-09T14:07:40")


def census(tmp, *extra):
    lib = {"DIGUI-125": {"status": "transmitting", "catnum": 67065, "g2_phase": 1835},
           "DIGUI-67": {"status": "no_transmission", "catnum": 65173, "g2_phase": None}}
    db = os.path.join(tmp, "db.json")
    with open(db, "w") as fh:
        json.dump({"satellites": lib, "theta_unknown_us": 0.738}, fh)
    for d in ("chord", "gx10", "site_discover"):
        os.makedirs(os.path.join(tmp, d), exist_ok=True)
    a = C.args(["--out-dir", os.path.join(tmp, "out"), "--run-dir", os.path.join(tmp, "run"), "--db", db,
                "--chord-inbox", os.path.join(tmp, "chord"), "--gx10-inbox", os.path.join(tmp, "gx10"),
                "--site-discover-inbox", os.path.join(tmp, "site_discover"),
                "--implied", os.path.join(tmp, "gw_implied.json"), "--now", str(NOW)] + list(extra))
    c = C.Census(a)
    c.events, c.props, c.ledger, c.evidence = [], [], [], []
    c.lib = lib
    c.code = {"DIGUI-125": (1835, "lib"), "DIGUI-67": (1695, "implied")}
    c.holders = {1836: ["DIGUI-125"], 1696: ["DIGUI-67"]}
    for n, e in lib.items():
        c.st["sats"][n] = S.bootstrap(n, e["catnum"], e)
    return c


def crossing(**kw):
    d = {"schema": "gw-census-chord-crossing/1", "catnum": 67065, "name": "DIGUI-125", "t_ca_utc": "2026-12-09T14:07:40Z",
         "sep_deg": 2.9, "outcome": "no_power", "prn": None, "floors": 0.97, "floors_baseline": 0.98, "method": "rf_chan",
         "elements": "gp_hulianwang_20261209T130814Z.csv", "source": "rail recorder", "written_utc": "2026-12-09T14:43:41Z"}
    d.update(kw)
    return d


class ChordTest(unittest.TestCase):
    def evidence(self, lines, gate=None, lat=45.0, elem=None):
        tmp = tempfile.mkdtemp()
        c = census(tmp)
        if elem:
            c.st["sats"]["DIGUI-125"]["elem"] = elem
        with open(os.path.join(tmp, "chord", "chord_crossings_20261209T1443Z.jsonl"), "w") as fh:
            fh.write("".join((json.dumps(x) if isinstance(x, dict) else x) + "\n" for x in lines))
        sats = {}
        if gate:
            c.st["sats"]["DIGUI-125"]["gate"] = gate
            sats = {67065: object()}
            K_sample = K.sample
            K.sample = lambda s, t, f: {67065: dict(lat=np.array([lat]))}
            K_frame = K.site_frame
            K.site_frame = lambda: None
        try:
            ev = c.chord_evidence(NOW, sats, {"DIGUI-125": 67065, "DIGUI-67": 65173}, {"R_chord": 5.0})
        finally:
            if gate:
                K.sample, K.site_frame = K_sample, K_frame
        return c, [(e["sat"], e["kind"]) for e in ev]

    def test_covered_miss_and_track(self):
        c, ev = self.evidence([crossing(), crossing(t_ca_utc="2026-12-09T16:07:40Z")])
        self.assertEqual(ev, [("DIGUI-125", "miss")])  # the later crossing waits for its time
        self.assertEqual(len(c.st["chord_pending"]), 1)
        self.assertEqual([h["found"] for h in c.st["chord_held"]], [False])
        c, ev = self.evidence([crossing(outcome="tracked", prn=1836, sep_deg=3.0)])
        self.assertEqual(ev, [("DIGUI-125", "track")])
        c, ev = self.evidence([crossing(outcome="power_no_lane", sep_deg=3.0)])
        self.assertEqual(ev, [("DIGUI-125", "power_no_lane")])

    def test_wide_ambiguous_baseline(self):
        self.assertEqual(self.evidence([crossing(sep_deg=12.0)])[1], [])  # a miss at 12 deg is nothing
        self.assertEqual(self.evidence([crossing(outcome="tracked", prn=1836, sep_deg=12.0)])[1], [("DIGUI-125", "support")])
        self.assertEqual(self.evidence([crossing(outcome="tracked", prn=1836, sep_deg=31.0)])[1], [])
        self.assertEqual(self.evidence([crossing(ambiguous_with=[67063])])[1], [])
        self.assertEqual(self.evidence([crossing(outcome="tracked", prn=1836, ambiguous_with=[67063])])[1],
                         [("DIGUI-125", "support")])
        self.assertEqual(self.evidence([crossing(floors_baseline=None)])[1], [])

    def test_gate_and_bad_schema_and_duplicates(self):
        gate = {"kind": "declared", "lat": 59.8}
        self.assertEqual(self.evidence([crossing()], gate=gate, lat=44.0)[1], [])  # CHORD looks near 44 N
        self.assertEqual(self.evidence([crossing()], gate=gate, lat=61.0)[1], [("DIGUI-125", "miss")])
        c, ev = self.evidence([crossing(schema="x"), "{bad", crossing(), crossing(t_ca_utc="2026-12-09T14:08:10Z")])
        self.assertEqual(ev, [("DIGUI-125", "miss")])
        self.assertEqual(c.chord.bad, 2)

    def test_no_miss_on_moved_or_stale_elements(self):
        moved = dict(epoch=T_CA - 3600.0, prev=T_CA - 40000.0, km=889.0)
        self.assertEqual(self.evidence([crossing()], elem=moved)[1], [])
        self.assertEqual(self.evidence([crossing()], elem=dict(moved, km=0.4))[1], [("DIGUI-125", "miss")])
        self.assertEqual(self.evidence([crossing()], elem=dict(epoch=T_CA - K.STALE_S - 60.0, prev=None, km=None))[1], [])
        self.assertEqual(self.evidence([crossing(outcome="tracked", prn=1836, sep_deg=3.0)], elem=moved)[1],
                         [("DIGUI-125", "track")])

    def test_tracked_on_implied_code_is_new_code(self):
        tmp = tempfile.mkdtemp()
        c = census(tmp)
        with open(os.path.join(tmp, "chord", "chord_crossings_20261209T1443Z.jsonl"), "w") as fh:
            fh.write(json.dumps(crossing(catnum=65173, name="DIGUI-67", outcome="tracked", prn=1696, sep_deg=1.0)) + "\n")
        c.chord_evidence(NOW, {}, {"DIGUI-125": 67065, "DIGUI-67": 65173}, {"R_chord": 5.0})
        self.assertEqual([p["kind"] for p in c.props], ["code"])
        self.assertEqual((c.props[0]["g2_phase"], c.props[0]["sep_deg"]), (1695, 1.0))


def discovery(**kw):
    d = {"schema": "gw-census-site-discover/1", "made_utc": "2026-12-09T14:20:00Z", "catnum": 65173, "name": "DIGUI-67",
         "g2_phase": 1695, "prn": 1696, "first_utc": "2026-12-09T14:12:00Z", "last_utc": "2026-12-09T14:14:05Z",
         "snr": [9.1, 8.7, 10.2], "offset_hz": -310.0, "rechecks": "2/2", "chance_p": 3e-12}
    d.update(kw)
    return d


class SiteDiscoverTest(unittest.TestCase):
    """A site code discovery (discover/code_discover.py) proposed as a gx10 code day is."""

    CAT_OF = {"DIGUI-125": 67065, "DIGUI-67": 65173, "DIGUI-234": 101322, "GUOWANG-30 OBJECT C": 101400}

    def run_lines(self, lines):
        tmp = tempfile.mkdtemp()
        c = census(tmp)
        c.st["sats"]["DIGUI-234"] = S.bootstrap("DIGUI-234", 101322, None)
        c.st["sats"]["GUOWANG-30 OBJECT C"] = S.bootstrap("GUOWANG-30 OBJECT C", 101400, None)
        with open(os.path.join(tmp, "site_discover", "site_discover_20261209.jsonl"), "w") as fh:
            fh.write("".join((json.dumps(x) if isinstance(x, dict) else x) + "\n" for x in lines))
        ev = c.site_discover_evidence(NOW, self.CAT_OF)
        return c, ev

    def test_implied_code_confirmed(self):
        c, ev = self.run_lines([discovery()])
        self.assertEqual([(e["sat"], e["kind"], e["src"]) for e in ev], [("DIGUI-67", "track", "site")])
        self.assertEqual([(p["kind"], p["sat"], p["g2_phase"], p["orbit"]) for p in c.props], [("code", "DIGUI-67", 1695, "tle")])
        self.assertIn("site code discovery", c.props[0]["source"])
        self.assertEqual([e["kind"] for e in c.events], ["new_code"])

    def test_new_code_for_an_uncoded_library_satellite(self):
        c, ev = self.run_lines([discovery(g2_phase=499, prn=500)])
        self.assertEqual([(p["kind"], p["g2_phase"], p["old_g2"]) for p in c.props], [("code", 499, None)])
        self.assertEqual([(e["kind"], e["g2"]) for e in c.events], [("new_code", 499)])

    def test_new_entry_and_provisional_name(self):
        c, ev = self.run_lines([discovery(catnum=101322, name="DIGUI-234", g2_phase=776, prn=777),
                                discovery(catnum=101400, name="GUOWANG-30 OBJECT C", g2_phase=12, prn=13)])
        self.assertEqual([(p["kind"], p["sat"], p["g2_phase"], p["transmitting"]) for p in c.props],
                         [("new_entry", "DIGUI-234", 776, True)])
        self.assertIn("provisional_name_held", [e["kind"] for e in c.events])

    def test_known_code_duplicates_and_bad_lines(self):
        c, ev = self.run_lines([discovery(catnum=67065, name="DIGUI-125", g2_phase=1835, prn=1836),  # its library code
                                discovery(g2_phase=499, prn=500), discovery(g2_phase=499, prn=500),
                                "{bad", discovery(schema="x"), discovery(chance_p=None)])
        self.assertEqual([(p["sat"], p["g2_phase"]) for p in c.props], [("DIGUI-67", 499)])
        self.assertEqual(c.site_disc.bad, 3)
        self.assertEqual(sum(1 for e in ev if e["kind"] == "track"), 3)


class ProposalTest(unittest.TestCase):
    def test_status_and_pass_proposals(self):
        c = census(tempfile.mkdtemp())
        s = c.st["sats"]["DIGUI-125"]
        c.st["chord_held"] = [dict(sat="DIGUI-125", t=T_CA, sep=2.9, found=False)]
        c.chord_passes(NOW)
        self.assertEqual(c.props, [])  # held: the census still says transmitting
        ev = S.event("stop", NOW, "DIGUI-125", at=C.iso(T_CA), est_change_utc=[None, C.iso(T_CA)], evidence=["x"], p=1e-6)
        s["state"] = "silent"
        c.status_proposal(NOW, "DIGUI-125", s, ev)
        c.chord_passes(NOW)
        self.assertEqual([(p["kind"], p.get("transmitting", p.get("found"))) for p in c.props], [("status", False), ("pass", False)])
        self.assertEqual(c.props[1]["utc"], "2026-12-09T14:07:40Z")
        n = len(c.props)
        c.status_proposal(NOW, "DIGUI-125", s, ev)  # the same change again: one proposal only
        self.assertEqual(len(c.props), n)
        self.assertTrue(all(p["id"].startswith("p-") and len(p["id"]) == 14 for p in c.props))


class ImpliedTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.path = os.path.join(self.tmp, "gw_implied.json")
        self.cur = {"about": "x.", "satellites": {}}
        with open(self.path, "w") as fh:
            json.dump(self.cur, fh)
        self.slots = {"DIGUI-215": dict(catnum=1, unit="p4", slot=3, placed=True, on_station=True, g2=1093, status="predicted")}
        self.cfg = {"prns": {1094}}

    def test_plan_only_without_apply(self):
        c = census(self.tmp)
        with open(self.path) as fh:
            before = fh.read()
        c.implied(NOW, self.cur, self.slots, self.cfg, 0.738)
        with open(self.path) as fh:
            self.assertEqual(fh.read(), before)
        with open(os.path.join(c.a.out_dir, "proposals", "gw_implied_next.json")) as fh:
            plan = json.load(fh)
        self.assertEqual(plan["satellites"]["DIGUI-215"]["by"], "census")
        self.assertEqual(sorted(e["kind"] for e in c.events), ["implied_add", "implied_plan"])
        c.events = []
        c.implied(NOW, self.cur, self.slots, self.cfg, 0.738)
        self.assertEqual(c.events, [])  # an unchanged plan is not repeated

    def test_apply(self):
        c = census(self.tmp, "--apply-implied")
        c.implied(NOW, self.cur, self.slots, self.cfg, 0.738)
        with open(self.path) as fh:
            self.assertEqual(json.load(fh)["satellites"]["DIGUI-215"]["g2_phase"], 1093)
        self.assertEqual(len(os.listdir(os.path.join(self.tmp, "implied_history"))), 1)


class ArgsTest(unittest.TestCase):
    def test_dry_run_guard(self):
        self.assertEqual(C.args(["--dry-run"]).out_dir, C.DRYRUN)
        self.assertEqual(C.args(["--dry-run", "--out-dir", os.path.join(C.DRYRUN, "live")]).out_dir, os.path.join(C.DRYRUN, "live"))
        with open(os.devnull, "w") as null:
            err, sys.stderr = sys.stderr, null
            try:
                with self.assertRaises(SystemExit):
                    C.args(["--dry-run", "--out-dir", "/tmp/elsewhere"])
                with self.assertRaises(SystemExit):
                    C.args(["--dry-run", "--apply-implied"])
            finally:
                sys.stderr = err
        a = C.args(["--replay-from", "2026-12-09T00:53", "--apply-implied"])
        self.assertFalse(a.apply_implied)  # never in a replay


# --------------------------------------------------------------------------- the byte budget

MIX_1209 = dict(A=516, C=183, N=256, U=4, W=2, G=2)  # the 12-09 replay, 00:53-15:18Z
MIX_SPEC = dict(A=402, C=96, W=311, G=24, U=3, N=695)  # SPEC.md 3.6's digest
POOL = [("DIGUI-%d" % i, 64000 + 17 * i, (37 * i) % 2046) for i in range(1, 271)]  # 270 objects, as on 12-09


def synthetic_line(rng, out, t_set=NOW, thr=40.5, elem="gp_hulianwang_20261209T142537Z.csv"):
    """A ledger line from ledger_line(), with values spread as on 12-09."""
    name, cat, code = rng.choice(POOL)
    n = rng.randrange(80, 125)
    t = t_set - K.STEP_S * np.arange(n)[::-1]
    el = 10 + 80 * rng.random() * np.sin(np.linspace(0, np.pi, n))
    L = dict(el=el, az=np.full(n, rng.uniform(0, 360)), lat=np.linspace(rng.uniform(15, 30), rng.uniform(45, 81), n),
             sep=np.full(n, rng.uniform(0.5, 80)))
    coded = out != "N" or rng.random() < 0.1
    p = dict(code=code if coded else None, cs=rng.choice(["lib", "lib", "lib", "implied"]) if coded else "none",
             dets=[], foreign=[], nav=[1, 2, 3][: rng.randrange(4)] if out == "A" else [], weak=None,
             gate=rng.choice([None, None, None, {"kind": "presumed"}]))
    r = dict(own_s=10 * rng.randrange(60, 121) if coded else 0, cov_s=10 * rng.randrange(6, 90) if out in "ACWU" else 0,
             exp=rng.uniform(40, 55), out=out, why={"N": rng.choice(["nocode", "nocode", "low_el", "model"])}.get(out))
    tr = None
    if out == "A":
        tr = dict(t0=t[10], t1=t[-10], cn0=[round(rng.uniform(40, 50), 1), round(rng.uniform(48, 56), 1)], dres=round(rng.uniform(0, 7), 1))
        p["dets"] = [(t[10], rng.uniform(20, 200))]
    th = rng.uniform(-10, 10) if out == "A" and rng.random() < 0.3 else None
    mates = [rng.choice(POOL)[0] for _ in range(rng.randrange(1, 4))]
    return C.ledger_line(cat, name, t, L, p, r, tr, thr, elem, mates, th, 0.738)


def day_bytes(mix, n_lines):
    """A day of ledger lines in set order: the outcomes shuffled, the threshold moving slowly, a
    new element set every 2 h."""
    rng = random.Random(1)
    k = sum(mix.values())
    outs = [out for out, m in mix.items() for _ in range(round(m * n_lines / k))]
    rng.shuffle(outs)
    day0 = NOW - NOW % 86400
    lines = []
    for i, out in enumerate(outs):
        t = day0 + 86400.0 * i / len(outs)
        elem = "gp_hulianwang_%sZ.csv" % C.time.strftime("%Y%m%dT%H%M%S", C.time.gmtime(t - t % 7200 + 325))
        lines.append(C.dumps(synthetic_line(rng, out, t, 40.5 + 0.5 * np.sin(t / 7200.0), elem)))
    return "\n".join(lines).encode() + b"\n"


class BudgetTest(unittest.TestCase):
    def test_line_fields(self):
        line = synthetic_line(random.Random(2), "N")
        for k in ("v", "cat", "sat", "rise", "set", "el", "az", "lat", "csep", "out", "why", "elem"):
            self.assertIn(k, line)
        self.assertNotIn("acq", line)
        self.assertTrue(all(v is not None for v in line.values()))
        a = synthetic_line(random.Random(3), "A")
        self.assertEqual(sorted(a["acq"]), ["cn0", "dres", "snr", "t0", "t1"])

    def test_open_day(self):
        self.assertLessEqual(len(day_bytes(MIX_SPEC, 1600)), 440 * 1024)  # SPEC's mix
        self.assertLessEqual(len(day_bytes(MIX_1209, 1600)), 480 * 1024)  # 12-09's mix: twice the tracked share

    def test_retained_per_day(self):
        ledger_gz = len(gzip.compress(day_bytes(MIX_1209, 1600), 9))
        ev = [S.event("gate_crossing", NOW, "DIGUI-166", utc=C.iso(NOW), lat=58.94, heading="N", edge="start", loud_s=600)] * 100
        ev += [S.event("conflict", NOW, "DIGUI-45", track="site A 12-09T07:14Z el86 cn0 45.8 956s",
                       miss="site C 12-09T09:08Z el88 exp50.2/thr40.9 cov610s")] * 20
        events = sum(len(C.dumps(e)) + 1 for e in ev)
        prop = dict(schema="gw-census-proposal/1", id="p-0c93585f996e", made_utc=C.iso(NOW), kind="status", sat="DIGUI-125",
                    catnum=67065, transmitting=False, utc=C.iso(NOW), est_change_utc=[C.iso(NOW - 9e5), C.iso(NOW - 4e4)], p=3.1e-6,
                    evidence=["site C 12-09T07:43Z el54 exp50.7/thr40.2 cov610s"] * 6, basis="site census stop: " + "x" * 200)
        proposals = 10 * (len(C.dumps(prop)) + 1)  # a steady day: a few state, code and pass changes
        self.assertLessEqual(events, 30 * 1024)
        self.assertLessEqual(proposals, 20 * 1024)
        self.assertLessEqual(ledger_gz + events + proposals, 110 * 1024)


if __name__ == "__main__":
    unittest.main()
