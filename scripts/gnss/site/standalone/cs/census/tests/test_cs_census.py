"""cs_census.py on synthetic passes and cs_1176 rows: no skyfield, no site files.

    cd scripts/gnss/site/standalone/cs/census
    /home/kvand/gnss/standalone/venv/bin/python3 -s -E -B -m unittest discover -s tests -v
"""
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import cs_census as C  # noqa: E402
from census_inputs import parse_iso  # noqa: E402

T0 = parse_iso("2026-12-10T00:00:00")
A, D = 69582, 69585  # A: pilot 25 (cs_db + cs_search); D: no code
# (peak time, peak el) of each synthetic pass
PASSES = {A: [(T0 + 3600, 60.0), (T0 + 3 * 3600, 70.0), (T0 + 5 * 3600, 50.0), (T0 + 7 * 3600, 45.0),
              (T0 + 9 * 3600, 65.0), (T0 + 11 * 3600, 25.0)],
          D: [(T0 + 2 * 3600, 70.0)]}
DOWN = (T0 + 7 * 3600 - 1500, T0 + 7 * 3600 + 1500)  # the receiver writes no rows: A's 4th pass
LOCKED = (T0 + 3600, T0 + 9 * 3600)  # A's pilot present around these peaks
NOISE = T0 + 3 * 3600  # A's pilot rows with prompt_lock but not fleet_present: not a lock


def fake_el(cat, t):
    """Each pass a bump from -20 deg to its peak, ~12 min above the horizon."""
    el = np.full(len(t), -30.0)
    for tp, pk in PASSES[cat]:
        el = np.maximum(el, -20.0 + (pk + 20.0) * np.exp(-(((np.asarray(t) - tp) / 300.0) ** 2)))
    return el


def row(t, prn, lock, present, probe=False, cn0=None):
    return json.dumps({"t": t, "prn": prn, "prompt_lock": lock, "fleet_present": present, "noise_probe": probe,
                       "cn0_coh_dbhz": cn0}, separators=(",", ":"))


def write_run(run):
    """A run directory: cs_db, the receiver config, the feed log and one day of rows."""
    os.makedirs(os.path.join(run, "cs"))
    os.makedirs(os.path.join(run, "obs"))
    os.makedirs(os.path.join(run, "runs", "live"))
    with open(os.path.join(run, "cs", "cs_db.json"), "w") as fh:
        json.dump({"satellites": {"CS05 69582 P1": {"g2_phase": 24, "norad": A},
                                  "CS05 69582 P2": {"g2_phase": 1364, "norad": A}}}, fh)
    with open(os.path.join(run, "config.yaml"), "w") as fh:
        fh.write("cs_search:\n    prns: [25, 1000, 1001, 1002]\n")
    with open(os.path.join(run, "runs", "live", "sa-cs-feed.log"), "w") as fh:
        fh.write("%s 69582 confirmed (not pushed)\n" % C.iso(T0 + 3600 + 30))
        fh.write("%s 69583 dt +0.118 -> +0.138; 69582 confirmed (not pushed)\n" % C.iso(T0 + 9 * 3600 + 600))
    lines = []
    for tp, _ in PASSES[A] + PASSES[D]:
        for t in np.arange(tp - 900.0, tp + 900.0, 1.0):
            if DOWN[0] <= t <= DOWN[1]:
                continue
            lines.append((t, row(t + 0.1, 1000, bool(int(t) % 5), False, probe=True)))
            if any(abs(t - u) <= 120 for u in LOCKED):
                lines.append((t, row(t + 0.2, 25, True, True, cn0=45.0 + (t - tp) / 100.0)))
            elif abs(t - NOISE) <= 120:
                lines.append((t, row(t + 0.2, 25, True, False)))
    lines.sort()
    with open(os.path.join(run, "obs", "cs_1176_20261210.jsonl"), "w") as fh:
        fh.write("".join(s + "\n" for _, s in lines))


def fake_omm(path):
    return {A: ("CENTISPACE-1 GROUP 05 OBJECT A", None), D: ("CENTISPACE-1 GROUP 05 OBJECT D", None)}


def fake_elevations(sats, t):
    return {cat: fake_el(cat, t) for cat in sats}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="cs_census_test_")
        self.run_dir = os.path.join(self.tmp, "run")
        self.out = os.path.join(self.tmp, "out")
        write_run(self.run_dir)
        os.makedirs(os.path.join(self.out, "inbox"))
        p = [mock.patch.object(C, "load_omm", fake_omm), mock.patch.object(C, "elevations", fake_elevations)]
        for x in p:
            x.start()
            self.addCleanup(x.stop)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def census(self, now, start="2026-12-10T00:00:00Z"):
        a = C.args(["--out-dir", self.out, "--run-dir", self.run_dir, "--config", os.path.join(self.run_dir, "config.yaml"),
                    "--start", start, "--now", C.iso(now)])
        return C.run(a, a.now_t)

    def inbox(self, name, lines):
        with open(os.path.join(self.out, "inbox", name), "a") as fh:
            fh.write("".join(s + "\n" for s in lines))

    def read(self):
        with open(os.path.join(self.out, "census.json")) as fh:
            c = json.load(fh)
        with open(os.path.join(self.out, "events.jsonl")) as fh:
            ev = [json.loads(s) for s in fh]
        return c, ev


class TestCensus(Base):
    def test_verdicts_and_events(self):
        self.inbox("gx10_20261210.jsonl", [
            json.dumps(dict(catnum=D, utc="2026-12-10T02:01:00Z", source="gx10", detail="power at 1176.45, no code")),
            json.dumps(dict(catnum=A, utc="2026-12-10T09:00:00Z", source="chord", detail="pilot 25")),
            "{not json", json.dumps(dict(catnum="x", utc="2026-12-10T09:00:00Z", source="chord"))])
        judged, events, t_b = self.census(T0 + 13 * 3600)
        self.assertEqual(judged, 7)
        c, ev = self.read()
        a, d = c["objects"][str(A)], c["objects"][str(D)]
        self.assertEqual([p["verdict"] for p in a["passes"]], ["tracked", "dark", "dark", "no_data", "tracked", "low"])
        self.assertEqual([p["verdict"] for p in d["passes"]], ["no_code"])
        self.assertEqual((a["pilot"], a["prns"], d["pilot"], d["prns"]), (25, [25, 1365], None, []))
        p1 = a["passes"][0]
        self.assertEqual([p["feed"] for p in a["passes"]], [True, False, False, False, True, False])
        self.assertGreater(p1["locked"], 200)
        self.assertEqual(p1["cn0_max"], 46.2)
        self.assertGreater(p1["lock_frac30"], 0.5)
        self.assertEqual(a["passes"][1]["locked"], 0)  # prompt_lock without fleet_present
        self.assertGreater(a["passes"][1]["rows"], 200)
        self.assertLess(a["passes"][3]["cov"], 0.1)
        self.assertGreater(a["passes"][2]["cov"], 0.99)
        self.assertEqual(a["n"], dict(tracked=2, dark=2, low=1, no_data=1, no_code=0))
        kinds = [(e["kind"], e["cat"]) for e in ev]
        self.assertEqual(kinds, [("new_object", A), ("new_object", D), ("first_tracked", A), ("went_dark", A),
                                 ("back", A), ("external_detection", D), ("external_detection", A)])
        self.assertEqual(ev[3]["dark_passes"], [a["passes"][1]["rise"], a["passes"][2]["rise"]])
        self.assertEqual(ev[4]["dark_since"], a["passes"][1]["rise"])
        self.assertEqual([e["new_transmitter"] for e in ev[5:]], [True, False])
        self.assertEqual(c["inbox_bad"], 2)
        self.assertEqual([(f["flag"], f["cat"]) for f in c["flags"]], [("new_transmitter", D)])
        self.assertEqual(c["last_done"], C.iso(T0 + 13 * 3600 - C.SETTLE_S))

    def test_flag_while_dark(self):
        self.census(T0 + 6 * 3600)
        c, ev = self.read()
        self.assertEqual([(f["flag"], f["cat"], f["dark_passes"]) for f in c["flags"]], [("dark", A, 2)])
        self.assertEqual(ev[-1]["kind"], "went_dark")

    def test_rerun_repeats_nothing(self):
        now = T0 + 13 * 3600
        self.census(now)
        _, ev1 = self.read()
        self.assertEqual(self.census(now)[:2], (0, []))
        self.assertEqual(self.census(now + 3600)[:2], (0, []))
        self.assertEqual(self.read()[1], ev1)

    def test_slices_match_one_run(self):
        for now in np.arange(T0 + 1800, T0 + 13 * 3600 + 1, 1800):
            self.census(float(now))
        c, ev = self.read()
        shutil.rmtree(self.out)
        self.census(T0 + 13 * 3600)
        c1, ev1 = self.read()
        self.assertEqual(c["objects"][str(A)]["passes"], c1["objects"][str(A)]["passes"])
        self.assertEqual([(e["kind"], e.get("pass_rise")) for e in ev], [(e["kind"], e.get("pass_rise")) for e in ev1])

    def test_inbox_read_once(self):
        self.census(T0 + 3600)
        self.inbox("chord.jsonl", [json.dumps(dict(catnum=99999, utc="2026-12-10T01:00:00Z", source="chord"))])
        ev = self.census(T0 + 4000)[1]
        self.assertEqual([(e["kind"], e["cat"], e["new_transmitter"]) for e in ev], [("external_detection", 99999, True)])
        self.assertEqual(self.census(T0 + 4100)[1], [])  # A's first pass sets at ~T0 + 3950: not judged yet
        c, _ = self.read()
        self.assertEqual([(f["flag"], f["cat"], f["in_omm"]) for f in c["flags"]], [("new_transmitter", 99999, False)])

    def test_inbox_null_raises_no_flag(self):
        self.census(T0 + 3600)
        self.inbox("chord.jsonl", [json.dumps(dict(catnum=99999, utc="2026-12-10T01:00:00Z", source="chord",
                                                   detected=False))])
        ev = self.census(T0 + 4000)[1]
        self.assertEqual([(e["kind"], e["cat"], e["new_transmitter"]) for e in ev], [("external_null", 99999, False)])
        c, _ = self.read()
        self.assertEqual(c["flags"], [])


class TestParts(unittest.TestCase):
    def test_near(self):
        got = C.near(np.array([10.0, 13.0]), np.array([7.0, 8.0, 11.5, 15.0, 15.5]))
        self.assertEqual(got.tolist(), [False, True, True, True, False])
        self.assertEqual(C.near(np.zeros(0), np.array([1.0])).tolist(), [False])

    def test_find_passes(self):
        t = np.arange(0.0, 4000.0, 10.0)
        el = np.full(len(t), -5.0)
        el[:20] = 40.0  # risen before the grid
        el[100:150] = np.linspace(1, 60, 50)  # a pass
        el[200:230] = 10.0  # below EL_MIN
        el[390:] = 50.0  # not yet set
        self.assertEqual(C.find_passes(t, el, 0.0, 4000.0), [(100, 149)])
        self.assertEqual(C.find_passes(t, el, 0.0, t[149]), [])

    def test_update_went_dark_once(self):
        o = C.new_object(A, "A", T0)
        o["pilot"] = 25
        kinds = []
        for i, v in enumerate(["dark", "low", "dark", "dark", "no_data", "tracked", "dark"]):
            rec = dict(verdict=v, rise=C.iso(T0 + i * 6000), peak=C.iso(T0 + i * 6000 + 400), el=50.0)
            if v == "tracked":
                rec.update(last_lock=C.iso(T0 + i * 6000 + 500), cn0_max=50.0)
            kinds += [e["kind"] for e in C.update(o, rec, T0 + 86400)]
        self.assertEqual(kinds, ["went_dark", "first_tracked", "back"])
        self.assertEqual((o["dark_run"], o["dark_since"], o["dark_first"]), (1, None, C.iso(T0 + 6 * 6000)))

    def test_detection(self):
        self.assertEqual(C.detection(dict(catnum="69585", utc="2026-12-10T02:01", source="gx10")),
                         (69585, dict(utc="2026-12-10T02:01:00Z", source="gx10", detail=None, detected=True)))
        self.assertFalse(C.detection(dict(catnum=1, utc="2026-12-10T02:01", source="chord", detected=False))[1]["detected"])
        for bad in (dict(utc="2026-12-10T02:01:00Z", source="gx10"), dict(catnum=1, utc="yesterday", source="gx10"),
                    dict(catnum=1, utc="2026-12-10T02:01:00Z")):
            self.assertIsNone(C.detection(bad))


if __name__ == "__main__":
    unittest.main()
