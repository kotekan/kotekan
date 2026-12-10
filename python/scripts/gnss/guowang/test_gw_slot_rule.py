"""Tests of gw_slot_rule.py: parity with builds/gw1202/constellation.py on plane_slot.json, the
12-09 element set (new launches, polar membership), and the unit rules on synthetic elements.

    python3 -I -B -m unittest test_gw_slot_rule   (from this directory, on cf06)
"""

import json
import math
import os
import sys
import tempfile
import types
import unittest

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gw_slot_rule as sr  # noqa: E402

GW = "/home/kvand/gnss/builds/gw1202"
SEED = os.path.join(GW, "plane_slot.json")
SET_1209 = [
    "/home/kvand/.cache/guowang/gp_hulianwang_20261209T151314Z.csv",
    "/home/kvand/gnss/standalone/home/.cache/guowang/gp_hulianwang_20261209T142537Z.csv",
]
CENSUS = "/home/kvand/gnss/standalone-wt/scripts/gnss/site/standalone/gw/census"


def first(paths):
    return next((p for p in paths if os.path.exists(p)), None)


def frozen_codes(rows):
    """The codes plane_slot.json carries (11-16), so the tests do not move with the library."""
    return {r["sat"]: r["g2"] for r in rows if r.get("g2") is not None}


@unittest.skipUnless(os.path.exists(SEED), "no plane_slot.json")
class ConstellationParity(unittest.TestCase):
    """build_rows / infer / predict_codes are constellation.py's, on its own input."""

    @classmethod
    def setUpClass(cls):
        with open(SEED) as fh:
            cls.rows = json.load(fh)
        sys.path.insert(0, GW)
        try:
            import constellation  # read-only: no bytecode is written (dont_write_bytecode)

            cls.cs = constellation
        except Exception:  # noqa: BLE001 - parity is skipped without it
            cls.cs = None
        finally:
            sys.path.remove(GW)

    def setUp(self):
        if self.cs is None:
            self.skipTest("constellation.py not importable")

    def test_units_slots_groups(self):
        theirs, tu = self.cs.build(self.rows)
        mine = sr.seed_sats(self.rows)
        mu = sr.build_rows(mine)
        self.assertEqual([u["unit"] for u in tu], [u["unit"] for u in mu])
        for n, s in theirs.items():
            for k in ("unit", "slot", "group"):
                self.assertEqual(s.get(k), mine[n].get(k), (n, k))
            if s.get("slot_resid") is not None:
                self.assertAlmostEqual(s["slot_resid"], mine[n]["slot_resid"], places=9)

    def test_infer_and_predict(self):
        theirs, tu = self.cs.build(self.rows)
        known = {n: s["cid"] for n, s in theirs.items() if s["cid"] is not None}
        mine = sr.seed_sats(self.rows)
        mu = sr.build_rows(mine)
        self.assertEqual(self.cs.infer(theirs, tu, known), sr.infer(mine, mu, known))
        code_g2 = frozen_codes(self.rows)
        self.assertEqual(
            self.cs.predict(code_g2, self.rows), sr.predict_codes(mine, mu, code_g2)
        )

    def test_leave_one_out(self):
        mine = sr.seed_sats(self.rows)
        mu = sr.build_rows(mine)
        known = {r["sat"]: r["cid"] for r in self.rows if r.get("cid") is not None}
        ok, bad, undet, badl = sr.loo(mine, mu, known)
        self.assertEqual((ok, bad, undet), (152, 0, 11), badl)


@unittest.skipUnless(os.path.exists(SEED) and first(SET_1209), "no 12-09 element set")
class Elements1209(unittest.TestCase):
    """The 12-09 OMM set, members seeded from plane_slot.json, codes as of plane_slot.json."""

    @classmethod
    def setUpClass(cls):
        with open(SEED) as fh:
            rows = json.load(fh)
        seed = sr.seed_sats(rows)
        path = first(SET_1209)
        t_ref = sr.stamp_unix(path)
        sets = sr.omm_sets([os.path.dirname(p) for p in SET_1209 if os.path.exists(p)])
        olds = [p for t, p in sets if t <= t_ref - sr.DA_SPAN_S]
        elements = sr.read_set(path)
        old = sr.read_set(olds[-1]) if olds else {}
        cls.have_old = bool(olds)
        members = {n: s["unit"] for n, s in seed.items() if s["unit"]}
        aids = {n: s["aid"] for n, s in seed.items() if s["aid"] is not None}
        cls.sats, cls.units, cls.shells, cls.flags = sr.place(
            elements, old, t_ref, members, aids, frozen_codes(rows)
        )

    def test_p4_new_launch(self):
        g2 = [909, 1093, 1100, 915, 1100, 915, 123, 909, 1093]
        for k, n in enumerate("DIGUI-%d" % i for i in range(214, 223)):
            s = self.sats[n]
            self.assertEqual((s["unit"], s["slot"]), ("p4", 2 * k + 1), n)
            self.assertTrue(s["placed"], n)
            self.assertEqual(s["code"]["status"], "predicted", n)
            self.assertEqual(s["code"]["g2"], g2[k], n)

    def test_p3_new_launch_odd_slots(self):
        for k, n in enumerate("DIGUI-%d" % i for i in range(196, 205)):
            s = self.sats[n]
            self.assertEqual((s["unit"], s["slot"]), ("p3", 2 * k + 1), n)
            self.assertTrue(s["placed"] and s["on_station"], n)

    def test_orbit_raising_off_station(self):
        if not self.have_old:
            self.skipTest("no element set 72 h older")
        for i in list(range(232, 241)) + list(range(241, 250)):  # 2026-253, 2026-260
            self.assertFalse(self.sats["DIGUI-%d" % i]["on_station"], i)
        self.assertTrue(self.sats["DIGUI-96"]["on_station"])

    def test_polar_membership_after_drift(self):
        s = self.sats["DIGUI-67"]
        self.assertEqual(s["unit"], "r204")
        raan = math.degrees(math.atan2(s["h"][0], -s["h"][1])) % 360
        drift = ((raan - 204.2 + 180) % 360) - 180
        self.assertLess(
            drift, -8.0
        )  # the ring moved ~-11 deg since 11-05; membership holds
        self.assertEqual(s["slot"], 0)

    def test_measured_codes_kept(self):
        self.assertEqual(
            self.sats["DIGUI-100"]["code"],
            dict(status="measured", c=115, g2=123, c_range=None),
        )


class Synthetic(unittest.TestCase):
    """The unit rules on elements made up for the test (circular, 50 deg)."""

    @staticmethod
    def rec(raan_deg, u_deg, a_km=7528.1, inc_deg=50.0):
        return types.SimpleNamespace(
            jdsatepoch=2440587.5,
            jdsatepochF=0.0,
            nodeo=math.radians(raan_deg),
            nodedot=0.0,
            inclo=math.radians(inc_deg),
            mo=math.radians(u_deg),
            mdot=0.0,
            argpo=0.0,
            argpdot=0.0,
            a=a_km / 6378.135,
            radiusearthkm=6378.135,
        )

    def make(self):
        el, old, members, aids, code = {}, {}, {}, {}, {}
        for j in range(9):  # p0: almanac IDs 19..27 at even slots
            n = "A-%d" % j
            el[n] = (1000 + j, self.rec(266.0 + 0.1 * (j % 3), 40.0 * j + 3.0), None)
            old[n] = el[n]
            members[n], aids[n] = "p0", 19 + j
            code[n] = [10, 20, 30, 40, 50][(2 * j % 9) % 5] if j < 5 else None
        code = {n: c for n, c in code.items() if c is not None}
        return el, old, members, aids, code

    def test_join_new_unit_left_plane_on_station(self):
        el, old, members, aids, code = self.make()
        el["H-1"] = (2001, self.rec(266.3, 23.0), None)  # odd slot 1 of p0
        old["H-1"] = (2001, self.rec(266.3, 23.0, 7520.0), None)  # raised 8 km in 72 h
        for k in range(5):  # an on-station cluster in no unit
            el["N-%d" % k] = (3000 + k, self.rec(100.0, 72.0 * k), None)
            old["N-%d" % k] = el["N-%d" % k]
        el["A-8"] = (
            1008,
            self.rec(296.0, 323.0),
            None,
        )  # a member gone to another plane
        old["A-8"] = el["A-8"]
        vt = sr.vtables()
        code_g2 = {n: vt[1][448 + c] for n, c in code.items()}
        sats, units, shells, flags = sr.place(el, old, 0.0, members, aids, code_g2, vt)
        self.assertEqual((sats["H-1"]["unit"], sats["H-1"]["slot"]), ("p0", 1))
        self.assertFalse(sats["H-1"]["on_station"])
        self.assertTrue(sats["A-1"]["on_station"])
        kinds = {f["kind"]: f for f in flags}
        self.assertEqual(kinds["new_unit"]["sats"], ["N-%d" % k for k in range(5)])
        self.assertEqual(kinds["left_plane"]["sat"], "A-8")
        self.assertIsNone(sats["A-8"]["unit"])
        self.assertEqual(
            sats["H-1"]["code"]["status"], "predicted"
        )  # group 1, measured on A-3 (slot 6)

    def test_unplaced_between_slots(self):
        el, old, members, aids, code = self.make()
        el["H-2"] = (
            2002,
            self.rec(266.1, 3.0 + 30.0),
            None,
        )  # half way between slots 1 and 2
        old["H-2"] = el["H-2"]
        vt = sr.vtables()
        sats, *_ = sr.place(
            el,
            old,
            0.0,
            members,
            aids,
            {n: vt[1][448 + c] for n, c in code.items()},
            vt,
        )
        self.assertFalse(sats["H-2"]["placed"])
        self.assertTrue(sats["A-2"]["placed"])


@unittest.skipUnless(os.path.exists(SEED) and first(SET_1209), "no 12-09 element set")
class Output(unittest.TestCase):
    def test_slots_json_size_and_census_reader(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "slots.json")
            sr.main(
                [
                    "--out",
                    out,
                    "--elements",
                    first(SET_1209),
                    "--seed",
                    SEED,
                    "--omm-dir",
                    os.path.dirname(first(SET_1209)),
                ]
            )
            self.assertLessEqual(os.path.getsize(out), 60 * 1024)
            with open(out) as fh:
                d1 = json.load(fh)
            self.assertEqual(d1["schema"], sr.SCHEMA)
            # the second run carries the members forward
            sr.main(
                [
                    "--out",
                    out,
                    "--elements",
                    first(SET_1209),
                    "--seed",
                    SEED,
                    "--omm-dir",
                    os.path.dirname(first(SET_1209)),
                ]
            )
            with open(out) as fh:
                d2 = json.load(fh)
            self.assertEqual(d2["members_from"], "slots.json")
            self.assertEqual(
                {n: s.get("unit") for n, s in d1["satellites"].items()},
                {n: s.get("unit") for n, s in d2["satellites"].items()},
            )
            if not os.path.isdir(CENSUS):
                return
            sys.path.insert(0, CENSUS)
            try:
                import census_inputs
            except ImportError as exc:
                self.skipTest("census_inputs: %s" % exc)
            finally:
                sys.path.remove(CENSUS)
            s = census_inputs.slots(out)
            self.assertEqual(
                (s["DIGUI-214"]["unit"], s["DIGUI-214"]["slot"]), ("p4", 1)
            )
            self.assertIn(s["DIGUI-214"]["status"], ("predicted", "measured"))
            self.assertTrue(s["DIGUI-196"]["on_station"])


if __name__ == "__main__":
    unittest.main()
