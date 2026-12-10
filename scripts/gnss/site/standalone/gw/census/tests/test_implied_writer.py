"""The implied-list maintainer (spec 5.2): hand entries kept, census entries added and removed,
atomic writes with history."""
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import implied_writer as W  # noqa: E402

NOW = 1796830000.0
HAND = {"about": "hand list.", "satellites": {"DIGUI-214": {"g2_phase": 909, "plane": "p4", "slot": 1, "status": "not in library",
                                                            "theta_us": 0.738}}}


def slot(g2, status="predicted", on=True, placed=True, unit="p4", slot_=3):
    return dict(catnum=1, unit=unit, slot=slot_, placed=placed, on_station=on, g2=g2, status=status)


class PlanTest(unittest.TestCase):
    def test_hand_entries_kept_and_flagged(self):
        nxt, ev = W.plan(HAND, {"DIGUI-214": slot(123)}, {}, {}, {124, 910}, 0.738, NOW)
        self.assertEqual(nxt["satellites"]["DIGUI-214"], HAND["satellites"]["DIGUI-214"])
        self.assertEqual([e["kind"] for e in ev], ["implied_disagree"])

    def test_add_and_remove(self):
        slots = {"DIGUI-215": slot(1093), "DIGUI-230": slot(1093, status="bounded"), "DIGUI-231": slot(1093, on=False),
                 "DIGUI-232": slot(927)}
        nxt, ev = W.plan(HAND, slots, {}, {}, {1094}, 0.738, NOW)
        e = nxt["satellites"]["DIGUI-215"]
        self.assertEqual((e["g2_phase"], e["by"], e["theta_us"], e["plane"], e["slot"]), (1093, "census", 0.738, "p4", 3))
        self.assertNotIn("DIGUI-230", nxt["satellites"])
        self.assertNotIn("DIGUI-231", nxt["satellites"])
        self.assertNotIn("DIGUI-232", nxt["satellites"])
        self.assertEqual(sorted(x["kind"] for x in ev), ["flag_site_prn", "implied_add"])
        self.assertIn('"by": "census"', nxt["about"])
        # the code is measured: the census's own entry goes
        nxt2, ev2 = W.plan(nxt, slots, {"DIGUI-215": {"g2_phase": 1093}}, {}, {1094}, 0.738, NOW)
        self.assertNotIn("DIGUI-215", nxt2["satellites"])
        self.assertEqual([x["why"] for x in ev2 if x["kind"] == "implied_remove"], ["code measured"])
        self.assertIn("DIGUI-214", nxt2["satellites"])  # a hand entry stays

    def test_unheard_entry_kept(self):
        cur, _ = W.plan(HAND, {"DIGUI-215": slot(1093)}, {}, {}, {1094}, 0.738, NOW)
        sats = {"DIGUI-215": {"code_unheard": True, "steals": NOW - 3600}}
        days = [NOW + d * 86400 for d in range(7)]
        kept = [("DIGUI-215" in W.plan(cur, {"DIGUI-215": slot(1093)}, {}, sats, {1094}, 0.738, t)[0]["satellites"]) for t in days]
        self.assertEqual(sum(kept), 7)  # searched every pass, every day

    def test_site_theta_used(self):
        nxt, _ = W.plan(HAND, {"DIGUI-215": slot(1093)}, {}, {"DIGUI-215": {"theta": [[NOW, 3.2104]]}}, {1094}, 0.738, NOW)
        self.assertEqual(nxt["satellites"]["DIGUI-215"]["theta_us"], 3.21)

    def test_no_slots_no_change(self):
        nxt, ev = W.plan(HAND, {}, {}, {}, {1094}, 0.738, NOW)
        self.assertEqual((nxt, ev), (HAND, []))


class ApplyTest(unittest.TestCase):
    def test_atomic_with_history(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "gw_implied.json")
        with open(p, "w") as fh:
            json.dump(HAND, fh)
        hist = os.path.join(d, "implied_history")
        for k in range(3):
            W.apply(p, dict(HAND, about="v%d" % k), hist, keep=2)
        with open(p) as fh:
            self.assertEqual(json.load(fh)["about"], "v2")
        self.assertLessEqual(len(os.listdir(hist)), 2)
        self.assertEqual(sorted(f for f in os.listdir(d) if f.startswith(".")), [])  # no temporary left


if __name__ == "__main__":
    unittest.main()
