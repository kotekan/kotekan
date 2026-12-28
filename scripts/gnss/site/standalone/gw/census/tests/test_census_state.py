"""State sequences (spec 3.3-3.4): the product rule, the orbit span, conflicts, candidates, and the
measured parameters."""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import census_cover as K  # noqa: E402
import census_state as S  # noqa: E402

PERIOD = 6480.0
T0 = 1.7968e9


def run(s, evs, p_miss=None, R=9000.0):
    out = []
    for e in evs:
        out += S.apply(s, "X", e, p_miss or {"site": 0.2, "chord": 0.2}, R, PERIOD, K.GATE_LAT, e["t"])
    return out


def miss(t, src="site", **kw):
    return dict(dict(t=t, kind="miss", src=src, text="miss %d" % t), **kw)


def track(t):
    return dict(t=t, t1=t + 600, kind="track", src="site", text="track %d" % t)


class SilenceTest(unittest.TestCase):
    def test_withdrawn_misses(self):
        s = S.bootstrap("X", 1, {"status": "transmitting"})
        run(s, [miss(T0 + k * 2000) for k in range(7)])
        self.assertEqual(s["state"], "silent")
        self.assertEqual(S.withdraw(s, "X", T0 + 20000, "why", T0 + 30000), [])  # no miss after it
        evs = S.withdraw(s, "X", T0 + 3000, "why", T0 + 30000)  # the stop came at T0 + 10000
        self.assertEqual(([e["kind"] for e in evs], s["state"], len(s["misses"])), (["stop_withdrawn"], "transmitting", 2))
        s = S.bootstrap("X", 1, None)  # unknown: its stop stays, the misses go
        run(s, [miss(T0 + k * 2000) for k in range(7)])
        self.assertEqual((S.withdraw(s, "X", T0 + 3000, "why", T0 + 30000), s["state"], len(s["misses"])), ([], "silent", 2))

    def test_product_rule_prior(self):
        s = S.bootstrap("X", 1, {"status": "transmitting"})
        evs = run(s, [miss(T0 + k * 2000) for k in range(5)])
        self.assertEqual(s["state"], "transmitting")  # 0.2^5 = 3.2e-4 > 1/9000
        evs = run(s, [miss(T0 + 5 * 2000)])
        self.assertEqual(s["state"], "silent")  # 0.2^6 = 6.4e-5 <= 1.1e-4
        self.assertEqual([e["kind"] for e in evs], ["stop"])
        self.assertEqual(evs[0]["est_change_utc"][1], S.iso(T0))
        self.assertEqual(len(evs[0]["evidence"]), 6)

    def test_measured_rate(self):
        s = S.bootstrap("X", 1, {"status": "transmitting"})
        run(s, [miss(T0 + k * 2500) for k in range(3)], p_miss={"site": 0.05})
        self.assertEqual(s["state"], "transmitting")
        run(s, [miss(T0 + 3 * 2500)], p_miss={"site": 0.05})
        self.assertEqual(s["state"], "silent")  # 0.05^4 = 6.3e-6

    def test_orbit_span(self):
        s = S.bootstrap("X", 1, {"status": "transmitting"})
        run(s, [miss(T0 + k * 60) for k in range(10)])
        self.assertEqual(s["state"], "transmitting")  # 10 misses inside 10 min: one local fault
        run(s, [miss(T0 + PERIOD)])
        self.assertEqual(s["state"], "silent")

    def test_mixed_sources(self):
        s = S.bootstrap("X", 1, {"status": "transmitting"})
        run(s, [miss(T0), miss(T0 + 7000, src="chord"), miss(T0 + 9000)], p_miss={"site": 0.01, "chord": 0.2})
        self.assertEqual(s["state"], "silent")  # 0.01 * 0.2 * 0.01 = 2e-5

    def test_chord_alone_never_stops(self):
        s = S.bootstrap("X", 1, {"status": "transmitting"})
        run(s, [miss(T0 + k * 7000, src="chord") for k in range(8)], p_miss={"site": 0.01, "chord": 0.1})
        self.assertEqual(s["state"], "transmitting")  # 0.1^8, but no site miss
        evs = run(s, [miss(T0 + 9 * 7000)], p_miss={"site": 0.01, "chord": 0.1})
        self.assertEqual(s["state"], "silent")
        self.assertEqual(evs[0]["est_change_utc"][1], S.iso(T0 + 9 * 7000))  # dated by the site's miss


class ConflictTest(unittest.TestCase):
    def test_track_beats_older_misses(self):
        s = S.bootstrap("X", 1, {"status": "transmitting"})
        run(s, [miss(T0 + k * 2000) for k in range(5)])
        evs = run(s, [track(T0 + 9000 + 7200)])
        self.assertEqual(s["misses"], [])
        self.assertEqual(s["state"], "transmitting")
        self.assertFalse(evs)  # the newest miss was over 2 h before the track
        run(s, [miss(T0 + k * 2000) for k in range(6)])  # older than the track: beaten
        self.assertEqual(s["state"], "transmitting")

    def test_conflict_within_2h(self):
        s = S.bootstrap("X", 1, {"status": "transmitting"})
        run(s, [track(T0)])
        evs = run(s, [miss(T0 + 600 + 3600)])
        self.assertEqual([e["kind"] for e in evs], ["conflict"])
        self.assertEqual(s["misses"], [])
        evs = run(s, [miss(T0 + 600 + 3 * 3600), track(T0 + 600 + 4 * 3600)])
        self.assertEqual([e["kind"] for e in evs], ["conflict"])

    def test_gate_candidate(self):
        s = S.bootstrap("X", 1, {"status": "transmitting"})
        run(s, [miss(T0, lat=[40.0, 50.0])])
        evs = run(s, [dict(track(T0 + 3600), lat=[61.0, 75.0])])
        self.assertEqual([e["kind"] for e in evs], ["conflict", "gate_candidate"])

    def test_start_from_silent(self):
        s = S.bootstrap("X", 1, {"status": "no_transmission"})
        self.assertEqual(s["state"], "silent")
        evs = run(s, [miss(T0), track(T0 + 3 * 3600)])
        self.assertEqual([e["kind"] for e in evs], ["start"])
        self.assertEqual(evs[0]["est_change_utc"], [S.iso(T0), S.iso(T0 + 3 * 3600)])
        self.assertEqual(s["state"], "transmitting")


class CandidateTest(unittest.TestCase):
    def test_support_and_power(self):
        s = S.bootstrap("X", 1, None)
        self.assertEqual(s["state"], "unknown")
        evs = run(s, [dict(t=T0, kind="support", src="chord", text="chord tracked 12 deg")])
        self.assertEqual((s["state"], evs[0]["kind"]), ("candidate", "candidate"))
        s = S.bootstrap("X", 1, {"status": "no_transmission"})
        run(s, [dict(t=T0, kind="support", src="site", text="U")])
        self.assertEqual(s["state"], "silent")  # supporting evidence never decides
        run(s, [dict(t=T0, kind="power_no_lane", src="chord", text="pnl")])
        self.assertEqual(s["state"], "candidate")
        s = S.bootstrap("X", 1, {"status": "transmitting"})
        evs = run(s, [dict(t=T0, kind="power_no_lane", src="chord", text="pnl")])
        self.assertEqual((s["state"], evs[0]["kind"]), ("transmitting", "flag_power_no_code"))

    def test_implied_code_misses(self):
        s = S.bootstrap("X", 1, None)
        evs = run(s, [miss(T0 + k * 2000, code_only=True, code=909) for k in range(6)])
        self.assertEqual(s["state"], "unknown")  # a predicted code unheard is not silence
        self.assertTrue(s["code_unheard"])
        self.assertEqual([e["kind"] for e in evs], ["implied_unheard"])


class ModelTest(unittest.TestCase):
    def test_p_miss(self):
        m = S.Model()
        tracks = {"A": [T0]}
        m.site_opp = [[T0 + k, "A", 1] for k in range(99)] + [[T0, "B", 0]]
        p, n = m.p_miss(tracks, K.wilson)
        self.assertEqual((p["site"], n["site"]), (S.P_MISS_PRIOR, 99))  # B was never tracked: not counted
        m.site_opp.append([T0, "A", 0])
        p, n = m.p_miss(tracks, K.wilson)
        self.assertEqual(n["site"], 100)
        self.assertAlmostEqual(p["site"], K.wilson(1, 100)[1])

    def test_R(self):
        m = S.Model()
        self.assertEqual(m.R(T0), S.R_PRIOR)
        m.site_opp = [[T0 - 86400 + k * 86.4, "A", 1] for k in range(1000)]
        self.assertAlmostEqual(m.R(T0), 30000.0, delta=50)

    def test_r_chord(self):
        m = S.Model()
        tracks = {"A": [T0], "B": [T0]}
        self.assertEqual(m.r_chord(tracks, K.wilson), 5.0)  # no data: the agreed 5 deg
        m.chord_opp = [[T0, "A", "tracked", 3.5]] * 30 + [[T0, "B", "no_power", 4.2]] * 10
        self.assertEqual(m.r_chord(tracks, K.wilson), 4.0)
        m.chord_opp = [[T0, "A", "power_no_lane", 2.5]] * 30
        self.assertEqual(m.r_chord(tracks, K.wilson), 5.0)

    def test_levels_and_theta(self):
        m = S.Model()
        sats = {"S%d" % i: {"a": [40.0 + i]} for i in range(4)}
        self.assertIsNone(m.a_gw(sats))
        sats["S4"] = {"a": [44.0]}
        self.assertEqual(m.a_gw(sats), 42.0)
        m.resid = [42.0 + d for d in (-1, 1) * 100]
        self.assertAlmostEqual(m.sigma(42.0), 1.4826)
        self.assertEqual(m.theta_sigma(), m.THETA_SIG0_US)
        self.assertEqual(m.eta(), 1.0)


if __name__ == "__main__":
    unittest.main()
