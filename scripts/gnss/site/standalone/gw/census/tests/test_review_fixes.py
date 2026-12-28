"""The 12-09 review's fixes: attribution and foreign senders on real elements, the heartbeats, the
kotekan frame0 hold, learned gates (highest switch, standing, withdrawal), the theta population
check, the implied plan's identity, late ledger lines, stale elements, renames by catnum."""
import gzip
import json
import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import census_cover as K  # noqa: E402
import census_inputs as I  # noqa: E402
import census_state as S  # noqa: E402
import gw_census as C  # noqa: E402
import test_gw_census as T  # noqa: E402

P = I.parse_iso
OMM = os.path.join(HERE, "fixtures", "omm")
G = K.G


def kinds(c):
    return [e["kind"] for e in c.events]


class AttributionTest(unittest.TestCase):
    """attribute() and foreign() on the 12-09 16:25Z elements of DIGUI-67, -96, -123, -125."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.empty = tempfile.mkdtemp()
        c = T.census(cls.tmp, "--omm-dir", OMM, "--vm-omm-dir", cls.empty)
        cls.path, cls.sats = c.elements(P("2026-12-10T00:00:00"))
        gt = np.arange(P("2026-12-09T16:30:00"), P("2026-12-10T00:30:00"), 10.0)
        el = K.sample({67065: cls.sats[67065]}, gt, K.site_frame())[67065]["el"]
        k = int(np.argmax(el))
        cls.t_mid, cls.el_max = gt[k], el[k]

    def census(self, sats=None, extra_cat=None):
        c = T.census(tempfile.mkdtemp(), "--omm-dir", OMM, "--vm-omm-dir", self.empty)
        sats = dict(sats or self.sats)
        cat_of = {"DIGUI-125": 67065, "DIGUI-123": 67063, "DIGUI-96": 66412, "DIGUI-67": 65173}
        if extra_cat:
            sats[extra_cat] = self.sats[67065]  # a twin of DIGUI-125: the same orbit under another number
            cat_of["TWIN"] = extra_cat
        c.st["sats"].update({n: S.bootstrap(n, cat, None) for n, cat in cat_of.items() if n not in c.st["sats"]})
        gt = np.arange(self.t_mid - 1800.0, self.t_mid + 1800.0, 10.0)
        geo = K.sample(sats, gt, K.site_frame())
        return c, sats, cat_of, gt, geo

    def rows(self, prn, dop_off=0.0, n=300):
        t = self.t_mid - n / 2 + np.arange(float(n))
        dop = K.doppler_pred(self.sats[67065], t)[0] + dop_off
        hop = np.round((t - G.FRAME0_S) * G.FS / G.HOP).astype(np.int64)
        return dict(t=t, prn=np.full(n, prn, np.int32), rec_hop=hop, dop_rec_hz=dop, cn0_prompt_dbhz=np.full(n, 45.0, np.float32))

    def run_attr(self, prn, holders, dop_off=0.0, extra_cat=None):
        c, sats, cat_of, gt, geo = self.census(extra_cat=extra_cat)
        c.buf["rows"] = self.rows(prn, dop_off)
        c.st["u_done"], c.t_b = gt[0], gt[-1]
        c.events = []
        out = c.attribute(gt[0], gt[-1], holders, sats, cat_of, geo, gt, T.NOW)
        return c, out

    def test_pass_is_up(self):
        self.assertGreater(self.el_max, 20.0)

    def test_doppler_picks_the_holder_in_the_sky(self):
        c, out = self.run_attr(1836, {1836: ["DIGUI-125", "DIGUI-123"]})
        self.assertEqual(sorted(out), ["DIGUI-125"])  # DIGUI-123 is kHz off (or not up)
        self.assertEqual(sum(len(x["t"]) for x in out["DIGUI-125"]), 300)
        self.assertEqual(kinds(c), [])

    def test_unexpected_sender(self):
        c, out = self.run_attr(501, {501: ["DIGUI-96"]})  # DIGUI-125's Doppler on DIGUI-96's code
        self.assertEqual(out, {})
        self.assertEqual(kinds(c), ["unexpected_sender"])
        self.assertEqual((c.events[0]["sat"], c.events[0]["prn"]), ("DIGUI-125", 501))
        self.assertEqual(c.st["sats"]["DIGUI-125"]["unexpected"][-1][1:], [501, "site"])

    def test_ambiguous_and_unknown(self):
        c, _ = self.run_attr(777, {}, extra_cat=99999)
        self.assertEqual(kinds(c), ["ambiguous_track"])
        self.assertEqual(sorted(c.events[0]["sats"]), ["DIGUI-125", "TWIN"])
        c, _ = self.run_attr(777, {}, dop_off=5000.0)
        self.assertEqual(kinds(c), ["unknown_track"])

    def test_old_track_not_tested_again(self):
        c, sats, cat_of, gt, geo = self.census()
        c.buf["rows"] = self.rows(777)
        c.st["u_done"], c.t_b = gt[-1], gt[-1] + 600  # the run ended before u_done: judged last run
        c.events = []
        c.attribute(gt[0], gt[-1], {}, sats, cat_of, geo, gt, T.NOW)
        self.assertEqual(kinds(c), [])

    def test_elements_from_either_cache_and_stale(self):
        c, sats, *_ = self.census()
        got, path = c.elements_at(P("2026-12-10T00:00:00"))
        self.assertEqual(path, self.path)
        self.assertIn(67065, got)
        age = P("2026-12-13T00:00:00") - G.tle_epoch_unix(sats[67065])
        self.assertGreater(age, K.STALE_S)  # three days on: stale


class ElementsTest(unittest.TestCase):
    """The element sets of 2026-12-22: DIGUI-226 and DIGUI-133 in a manoeuvre, DIGUI-125 quiet."""

    CATS = {"DIGUI-226": 101188, "DIGUI-133": 67241, "DIGUI-125": 67065}

    def census(self):
        c = T.census(tempfile.mkdtemp(), "--omm-dir", os.path.join(HERE, "fixtures", "omm_moved"), "--vm-omm-dir", tempfile.mkdtemp())
        c.lib = dict(c.lib, **{"DIGUI-226": {"status": "transmitting", "catnum": 101188, "g2_phase": 302}})
        for n, cat in self.CATS.items():
            c.st["sats"][n] = S.bootstrap(n, cat, {"status": "transmitting"})
        return c

    def step(self, c, when):
        path, sats = c.elements(P(when))
        c.element_history(P(when), sats, {cat: n for n, cat in self.CATS.items()}, path)

    def test_a_set_far_from_the_one_before_it(self):
        c = self.census()
        s = c.st["sats"]
        self.step(c, "2026-12-22T07:00:00")
        self.assertFalse(any(C.moved(s[n]) for n in self.CATS))  # the first set: nothing to hold it against
        self.step(c, "2026-12-22T13:00:00")
        self.assertEqual([C.moved(s[n]) for n in ("DIGUI-226", "DIGUI-133", "DIGUI-125")], [True, True, False])
        self.assertAlmostEqual(s["DIGUI-226"]["elem"]["km"], 892.0, delta=3.0)
        self.assertLess(s["DIGUI-125"]["elem"]["km"], 1.0)
        self.assertEqual(sorted((e["kind"], e["sat"]) for e in c.events),
                         [("elements_moved", "DIGUI-133"), ("elements_moved", "DIGUI-226")])

    def test_settled_by_a_set_that_agrees(self):
        c = self.census()
        s = c.st["sats"]
        for when in ("2026-12-22T07:00:00", "2026-12-22T13:00:00", "2026-12-22T23:30:00"):
            self.step(c, when)
        self.assertTrue(C.moved(s["DIGUI-133"]))  # 178 km from its set of 03:48
        c.events = []
        self.step(c, "2026-12-23T05:30:00")
        self.assertEqual([(e["kind"], e["sat"]) for e in c.events], [("elements_settled", "DIGUI-133")])
        self.assertTrue(C.moved(s["DIGUI-226"]))  # its set of 12-22 04:06 still stands

    def test_misses_on_moved_elements_are_withdrawn(self):
        c = self.census()
        s = c.st["sats"]["DIGUI-226"]
        self.step(c, "2026-12-22T07:00:00")
        t0 = P("2026-12-21T20:00:00")  # before the older set's epoch, 20:55
        for t in (t0, P("2026-12-22T01:00:00"), P("2026-12-22T03:00:00"), P("2026-12-22T05:00:00")):
            S.apply(s, "DIGUI-226", dict(t=t, kind="miss", src="site", text="site C"), {"site": 0.03}, 2756.0, 6480.0,
                    K.GATE_LAT, t)
        self.assertEqual(s["state"], "silent")
        c.events = []
        self.step(c, "2026-12-22T13:00:00")
        self.assertEqual((s["state"], [m["t"] for m in s["misses"]]), ("transmitting", [t0]))
        self.assertEqual([e["kind"] for e in c.events if e["sat"] == "DIGUI-226"], ["elements_moved", "stop_withdrawn"])
        self.assertEqual([(p["kind"], p["sat"], p["transmitting"]) for p in c.props], [("status", "DIGUI-226", True)])


class HeartbeatTest(unittest.TestCase):
    PROBE = (b'{"t":1796777807.375,"prn":1,"rec_hop":3158414160000,"dop_rec_hz":0.63,"prompt_lock":false,'
             b'"noise_probe":true,"cn0_prompt_dbhz":null}\n')

    def test_probe_rows_are_the_heartbeat(self):
        hb = []
        rows = I.parse_obs(self.PROBE * 3, hb)
        self.assertEqual(len(rows["t"]), 0)  # never a sky row
        self.assertEqual(hb, [1796777807.0] * 3)

    def test_obs_down_and_search_stalled(self):
        import test_census_cover as TC

        p = TC.a_pass()
        t = p["t"]
        self.assertEqual(K.judge(p, TC.ctx(hb=t.copy(), srch=np.array([[t[0], t[-1]]])))["out"], "C")
        r = K.judge(TC.a_pass(), TC.ctx(hb=np.array([0.0]), srch=np.array([[t[0], t[-1]]])))
        self.assertEqual((r["out"], r["why"]), ("N", "obs_down"))
        r = K.judge(TC.a_pass(), TC.ctx(hb=t.copy(), srch=np.zeros((0, 2))))
        self.assertEqual((r["out"], r["why"]), ("N", "search_stalled"))
        # the heartbeat stops after 2 min: 2 min covered (+ the 5 s tolerance), a W
        r = K.judge(TC.a_pass(), TC.ctx(hb=t[:13].copy(), srch=np.array([[t[0], t[-1]]])))
        self.assertEqual((r["out"], r["cov_s"]), ("C", 130.0))
        r = K.judge(TC.a_pass(stale=True), TC.ctx())
        self.assertEqual((r["out"], r["why"]), ("N", "stale_elements"))

    def test_segments(self):
        seg = I.merge_segments([[0, 10], [10, 20], [50, 60], [55, 70]])
        self.assertEqual(seg.tolist(), [[0, 20], [50, 70]])
        m = K.in_segments(np.array([-30.0, -10.0, 15.0, 35.0, 69.0, 95.0]), seg, 20.0)
        self.assertEqual(m.tolist(), [False, True, True, True, True, False])


def kline(prn, hop, snr=9.0):
    return ("INFO: /gw_search: GnssChannelizedSearch[/gw_search]: PRN %d snr %.1f dop -17631 | hop %d coarse 1 refine +0.07 nh -1 -> cp0 1\n"
            % (prn, snr, hop))


PASS = ("INFO: /gw_search: GnssChannelizedSearch[/gw_search]: pass best snr 3.50 (PRN 133), threshold 6.00, pure-noise ceiling ~3.13, "
        "done 377 ms after its snapshot closed (8 PRNs, 32 Doppler bins, 3 channels, 0 ms refining)\n")
EPOCH = "INFO: cudaGnssChordTrack: record epoch from the TELESCOPE, frame0_utc 1795132800.000000000 (live GPS time0)\n"
HOPS = 122880000 // 64  # hops per second


class KotekanTest(unittest.TestCase):
    def write(self, text, frame0_log_text=""):
        d = tempfile.mkdtemp()
        p, f0 = os.path.join(d, "sa-kotekan.log"), os.path.join(d, "gw_1202.log")
        with open(p, "w") as fh:
            fh.write(text)
        with open(f0, "w") as fh:
            fh.write(frame0_log_text)
        return p, f0

    def test_no_frame0_holds_the_offset(self):
        p, f0 = self.write(kline(1443, 1000 * HOPS), "Traceback (most recent call last):\n")
        kr = I.KotekanReader(p, f0, None, from_start=True)
        dets, h = kr.read(2e9, 1 << 20)
        self.assertEqual((len(dets), kr.tail.st.get("off", 0), kr.undated), (0, 0, True))
        with open(f0, "w") as fh:
            fh.write("gnss_observables: F-engine sample 0 at 1795132800.000000000\n")
        dets, _ = I.KotekanReader(p, f0, kr.state(), from_start=True).read(2e9, 1 << 20)
        self.assertEqual(len(dets), 1)  # read again once frame0 is known

    def test_stream_frame0_and_search_segments(self):
        t0 = 3000
        text = EPOCH + kline(1696, t0 * HOPS) + PASS * 30 + kline(1696, (t0 + 60) * HOPS)  # 30 passes in 60 s: alive
        text += PASS * 5 + kline(133, (t0 + 600) * HOPS)  # 5 passes in 540 s: stalled
        p, f0 = self.write(text)
        kr = I.KotekanReader(p, f0, None, from_start=True, pass_interval_s=2.0)
        dets, _ = kr.read(2e9, 1 << 20)
        self.assertEqual(len(dets), 3)
        self.assertAlmostEqual(dets[0, 0], 1795132800.0 + t0, places=3)
        f = 1795132800.0
        self.assertEqual(kr.srch.tolist(), [[f + t0, f + t0 + 60], [f + t0 + 600, f + t0 + 600]])
        self.assertEqual(kr.state()["frame0"], 1795132800.0)


class GateTest(unittest.TestCase):
    def sat(self, c, name="DIGUI-61"):
        s = S.bootstrap(name, 64000, {"status": "transmitting"})
        s.update(incl=86.5, track_lat_min=[58.2, 59.0, 60.5], south_miss_lat=[50.1, 52.3], switch_lat=[59.75, 59.70])
        c.st["sats"][name] = s
        return s

    def test_learned_at_the_highest_switch_and_proposed_after_standing(self):
        c = T.census(tempfile.mkdtemp())
        s = self.sat(c)
        c.learn_gate(T.NOW, "DIGUI-61", s)
        self.assertEqual(s["gate"]["kind"], "learned")
        self.assertGreaterEqual(s["gate"]["lat"], 59.7)  # not the lowest latitude heard (58.2)
        self.assertEqual(c.props, [])  # census-only
        c.learn_gate(T.NOW + 6 * 86400.0, "DIGUI-61", s)
        self.assertEqual(c.props, [])
        c.learn_gate(T.NOW + 7 * 86400.0, "DIGUI-61", s)
        self.assertEqual([p["kind"] for p in c.props], ["gate"])
        self.assertEqual(c.props[0]["lat_gate"]["kind"], "learned")
        c.clear_gate(T.NOW + 8 * 86400.0, "DIGUI-61", 64000, s, dict(lat=[48.5, 55.0], t0=T.NOW + 8 * 86400.0), "site A")
        self.assertIsNone(s["gate"])
        self.assertEqual([p["kind"] for p in c.props], ["gate", "gate_withdrawn"])
        self.assertIn("gate_cleared", kinds(c))

    def test_cleared_before_standing_never_proposed(self):
        c = T.census(tempfile.mkdtemp())
        s = self.sat(c, "DIGUI-166")
        c.learn_gate(T.NOW, "DIGUI-166", s)
        c.clear_gate(T.NOW + 6600.0, "DIGUI-166", 64000, s, dict(lat=[48.5, 55.0], t0=T.NOW + 6600.0), "site A")
        c.learn_gate(T.NOW + 8 * 86400.0, "DIGUI-166", s)
        self.assertEqual(c.props, [])

    def test_no_gate_from_one_switch_or_a_southern_track(self):
        c = T.census(tempfile.mkdtemp())
        s = self.sat(c)
        s["switch_lat"] = [59.7]
        c.learn_gate(T.NOW, "DIGUI-61", s)
        self.assertIsNone(s["gate"])
        s["switch_lat"], s["track_lat_min"] = [59.7, 59.75], [50.0, 59.0, 60.0]
        c.learn_gate(T.NOW, "DIGUI-61", s)
        self.assertIsNone(s["gate"])


class ThetaTest(unittest.TestCase):
    def setup(self, offsets):
        c = T.census(tempfile.mkdtemp())
        for i, off in enumerate(offsets):
            n = "DIGUI-%d" % (300 + i)
            c.lib[n] = {"status": "transmitting", "catnum": 70000 + i, "g2_phase": 10 + i, "theta_us": 1.0}
            s = c.st["sats"][n] = S.bootstrap(n, 70000 + i, c.lib[n])
            s["theta"] = [[T.NOW - 86400.0, 1.0 + off]]
        s = c.st["sats"]["DIGUI-125"]
        s["period_s"] = 6480.0
        c.lib["DIGUI-125"]["theta_us"] = 4.195
        c.st["priors"]["67065"] = [[P("2026-12-09T10:00:00"), 2.52 + 0.0534, 0.0534], [P("2026-12-09T12:00:00"), 2.55 + 0.0534, 0.0534]]
        c.events, c.props = [], []
        c.theta_events(P("2026-12-09T13:00:00"))
        return c

    def test_convention_mismatch_proposes_nothing(self):
        c = self.setup([2.5] * 12)  # 12-09: median +2.5 us
        self.assertEqual(kinds(c), ["theta_convention"])
        self.assertEqual(c.props, [])

    def test_population_centred_proposes(self):
        c = self.setup([0.01, -0.02, 0.03, 0.0, -0.01, 0.02, -0.03, 0.01, 0.0, -0.01, 0.02])
        self.assertEqual(kinds(c), ["theta_jump"])
        self.assertEqual([p["kind"] for p in c.props], ["theta"])

    def test_too_few_satellites(self):
        c = self.setup([0.0] * 3)
        self.assertEqual(kinds(c), ["theta_convention"])


class FirstThetaTest(unittest.TestCase):
    """The pass feed's priors carry the theta_lib they were fitted against (0 without one)."""

    def census(self):
        c = T.census(tempfile.mkdtemp())
        c.lib["DIGUI-224"] = {"status": "transmitting", "catnum": 101186, "g2_phase": 599}
        c.events, c.props = [], []
        return c

    def test_first_theta_proposed_once(self):
        c = self.census()
        q = dict(t_end=P("2026-12-09T10:00:00"), clk_off_us=905.94, th_lib=0.0, name="DIGUI-224")
        for _ in range(2):
            c.fold_priors(P("2026-12-09T13:00:00"), {101186: q}, 0.0557)
        self.assertEqual([(p["kind"], p["sat"], p["theta_us"]) for p in c.props], [("theta", "DIGUI-224", 905.884)])
        self.assertEqual(kinds(c), ["first_theta"])
        self.assertNotIn("101186", c.st["priors"])  # nothing to compare a site theta with yet

    def test_prior_shifted_onto_the_library_theta(self):
        c = self.census()
        c.lib["DIGUI-224"]["theta_us"] = 906.0
        q = dict(t_end=P("2026-12-09T10:00:00"), clk_off_us=905.94, th_lib=0.0, name="DIGUI-224")
        c.fold_priors(P("2026-12-09T13:00:00"), {101186: q}, 0.0557)
        self.assertEqual(c.props, [])
        t_end, clk, rx = c.st["priors"]["101186"][0]
        self.assertAlmostEqual(clk, -0.06, places=6)

    def test_prior_without_th_lib_kept_as_before(self):
        c = self.census()
        q = dict(t_end=P("2026-12-09T10:00:00"), clk_off_us=2.5, name="DIGUI-224")
        c.fold_priors(P("2026-12-09T13:00:00"), {101186: q}, 0.0557)
        self.assertEqual(c.st["priors"]["101186"], [[q["t_end"], 2.5, 0.0557]])
        self.assertEqual(c.props, [])


class ImpliedAndLedgerTest(unittest.TestCase):
    def test_plan_not_repeated_at_later_runs(self):
        c = T.census(tempfile.mkdtemp())
        cur = {"about": "x.", "satellites": {}}
        slots = {"DIGUI-215": dict(catnum=1, unit="p4", slot=3, placed=True, on_station=True, g2=1093, status="predicted")}
        got = []
        for k in range(3):
            c.events = []
            c.implied(T.NOW + 600 * k, cur, slots, {"prns": {1094}}, 0.738)
            got.append(sorted(kinds(c)))
        self.assertEqual(got, [["implied_add", "implied_plan"], [], []])

    def test_late_lines_join_the_gzipped_day(self):
        c = T.census(tempfile.mkdtemp())
        sd = os.path.join(c.a.out_dir, "site")
        os.makedirs(sd)
        with gzip.open(os.path.join(sd, "ledger_20261209.jsonl.gz"), "wt") as fh:
            fh.write("x\n" * 1500)
        with open(os.path.join(sd, "ledger_20261209.jsonl"), "w") as fh:
            fh.write("late\n" * 3)
        c.st["gzip_day"] = "20261210"
        c.gzip_old(P("2026-12-11T01:05:00"))
        with gzip.open(os.path.join(sd, "ledger_20261209.jsonl.gz"), "rt") as fh:
            lines = fh.read().splitlines()
        self.assertEqual((len(lines), lines[-1]), (1503, "late"))
        self.assertFalse(os.path.exists(os.path.join(sd, "ledger_20261209.jsonl")))


class RenameTest(unittest.TestCase):
    def test_state_follows_the_catnum(self):
        c = T.census(tempfile.mkdtemp())
        s = c.st["sats"]["GUOWANG-30 OBJECT C"] = S.bootstrap("GUOWANG-30 OBJECT C", 68001, None)
        s["n"]["C"] = 4
        c.status_proposal(T.NOW, "GUOWANG-30 OBJECT C", s, dict(kind="stop", at=C.iso(T.NOW), evidence=["site C"]))
        self.assertEqual(c.props, [])  # no new_entry under a placeholder name
        self.assertIn("provisional_name_held", kinds(c))
        c.renames(T.NOW, {68001: "DIGUI-247"})
        self.assertNotIn("GUOWANG-30 OBJECT C", c.st["sats"])
        self.assertEqual(c.st["sats"]["DIGUI-247"]["n"]["C"], 4)
        self.assertIn("renamed", kinds(c))


class OmmSetsTest(unittest.TestCase):
    def test_newest_across_both_caches(self):
        a, b = tempfile.mkdtemp(), tempfile.mkdtemp()
        for d, stamps in ((a, ["20261205T100000Z"]), (b, ["20261205T100000Z", "20261209T100000Z"])):
            for st in stamps:
                open(os.path.join(d, "gp_hulianwang_%s.csv" % st), "w").close()
        p = I.elements_path(P("2026-12-09T11:00:00"), a, b)
        self.assertTrue(p.startswith(b) and p.endswith("20261209T100000Z.csv"))  # the site's fetch stopped on 12-05
        p = I.elements_path(P("2026-12-06T00:00:00"), a, b)
        self.assertTrue(p.startswith(a))  # the same fetch in both: the site's copy


DECODED_269 = os.path.join(HERE, "fixtures", "decoded_269.jsonl")
TOE_269 = 1796855996.0  # 12-09 21:59:56Z: an issue of DIGUI-132 (67240, code 269), 58 m from its TLE
OMM_269 = os.path.join(HERE, "fixtures", "omm_269")  # the 12-09 16:25Z set's DIGUI-132 and the four above


class IssueSenderTest(unittest.TestCase):
    """issue_senders() on decoded pages of code 269 and the 12-09 16:25Z elements; foreign()'s routing."""

    @classmethod
    def setUpClass(cls):
        cls.empty = tempfile.mkdtemp()
        cls.c = T.census(tempfile.mkdtemp(), "--omm-dir", OMM_269, "--vm-omm-dir", cls.empty)
        _, cls.sats = cls.c.elements(P("2026-12-10T00:00:00"))
        cls.name_of = {67240: "DIGUI-132", 67065: "DIGUI-125", 67063: "DIGUI-123", 66412: "DIGUI-96",
                       65173: "DIGUI-67"}
        cls.gt = np.arange(TOE_269 - 900.0, TOE_269 + 900.0, 10.0)
        cls.geo = K.sample(cls.sats, cls.gt, K.site_frame())
        cls.lines = I.decoded_window(DECODED_269, TOE_269 - 400.0, TOE_269 + 400.0)[269]

    def test_the_log_window_reads_only_its_times(self):
        w = I.decoded_window(DECODED_269, TOE_269, TOE_269 + 60.0)[269]
        self.assertTrue(w and all(TOE_269 <= x[0] <= TOE_269 + 60.0 for x in w))
        self.assertEqual(I.decoded_window(DECODED_269 + ".missing", 0.0, 1e10), {})

    def test_a_decoded_issue_names_its_sender(self):
        got = self.c.issue_senders(self.lines, TOE_269 - 400.0, TOE_269 + 400.0, self.sats, self.name_of, self.geo,
                                   self.gt)
        self.assertEqual(list(got), ["DIGUI-132"])

    def test_no_object_near_the_issue_names_no_one(self):
        sats = {c: s for c, s in self.sats.items() if c != 67240}
        got = self.c.issue_senders(self.lines, TOE_269 - 400.0, TOE_269 + 400.0, sats, self.name_of, self.geo,
                                   self.gt)
        self.assertEqual(got, {})

    def routed(self, holders, by_issue):
        c = T.census(tempfile.mkdtemp(), "--omm-dir", OMM_269, "--vm-omm-dir", self.empty)
        c.st["sats"].update({"DIGUI-132": S.bootstrap("DIGUI-132", 67240, None)})
        t = TOE_269 + np.arange(300.0)
        R = dict(t=t, dop_rec_hz=np.zeros(300), cn0_prompt_dbhz=np.full(300, 45.0))
        c.st["u_done"], c.t_b = t[0], t[-1] + 1.0
        c.events = []
        c.issue_senders = lambda *a: by_issue
        held = c.foreign(269, R, np.ones(300, bool), self.sats, {"DIGUI-132": 67240}, self.geo, self.gt, T.NOW,
                         [(0.0, 1, 0, None)], holders)
        return c, held

    def test_a_holder_named_by_its_issues_gets_the_track(self):
        c, held = self.routed(("DIGUI-132",), {"DIGUI-132": 2})
        self.assertEqual([(n, len(g)) for n, g in held], [("DIGUI-132", 300)])
        self.assertEqual([e["kind"] for e in c.events], ["holder_by_issue"])
        self.assertEqual(c.st["foreign"], [])

    def test_another_object_named_by_its_issues_is_an_unexpected_sender(self):
        c, held = self.routed(("DIGUI-96",), {"DIGUI-132": 2})
        self.assertEqual(held, [])
        self.assertEqual([(e["kind"], e["sat"], e["by"]) for e in c.events], [("unexpected_sender", "DIGUI-132", "issue")])
        self.assertEqual(c.st["foreign"][0]["names"], ["DIGUI-132"])


if __name__ == "__main__":
    unittest.main()
