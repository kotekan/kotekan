#!/usr/bin/env python3
"""gw_nav_table: which TLE record sent a decoded GuoWang issue, and on which shell.

Three issues the site receiver decoded on 2026-12-09, each with its sender's TLE positions on
the table's 10 s grid about toe (the element file of 02:43Z, gw_ephem_table.state_grid):

- an 86 deg satellite whose record lies at 7538 km, under the 7540 km that used to stand for
  "the 50 deg shell": the issue is its sender's on shell 86 (0.2 km), and 4259 km off on 50;
- a 50 deg satellite (0.2 km on shell 50);
- a satellite re-sending one old issue under every 5-minute boundary (its words did not change
  over three issues): it lies thousands of km from its record on either shell and gets no arc.

    /home/kvand/gnss/venv/bin/python test_gw_nav_table.py
"""

import os
import sys
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "guowang"))
import guowang1202_nav as gn  # noqa: E402
import gw_nav_table as nt  # noqa: E402
from gw_nav_predictor import GwNavPredictor  # noqa: E402

N_BITS = 316
CASES = {
    "shell86": dict(
        prn=556,
        name="DIGUI-85",
        toe=270000,
        pages={
            1: (
                "04b2222bf90022ef80000d42257e40000010628e500a7cc7fece60202b03"
                "afde35ff45cee000000"
            ),
            2: (
                "0ff85f4e2341011100001ee50b8fffb892d000001fa1853805b4c000003b"
                "be7be6b7feedffe41d0"
            ),
            3: (
                "64b5ff4e2340140d1209f7cff4a000003bcd61b00b00593a9c42f5144967"
                "78eca8f76afa2000000"
            ),
            4: (
                "2fcfb0000001203840000003ecad79dc02fa4d8190ec900c7de4034b2d08"
                "3233b2696df18000000"
            ),
        },
        t0_gpst=1480820394.0,
        pos=[
            (-2216263.1, -2560033.5, 6735202.8),
            (-2168377.1, -2516124.5, 6767190.4),
            (-2120227.0, -2472053.6, 6798549.0),
            (-2071817.1, -2427825.2, 6829275.8),
            (-2023151.6, -2383443.8, 6859368.0),
        ],
    ),
    "shell50": dict(
        prn=1611,
        name="DIGUI-87",
        toe=270000,
        pages={
            1: (
                "2142222bfd8022984ffbba82257e440000001dc25801cda00119404d7c20"
                "f0417d38435b0000000"
            ),
            2: (
                "0ff83f692341591100001faeccb3fe97c87000001c215ff8296d0000013b"
                "befc46390001fff2f9c"
            ),
            3: (
                "48b2224e2340140d12090be7ff40000000437c161a26a77ede8173cbe59d"
                "49d058f3db7bb000008"
            ),
            4: (
                "2fcfb0000001203840000003a79a6e6e0097f58203b36ffbab4000a32506"
                "5765e75e161f8000000"
            ),
        },
        t0_gpst=1480820394.0,
        pos=[
            (-3508120.7, -3409726.1, 5711843.9),
            (-3454300.0, -3452816.6, 5718750.8),
            (-3400220.8, -3495664.8, 5725121.8),
            (-3345887.7, -3538267.0, 5730956.2),
            (-3291305.6, -3580619.6, 5736253.4),
        ],
    ),
    "stale": dict(
        prn=1586,
        name="DIGUI-110",
        toe=267600,
        pages={
            1: (
                "23c222256d8029aaf291940225091400000045f26805e46fff857fe20025"
                "d04184f842d68000000"
            ),
            2: (
                "8ff83fce2339e11100000063c94bff6a67d000001c279c2ff7d70000003b"
                "befc484000ffffce418"
            ),
            3: (
                "fcb2225121400e0316050972fda000003c489ab58dd4a49342c21fe11a32"
                "d0e8d4fc55d6d000000"
            ),
            4: (
                "2fcfb0000001203840000003d0bc9d7c01563f8083dfb00e9e6001afb206"
                "4c2a06621ca60000000"
            ),
        },
        t0_gpst=1480817994.0,
        pos=[
            (-3256424.1, -3663083.4, 5703385.3),
            (-3211351.7, -3715097.1, 5695315.8),
            (-3166056.4, -3766831.2, 5686712.4),
            (-3120541.8, -3818281.2, 5677575.9),
            (-3074811.9, -3869442.6, 5667907.2),
        ],
    ),
}


def issue(c):
    """(words, TLE record) of a case."""
    eph = gn.Ephemeris(shell=50)
    for page, hexes in c["pages"].items():
        bits = "".join(format(int(h, 16), "04b") for h in "".join(hexes))[:N_BITS]
        payload = np.array([int(b) for b in bits], dtype=np.uint8)
        eph.add(types.SimpleNamespace(page=page, sow=c["toe"] + 12, payload=payload))
    rec = dict(
        prn=c["prn"],
        name=c["name"],
        t0_gpst=c["t0_gpst"],
        t1_gpst=c["t0_gpst"] + 40.0,
        dt=10.0,
        pos=[list(p) for p in c["pos"]],
        vel=[[0.0, 0.0, 0.0]] * len(c["pos"]),
        clk_s=0.0,
    )
    return eph, eph.words(c["toe"]), rec


# DIGUI-69 (code 1006) on 2026-12-26: its page-1 toc_count runs 120 s ahead of its page times, so
# the pages first sent at 520692 are issue 520800's. Pages 1-4 of two cycles; its TLE's positions
# on the 10 s grid about that toe.
AHEAD_CYCLES = {
    520608: (
        "03022354c0bfafba90064dc22a96f00000002cecffecfb4006061fa32403bfde20ff4560a000000",
        "0ffba00a2650011180001e5157affff1e39000001f9332cfa88c4000003be07be62600db7fda4f0",
        "4883ee2a172801fd0c02fcca28800000373ae4198672a4af9f01f3eaf757630370f77482900002c",
        "0000000000000000400000042f40d46afa4affc38e19d0015c4ffb08fd0935da2fe8d67d0000000",
    ),
    520692: (
        "03022354c43fafbc480580e22a988000000066112008794804c17fbb10034fde187f45b4e000000",
        "0ffbbfe82650411180001ee39367fff142b800001f9662b7bbfe0000013be07be34e00d0ffeb5a8",
        "4882f12c162904fe0d02f7d1d7a000003bb2431a4e72a3ce2a02da45f857928524d580e0effffe8",
        "000000000000000040000003cdc9de95026473017453a00f08a002bb9607ba079c3e9ace8000000",
    ),
}
AHEAD_REC = dict(
    prn=1006,
    name="DIGUI-69",
    t0_gpst=1482280794.0,
    t1_gpst=1482280834.0,
    dt=10.0,
    pos=[
        (-3242862.9, -1913201.4, 6531396.2),
        (-3185696.6, -1886663.2, 6567080.3),
        (-3128197.8, -1860034.7, 6602154.0),
        (-3070371.7, -1833318.8, 6636614.2),
        (-3012223.5, -1806518.5, 6670457.5),
    ],
)
# (sow, page, payload), each cycle followed by its repeat: page 1's toc_count (bits 25-40) one more
AHEAD = [
    (t0 + 12 * k + 3 * i, i + 1, int(h, 16) + (k << 275 if i == 0 else 0))
    for t0, cycle in AHEAD_CYCLES.items()
    for k in (0, 1)
    for i, h in enumerate(cycle)
]


def ahead(rows):
    eph = gn.Ephemeris(shell=50)
    for sow, page, v in rows:
        payload = np.array([int(b) for b in format(v, "0316b")], dtype=np.uint8)
        eph.add(types.SimpleNamespace(page=page, sow=sow, payload=payload))
    return eph


class MessageClock(unittest.TestCase):
    """Pages are keyed by the issue their sender's message clock is in."""

    def test_the_lead_is_page_1_s(self):
        self.assertEqual(ahead(AHEAD[:1]).lead, 120)
        # the same page level with its message clock, and sent again after it
        self.assertEqual(ahead([(520728, 1, AHEAD[0][2])]).lead, 0)
        self.assertEqual(ahead([(520740, 1, AHEAD[0][2])]).lead, 0)

    def test_the_issue_is_found_on_its_sender(self):
        eph = ahead(AHEAD)
        self.assertEqual(sorted(eph.pages), [520500, 520800])
        self.assertTrue(eph.complete(520800))
        like, shell = nt.sender(eph.words(520800), [AHEAD_REC])
        self.assertIs(like, AHEAD_REC)
        self.assertEqual(shell, 86)

    def test_a_pass_may_start_on_any_page(self):
        whole = ahead(AHEAD).words(520800)
        # pages 2-4 of the new issue before its first page 1
        eph = ahead([r for r in AHEAD if r[0] >= 520695])
        self.assertEqual(sorted(eph.pages), [520800])
        self.assertEqual(eph.words(520800), whole)

    def test_the_next_sender_of_the_code_starts_without_a_lead(self):
        eph = ahead(AHEAD)
        eph.add(types.SimpleNamespace(page=2, sow=522000, payload=eph.pages[520800][2]))
        self.assertIsNone(eph.lead)
        self.assertNotIn(521700, eph.pages)

    def test_nav_decode_keeps_an_issue_ahead_of_its_pages(self):
        pred = GwNavPredictor()
        for cycle in (AHEAD[8:12], AHEAD[12:]):
            sym = []
            for sow, page, v in cycle:
                bits = [int(b) for b in format(page, "03b") + format(sow, "020b")]
                bits += [int(b) for b in format(v, "0316b")]
                bits += [int(b) for b in format(gn.crc24q(bits), "024b")]
                sym += list(gn._preamble_symbols()) + list(gn.conv_encode(bits))
            obs = dict(utc_ref=float(cycle[0][0]), rec_dt=1e-3, br=1, phase=0)
            pred.ingest(1006, dict(obs, bits=[[k, x] for k, x in enumerate(sym)]))
        self.assertEqual(pred.ephemeris(1006)["toe"], 520800)

    def test_held_pages_are_bounded(self):
        eph = gn.Ephemeris(shell=50)
        for k in range(1000):
            eph.add(types.SimpleNamespace(page=2, sow=3 * k, payload=None))
        self.assertLessEqual(len(eph.held), gn.PASS_GAP_S // 3 + 1)


class Clock(unittest.TestCase):
    """The broadcast clock's reference time and fill."""

    @staticmethod
    def words(toe, toc, af0=0.0, af1=0.0):
        return dict(toe=toe, toc_count=toc // 12 - 1, af0=af0, af1=af1)

    def test_across_the_end_of_the_week(self):
        clock = gn.Ephemeris(shell=50).clock
        # toe in the week's last 5 minutes, toc in the next week's first
        w = self.words(604500, 12, 1e-6, 1e-9)
        self.assertAlmostEqual(clock(w, 604750), 1e-6 - 62e-9, places=15)
        # a page 1 three and a half days old (DIGUI-156, 2026-12-27)
        w = self.words(30600, 319848, -6.4891e-6, -9.0e-12)
        self.assertAlmostEqual(clock(w, 30600), -9.3291e-6, places=9)
        self.assertTrue(gn.old_clock(w))

    def test_a_level_clock_is_not_old(self):
        for toe, toc in ((30600, 30600), (30600, 30900), (30600, 30012), (0, 604500)):
            self.assertFalse(gn.old_clock(self.words(toe, toc)))
        self.assertTrue(gn.old_clock(self.words(30600, 29988)))

    def test_the_fill_is_no_clock(self):
        # DIGUI-16's af0 on 2026-12-24 22:20Z, and its next issue's
        self.assertFalse(gn.has_clock(dict(af0=67070209 * 2.0**-36)))
        self.assertTrue(gn.has_clock(dict(af0=0.1612e-6)))


class Sender(unittest.TestCase):
    def test_shell_86_under_the_old_radius_cut(self):
        eph, w, rec = issue(CASES["shell86"])
        self.assertLess(np.mean([np.linalg.norm(p) for p in rec["pos"]]), 7.54e6)
        like, shell = nt.sender(w, [rec])
        self.assertIs(like, rec)
        self.assertEqual(shell, 86)

    def test_shell_50(self):
        eph, w, rec = issue(CASES["shell50"])
        like, shell = nt.sender(w, [rec])
        self.assertIs(like, rec)
        self.assertEqual(shell, 50)

    def test_the_record_of_the_sender_among_a_code_s_satellites(self):
        _, w, rec = issue(CASES["shell86"])
        _, _, other = issue(CASES["shell50"])
        other = dict(other, t0_gpst=rec["t0_gpst"], t1_gpst=rec["t1_gpst"])
        like, shell = nt.sender(w, [other, rec])
        self.assertIs(like, rec)
        self.assertEqual(shell, 86)

    def test_an_old_issue_sent_again_gets_no_arc(self):
        _, w, rec = issue(CASES["stale"])
        self.assertEqual(nt.sender(w, [rec]), (None, None))

    def test_an_old_clock_has_the_tle_record_s_sigma(self):
        eph, w, rec = issue(CASES["shell50"])
        for toc, sigma in (
            (w["toe"], nt.CLK_SIGMA_NAV_S),
            (w["toe"] - 7200, nt.CLK_SIGMA_TLE_S),
        ):
            r = nt.nav_record(
                1611, eph, dict(w, toc_count=toc // 12 - 1), 0.0, 10.0, rec, 50
            )
            self.assertEqual(r["clk_sigma_s"], sigma)

    def test_the_arc_is_on_the_matched_shell(self):
        for tag in ("shell86", "shell50"):
            c = CASES[tag]
            eph, w, rec = issue(c)
            like, shell = nt.sender(w, [rec])
            r = nt.nav_record(c["prn"], eph, w, 0.0, 10.0, like, shell)
            k = int(round((rec["t0_gpst"] + 20.0 - r["t0_gpst"]) / r["dt"]))
            d = np.linalg.norm(np.array(r["pos"][k]) - np.array(rec["pos"][2]))
            self.assertLess(d, 1e3, tag)
            self.assertEqual(r["name"], c["name"])
            self.assertEqual(r["source"], "nav")


SITE = (49.3199845, -119.62262691, 528.4)


def over_site(heights, t0=1000.0):
    """A nav arc on the 10 s grid whose satellite sits heights[k] m above the site's horizon
    plane at grid point k (below it when negative), 100 km east of the site."""
    lat, lon, h = SITE
    rx = nt._ecef_of_llh(lat, lon, h)
    up = np.array(
        [
            np.cos(np.radians(lat)) * np.cos(np.radians(lon)),
            np.cos(np.radians(lat)) * np.sin(np.radians(lon)),
            np.sin(np.radians(lat)),
        ]
    )
    east = np.array([-np.sin(np.radians(lon)), np.cos(np.radians(lon)), 0.0])
    # 100 km east as well: straight overhead, the azimuth is undefined.
    pos = [list(np.array(rx) + z * up + 1e5 * east) for z in heights]
    n = len(heights)
    return dict(
        prn=1941,
        catnum=66953,
        source="nav",
        t0_gpst=t0,
        t1_gpst=t0 + 10.0 * (n - 1),
        dt=10.0,
        pos=pos,
        vel=[[0.0, 7e3, 0.0]] * n,
    )


class Horizon(unittest.TestCase):
    def test_an_arc_ends_where_its_sender_sets(self):
        # 12-11, code 1941: DIGUI-114's arc ran on 15 deg below the horizon under DIGUI-38.
        r = nt.above_horizon(over_site([5e5, 3e5, 1e5, -1e5, -3e5]), SITE)
        self.assertEqual((r["t0_gpst"], r["t1_gpst"]), (1000.0, 1020.0))
        self.assertEqual((len(r["pos"]), len(r["vel"])), (3, 3))

    def test_an_arc_starts_where_its_sender_rises(self):
        r = nt.above_horizon(over_site([-2e5, 1e5, 2e5, 3e5]), SITE)
        self.assertEqual((r["t0_gpst"], r["t1_gpst"]), (1010.0, 1030.0))

    def test_an_arc_below_the_horizon_is_dropped(self):
        self.assertIsNone(nt.above_horizon(over_site([-1e5, -2e5, 3e5]), SITE))

    def test_an_arc_above_the_horizon_is_kept_whole(self):
        a = over_site([1e5, 2e5, 3e5])
        self.assertEqual(nt.above_horizon(a, SITE), a)


EPOCH = 1480000000.0


def tle_rec(catnum, t0=1000.0, n=31):
    return dict(
        prn=1586,
        name="DIGUI-%d" % catnum,
        catnum=catnum,
        t0_gpst=t0,
        t1_gpst=t0 + 10.0 * (n - 1),
        dt=10.0,
        pos=[[7e6 + k, 0.0, 0.0] for k in range(n)],
        vel=[[0.0, 7e3, 0.0]] * n,
        clk_s=-5e-6,
        tle_epoch_gpst=EPOCH,
    )


def arc_rec(catnum, t0, t1, clk_s):
    n = int(round((t1 - t0) / 10.0)) + 1
    return dict(
        tle_rec(catnum, t0, n),
        source="nav",
        clk_s=clk_s,
        clk_sigma_s=nt.CLK_SIGMA_NAV_S,
        toe_gpst=0.5 * (t0 + t1),
    )


def term(catnum, first_lock, fit_to, clk_s, ended=False, gated=True, epoch=EPOCH):
    return dict(
        prn=1586,
        catnum=catnum,
        tle_epoch_gpst=epoch,
        first_lock_gpst=first_lock,
        fit_from_gpst=first_lock,
        fit_to_gpst=fit_to,
        ended=ended,
        gated=gated,
        clk_sigma_s=1e-7,
        corr=dict(
            along_dt_s=0.02,
            dR_m=0.0,
            dN_m=0.0,
            clk_s=clk_s,
            clk_rate=0.0,
            clk_ref_gpst=0.5 * (first_lock + fit_to),
            src="site",
        ),
    )


def by_cat(doc, key="records_corr"):
    out = {}
    for r in doc[key]:
        out.setdefault((r["catnum"], r.get("source", "tle")), []).append(r)
    return out


class Build(unittest.TestCase):
    """build(): two satellites share code 1586; satellite 1 has a decoded arc over 1100..1200."""

    def setUp(self):
        self.tle = dict(
            schema="chord-gnss-gw-ephem/0", records=[tle_rec(1), tle_rec(2)]
        )
        self.nav = [arc_rec(1, 1100.0, 1200.0, 4.0e-6)]

    def test_an_arc_cuts_only_its_own_satellite(self):
        doc = nt.build(self.tle, self.nav)
        g = by_cat(doc, "records")
        self.assertEqual(
            [(r["t0_gpst"], r["t1_gpst"]) for r in g[(1, "tle")]],
            [(1000.0, 1100.0), (1200.0, 1300.0)],
        )
        self.assertEqual(
            [(r["t0_gpst"], r["t1_gpst"]) for r in g[(2, "tle")]], [(1000.0, 1300.0)]
        )
        self.assertNotIn("records_corr", doc)

    def test_a_satellite_without_an_arc_takes_its_term(self):
        doc = nt.build(self.tle, self.nav, [term(2, 1050.0, 1150.0, -125e-6)])
        self.assertEqual(doc["schema"], "chord-gnss-gw-ephem/1")
        self.assertEqual(doc["records"], [nt.SENTINEL])
        r = by_cat(doc)[(2, "tle")][0]
        self.assertEqual((r["clk_s"], r["clk_sigma_s"]), (0.0, 1e-7))
        self.assertEqual(r["corr"]["clk_s"], -125e-6)
        self.assertEqual(r["name"], "DIGUI-2")
        self.assertNotIn("corr", by_cat(doc)[(1, "tle")][0])
        self.assertEqual(doc["site_corr"], dict(tle_records=1, arcs=0, own=0))
        self.assertNotIn("corr", nt.build(self.tle, self.nav)["records"][-1])

    def test_terms_of_other_elements_passes_or_ungated_are_not_applied(self):
        for t in (
            term(2, 1050.0, 1150.0, -1e-4, epoch=EPOCH + 5.0),
            term(2, 300.0, 500.0, -1e-4, ended=True),
            term(2, 1050.0, 1150.0, -1e-4, gated=False),
        ):
            doc = nt.build(self.tle, self.nav, [t])
            self.assertNotIn("corr", by_cat(doc)[(2, "tle")][0])

    def test_an_arc_takes_the_measured_clock_only_past_the_disagreement(self):
        def check(err, n=100):
            return [dict(catnum=1, prn=1586, toe_gpst=1150.0, n_rows=n, arc_err_us=err)]

        for checks in (check(0.1), check(1.4, n=10), []):
            doc = nt.build(self.tle, self.nav, [], checks)
            self.assertNotIn("corr", by_cat(doc)[(1, "nav")][0])
        # a TLE-based term alone never touches an arc: its clock carries the TLE's orbit error
        doc = nt.build(self.tle, self.nav, [term(1, 1050.0, 1250.0, 5.6e-6)])
        self.assertNotIn("corr", by_cat(doc)[(1, "nav")][0])
        doc = nt.build(self.tle, self.nav, [], check(1.4))
        r = by_cat(doc)[(1, "nav")][0]
        self.assertAlmostEqual(r["corr"]["clk_s"], -1.4e-6)
        self.assertEqual(
            (r["corr"]["along_dt_s"], r["corr"]["src"], r["corr"]["clk_ref_gpst"]),
            (0.0, "site arc check", 1150.0),
        )
        self.assertEqual(r["clk_sigma_s"], nt.SITE_ARC_SIGMA_S)
        self.assertEqual(doc["site_corr"], dict(tle_records=0, arcs=1, own=0))
        self.assertEqual(
            self.nav[0]["clk_sigma_s"], nt.CLK_SIGMA_NAV_S
        )  # input untouched

    def test_an_arc_takes_the_clock_the_site_measures_now(self):
        # the arc's clock is 4 us at 1400 s (toe + 250), + 1 ns/s
        self.nav[0].update(nav_bias_s=4.0e-6, nav_drift=1e-9)
        chk = [dict(catnum=1, prn=1586, toe_gpst=1150.0, n_rows=300, arc_err_us=0.0)]

        def corr(clk_us, checks=(), catnum=1):
            clocks = {catnum: dict(catnum=catnum, gpst=1100.0, clk_us=clk_us)}
            doc = nt.build(self.tle, self.nav, [], checks, clocks=clocks)
            return by_cat(doc)[(1, "nav")][0].get("corr")

        # 3.7 us at the measurement's time: right to 0.1 us, then 187.6 and 973 us off
        self.assertIsNone(corr(3.6))
        self.assertAlmostEqual(corr(3.7 + 187.6)["clk_s"], 187.6e-6)
        self.assertAlmostEqual(corr(3.7 - 973.0)["clk_s"], -973e-6)
        # the frame is 2 ms: an error of -1100 us is one of 900
        self.assertAlmostEqual(corr(3.7 + 1100.0)["clk_s"], -900e-6)
        # it goes before the issue's own rows, and is this satellite's only
        self.assertEqual(corr(191.3, chk)["src"], "site arc check")
        self.assertIsNone(corr(191.3, chk, catnum=2))

    def test_the_site_s_clocks_expire(self):
        now = 1798000000.0
        g = now - 315964800 + 18
        c = [dict(catnum=n, gpst=g - age, clk_us=1.0) for n, age in ((1, 60), (2, 901))]
        live = dict(generated_unix=now - 10.0, sat_clocks=c)
        self.assertEqual(nt.site_clocks(live, now), {1: c[0]})
        self.assertEqual(nt.site_clocks(live, now + nt.SITE_STALE_S), {})
        self.assertEqual(nt.site_clocks(None, now), {})
        self.assertEqual(nt.site_clocks(dict(generated_unix=now), now), {})

    def test_a_running_term_reaches_minutes_not_the_next_orbit(self):
        far = 1000.0 - nt.SITE_REACH_S - 60.0  # last fitted row long before the record
        doc = nt.build(self.tle, self.nav, [term(2, far - 600.0, far, -1e-4)])
        self.assertNotIn("corr", by_cat(doc)[(2, "tle")][0])
        doc = nt.build(self.tle, self.nav, [term(2, 900.0, 1000.0 - 60.0, -1e-4)])
        self.assertIn("corr", by_cat(doc)[(2, "tle")][0])

    def test_a_stale_feed_gives_nothing(self):
        live = dict(
            generated_unix=5000.0,
            terms=[term(2, 1050.0, 1150.0, -1e-4)],
            arc_checks=[1],
        )
        self.assertEqual(len(nt.site_live(live, 5000.0 + nt.SITE_STALE_S - 1)[0]), 1)
        self.assertEqual(nt.site_live(live, 5000.0 + nt.SITE_STALE_S + 1), ([], []))
        self.assertEqual(nt.site_live(None, 5000.0), ([], []))

    def test_the_arc_offset_from_the_site_only_when_it_is_measured(self):
        live = dict(
            generated_unix=5000.0,
            clock_offset_us=0.47,
            rx_const_us=0.066,
            rx_const_n=45,
            terms=[],
            arc_checks=[1],
        )
        self.assertAlmostEqual(nt.arc_offset_s(0.47, live, 5010.0), 0.404e-6)
        for bad in (
            dict(rx_const_n=5),
            dict(rx_const_us=None),
            dict(generated_unix=4000.0),
        ):
            self.assertAlmostEqual(
                nt.arc_offset_s(0.47, dict(live, **bad), 5010.0), 0.47e-6, places=15
            )
        self.assertAlmostEqual(nt.arc_offset_s(0.47, None, 5010.0), 0.47e-6, places=15)
        # The feed measures against its own reference, never against what the writer wrote, so
        # the writer's configured offset does not enter (no loop): only the feed's does.
        self.assertAlmostEqual(nt.arc_offset_s(0.40, live, 5010.0), 0.404e-6, places=15)

    def test_terms_move_with_the_arcs_offset(self):
        # The feed's terms are on its reference scale (0.47 us less its constant), as the arcs at
        # 0.47 are; arcs written at another offset take the terms along by the difference.
        t = [term(2, 1050.0, 1150.0, -125e-6)]
        r0 = by_cat(nt.build(self.tle, self.nav, t))[(2, "tle")][0]
        r1 = by_cat(nt.build(self.tle, self.nav, t, term_shift_s=-0.066e-6))[
            (2, "tle")
        ][0]
        self.assertAlmostEqual(
            r1["corr"]["clk_s"] - r0["corr"]["clk_s"], -0.066e-6, places=15
        )
        self.assertEqual(t[0]["corr"]["clk_s"], -125e-6)  # the feed's term is untouched

    def test_the_rewrite_key_moves_past_the_quanta_only(self):
        a = nt.site_key([term(2, 1050.0, 1150.0, -125e-6)])
        self.assertEqual(a, nt.site_key([term(2, 1050.0, 1160.0, -125e-6 + 1e-9)]))
        self.assertNotEqual(a, nt.site_key([term(2, 1050.0, 1150.0, -125e-6 + 20e-9)]))
        self.assertEqual(
            nt.site_key([term(2, 1050.0, 1150.0, -125e-6, gated=False)]), ()
        )


def own_xyz(t):
    """A forecast's motion (quadratic, so cubic Hermite reproduces it)."""
    tau = np.asarray(t, float) - 1000.0
    pos = np.stack([7e6 + 7e3 * tau, 2.0 * tau**2, np.zeros_like(tau)], 1)
    vel = np.stack([np.full_like(tau, 7e3), 4.0 * tau, np.zeros_like(tau)], 1)
    return pos, vel


def own_rec(catnum, t0=995.0, t1=1305.0):
    """A forecast pass off the TLE records' grid (5 s from it)."""
    t = np.arange(t0, t1 + 5.0, 10.0)
    pos, vel = own_xyz(t)
    return dict(
        catnum=catnum,
        prn=1586,
        t0_gpst=t0,
        t1_gpst=float(t[-1]),
        dt=10.0,
        pos=pos.tolist(),
        vel=vel.tolist(),
        clk_s=2e-7,
        clk_rate=1e-11,
        clk_ref_gpst=1100.0,
        clk_sigma_s=3e-8,
        fit_epoch_gpst=EPOCH + 900.0,
        source="own",
    )


class Own(unittest.TestCase):
    """with_own(): satellite 2's TLE record (1000..1300) replaced by the forecast pass that spans
    it; satellite 1's forecast starts after its record does; satellite 1 has an arc."""

    def setUp(self):
        self.tle = dict(
            schema="chord-gnss-gw-ephem/0", records=[tle_rec(1), tle_rec(2)]
        )
        self.nav = [arc_rec(1, 1100.0, 1200.0, 4.0e-6)]
        self.own = dict(
            generated_unix=5000.0, records=[own_rec(2), own_rec(1, t0=1005.0)]
        )

    def test_a_forecast_replaces_the_tle_record_it_spans(self):
        t = nt.with_own(self.tle, self.own, 0.47e-6, 5100.0)
        r1, r2 = t["records"]
        self.assertNotIn("source", r1)
        self.assertEqual(r2["source"], "own")
        pos, vel = own_xyz(1000.0 + 10.0 * np.arange(31))
        np.testing.assert_allclose(np.array(r2["pos"]), pos, atol=1e-3)
        np.testing.assert_allclose(np.array(r2["vel"]), vel, atol=1e-4)
        self.assertAlmostEqual(r2["clk_s"], 2e-7 + 1e-11 * 50.0 + 0.47e-6, delta=1e-15)
        self.assertEqual((r2["name"], r2["clk_sigma_s"]), ("DIGUI-2", 3e-8))
        self.assertEqual((r2["t0_gpst"], r2["dt"], len(r2["pos"])), (1000.0, 10.0, 31))
        self.assertEqual(self.tle["records"][1]["pos"], tle_rec(2)["pos"])

    def test_a_stale_or_missing_forecaster_leaves_the_tle(self):
        self.assertIs(
            nt.with_own(self.tle, self.own, 0.0, 5000.0 + nt.OWN_STALE_S + 1), self.tle
        )
        self.assertIs(nt.with_own(self.tle, None, 0.0, 5000.0), self.tle)

    def test_newer_elements_far_from_the_forecast_stand(self):
        self.own["records"][0]["fit_epoch_gpst"] = EPOCH - 3600.0
        r = nt.with_own(self.tle, self.own, 0.0, 5100.0)["records"][1]
        self.assertNotIn("source", r)
        self.assertEqual(r["pos"], self.tle["records"][1]["pos"])
        self.assertGreater(r["own_off_km"], 1000.0)

    def test_newer_elements_near_the_forecast_do_not(self):
        self.own["records"][0]["fit_epoch_gpst"] = EPOCH - 3600.0
        pos, _ = own_xyz(1000.0 + 10.0 * np.arange(31))
        self.tle["records"][1]["pos"] = (pos + [0.0, 5e3, 0.0]).tolist()
        r = nt.with_own(self.tle, self.own, 0.0, 5100.0)["records"][1]
        self.assertEqual(r["source"], "own")

    def test_a_forecast_keeps_its_sigma_and_takes_no_tle_term(self):
        t = nt.with_own(self.tle, self.own, 0.0, 5100.0)
        doc = nt.build(t, self.nav, [term(2, 1050.0, 1150.0, -125e-6)])
        r = by_cat(doc)[(2, "own")][0]
        self.assertEqual(r["clk_sigma_s"], 3e-8)
        self.assertNotIn("corr", r)
        self.assertEqual(doc["site_corr"], dict(tle_records=0, arcs=0, own=0))

    def test_a_forecast_and_an_unchecked_arc_take_their_senders_history(self):
        self.tle["records"][1]["toe_gpst"] = 1150.0
        t = nt.with_own(self.tle, self.own, 0.0, 5100.0)
        sats = {c: dict(arc_err_us=1.4, n_issues=3, t_unix=1500.0) for c in (1, 2)}
        doc = nt.build(t, self.nav, [], sats=sats, now=5100.0)
        for r in (by_cat(doc)[(2, "own")][0], by_cat(doc)[(1, "nav")][0]):
            self.assertAlmostEqual(r["corr"]["clk_s"], -1.4e-6)
            self.assertEqual(
                (r["corr"]["src"], r["corr"]["n_issues"], r["corr"]["age_h"]),
                ("site arc history", 3, 1.0),
            )
            self.assertEqual(r["clk_sigma_s"], nt.SITE_ARC_SIGMA_S)
        self.assertEqual(doc["site_corr"], dict(tle_records=0, arcs=1, own=1))

    def test_an_arc_cuts_a_forecast_as_it_cuts_a_tle_record(self):
        own = dict(self.own, records=[own_rec(1)])
        doc = nt.build(nt.with_own(self.tle, own, 0.0, 5100.0), self.nav)
        g = by_cat(doc, "records")
        self.assertEqual(
            [(r["t0_gpst"], r["t1_gpst"]) for r in g[(1, "own")]],
            [(1000.0, 1100.0), (1200.0, 1300.0)],
        )


if __name__ == "__main__":
    unittest.main()
