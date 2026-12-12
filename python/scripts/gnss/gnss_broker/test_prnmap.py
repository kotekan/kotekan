"""Live PRN membership: the swap policy, exercised without a node or a sky.

    python3 -m gnss_broker.test_prnmap

The replay gate (scripts/gnss/broker_equiv.py) does not exercise this stage: its recordings
run with --prn-reconfig at the default, off. And a wrong decision here is not a bad number but
a slot swap, which throws away a working satellite's acquisition. So the policy is asserted
directly.

What is pinned:
  * a candidate below the admit mask (not a noise probe) evicts nobody, however long it
    waits, while a dead slot still goes to any satellite;
  * two unwanted satellites never trade a slot (the map is a fixed point, not a flip-flop);
  * a node that left the fleet's map (a restart, a missed post) is put back on it, alone and
    once per interval; a split with no reference -- no majority, nothing this broker posted
    -- or one still mid-crossing changes nothing (nothing here is per-node);
  * under --prn-rank boresight the same rules hold in separation over the look-ahead, so an
    approaching satellite holds a slot before it arrives and keeps it until it has passed.

@author Keith Vanderlinde
"""

import os
import sys
import types
from datetime import datetime, timezone

import yaml

from gnss_broker import prnmap, signals, sky

REPO = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")
)

_fails = []


def check(ok, what):
    print("  [%s] %s" % ("PASS" if ok else "FAIL", what))
    if not ok:
        _fails.append(what)


class Args(object):
    def __init__(self, **kw):
        self.prn_reconfig = "apply"
        self.prn_reconfig_poll_s = 60.0
        self.prn_reconfig_interval_s = 900.0
        self.prn_reconfig_admit_deg = 10.0
        self.prn_reconfig_evict_deg = 0.0
        self.prn_reconfig_timeout_s = 5.0
        self.prn_reconfig_lead_s = 2.0
        self.prn_reconfig_axis_max_age_s = 30.0
        self.hops_per_sec = 125000.0
        self.prn_reconfig_heartbeat_s = (
            1e18  # no heartbeat unless a check sets one (the heartbeat check)
        )
        self.noise_probes = 0
        self.signal = "GAL_E5A_Q_CS"
        self.prn_rank = "elevation"
        self.prn_rank_admit_sep_deg = 5.0
        self.prn_rank_evict_sep_deg = 10.0
        self.prn_rank_lookahead_s = 300.0
        self.__dict__.update(kw)


class Ctx(object):
    """Only what prnmap reads: args, trackers, detectors, t0, pred, fe_hop_now / fe_hop_t
    and its PrnMapState."""

    def __init__(self, slots, pred, t0=1000.0, **kw):
        self.args = Args(**kw)
        self.trackers = ["http://node1", "http://node2"]
        self.detectors = ["http://search1"]  # a follower: gets the map, is not polled
        self.t0 = t0
        self.pred = {p: (0.0, 0.0, el, 0.0, 0.0) for p, el in pred.items()}
        self.prnmap = prnmap.PrnMapState()
        # What the fake nodes hold. The stage clears its cache after every POST and decides
        # again only after a full sweep has read the map back, so the test models the nodes
        # applying it: that read-back loop is part of what is tested.
        self.node_state = list(slots)
        self.prnmap.maps = {ep: list(slots) for ep in self.trackers}
        self.prnmap.tried = {ep: t0 for ep in self.trackers}  # a complete sweep
        self.prnmap.poll_t = t0  # pre-swept: no HTTP in this test
        # The F-engine hop the deadline is built on, and when it was sampled. None models an
        # unknown axis, which must degrade to an unscheduled post, not to no post. fe_hop_t
        # defaults to t0: a status poll this cycle, stamped on the frozen cycle clock as the
        # broker does.
        self.fe_hop_now = (
            kw.pop("fe_hop_now", 1_000_000_000.0)
            if "fe_hop_now" in kw
            else 1_000_000_000.0
        )
        self.fe_hop_t = kw.pop("fe_hop_t", t0) if "fe_hop_t" in kw else t0


POSTS = []


def _no_get(url, timeout=5.0):
    raise AssertionError("the test pre-polls; no GET should happen: " + url)


CTX = [None]
LOGS = []


def _rec_log(msg, *a):
    LOGS.append(msg % a if a else msg)


def _rec_log_rl(key, msg, every_s=0.0):
    LOGS.append(msg)


def _rec_post(url, payload, timeout=5.0):
    POSTS.append((url, payload))
    if CTX[0] is not None:
        CTX[0].node_state = list(payload["prns"])  # the nodes apply it
    return {}


def run_cycle(ctx, t):
    """One broker cycle, with the read-back sweep already complete."""
    CTX[0] = ctx
    ctx.t0 = t
    ctx.prnmap.poll_t = t  # the sweep is stood in for below, so no HTTP happens
    ctx.prnmap.maps = {ep: list(ctx.node_state) for ep in ctx.trackers}
    ctx.prnmap.tried = {ep: t for ep in ctx.trackers}
    prnmap.stage_prn_membership(ctx)


BORE_AZ, BORE_EL = 180.0, 62.7  # the dishes' boresight (dish_coelev_deg -27.3)
T0 = 1000.0  # the boresight tests' first cycle


class FakeEphemeris(object):
    """predict_all over straight tracks along the boresight's meridian: {(sys, prn): (t0, t1,
    x0, v)}, predicted for t0 <= t <= t1 at az 180 and el 62.7 + x0 + v * (t - T0), so the
    separation from the boresight is |x0 + v * (t - T0)| deg."""

    @staticmethod
    def predict_all(eph, lat, lon, alt, t, mask_deg=0.0, health_gate=True):
        out = {}
        for key, (t0, t1, x0, v) in eph.items():
            if t0 <= t <= t1:
                out[key] = {"el": BORE_EL + x0 + v * (t - T0), "az": BORE_AZ}
        return out


def still(sep_deg):
    """A satellite parked sep_deg up the meridian from the boresight, always predicted."""
    return (0.0, 1e18, sep_deg, 0.0)


class BoreCtx(Ctx):
    """A --prn-rank boresight chain on constellation W, its ephemeris a FakeEphemeris of
    `tracks` ({prn: track})."""

    def __init__(self, slots, tracks, **kw):
        kw.setdefault("prn_rank", "boresight")
        kw.setdefault("noise_probes", 3)  # common: in the chains yaml
        kw.setdefault("prn_reconfig_interval_s", 120.0)
        kw.setdefault("signal", "GW_1202")
        Ctx.__init__(self, slots, {}, t0=T0, lat=49.32, lon=-119.62, alt=528.4, **kw)
        self.brdc_alm = {
            "mod": FakeEphemeris,
            "eph": {("W", p): v for p, v in tracks.items()},
        }
        self.alm_sys, self.alm_min_prn, self.capable = "W", 1, None

    def alm_now(self):
        return datetime.fromtimestamp(self.t0, tz=timezone.utc)


def bore_cycle(ctx, t, eph=None):
    """run_cycle, with ctx.pred made from the tracks at t (or from `eph` when the chain's own
    ephemeris is withheld), as the almanac stage would."""
    tracks = eph if eph is not None else ctx.brdc_alm["eph"]
    ctx.pred = {}
    for (_s, p), v in FakeEphemeris.predict_all(tracks, 0, 0, 0, t).items():
        ctx.pred[p] = (0.0, 0.0, v["el"], 0.0, 0.0, v["az"], 0.0, 0.0, t)
    run_cycle(ctx, t)


def node_maps():
    return [pl["prns"] for u, pl in POSTS if "node" in u]


def test_boresight_rank():
    """--prn-rank boresight: satellites are wanted for their least predicted separation from
    the boresight over the look-ahead, not for their elevation."""
    print("\n--prn-rank boresight: the separation over the look-ahead decides")
    sky.set_boresight(BORE_AZ, BORE_EL, "test")

    # Ordering. PRNs 1 and 2 have no satellite (dead slots); 500 holds the third. Of three
    # candidates inside the 5 deg admit radius the two nearest get the dead slots, though the
    # farthest is the highest; no satellite is below -15 deg, so there are no probes to hold.
    POSTS[:] = []
    LOGS[:] = []
    ctx = BoreCtx(
        [1, 2, 500],
        {500: still(-1.0), 894: still(-0.5), 1101: still(-3.0), 1214: still(4.5)},
    )
    bore_cycle(ctx, T0)
    check(
        node_maps() and node_maps()[0] == [894, 1101, 500],
        "the nearest to the boresight take the dead slots, not the highest (got %s)"
        % node_maps(),
    )
    check(
        any("cannot have one" in m and "PRN 1214" in m for m in LOGS),
        "... and the farthest, at the highest elevation, is reported unplaced",
    )

    # Hysteresis in separation: admitted within 5 deg, kept until beyond 10.
    POSTS[:] = []
    ctx = BoreCtx(
        [600, 601],
        {600: still(7.0), 601: still(-12.0), 700: still(2.0), 701: still(-7.0)},
    )
    bore_cycle(ctx, T0)
    check(
        node_maps() and node_maps()[0] == [600, 700],
        "a held satellite at 7 deg (inside the band) keeps its slot; one at 12 deg gives "
        "it up to a satellite at 2 deg (got %s)" % node_maps(),
    )
    check(
        not any(701 in m for m in node_maps()),
        "... and a new satellite at 7 deg is not admitted: the band has two edges",
    )
    POSTS[:] = []
    ctx = BoreCtx([600, 601], {600: still(7.0), 601: still(-12.0), 701: still(-7.0)})
    bore_cycle(ctx, T0)
    bore_cycle(ctx, T0 + 1000.0)
    check(not POSTS, "a satellite at 7 deg evicts nobody, however long it waits")

    # The look-ahead. 800 is 20 deg out now and crosses the boresight 200 s from now.
    approach = (0.0, 1e18, -20.0, 0.1)
    POSTS[:] = []
    ctx = BoreCtx([800, 801], {800: approach, 801: still(1.0), 900: still(2.0)})
    bore_cycle(ctx, T0)
    check(
        not POSTS,
        "a held satellite 20 deg out but crossing the boresight within the look-ahead is "
        "kept, though a satellite at 2 deg waits for a slot",
    )
    POSTS[:] = []
    ctx = BoreCtx(
        [800, 801],
        {800: approach, 801: still(1.0), 900: still(2.0)},
        prn_rank_lookahead_s=0.0,
    )
    bore_cycle(ctx, T0)
    check(
        node_maps() and node_maps()[0] == [900, 801],
        "... and without the look-ahead it would have been evicted (got %s)"
        % node_maps(),
    )
    POSTS[:] = []
    ctx = BoreCtx([810, 801], {810: still(15.0), 801: still(1.0), 802: approach})
    bore_cycle(ctx, T0)
    check(
        node_maps() and node_maps()[0] == [802, 801],
        "a satellite 20 deg out and approaching takes a slot BEFORE it arrives (got %s)"
        % node_maps(),
    )
    POSTS[:] = []
    ctx = BoreCtx(
        [810, 801],
        {810: still(15.0), 801: still(1.0), 802: approach},
        prn_rank_lookahead_s=60.0,
    )
    bore_cycle(ctx, T0)
    check(
        not POSTS,
        "... but not when it comes no nearer than 14 deg within the look-ahead",
    )
    # 803's prediction starts 100 s from now: not in this cycle's pred, but in the look-ahead.
    POSTS[:] = []
    ctx = BoreCtx(
        [810, 801],
        {810: still(15.0), 801: still(1.0), 803: (T0 + 100.0, 1e18, -15.0, 0.1)},
    )
    bore_cycle(ctx, T0)
    check(
        803 not in ctx.pred and node_maps() and node_maps()[0] == [803, 801],
        "a satellite predicted only later in the look-ahead takes a slot now (got %s)"
        % node_maps(),
    )
    # After the pass it recedes: kept while it is within 10 deg, then given up.
    pas = (0.0, 1e18, 0.0, 0.1)
    POSTS[:] = []
    ctx = BoreCtx([820, 801], {820: pas, 801: still(1.0), 900: still(2.0)})
    bore_cycle(ctx, T0 + 90.0)
    check(not POSTS, "a satellite 9 deg past the boresight and receding is kept")
    bore_cycle(ctx, T0 + 110.0)
    check(
        node_maps() and node_maps()[0] == [900, 801],
        "... and gives its slot up 11 deg out (got %s)" % node_maps(),
    )

    # The probes are still chosen on elevation: a held satellite below -15 deg is a noise
    # probe, whatever its separation.
    POSTS[:] = []
    ctx = BoreCtx(
        [850, 801],
        {850: still(-102.7), 801: still(1.0), 900: still(2.0)},
        noise_probes=1,
    )
    bore_cycle(ctx, T0)
    check(not POSTS, "a held probe 40 deg below the horizon keeps its slot")
    POSTS[:] = []
    ctx = BoreCtx(
        [850, 801],
        {850: still(-102.7), 801: still(1.0), 900: still(2.0)},
        noise_probes=0,
    )
    bore_cycle(ctx, T0)
    check(
        node_maps() and node_maps()[0] == [900, 801],
        "... and without probes it is evicted like any satellite far from the boresight",
    )

    # Nothing predicted now or in the look-ahead (between passes): nothing moves, nothing
    # breaks, though the chain wants 3 probes and has none.
    POSTS[:] = []
    ctx = BoreCtx([894, 1101, 1, 2, 3], {894: (T0 + 600.0, 1e18, 0.0, 0.0)})
    bore_cycle(ctx, T0)
    bore_cycle(ctx, T0 + 1000.0)
    check(
        not POSTS and ctx.node_state == [894, 1101, 1, 2, 3],
        "an empty sky leaves the map alone (got %s)" % node_maps(),
    )

    # Unknown boresight, no ephemeris, no band: the map is left alone, and the log says why.
    tracks = {810: still(15.0), 801: still(1.0), 900: still(2.0)}
    POSTS[:] = []
    LOGS[:] = []
    sky.set_boresight(None, None, "test")
    ctx = BoreCtx([810, 801], tracks)
    bore_cycle(ctx, T0)
    sky.set_boresight(BORE_AZ, BORE_EL, "test")
    check(
        not POSTS and any("boresight is unknown" in m for m in LOGS),
        "an unknown boresight changes nothing, and says so",
    )
    POSTS[:] = []
    LOGS[:] = []
    ctx = BoreCtx([810, 801], tracks)
    eph = ctx.brdc_alm["eph"]
    ctx.brdc_alm = None
    bore_cycle(ctx, T0, eph=eph)
    check(
        not POSTS and any("no ephemeris" in m for m in LOGS),
        "no ephemeris to look ahead with changes nothing, and says so",
    )
    POSTS[:] = []
    LOGS[:] = []
    ctx = BoreCtx(
        [810, 801], tracks, prn_rank_admit_sep_deg=10.0, prn_rank_evict_sep_deg=10.0
    )
    bore_cycle(ctx, T0)
    check(
        not POSTS and any("no hysteresis band" in m and "prn-rank" in m for m in LOGS),
        "admit-sep == evict-sep is refused and named",
    )
    # The elevation pair is not read: 0 / 0 would be refused as no band in elevation mode.
    POSTS[:] = []
    LOGS[:] = []
    ctx = BoreCtx(
        [810, 801], tracks, prn_reconfig_admit_deg=0.0, prn_reconfig_evict_deg=0.0
    )
    bore_cycle(ctx, T0)
    check(
        node_maps() and node_maps()[0] == [900, 801],
        "the elevation pair is not read in boresight mode (got %s)" % node_maps(),
    )
    sky.set_boresight(None, None, "test")


def set_prns_range(desc):
    """The PRNs the node's /set_prns takes for a manifest descriptor (gnss::min_prn and
    gnss::max_prn, gnssSignal.hpp)."""
    if desc == "GW_1202":
        return 1, 2047
    if desc.startswith("QZSS_"):
        return 193, 202
    return (120, 158) if desc.startswith("SBAS_") else (1, 63)


# The SBAS sky over the site from the BRDC of 2026-11-14 01:00Z (elevation, deg): the WAAS GEOs
# up, the EGNOS GEOs 121/123/136 below, and deeper GEOs (GAGAN 127/128/132, MSAS 129/137)
# that the probe order would prefer. 122 (SouthPAN) sits between -15 deg and the horizon.
SBAS_SKY = {
    131: 33.4,
    133: 32.7,
    135: 33.2,
    121: -23.7,
    123: -38.2,
    136: -29.3,
    122: -12.9,
    127: -44.9,
    128: -43.3,
    129: -40.9,
    132: -39.8,
    137: -23.0,
}
SBAS_BOOT = [131, 133, 135, 121, 123, 136]  # the manifest list
SBAS_PROBES = [121, 123, 136]  # the chains' probe-dark-prns


def sbas_almanac(sky, dark_prns):
    """ctx.pred and ctx.pred_dark as stage_almanac_predict builds them on an SBAS chain with
    --probe-dark --probe-dark-prns, from a BRDC prediction of `sky` ({prn: el})."""
    from gnss_broker import almanac

    args = types.SimpleNamespace(
        almanac=True,
        doppler_sign=1,
        lat=49.32,
        lon=-119.62,
        alt=528.4,
        carrier_hz=1176.45e6,
        mask_deg=0.0,
        post_sat_geometry=0,
        bias_det_fresh_s=30.0,
        bias_min_snr=10.0,
        bias_min_sats=2,
        probe_dark=True,
        probe_dark_prns=list(dark_prns),
    )
    ctx = types.SimpleNamespace(
        args=args,
        capable_t=None,
        capable=None,
        brdc_alm={},
        almanac_sats=[],
        alm_sys="S",
        alm_min_prn=1,
        alm_now=lambda: None,
        dll_combiners=[],
        geom_post_t=[0.0],
        transit_pd=None,
        publisher=None,
        cb=types.SimpleNamespace(ema=None, value=0.0),
        best={},
        det_fresh={},
        t0=1000.0,
    )
    raw = {p: (0.0, 0.0, el, 3.8e7, 0.0, 180.0) for p, el in sky.items()}
    saved = (almanac.brdc_predict, almanac._log_rl, almanac.timebase)
    almanac.brdc_predict = lambda *a: raw
    almanac._log_rl = lambda key, msg, every_s=10.0: None
    almanac.timebase = types.SimpleNamespace(observe=lambda c, log_rl: None)
    try:
        almanac.stage_almanac_predict(ctx)
    finally:
        almanac.brdc_predict, almanac._log_rl, almanac.timebase = saved
    return ctx.pred, ctx.pred_dark


def sbas_cycle(ctx, t, sky):
    """One cycle of an SBAS chain on `sky`, its pred and pred_dark from the almanac stage."""
    ctx.pred, ctx.pred_dark = sbas_almanac(sky, ctx.args.probe_dark_prns)
    run_cycle(ctx, t)


def sbas_ctx(sky, dark_prns=SBAS_PROBES, **kw):
    """sbas_l5's map settings: common's apply, 3 noise probes, admit 0 / evict -2 deg, 120 s
    between posts, and the EGNOS GEOs as --probe-dark-prns; --prn-reconfig-prns only when
    given, so that the policy can be shown on GEOs off the chains' list."""
    opts = dict(
        noise_probes=3,
        prn_reconfig_admit_deg=0.0,
        prn_reconfig_evict_deg=-2.0,
        prn_reconfig_interval_s=120.0,
        signal="SBAS_L5_I_MC",
        probe_dark=bool(dark_prns),
        probe_dark_prns=list(dark_prns),
    )
    opts.update(kw)
    ctx = Ctx(SBAS_BOOT, sky, **opts)
    ctx.pred, ctx.pred_dark = sbas_almanac(sky, dark_prns)
    return ctx


def selector_probes(ctx):
    """The noise probes the broker's selector picks (gps_distributed_broker.py): probe_order
    over the prediction and the dark rows, held = the consensus, filtered to it under
    --probe-require-slot."""
    held = ctx.prnmap.consensus or []
    dark = ctx.pred_dark if ctx.args.probe_dark else {}
    cands = prnmap.probe_order({p: v[2] for p, v in ctx.pred.items()}, dark, held=held)
    return [p for p in cands if p in held][: ctx.args.noise_probes]


def tracker_maps():
    """The maps posted to node1, in order."""
    return [b["prns"] for u, b in POSTS if u.startswith("http://node1")]


def test_sbas_apply():
    """The SBAS chains under apply (the nodes take the SBAS PRNs, 120-158): the map
    holds the GEOs up and the pinned EGNOS probes, never trades a probe for a deeper GEO or
    loses one to a BRDC gap, follows a GEO that sets, and posts at most once per interval."""
    print("\nSBAS under apply: the GEOs up plus the pinned probes")
    POSTS[:] = []
    ctx = sbas_ctx(SBAS_SKY)
    sbas_cycle(ctx, 1000.0, SBAS_SKY)
    sbas_cycle(ctx, 1000.0 + 100000.0, SBAS_SKY)
    check(
        not POSTS and ctx.prnmap.consensus == SBAS_BOOT,
        "the 2026-11-14 sky: the map holds 131/133/135 up and 121/123/136 as probes, "
        "and nothing is posted (got %s)" % tracker_maps(),
    )
    check(
        selector_probes(ctx) == SBAS_PROBES,
        "... and the selector's probes are the slotted EGNOS GEOs, not the deeper GAGAN and "
        "MSAS GEOs (got %s)" % selector_probes(ctx),
    )
    POSTS[:] = []
    plain = sbas_ctx(SBAS_SKY, dark_prns=())
    sbas_cycle(plain, 1000.0, SBAS_SKY)
    check(
        tracker_maps()
        and tracker_maps()[0][:3] == [131, 133, 135]
        and set(tracker_maps()[0][3:]) == {127, 128, 129},
        "without the pin the same sky trades every EGNOS probe for a deeper GEO (got %s)"
        % tracker_maps(),
    )

    # A fourth GEO up finds no slot rather than take a probe's (PRN 139, +13 deg in the BRDC
    # of 2026-11-13).
    POSTS[:] = []
    LOGS[:] = []
    ctx = sbas_ctx(SBAS_SKY)
    sbas_cycle(ctx, 1000.0, {**SBAS_SKY, 139: 13.1})
    check(
        not POSTS and any("want a slot" in m and "PRN 139" in m for m in LOGS),
        "a fourth GEO up is reported unplaced and the probes keep their slots (got %s)"
        % tracker_maps(),
    )

    # A probe's records leave the BRDC: it stays a probe, on the dark row at el -90.
    POSTS[:] = []
    gap = {p: e for p, e in SBAS_SKY.items() if p != 123}
    ctx = sbas_ctx(gap)
    sbas_cycle(ctx, 1000.0, gap)
    check(
        not POSTS and ctx.pred_dark.get(123, (0, 0, 0))[2] == -90.0,
        "a pinned probe with no BRDC record keeps its slot, a probe at el -90 (got %s)"
        % tracker_maps(),
    )
    check(
        selector_probes(ctx) == SBAS_PROBES,
        "... and the selector still has three slotted probes (got %s)"
        % selector_probes(ctx),
    )
    _risen = {**SBAS_SKY, 121: 5.0}
    check(
        121 not in sbas_almanac(_risen, SBAS_PROBES)[1],
        "a pinned PRN predicted above -15 deg is no probe (it may carry a signal)",
    )

    # A WAAS GEO missing from one cycle's prediction while the BRDC carries PRN 139, a
    # placeholder record (nominal position, no motion) at +13 deg: off the list, 139 takes the
    # dead slot and keeps it once 131 is back, since both are up and every slot is wanted. The
    # chains' --prn-reconfig-prns leaves the slot dead until 131 returns.
    sky139 = {**SBAS_SKY, 139: 13.1}
    gap = {p: e for p, e in sky139.items() if p != 131}
    for only in ([], SBAS_BOOT):
        POSTS[:] = []
        LOGS[:] = []
        ctx = sbas_ctx(sky139, prn_reconfig_prns=only)
        for t, s in (
            (1000.0, sky139),
            (1200.0, gap),
            (1400.0, sky139),
            (5000.0, sky139),
        ):
            sbas_cycle(ctx, t, s)
        if only:
            check(
                not POSTS
                and ctx.node_state == SBAS_BOOT
                and not any("want a slot" in m for m in LOGS),
                "on the chains' list 131 keeps its slot through a cycle with no prediction, "
                "139 is no candidate, and nothing is posted (got %s)" % tracker_maps(),
            )
        else:
            check(
                131 not in ctx.node_state and 139 in ctx.node_state,
                "off the list 139 takes 131's slot in the cycle 131 is missing, and keeps it "
                "(got %s)" % ctx.node_state,
            )
    POSTS[:] = []
    LOGS[:] = []
    ctx = sbas_ctx(SBAS_SKY, prn_reconfig_prns=SBAS_BOOT + [138])
    sbas_cycle(ctx, 1000.0, {**SBAS_SKY, 133: -3.0, 138: 25.0, 139: 20.0})
    check(
        tracker_maps() == [[131, 138, 135, 121, 123, 136]]
        and not any("PRN 139" in m for m in LOGS),
        "with 138 on the list, 133 below -2 deg gives its slot to the risen 138, and 139 up "
        "off the list is no candidate (got %s)" % tracker_maps(),
    )

    # A GEO below the evict elevation leaves when another rises; one between evict and
    # admit keeps its slot.
    POSTS[:] = []
    ctx = sbas_ctx(SBAS_SKY)
    sbas_cycle(ctx, 1000.0, {**SBAS_SKY, 133: -3.0, 138: 25.0})
    check(
        tracker_maps() == [[131, 138, 135, 121, 123, 136]],
        "133 below -2 deg gives its slot to the risen 138, and the probes stay (got %s)"
        % tracker_maps(),
    )
    POSTS[:] = []
    ctx = sbas_ctx(SBAS_SKY)
    sbas_cycle(ctx, 1000.0, {**SBAS_SKY, 133: -1.0, 138: 25.0})
    check(
        not POSTS,
        "133 at -1 deg is inside the hysteresis band and keeps its slot; 138 finds none "
        "rather than take a probe's (got %s)" % tracker_maps(),
    )

    # The whole-map post rate limit: a second change inside the interval waits for it.
    POSTS[:] = []
    ctx = sbas_ctx(SBAS_SKY)
    sky1 = {**SBAS_SKY, 133: -3.0, 138: 25.0}
    sky2 = {**sky1, 135: -3.0, 139: 20.0}
    sbas_cycle(ctx, 1000.0, sky1)
    sbas_cycle(ctx, 1060.0, sky2)
    check(
        tracker_maps() == [[131, 138, 135, 121, 123, 136]],
        "a second change 60 s after a post waits for the 120 s interval (got %s)"
        % tracker_maps(),
    )
    sbas_cycle(ctx, 1121.0, sky2)
    check(
        tracker_maps()
        == [[131, 138, 135, 121, 123, 136], [131, 138, 139, 121, 123, 136]],
        "... and is posted once the interval has passed (got %s)" % tracker_maps(),
    )

    # read still never posts, whatever the SBAS sky wants.
    POSTS[:] = []
    ctx = sbas_ctx(SBAS_SKY, prn_reconfig="read")
    sbas_cycle(ctx, 1000.0, sky2)
    sbas_cycle(ctx, 1000.0 + 100000.0, sky2)
    check(
        not POSTS and ctx.prnmap.consensus == SBAS_BOOT,
        "an SBAS chain under read posts nothing when a GEO sets and another rises",
    )


def test_chains_config():
    """The production chains (config/gnss_chains_chord.yaml, each chain over `common:`) against
    the chains table's PRN lists (config/gnss_fleet_chord.yaml chains:; an FDMA list, PRN@k,
    pins its slots and is left out): a chain under apply must have PRNs
    the node's /set_prns can take (gnss::min_prn..gnss::max_prn: gnssTrackChain.cpp), or every swap it
    proposes is refused (sbas_l5, 10-23); and a chain with probe-require-slot must read the map
    back, or the filter never has a map and the probes go unfiltered."""
    print("\nthe chains' prn-reconfig against the manifest's PRN lists")
    chains = yaml.safe_load(
        open(os.path.join(REPO, "config", "gnss_chains_chord.yaml"))
    )
    fleet = yaml.safe_load(open(os.path.join(REPO, "config", "gnss_fleet_chord.yaml")))
    lists = {
        row["descriptor"]: {int(p) for p in str(row["prns"]).split(",")}
        for row in fleet["chains"]
        if "@" not in str(row["prns"])
    }
    common = chains.get("common") or {}
    n = 0
    for name, block in chains["chains"].items():
        opt = dict(common)
        opt.update(block or {})
        mode = opt.get("prn-reconfig") or "off"
        if opt.get("probe-require-slot"):
            check(
                mode in ("read", "apply"),
                "%s: probe-require-slot, and prn-reconfig %s reads a map back"
                % (name, mode),
            )
        sig = signals.get(opt.get("signal"))
        desc = sig.long if sig.long in lists else sig.primary
        prns = lists.get(desc)
        dark = [int(p) for p in str(opt.get("probe-dark-prns") or "").split(",") if p]
        if dark:
            check(
                opt.get("probe-dark") is True and set(dark) <= set(prns or ()),
                "%s: probe-dark-prns %s are probes (probe-dark) and hold manifest slots "
                "(a probe without a slot never reports)" % (name, dark),
            )
        only = [int(p) for p in str(opt.get("prn-reconfig-prns") or "").split(",") if p]
        if only:
            check(
                set(prns or ()) | set(dark) <= set(only),
                "%s: prn-reconfig-prns holds every manifest PRN and probe-dark-prns (off it, "
                "a boot slot reads as dead and a probe is dropped)" % name,
            )
        if mode != "apply" or not prns:
            continue
        n += 1
        lo, hi = set_prns_range(desc)
        bad = sorted(p for p in prns if not lo <= p <= hi)
        check(
            not bad,
            "%s: prn-reconfig apply, and the nodes' /set_prns takes every manifest PRN "
            "(outside %d-%d: %s)" % (name, lo, hi, bad or "none"),
        )
    check(n > 0, "at least one chain runs apply with a manifest PRN list (%d)" % n)


def test_sbas_chains_yaml():
    """sbas_l5 and sbas_l1 with the flags broker_multi gives them from
    config/gnss_chains_chord.yaml: the 2026-11-14 sky posts nothing and keeps the EGNOS probes, a
    WAAS GEO missing from one cycle's prediction keeps its slot while PRN 139 is in the BRDC
    (--prn-reconfig-prns), and a probe with no BRDC record stays a slotted probe
    (--probe-dark-prns)."""
    print("\nthe SBAS chains as the chains yaml runs them")
    sys.path.insert(0, os.path.join(REPO, "scripts", "gnss"))
    import broker_multi
    from gnss_broker import cli

    argvs = dict(
        broker_multi.load(os.path.join(REPO, "config", "gnss_chains_chord.yaml"))
    )
    sky139 = {**SBAS_SKY, 139: 13.1}
    for name in ("sbas_l5", "sbas_l1"):
        opts = vars(cli.build_parser("test").parse_args(argvs[name]))
        POSTS[:] = []
        ctx = Ctx(SBAS_BOOT, SBAS_SKY, **opts)
        sbas_cycle(ctx, 1000.0, SBAS_SKY)
        sbas_cycle(ctx, 1000.0 + 100000.0, SBAS_SKY)
        check(
            not POSTS
            and ctx.prnmap.consensus == SBAS_BOOT
            and sorted(selector_probes(ctx)) == SBAS_PROBES,
            "%s: the 2026-11-14 sky posts nothing and the probes are %s (got %s, probes %s)"
            % (name, SBAS_PROBES, tracker_maps(), selector_probes(ctx)),
        )
        POSTS[:] = []
        ctx = Ctx(SBAS_BOOT, sky139, **opts)
        gap = {p: e for p, e in sky139.items() if p != 131}
        for t, s in ((1000.0, sky139), (1200.0, gap), (1400.0, sky139)):
            sbas_cycle(ctx, t, s)
        check(
            not POSTS and ctx.node_state == SBAS_BOOT,
            "%s: 131 missing for one cycle keeps its slot while 139 is in the BRDC (got %s)"
            % (name, tracker_maps()),
        )
        POSTS[:] = []
        gap = {p: e for p, e in SBAS_SKY.items() if p != 123}
        ctx = Ctx(SBAS_BOOT, gap, **opts)
        sbas_cycle(ctx, 1000.0, gap)
        check(
            not POSTS and sorted(selector_probes(ctx)) == SBAS_PROBES,
            "%s: probe 123 with no BRDC record stays one of three slotted probes (got %s, "
            "probes %s)" % (name, tracker_maps(), selector_probes(ctx)),
        )


def test_slots_config():
    """slots_config: a node whose get_prns names a block is posted the map there, {"prns",
    "at_hop"}, a node that names none at its set_prns as before, every one with the same deadline
    (None goes to a block as -1, the next frame); a block the chain's instances on a node share
    is posted once; the search keeps set_prns; a refusal's reason reaches the log."""
    import http.server
    import io
    import json
    import threading
    import urllib.error

    from gnss_broker import transport

    print("\nslots_config: block nodes and set_prns nodes, one deadline")
    blk = "/gnss_slots/gal_e5a"
    check(
        prnmap.block_url("http://cx19:12048/gnss0_gal_e5a_inject", blk)
        == "http://cx19:12048/gnss_slots/gal_e5a"
        and prnmap.block_url("http://cx19:12048/gnss1_gal_e5a_inject", blk[1:])
        == "http://cx19:12048/gnss_slots/gal_e5a",
        "the block is at its own path on the tracker's host and port",
    )

    # _poll keeps the block a node names, and forgets it with the map.
    _pc = Ctx([1, 2, 3], {1: 40.0})
    _ep = _pc.trackers[0]
    _pc.prnmap.maps, _pc.prnmap.tried = {}, {}
    _saved_get = prnmap._get
    try:
        for reply, want, what in (
            ({"prns": [1, 2, 3], "last_hop": 1, "slots_config": blk}, blk, "names one"),
            (
                {"prns": [1, 2, 3], "last_hop": 1, "slots_config": ""},
                None,
                "names none",
            ),
            ({"prns": [1, 2, 3], "last_hop": 1}, None, "has no key (older binary)"),
        ):
            _pc.prnmap.blocks[_ep] = "/stale"
            prnmap._get = lambda url, timeout=5.0, _r=reply: dict(_r)
            prnmap._poll(_pc, _pc.prnmap, [_ep])
            check(
                _pc.prnmap.blocks.get(_ep) == want,
                "get_prns %s: block %r (got %r)"
                % (what, want, _pc.prnmap.blocks.get(_ep)),
            )

        def _dead(url, timeout=5.0):
            raise RuntimeError("timed out")

        _pc.prnmap.blocks[_ep] = blk
        prnmap._get = _dead
        prnmap._poll(_pc, _pc.prnmap, [_ep])
        check(
            _ep not in _pc.prnmap.blocks,
            "a node that does not answer is forgotten with its map: set_prns until it names "
            "a block again",
        )
    finally:
        prnmap._get = _saved_get

    # A mixed fleet: node1 names a block, node2 none. One cycle, one swap.
    sky = {1: +40.0, 2: -50.0, 3: -60.0, 9: +30.0}

    def mixed(**kw):
        POSTS[:] = []
        c = Ctx([1, 2, 3], sky, **kw)
        c.fe_hop_t = 2000.0 - 1.0
        c.prnmap.blocks = {"http://node1": blk}
        run_cycle(c, 2000.0)
        return c, {u: b for u, b in POSTS}

    _c, posts = mixed()
    hop = 1_000_000_000 + int(round((1.0 + _c.args.prn_reconfig_lead_s) * 125000.0))
    check(
        sorted(posts)
        == [
            "http://node1/gnss_slots/gal_e5a",
            "http://node2/set_prns",
            "http://search1/set_prns",
        ],
        "the block node is posted at its block, the other at set_prns, the search at its "
        "set_prns (%s)" % sorted(posts),
    )
    b1 = posts.get("http://node1/gnss_slots/gal_e5a", {})
    b2 = posts.get("http://node2/set_prns", {})
    check(
        set(b1) == {"prns", "at_hop"}
        and b1.get("prns") == b2.get("prns")
        and 9 in b1.get("prns", []),
        "the block gets exactly prns and at_hop, the same map (%s, %s)" % (b1, b2),
    )
    check(
        b1.get("at_hop") == b2.get("at_hop") == hop,
        "the mixed fleet crosses at ONE hop: the block's at_hop is set_prns' (%s, %s, want %d)"
        % (b1.get("at_hop"), b2.get("at_hop"), hop),
    )
    check(
        posts.get("http://search1/set_prns") == {"prns": b2.get("prns")},
        "the search keeps set_prns, without the deadline",
    )
    check(
        _c.prnmap.blocks == {} and _c.prnmap.maps == {},
        "after the post every node is read again, its block with its map",
    )

    # No axis: set_prns goes without a deadline, the block with -1 (the next frame).
    _c, posts = mixed(fe_hop_now=None)
    check(
        posts.get("http://node1/gnss_slots/gal_e5a", {}).get("at_hop") == -1
        and set(posts.get("http://node2/set_prns", {})) == {"prns"},
        "an unscheduled swap: at_hop -1 to the block, none to set_prns (%s)" % posts,
    )

    # No node names a block: the requests are the ones before slots_config.
    POSTS[:] = []
    _c = Ctx([1, 2, 3], sky)
    _c.fe_hop_t = 2000.0 - 1.0
    run_cycle(_c, 2000.0)
    check(
        [u for u, _ in POSTS]
        == ["http://node1/set_prns", "http://node2/set_prns", "http://search1/set_prns"]
        and all(set(b) == {"prns", "at_hop"} for u, b in POSTS[:2]),
        "a fleet without blocks is posted at set_prns as before (%s)" % POSTS,
    )

    # Two instances of the chain on one node share its block: one POST, both posted.
    POSTS[:] = []
    LOGS[:] = []
    _c = Ctx([1, 2, 3], sky)
    _c.trackers = [
        "http://cx19:12048/gnss0_gal_e5a_inject",
        "http://cx19:12048/gnss1_gal_e5a_inject",
    ]
    _c.fe_hop_t = 2000.0 - 1.0
    _c.prnmap.blocks = {ep: blk for ep in _c.trackers}
    run_cycle(_c, 2000.0)
    node_posts = [u for u, _ in POSTS if "search" not in u]
    check(
        node_posts == ["http://cx19:12048/gnss_slots/gal_e5a"],
        "a block both GPUs' instances name is posted once (%s)" % node_posts,
    )
    check(
        any("posted to 2/2 node(s)" in m for m in LOGS),
        "... and both count as posted",
    )

    # A node back on its boot list is put back on the fleet's map at its block, unscheduled.
    fleet, boot = [1, 2, 36], [1, 2, 3]
    POSTS[:] = []
    CTX[0] = None
    _r = Ctx(fleet, {1: 40.0, 2: 30.0, 36: 83.0, 3: -5.0})
    _r.trackers = ["http://node%d" % i for i in range(1, 4)]
    _r.prnmap.maps = {ep: list(fleet) for ep in _r.trackers}
    _r.prnmap.maps["http://node3"] = list(boot)
    _r.prnmap.tried = {ep: 1000.0 for ep in _r.trackers}
    _r.prnmap.blocks = {"http://node3": blk}
    _r.t0 = _r.prnmap.poll_t = 1000.0
    prnmap.stage_prn_membership(_r)
    check(
        POSTS == [("http://node3/gnss_slots/gal_e5a", {"prns": fleet, "at_hop": -1})],
        "a resync of a block node posts the fleet's map to its block, at_hop -1 (%s)"
        % POSTS,
    )

    # A refusal's reason reaches the log: kotekan answers {"message": ...} with the 400.
    reason = "prns has 2 entries but this chain has 3 slots"

    def _refuse(url, payload, timeout=5.0):
        raise urllib.error.HTTPError(
            url,
            400,
            "Bad Request",
            {},
            io.BytesIO(json.dumps({"message": reason, "code": 400}).encode()),
        )

    saved_post = prnmap._post
    POSTS[:] = []
    LOGS[:] = []
    try:
        prnmap._post = _refuse
        _c, _ = mixed()
    finally:
        prnmap._post = saved_post
    check(
        any("REFUSED by every node" in m and reason in m for m in LOGS)
        and reason in _c.prnmap.err,
        "a 400's reason is in the REFUSED line and the stage's last error (%s)"
        % [m for m in LOGS if "REFUSED" in m],
    )

    # The transport keeps the body of a 400 for that.
    class _H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            body = json.dumps({"message": reason, "code": 400}).encode()
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), _H)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        url = "http://127.0.0.1:%d/gnss_slots/gal_e5a" % srv.server_address[1]
        try:
            transport.http_request("POST", url, 5.0, data=b"{}")
            got = "no error"
        except urllib.error.HTTPError as e:
            got = prnmap.refusal(e)
    finally:
        srv.shutdown()
        srv.server_close()
    check(
        got == "HTTP Error 400: Bad Request (%s)" % reason,
        "transport.http_request keeps a 400's body, and refusal() reads its reason (%r)"
        % got,
    )


# cs_db.json's codes on 12-12 (the standalone's run/cs, thetas left out): {name: (g2_phase,
# norad)}. Each satellite's P1 is its pilot and P2 its data code, PRN = g2_phase + 1.
CS_DB = {
    "CS05 69582 P1": (24, 69582),
    "CS05 69582 P2": (1364, 69582),
    "CS05 69583 P1": (52, 69583),
    "CS05 69583 P2": (1367, 69583),
    "CS05 69584 P1": (455, 69584),
    "CS05 69584 P2": (1964, 69584),
    "CS05 69587 P1": (1436, 69587),
    "CS05 69587 P2": (225, 69587),
    "CS05 69588 P1": (238, 69588),
    "CS05 69588 P2": (1695, 69588),
    "CS05 69636 P1": (461, 69636),
    "CS05 69636 P2": (1523, 69636),
    "CS05 69585 P1": (1457, 69585),
    "CS05 69585 P2": (230, 69585),
}
# An eighth satellite for the database: pilot 701, data 901.
CS_NEW = {"CS05 69586 P1": (700, 69586), "CS05 69586 P2": (900, 69586)}
CS_PROBES = [1000, 1001, 1002]
CS_TRACK = "http://localhost:12048/cs_track"
CS_SEARCH = "http://localhost:12048/cs_search"
CS_BLOCK = "http://localhost:12048/cs_slots"


def write_cs_db(path, rows):
    import json

    sats = {
        k: {"g2_phase": g, "norad": n, "theta_us": 0.0} for k, (g, n) in rows.items()
    }
    with open(path + ".tmp", "w") as fh:
        json.dump({"what": "test", "satellites": sats}, fh)
    os.replace(path + ".tmp", path)


def cs_config():
    """(map, pairs) of config/bladerf_gnss.yaml's cs_slots block, the boot state."""
    cfg = yaml.safe_load(open(os.path.join(REPO, "config", "bladerf_gnss.yaml")))
    return cfg["cs_slots"]["prns"], cfg["cs_slots"]["pairs"]


def cs_ctx(boot, sky, **kw):
    """The standalone's cs_1176 chain: one tracker that names the /cs_slots block, the search
    a follower, the probes dark (--probe-dark-prns) and `sky` ({prn: el}) the TLE table's
    satellites in a pass now, data codes and all."""
    opts = dict(
        noise_probes=3,
        prn_reconfig_admit_deg=0.0,
        prn_reconfig_evict_deg=-2.0,
        prn_reconfig_interval_s=120.0,
        signal="CS_1176",
        probe_dark=True,
        probe_dark_prns=list(CS_PROBES),
    )
    opts.update(kw)
    ctx = Ctx(boot, sky, **opts)
    ctx.trackers = [CS_TRACK]
    ctx.detectors = [CS_SEARCH]
    ctx.prnmap.maps = {CS_TRACK: list(boot)}
    ctx.prnmap.tried = {CS_TRACK: ctx.t0}
    return ctx


def cs_cycle(ctx, t, sky):
    """One cycle on `sky`, the tracker's get_prns naming /cs_slots, the axis read this cycle."""
    ctx.pred, ctx.pred_dark = sbas_almanac(sky, ctx.args.probe_dark_prns)
    ctx.prnmap.blocks = {CS_TRACK: "/cs_slots"}
    ctx.fe_hop_t = t
    run_cycle(ctx, t)


def test_cs_pairs():
    """--prn-pairs-db on the standalone's cs_1176 chain: the map holds the database's pilots and
    the probes, never a data code; a block post carries "pairs", exactly the [pilot, data] of
    the pilots in the posted map; a satellite added to the database is a candidate on the next
    decision, with no restart; an unreadable database leaves the map alone; set_prns and a
    chain without the option post what they did before."""
    import shutil
    import tempfile

    print("\n--prn-pairs-db: CentiSpace pilots, the pairs posted with the map")
    boot, cfg_pairs = cs_config()
    tmp = tempfile.mkdtemp(prefix="test_prnmap_cs_")
    db = os.path.join(tmp, "cs_db.json")
    try:
        write_cs_db(db, CS_DB)
        pilots, pairs = prnmap.read_pairs_db(db)
        check(
            pilots == {25, 53, 239, 456, 462, 1437, 1458}
            and sorted([p, d] for p, d in pairs.items()) == cfg_pairs,
            "the database's pilots, and its pairs are bladerf_gnss.yaml's cs_slots pairs "
            "(%s)" % sorted(pairs.items()),
        )
        check(
            sorted(boot) == sorted(pilots | set(CS_PROBES)),
            "the boot map is the seven pilots and the three probes (%s)" % boot,
        )

        # Two satellites in a pass: their data codes are in the table as well.
        sky = {25: 30.0, 1365: 30.0, 1458: 12.0, 231: 12.0}
        POSTS[:] = []
        ctx = cs_ctx(boot, sky, prn_pairs_db=db)
        cs_cycle(ctx, 1000.0, sky)
        cs_cycle(ctx, 1000.0 + 100000.0, sky)
        check(
            not POSTS and ctx.node_state == boot,
            "today's seven satellites and probes: nothing to post (got %s)" % POSTS,
        )
        POSTS[:] = []
        ctx = cs_ctx(boot, sky)
        cs_cycle(ctx, 1000.0, sky)
        check(
            any(1365 in b.get("prns", ()) for _, b in POSTS),
            "without the database a data code up in the table takes a slot (got %s)"
            % ctx.node_state,
        )

        # An eighth satellite in the table: not a candidate until the database has it.
        sky8 = {**sky, 701: 20.0, 901: 20.0}
        POSTS[:] = []
        ctx = cs_ctx(boot, sky8, prn_pairs_db=db)
        cs_cycle(ctx, 1000.0, sky8)
        check(not POSTS, "a code in the table and not in the database gets no slot")
        write_cs_db(db, dict(CS_DB, **CS_NEW))
        cs_cycle(ctx, 1200.0, sky8)
        posts = dict(POSTS)
        want = [701 if p == 53 else p for p in boot]
        body = posts.get(CS_BLOCK, {})
        check(
            sorted(posts) == sorted([CS_BLOCK, CS_SEARCH + "/set_prns"]),
            "the database's new row counts at once: one post to /cs_slots, the search at "
            "its set_prns (%s)" % sorted(posts),
        )
        check(
            body.get("prns") == want,
            "the new pilot takes the first slot with no pass in the table, 53's: %s (got %s)"
            % (want, body.get("prns")),
        )
        new_pairs = dict(cfg_pairs)
        new_pairs.pop(53)
        new_pairs[701] = 901
        check(
            set(body) == {"prns", "at_hop", "pairs"}
            and isinstance(body.get("at_hop"), int)
            and body.get("pairs") == sorted([p, d] for p, d in new_pairs.items()),
            "the block post carries the pairs of the posted pilots in pilot order, 53's "
            "dropped and 701's added (%s)" % body.get("pairs"),
        )
        check(
            posts.get(CS_SEARCH + "/set_prns") == {"prns": want},
            "the search gets the map at its set_prns, without pairs",
        )

        # 53 rises later: it takes a slot back, from the first satellite not in a pass.
        POSTS[:] = []
        sky53 = {53: 5.0, 1368: 5.0, 701: 40.0, 901: 40.0}
        cs_cycle(ctx, 1400.0, sky53)
        body = dict(POSTS).get(CS_BLOCK, {})
        check(
            body.get("prns") == [701, 53] + boot[2:]
            and [53, 1368] in body.get("pairs", [])
            and [239, 1696] not in body.get("pairs", []),
            "a satellite out of its slot takes one back when it rises, 239's (no pass), its "
            "pair with it (%s)" % body,
        )

        # A node that names no block is posted at its set_prns as before: no pairs.
        POSTS[:] = []
        ctx = cs_ctx(boot, sky8, prn_pairs_db=db)
        ctx.pred, ctx.pred_dark = sbas_almanac(sky8, CS_PROBES)
        ctx.fe_hop_t = 1000.0
        run_cycle(ctx, 1000.0)
        b = dict(POSTS).get(CS_TRACK + "/set_prns", {})
        check(
            set(b) == {"prns", "at_hop"} and b.get("prns") == want,
            "a node without the block gets set_prns {prns, at_hop}, no pairs (%s)"
            % POSTS,
        )

        # An unreadable database: the map is left alone, and said so.
        POSTS[:] = []
        LOGS[:] = []
        ctx = cs_ctx(boot, sky8, prn_pairs_db=os.path.join(tmp, "missing.json"))
        cs_cycle(ctx, 1000.0, sky8)
        check(
            not POSTS and any("unreadable" in m for m in LOGS),
            "an unreadable database posts nothing and is logged (%s)" % LOGS[-1:],
        )

        # The chains yaml: cs_1176 runs the stage on the database, and no other chain does.
        sys.path.insert(0, os.path.join(REPO, "scripts", "gnss"))
        import broker_multi
        from gnss_broker import cli

        site = os.path.join(
            REPO, "scripts", "gnss", "site", "standalone", "broker", "chains_l5.yaml"
        )
        argvs = dict(broker_multi.load(site))
        parsed = {
            n: vars(cli.build_parser("test").parse_args(v)) for n, v in argvs.items()
        }
        opts = parsed["cs_1176"]
        check(
            opts["prn_reconfig"] == "apply"
            and opts["prn_pairs_db"].endswith("/cs/cs_db.json")
            and opts["probe_dark"]
            and opts["probe_dark_prns"] == CS_PROBES
            and opts["noise_probes"] == 3,
            "the site's cs_1176 chain: apply, the probes dark, --prn-pairs-db cs_db.json",
        )
        check(
            [n for n, o in parsed.items() if o["prn_pairs_db"]] == ["cs_1176"],
            "no other chain has --prn-pairs-db",
        )
        opts["prn_pairs_db"] = db
        write_cs_db(db, CS_DB)
        POSTS[:] = []
        ctx = cs_ctx(boot, sky, **opts)
        cs_cycle(ctx, 1000.0, sky)
        cs_cycle(ctx, 1000.0 + 100000.0, sky)
        check(
            not POSTS,
            "under the yaml's flags today's database and sky post nothing (%s)" % POSTS,
        )
        write_cs_db(db, dict(CS_DB, **CS_NEW))
        cs_cycle(ctx, 1000.0 + 100200.0, sky8)
        check(
            dict(POSTS).get(CS_BLOCK, {}).get("prns") == want,
            "... and the eighth satellite takes 53's slot (%s)" % POSTS,
        )
    finally:
        shutil.rmtree(tmp)


def main():
    prnmap._get = _no_get
    prnmap._post = _rec_post
    prnmap._log = _rec_log
    prnmap._log_rl = _rec_log_rl

    # ---- the whole map, every cycle, with elevation hysteresis -------------------------
    # No hold timers: a satellite up at 83 deg takes a below-horizon incumbent's slot on the
    # first cycle. The hysteresis is in elevation, which a broker restart cannot lose.
    POSTS[:] = []
    ctx = Ctx([1, 2, 3], {1: -20.0, 2: 40.0, 3: 30.0, 36: 83.0})
    run_cycle(ctx, 1000.0)
    check(
        len([u for u, _ in POSTS if "node" in u]) == 2,
        "a satellite up at 83 deg takes a below-horizon incumbent's slot at once, on "
        "both nodes -- a slot below the horizon is idle",
    )
    check(
        len([u for u, _ in POSTS if "search" in u]) == 1,
        "the SEARCH is driven with the same map (it holds its own copy and has no frame to "
        "learn it from, unlike the assembler)",
    )
    if POSTS:
        check(
            POSTS[0][1]["prns"] == [36, 2, 3],
            "the swap replaces the down incumbent in ITS slot, leaving the rest alone",
        )

    # ---- hysteresis: a held satellite is not dropped the instant it dips --------------
    # Admitted above admit_deg, kept until it falls below evict_deg: BRDC visibility
    # flickers, and a slot that flickers is a satellite that never locks.
    POSTS[:] = []
    ctx = Ctx([1, 2, 3], {1: 2.0, 2: 40.0, 3: 30.0, 9: 2.0})
    run_cycle(ctx, 1000.0)
    _held_kept = not POSTS or all(1 in pl["prns"] for _u, pl in POSTS)
    check(
        _held_kept,
        "a HELD satellite at +2 deg (below the 10 deg admit mask) is KEPT -- "
        "that is the hysteresis band, and dropping it would be the flap",
    )
    check(
        not any(9 in pl["prns"] for _u, pl in POSTS),
        "... while a new satellite at the same +2 deg is not admitted: the band has two "
        "edges or it is not hysteresis",
    )

    # ---- a dead slot is reused at once -------------------------------------------------
    # A PRN with no ephemeris produces nothing, so there is nothing to re-acquire.
    POSTS[:] = []
    ctx = Ctx(
        [1, 2, 3], {2: 40.0, 3: 30.0, 36: 83.0}
    )  # PRN 1 absent from BRDC entirely
    run_cycle(ctx, 1000.0)
    check(
        any(36 in pl["prns"] for _u, pl in POSTS),
        "a slot holding a PRN with no ephemeris is reclaimed on sight",
    )

    # ---- a free slot goes to anyone, including a low satellite -------------------------
    # The admit mask justifies an eviction, and a free slot is not one. A satellite at +4 deg
    # is neither up (below the 10 deg admit mask) nor a probe (above -15 deg), and must still
    # get a slot that stands empty.
    POSTS[:] = []
    ctx = Ctx([1, 2, 3], {2: 40.0, 3: 30.0, 36: 4.0})  # PRN 1 gone: slot 0 is free
    run_cycle(ctx, 1000.0)
    check(
        any(36 in pl["prns"] for _u, pl in POSTS),
        "a free slot is filled by a 4 deg satellite -- nothing to re-acquire, and it is a "
        "probe today and a tracked satellite tomorrow",
    )

    # ... but it must not buy an eviction. Every slot holds a satellite that is up: nothing
    # is free, and a 4 deg candidate is not worth a re-acquisition.
    POSTS[:] = []
    ctx = Ctx([1, 2, 3], {1: 20.0, 2: 40.0, 3: 30.0, 36: 4.0})
    run_cycle(ctx, 1000.0)
    run_cycle(ctx, 1000.0 + 100000.0)
    check(
        not POSTS,
        "a 4 deg satellite does not evict anyone (the up-now bar still governs swaps)",
    )

    # ---- the probe supply is never evicted ---------------------------------------------
    # The deepest below-horizon satellites are the chain's noise probes. Trading one for
    # another tracked satellite costs the presence gate its noise floor.
    POSTS[:] = []
    deep = {
        1: -70.0,
        2: -65.0,
        3: -60.0,
        36: 83.0,
    }  # all three held sats are deep probes
    ctx = Ctx([1, 2, 3], deep)
    ctx.args.noise_probes = 3
    run_cycle(ctx, 1000.0)
    run_cycle(ctx, 1000.0 + 100000.0)
    check(
        not POSTS,
        "with noise_probes=3 and exactly 3 deep-below-horizon slots, none is evicted even "
        "for an 83 deg satellite -- the probe supply is not spare capacity",
    )
    deep4 = dict(deep)
    deep4[4] = -55.0  # a 4th deep satellite exists, unslotted
    ctx2 = Ctx([1, 2, 3], deep4)
    ctx2.args.noise_probes = 2  # only 2 must be held back
    POSTS[:] = []
    run_cycle(ctx2, 1000.0)
    run_cycle(ctx2, 1000.0 + 100000.0)
    check(
        any("36" in str(pl) for _u, pl in POSTS),
        "... but with only 2 needed, the shallowest deep slot is free to be traded",
    )

    # ---- dark probes (--probe-dark) -----------------------------------------------------
    # A satellite with ephemeris that cannot broadcast the signal (glo_l2oc: the GLO-M+ slots)
    # is signal-free at any elevation. probe_order puts those first, in PRN order, then the
    # deepest below -15 deg; the selector and desired_map share it.
    check(
        prnmap.probe_order({1: -20.0, 2: -40.0, 3: 10.0, 7: -16.0}, {12: (), 5: ()})
        == [5, 12, 2, 1, 7],
        "probe_order: the dark PRNs first in PRN order, then the deepest below -15 deg; a "
        "satellite above -15 deg is never a probe",
    )
    check(
        prnmap.probe_order({}, {1: (), 2: (), 4: (), 5: (), 12: ()}, held=[12, 5, 4, 8])
        == [4, 5, 12, 1, 2],
        "probe_order: the dark PRNs the nodes hold come first, so a plain GLO-M slot the map "
        "lacks never displaces a held M+ probe",
    )
    _wm2, _ = prnmap.desired_map(
        [8, 9, 4, 5, 12], {8: 40.0, 9: 30.0}, 3, 10.0, 0.0, dark=[1, 2, 3, 4, 5, 12]
    )
    check(
        _wm2 == [8, 9, 4, 5, 12],
        "desired_map: with every GLO-M and M+ slot dark, the held M+ probes stay and nothing "
        "is swapped (got %s)" % _wm2,
    )
    # Every slot is wanted once the dark probes count: a rising satellite finds no slot rather
    # than taking a dark probe's.
    _wm, _un = prnmap.desired_map(
        [8, 9, 4, 5], {8: 40.0, 9: 30.0, 11: 50.0}, 2, 10.0, 0.0, dark=[4, 5, 12]
    )
    check(
        _wm == [8, 9, 4, 5] and _un == [11],
        "desired_map: dark probes 4 and 5 keep their slots; the rising PRN 11 is reported "
        "unplaced (got %s, unplaced %s)" % (_wm, _un),
    )
    _wm0, _un0 = prnmap.desired_map(
        [8, 9, 4, 5], {8: 40.0, 9: 30.0, 11: 50.0}, 2, 10.0, 0.0
    )
    check(
        11 in _wm0 and not _un0,
        "... and without --probe-dark the same slots read as dead and are reused (got %s)"
        % _wm0,
    )
    _wm1, _ = prnmap.desired_map(
        [8, 9, 3, 6], {8: 40.0, 9: 30.0}, 2, 10.0, 0.0, dark=[4, 5]
    )
    check(
        sorted(_wm1) == [4, 5, 8, 9],
        "desired_map: dark probes the nodes do not hold take the dead slots (got %s)"
        % _wm1,
    )
    # Through the stage: the map holds the dark probes and posts nothing.
    POSTS[:] = []
    ctx = Ctx(
        [8, 9, 4, 5], {8: 40.0, 9: 30.0, 11: 50.0}, noise_probes=2, probe_dark=True
    )
    ctx.pred_dark = {4: (0.0, 0.0, 35.0, 0.0, 0.0), 5: (0.0, 0.0, -50.0, 0.0, 0.0)}
    run_cycle(ctx, 1000.0)
    check(
        not POSTS,
        "stage: with --probe-dark the dark probes' slots are not handed to a rising satellite",
    )

    # ---- an unwanted satellite does not displace another -------------------------------
    # Every slot holds a real satellite and one more has none, all below the horizon and none
    # a probe. The leftover-slot fill must not hand an unwanted occupant's slot to the
    # unslotted one: the next cycle would trade them back, a cold acquisition every interval
    # on every instance. Production thresholds.
    POSTS[:] = []
    sky = {1: 40.0, 2: 30.0, 3: -70.0, 4: -55.0, 5: -20.0, 6: -54.0}  # 6 has no slot
    ctx = Ctx(
        [1, 2, 3, 4, 5],
        sky,
        prn_reconfig_admit_deg=0.0,
        prn_reconfig_evict_deg=-2.0,
        noise_probes=1,
        prn_reconfig_interval_s=120.0,
    )
    for k in range(6):
        run_cycle(ctx, 1000.0 + k * 121.0)
    check(
        not POSTS,
        "two unwanted satellites never trade a slot: the map is a fixed point, not a swap "
        "every interval",
    )
    sky_dead = dict(sky)
    del sky_dead[5]  # ... but a dead slot still fills
    POSTS[:] = []
    ctx = Ctx(
        [1, 2, 3, 4, 5],
        sky_dead,
        prn_reconfig_admit_deg=0.0,
        prn_reconfig_evict_deg=-2.0,
        noise_probes=1,
        prn_reconfig_interval_s=120.0,
    )
    run_cycle(ctx, 1000.0)
    check(
        POSTS and POSTS[0][1]["prns"] == [1, 2, 3, 4, 6],
        "... while a slot whose PRN has no prediction is still handed to the unslotted one",
    )

    # ---- off does nothing at all -------------------------------------------------------
    POSTS[:] = []
    ctx = Ctx([1, 2, 3], {2: 40.0, 3: 30.0, 36: 83.0}, prn_reconfig="off")
    run_cycle(ctx, 1000.0 + 100000.0)
    check(not POSTS, "off is off")

    # ---- disagreeing nodes with no reference stop the stage ----------------------------
    POSTS[:] = []
    ctx = Ctx([1, 2, 3], {2: 40.0, 3: 30.0, 36: 83.0})

    def split_cycle(t):
        CTX[0] = ctx
        ctx.t0 = t
        ctx.prnmap.poll_t = t
        ctx.prnmap.maps = {"http://node1": [1, 2, 3], "http://node2": [1, 2, 9]}
        ctx.prnmap.tried = {ep: t for ep in ctx.trackers}
        prnmap.stage_prn_membership(ctx)

    split_cycle(1000.0)
    split_cycle(1000.0 + 100000.0)
    check(
        not POSTS,
        "a 1-1 split with no reference (no majority, nothing this broker posted) changes "
        "nothing -- nothing here is per-node, and neither side is the fleet's",
    )

    # ---- a node back on its boot list is put back on the fleet's map -------------------
    # A node restart reverts that node to its config's list.
    fleet, boot = [1, 2, 36], [1, 2, 3]
    nodes = ["http://node%d" % i for i in range(1, 5)]
    sky = {1: 40.0, 2: 30.0, 36: 83.0, 3: -5.0}
    odd = {n: list(fleet) for n in nodes}
    odd["http://node4"] = list(boot)

    def sweep(ctx, maps, t, pending=None):
        CTX[0] = None  # a resync reaches one node, not the shared node_state
        ctx.t0 = t
        ctx.prnmap.poll_t = t
        ctx.prnmap.maps = {k: list(v) for k, v in maps.items()}
        ctx.prnmap.tried = {ep: t for ep in ctx.trackers}  # all tried; absent = silent
        if pending is not None:
            ctx.prnmap.pending = dict(pending)
        prnmap.stage_prn_membership(ctx)

    POSTS[:] = []
    ctx = Ctx(fleet, sky)
    ctx.trackers = nodes
    sweep(ctx, odd, 1000.0)
    check(
        [u for u, _ in POSTS] == ["http://node4/set_prns"],
        "a 3-1 split (no broker history, as after a broker restart): the odd node, and "
        "only it, is sent the majority's map",
    )
    check(
        POSTS and POSTS[0][1] == {"prns": fleet},
        "... the whole map, unscheduled -- one node crosses, there is no fleet frame to share",
    )
    check(
        "http://node4" not in ctx.prnmap.maps,
        "... and its map is read back before anything else is decided",
    )
    n_posts = len(POSTS)
    sweep(ctx, {n: list(fleet) for n in nodes}, 1001.0)
    check(len(POSTS) == n_posts, "once it holds the map again, nothing more is posted")

    # ---- the map this broker last posted is the reference -----------------------------
    POSTS[:] = []
    ctx = Ctx(fleet, sky)
    ctx.prnmap.applied = list(fleet)
    sweep(ctx, {"http://node1": list(fleet), "http://node2": list(boot)}, 1000.0)
    check(
        [u for u, _ in POSTS] == ["http://node2/set_prns"],
        "a 1-1 split where one node holds the map this broker last posted: the other node "
        "missed it (a timeout, a restart) and is sent it",
    )

    # ---- mid-crossing is not a split --------------------------------------------------
    POSTS[:] = []
    LOGS[:] = []
    ctx = Ctx(fleet, sky)
    ctx.trackers = nodes
    sweep(ctx, odd, 1000.0, pending={"http://node1": True})
    check(
        not POSTS,
        "a swap still pending on any node: the fleet is mid-crossing, so nothing "
        "is resynced on a read-back that is not final",
    )
    check(
        not any("DISAGREE" in m for m in LOGS),
        "... and the crossing is not called a split",
    )

    # ---- a node that stays off the map is retried once per interval -------------------
    POSTS[:] = []
    ctx = Ctx(fleet, sky, prn_reconfig_interval_s=120.0)
    ctx.trackers = nodes
    sweep(ctx, odd, 1000.0)
    sweep(ctx, odd, 1010.0)  # still on its boot list: refused, or restarted again
    check(
        len(POSTS) == 1,
        "a node still off the map 10 s later is not re-posted every cycle",
    )
    sweep(ctx, odd, 1121.0)
    check(len(POSTS) == 2, "... and is retried once the interval has passed")

    # ---- no prediction this cycle: change nothing --------------------------------------
    POSTS[:] = []
    ctx = Ctx([1, 2, 3], {})
    run_cycle(ctx, 1000.0)
    run_cycle(ctx, 1000.0 + 100000.0)
    check(
        not POSTS,
        "an empty prediction evicts nobody (a BRDC outage is not a constellation "
        "outage)",
    )

    # ---- many slots, one post, one deadline -------------------------------------------
    # Several slots move in one scheduled post: the nodes cross once, and the map is never
    # half-applied. PRNs 1 and 2 are both gone from BRDC; two satellites are waiting.
    POSTS[:] = []
    ctx = Ctx([1, 2, 3], {3: 30.0, 30: 70.0, 36: 83.0})
    run_cycle(ctx, 1000.0)
    _node_posts = [(u, pl) for u, pl in POSTS if "node" in u]
    check(len(_node_posts) == 2, "one swap, posted to both nodes")
    check(
        _node_posts
        and all(30 in pl["prns"] and 36 in pl["prns"] for _u, pl in _node_posts),
        "both waiting satellites land in the same post -- not one per interval",
    )
    check(
        _node_posts and len({pl.get("at_hop") for _u, pl in _node_posts}) == 1,
        "... on one deadline, so both slots move on the same frame fleet-wide",
    )
    n_first = len(POSTS)
    run_cycle(ctx, 1000.0 + 1.0)
    check(
        len(POSTS) == n_first,
        "nothing further is posted: the map now matches the sky, and the read-back loop "
        "has to complete before another decision anyway",
    )

    # ---- the loop converges: once the nodes hold the map, nothing more is posted ------
    # The stage decides from the read-back map, so a POST that took is not re-issued;
    # otherwise it would swap a slot every interval forever.
    POSTS[:] = []
    ctx = Ctx([1, 2, 3], {3: 30.0, 36: 83.0})  # PRN 1 and 2 gone, one candidate
    run_cycle(ctx, 1000.0)
    run_cycle(ctx, 1000.0 + 7201.0)
    n_after = len(POSTS)
    for k in range(1, 8):
        run_cycle(ctx, 1000.0 + 7201.0 + k * 1000.0)
    check(
        len(POSTS) == n_after,
        "once the nodes hold the new map, no further swap is posted (the read-back loop "
        "converges instead of re-issuing)",
    )
    check(36 in ctx.node_state, "... and the nodes ended up holding the new satellite")

    # ---- the heartbeat: armed and idle must be visible --------------------------------
    # Having nothing to propose is the normal state, so a stage that only speaks when it acts
    # is indistinguishable from one that is not running. Nothing is posted here, so the
    # heartbeat is asserted on the log rather than on POSTS.
    POSTS[:] = []
    LOGS[:] = []
    ctx = Ctx([1, 2, 3], {1: 40.0, 2: 40.0, 3: 30.0})
    ctx.args.prn_reconfig_heartbeat_s = 900.0
    run_cycle(ctx, 1000.0)
    check(
        any("PRN MAP" in m and "APPLY" in m for m in LOGS),
        "an armed chain with nothing to propose still says so (the heartbeat)",
    )
    check(not POSTS, "... and still posts nothing")
    n_beats = len([m for m in LOGS if "APPLY" in m])
    run_cycle(ctx, 1000.0 + 100.0)
    check(
        len([m for m in LOGS if "APPLY" in m]) == n_beats,
        "... rate-limited: not once per cycle",
    )
    run_cycle(ctx, 1000.0 + 901.0)
    check(
        len([m for m in LOGS if "APPLY" in m]) == n_beats + 1,
        "... and it does beat again after the interval",
    )

    # ---- the map is published for read-only consumers, and fails open ----------------
    # The probe selector (--probe-require-slot) reads the live map but proposes no swaps, and
    # must never act on a partial or split map: that would drop real probes from the probe
    # set on a half-swept fleet.
    POSTS[:] = []
    ctx = Ctx([1, 2, 3], {1: 40.0, 2: 40.0, 3: 30.0})
    run_cycle(ctx, 1000.0)
    check(
        ctx.prnmap.consensus == [1, 2, 3],
        "a fully swept, unanimous fleet: the map is PUBLISHED",
    )
    check(not POSTS, "... and nothing is posted while the map already matches the sky")

    ctx2 = Ctx([1, 2, 3], {2: 40.0, 3: 30.0})
    CTX[0] = ctx2
    ctx2.t0 = 1000.0
    ctx2.prnmap.poll_t = 1000.0
    ctx2.prnmap.maps = {"http://node1": [1, 2, 3]}  # half a sweep (2 endpoints)
    prnmap.stage_prn_membership(ctx2)
    check(
        ctx2.prnmap.consensus is None,
        "a half-swept fleet publishes None -- consumers fail open, never on a partial map",
    )

    ctx2.prnmap.maps = {"http://node1": [1, 2, 3], "http://node2": [1, 2, 9]}  # split
    prnmap.stage_prn_membership(ctx2)
    check(ctx2.prnmap.consensus is None, "... and so does a SPLIT fleet")

    ctx3 = Ctx([1, 2, 3], {2: 40.0}, prn_reconfig="off")
    run_cycle(ctx3, 1000.0)
    check(
        ctx3.prnmap.consensus is None,
        "--prn-reconfig off: the stage does nothing at all (no GET -- replay stays exact)",
    )

    # ---- read: a fixed PRN list, read back and never posted ----------------------------
    # A chain under read (glo_l2of: the node refuses a live swap on an FDMA bank) never posts,
    # however long the sky wants a swap, and must still publish the consensus, or
    # --probe-require-slot fails open and the probes go to PRNs with no slot. The SBAS sky
    # stands in: under apply without pinned probes it wants the EGNOS probes traded for the
    # deeper GEOs (test_sbas_apply).
    print("read: the map is published, never posted")
    _sbas = [131, 133, 135, 121, 123, 136]
    _sky = {
        131: 33.0,
        133: 30.0,
        135: 28.0,
        121: -40.0,
        123: -45.0,
        136: -50.0,
        144: -70.0,
        127: -80.0,
        128: -85.0,
    }
    _kw = dict(
        noise_probes=3,
        prn_reconfig_admit_deg=0.0,
        prn_reconfig_evict_deg=-2.0,
        prn_reconfig_interval_s=120.0,
        signal="SBAS_L5_I_MC",
    )
    POSTS[:] = []
    run_cycle(Ctx(_sbas, _sky, prn_reconfig="apply", **_kw), 1000.0)
    check(
        bool(POSTS),
        "the SBAS sky under apply without pinned probes proposes a swap (the probes for "
        "deeper GEOs)",
    )
    POSTS[:] = []
    _r = Ctx(_sbas, _sky, prn_reconfig="read", **_kw)
    run_cycle(_r, 1000.0)
    run_cycle(_r, 1000.0 + 100000.0)
    check(not POSTS, "read posts nothing, however long the sky wants a swap")
    check(
        _r.prnmap.consensus == _sbas,
        "... and publishes the unanimous map for --probe-require-slot (got %s)"
        % _r.prnmap.consensus,
    )
    check(
        prnmap.probe_order(
            {p: e for p, e in _sky.items() if p in set(_r.prnmap.consensus or ())}
        )[:3]
        == [136, 123, 121],
        "... which keeps the probes on the slotted EGNOS GEOs",
    )
    POSTS[:] = []
    _r.prnmap.maps = {
        "http://node1": list(_sbas),
        "http://node2": [131, 133, 135, 121, 123, 9],
    }
    _r.prnmap.poll_t = _r.t0 = 1000.0 + 200000.0
    CTX[0] = _r
    prnmap.stage_prn_membership(_r)
    check(
        not POSTS and _r.prnmap.consensus is None,
        "... and a split under read is not resynced (nothing posted, consensus None)",
    )

    # ---- scheduled swaps: one frame, fleet-wide ---------------------------------------
    # A map posted for "now" lands on whatever frame each node is building, so the combiner
    # folds a window whose instances disagree about which satellite slot p holds. Every row is
    # well-formed on its own, so nothing downstream can catch it.
    print("scheduled swaps: every node crosses on the same frame")
    POSTS[:] = []
    _c = Ctx([1, 2, 3], {1: +40.0, 2: -50.0, 3: -60.0, 9: +30.0}, prn_reconfig="apply",)
    # The axis sample is 3 s old (left by an earlier cycle; the broker stamps this cycle's
    # with t0). The deadline must advance it by that age, not be written against the stale
    # hop.
    _c.fe_hop_now = 1_000_000_000.0
    _c.fe_hop_t = 2000.0 - 3.0
    run_cycle(_c, 2000.0)
    _tracker_posts = [(u, b) for u, b in POSTS if "search" not in u]
    _follow_posts = [(u, b) for u, b in POSTS if "search" in u]
    check(bool(_tracker_posts), "a swap is posted at all")
    check(
        all("at_hop" in b for _, b in _tracker_posts),
        "every TRACKER post carries an at_hop deadline",
    )
    _seqs = {b["at_hop"] for _, b in _tracker_posts}
    check(
        len(_seqs) == 1,
        "and it is the same hop on every node -- that is the whole point (%s)" % _seqs,
    )
    _want = 1_000_000_000 + int(
        round((3.0 + _c.args.prn_reconfig_lead_s) * _c.args.hops_per_sec)
    )
    check(
        _seqs == {_want},
        "the deadline is in hops: axis + (age + lead) x hops_per_sec, not samples "
        "(%d, got %s)" % (_want, _seqs),
    )
    # Without the age term the deadline would be 1 s in the past (lead 2 s, age 3 s), met by
    # every node on its next frame: an unscheduled swap that claims a schedule.
    check(
        min(_seqs) > 1_000_000_000 + int(round(3.0 * _c.args.hops_per_sec)),
        "... and it is strictly AHEAD of the fleet's position at post time",
    )

    # A stale axis is not extrapolated. Past prn_reconfig_axis_max_age_s the swap still posts
    # (fail open: a slot stuck on a set satellite is worse), but without a deadline.
    POSTS[:] = []
    LOGS[:] = []
    _c4 = Ctx(
        [1, 2, 3], {1: +40.0, 2: -50.0, 3: -60.0, 9: +30.0}, prn_reconfig="apply",
    )
    _c4.fe_hop_now = 1_000_000_000.0
    _c4.fe_hop_t = 2000.0 - 120.0  # two minutes stale, cap is 30 s
    run_cycle(_c4, 2000.0)
    _sp = [(u, b) for u, b in POSTS if "search" not in u]
    check(bool(_sp), "a 120 s-stale axis still POSTS the map (fail-open)")
    check(
        all("at_hop" not in b for _, b in _sp),
        "... but names no deadline it cannot stand behind",
    )
    check(any("FABRICATED deadline" in m for m in LOGS), "... and says so out loud")
    check(
        _follow_posts and all("at_hop" not in b for _, b in _follow_posts),
        "the SEARCH gets the map but not the deadline -- it has no frame boundary to test "
        "one against and ignores at_hop",
    )

    # No axis: post anyway, unscheduled. An unsynchronised swap is worse than a synchronised
    # one and better than none, since a slot stuck on a set satellite produces nothing.
    POSTS[:] = []
    _c2 = Ctx(
        [1, 2, 3], {1: +40.0, 2: -50.0, 3: -60.0, 9: +30.0}, prn_reconfig="apply",
    )
    _c2.fe_hop_now = None
    run_cycle(_c2, 2000.0)
    _tp = [(u, b) for u, b in POSTS if "search" not in u]
    check(bool(_tp), "with no axis the swap is still posted (fail-open)")
    check(
        all("at_hop" not in b for _, b in _tp),
        "... and carries no deadline rather than a fabricated one",
    )
    check(all(b.get("prns") for _, b in _tp), "... and still carries the map")

    # ---- the hysteresis band must be a band -------------------------------------------
    # With admit <= evict the same satellite is admitted and evicted on alternate cycles,
    # each flap a cold acquisition that reads as "low satellites cannot be tracked".
    print("\nthe hysteresis band: admit must be ABOVE evict")
    POSTS[:] = []
    LOGS[:] = []
    _c5 = Ctx(
        [1, 2, 3],
        {1: +40.0, 2: -50.0, 3: -60.0, 9: +30.0},
        prn_reconfig="apply",
        prn_reconfig_admit_deg=0.0,
        prn_reconfig_evict_deg=0.0,
    )
    run_cycle(_c5, 2000.0)
    check(
        any("no hysteresis band" in m for m in LOGS),
        "admit == evict is REFUSED and named",
    )
    check(not POSTS, "... and nothing is posted on a degenerate band")

    # The production setting, admit at the horizon and evict below it, is a valid band.
    POSTS[:] = []
    LOGS[:] = []
    _c6 = Ctx(
        [1, 2, 3],
        {1: +40.0, 2: -50.0, 3: -60.0, 9: +3.0},
        prn_reconfig="apply",
        prn_reconfig_admit_deg=0.0,
        prn_reconfig_evict_deg=-2.0,
    )
    _c6.fe_hop_t = 2000.0 - 1.0
    run_cycle(_c6, 2000.0)
    check(
        not any("no hysteresis band" in m for m in LOGS),
        "admit 0 / evict -2 is a valid band",
    )
    _p6 = [b for u, b in POSTS if "search" not in u]
    check(
        _p6 and 9 in _p6[0]["prns"], "... and a satellite at +3 deg gets a slot",
    )

    # ---- the deadline clock is alive --------------------------------------------------
    # A node that answers get_prns has a turning frame loop, so last_hop < 0 means nothing
    # feeds note_frame_hop() and every scheduled swap there applies immediately. The stage
    # must say so.
    print("\nthe deadline clock: last_hop < 0 on a live node is an ALARM")
    _c3 = Ctx([1, 2, 3], {1: +40.0}, prn_reconfig="apply")
    _ep = _c3.trackers[0]

    def _get_dead(url, timeout=5.0):
        return {"prns": [1, 2, 3], "last_hop": -1}

    def _get_live(url, timeout=5.0):
        return {"prns": [1, 2, 3], "last_hop": 1_000_000_000}

    def _get_absent(url, timeout=5.0):
        return {"prns": [1, 2, 3]}  # a node binary without the field

    for _fn, _want_alarm, _what in (
        (_get_dead, True, "last_hop = -1"),
        (_get_absent, True, "no last_hop field (old binary)"),
        (_get_live, False, "last_hop advancing"),
    ):
        prnmap._get = _fn
        LOGS[:] = []
        _c3.prnmap.maps = {}
        prnmap._poll(_c3, _c3.prnmap, [_ep])
        _hit = any("deadline clock is DEAD" in m for m in LOGS)
        check(
            _hit is _want_alarm,
            "%s -> %s" % (_what, "ALARM" if _want_alarm else "quiet"),
        )
        check(
            _c3.prnmap.maps.get(_ep) == [1, 2, 3],
            "... and the map is still read back either way (%s)" % _what,
        )
    prnmap._get = _no_get

    # ---- a satellite that cannot broadcast the signal is not a candidate -------------
    # Block IIR / IIR-M satellites predate L5: in an L5 slot each is a wasted slot and a
    # noise row in the presence population.
    print("\nsignal capability: from the IGS metadata SINEX, not Celestrak")
    import tempfile as _tf, os as _os, time as _time, types as _types
    from gnss_broker import prnmap as _pm

    _saved = _pm._IGS_SNX
    try:
        with _tf.TemporaryDirectory() as _d:
            _f = _os.path.join(_d, "meta.snx")
            open(_f, "w").write(
                "+SATELLITE/IDENTIFIER\n"
                "*SVN_ COSPAR ID SatCat Block__________ Comment\n"
                " G044 2000-040A  26407 GPS-IIR-A       x\n"
                " G058 2005-038A  28874 GPS-IIR-M       x\n"
                " G062 2010-022A  36585 GPS-IIF         x\n"
                " G074 2018-074A  43873 GPS-IIIA        x\n"
                "-SATELLITE/IDENTIFIER\n"
                "+SATELLITE/PRN\n"
                " G044 2000:198:00000 0000:000:00000 G22\n"
                " G058 2005:257:00000 0000:000:00000 G07\n"
                " G062 2010:146:00000 0000:000:00000 G01\n"
                " G074 2018:357:00000 0000:000:00000 G04\n"
                "-SATELLITE/PRN\n"
            )
            _pm._IGS_SNX = _f
            check(
                _pm.signal_incapable_prns("GPS_L5_Q_NH") == {22, 7},
                "L5: IIR-A and IIR-M excluded, IIF and IIIA kept (got %s)"
                % sorted(_pm.signal_incapable_prns("GPS_L5_Q_NH")),
            )
            check(
                _pm.signal_incapable_prns("GPS_L1C_P") == {22, 7, 1},
                "L1C: Block III only -- IIF is excluded too, so the predicate is really "
                "reading the block rather than passing anything modern",
            )
            check(
                _pm.signal_incapable_prns("GPS_L1CA") == set(),
                "L1 C/A: every GPS satellite carries it",
            )
            check(
                _pm.signal_incapable_prns("GAL_E5A_Q_CS") == set(),
                "Galileo: not modelled, so nothing excluded -- a filter that pretended "
                "otherwise would be a second way for a constellation to go dark",
            )
            # GLONASS: L3OC rides the K generations and the modernised M+; a plain GLO-M
            # satellite is FDMA-only. The generations are interspersed across the slots, so
            # the block, not a PRN floor, must decide.
            open(_f, "a").write(
                "+SATELLITE/IDENTIFIER\n"
                " R730 2007-065B  32395 GLO-M           x\n"
                " R755 2014-075A  40315 GLO-M+          x\n"
                " R705 2011-009A  37372 GLO-K1          x\n"
                " R706 2023-002A  55260 GLO-K1B         x\n"
                " R707 2022-156A  54377 GLO-K1+         x\n"
                " R711 2023-173A  57517 GLO-K2          x\n"
                "-SATELLITE/IDENTIFIER\n"
                "+SATELLITE/PRN\n"
                " R730 2008:001:00000 0000:000:00000 R01\n"
                " R755 2015:001:00000 0000:000:00000 R04\n"
                " R705 2011:100:00000 0000:000:00000 R09\n"
                " R706 2023:100:00000 0000:000:00000 R11\n"
                " R707 2022:300:00000 0000:000:00000 R19\n"
                " R711 2023:300:00000 0000:000:00000 R06\n"
                "-SATELLITE/PRN\n"
            )
            check(
                _pm.signal_incapable_prns("GLO_L3OC_P_NH") == {1},
                "GLONASS L3OC: only the plain GLO-M slot excluded; K1/K1B/K1+/K2 and M+ "
                "kept (got %s)" % sorted(_pm.signal_incapable_prns("GLO_L3OC_P_NH")),
            )
            check(
                _pm.signal_incapable_prns("GLO_L2OF") == set(),
                "GLONASS L2OF: FDMA is on every satellite, nothing excluded",
            )
            check(
                _pm.signal_incapable_prns("GLO_L2OC_P") == {1, 4},
                "GLONASS L2OC: the K generations alone -- GLO-M+ carries L3OC, not L2OC "
                "(got %s)" % sorted(_pm.signal_incapable_prns("GLO_L2OC_P")),
            )
            check(
                _pm.signal_incapable_prns("GPS_L5_Q_NH") == {22, 7},
                "... and the GLONASS rows did not leak into the GPS answer",
            )
            _cap = _pm.registry_capable("glo_l3oc")
            check(
                _cap is not None and 1 not in _cap and {4, 6, 9, 11, 19} <= _cap,
                "registry_capable: the chain NAME resolves (glo_l3oc -> GLO), the GLO-M "
                "slot is out, K and M+ in (got %s)"
                % (sorted(_cap)[:6] if _cap else _cap),
            )
            check(
                _pm.registry_capable("GLO_L2OF") is None,
                "registry_capable: a signal every satellite carries proves nothing -> None",
            )
            # Per-satellite exceptions (SVN_LACKS): one block name, GLO-K1B, covers 2014-2022
            # birds without L2OC (R802 without L3OC either) and 2025+ birds with it. The
            # exception follows the SVN, not the slot.
            open(_f, "a").write(
                "+SATELLITE/IDENTIFIER\n"
                " R802 2014-075A  40315 GLO-K1B         x\n"
                " R805 2020-075A  46805 GLO-K1B         x\n"
                " R808 2025-206B  65590 GLO-K1B         x\n"
                "-SATELLITE/IDENTIFIER\n"
                "+SATELLITE/PRN\n"
                " R802 2014:340:00000 0000:000:00000 R10\n"
                " R805 2020:300:00000 0000:000:00000 R12\n"
                " R808 2025:260:00000 0000:000:00000 R20\n"
                "-SATELLITE/PRN\n"
            )
            _l3 = _pm.signal_incapable_prns("GLO_L3OC_P_NH")
            _l2 = _pm.signal_incapable_prns("GLO_L2OC_P_OC")
            check(
                _l3 == {1, 10},
                "SVN_LACKS: R802 (a 2014 K1B) is out of L3OC wherever it flies; R805/R808, "
                "K1B too, stay in (got %s)" % sorted(_l3),
            )
            check(
                _l2 == {1, 4, 10, 12},
                "SVN_LACKS: R802 and R805 out of L2OC, R808 (a 2025 K1B) in -- the block "
                "alone would have kept all three (got %s)" % sorted(_l2),
            )
            check(
                _pm.signal_incapable_prns("GLO_L2OF") == set(),
                "... and an exception never touches a signal it does not name (FDMA L2OF)",
            )
            # SLOT_CARRIES: the slot's broadcaster carries L3OC whatever block the registry
            # assigns the slot (R01 is the fixture's GLO-M), and only for the signal named.
            _saved = _pm.SLOT_CARRIES
            _pm.SLOT_CARRIES = {("R", 1): ("L3OC",)}
            try:
                check(
                    _pm.signal_incapable_prns("GLO_L3OC_P_NH") == {10},
                    "SLOT_CARRIES: slot 1 (registry GLO-M) back in L3OC (got %s)"
                    % sorted(_pm.signal_incapable_prns("GLO_L3OC_P_NH")),
                )
                check(
                    _pm.signal_incapable_prns("GLO_L2OC_P_OC") == {1, 4, 10, 12},
                    "SLOT_CARRIES: an L3OC entry leaves L2OC alone (got %s)"
                    % sorted(_pm.signal_incapable_prns("GLO_L2OC_P_OC")),
                )
            finally:
                _pm.SLOT_CARRIES = _saved
            check(
                _pm.ensure_registry() is not None and _pm.ensure_registry() < 60.0,
                "ensure_registry: a fresh copy is left alone and its age returned",
            )
            # A re-used PRN must resolve to today's satellite: an expired assignment (SVN
            # G099 flew G01 until 1995) must not count. G099 has a block and comes later in
            # file order than G01's current satellite, so were it counted it would take
            # PRN 1, and an IIR-A on PRN 1 cannot carry L5.
            open(_f, "a").write(
                "+SATELLITE/IDENTIFIER\n"
                " G099 1989-044A  19802 GPS-IIR-A       x\n"
                "-SATELLITE/IDENTIFIER\n"
                "+SATELLITE/PRN\n"
                " G099 1990:001:00000 1995:001:00000 G01\n"
                "-SATELLITE/PRN\n"
            )
            check(
                _pm.signal_incapable_prns("GPS_L5_Q_NH") == {22, 7},
                "an expired PRN assignment is ignored -- current validity only",
            )
            # An assignment announced for a later date (G098 takes G01 in 2099) is not current
            # yet and must not displace the satellite flying G01 today.
            open(_f, "a").write(
                "+SATELLITE/IDENTIFIER\n"
                " G098 2099-001A  99998 GPS-IIR-A       x\n"
                "-SATELLITE/IDENTIFIER\n"
                "+SATELLITE/PRN\n"
                " G098 2099:001:00000 0000:000:00000 G01\n"
                "-SATELLITE/PRN\n"
            )
            check(
                _pm.signal_incapable_prns("GPS_L5_Q_NH") == {22, 7},
                "an assignment that has not started yet is ignored (got %s)"
                % sorted(_pm.signal_incapable_prns("GPS_L5_Q_NH")),
            )
            # A hand-over at 00:00 UT today: the registry ends the outgoing window (G097) as the
            # incoming one (G096, held until 2099) begins. G096 is listed first, so were both
            # counted the outgoing IIR-A would take PRN 9; were G096 not counted, PRN 9 would
            # have no satellite.
            _today = _time.strftime("%Y:%j:00000", _time.gmtime())
            open(_f, "a").write(
                "+SATELLITE/IDENTIFIER\n"
                " G096 2099-002A  99996 GPS-IIF         x\n"
                " G097 1999-055A  99997 GPS-IIR-A       x\n"
                "-SATELLITE/IDENTIFIER\n"
                "+SATELLITE/PRN\n"
                " G096 %s 2099:001:00000 G09\n"
                " G097 2000:001:00000 %s G09\n"
                "-SATELLITE/PRN\n" % (_today, _today)
            )
            _g9 = _pm.prn_blocks("G").get(9)
            check(
                _pm.signal_incapable_prns("GPS_L5_Q_NH") == {22, 7}
                and _g9 == "GPS-IIF",
                "a PRN handed over at 00:00 UT today is the incoming satellite's alone "
                "(got %s, PRN 9 %s)"
                % (sorted(_pm.signal_incapable_prns("GPS_L5_Q_NH")), _g9),
            )
            # The stage asks every cycle, so the registry is parsed once and reused while the
            # file and the date stand still; a rewritten file or a new day is read afresh.
            _opens = []

            def _counting_open(*a, **kw):
                _opens.append(a[0])
                return open(*a, **kw)

            def _in_2099(fmt, t=None):
                return "2099:001:00000"

            _mt = _os.stat(_f).st_mtime_ns
            _pm_time = _pm.time
            _pm.open = _counting_open
            try:
                _os.utime(_f, ns=(_mt + 1_000_000_000,) * 2)
                _l5 = [_pm.signal_incapable_prns("GPS_L5_Q_NH") for _ in range(2)]
                _glo = _pm.prn_blocks("R")
                check(  # 9 GLONASS PRNs: the 6 block rows + the 3 SVN_LACKS rows
                    len(_opens) == 1 and _l5 == [{22, 7}] * 2 and len(_glo) == 9,
                    "the registry is read once for repeated asks, any constellation "
                    "(opens %d)" % len(_opens),
                )
                _os.utime(_f, ns=(_mt + 2_000_000_000,) * 2)
                _l5 = _pm.signal_incapable_prns("GPS_L5_Q_NH")
                check(
                    len(_opens) == 2 and _l5 == {22, 7},
                    "... and read again once the file changes (opens %d)" % len(_opens),
                )
                _pm.time = _types.SimpleNamespace(
                    gmtime=_time.gmtime, strftime=_in_2099
                )
                _l5 = _pm.signal_incapable_prns("GPS_L5_Q_NH")
                check(
                    len(_opens) == 3 and _l5 == {22, 7, 1},
                    "... and on a new day, when G098's assignment from 2099:001 is in force "
                    "(got %s, opens %d)" % (sorted(_l5), len(_opens)),
                )
            finally:
                del _pm.open
                _pm.time = _pm_time
            # A replay pins the registry to its transcript's snapshot (GNSS_IGS_SNX). The
            # broker must read that file and never fetch over it, however old it is: a fetch
            # would replace the snapshot with today's registry.
            import importlib.util as _ilu
            import urllib.request as _ur

            _pin = _os.path.join(_d, "pinned.snx")
            open(_pin, "w").write(open(_f).read())
            _os.utime(_pin, (0, 0))
            _env = _os.environ.get("GNSS_IGS_SNX")
            _os.environ["GNSS_IGS_SNX"] = _pin
            try:
                _spec = _ilu.spec_from_file_location("prnmap_pinned", _pm.__file__)
                _pp = _ilu.module_from_spec(_spec)
                _spec.loader.exec_module(_pp)
            finally:
                if _env is None:
                    del _os.environ["GNSS_IGS_SNX"]
                else:
                    _os.environ["GNSS_IGS_SNX"] = _env
            _fetches = []

            def _no_fetch(*a, **kw):
                _fetches.append(a)
                raise IOError("no network in a test")

            _urlopen = _ur.urlopen
            _ur.urlopen = _no_fetch
            try:
                _age = _pp.ensure_registry()
            finally:
                _ur.urlopen = _urlopen
            check(
                _pp._IGS_SNX == _pin
                and not _fetches
                and _age is not None
                and _age > _pp.REGISTRY_MAX_AGE_S,
                "a pinned registry (GNSS_IGS_SNX) is read as it is: an old one is not "
                "fetched over (fetches %d, age %s)" % (len(_fetches), _age),
            )
            check(
                _pp.signal_incapable_prns("GPS_L5_Q_NH") == {22, 7},
                "... and the capability gate reads that file (got %s)"
                % sorted(_pp.signal_incapable_prns("GPS_L5_Q_NH")),
            )
            _pm._IGS_SNX = _os.path.join(_d, "missing")
            check(
                _pm.signal_incapable_prns("GPS_L5_Q_NH") == set(),
                "a missing registry excludes nothing -- wrongly dropping a real satellite "
                "is far worse than keeping a dead slot, and nothing would say why",
            )
    finally:
        _pm._IGS_SNX = _saved

    # ---- the fleet is whoever answers (10-24: cx42 on stock kotekan, glo_l2oc dark) ------
    print(
        "\nquorum: a silent node has no say; a partial sweep or a minority decides nothing"
    )
    _q_nodes = ["http://node%d" % i for i in range(1, 6)]
    _q_map = [4, 5, 6, 19]

    def _q_read(maps, tried):
        c = Ctx(_q_map, {19: 40.0}, prn_reconfig="read")
        c.trackers = list(_q_nodes)
        c.prnmap.maps = {k: list(v) for k, v in maps.items()}
        c.prnmap.tried = dict(tried)
        c.prnmap.poll_t = c.t0
        prnmap.stage_prn_membership(c)
        return c.prnmap.consensus

    _all_tried = {ep: 1000.0 for ep in _q_nodes}
    _four = {ep: _q_map for ep in _q_nodes[:4]}
    check(
        _q_read(_four, _all_tried) == _q_map,
        "4 of 5 answer, 1 silent (tried, no answer): the consensus is the 4's map -- one node down or on stock kotekan does not veto it",
    )
    check(
        _q_read(_four, {ep: 1000.0 for ep in _q_nodes[:4]}) is None,
        "... but not before the silent one has been TRIED: a partial sweep is not unanimity",
    )
    check(
        _q_read({ep: _q_map for ep in _q_nodes[:2]}, _all_tried) is None,
        "2 of 5 answer: no strict majority, no consensus (a broker cut off from most of the fleet does not act on a minority)",
    )
    _split4 = dict(_four)
    _split4["http://node4"] = [4, 5, 6, 20]
    check(
        _q_read(_split4, _all_tried) is None,
        "4 answer and disagree: still no consensus (a silent node does not make a split agree)",
    )

    # A split resync with a silent node: only the odd ANSWERING node is sent the map, and the
    # silent one (no map read) neither crashes the resync nor gets a post.
    POSTS[:] = []
    _rs = Ctx(fleet, sky)
    _rs.trackers = ["http://node%d" % i for i in range(1, 6)]
    _rs_maps = {n: list(fleet) for n in _rs.trackers[:3]}
    _rs_maps["http://node4"] = list(boot)  # node5 silent
    sweep(_rs, _rs_maps, 1000.0)
    check(
        [u for u, _ in POSTS] == ["http://node4/set_prns"],
        "3 fleet + 1 odd + 1 silent: only the odd answering node is put back (got %s)"
        % [u for u, _ in POSTS],
    )

    # _poll marks an endpoint tried whether or not it answers.
    _pc = Ctx([1, 2, 3], {1: 40.0}, prn_reconfig="read")
    _pc.prnmap.maps, _pc.prnmap.tried = {}, {}

    def _get_404(url, timeout=5.0):
        raise RuntimeError("HTTP Error 404: NOT_FOUND")

    _saved_get = prnmap._get
    try:
        prnmap._get = _get_404
        prnmap._poll(_pc, _pc.prnmap, [_pc.trackers[0]])
    finally:
        prnmap._get = _saved_get
    check(
        _pc.trackers[0] in _pc.prnmap.tried and _pc.trackers[0] not in _pc.prnmap.maps,
        "a 404 counts as tried, with no map: the sweep can complete around it",
    )

    test_boresight_rank()
    test_slots_config()
    test_cs_pairs()
    test_sbas_apply()
    test_chains_config()
    test_sbas_chains_yaml()

    print("\n%s (%d check(s) failed)" % ("FAIL" if _fails else "PASS", len(_fails)))
    return 1 if _fails else 0


if __name__ == "__main__":
    sys.exit(main())
