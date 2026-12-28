#!/usr/bin/env python3
"""The broker's GuoWang table with each sender's own ephemeris and clock where the receiver
decoded them.

gw_ephem_table.py tables the satellites from their TLEs (hundreds of metres) and the library's
theta, which drifts by microseconds between measurements. Each satellite also broadcasts its
orbit (good to ~1 cm over toe - 100 s to toe + 600 s) and clock bias on its low-rate channel,
re-issued every 5 minutes (guowang1202_nav). This job polls the receiver's symbols
(GnssNavSymbols, gw_symbols), decodes every satellite's issues, and writes the TLE table with
each decoded issue's arc in place of its TLE: ITRS position and velocity on a 10 s grid from
the broadcast orbit, and clk_s = af0 + offset, the broadcast bias being the sender's clock
offset as GPS's af0 is, and offset (--clock-offset-us) one constant for the receiver. Satellites
share codes, so each issue takes its name and code fields from the TLE record of its PRN that
flies where the issue puts it, on whichever of the two shells that is. The satellites outside
the almanac (sender IDs 109 and up) send only fill pages, which are skipped. An issue's arc is
cut to where its sender is above the horizon at the site (--site, CHORD's by default): the fit
arc can outlast the sender's pass, and past its set another satellite on the code is the one
up. A TLE segment is cut around the decoded arcs, so the TLE still covers the rest of the pass.
The output is rewritten (atomically) whenever an issue or the TLE table changes; the broker
reloads it by mtime (gw-table).

With --site-live (gw_pass_feed.py's outbox: per-pass terms the site receiver measures on the
satellites it tracks, schema site-gw-live/1) the table takes the site's measurement where the
broadcast is missing or wrong, and is written in the corrected form (chord-gnss-gw-ephem/1: the
records under "records_corr", "records" one entry a reader without "corr" fails on). A TLE record
of a satellite with no arc there takes the gated term of its pass (same catalogue number, same
TLE epoch, the term's pass overlapping the record): clk_s 0 and the term's "corr" (along-track
shift and the whole clock, gnss_ephemeris._gw_state and _gw_clk) with its clk_sigma_s. An arc
keeps its orbit, and takes a clock correction only when its clock is more than
SITE_CLOCK_DISAGREE_S off the satellite's clock as the site measures it now (the outbox's
sat_clocks, no TLE involved): some senders broadcast a bias microseconds off. An outbox without
sat_clocks gives the error of the issue's own arrivals (its arc_checks). Such a sender's own-orbit
records, and its arcs while no clock is measured, take its error over its last passes (the outbox's
sat_checks). The table is rewritten when an applied
term moves by SITE_REWRITE_CLK_S or SITE_REWRITE_DT_S. With --clock-offset-from-site the arcs'
offset is the site's measurement of it instead of --clock-offset-us: the feed's reference offset
less its receiver constant (the median of its decoded issues' measured minus arc arrival), while
the feed is fresh and the constant rests on SITE_REF_MIN_N issues; the terms are already on that
scale, so arcs and terms move together.

With --site-stream (gw_clock_stream.py --terms-out: the same terms refreshed every second from the
site's fit so far, gated on the next seconds' error rather than the whole pass's) a satellite the site
holds gets its term within seconds of first lock; both feeds' terms go in together, the newest fit
winning. The stream also carries "last_pass" terms: each satellite's last site pass, for its later
passes, whose record clk_sigma_s grows from sigma0_s at a rate (the clocks wander ~0.1-0.16 us an
hour between passes, 12-10), so the broker's seed gate (half a chip) takes them only while young.
A pass term always wins over a last-pass term. (A term's own "prior" key, from either feed, only
says its fit used a prior; it is a pass term.) The stream's file is ignored once STREAM_STALE_S old.
--site-stream without --site-live takes the stream's terms alone, on the configured arc offset: the
site's table seeded from CHORD's locks (the broker's chord_gw_seed.json, in the stream's schema).

With --decode-health-file it also exports each code's decode state for the viewer's
decode-health panel (decode_health.py): subframes decoded, whether its symbols decode now, and
whether a broadcast arc is in the table. With --progress-file it writes nav_decode's progress
file: each code's subframe count and when each subframe ended, over the last 2 minutes.

    gw_nav_table.py --tle-table gw_ephem_tle.json --out gw_ephem.json [--clock-offset-us 0]
                    [--symbols http://localhost:12048/gw_symbols] [--every 2] [--log PATH]
                    [--decode-health-file PATH] [--progress-file PATH] [--site-live PATH]
                    [--site-stream PATH] [--site LAT,LON,H]
"""

import argparse
import copy
import json
import os
import sys
import time
import traceback
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

import decode_health  # noqa: E402
import guowang1202_nav as gn  # noqa: E402
import guowang_passes as gp  # noqa: E402
from gnss_ephemeris import BDT_GPST, _azel, _ecef_of_llh  # noqa: E402

ARC = (-100.0, 600.0)  # the fit arc about toe (PAYLOAD.md)
# An issue's TLE record is one that puts the satellite this close, m: TLEs are good to a few km,
# and the wrong shell or satellite puts it hundreds of km off.
MATCH_M = 20e3
# The clock's uncertainty (clk_sigma_s), which the broker's clock solve reads: the library's
# theta scatters by microseconds; the broadcast bias agrees across satellites to tens of
# nanoseconds (PAYLOAD.md).
CLK_SIGMA_TLE_S = 5e-6
CLK_SIGMA_NAV_S = 50e-9
# An issue needs all four pages, and the symbols hold only 6 s of a 12 s page cycle, so a fresh
# start takes a few cycles to rebuild its issues. Until then the table on disk keeps its arcs
# (each good to toe + 600 s).
FIRST_WRITE_S = 60.0
PROGRESS_KEEP_S = 120.0
# Site terms (--site-live): an arc's clock is corrected only past what the site's measurement of it
# can explain (measured minus arc agreed to 0.07 us rms over 12-09's issues), with
# SITE_ARC_SIGMA_S, and only from SITE_ARC_MIN_ROWS rows (a row scatters ~0.6 us: the median of 100
# is good to ~0.08 us); a term covers its pass from first lock, padded; the table is rewritten when
# a term moves by this much.
SITE_CLOCK_DISAGREE_S = 0.3e-6
# A term reaches SITE_REACH_S past its last fitted row while its pass runs (the feed refits every
# 30 s); the feed's file is ignored once SITE_STALE_S old (it rewrites it at least every minute),
# so a stopped feed cannot carry a drifting clock into later passes.
SITE_REACH_S = 300.0
SITE_REF_MIN_N = 20
SITE_REWRITE_OFFSET_S = 5e-9
SITE_STALE_S = 180.0
SITE_ARC_SIGMA_S = 0.1e-6
SITE_ARC_MIN_ROWS = 100
# A sender whose broadcast clock the site has measured off on several issues (the feed's
# sat_checks: three senders ~1.4 us off on every issue, 12-09 and 12-23) gets that error on its
# own-orbit records, which are fitted to those issues, and on its arcs before their own check has
# SITE_ARC_MIN_ROWS rows. The measurement must rest on SITE_SAT_MIN_ISSUES issues and be at most
# SITE_SAT_MAX_AGE_S old.
SITE_SAT_MIN_ISSUES = 2
SITE_SAT_MAX_AGE_S = 48 * 3600.0
SITE_PAD_S = 120.0
TLE_EPOCH_MATCH_S = 1.0
SITE_REWRITE_CLK_S, SITE_REWRITE_DT_S = 10e-9, 5e-3
# The site's measurement of a satellite's clock (the feed's sat_clocks) corrects its arcs for this long
# (a new issue's error from it, 5 minutes apart: median 6 ns, 99th percentile 63 ns, 12-24..27); the
# table is rewritten when a correction moves by SITE_REWRITE_ARC_S.
SITE_CLOCK_MAX_AGE_S = 900.0
SITE_REWRITE_ARC_S = 0.1e-6
STREAM_STALE_S = 15.0
# The own-orbit forecaster's file (--own-orbit, gw_own_orbit.py, rewritten every 5 minutes) is
# ignored once this old.
OWN_STALE_S = 900.0
# A forecast this far (m) from elements newer than its fit missed a manoeuvre: the elements stand.
# Without one the two agree to a few km.
OWN_TLE_AGREE_M = 20e3
SENTINEL = {
    "prn": "this table needs a reader with records_corr (gnss_ephemeris._gw_clk)",
    "corr_table": 1,
}


def gpst(bdt_week, sow):
    """GPS seconds of BDT week and second of week."""
    return (bdt_week + 1356) * 604800.0 + sow - BDT_GPST


def sender(w, recs):
    """(record, shell): the TLE record among `recs` (one PRN's) of the satellite that sent the
    issue `w`, and the shell the issue is on: the record and shell that put the issue's
    position nearest the record's, at the record's grid point nearest toe within the issue's
    arc; (None, None) if none is within MATCH_M. Both shells are tried: a record's radius does
    not tell them apart (the 86 deg satellites pass at 7538-7551 km, the 50 deg ones at
    7513-7526 km), and the wrong shell puts the satellite thousands of km off."""
    week, toe = int(w["week"]), w["toe"]
    best, best_shell, best_d = None, None, MATCH_M
    for r in recs:
        k = int(round((gpst(week, toe) - r["t0_gpst"]) / r["dt"]))
        k = min(max(k, 0), len(r["pos"]) - 1)
        sow = toe + r["t0_gpst"] + k * r["dt"] - gpst(week, toe)
        if not ARC[0] <= sow - toe <= ARC[1]:
            continue
        for shell in gn.SHELL:
            p = gn.Ephemeris(shell=shell).position(w, sow)
            d = float(np.linalg.norm(p - np.array(r["pos"][k])))
            if d < best_d:
                best, best_shell, best_d = r, shell, d
    return best, best_shell


def is_fill(sf):
    """True for a fill page, sent by the satellites outside the almanac in place of an
    ephemeris: its last 24 bytes all read 0x2d + 8 (page - 1)."""
    b = np.packbits(np.asarray(sf.payload, dtype=np.uint8)[: len(sf.payload) // 8 * 8])
    return bool(np.all(b[-24:] == 0x2D + 8 * (sf.page - 1)))


def nav_record(prn, eph, w, offset_s, step_s, like, shell):
    """A table record over the issue's fit arc from its words `w` on `shell`; `like` (its
    sender's TLE record) supplies the satellite's name and code fields."""
    toe = w["toe"]
    week = int(w["week"])
    sows = np.arange(toe + ARC[0], toe + ARC[1] + 0.5 * step_s, step_s)
    orbit = gn.Ephemeris(shell=shell)
    pos = [orbit.position(w, s) for s in sows]
    vel = [(orbit.position(w, s + 0.5) - orbit.position(w, s - 0.5)) for s in sows]
    bias = eph.clock(w, toe + 0.5 * (ARC[0] + ARC[1]))
    r = {k: v for k, v in like.items() if k not in ("pos", "vel")}
    r.update(
        prn=prn,
        clk_s=bias + offset_s,
        t0_gpst=gpst(week, sows[0]),
        t1_gpst=gpst(week, sows[-1]),
        dt=step_s,
        toe_gpst=gpst(week, toe),
        pos=[[float(x) for x in p] for p in pos],
        vel=[[float(x) for x in v] for v in vel],
        source="nav",
        clk_sigma_s=CLK_SIGMA_TLE_S if gn.old_clock(w) else CLK_SIGMA_NAV_S,
        nav_bias_s=bias,
        nav_drift=w["af1"],
    )
    return r


def above_horizon(rec, site):
    """`rec` cut to its grid points where its satellite is above the horizon at `site` (lat,
    lon, h), or None with fewer than two. An issue's fit arc can outlast its sender's pass, and
    past the set another satellite on the code is the one up: on 12-11 code 1941's DIGUI-114
    arc ran on at -15 deg while DIGUI-38 was up."""
    lat, lon, h = site
    rx = _ecef_of_llh(lat, lon, h)
    up = [k for k, p in enumerate(rec["pos"]) if _azel(rx, p, lat, lon)[1] > 0.0]
    if len(up) < 2:
        return None
    a, b = up[0], up[-1]
    out = dict(rec, pos=rec["pos"][a : b + 1], vel=rec["vel"][a : b + 1])
    out["t0_gpst"] = rec["t0_gpst"] + a * rec["dt"]
    out["t1_gpst"] = rec["t0_gpst"] + b * rec["dt"]
    return out


def unix_of(sow, t_now):
    """The unix time of BDT second of week `sow`, in the week up to t_now."""
    now_sow = (t_now - 315964800 + 18 + BDT_GPST) % 604800  # GPST = UTC + 18 s
    return t_now - (now_sow - sow) % 604800


def cut(rec, t0, t1):
    """The parts of a gridded record outside [t0, t1], as records on its own grid (at least two
    points each)."""
    out = []
    g0, dt, n = rec["t0_gpst"], rec["dt"], len(rec["pos"])
    tt = [g0 + k * dt for k in range(n)]
    for keep in (
        [k for k in range(n) if tt[k] <= t0],
        [k for k in range(n) if tt[k] >= t1],
    ):
        if len(keep) < 2:
            continue
        a, b = keep[0], keep[-1]
        r = dict(rec, pos=rec["pos"][a : b + 1], vel=rec["vel"][a : b + 1])
        r["t0_gpst"] = tt[a]
        r["t1_gpst"] = min(rec["t1_gpst"], tt[b])
        out.append(r)
    return out


def site_term(terms, r):
    """The newest gated site term of record r's satellite and elements whose pass overlaps r; a
    last-pass term only when no pass term does."""
    best = None
    for last_pass in (False, True):
        best = _site_term(terms, r, last_pass)
        if best is not None:
            break
    return best


def _site_term(terms, r, last_pass):
    best = None
    for t in terms:
        if bool(t.get("last_pass")) != last_pass:
            continue
        if t["catnum"] != r.get("catnum") or not t.get("gated") or "corr" not in t:
            continue
        if (
            "tle_epoch_gpst" in r
            and abs(t["tle_epoch_gpst"] - r["tle_epoch_gpst"]) > TLE_EPOCH_MATCH_S
        ):
            continue
        w0 = t["first_lock_gpst"] - SITE_PAD_S
        w1 = t["fit_to_gpst"] + (SITE_PAD_S if t["ended"] else SITE_REACH_S)
        if w0 <= r["t1_gpst"] and r["t0_gpst"] <= w1:
            if best is None or t["fit_to_gpst"] > best["fit_to_gpst"]:
                best = t
    return best


def arc_check(checks, r):
    """The site's measured error (s) of arc r's arrivals, from the check of its issue, or None."""
    for c in checks:
        if (
            c["catnum"] == r.get("catnum")
            and abs(c["toe_gpst"] - r["toe_gpst"]) < 1.0
            and c["n_rows"] >= SITE_ARC_MIN_ROWS
        ):
            return c["arc_err_us"] * 1e-6
    return None


def clock_error(clocks, r):
    """Arc r's clock less the satellite's as the site measures it (`clocks`, site_clocks), s, modulo
    the 2 ms frame, or None."""
    c = clocks.get(r.get("catnum"))
    if c is None:
        return None
    t = c["gpst"] - r["toe_gpst"] - 0.5 * (ARC[0] + ARC[1])
    e = r["nav_bias_s"] + r["nav_drift"] * t - c["clk_us"] * 1e-6
    return (e + 1e-3) % 2e-3 - 1e-3


def arc_error(clocks, checks, r):
    """The site's measured error (s) of arc r's clock, or None."""
    e = clock_error(clocks, r)
    return arc_check(checks, r) if e is None else e


def hermite(rec, t):
    """A gridded record's position and velocity at GPST times t (within it): cubic Hermite on its
    pos and vel."""
    P, V = np.array(rec["pos"]), np.array(rec["vel"])
    x = (np.asarray(t, float) - rec["t0_gpst"]) / rec["dt"]
    k = np.clip(np.floor(x).astype(int), 0, len(P) - 2)
    s = (x - k)[:, None]
    h = rec["dt"]
    p0, p1, v0, v1 = P[k], P[k + 1], V[k], V[k + 1]
    pos = (
        (2 * s**3 - 3 * s**2 + 1) * p0
        + (s**3 - 2 * s**2 + s) * h * v0
        + (-2 * s**3 + 3 * s**2) * p1
        + (s**3 - s**2) * h * v1
    )
    vel = (
        (6 * s**2 - 6 * s) * p0
        + (3 * s**2 - 4 * s + 1) * h * v0
        + (-6 * s**2 + 6 * s) * p1
        + (3 * s**2 - 2 * s) * h * v1
    ) / h
    return pos, vel


def with_own(tle, own, offset_s, now):
    """The TLE table with each record that one of the own-orbit forecaster's (--own-orbit) passes
    spans in its place, on the record's own grid: the forecast's position and velocity, and the
    newest issue's clock at the record's middle (+ offset_s, as an arc's) with the forecaster's
    sigma. A record whose elements are newer than the fit and more than OWN_TLE_AGREE_M from the
    forecast stays as it is, with the distance under "own_off_km". The TLE table itself once the
    forecaster's file is OWN_STALE_S old."""
    if own is None or now - own.get("generated_unix", 0.0) > OWN_STALE_S:
        return tle
    by = {}
    for o in own.get("records", []):
        by.setdefault(o["catnum"], []).append(o)
    recs = []
    for r in tle["records"]:
        for o in by.get(r.get("catnum"), ()):
            if o["t0_gpst"] <= r["t0_gpst"] and r["t1_gpst"] <= o["t1_gpst"]:
                t = r["t0_gpst"] + r["dt"] * np.arange(len(r["pos"]))
                pos, vel = hermite(o, t)
                off = float(np.linalg.norm(pos - np.array(r["pos"]), axis=1).max())
                if r["tle_epoch_gpst"] > o["fit_epoch_gpst"] and off > OWN_TLE_AGREE_M:
                    r = dict(r, own_off_km=round(off / 1e3, 1))
                    break
                mid = 0.5 * (r["t0_gpst"] + r["t1_gpst"])
                r = dict(
                    r,
                    pos=np.round(pos, 3).tolist(),
                    vel=np.round(vel, 4).tolist(),
                    clk_s=o["clk_s"] + o["clk_rate"] * (mid - o["clk_ref_gpst"]) + offset_s,
                    clk_sigma_s=o["clk_sigma_s"],
                    source="own",
                    own_fit_epoch_gpst=o["fit_epoch_gpst"],
                    own_age_s=round(mid - o["fit_epoch_gpst"], 1),
                )
                break
        recs.append(r)
    return dict(tle, records=recs)


def clock_corr(err_s, ref_gpst, src, **note):
    """A record's correction for a broadcast clock measured err_s late: measured later than the
    record predicts = the sender's clock earlier than it broadcasts."""
    return dict(
        along_dt_s=0.0,
        dR_m=0.0,
        dN_m=0.0,
        clk_s=-err_s,
        clk_rate=0.0,
        clk_ref_gpst=ref_gpst,
        src=src,
        arc_err_us=round(err_s * 1e6, 3),
        **note
    )


def sat_corr(sats, r, now):
    """The correction of record r from its sender's check in `sats` (site_sats), or None."""
    c = sats.get(r.get("catnum"))
    if c is None:
        return None
    return clock_corr(
        c["arc_err_us"] * 1e-6,
        r["toe_gpst"],
        "site arc history",
        n_issues=c["n_issues"],
        age_h=round((now - c["t_unix"]) / 3600.0, 1),
    )


def build(
    tle, nav, terms=None, checks=(), term_shift_s=0.0, sats=None, now=0.0, clocks=None
):
    """The TLE table with the nav records in and each satellite's TLE records cut around its own
    arcs (codes are shared: another satellite on the code keeps its TLE). With `terms` (the
    site's, --site-live), the corrected form: a TLE record with no arc takes its pass's term,
    and an arc whose clock the site measured off (`clocks`, else `checks`) takes the measured
    clock. An arc with no such measurement and an own-orbit record take their sender's measured
    error (`sats`, site_sats), if it has one. Each correction says where it is from: corr.src
    "site arc check" (this pass) or "site arc history" (the sender's earlier passes, with n_issues
    and age_h).
    The terms are on the feed's reference offset; term_shift_s (the arcs' offset less that)
    moves them with the arcs.
    """
    sats = sats or {}
    doc = copy.deepcopy(tle)
    spans = {}
    for r in nav:
        spans.setdefault((r["prn"], r.get("catnum")), []).append(
            (r["t0_gpst"], r["t1_gpst"])
        )
    recs = []
    for r in doc["records"]:
        if r.get("source") != "own":
            r["clk_sigma_s"] = CLK_SIGMA_TLE_S
        parts = [r]
        for t0, t1 in spans.get((r["prn"], r.get("catnum")), []):
            parts = [q for p in parts for q in cut(p, t0, t1)]
        recs += parts
    nav = copy.deepcopy(nav)
    doc["nav_records"] = len(nav)
    if terms is None:
        doc["records"] = recs + nav
        return doc
    n_tle = n_arc = n_own = 0
    for r in recs:
        # the site's terms are against the TLE
        if r.get("source") == "own":
            c = sat_corr(sats, r, now)
            if c is not None:
                r["clk_sigma_s"] = SITE_ARC_SIGMA_S
                r["corr"] = c
                n_own += 1
            continue
        t = site_term(terms, r)
        if t is not None:
            r["clk_s"] = 0.0
            r["clk_sigma_s"] = t["clk_sigma_s"]
            if t.get("last_pass") and all(k in t for k in ("sigma_ref_gpst", "sigma0_s", "sigma_rate")):
                age = max(0.0, r["t0_gpst"] - t["sigma_ref_gpst"])
                r["clk_sigma_s"] = min(CLK_SIGMA_TLE_S, t["sigma0_s"] + t["sigma_rate"] * age)
            r["corr"] = dict(t["corr"])
            r["corr"]["clk_s"] = t["corr"]["clk_s"] + term_shift_s
            n_tle += 1
    for r in nav:
        # measured later than the arc predicts = the sender's clock earlier than it broadcasts
        e = arc_error(clocks or {}, checks, r)
        if e is None:
            c = sat_corr(sats, r, now)
        elif abs(e) > SITE_CLOCK_DISAGREE_S:
            c = clock_corr(e, r["toe_gpst"], "site arc check")
        else:
            c = None
            r["clk_sigma_s"] = min(r["clk_sigma_s"], SITE_ARC_SIGMA_S)
        if c is not None:
            r["clk_sigma_s"] = SITE_ARC_SIGMA_S
            r["corr"] = c
            n_arc += 1
    doc.update(
        schema="chord-gnss-gw-ephem/1",
        records=[SENTINEL],
        records_corr=recs + nav,
        site_corr=dict(tle_records=n_tle, arcs=n_arc, own=n_own),
    )
    return doc


def site_live(live, now):
    """(terms, checks) of the feed's file `live`, or ([], []) once it is SITE_STALE_S old."""
    if live is None or now - live.get("generated_unix", 0.0) > SITE_STALE_S:
        return [], []
    return live.get("terms", []), live.get("arc_checks", [])


def site_clocks(live, now):
    """{catnum: clock} of the feed's sat_clocks at most SITE_CLOCK_MAX_AGE_S old. {} once the file is
    SITE_STALE_S old."""
    if live is None or now - live.get("generated_unix", 0.0) > SITE_STALE_S:
        return {}
    g = now - 315964800 + 18
    return {
        c["catnum"]: c
        for c in live.get("sat_clocks", [])
        if g - c["gpst"] <= SITE_CLOCK_MAX_AGE_S
    }


def site_sats(live, now):
    """{catnum: check} of the feed's sat_checks that are to be applied: over SITE_CLOCK_DISAGREE_S,
    on SITE_SAT_MIN_ISSUES issues, at most SITE_SAT_MAX_AGE_S old. {} once the file is
    SITE_STALE_S old."""
    if live is None or now - live.get("generated_unix", 0.0) > SITE_STALE_S:
        return {}
    return {
        c["catnum"]: c
        for c in live.get("sat_checks", [])
        if abs(c["arc_err_us"]) * 1e-6 > SITE_CLOCK_DISAGREE_S
        and c["n_issues"] >= SITE_SAT_MIN_ISSUES
        and now - c["t_unix"] <= SITE_SAT_MAX_AGE_S
    }


def site_checks(chk, terms, now):
    """(terms, checks, sats) for --site-checks without --site-live: the checks of the feed's
    file `chk` beside the terms the table has from elsewhere (the stream's, or none). A table
    with no terms still takes the corrected form, which is the one that carries a clock
    correction."""
    _, checks = site_live(chk, now)
    return ([] if terms is None else terms), checks, site_sats(chk, now)


def stream_terms(stream, now):
    """The stream's terms (--site-stream), or [] once its file is STREAM_STALE_S old."""
    if stream is None or now - stream.get("generated_unix", 0.0) > STREAM_STALE_S:
        return []
    return stream.get("terms", [])


def arc_offset_s(configured_us, live, now):
    """The arcs' clock offset (s): the site's measurement (--clock-offset-from-site) when its feed
    is fresh and its receiver constant rests on SITE_REF_MIN_N issues, else the configured one.
    """
    terms, _ = site_live(live, now)
    if (
        live is not None
        and (terms or live.get("arc_checks"))
        and live.get("rx_const_us") is not None
        and (live.get("rx_const_n") or 0) >= SITE_REF_MIN_N
        and now - live.get("generated_unix", 0.0) <= SITE_STALE_S
    ):
        return (live["clock_offset_us"] - live["rx_const_us"]) * 1e-6
    return configured_us * 1e-6


def site_key(terms):
    """What a rewrite depends on: each gated term, quantised."""
    return tuple(
        sorted(
            (
                t["catnum"],
                t["first_lock_gpst"],
                round(t["corr"]["clk_s"] / SITE_REWRITE_CLK_S),
                round(t["corr"]["along_dt_s"] / SITE_REWRITE_DT_S),
                t["ended"],
            )
            for t in terms
            if t.get("gated") and "corr" in t
        )
    )


def write(doc, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(doc, fh)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tle-table", required=True, help="gw_ephem_table.py's output")
    ap.add_argument("--out", required=True, help="the broker's gw-table")
    ap.add_argument("--symbols", default="http://localhost:12048/gw_symbols")
    ap.add_argument(
        "--clock-offset-us",
        type=float,
        default=0.0,
        help="the receiver's GuoWang code against its GPS clock: +0.47 on the bladeRF",
    )
    ap.add_argument(
        "--every",
        type=float,
        default=2.0,
        help="seconds between reads of the symbols; under 3: the receiver keeps 6 s of them "
        "and a subframe is 3 s",
    )
    ap.add_argument(
        "--min-snr", type=float, default=8.0, help="symbol SNR to decode, dB"
    )
    ap.add_argument("--step-s", type=float, default=10.0)
    ap.add_argument("--log", help="append each decoded subframe here (jsonl)")
    ap.add_argument(
        "--decode-health-file", help="the viewer's decode-health JSON for this decoder"
    )
    ap.add_argument(
        "--progress-file", help="subframes decoded per code, as nav_decode's"
    )
    ap.add_argument(
        "--site-live", help="the site receiver's per-pass terms (gw_pass_feed.py)"
    )
    ap.add_argument(
        "--site-checks",
        help="the feed's file again, for its arc and sender checks alone: for a table that "
        "takes no pass terms from it (the site's own). The table is written in the corrected "
        "form",
    )
    ap.add_argument(
        "--site-stream",
        help="the site's per-second terms and last-pass priors (gw_clock_stream.py --terms-out)",
    )
    ap.add_argument(
        "--own-orbit",
        help="gw_own_orbit.py's forecasts, in place of the TLE records they cover",
    )
    ap.add_argument(
        "--clock-offset-from-site",
        action="store_true",
        help="the arcs' offset from the --site-live feed's measurement, else --clock-offset-us",
    )
    ap.add_argument(
        "--site",
        help="LAT,LON,H (deg, deg, m): the receiver, in place of CHORD's "
        "(guowang_passes.SITE); an arc keeps only where its sender is above it",
    )
    a = ap.parse_args()
    site = (
        tuple(float(x) for x in a.site.split(","))
        if a.site
        else (gp.SITE["lat"], gp.SITE["lon"], gp.SITE["h"])
    )
    dhw = decode_health.DecodeHealthWriter(
        a.decode_health_file, chain="gw_1202", sys="W", log=print
    )
    n_sf = {}  # prn -> subframes decoded
    ev = {}  # prn -> [(unix time the subframe ended, 1)]
    t_start = time.time()
    offset_s = a.clock_offset_us * 1e-6
    ephs, seen = {}, set()
    tle, tle_mtime, written = None, None, None
    live, site_mtime, stale = None, None, False
    stream, stream_mtime, stream_err = None, None, None
    chk, chk_mtime = None, None
    own, own_mtime, own_err = None, None, None
    logf = open(a.log, "a") if a.log else None
    failed = set()  # (prn, where, error) already reported

    def fail(prn, where):
        # A bad row or issue is skipped, not fatal: a restart loses every issue in hand and
        # meets the same row again (12-16: 236 restarts over a page-0 subframe). Once each.
        key = (prn, where, traceback.format_exc().strip().splitlines()[-1])
        if key not in failed:
            failed.add(key)
            print("PRN %s %s skipped:\n%s" % (prn, where, traceback.format_exc()), flush=True)
    while True:
        try:
            m = os.stat(a.tle_table).st_mtime_ns
            if m != tle_mtime:
                with open(a.tle_table) as fh:
                    tle = json.load(fh)
                tle_mtime = m
        except (OSError, ValueError) as e:
            print("TLE table unreadable: %s" % e, flush=True)
        if a.site_live:
            try:
                m = os.stat(a.site_live).st_mtime_ns
                if m != site_mtime:
                    with open(a.site_live) as fh:
                        live = json.load(fh)
                    site_mtime = m
            except (OSError, ValueError) as e:
                print("site terms unreadable: %s" % e, flush=True)
        if a.site_checks:
            try:
                m = os.stat(a.site_checks).st_mtime_ns
                if m != chk_mtime:
                    with open(a.site_checks) as fh:
                        chk = json.load(fh)
                    chk_mtime = m
            except (OSError, ValueError) as e:
                print("site checks unreadable: %s" % e, flush=True)
        if a.site_stream:
            try:
                m = os.stat(a.site_stream).st_mtime_ns
                if m != stream_mtime:
                    with open(a.site_stream) as fh:
                        stream = json.load(fh)
                    stream_mtime = m
                stream_err = None
            except (OSError, ValueError) as e:
                # Once per error: the stream may be missing for long stretches.
                if str(e) != stream_err:
                    print("site stream unreadable: %s" % e, flush=True)
                stream_err = str(e)
        if a.own_orbit:
            try:
                m = os.stat(a.own_orbit).st_mtime_ns
                if m != own_mtime:
                    with open(a.own_orbit) as fh:
                        own = json.load(fh)
                    own_mtime = m
                own_err = None
            except (OSError, ValueError) as e:
                if str(e) != own_err:
                    print("own orbits unreadable: %s" % e, flush=True)
                own_err = str(e)
        try:
            rows = json.load(
                urllib.request.urlopen(a.symbols + "/get_status", timeout=5)
            )
        except Exception as e:
            print("symbols unreadable: %s" % e, flush=True)
            rows = []
        synced = set()
        for row in rows:
            prn = row.get("prn")
            try:
                if row["snr_db"] < a.min_snr:
                    continue
                synced.add(prn)
                sym = np.array([b[1] for b in row["nav_obs"]["bits"]], dtype=float)
                for sf in gn.decode_subframes(sym):
                    if (prn, sf.sow) in seen:
                        continue
                    seen.add((prn, sf.sow))
                    n_sf[prn] = n_sf.get(prn, 0) + 1
                    ev.setdefault(prn, []).append(
                        (round(unix_of(sf.sow + 3, time.time()), 2), 1)
                    )
                    # The shell is the sender's, found once an issue is complete (sender).
                    if not is_fill(sf):
                        ephs.setdefault(prn, gn.Ephemeris(shell=50)).add(sf)
                    if logf:
                        logf.write(
                            json.dumps(
                                dict(
                                    prn=prn,
                                    page=sf.page,
                                    sow=sf.sow,
                                    payload="".join(str(int(b)) for b in sf.payload),
                                    t_unix=time.time(),
                                )
                            )
                            + "\n"
                        )
                        logf.flush()
            except Exception:
                fail(prn, "symbol row")
        if a.progress_file:
            t = time.time()
            for prn in ev:
                ev[prn] = [e for e in ev[prn] if t - e[0] < PROGRESS_KEEP_S]
            prns = {str(p): {"n": n_sf[p], "ev": ev[p]} for p in sorted(n_sf)}
            write(
                {
                    "schema": 1,
                    "t": round(t, 2),
                    "signals": {"GW_1202": {"sys": "W", "prns": prns}},
                },
                a.progress_file,
            )
        if tle is None:
            time.sleep(a.every)
            continue
        terms, checks, sats, clocks = None, [], {}, {}
        if a.site_live and a.clock_offset_from_site:
            offset_s = arc_offset_s(a.clock_offset_us, live, time.time())
        if a.site_live:
            t_now = time.time()
            terms, checks = site_live(live, t_now)
            sats = site_sats(live, t_now)
            clocks = site_clocks(live, t_now)
            terms = terms + stream_terms(stream, t_now)
            old = live is None or t_now - live.get("generated_unix", 0.0) > SITE_STALE_S
            if old != stale:
                stale = old
                print(
                    "site terms %s"
                    % ("STALE or missing: ignored" if stale else "fresh"),
                    flush=True,
                )
        elif a.site_stream:
            terms = stream_terms(stream, time.time())
        if a.site_checks and not a.site_live:
            terms, checks, sats = site_checks(chk, terms, time.time())
            clocks = site_clocks(chk, time.time())
        # Every complete issue whose arc reaches from 5 minutes ago into the future.
        now_sow = (
            time.time() - 315964800 + 18 + BDT_GPST
        ) % 604800  # GPST = UTC + 18 s
        nav, keys = [], []
        recs = {}
        for r in tle["records"]:
            recs.setdefault(r["prn"], []).append(r)
        for prn, eph in sorted(ephs.items()):
            for toe in sorted(eph.pages):
                if not eph.complete(toe):
                    continue
                if not (toe + ARC[0] - 300 <= now_sow <= toe + ARC[1]):
                    continue
                try:
                    w = eph.words(toe)
                    if not gn.has_clock(w):
                        continue
                    like, shell = sender(w, recs.get(prn, []))
                    if like is None:
                        continue
                    rec = above_horizon(
                        nav_record(prn, eph, w, offset_s, a.step_s, like, shell), site
                    )
                except Exception:
                    fail(prn, "issue %d" % toe)
                    continue
                if rec is None:
                    continue
                nav.append(rec)
                keys.append((prn, toe))
        with_arc = {k[0] for k in keys}
        for prn in n_sf:
            dhw.observe(
                "GW_1202",
                prn,
                time.time(),
                count=n_sf[prn],
                synced=prn in synced,
                eph=prn in with_arc,
            )
        dhw.flush(time.time())
        tle_used = with_own(tle, own, offset_s, time.time())
        state = (
            tle_mtime,
            own_mtime if tle_used is not tle else None,
            tuple(keys),
            site_key(terms) if terms is not None else None,
            tuple(
                (r["catnum"], r["toe_gpst"], round(e / SITE_REWRITE_ARC_S))
                for r in nav
                if (e := arc_error(clocks, checks, r)) is not None
                and abs(e) > SITE_CLOCK_DISAGREE_S
            ),
            round(offset_s / SITE_REWRITE_OFFSET_S),
            tuple(sorted((k, round(c["arc_err_us"], 1)) for k, c in sats.items())),
        )
        if state != written and (
            written is not None or time.time() - t_start >= FIRST_WRITE_S
        ):
            shift = 0.0
            if terms is not None and live is not None and "clock_offset_us" in live:
                shift = offset_s - live["clock_offset_us"] * 1e-6
            doc = build(
                tle_used, nav, terms, checks, shift, sats, time.time(), clocks
            )
            write(doc, a.out)
            written = state
            print(
                "%s wrote %s: %d nav arc(s) %s; %d own-orbit record(s); arc offset %.3f us%s"
                % (
                    time.strftime("%H:%M:%S"),
                    a.out,
                    len(nav),
                    " ".join("%d@%d" % k for k in keys),
                    sum(r.get("source") == "own" for r in tle_used["records"]),
                    offset_s * 1e6,
                    (
                        "; site terms on %(tle_records)d TLE record(s), %(arcs)d arc clock(s), "
                        "%(own)d own-orbit clock(s)"
                        % doc["site_corr"]
                        if "site_corr" in doc
                        else ""
                    ),
                ),
                flush=True,
            )
        # Forget subframes and issues more than 20 minutes old.
        for prn in ephs:
            for toe in [t for t in ephs[prn].pages if t < now_sow - 1200]:
                del ephs[prn].pages[toe]
        seen = {k for k in seen if k[1] >= now_sow - 1200}
        time.sleep(a.every)


if __name__ == "__main__":
    main()
