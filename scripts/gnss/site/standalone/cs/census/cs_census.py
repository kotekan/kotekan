#!/usr/bin/env python3
"""Site CentiSpace census: every pass of every CentiSpace object in the site's element file over
the site antenna, judged from the cs_1176 observables, with per-object state and events. It
judges and flags only: it never changes tracking, config, cs_db.json or any live file.

    cs_census.py [--out-dir DIR] [--now ISO] [--start ISO] [--inbox DIR] [--run-dir DIR] [--config YAML]

One run (every 10 min) judges every pass that set in [last_done, now - SETTLE_S) and writes, in
--out-dir:

    census.json     per object: name, catnum, codes, counters, the last KEEP_PASSES passes; flags
    events.jsonl    new_object, first_tracked, went_dark, back, external_detection
    state.json      last_done, per-object state, inbox offsets

A pass is an object's run above the horizon (STEP_S grid, OMM elements, skyfield) that peaks at
EL_MIN or higher. Its verdict:

    no_code   the receiver searches none of the object's codes (cs_db.json, cs_search prns)
    tracked   at least MIN_LOCK rows of its pilot with prompt_lock and fleet_present
    no_data   rows of any CentiSpace PRN or noise probe cover under COVER_MIN of its seconds above
              EL_MIN (a second within HB_S of a row is covered): the receiver was not observing
    dark      no track, peak at DARK_EL or higher
    low       no track, peak below DARK_EL (neither dark nor tracked)

prompt_lock alone is not a lock: it is true unless both s4_raw and fleet_present call the tap
blind, and 12-10 read it true on 80% of 221k noise-probe rows; fleet_present was true on none.
A pilot's rows start when the search acquires it and stop ~1 min after it sets, so a dark pass
usually has none ('rows' in its record). 'feed' is whether the sa-cs-feed log confirmed the
pass by the time it is judged (its lines carry the feed's processing time, which can lag the
pass). Only a dark pass extends an object's dark run, only a tracked one ends it. Reads only;
never prints the site.
"""
import argparse
import json
import math
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "p2_symbols"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "gw", "census"))
os.environ.setdefault("GNSS_SITE_YAML", "/home/kvand/gnss/standalone/run/broker/chains_l5.yaml")
import census_inputs as I  # noqa: E402  (iso, parse_iso, first_t, offset_for_time, Inbox)
import rxsite  # noqa: E402  (site: used, never printed)
from census_inputs import iso  # noqa: E402

RUN = "/home/kvand/gnss/standalone/run"
OUT = "/home/kvand/gnss/builds/cscensus"
CONFIG = "/home/kvand/gnss/standalone/config/bladerf_site.yaml"
SCHEMA = "cs-census/1"
EL_MIN = 15.0
DARK_EL = 30.0
STEP_S = 10.0
SETTLE_S = 300.0  # a pass is judged 5 min after it sets
LOOKBACK_S = 40 * 60.0  # passes last under 25 min: the grid starts this far before the window
MAX_SPAN_S = 2 * 86400.0  # one run judges at most this much (catching up after an outage)
SAME_PASS_S = 1800.0  # an object's passes are ~100 min apart: a peak this close was judged already
MIN_LOCK = 10  # one stray presence row is not a track
COVER_MIN = 0.5
HB_S = 2.0  # rows come every 1-2 s (12-10: 73912 rows a day per noise probe)
N_DARK = 2
KEEP_PASSES = 20
KEEP_DET = 50
PROBES = (1000, 1001, 1002)  # dark noise probes, codes no satellite carries
VERDICTS = ("tracked", "dark", "low", "no_data", "no_code")
NUM = rb"(-?[0-9][0-9.eE+-]*|null)"
PRN_RE = re.compile(rb'"prn":(\d+)')
CN0_RE = re.compile(rb'"cn0_coh_dbhz":' + NUM)
FEED_RE = re.compile(r"^(\S+Z) ")
CONFIRMED_RE = re.compile(r"(\d+) confirmed")  # a line can carry several events, '; '-separated

_TS = []


def ts():
    if not _TS:
        from skyfield.api import load

        _TS.append(load.timescale())
    return _TS[0]


def ts_unix(unix):
    """skyfield Time from unix seconds (guowang_passes.ts_unix: ts.utc(1970, 1, 1, 0, 0, unix)
    takes 1970's leap-second offset and lands 27 s early in 2026)."""
    unix = np.asarray(unix, float)
    day = np.floor(unix / 86400.0)
    return ts().utc(1970, 1, 1 + day, 0, 0, unix - day * 86400.0)


def parse_time(s):
    try:
        return float(s)
    except ValueError:
        return I.parse_iso(s if len(s) > 16 else s + ":00")


def load_omm(path):
    """{catnum: (name, EarthSatellite)} from an OMM JSON list."""
    from skyfield.api import EarthSatellite

    out = {}
    with open(path) as fh:
        for f in json.load(fh):
            out[int(f["NORAD_CAT_ID"])] = (f["OBJECT_NAME"], EarthSatellite.from_omm(ts(), f))
    return out


def elevations(sats, t):
    """{catnum: elevation (deg) over the site antenna at unix times t}."""
    from skyfield.api import wgs84

    (lat, lon, h), _, _ = rxsite.rx_ecef()
    site = wgs84.latlon(lat, lon, elevation_m=h)
    tt = ts_unix(t)
    out = {}
    for cat, (name, sat) in sats.items():
        out[cat] = (sat - site).at(tt).altaz()[0].degrees
    return out


def site_codes(db_path, config_path):
    """{catnum: (pilot, prns)}: cs_db.json's codes (PRN = g2_phase + 1) and the one cs_search
    tracks (None if it tracks none)."""
    import yaml

    with open(config_path) as fh:
        searched = set(yaml.safe_load(fh)["cs_search"]["prns"])
    with open(db_path) as fh:
        db = json.load(fh)["satellites"]
    prns = {}
    for rec in db.values():
        prns.setdefault(int(rec["norad"]), []).append(int(rec["g2_phase"]) + 1)
    out = {}
    for cat, ps in prns.items():
        pilot = None
        for p in sorted(ps):
            if p in searched:
                pilot = p
        out[cat] = (pilot, sorted(ps))
    return out


def read_feed(path):
    """{catnum: [unix]} of the sa-cs-feed log's 'confirmed' events (the line's time)."""
    out = {}
    if not os.path.exists(path):
        return out
    with open(path) as fh:
        for line in fh:
            m = FEED_RE.match(line)
            if m:
                for cat in CONFIRMED_RE.findall(line):
                    out.setdefault(int(cat), []).append(I.parse_iso(m.group(1)))
    return out


def read_obs(obs_dir, t0, t1):
    """The cs_1176 rows with t in [t0, t1]: (seen, rows, locks). seen: the whole seconds with any
    row, noise probes included (sorted array); rows: {prn: [t]}; locks: {prn: [(t, cn0_coh_dbhz)]}
    of the rows with prompt_lock and fleet_present."""
    seen, rows, locks = set(), {}, {}
    day = t0 - t0 % 86400.0
    while day <= t1:
        path = os.path.join(obs_dir, "cs_1176_%s.jsonl" % time.strftime("%Y%m%d", time.gmtime(day)))
        day += 86400.0
        if not os.path.exists(path):
            continue
        with open(path, "rb") as fh:
            fh.seek(I.offset_for_time(path, os.path.getsize(path), t0))
            for line in fh:
                t = I.first_t(line)
                if t is None or t < t0:
                    continue
                if t > t1 + 60.0:  # rows are written in time order
                    break
                if t > t1:
                    continue
                seen.add(int(t))
                if b'"noise_probe":true' in line:
                    continue
                m = PRN_RE.search(line)
                if m is None or int(m.group(1)) in PROBES:
                    continue
                prn = int(m.group(1))
                rows.setdefault(prn, []).append(t)
                if b'"prompt_lock":true' in line and b'"fleet_present":true' in line:
                    c = CN0_RE.search(line)
                    cn0 = float(c.group(1)) if c and c.group(1) != b"null" else None
                    locks.setdefault(prn, []).append((t, cn0))
    return np.array(sorted(seen)), rows, locks


def near(times, secs, tol=HB_S):
    """Whether each of secs has one of times (sorted) within tol s."""
    x = np.concatenate([[-np.inf], times, [np.inf]])
    i = np.searchsorted(x, secs)
    return np.minimum(x[i] - secs, secs - x[i - 1]) <= tol


def find_passes(t, el, t_a, t_b):
    """[(i0, i1)]: runs of samples above the horizon (i0..i1 inclusive) that rise inside the grid,
    set in [t_a, t_b) and peak at EL_MIN or higher."""
    up = np.concatenate([[0], (el >= 0.0).astype(int), [0]])
    d = np.diff(up)
    out = []
    for i0, i1 in zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1):
        if i0 == 0 or i1 == len(el) - 1:
            continue  # risen before the grid or not yet set
        if t_a <= t[i1] < t_b and el[i0 : i1 + 1].max() >= EL_MIN:
            out.append((int(i0), int(i1)))
    return out


def judge(t, el, i0, i1, pilot, obs, feed_t):
    """One pass's record: its times, peak, coverage, verdict and, if tracked, the track."""
    seen, rows, locks = obs
    t0, t1 = t[i0] - STEP_S, t[i1] + STEP_S  # the horizon crossings lie within one step outside
    k = i0 + int(np.argmax(el[i0 : i1 + 1]))
    sec = np.arange(math.ceil(t0), math.floor(t1) + 1)
    el_s = np.interp(sec, t, el)
    above = sec[el_s >= EL_MIN]
    cov = float(near(seen, above).mean()) if len(above) else 0.0
    rec = dict(rise=iso(t[i0]), set=iso(t[i1]), peak=iso(t[k]), el=round(float(el[k]), 1), cov=round(cov, 2),
               feed=any(t0 <= u <= t1 + SETTLE_S for u in feed_t))
    if pilot is None:
        rec["verdict"] = "no_code"
        return rec
    lk = [x for x in locks.get(pilot, ()) if t0 <= x[0] <= t1]
    rec["rows"] = sum(1 for u in rows.get(pilot, ()) if t0 <= u <= t1)
    rec["locked"] = len(lk)
    if len(lk) >= MIN_LOCK:
        cn0 = [c for u, c in lk if c is not None]
        high = sec[el_s >= DARK_EL]
        rec.update(verdict="tracked", first_lock=iso(lk[0][0]), last_lock=iso(lk[-1][0]),
                   cn0_max=round(max(cn0), 1) if cn0 else None, cn0_med=round(float(np.median(cn0)), 1) if cn0 else None,
                   lock_frac30=round(float(near(np.array([u for u, c in lk]), high).mean()), 2) if len(high) else None)
    elif cov < COVER_MIN:
        rec["verdict"] = "no_data"
    elif el[k] >= DARK_EL:
        rec["verdict"] = "dark"
    else:
        rec["verdict"] = "low"
    return rec


def new_object(cat, name, now):
    return dict(cat=cat, name=name, first_seen=iso(now), pilot=None, prns=[], last_tracked=None, last_peak=None,
                dark_run=0, dark_first=None, dark_since=None, n={v: 0 for v in VERDICTS}, passes=[])


def event(kind, now, o, **kw):
    e = dict(t=iso(now), kind=kind, cat=o["cat"], name=o["name"])
    e.update({k: v for k, v in kw.items() if v is not None})
    return e


def update(o, rec, now):
    """Apply one judged pass to object state o; returns the events it raises."""
    out = []
    v = rec["verdict"]
    o["n"][v] += 1
    o["passes"] = (o["passes"] + [rec])[-KEEP_PASSES:]
    o["last_peak"] = rec["peak"]
    if v == "tracked":
        if o["last_tracked"] is None:
            out.append(event("first_tracked", now, o, pass_rise=rec["rise"], el=rec["el"], cn0_max=rec["cn0_max"]))
        if o["dark_since"] is not None:
            out.append(event("back", now, o, pass_rise=rec["rise"], dark_since=o["dark_since"], cn0_max=rec["cn0_max"]))
        o.update(last_tracked=rec["last_lock"], dark_run=0, dark_first=None, dark_since=None)
    elif v == "dark":
        o["dark_run"] += 1
        if o["dark_run"] == 1:
            o["dark_first"] = rec["rise"]
        if o["dark_run"] == N_DARK:
            o["dark_since"] = o["dark_first"]
            dark = [p["rise"] for p in o["passes"] if p["verdict"] == "dark"][-N_DARK:]
            out.append(event("went_dark", now, o, pass_rise=rec["rise"], last_tracked=o["last_tracked"], dark_passes=dark))
    return out


def detection(d):
    """A valid inbox line as (catnum, dict(utc, source, detail, detected)), else None. detected is
    false for a null: the receiver looked and saw nothing."""
    try:
        cat = int(d["catnum"])
        utc = iso(parse_time(str(d["utc"])))
        src = str(d["source"])
    except (KeyError, TypeError, ValueError):
        return None
    return cat, dict(utc=utc, source=src, detail=d.get("detail"), detected=d.get("detected", True) is not False)


def flags(st):
    """Standing flags for a human: dark objects, detections of objects without a code, and codes
    cs_db.json holds that the receiver does not search."""
    out = []
    for o in st["objects"].values():
        if o["dark_since"] is not None:
            out.append(dict(flag="dark", cat=o["cat"], name=o["name"], since=o["dark_since"], dark_passes=o["dark_run"],
                            last_tracked=o["last_tracked"]))
        if o["prns"] and o["pilot"] is None:
            out.append(dict(flag="code_not_searched", cat=o["cat"], name=o["name"], prns=o["prns"]))
    uncoded = {}
    for d in st["detections"]:
        o = st["objects"].get(str(d["cat"]))
        if d.get("detected", True) and (o is None or o["pilot"] is None):
            uncoded.setdefault(d["cat"], []).append(d)
    for cat, ds in sorted(uncoded.items()):
        o = st["objects"].get(str(cat))
        out.append(dict(flag="new_transmitter", cat=cat, name=o["name"] if o else None, in_omm=o is not None,
                        detections=ds[-5:]))
    return out


def write_json(path, obj):
    tmp = os.path.join(os.path.dirname(path), "." + os.path.basename(path) + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, sort_keys=True)
    os.replace(tmp, path)


def run(a, now):
    """One census run at unix time now; returns (passes judged, events, last_done)."""
    sp = os.path.join(a.out_dir, "state.json")
    st = {}
    if os.path.exists(sp):
        with open(sp) as fh:
            st = json.load(fh)
    if not st:
        st = dict(schema=SCHEMA, last_done=a.start_t if a.start_t is not None else now - SETTLE_S - 86400.0,
                  objects={}, inbox={}, detections=[])
    t_a = st["last_done"]
    t_b = max(t_a, min(now - SETTLE_S, t_a + MAX_SPAN_S))
    sats = load_omm(os.path.join(a.run_dir, "cs", "omm", "cs05_omm_latest.json"))
    codes = site_codes(os.path.join(a.run_dir, "cs", "cs_db.json"), a.config)
    feed = read_feed(os.path.join(a.run_dir, "runs", "live", "sa-cs-feed.log"))
    events = []
    for cat, (name, sat) in sorted(sats.items()):
        o = st["objects"].get(str(cat))
        if o is None:
            o = st["objects"][str(cat)] = new_object(cat, name, now)
            pilot, prns = codes.get(cat, (None, []))
            events.append(event("new_object", now, o, coded=pilot is not None, pilot=pilot, prns=prns or None))
        o["pilot"], o["prns"] = codes.get(cat, (None, []))

    judged = 0
    if t_b > t_a:
        # on whole steps, so a pass's times do not depend on when the run starts
        t = np.arange(math.floor((t_a - LOOKBACK_S) / STEP_S) * STEP_S, t_b + 2 * STEP_S, STEP_S)
        el = elevations(sats, t)
        todo = []
        for cat in sorted(sats):
            for i0, i1 in find_passes(t, el[cat], t_a, t_b):
                todo.append((t[i1], cat, i0, i1))
        obs = read_obs(a.obs_dir, t[0], t[-1]) if todo else (np.zeros(0), {}, {})
        for _, cat, i0, i1 in sorted(todo):
            o = st["objects"][str(cat)]
            k = i0 + int(np.argmax(el[cat][i0 : i1 + 1]))
            if o["last_peak"] is not None and t[k] < I.parse_iso(o["last_peak"]) + SAME_PASS_S:
                continue
            rec = judge(t, el[cat], i0, i1, o["pilot"], obs, feed.get(cat, ()))
            events += update(o, rec, now)
            judged += 1

    inbox = I.Inbox(a.inbox, "*.jsonl", st["inbox"])
    for d in inbox.read():
        got = detection(d) if isinstance(d, dict) else None
        if got is None:
            inbox.bad += 1
            continue
        cat, det = got
        o = st["objects"].get(str(cat))
        coded = o is not None and o["pilot"] is not None
        st["detections"] = (st["detections"] + [dict(det, cat=cat)])[-KEEP_DET:]
        e = dict(t=iso(now), kind="external_detection" if det["detected"] else "external_null", cat=cat,
                 name=o["name"] if o else None, new_transmitter=det["detected"] and not coded)
        e.update(det)
        events.append(e)
    st["inbox"] = inbox.state()
    st["last_done"] = t_b

    os.makedirs(a.out_dir, exist_ok=True)
    if events:
        with open(os.path.join(a.out_dir, "events.jsonl"), "a") as fh:
            fh.write("".join(json.dumps(e, sort_keys=True) + "\n" for e in events))
    census = dict(schema=SCHEMA, generated=iso(now), last_done=iso(t_b), objects=st["objects"], flags=flags(st),
                  inbox_bad=st["inbox"]["bad"],
                  params=dict(el_min=EL_MIN, dark_el=DARK_EL, min_lock=MIN_LOCK, cover_min=COVER_MIN, n_dark=N_DARK))
    write_json(os.path.join(a.out_dir, "census.json"), census)
    write_json(sp, st)
    return judged, events, t_b


def args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", default=OUT)
    ap.add_argument("--now", help="ISO or unix (default: the clock)")
    ap.add_argument("--start", help="the first set time judged when there is no state (default: now - 1 day)")
    ap.add_argument("--inbox", help="other receivers' detections, *.jsonl (default OUT_DIR/inbox)")
    ap.add_argument("--run-dir", default=RUN, help="the site's run directory (obs/, cs/, runs/live/)")
    ap.add_argument("--config", default=CONFIG, help="the receiver's kotekan config (cs_search prns)")
    a = ap.parse_args(argv)
    a.obs_dir = os.path.join(a.run_dir, "obs")
    a.inbox = a.inbox or os.path.join(a.out_dir, "inbox")
    a.now_t = parse_time(a.now) if a.now else time.time()
    a.start_t = parse_time(a.start) if a.start else None
    return a


def main(argv=None):
    a = args(argv)
    t0 = time.time()
    judged, events, t_b = run(a, a.now_t)
    print("%s now %s: judged %d passes to %s, %d events (%.1f s)" % (
        time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), iso(a.now_t), judged, iso(t_b), len(events), time.time() - t0),
        flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
