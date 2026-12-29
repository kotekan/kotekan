#!/usr/bin/env python3
"""Elements for CentiSpace satellites that have left their catalogue orbit, from the receivers' own passes.

    cs_own_elements.py --db CS_DB.json --out OWN.csv --state DIR [--cache-dir DIR]
                       [--rows NAME=DIR ...] [--back-h 60] [--dry-run]

The catalogue follows a CentiSpace manoeuvre a day or more late, and until then the tables point both
receivers at the wrong place (69587 on 12-28: 2 s, 15 km). Each run:

1. reads the cs_1176 rows written since the last one (--rows: chord = CHORD's, site = this receiver's),
   and keeps for --back-h those with a steady prompt: hop, accumulated carrier phase, arc;
2. forms each satellite's passes, the Doppler from the phase between two rows (cs_orbit_fit.py);
3. asks cs_orbit_fit.decide() whether the newest catalogue set is on those passes, and if not fits
   elements to the passes since the satellite left it;
4. writes --out, an OMM CSV in the catalogue's columns with one row per satellite that needs one.
   cs_elements_fetch.py puts a row in place of the catalogue's while its EPOCH is the later one, so a
   file nobody renews gives way to the catalogue by itself. ELEMENT_SET_NO 0 marks the rows as ours.

A set changes only while its satellite is below the horizon. Every change is a line in STATE/events.jsonl;
STATE/status.json has the newest verdict per satellite. Never prints the site.
"""
import argparse
import csv
import datetime as dt
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cs_orbit_fit as cf  # noqa: E402

CARRIER = 1176.45e6
# What a source's rows count in: hops a second, unix time of hop 0 (None: the F-engine's, a whole second
# found from the row labels), the phase's fields, and the frequency its phase turns at with no Doppler.
SOURCES = {
    "chord": dict(hz=195312.5, hop0=None, fields=("fadr_hop", "fadr_cycles", "fadr_arc", "fadr_hop0"), base=CARRIER, max_dt=6.0),
    "site": dict(hz=1.92e6, hop0=1795132800.0, fields=("rec_hop", "adr_cycles", "adr_arc", None), base=-48.55e6, max_dt=1.6),
}
FOLD_HZ = 195312.5 / 4194.304  # CHORD knows a carrier Doppler modulo this
MAX_S4 = 0.45  # a steady prompt; prompt_lock is true on noise too
MIN_ROWS, MIN_PASS_S, PASS_GAP_S, NEAR_HZ = 20, 60.0, 1500.0, 3000.0
PASS_OVER_S = 600.0  # a pass is used once its last row is this old
COLS = ("src", "prn", "t", "hop", "phase", "arc", "arc0")


def iso(u):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(u))


def write_atomic(path, text):
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


# ---- rows ----
def parse(line, src, prns):
    """One jsonl row as (prn, t, hop, phase, arc, arc0), or None when it is no steady prompt of ours."""
    try:
        r = json.loads(line)
    except ValueError:
        return None
    if r.get("prn") not in prns or r.get("noise_probe"):
        return None
    s4 = r.get("s4_raw")
    h, p, a, a0 = (r.get(k) if k else 0 for k in SOURCES[src]["fields"])
    if s4 is None or s4 >= MAX_S4 or h is None or p is None or a is None or r.get("rec_hop") is None:
        return None
    # chord: the label of the phase's own hop, from the row's
    return r["prn"], r["t"] + (h - r["rec_hop"]) / SOURCES[src]["hz"], h, p, a, a0 or 0


def read_new(src, folder, offsets, prns, days):
    """The steady rows of the day files' new complete lines; offsets (bytes read per file) move on."""
    out = []
    for day in days:
        path = os.path.join(folder, "cs_1176_%s.jsonl" % day)
        try:
            size = os.path.getsize(path)
        except OSError:
            continue
        key = "%s/%s" % (src, day)
        pos = offsets.get(key, 0)
        if size <= pos:
            continue
        with open(path, "rb") as f:
            f.seek(pos)
            for line in f:
                if not line.endswith(b"\n"):
                    break
                pos += len(line)
                r = parse(line, src, prns)
                if r is not None:
                    out.append(r)
        offsets[key] = pos
    return np.array(out, float).reshape(-1, 6)


def doppler(src, t, hop, phase, arc, arc0):
    """(unix t, Hz) between neighbouring rows of one code, in time order."""
    s = SOURCES[src]
    hop0 = s["hop0"]
    if hop0 is None:
        # The F-engine starts on a whole second and the labels lag the samples by 20-40 ms; the hop
        # counter goes back at a new start.
        hop0 = np.empty(len(t))
        for k in np.split(np.arange(len(t)), np.flatnonzero(np.diff(t - hop / s["hz"]) > 30.0) + 1):
            hop0[k] = np.round(np.median((t - hop / s["hz"])[k]))
    u = hop0 + hop / s["hz"]
    # The interval from the hop counts: a unix time in a double is good to 0.2 us, 280 cycles here.
    dt_ = np.diff(hop) / s["hz"]
    g = (np.diff(arc) == 0) & (np.diff(arc0) == 0) & (dt_ > 0.3 * (src == "site")) & (dt_ > 0) & (dt_ < s["max_dt"])
    return ((u[1:] + u[:-1]) / 2)[g], np.diff(phase)[g] / dt_[g] - s["base"]


def passes(site, rows, norad, prns, share, sets, now):
    """The finished passes of one satellite, oldest first. rows: {(src, prn): (t, Hz)}; share: {prn:
    satellites on that code}; a row of a shared code goes to the satellite whose Doppler is nearest."""
    out = []
    for src in SOURCES:
        T, D = [], []
        for prn in prns:
            if (src, prn) not in rows:
                continue
            t, d = rows[(src, prn)]
            mine = np.abs(d - site.doppler(sets[norad], t))
            ok = (site.elevation(sets[norad], t) > -3) & (mine < NEAR_HZ)
            for o in share[prn] - {norad}:
                if o in sets:
                    ok &= (site.elevation(sets[o], t) < -3) | (np.abs(d - site.doppler(sets[o], t)) > 3 * mine + 300)
            T.append(t[ok])
            D.append(d[ok])
        if not T:
            continue
        t, d = np.concatenate(T), np.concatenate(D)
        u = np.argsort(t)
        t, d = t[u], d[u]
        for k in np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) > PASS_GAP_S) + 1):
            if len(k) >= MIN_ROWS and t[k[-1]] - t[k[0]] >= MIN_PASS_S and now - t[k[-1]] >= PASS_OVER_S:
                out.append(cf.Pass(t[k], d[k], FOLD_HZ, src))
    return sorted(out, key=lambda p: p.t[-1])


# ---- elements ----
def omm_epoch(u):
    return dt.datetime.fromtimestamp(u, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")


def omm_row(cat_row, sat, t):
    """The catalogue's row with the elements of sat carried to unix time t."""
    x = cf.at(sat, t)
    e, w = float(np.hypot(x[1], x[2])), float(np.arctan2(x[2], x[1]))
    deg = lambda a: "%.6f" % (np.degrees(a) % 360.0)
    return dict(cat_row, EPOCH=omm_epoch(t), MEAN_MOTION="%.10f" % x[0], ECCENTRICITY="%.9f" % e, INCLINATION=deg(x[3]), RA_OF_ASC_NODE=deg(x[4]), ARG_OF_PERICENTER=deg(w), MEAN_ANOMALY=deg(x[5] - w), MEAN_MOTION_DOT="0", MEAN_MOTION_DDOT="0", ELEMENT_SET_NO="0")


def load_own(state):
    """{norad: the fit in use} as kept by the last run."""
    out = {}
    for k, r in state.get("own", {}).items():
        s = cf.from_omm(r["omm"])
        out[int(k)] = dict(r["fit"], sat=s)
    return out


def kept(r):
    return {k: r[k] for k in ("tref", "n_pass", "first", "rms", "along", "along_err", "dn", "agree", "other", "checked")}


def misses(site, s, P):
    """[["on" / "off" / "unclear", s along the orbit or None]] of a set on the newest passes."""
    return [[k, None if m is None else round(m, 2)] for k, m in (cf.judge(site, s, p) for p in P[-cf.N_BACK :])]


def run(a, site, now, log):
    with open(a.db) as f:
        db = json.load(f)["satellites"]
    prns, share = {}, {}
    for e in db.values():
        prns.setdefault(e["norad"], set()).add(e["g2_phase"] + 1)
        share.setdefault(e["g2_phase"] + 1, set()).add(e["norad"])
    newest = sorted(glob.glob(os.path.join(a.cache_dir, "gp_centispace_*.csv")))[-1]
    with open(newest) as f:
        rd = csv.DictReader(f)
        cat = {int(r["NORAD_CAT_ID"]): r for r in rd}
        columns = rd.fieldnames
    sets = {n: cf.from_omm(cat[n]) for n in prns if n in cat}

    os.makedirs(a.state, exist_ok=True)
    spath, rpath = os.path.join(a.state, "state.json"), os.path.join(a.state, "rows.npz")
    try:
        with open(spath) as f:
            state = json.load(f)
        with np.load(rpath) as z:
            old = {k: z[k] for k in z.files}
    except (OSError, ValueError, KeyError):
        state, old = {}, {}
    offsets = state.get("offsets", {})
    n_days = int(np.ceil(a.back_h / 24.0)) + 1 if not offsets else 2
    days = [time.strftime("%Y%m%d", time.gmtime(now - 86400 * i)) for i in range(n_days - 1, -1, -1)]
    store, rows = {}, {}
    for src, folder in a.rows:
        new = read_new(src, folder, offsets, set(share), days)
        r = np.concatenate([old[src], new]) if src in old else new
        r = r[now - r[:, 1] < a.back_h * 3600.0]
        store[src] = r
        for prn in np.unique(r[:, 0]).astype(int):
            q = r[r[:, 0] == prn]
            q = q[np.argsort(q[:, 1], kind="stable")]
            t, d = doppler(src, *q[:, 1:].T)
            if len(t):
                rows[(src, int(prn))] = (t, d)
    state["offsets"] = {k: v for k, v in offsets.items() if k.split("/")[1] in days}

    own, status, events = load_own(state), {}, []
    keep = {}
    for n in sorted(sets):
        P = passes(site, rows, n, prns[n], share, sets, now)
        cur = own.get(n)
        new, why = cf.decide(site, sets[n], cur, P, now)
        up = max(site.elevation(s["sat"] if isinstance(s, dict) else s, [now])[0] for s in (sets[n], cur, new) if s is not None) > 0.0
        if up and new is not cur:
            new, why = cur, "in view, left as it is: " + why
        st = dict(name=cat[n]["OBJECT_NAME"], catalogue_epoch=cat[n]["EPOCH"][:19], passes=len(P), last_pass=iso(P[-1].t[-1]) if P else None, why=why, own=new is not None)
        st["catalogue"] = misses(site, sets[n], P)
        if cur is not None or new is not None:
            # the set in use until now, on passes it had not all seen; a first set on its own
            st["ours"] = misses(site, (cur or new)["sat"], P)
            st["ours_epoch"] = omm_epoch((cur or new)["tref"])[:19]
        if new is not None:
            # Later than the catalogue's, so that the merge takes it: this set was just judged against it.
            epoch = max(new["tref"], cf.epoch_unix(sets[n]) + 60.0)
            keep[str(n)] = dict(omm=omm_row(cat[n], new["sat"], epoch), fit=kept(new))
            st.update(own_epoch=omm_epoch(epoch)[:19], own_passes=new["n_pass"], own_rms_hz=round(new["rms"], 2), ahead_of_catalogue_s=round(cf.shift_s(new["sat"], sets[n], now), 2), dn_rev_day=round(new["dn"], 6))
        if new is not cur:
            kind = "dropped" if new is None else "fitted" if cur is None else "refitted"
            events.append(dict(dict(t=iso(now), kind=kind, norad=n), **st))
            log("%s %s: %s; %s" % (n, kind, why, {k: st[k] for k in st if k.startswith(("own_", "ahead", "catalogue", "ours"))}))
        status[str(n)] = st
    state["own"] = keep
    if a.dry_run:
        return status, events, keep
    np.savez(rpath + ".tmp.npz", **store)
    os.replace(rpath + ".tmp.npz", rpath)
    write_atomic(spath, json.dumps(state))
    write_atomic(os.path.join(a.state, "status.json"), json.dumps(dict(generated_utc=iso(now), catalogue=os.path.basename(newest), satellites=status), indent=1) + "\n")
    with open(os.path.join(a.state, "events.jsonl"), "a") as f:
        for e in events:
            f.write(json.dumps(e) + "\n")
    out = [",".join(columns)] + [",".join(str(r["omm"][c]) for c in columns) for r in keep.values()]
    text = "\n".join(out) + "\n"
    try:
        with open(a.out) as f:
            same = f.read() == text
    except OSError:
        same = False
    if not same:
        write_atomic(a.out, text)
    return status, events, keep


def source(v):
    name, _, folder = v.partition("=")
    if name not in SOURCES or not folder:
        raise argparse.ArgumentTypeError("NAME=DIR with NAME one of %s" % ", ".join(SOURCES))
    return name, folder


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", required=True, help="the CentiSpace database (cs_db.json)")
    ap.add_argument("--out", required=True, help="the element CSV cs_elements_fetch.py merges")
    ap.add_argument("--state", required=True, help="folder for the kept rows, status.json and events.jsonl")
    ap.add_argument("--cache-dir", default=os.path.expanduser("~/.cache/centispace"), help="the fetched catalogues")
    ap.add_argument("--rows", type=source, action="append", required=True, metavar="NAME=DIR", help="cs_1176_DAY.jsonl rows: chord=DIR and/or site=DIR")
    ap.add_argument("--back-h", type=float, default=60.0, help="hours of rows kept")
    ap.add_argument("--dry-run", action="store_true", help="write nothing; print the status")
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(HERE, "..", "p2_symbols"))
    import passes as P  # the site: used, never printed

    def log(msg):
        print("%s cs_own_elements: %s" % (iso(time.time()), msg), flush=True)

    t0 = time.time()
    status, events, keep = run(a, cf.Site(P.RX, P.UP), t0, log)
    if a.dry_run:
        print(json.dumps(status, indent=1))
    log("%d satellites, %d on our own elements%s, %.1f s" % (len(status), len(keep), (" (%s)" % ", ".join(sorted(keep))) if keep else "", time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
