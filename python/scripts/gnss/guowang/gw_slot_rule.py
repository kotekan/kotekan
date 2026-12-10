#!/usr/bin/env python3
"""The GuoWang slot rule on the current elements: every object of the newest OMM set placed in its
unit (50-deg plane or polar ring) and slot, on or off station, with its code from the slot rule.
Writes slots.json for the site census (gw_census.py, SPEC.md section 5.1 in builds/gwcensus).

Code rule (builds/gw1202/constellation.py, 11-05): code ID c = V - 448 (V = first 11 G2' chips,
first chip = LSB).
  * 50-deg plane: 18 slots of 20 deg; almanac satellite j (= ID - block start) sits at s' = 2j, the
    others at odd s'; group g = (s' mod 9) mod 5; the plane's 5 codes ascend with g.
  * polar ring (10 slots of 36 deg, ID block of 10): group g = j mod 2, the 2 codes ascend with g.
  * code blocks ascend in almanac ID order: polar rings first, then the 50-deg planes, so an
    unmeasured group is bounded by its measured neighbours in that order.
build_rows(), infer() and predict_codes() are constellation.py's build(), infer() and predict()
(test_gw_slot_rule.py checks them against it); this module adds the units by membership.

Units by membership, not RAAN: the members are seeded from builds/gw1202/plane_slot.json (11-05)
and carried forward in the previous slots.json. A unit's centre is the mean orbit normal of its
on-station members at the set's fetch time (mean elements with the secular J2 rates); an object
joins the nearest unit when its normal lies within max(1 deg, 5 x the rms offset of the members
within 1 deg of their medoid). On station: |a - a_shell| <= max(1 km, 5 x the MAD sigma of the
coded members' a) and |a - a 72 h earlier| <= 1 km. Placed: |slot residual| <= 5 x the rms residual of the unit's other on-station
members (a member between slots does not widen its own limit: DIGUI-35 sat 17 deg off its slot on
12-09). Codes: measured (library g2_phase), predicted or forced (unique), bounded, unknown.

    gw_slot_rule.py [--out slots.json] [--elements gp_hulianwang_X.csv] [--loo]
"""
import argparse
import calendar
import collections
import glob
import json
import math
import os
import re
import sys
import time

sys.dont_write_bytecode = True  # the census runs this without -B
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import guowang_db  # noqa: E402

SCHEMA = "gw-slot-rule/1"
SEED = "/home/kvand/gnss/builds/gw1202/plane_slot.json"
OMM_DIRS = (
    "/home/kvand/gnss/standalone/home/.cache/guowang",
    "/home/kvand/.cache/guowang",
)
OUT = "/home/kvand/gnss/builds/gwcensus/slots.json"
ORDER50 = [2, 1, 0, 3, 4, 5, 11, 10, 9, 7, 8, 6]  # almanac ID blocks 1-9, 10-18, ...
POLAR_RINGS = [
    (295.6, 22),
    (265.5, 32),
    (325.9, 42),
    (234.6, 52),
    (204.2, 62),
    (356.1, 72),
]
NORMAL_TOL_MIN_DEG = 1.0
A_TOL_MIN_KM = 1.0
DA_MAX_KM = 1.0
DA_SPAN_S = 72 * 3600.0
NEW_UNIT_MIN = 5
STAMP = re.compile(r"gp_hulianwang_(\d{8}T\d{6}Z)\.csv$")


def ring_name(raan):
    return "r%.0f" % raan


def circ_mean(deg):
    a = np.radians(np.asarray(deg, float))
    return math.degrees(math.atan2(np.sin(a).mean(), np.cos(a).mean())) % 360


def vtables():
    """(V, inverse): V[g2] = the first 11 G2' chips as an integer (first chip = LSB)."""
    import guowang_codes as gc

    m2 = gc.guowang_g2prime(2047 + 11)
    V = np.array([sum(int(m2[p + i]) << i for i in range(11)) for p in range(2047)])
    return V, {int(v): p for p, v in enumerate(V)}


# --------------------------------------------------------------------------- slot rule


def seed_units(rows):
    """{name: unit} as constellation.build groups plane_slot.json rows: 50-deg planes by the map
    table's plane, polar rings by RAAN within 4 deg of the ring's 11-05 RAAN."""
    out = {}
    for r in rows:
        if r["shell"] == "50" and r.get("plane") in ORDER50:
            out[r["sat"]] = "p%d" % r["plane"]
        elif r["shell"] == "polar" and r.get("raan") is not None:
            for raan, _ in POLAR_RINGS:
                if abs(((r["raan"] - raan + 180) % 360) - 180) < 4:
                    out[r["sat"]] = ring_name(raan)
                    break
    return out


def unit_list():
    """The units in constellation.build's order: 50-deg planes (ORDER50), then the polar rings."""
    return [dict(unit="p%d" % pl, ngroups=5) for pl in ORDER50] + [
        dict(unit=ring_name(raan), ngroups=2, start=start)
        for raan, start in POLAR_RINGS
    ]


def build_rows(sats):
    """Slot and group for every satellite with a unit (constellation.build on dicts carrying
    unit, u and aid); sets slot, group, ngroups, slot_resid in place. Returns the units.
    """
    units = unit_list()
    for un in units:
        mem = [
            s
            for s in sats.values()
            if s.get("unit") == un["unit"] and s.get("u") is not None
        ]
        if un["ngroups"] == 5:
            alm = [s for s in mem if s.get("aid") is not None]
            if not alm:
                uref = None
            else:
                start = 1 + 9 * ((min(s["aid"] for s in alm) - 1) // 9)
                uref = circ_mean([(s["u"] - 40.0 * (s["aid"] - start)) for s in alm])
            step, nslot = 20.0, 18
        else:
            start = un["start"]
            alm = [
                s
                for s in mem
                if s.get("aid") is not None and start <= s["aid"] < start + 10
            ]
            uref = (
                circ_mean([(s["u"] - 36.0 * (s["aid"] - start)) for s in alm])
                if alm
                else None
            )
            step, nslot = 36.0, 10
        un["uref"] = uref
        for s in mem:
            if uref is None:
                s.update(slot=None, group=None, ngroups=un["ngroups"], slot_resid=None)
                continue
            sp = int(round(((s["u"] - uref) % 360) / step)) % nslot
            g = (sp % 9) % 5 if nslot == 18 else sp % 2
            s.update(
                slot=sp,
                group=g,
                ngroups=un["ngroups"],
                slot_resid=((s["u"] - uref - step * sp + 180) % 360) - 180,
            )
        un["n"] = len(mem)
    return units


def infer(sats, units, known):
    """constellation.infer: known: sat -> c. Returns (seq, val, conflicts, nonmono, bounds): the
    group order, the measured code of each group, groups with two codes, order violations, and
    (lo, hi) bounds for every unmeasured group."""
    seq = [(u["unit"], g) for u in units[12:] for g in range(u["ngroups"])] + [
        (u["unit"], g) for u in units[:12] for g in range(u["ngroups"])
    ]
    grp = collections.defaultdict(set)
    for n, c in known.items():
        s = sats.get(n)
        if s and s.get("group") is not None:
            grp[(s["unit"], s["group"])].add(c)
    conflicts = {k: v for k, v in grp.items() if len(v) > 1}
    val = {k: min(v) for k, v in grp.items() if len(v) == 1}
    meas_seq = [(i, val[k]) for i, k in enumerate(seq) if k in val]
    nonmono = [
        (seq[a[0]], a[1], seq[b[0]], b[1])
        for a, b in zip(meas_seq, meas_seq[1:])
        if b[1] <= a[1]
    ]
    bounds = {}
    for i, k in enumerate(seq):
        if k in val:
            continue
        before = [j for j, _ in meas_seq if j < i]
        after = [j for j, _ in meas_seq if j > i]
        jb = max(before, default=-1)
        ja = min(after, default=len(seq))
        lo = (
            max([c for j, c in meas_seq if j < i], default=-200)
            + 1
            + sum(1 for j in range(i) if seq[j] not in val and j > jb)
        )
        hi = (
            min([c for j, c in meas_seq if j > i], default=1700)
            - 1
            - sum(1 for j in range(i + 1, len(seq)) if seq[j] not in val and j < ja)
        )
        bounds[k] = (lo, hi)
    return seq, val, conflicts, nonmono, bounds


def classify(s, known, val, conflicts, bounds):
    """(status, c, c_range) of one satellite, as constellation.predict."""
    key = (s.get("unit"), s.get("group"))
    if s["sat"] in known:
        return "measured", known[s["sat"]], None
    if key in conflicts:
        return "unknown", None, None
    if key in val:
        return "predicted", val[key], None
    if key in bounds and bounds[key][0] == bounds[key][1]:
        return "forced", bounds[key][0], None
    if key in bounds:
        return "bounded", None, bounds[key]
    return "unknown", None, None


def predict_codes(sats, units, code_g2, vt=None):
    """{name: dict(status, c, g2, c_range)} from {name: measured G2' phase} (constellation.predict
    on satellites that already carry unit and group)."""
    V, inv = vt or vtables()
    known = {n: int(V[g]) - 448 for n, g in code_g2.items() if n in sats}
    _, val, conflicts, _, bounds = infer(sats, units, known)
    out = {}
    for n, s in sats.items():
        st, c, rng = classify(s, known, val, conflicts, bounds)
        out[n] = dict(
            status=st, c=c, g2=inv.get(448 + c) if c is not None else None, c_range=rng
        )
    return out


def loo(sats, units, known):
    """Leave-one-out over the measured satellites: (exact, wrong, bounded only, wrong list)."""
    ok = bad = undet = 0
    badl = []
    for n in known:
        k2 = {m: c for m, c in known.items() if m != n}
        _, v2, _, _, b2 = infer(sats, units, k2)
        key = (sats[n].get("unit"), sats[n].get("group"))
        if key in v2:
            if v2[key] == known[n]:
                ok += 1
            else:
                bad += 1
                badl.append((n, v2[key], known[n]))
        else:
            lo, hi = b2.get(key, (None, None))
            undet += 1
            if lo is None:
                bad += 1
                badl.append((n, None, known[n]))
                continue
            if not (lo <= known[n] <= hi):
                bad += 1
                badl.append((n, (lo, hi), known[n]))
    return ok, bad, undet, badl


def seed_sats(rows, renamed=None):
    """{name: dict(sat, unit, aid, u)} from plane_slot.json rows (constellation.py's input)."""
    ren = renamed or {}
    units = seed_units(rows)
    out = {}
    for r in rows:
        n = ren.get(r["sat"], r["sat"])
        out[n] = dict(
            sat=n,
            unit=units.get(r["sat"]),
            aid=r.get("aid"),
            u=r.get("u"),
            shell=r.get("shell"),
        )
    return out


# --------------------------------------------------------------------------- current elements


def stamp_unix(path):
    m = STAMP.search(os.path.basename(path))
    return calendar.timegm(time.strptime(m.group(1), "%Y%m%dT%H%M%SZ")) if m else None


def omm_sets(dirs=OMM_DIRS):
    """[(fetch unix, path)] of every gp_hulianwang_<stamp>.csv in dirs, oldest first (a stamp
    present in two caches is taken once)."""
    seen = {}
    for d in dirs:
        for p in glob.glob(os.path.join(d, "gp_hulianwang_*.csv")):
            t = stamp_unix(p)
            if t is not None and os.path.basename(p) not in seen:
                seen[os.path.basename(p)] = (t, p)
    return sorted(seen.values())


def read_set(path, renamed=None):
    """{name: (catnum, Satrec, OBJECT_ID)} from an OMM CSV, names as guowang_passes.omm_name makes
    them, without the HULIANWANG prefix, through the library's renamed."""
    from sgp4 import omm
    from sgp4.api import Satrec

    ren = renamed or {}
    out = {}
    with open(path) as fh:
        for f in omm.parse_csv(fh):
            n = f["OBJECT_NAME"].strip().replace("HULIANWANG ", "").replace(" ", "-")
            n = ren.get(n, n)
            if n in out:
                continue
            rec = Satrec()
            omm.initialize(rec, f)
            out[n] = (int(f["NORAD_CAT_ID"]), rec, f.get("OBJECT_ID"))
    return out


def mean_state(rec, t_unix):
    """(orbit normal unit vector, u deg, a km, inclination deg) at t_unix from the mean elements
    with the secular rates (as plane_slot.py took u)."""
    epoch_unix = (rec.jdsatepoch + rec.jdsatepochF - 2440587.5) * 86400.0
    dtm = (t_unix - epoch_unix) / 60.0
    raan = rec.nodeo + rec.nodedot * dtm
    inc = rec.inclo
    h = np.array(
        [math.sin(inc) * math.sin(raan), -math.sin(inc) * math.cos(raan), math.cos(inc)]
    )
    u = math.degrees(rec.mo + rec.mdot * dtm + rec.argpo + rec.argpdot * dtm) % 360
    return h, u, rec.a * rec.radiusearthkm, math.degrees(inc)


def angle_deg(a, b):
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(a, b))))))


def robust_sigma(x):
    x = np.asarray(x, float)
    return 1.4826 * float(np.median(np.abs(x - np.median(x)))) if len(x) else 0.0


def place(elements, old, t_ref, members, aids, code_g2, vt=None):
    """The slot rule on one element set. elements/old: read_set() of the newest set and of the set
    ~72 h earlier (old may be empty); members: {name: unit} carried forward; aids: {name: almanac
    ID}; code_g2: {name: library G2' phase}. Returns (sats, units, shells, flags)."""
    sats = {}
    for n, (cat, rec, intl) in elements.items():
        h, u, a, inc = mean_state(rec, t_ref)
        da = None
        if n in old:
            da = a - old[n][1].a * old[n][1].radiusearthkm
        sats[n] = dict(
            sat=n,
            catnum=cat,
            intl=intl,
            h=h,
            u=u,
            a=a,
            inc=inc,
            da=da,
            aid=aids.get(n),
            shell="polar" if inc > 70 else "50",
        )
    # shells: a of the coded satellites
    shells = {}
    for sh in ("50", "polar"):
        a = [s["a"] for n, s in sats.items() if s["shell"] == sh and n in code_g2]
        if a:
            shells[sh] = dict(
                a_km=float(np.median(a)),
                tol_km=max(A_TOL_MIN_KM, 5 * robust_sigma(a)),
                n=len(a),
            )
    for s in sats.values():
        sh = shells.get(s["shell"])
        s["on_station"] = bool(
            sh is not None
            and abs(s["a"] - sh["a_km"]) <= sh["tol_km"]
            and s["da"] is not None
            and abs(s["da"]) <= DA_MAX_KM
        )
    # unit centres from the on-station members
    units = unit_list()
    flags = []
    cen = {}
    for un in units:
        mem = [
            sats[n]
            for n, x in members.items()
            if x == un["unit"] and n in sats and sats[n]["on_station"]
        ]
        if not mem:
            continue
        # the core: members within NORMAL_TOL_MIN_DEG of the medoid, so a member that left the
        # plane does not move the centre or widen the tolerance
        H = np.array([s["h"] for s in mem])
        D = np.degrees(np.arccos(np.clip(H @ H.T, -1.0, 1.0)))
        H = H[D[int(np.argmin(D.sum(1)))] <= NORMAL_TOL_MIN_DEG]
        c = H.mean(0)
        c /= np.linalg.norm(c)
        off = np.array([angle_deg(c, x) for x in H])
        rms = float(np.sqrt((off**2).mean()))
        cen[un["unit"]] = (c, max(NORMAL_TOL_MIN_DEG, 5 * rms))
        un.update(
            n_members=len(mem),
            rms_deg=round(rms, 3),
            tol_deg=round(cen[un["unit"]][1], 3),
            raan=round(math.degrees(math.atan2(c[0], -c[1])) % 360, 2),
        )
    for n, s in sats.items():
        best = None
        for un, (c, tol) in cen.items():
            d = angle_deg(c, s["h"])
            if d <= tol and (best is None or d < best[1]):
                best = (un, d)
        s["unit"] = best[0] if best else None
        s["normal_off_deg"] = round(best[1], 3) if best else None
        if n in members and members[n] != s["unit"]:
            flags.append(
                dict(kind="left_plane", sat=n, **{"from": members[n], "to": s["unit"]})
            )
    # unmatched on-station clusters
    loose = [s for s in sats.values() if s["unit"] is None and s["on_station"]]
    while loose:
        s0 = loose[0]
        grp = [s for s in loose if angle_deg(s0["h"], s["h"]) <= NORMAL_TOL_MIN_DEG]
        if len(grp) >= NEW_UNIT_MIN:
            flags.append(dict(kind="new_unit", sats=sorted(s["sat"] for s in grp)))
        loose = [s for s in loose if s not in grp]
    units = build_rows_keep(sats, units)
    # placement: residual against the rms of the unit's other on-station members
    ss = {}
    for un in units:
        res = [
            s["slot_resid"]
            for s in sats.values()
            if s["unit"] == un["unit"]
            and s["on_station"]
            and s.get("slot_resid") is not None
        ]
        ss[un["unit"]] = (float(np.sum(np.square(res))), len(res))
        un["resid_rms_deg"] = (
            round(math.sqrt(ss[un["unit"]][0] / len(res)), 3) if res else None
        )
    for s in sats.values():
        tot, k = ss.get(s["unit"], (0.0, 0))
        if s.get("slot_resid") is not None and s["on_station"]:
            tot, k = tot - s["slot_resid"] ** 2, k - 1
        s["placed"] = bool(
            s.get("slot") is not None
            and k > 0
            and abs(s["slot_resid"]) <= 5 * math.sqrt(max(tot, 0.0) / k)
        )
    codes = predict_codes(sats, units, code_g2, vt)
    _, _, conflicts, nonmono, _ = infer(
        sats,
        units,
        {n: codes[n]["c"] for n in codes if codes[n]["status"] == "measured"},
    )
    for k, v in sorted(conflicts.items()):
        flags.append(dict(kind="group_conflict", unit=k[0], group=k[1], c=sorted(v)))
    for a_, ca, b_, cb in nonmono:
        flags.append(
            dict(kind="order_violation", a=list(a_), c_a=ca, b=list(b_), c_b=cb)
        )
    for n, s in sats.items():
        s["code"] = codes[n]
    return sats, units, shells, flags


def build_rows_keep(sats, units_with_centres):
    """build_rows, keeping the centre fields already on the units."""
    extra = {
        u["unit"]: {k: v for k, v in u.items() if k not in ("unit", "ngroups", "start")}
        for u in units_with_centres
    }
    units = build_rows(sats)
    for u in units:
        u.update(extra.get(u["unit"], {}))
    return units


def rnd(x, k=3):
    return None if x is None else round(float(x), k)


def sat_row(s):
    """One satellite's slots.json row (null fields left out)."""
    c = s["code"]
    code = dict(
        status=c["status"],
        g2=c["g2"],
        c=c["c"],
        c_range=list(c["c_range"]) if c["c_range"] else None,
    )
    row = dict(
        catnum=s["catnum"],
        unit=s["unit"],
        member=s.get("member") or None,
        slot=s.get("slot"),
        group=s.get("group"),
        slot_resid=rnd(s.get("slot_resid"), 1),
        placed=s["placed"],
        on_station=s["on_station"],
        a_km=rnd(s["a"], 1),
        da72_km=rnd(s["da"], 2),
        aid=s.get("aid"),
        code={k: v for k, v in code.items() if v is not None},
    )
    return {k: v for k, v in row.items() if v is not None}


def dumps(obj):
    """JSON with one satellite (and one unit) per line."""
    head = {k: v for k, v in obj.items() if k not in ("units", "satellites")}
    lines = ["{"]
    for k, v in head.items():
        lines.append(" %s: %s," % (json.dumps(k), json.dumps(v, separators=(",", ":"))))
    for key in ("units", "satellites"):
        items = list(obj[key].items())
        lines.append(" %s: {" % json.dumps(key))
        for i, (n, v) in enumerate(items):
            lines.append(
                "  %s: %s%s"
                % (
                    json.dumps(n),
                    json.dumps(v, separators=(",", ":")),
                    "," if i < len(items) - 1 else "",
                )
            )
        lines.append(" }," if key == "units" else " }")
    lines.append("}")
    return "\n".join(lines) + "\n"


def write_atomic(path, text):
    d = os.path.dirname(os.path.abspath(path))
    tmp = os.path.join(d, "." + os.path.basename(path) + ".tmp")
    with open(tmp, "w") as fh:
        fh.write(text)
    os.replace(tmp, path)


def run(a):
    lib = guowang_db.load(a.db)
    ren = lib.get("renamed", {})
    code_g2 = {
        n: e["g2_phase"]
        for n, e in lib["satellites"].items()
        if e.get("g2_phase") is not None
    }
    with open(a.seed) as fh:
        seed_rows = json.load(fh)
    seed = seed_sats(seed_rows, ren)
    aids = {n: s["aid"] for n, s in seed.items() if s["aid"] is not None}
    members, carried = {n: s["unit"] for n, s in seed.items() if s["unit"]}, False
    prev = None
    if a.prev and os.path.exists(a.prev):
        try:
            with open(a.prev) as fh:
                prev = json.load(fh)
        except (OSError, ValueError):
            prev = None
    if prev and prev.get("schema") == SCHEMA:
        members = {
            n: s["unit"]
            for n, s in prev["satellites"].items()
            if s.get("member") and s.get("unit")
        }
        aids.update(
            {
                n: s["aid"]
                for n, s in prev["satellites"].items()
                if s.get("aid") is not None
            }
        )
        carried = True
    sets = omm_sets(a.omm_dir)
    path = a.elements or (sets[-1][1] if sets else None)
    if path is None:
        sys.exit("no OMM set in %s" % ", ".join(a.omm_dir))
    t_ref = stamp_unix(path)
    if t_ref is None:
        t_ref = os.path.getmtime(path)
    olds = [p for t, p in sets if t <= t_ref - DA_SPAN_S]
    old_path = olds[-1] if olds else None
    elements = read_set(path, ren)
    old = read_set(old_path, ren) if old_path else {}
    sats, units, shells, flags = place(elements, old, t_ref, members, aids, code_g2)
    for s in sats.values():
        s["member"] = bool(s["unit"] and s["on_station"])
    out = dict(
        schema=SCHEMA,
        about=__doc__.split("\n\n")[0].replace("\n", " "),
        made_utc=guowang_db.utc(guowang_db.dt.datetime.now(guowang_db.dt.timezone.utc)),
        elements=os.path.basename(path),
        elements_72h=os.path.basename(old_path) if old_path else None,
        epoch_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_ref)),
        members_from="slots.json" if carried else os.path.basename(a.seed),
        shells={
            k: {kk: rnd(vv, 3) if isinstance(vv, float) else vv for kk, vv in v.items()}
            for k, v in shells.items()
        },
        flags=flags,
        units={
            u["unit"]: {
                k: (rnd(v, 3) if isinstance(v, float) else v)
                for k, v in u.items()
                if k not in ("unit",)
            }
            for u in units
        },
        satellites={n: sat_row(sats[n]) for n in sorted(sats, key=guowang_db.sat_key)},
    )
    text = dumps(out)
    if a.out:
        write_atomic(a.out, text)
    cnt = collections.Counter((s["code"]["status"]) for s in sats.values() if s["unit"])
    print(
        "%s: %d objects, %d in units (%d on station, %d placed); codes %s; flags %s"
        % (
            os.path.basename(path),
            len(sats),
            sum(1 for s in sats.values() if s["unit"]),
            sum(1 for s in sats.values() if s["unit"] and s["on_station"]),
            sum(1 for s in sats.values() if s["unit"] and s["placed"]),
            dict(sorted(cnt.items())),
            dict(collections.Counter(f["kind"] for f in flags)),
        )
    )
    if a.loo:
        sats0 = seed
        units0 = build_rows(sats0)
        known = {
            ren.get(r["sat"], r["sat"]): r["cid"]
            for r in seed_rows
            if r.get("cid") is not None
        }
        print(
            "leave-one-out on %s: exact %d, wrong %d, bounded only %d %s"
            % ((os.path.basename(a.seed),) + loo(sats0, units0, known))
        )
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--out",
        default=OUT,
        help="slots.json to write (default %(default)s); '' writes nothing",
    )
    ap.add_argument(
        "--prev",
        help="the previous slots.json, whose members are carried forward (default: --out)",
    )
    ap.add_argument("--elements", help="the OMM CSV (default: the newest in --omm-dir)")
    ap.add_argument(
        "--omm-dir",
        action="append",
        help="OMM caches (repeatable; default the site's and the VM's)",
    )
    ap.add_argument(
        "--seed",
        default=SEED,
        help="plane_slot.json: the 11-05 members and almanac IDs",
    )
    ap.add_argument(
        "--db", default=guowang_db.DB_PATH, help="the library (measured codes)"
    )
    ap.add_argument(
        "--loo", action="store_true", help="also print the leave-one-out on the seed"
    )
    a = ap.parse_args(argv)
    a.omm_dir = a.omm_dir or list(OMM_DIRS)
    if a.prev is None:
        a.prev = a.out
    run(a)


if __name__ == "__main__":
    main()
