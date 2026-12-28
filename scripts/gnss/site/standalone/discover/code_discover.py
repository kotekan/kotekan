#!/usr/bin/env python3
"""Site code discovery: find the spreading codes of catalogued GuoWang and CentiSpace objects whose
code is unknown, and hear GuoWang satellites the library has as silent when they transmit again, with kotekan's gw_discover and cs_discover searches (bladerf_gnss.yaml).

    code_discover.py --site LAT,LON,ALT [--families gw,cs] [--el-min 25] [--margin-hz 2000]
                     [--plan]

Targets: catalogued objects above --el-min whose code is unknown (GuoWang: not in the library, or
g2_phase null, or a code but status no_transmission; CentiSpace: not in cs_db.json), least recently swept first, one per family at a time, each
swept again only after --resweep-s.

Sweep: the family's 2047 codes 64 a pass (set_prns, then set_doppler_hints at the target's SGP4
Doppler +- --margin-hz), read back after the pass (get_pass, get_detections): ~32 passes, about a
minute.

Attribution: among the family's catalogue objects above the horizon whose predicted Doppler is
within --attr-hz of a detection, an owner of the detected code takes it (a known satellite at its
Doppler: not a discovery; a GuoWang satellite owns its data half's code too, csk_g2 of kotekan's config), a transmitting one before a silent one, whose own code is a candidate; otherwise the closest object does, and the hit is a candidate when that
object is uncoded, whichever satellites already use the code (GuoWang codes are shared).

Confirmation (KV 12-12): the candidate's object is re-queued every --recheck-s, --rechecks times,
at the Doppler the hit implies: its offset from prediction carried as an along-track time shift
(a TLE error) and as a constant offset (an oscillator's). It is a discovery when at least --need of
them detect within the family's tolerance (FAMILIES tol) of either. The chance that noise alone passes the rule is the pass log's Gamma model
(GnssChannelizedSearch): a surface cell over k windows is Gamma(k)/k, so a re-check that cannot see
the code clears threshold T within the tolerance with p = 1 - (1 - Q(k, kT))^N, N the cells in the
tolerance's Doppler bins, and the rule with P(Binomial(rechecks, p) >= need).

Results:
- GuoWang: a code confirmed twice at least --repeat-s apart, each time within the family's
  tolerance of the object's prediction and with no other object as near, goes to the census inbox
  (--census-inbox, gw-census-site-discover/1), which proposes it for the library as it does a gx10
  code day; nothing here writes the library. Of two codes of one object the stronger is the
  ranging code, the other its data half's. A silent satellite heard on its library code goes there
  at its first confirmation.
- CentiSpace: a pilot and a data code confirmed on one object, seen at one code phase in a joint
  re-check, are added to cs_db.json ("<group> <norad> P1" the stronger, "P2" the other; backup
  <file>.bak_YYYYMMDD_discover, atomic write). One code alone is reported, not applied.
- Every object first seen in a catalogue, target swept, candidate, re-check verdict, confirmation
  and full sweep goes to OUT_DIR/discoveries.jsonl; OUT_DIR/state.json holds the current state
  (the site viewer's health panel reads both).

Elements (GuoWang): a sweep is made at the target's catalogue Doppler, so it sees nothing when the
satellite has left its elements. A target whose newest element set lies over ELEM_MOVED_KM from the
set before it, or is older than ELEM_STALE_S, is swept in its turn all the same, but the sweep is
recorded with elements "moved" or "stale" and is never a negative one.

--plan prints the targets and the objects above the horizon and exits: no request to kotekan.
Never prints the site position.
"""
import argparse
import calendar
import csv
import glob
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request

import numpy as np

C_LIGHT = 299792458.0
FS, FFT_LEN = 122.88e6, 64  # the bladeRF channelization: data time of hop h is frame0 + h * 64 / fs
CHIP_RATE = 2.046e6
N_CODES = 2047  # both families: PRN = G2 (GuoWang G2') phase + 1, 1..2047
N_SLOTS = 64
WGS84_A, WGS84_F = 6378.137, 1.0 / 298.257223563
OMEGA_E = 7.292115146706979e-5
SCHEMA_CENSUS = "gw-census-site-discover/1"
# Elements that may have the satellite elsewhere, as the census judges them (gw/census/census_cover.py
# STALE_S, MOVED_KM, with the measurements behind them).
ELEM_STALE_S = 36 * 3600.0
ELEM_MOVED_KM = 5.0
ELEM_BACK_S = ELEM_STALE_S + 6 * 3600.0  # how far back the set before an object's newest is looked for
FAMILIES = {
    # step: the stage's doppler_step; tol: a re-check's Doppler tolerance; window_s: one window
    "gw": dict(label="GuoWang", stage="gw_discover", carrier=1202.025e6, step=250.0, tol=500.0,
               window_s=2e-3, code_len=4092),
    "cs": dict(label="CentiSpace", stage="cs_discover", carrier=1176.45e6, step=500.0, tol=750.0,
               window_s=1e-3, code_len=2046),
}


def log(msg):
    print("%s code_discover: %s" % (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), msg), flush=True)


def iso(t):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


def write_json(path, obj, indent=None):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=indent)
        fh.write("\n")
    os.replace(tmp, path)


def read_json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


# --------------------------------------------------------------------------- statistics


def cell_tail(k, thr):
    """P(a pure-noise surface cell over k windows exceeds thr x the mean): Q(k, k thr)."""
    from scipy.special import gammaincc

    return float(gammaincc(k, k * thr))


def p_any(q, n_cells):
    """P(the largest of n_cells independent cells, each over threshold with q, is over it)."""
    return -math.expm1(n_cells * math.log1p(-q)) if q < 1.0 else 1.0


def binom_tail(n, p, need):
    return sum(math.comb(n, j) * p ** j * (1.0 - p) ** (n - j) for j in range(need, n + 1))


def chance(pass_info, step, margin, tol, rechecks, need, n_models=1, n_codes=N_CODES):
    """The chance figures of the confirmation rule for a stage pass's settings (get_pass: windows,
    threshold, cells_per_bin, alignments): p_hit, one code's sweep false alarm over the hint's
    bins; per_sweep, the false candidates a full sweep expects; p_recheck, one re-check's false
    alarm within the tolerance of any of n_models expected Dopplers (their bins counted apart, an
    upper bound); p_rule, P(at least need of rechecks); per_sweep_rule, the false discoveries a
    full sweep expects."""
    k, thr = int(pass_info["windows"]), float(pass_info["threshold"])
    cells = float(pass_info["cells_per_bin"]) * max(1, int(pass_info.get("alignments", 1)))
    q = cell_tail(k, thr)
    p_hit = p_any(q, (math.floor(2 * margin / step) + 1) * cells)
    p_re = p_any(q, n_models * (math.floor(2 * tol / step) + 1) * cells)
    p_rule = binom_tail(rechecks, p_re, need)
    return dict(p_hit=p_hit, per_sweep=n_codes * p_hit, p_recheck=p_re, p_rule=p_rule,
                per_sweep_rule=n_codes * p_hit * p_rule)


# --------------------------------------------------------------------------- sky


def site_ecef(lat, lon, alt_m):
    """(position km, local up unit vector) of a WGS84 geodetic site."""
    la, lo = math.radians(lat), math.radians(lon)
    e2 = WGS84_F * (2 - WGS84_F)
    n = WGS84_A / math.sqrt(1 - e2 * math.sin(la) ** 2)
    h = alt_m / 1e3
    r = np.array([(n + h) * math.cos(la) * math.cos(lo), (n + h) * math.cos(la) * math.sin(lo),
                  (n * (1 - e2) + h) * math.sin(la)])
    up = np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])
    return r, up


def jd_parts(t):
    t = np.asarray(t, float)
    day = np.floor(t / 86400.0)
    return 2440587.5 + day, (t - day * 86400.0) / 86400.0


def teme_to_ecef(r, v, t):
    """TEME position (km) and velocity (km/s) at unix times t -> Earth-fixed, by the IAU-82 GMST
    (UT1 taken as UTC, polar motion left out: ~1 Hz of LEO Doppler)."""
    jd, fr = jd_parts(t)
    T = (jd - 2451545.0 + fr) / 36525.0
    g = np.radians(((67310.54841 + (876600.0 * 3600 + 8640184.812866) * T + 0.093104 * T * T
                     - 6.2e-6 * T ** 3) % 86400.0) / 240.0)
    c, s = np.cos(g)[..., None], np.sin(g)[..., None]
    x = c[..., 0] * r[..., 0] + s[..., 0] * r[..., 1]
    y = -s[..., 0] * r[..., 0] + c[..., 0] * r[..., 1]
    vx = c[..., 0] * v[..., 0] + s[..., 0] * v[..., 1] + OMEGA_E * y
    vy = -s[..., 0] * v[..., 0] + c[..., 0] * v[..., 1] - OMEGA_E * x
    return np.stack([x, y, r[..., 2]], -1), np.stack([vx, vy, v[..., 2]], -1)


class Sky:
    """Elevation and Doppler of a catalogue's objects from the site, by SGP4."""

    def __init__(self, site, recs, carrier):
        from sgp4.api import SatrecArray

        self.recs = recs
        self.arr = SatrecArray(recs) if recs else None
        self.pos, self.up = site_ecef(*site)
        self.carrier = carrier

    def _geom(self, r, v):
        d = r - self.pos
        rng = np.linalg.norm(d, axis=-1)
        el = np.degrees(np.arcsin(np.clip((d @ self.up) / rng, -1, 1)))
        rdot = np.sum(d * v, axis=-1) / rng
        return el, -rdot * 1e3 / C_LIGHT * self.carrier

    def look(self, t):
        """(el deg, Doppler Hz) of every object at unix time t; NaN where SGP4 fails."""
        if self.arr is None:
            return np.zeros(0), np.zeros(0)
        jd, fr = jd_parts([t])
        e, r, v = self.arr.sgp4(jd, fr)
        r, v = teme_to_ecef(r[:, 0, :], v[:, 0, :], np.full(len(self.recs), t))
        el, dop = self._geom(r, v)
        bad = e[:, 0] != 0
        el[bad], dop[bad] = np.nan, np.nan
        return el, dop

    def curve(self, i, ts):
        """(el, Doppler) of object i at the unix times ts."""
        ts = np.asarray(ts, float)
        jd, fr = jd_parts(ts)
        e, r, v = self.recs[i].sgp4_array(jd, fr)
        r, v = teme_to_ecef(r, v, ts)
        el, dop = self._geom(r, v)
        el[e != 0], dop[e != 0] = np.nan, np.nan
        return el, dop


# --------------------------------------------------------------------------- catalogues


def newest(pattern):
    paths = sorted(glob.glob(pattern))
    return paths[-1] if paths else None


def omm_rows(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def satrec(row):
    from sgp4 import omm
    from sgp4.api import Satrec

    rec = Satrec()
    omm.initialize(rec, row)
    return rec


def epoch_unix(row):
    """An OMM row's EPOCH (unix s)."""
    whole, _, frac = row["EPOCH"].partition(".")
    return calendar.timegm(time.strptime(whole, "%Y-%m-%dT%H:%M:%S")) + float("0." + (frac or "0"))


def fetch_unix(path):
    """The fetch time in an OMM CSV's name (gp_<family>_YYYYMMDDTHHMMSSZ.csv, unix s)."""
    return calendar.timegm(time.strptime(os.path.basename(path)[-20:-4], "%Y%m%dT%H%M%SZ"))


def sets_before(omm_path, back_s):
    """{catnum: row}: each object's element set before the one in omm_path, from the cache's
    files fetched up to back_s earlier: the newest with another EPOCH for it."""
    now = {int(r["NORAD_CAT_ID"]): r["EPOCH"] for r in omm_rows(omm_path)}
    out, t_set = {}, fetch_unix(omm_path)
    family = os.path.basename(omm_path)[:-20]
    for p in sorted(glob.glob(os.path.join(os.path.dirname(omm_path), family + "*.csv")), reverse=True):
        if fetch_unix(p) >= t_set:
            continue
        if fetch_unix(p) < t_set - back_s or len(out) == len(now):
            break
        for r in omm_rows(p):
            cat = int(r["NORAD_CAT_ID"])
            if cat in now and cat not in out and r["EPOCH"] != now[cat]:
                out[cat] = r
    return out


def moved_km(old, new):
    """How far the element set `new` lies, at its own epoch, from where `old`, the object's set
    before it, puts the object (km, TEME); None when either does not propagate."""
    e0, r0, _ = old.sgp4(new.jdsatepoch, new.jdsatepochF)
    e1, r1, _ = new.sgp4(new.jdsatepoch, new.jdsatepochF)
    return None if e0 or e1 else float(np.linalg.norm(np.subtract(r0, r1)))


def element_doubt(o, now):
    """Why an object's elements may have it elsewhere at `now`: "moved", "stale", or None."""
    if (o.get("moved_km") or 0.0) > ELEM_MOVED_KM:
        return "moved"
    if now - o.get("epoch", now) > ELEM_STALE_S:
        return "stale"
    return None


def gw_name(object_name):
    """'HULIANWANG DIGUI 233' -> 'DIGUI-233', the library's names."""
    return object_name.replace("HULIANWANG", "").strip().replace(" ", "-")


class Catalogue:
    """One family's objects: catnum, name, launch (COSPAR) and codes (PRNs, empty when unknown),
    from the newest OMM CSV and the code library, with their Sky."""

    def __init__(self, fam, objs, site, omm_path):
        self.fam, self.objs, self.omm_path = fam, objs, omm_path
        self.by_cat = {o["catnum"]: i for i, o in enumerate(objs)}
        self.data = {}  # GuoWang: {ranging PRN: the PRN of its data half's code}
        self.owners = {}
        for o in objs:
            for c in o["codes"]:
                self.owners.setdefault(c, []).append(o["catnum"])
        self.sky = Sky(site, [o["rec"] for o in objs], FAMILIES[fam]["carrier"])

    def obj(self, catnum):
        i = self.by_cat.get(catnum)
        return None if i is None else self.objs[i]


def load_gw(omm_path, lib_path, site):
    lib = (read_json(lib_path, {}) or {}).get("satellites", {})
    by_cat = {}
    for name, e in lib.items():
        if isinstance(e, dict) and e.get("catnum") is not None:
            by_cat[int(e["catnum"])] = (name, e.get("g2_phase"), e.get("status") == "no_transmission")
    objs, seen = [], set()
    before = sets_before(omm_path, ELEM_BACK_S)
    for row in omm_rows(omm_path):
        cat = int(row["NORAD_CAT_ID"])
        if cat in seen:
            continue
        seen.add(cat)
        name, g2, silent = by_cat.get(cat, (gw_name(row["OBJECT_NAME"]), None, False))
        rec = satrec(row)
        objs.append(dict(catnum=cat, name=name, cospar=row.get("OBJECT_ID", ""), rec=rec,
                         codes=[] if g2 is None else [int(g2) + 1], in_lib=cat in by_cat,
                         silent=silent and g2 is not None, epoch=epoch_unix(row),
                         moved_km=moved_km(satrec(before[cat]), rec) if cat in before else None))
    return Catalogue("gw", objs, site, omm_path)


def cs_codes(db_path):
    """{norad: {"P1": PRN, "P2": PRN}} and {norad: group label} of cs_db.json."""
    sats = (read_json(db_path, {}) or {}).get("satellites", {})
    codes, groups = {}, {}
    for name, e in sats.items():
        parts = name.split()
        if len(parts) != 3 or parts[2] not in ("P1", "P2") or not isinstance(e, dict):
            continue
        norad = int(e.get("norad") or parts[1])
        codes.setdefault(norad, {})[parts[2]] = int(e["g2_phase"]) + 1
        groups[norad] = parts[0]
    return codes, groups


def load_cs(omm_path, db_path, site):
    codes, _ = cs_codes(db_path)
    objs, seen = [], set()
    for row in omm_rows(omm_path):
        cat = int(row["NORAD_CAT_ID"])
        if cat in seen:
            continue
        seen.add(cat)
        c = codes.get(cat, {})
        objs.append(dict(catnum=cat, name=row["OBJECT_NAME"].strip(), cospar=row.get("OBJECT_ID", ""),
                         rec=satrec(row), codes=[c[k] for k in ("P1", "P2") if k in c], in_lib=bool(c)))
    return Catalogue("cs", objs, site, omm_path)


GROUP_RE = re.compile(r"CENTISPACE-1 GROUP (\d+)")


def cs_group(obj, db_path, cospar_of):
    """The cs_db group label for a new object: the label of a cs_db satellite from the same launch
    (cospar_of: {norad: COSPAR id}), else CSnn for 'CENTISPACE-1 GROUP nn', else CS + the launch's
    COSPAR number ('CS2026-060')."""
    launch = obj["cospar"][:8]
    _, groups = cs_codes(db_path)
    for norad, g in sorted(groups.items()):
        if launch and cospar_of.get(norad, "")[:8] == launch:
            return g
    m = GROUP_RE.search(obj["name"])
    if m:
        return "CS%02d" % int(m.group(1))
    return "CS" + launch if launch else "CS"


def cs_apply(db_path, norad, group, pilot_prn, data_prn, now, shared=False):
    """Add a satellite's codes to cs_db.json: backup first (one a day), atomic write. Returns
    (applied, why).

    - pilot and data (a pair seen at one code phase): P1 and P2 of a satellite not in cs_db, in
      the order of another satellite on the same pair;
    - pilot alone (data_prn None, a single that passed the gate): its P1 row only, so it is
      tracked (every reader takes a P1-only satellite: a pilot without a pair);
    - a satellite with only its P1 gets a later code as its P2 (pilot_prn = the new code, or a
      pair one of whose codes is the P1 already there).
    A PRN already in cs_db under another satellite is refused, the first claim stands, unless
    `shared`: the caller has the code at this satellite's own Doppler (single_gate). Satellites
    of one plane do share codes (68353 and 68358: 823 and 1209), and the table gives a shared
    code to the higher one (gw_ephem_table.py one_per_prn)."""
    db = read_json(db_path)
    if not db or "satellites" not in db:
        return False, "cs_db unreadable"
    codes, groups = cs_codes(db_path)
    if any((c.get("P1"), c.get("P2")) == (data_prn, pilot_prn) for c in codes.values()):
        pilot_prn, data_prn = data_prn, pilot_prn
    new = [p for p in (pilot_prn, data_prn) if p is not None]
    have = codes.get(norad, {})
    if "P2" in have or (have and len(new) == 2 and have.get("P1") not in new):
        return False, "norad %d already in cs_db" % norad
    if have:  # P1 only: the other code becomes P2
        add = [p for p in new if p != have["P1"]]
        if not add:
            return False, "norad %d already has PRN %d" % (norad, have["P1"])
        rows = {"P2": add[0]}
        group = groups.get(norad, group)
    else:
        rows = {"P1": pilot_prn} if data_prn is None else {"P1": pilot_prn, "P2": data_prn}
    used = {p: n for n, c in codes.items() for p in c.values()}
    for prn in rows.values():
        if prn in used and not shared:
            return False, "PRN %d is %d's in cs_db" % (prn, used[prn])
    bak = "%s.bak_%s_discover" % (db_path, time.strftime("%Y%m%d", time.gmtime(now)))
    if not os.path.exists(bak):
        with open(db_path) as src, open(bak, "w") as dst:
            dst.write(src.read())
    for role, prn in rows.items():
        db["satellites"]["%s %d %s" % (group, norad, role)] = {"g2_phase": prn - 1, "norad": norad}
    write_json(db_path, db, indent=1)
    return True, "added %s; backup %s" % (
        " and ".join("%s %d %s (PRN %d)" % (group, norad, r, p) for r, p in rows.items()), bak)


def single_gate(cand, args):
    """(ok, why): may a CentiSpace code confirmed alone go into cs_db? At least --need detections
    (of the hit and the detecting re-checks) at SNR >= --single-min-snr, and the Doppler within
    --single-max-offset-hz of the object's SGP4 prediction (a code heard far off it belongs to a
    neighbour, as 484 at CS2 S1 +1840 Hz, which is CS2 S5's data code)."""
    snrs = [cand["snr_hit"]] + [r[2] for r in cand["results"] if r[1]]
    strong = sum(1 for s in snrs if s >= args.single_min_snr)
    if strong < args.need:
        return False, "%d of %d detections at SNR >= %.1f, need %d" % (strong, len(snrs), args.single_min_snr, args.need)
    if abs(cand["offset_hz"]) > args.single_max_offset_hz:
        return False, "%+.0f Hz from the prediction (> %.0f)" % (cand["offset_hz"], args.single_max_offset_hz)
    return True, ""


def mean_snr(cand):
    """A candidate's mean SNR over its hit and its detecting re-checks."""
    return float(np.mean([cand["snr_hit"]] + [r[2] for r in cand["results"] if r[1]]))


def cp_at_ref(det, code_len):
    """A detection's code phase at its ref_hop, mod code_len: the stage's own when it serves one,
    else cp0 carried forward at its Doppler (cp0 is referred to sample 0)."""
    cp = det.get("code_phase_at_ref_chips", -1.0)
    if cp is not None and cp >= 0:
        return cp % code_len
    t = det["ref_hop"] * FFT_LEN / FS
    return (det["code_phase_chips"] + t * CHIP_RATE * (1.0 + det["doppler_hz"] / det["_carrier"])) % code_len


# --------------------------------------------------------------------------- the stage


class StageClient:
    """kotekan's REST for one GnssChannelizedSearch stage."""

    def __init__(self, base, stage, timeout=2.0):
        self.base, self.stage, self.timeout = base.rstrip("/"), stage, timeout

    def _req(self, ep, body=None):
        url = "%s/%s/%s" % (self.base, self.stage, ep)
        data = None if body is None else json.dumps(body).encode()
        r = urllib.request.Request(url, data=data, method="GET" if body is None else "POST",
                                   headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=self.timeout) as f:
            txt = f.read().decode()
        return json.loads(txt) if txt.strip() else {}

    def get_pass(self):
        return self._req("get_pass")

    def get_detections(self):
        return self._req("get_detections")

    def set_prns(self, prns):
        self._req("set_prns", {"prns": prns})

    def set_hints(self, hints):
        self._req("set_doppler_hints", hints)


# --------------------------------------------------------------------------- one family


class Family:
    """One family's discovery: the target, its sweep, the candidates and their re-checks, and the
    slot map posted to the stage each pass."""

    def __init__(self, fam, stage, args, st, out):
        self.fam, self.cfg, self.stage, self.a, self.out = fam, FAMILIES[fam], stage, args, out
        self.st = st  # this family's part of the state (persisted)
        for k, v in dict(target=None, progress={}, last_swept={}, cands=[], events={}, found={}, pass_={}).items():
            st.setdefault(k, v)
        self.cat = None
        self.posted = None  # the plan last posted (see plan)
        self.live_map = []  # the stage's slot map at its last pass
        self.last_pass = 0
        self.stage_ok = True
        self.t_retry = 0.0
        self.next_id = 1 + max([c["id"] for c in st["cands"]] or [0])

    # ---------------- sky
    def look(self, t):
        el, dop = self.cat.sky.look(t)
        return {o["catnum"]: (el[i], dop[i]) for i, o in enumerate(self.cat.objs)}

    def wanted(self, o):
        """No code yet, or (CentiSpace, two codes a satellite) only its pilot from a single, or
        (GuoWang) a satellite the library has as silent."""
        want = 2 if self.fam == "cs" else 1
        return (len(o["codes"]) < want or o.get("silent", False)) and str(o["catnum"]) not in self.st["found"]

    def eligible(self, now, view):
        """Targets: wanted objects above el_min not swept within resweep_s, least
        recently swept first (never swept before any), the higher of two that tie."""
        out = []
        for o in self.cat.objs:
            el = view[o["catnum"]][0]
            if not self.wanted(o) or not el >= self.a.el_min:
                continue
            last = self.st["last_swept"].get(str(o["catnum"]), -1e18)
            if now - last < self.a.resweep_s:
                continue
            out.append((last, -el, o["catnum"]))
        return [c for _, _, c in sorted(out)]

    # ---------------- attribution
    def attribute(self, code, dop, view):
        """(kind, catnum) of a detection of `code` at Doppler `dop`, among the objects above the
        horizon whose predicted Doppler is within attr_hz: known when an owner of the code is among
        them (the nearest owner, one transmitting before a silent one, which is a candidate while
        wanted); else the nearest object, a candidate when it is wanted and other when it is not
        (coded, on another code); none when no object is near."""
        near = []
        for o in self.cat.objs:
            el, d = view[o["catnum"]]
            if el >= self.a.attr_el and abs(d - dop) <= self.a.attr_hz:
                near.append((abs(d - dop), o["catnum"], o))
        if not near:
            return "none", None
        near.sort(key=lambda x: x[:2])
        owners = [o for _, _, o in near if code in o["codes"] or code in [self.cat.data.get(c) for c in o["codes"]]]
        if owners:
            o = min(owners, key=lambda o: o.get("silent", False))
            if code not in o["codes"]:
                return "known", o["catnum"]
            return ("candidate" if self.wanted(o) else "known"), o["catnum"]
        o = near[0][2]
        return ("candidate" if self.wanted(o) else "other"), o["catnum"]

    # ---------------- candidates
    def shift(self, i, t, dop):
        """The along-track time shift dt nearest zero with pred(t + dt) = dop, within max_shift_s;
        None when the Doppler curve does not cross dop there (a constant offset only)."""
        dts = np.arange(-self.a.max_shift_s, self.a.max_shift_s + 0.5, 1.0)
        _, d = self.cat.sky.curve(i, t + dts)
        if not np.isfinite(d).all():
            return None
        cross = np.where(np.diff(np.sign(d - dop)) != 0)[0]
        if not len(cross):
            return None
        j = cross[np.argmin(np.abs(dts[cross]))]
        f = (dop - d[j]) / (d[j + 1] - d[j]) if d[j + 1] != d[j] else 0.0
        return float(dts[j] + f)

    def expected(self, cand, t):
        """A candidate's expected Dopplers at t from its hit's offset from prediction: as an
        along-track time shift (when one was found) and as a constant offset."""
        i = self.cat.by_cat.get(cand["catnum"])
        if i is None:
            return []
        ts = [t] if cand.get("dt_shift") is None else [t, t + cand["dt_shift"]]
        d = self.cat.sky.curve(i, ts)[1]
        out = [float(d[0]) + cand["offset_hz"]]
        if cand.get("dt_shift") is not None:
            out.append(float(d[1]))
        return [e for e in out if np.isfinite(e)]

    def new_candidate(self, now, t_det, catnum, code, det, view, gp, source):
        for c in self.st["cands"]:
            if c["catnum"] == catnum and c["code"] == code and c["status"] in ("open", "confirmed"):
                return None
        o = self.cat.obj(catnum)
        i = self.cat.by_cat[catnum]
        pred = float(view[catnum][1])
        dt = self.shift(i, t_det, det["doppler_hz"])
        ch = chance(gp, self.cfg["step"], self.a.margin_hz, self.cfg["tol"], self.a.rechecks, self.a.need,
                    n_models=1 if dt is None else 2)
        cand = dict(id=self.next_id, catnum=catnum, name=o["name"], code=code, t_hit=t_det,
                    dop_hit=round(det["doppler_hz"], 1), snr_hit=round(det["snr"], 2), pred_hit=round(pred, 1),
                    offset_hz=round(det["doppler_hz"] - pred, 1), dt_shift=None if dt is None else round(dt, 2),
                    alone=not any(c != catnum and el >= self.a.attr_el and abs(d - det["doppler_hz"]) <= self.cfg["tol"]
                                  for c, (el, d) in view.items()),
                    results=[], status="open", t_status=now, source=source, chance=ch)
        self.next_id += 1
        self.st["cands"].append(cand)
        ev = self.st["events"]
        ev.setdefault(str(catnum), t_det + self.a.recheck_s)
        self.out.record(now, self.fam, "candidate", o, code=code, prn=code, g2_phase=code - 1, snr=cand["snr_hit"],
                        doppler_hz=cand["dop_hit"], pred_hz=cand["pred_hit"], offset_hz=cand["offset_hz"],
                        dt_shift_s=cand["dt_shift"], el=round(float(view[catnum][0]), 1), source=source,
                        p_hit=ch["p_hit"], false_candidates_per_sweep=ch["per_sweep"], chance_p=ch["p_rule"])
        log("%s candidate %s (%d) code %d snr %.1f dop %+.0f (pred %+.0f, shift %s s)"
            % (self.fam, o["name"], catnum, code, det["snr"], det["doppler_hz"], pred, cand["dt_shift"]))
        return cand

    def active(self, catnum):
        """Candidates of an object still re-queued: open ones, and for CentiSpace confirmed ones
        not yet applied (the pair needs a joint pass)."""
        return [c for c in self.st["cands"] if c["catnum"] == catnum
                and (c["status"] == "open" or (self.fam == "cs" and c["status"] == "confirmed"))]

    def judge(self, now, cand):
        ok = sum(1 for r in cand["results"] if r[1])
        n = len(cand["results"])
        o = self.cat.obj(cand["catnum"]) or dict(catnum=cand["catnum"], name=cand["name"])
        if cand["status"] != "open":
            return
        if ok >= self.a.need:
            cand["status"], cand["t_status"] = "confirmed", now
        elif ok + (self.a.rechecks - n) < self.a.need:
            cand["status"], cand["t_status"] = "rejected", now
        else:
            return
        self.out.record(now, self.fam, cand["status"], o, code=cand["code"], prn=cand["code"], g2_phase=cand["code"] - 1,
                        rechecks="%d/%d" % (ok, n), snr=[cand["snr_hit"]] + [r[2] for r in cand["results"] if r[1]],
                        offset_hz=cand["offset_hz"], chance_p=cand["chance"]["p_rule"],
                        false_discoveries_per_sweep=cand["chance"]["per_sweep_rule"],
                        first_utc=iso(cand["t_hit"]), last_utc=iso(cand["results"][-1][0]))
        log("%s %s %s (%d) code %d: %d of %d re-checks, chance %.2g"
            % (self.fam, cand["status"].upper(), cand["name"], cand["catnum"], cand["code"], ok, n, cand["chance"]["p_rule"]))
        if cand["status"] == "confirmed":
            self.on_confirmed(now, cand, o)

    def on_confirmed(self, now, cand, o):
        if self.fam == "gw":
            good = self.repeated(cand) or (o.get("silent", False) and cand["code"] in o["codes"])
            if good:
                self.out.census(now, cand)
            cand["status"], cand["t_status"] = "reported" if good else "once", now
            self.st["found"][str(cand["catnum"])] = dict(codes=[cand["code"]], t=now, action="census" if good else "once",
                                                         keep_s=self.a.found_keep_s if good else self.a.repeat_s)
            if self.st["target"] == cand["catnum"]:
                self.end_sweep(now, "found")
            return
        self.try_pair(now, cand["catnum"])

    def repeated(self, cand):
        """A GuoWang object's code confirmed before, at least repeat_s earlier, both times near its
        prediction with no other object as near, and the strongest of the object's confirmed codes."""
        def near(c):
            return c.get("alone", False) and abs(c["offset_hz"]) <= self.cfg["tol"]

        def best(c):
            return max([c["snr_hit"]] + [r[2] for r in c["results"] if r[1]])

        conf = [c for c in self.st["cands"] if c["catnum"] == cand["catnum"] and c["status"] in ("confirmed", "once", "reported")]
        if max(conf, key=best)["code"] != cand["code"]:
            return False
        return near(cand) and any(c["code"] == cand["code"] and near(c) and cand["t_hit"] - c["t_hit"] >= self.a.repeat_s
                                  for c in conf)

    def try_pair(self, now, catnum):
        """CentiSpace: two confirmed codes of one object seen at one code phase -> cs_db."""
        conf = [c for c in self.st["cands"] if c["catnum"] == catnum and c["status"] == "confirmed"]
        if len(conf) < 2:
            return
        best = None
        for a_ in conf:
            for b in conf:
                if a_["id"] >= b["id"]:
                    continue
                joint = [(ra, rb) for ra in a_["results"] for rb in b["results"]
                         if ra[1] and rb[1] and ra[0] == rb[0] and ra[5] is not None and rb[5] is not None]
                if not any(abs(((ra[5] - rb[5]) + 1023) % 2046 - 1023) <= self.a.pair_chips for ra, rb in joint):
                    continue
                pair = sorted((a_, b), key=mean_snr, reverse=True)
                if best is None or mean_snr(a_) + mean_snr(b) > best[0]:
                    best = (mean_snr(a_) + mean_snr(b), pair)
        if best is None:
            return
        pilot, data = best[1]
        o = self.cat.obj(catnum) or dict(catnum=catnum, name=pilot["name"], cospar="")
        group = cs_group(o, self.a.cs_db, {x["catnum"]: x["cospar"] for x in self.cat.objs})
        if self.a.apply_cs:
            shared = all(single_gate(c, self.a)[0] for c in (pilot, data))
            ok, why = cs_apply(self.a.cs_db, catnum, group, pilot["code"], data["code"], now, shared)
        else:
            ok, why = False, "--no-apply-cs"
        for c in (pilot, data):
            c["status"], c["t_status"] = ("applied" if ok else "paired"), now
        self.st["found"][str(catnum)] = dict(codes=[pilot["code"], data["code"]], t=now,
                                             action="cs_db" if ok else "advertised")
        self.out.record(now, self.fam, "applied" if ok else "paired", o, pilot_prn=pilot["code"], data_prn=data["code"],
                        group=group, note=why, chance_p=max(pilot["chance"]["p_rule"], data["chance"]["p_rule"]))
        log("%s %s %s (%d): pilot PRN %d, data PRN %d -- %s" % (self.fam, "APPLIED" if ok else "PAIRED", o["name"], catnum,
                                                               pilot["code"], data["code"], why))
        if self.st["target"] == catnum:
            self.end_sweep(now, "found")

    def expire(self, now, view):
        """Candidates whose object stays below the horizon past max_wait_s, and CentiSpace codes
        confirmed alone, are closed and reported."""
        for c in self.st["cands"]:
            if c["status"] not in ("open", "confirmed"):
                continue
            el = view.get(c["catnum"], (np.nan,))[0]
            last = c["results"][-1][0] if c["results"] else c["t_hit"]
            if el >= self.a.attr_el or now - last < self.a.max_wait_s:
                continue
            o = self.cat.obj(c["catnum"]) or dict(catnum=c["catnum"], name=c["name"])
            if c["status"] == "open":
                c["status"], c["t_status"] = "expired", now
                self.out.record(now, self.fam, "expired", o, code=c["code"], prn=c["code"],
                                rechecks="%d/%d" % (sum(1 for r in c["results"] if r[1]), len(c["results"])))
            else:  # a CentiSpace code confirmed without a pair seen at one code phase
                n_conf = sum(1 for x in self.st["cands"] if x["catnum"] == c["catnum"] and x["status"] == "confirmed")
                kind = "single" if n_conf == 1 else "unpaired"
                c["status"], c["t_status"] = kind, now
                note = "confirmed, not applied: no pair at one code phase"
                if kind == "single" and self.a.apply_cs and self.a.apply_single:
                    ok, why = single_gate(c, self.a)
                    if ok:
                        group = cs_group(o, self.a.cs_db, {x["catnum"]: x["cospar"] for x in self.cat.objs}) \
                            if "cospar" in o else "CS"
                        ok, why = cs_apply(self.a.cs_db, c["catnum"], group, c["code"], None, now, shared=True)
                    if ok:
                        c["status"], kind, note = "applied", "applied_single", why
                    else:
                        note = "confirmed, not applied: " + why
                    log("%s %s %s (%d): PRN %d -- %s" % (self.fam, "APPLIED SINGLE" if ok else "SINGLE",
                                                         o["name"], c["catnum"], c["code"], note))
                self.out.record(now, self.fam, kind, o, code=c["code"], prn=c["code"], g2_phase=c["code"] - 1,
                                chance_p=c["chance"]["p_rule"], note=note)

    # ---------------- sweep
    def start_sweep(self, now, catnum, view):
        self.st["target"] = catnum
        p = self.st["progress"].get(str(catnum))
        if p is None or now - p["t_last"] > self.a.resume_s:
            p = dict(cursor=1, tried=0, best=None, t0=now, t_last=now, cands=0)
            self.st["progress"][str(catnum)] = p
        o = self.cat.obj(catnum)
        el, dop = view[catnum]
        self.out.record(now, self.fam, "target", o, el=round(float(el), 1), pred_hz=round(float(dop)),
                        margin_hz=self.a.margin_hz, resume_at=p["cursor"], tried=p["tried"],
                        elements=element_doubt(o, now))
        log("%s target %s (%d) el %.0f dop %+.0f, from code %d" % (self.fam, o["name"], catnum, el, dop, p["cursor"]))

    def end_sweep(self, now, why):
        catnum = self.st["target"]
        self.st["target"] = None
        p = self.st["progress"].get(str(catnum))
        if p is None:
            return
        self.st["last_swept"][str(catnum)] = now
        o = self.cat.obj(catnum) or dict(catnum=catnum, name=str(catnum))
        full = p["tried"] >= N_CODES
        kind = "sweep" if full else "sweep_partial"
        ch = chance(self.st["pass_"], self.cfg["step"], self.a.margin_hz, self.cfg["tol"], self.a.rechecks,
                    self.a.need) if self.st["pass_"].get("windows") else {}
        doubt = element_doubt(o, now)
        self.out.record(now, self.fam, kind, o, codes_tried=p["tried"], best=p["best"], candidates=p["cands"],
                        negative=full and p["cands"] == 0 and doubt is None, why=why, elements=doubt,
                        minutes=round((now - p["t0"]) / 60.0, 1), false_candidates_per_sweep=ch.get("per_sweep"))
        log("%s %s %s (%d): %d codes, best %s, %d candidates (%s)%s"
            % (self.fam, kind, o["name"], catnum, p["tried"], p["best"], p["cands"], why,
               ", elements %s: no negative" % doubt if doubt else ""))
        if full or why == "found":
            self.st["progress"].pop(str(catnum), None)

    # ---------------- one pass
    def plan(self, now, t_snap, view):
        """The next slot map: re-checks due, then the target's next sweep codes, then fillers."""
        hints, roles = {}, {}
        for key, due in list(self.st["events"].items()):
            catnum = int(key)
            act = self.active(catnum)
            if not act:
                del self.st["events"][key]
                continue
            if t_snap < due or not view.get(catnum, (np.nan,))[0] >= self.a.attr_el:
                continue
            for c in act:
                if len(hints) >= N_SLOTS // 4:
                    break
                exp = self.expected(c, t_snap)
                if not exp or c["code"] in hints:
                    continue
                mid = 0.5 * (min(exp) + max(exp))
                margin = max(self.a.recheck_margin_hz, 0.5 * (max(exp) - min(exp)) + self.cfg["tol"] + self.cfg["step"])
                hints[c["code"]] = (mid, margin)
                roles[c["code"]] = ("recheck", c["id"])
        tgt = self.st["target"]
        if tgt is not None:
            el, dop = view.get(tgt, (np.nan, np.nan))
            o = self.cat.obj(tgt)
            if o is None or not self.wanted(o) or not el >= self.a.el_min - self.a.el_hyst:
                self.end_sweep(now, "set" if o is not None and self.wanted(o) else "coded")
                tgt = None
        if tgt is None:
            el_ok = self.eligible(now, view)
            if el_ok:
                self.start_sweep(now, el_ok[0], view)
                tgt = el_ok[0]
        walk, code = [], None
        if tgt is not None:
            # the next codes from the cursor; one a re-check holds this pass counts as walked
            p = self.st["progress"][str(tgt)]
            dop = float(view[tgt][1])
            code = p["cursor"]
            while len(hints) < N_SLOTS and p["tried"] + len(walk) < N_CODES:
                if code not in hints:
                    hints[code] = (dop, self.a.margin_hz)
                    roles[code] = ("sweep", tgt)
                walk.append(code)
                code = code % N_CODES + 1
        # fillers: the slots' current codes where free, else any unused code; unhinted
        cur = self.posted["map"] if self.posted else self.live_map
        keep = [c for c in cur if c in hints]
        new = [c for c in hints if c not in keep]
        m = [c if c in hints else None for c in cur][:N_SLOTS]
        m += [None] * (N_SLOTS - len(m))
        for i in range(N_SLOTS):
            if m[i] is None and new:
                m[i] = new.pop(0)
        used = set(c for c in m if c is not None)
        spare = [c for c in cur if c not in used] + [c for c in range(N_CODES, 0, -1) if c not in used]
        for i in range(N_SLOTS):
            if m[i] is None:
                while spare[0] in used:
                    spare.pop(0)
                m[i] = spare.pop(0)
                used.add(m[i])
        return dict(map=m, hints=hints, roles=roles, t=now, t_snap=t_snap, tries=0, target=tgt, walk=walk,
                    cursor_next=code)

    def post(self, plan, force=False):
        if force or not self.posted or plan["map"] != self.posted["map"]:
            self.stage.set_prns(plan["map"])
        self.stage.set_hints([{"prn": c, "doppler_hz": round(d, 1), "margin_hz": m} for c, (d, m) in plan["hints"].items()])
        self.posted = plan

    def process(self, now, gp, dets):
        """Results of the pass that ran the posted map."""
        plan = self.posted
        slots = {s["prn"]: s for s in gp["slots"]}
        t_det = (self.a.frame0 + gp["ref_hop"] * FFT_LEN / FS
                 + 0.5 * gp["windows"] * self.cfg["window_s"]) if self.a.frame0 else gp["unix_done"] - gp["ms"] / 1e3
        view = self.look(t_det)
        by_prn = {}
        for d in dets if isinstance(dets, list) else []:
            if d.get("ref_hop") == gp["ref_hop"]:
                d["_carrier"] = self.cfg["carrier"]
                by_prn[d["prn"]] = d
        swept = [c for c, r in plan["roles"].items() if r[0] == "sweep"]
        tgt = plan["target"]
        if plan["walk"] and tgt is not None and str(tgt) in self.st["progress"]:
            p = self.st["progress"][str(tgt)]
            for c in swept:
                s = slots.get(c, {})
                if s.get("snr", 0) and (p["best"] is None or s["snr"] > p["best"][0]):
                    p["best"] = [round(s["snr"], 2), c, round(s["doppler_hz"])]
            p["tried"] += len(plan["walk"])
            p["cursor"] = plan["cursor_next"]
            p["t_last"] = now
        # sweep detections
        for c in swept:
            d = by_prn.get(c)
            if d is None:
                continue
            kind, who = self.attribute(c, d["doppler_hz"], view)
            o = self.cat.obj(who) if who is not None else None
            if kind == "candidate":
                if self.new_candidate(now, t_det, who, c, d, view, gp, "sweep of %s" % self.cat.obj(tgt)["name"]) is not None:
                    if str(tgt) in self.st["progress"]:
                        self.st["progress"][str(tgt)]["cands"] += 1
            else:
                self.out.record(now, self.fam, "hit_" + kind, o or dict(catnum=None, name=None), code=c, prn=c,
                                snr=round(d["snr"], 2), doppler_hz=round(d["doppler_hz"]),
                                target=self.cat.obj(tgt)["name"] if tgt is not None else None)
        # re-checks
        checked = set()
        for c, (kind, cid) in plan["roles"].items():
            if kind != "recheck":
                continue
            cand = next((x for x in self.st["cands"] if x["id"] == cid), None)
            if cand is None:
                continue
            exps = self.expected(cand, t_det)
            d = by_prn.get(c)
            exp = min(exps, key=lambda e: abs(e - d["doppler_hz"])) if (exps and d) else (exps[0] if exps else None)
            ok = d is not None and exp is not None and abs(d["doppler_hz"] - exp) <= self.cfg["tol"]
            counts = t_det - cand["t_hit"] >= self.a.min_gap_s
            snr = round(d["snr"], 2) if d else round(slots.get(c, {}).get("snr", 0.0), 2)
            if counts and (not cand["results"] or t_det - cand["results"][-1][0] >= self.a.min_gap_s):
                cp = cp_at_ref(d, d.get("long_code_chips") or self.cfg["code_len"]) if d else None
                cand["results"].append([t_det, bool(ok), snr, round(d["doppler_hz"]) if d else None,
                                        None if exp is None else round(exp), cp])
                if ok and cp is not None:  # the phase and the hop it holds at: a code's timing
                    self.out.record(t_det, self.fam, "recheck",
                                    self.cat.obj(cand["catnum"]) or dict(catnum=cand["catnum"], name=cand["name"]),
                                    code=c, snr=snr, doppler_hz=round(d["doppler_hz"], 2), code_phase_chips=round(cp, 3),
                                    ref_hop=d.get("ref_hop"), frame0=self.a.frame0)
                self.judge(now, cand)
            checked.add(cand["catnum"])
        for catnum in checked:
            self.st["events"][str(catnum)] = t_det + self.a.recheck_s
            if self.fam == "cs":
                self.try_pair(now, catnum)
        self.st["pass_"] = {k: gp[k] for k in ("pass", "ms", "windows", "threshold", "ceiling", "cells_per_bin",
                                                "alignments", "unix_done")}
        self.st["pass_"]["best"] = max(((round(s["snr"], 2), s["prn"]) for s in gp["slots"]), default=None)
        if tgt is not None and str(tgt) in self.st["progress"] and self.st["progress"][str(tgt)]["tried"] >= N_CODES:
            self.end_sweep(now, "done")

    def step(self, now):
        """Poll the stage; on a new pass, take its results and post the next map."""
        if now < self.t_retry:
            return
        try:
            gp = self.stage.get_pass()
        except urllib.error.HTTPError as e:
            if self.stage_ok:
                log("%s: %s/get_pass answers HTTP %d%s; retrying every 30 s" % (
                    self.fam, self.cfg["stage"], e.code,
                    " (no such stage in kotekan's config, or a kotekan without get_pass)" if e.code == 404 else ""))
            self.stage_ok, self.t_retry = False, now + 30.0
            return
        except (urllib.error.URLError, OSError, ValueError) as e:
            if self.stage_ok:
                log("%s: kotekan not answering (%s); retrying every 10 s" % (self.fam, e))
            self.stage_ok, self.t_retry = False, now + 10.0
            return
        if not self.stage_ok:
            log("%s: %s answers again" % (self.fam, self.cfg["stage"]))
        self.stage_ok = True
        n = int(gp.get("pass", 0))
        if n < self.last_pass:  # kotekan restarted: its map is the config's again
            self.posted = None
        if n == self.last_pass and self.posted is not None:
            return
        self.last_pass = n
        if gp.get("slots"):
            self.live_map = [s["prn"] for s in gp["slots"]]
        if self.posted is not None and n > 0:
            prns = [s["prn"] for s in gp.get("slots", [])]
            hinted = {s["prn"] for s in gp.get("slots", []) if s.get("hinted")}
            if prns == self.posted["map"] and all(c in hinted for c in self.posted["hints"]):
                try:
                    dets = self.stage.get_detections()
                except (urllib.error.URLError, OSError, ValueError) as e:
                    log("%s: get_detections failed (%s); this pass is searched again" % (self.fam, e))
                    self.posted["tries"] += 1
                    return
                self.process(now, gp, dets)
            elif self.posted["tries"] < 3:
                # the swap or the hints missed this pass's snapshot: the next pass takes them
                self.posted["tries"] += 1
                self.post(self.posted, force=True)
                return
        t_snap = (gp["unix_done"] - gp["ms"] / 1e3 + self.a.pass_interval_s) if n > 0 else now + 2.0
        view = self.look(t_snap)
        self.expire(now, view)
        plan = self.plan(now, t_snap, view)
        try:
            self.post(plan)
        except (urllib.error.URLError, OSError, ValueError) as e:
            log("%s: post failed (%s)" % (self.fam, e))
            self.posted = None


# --------------------------------------------------------------------------- outputs


# The records the viewer lists for a week (state.json "recent").
RECENT_KINDS = ("noticed", "confirmed", "applied", "applied_single", "paired", "single", "unpaired")


class Out:
    """discoveries.jsonl and the census inbox; `recent` keeps the RECENT_KINDS records for
    state.json."""

    def __init__(self, out_dir, census_inbox, recent):
        self.dir, self.inbox, self.recent = out_dir, census_inbox, recent
        os.makedirs(out_dir, exist_ok=True)

    def record(self, now, fam, kind, o, **kw):
        line = dict(t=iso(now), family=fam, kind=kind, catnum=o.get("catnum"), name=o.get("name"))
        line.update({k: v for k, v in kw.items() if v is not None})
        with open(os.path.join(self.dir, "discoveries.jsonl"), "a") as fh:
            fh.write(json.dumps(line) + "\n")
        if kind in RECENT_KINDS:
            self.recent.append(dict(line, unix=now))

    def census(self, now, cand):
        """A confirmed GuoWang code, for the census (gw_census.py site_discover_evidence)."""
        if not self.inbox:
            return
        os.makedirs(self.inbox, exist_ok=True)
        ok = [r for r in cand["results"] if r[1]]
        line = dict(schema=SCHEMA_CENSUS, made_utc=iso(now), catnum=cand["catnum"], name=cand["name"],
                    g2_phase=cand["code"] - 1, prn=cand["code"], first_utc=iso(cand["t_hit"]),
                    last_utc=iso(ok[-1][0] if ok else cand["t_hit"]),
                    snr=[cand["snr_hit"]] + [r[2] for r in ok], offset_hz=cand["offset_hz"],
                    rechecks="%d/%d" % (len(ok), len(cand["results"])), chance_p=cand["chance"]["p_rule"])
        path = os.path.join(self.inbox, "site_discover_%s.jsonl" % time.strftime("%Y%m%d", time.gmtime(now)))
        with open(path, "a") as fh:
            fh.write(json.dumps(line) + "\n")


# --------------------------------------------------------------------------- the daemon


class Daemon:
    def __init__(self, a, stages=None, clock=time.time):
        self.a, self.clock = a, clock
        self.state_path = os.path.join(a.out_dir, "state.json")
        os.makedirs(a.out_dir, exist_ok=True)
        st = read_json(self.state_path, {}) or {}
        for k, v in dict(v=1, seen={}, fam={}, recent=[]).items():
            st.setdefault(k, v)
        self.st = st
        self.out = Out(a.out_dir, a.census_inbox, st["recent"])
        self.fams = {}
        for f in a.families:
            stage = (stages or {}).get(f) or StageClient(a.rest, FAMILIES[f]["stage"])
            self.fams[f] = Family(f, stage, a, st["fam"].setdefault(f, {}), self.out)
        self.t_reload = -1e18
        self.t_save = 0.0
        self.sources = {}

    def reload(self, now):
        """The newest catalogue and the code library, and objects seen for the first time."""
        for f, fam in self.fams.items():
            try:
                if f == "gw":
                    omm = newest(os.path.join(self.a.gw_cache, "gp_hulianwang_*.csv"))
                    key = (omm, os.path.getmtime(self.a.gw_db) if os.path.exists(self.a.gw_db) else 0)
                    if omm and self.sources.get(f) != key:
                        fam.cat = load_gw(omm, self.a.gw_db, self.a.site)
                        fam.cat.data = self.a.gw_data
                        self.sources[f] = key
                else:
                    omm = newest(os.path.join(self.a.cs_cache, "gp_centispace_*.csv"))
                    key = (omm, os.path.getmtime(self.a.cs_db) if os.path.exists(self.a.cs_db) else 0)
                    if omm and self.sources.get(f) != key:
                        fam.cat = load_cs(omm, self.a.cs_db, self.a.site)
                        self.sources[f] = key
            except (OSError, ValueError, KeyError) as e:
                log("%s: catalogue or library unreadable (%s); keeping the last" % (f, e))
            if fam.cat is None:
                continue
            seen = self.st["seen"].setdefault(f, {})
            boot = not seen
            for o in fam.cat.objs:
                if str(o["catnum"]) not in seen:
                    seen[str(o["catnum"])] = now
                    if not boot:
                        self.out.record(now, f, "noticed", o, cospar=o["cospar"], coded=bool(o["codes"]),
                                        elements=os.path.basename(fam.cat.omm_path))
                        log("%s: new catalogue object %s (%d, %s)" % (f, o["name"], o["catnum"], o["cospar"]))

    def save(self, now):
        snap = dict(t=iso(now), unix=now, families={})
        for f, fam in self.fams.items():
            s = fam.st
            tgt = s.get("target")
            o = fam.cat.obj(tgt) if (fam.cat and tgt is not None) else None
            p = s["progress"].get(str(tgt), {}) if tgt is not None else {}
            n_unc = sum(1 for x in fam.cat.objs if fam.wanted(x)) if fam.cat else None
            snap["families"][f] = dict(
                label=FAMILIES[f]["label"], stage_ok=fam.stage_ok, uncoded=n_unc,
                target=None if o is None else dict(catnum=tgt, name=o["name"], tried=p.get("tried"),
                                                   best=p.get("best"), since=iso(p.get("t0", now))),
                open=[dict(name=c["name"], catnum=c["catnum"], code=c["code"], status=c["status"],
                           rechecks="%d/%d" % (sum(1 for r in c["results"] if r[1]), len(c["results"])))
                      for c in s["cands"] if c["status"] in ("open", "confirmed")],
                last_pass=s.get("pass_"))
        self.st["recent"][:] = [r for r in self.st["recent"] if now - r["unix"] < 7 * 86400]
        snap["recent"] = self.st["recent"]
        self.st["public"] = snap
        # closed candidates are kept 8 days, those confirmed once 60; a found object is a target again after found_keep_s
        # unless its library has its code by then
        for fam in self.fams.values():
            fam.st["found"] = {k: v for k, v in fam.st["found"].items()
                               if now - v["t"] < v.get("keep_s", self.a.found_keep_s)}
            fam.st["cands"] = [c for c in fam.st["cands"] if c["status"] in ("open", "confirmed")
                               or now - c["t_status"] < (60 if c["status"] == "once" else 8) * 86400]
        write_json(self.state_path, self.st)

    def step(self):
        now = self.clock()
        if now - self.t_reload >= self.a.reload_s:
            self.reload(now)
            self.t_reload = now
        for fam in self.fams.values():
            if fam.cat is not None:
                fam.step(now)
        if now - self.t_save >= self.a.save_s:
            self.save(now)
            self.t_save = now

    def run(self):
        log("families %s, el >= %.0f deg, +-%.0f Hz, %d re-checks %.0f s apart (need %d), out %s"
            % (",".join(self.fams), self.a.el_min, self.a.margin_hz, self.a.rechecks, self.a.recheck_s, self.a.need,
               self.a.out_dir))
        while True:
            self.step()
            time.sleep(self.a.poll_s)


def plan_report(a):
    """--plan: the targets and the objects above the horizon now; no request to kotekan."""
    now = time.time()
    for f in a.families:
        if f == "gw":
            cat = load_gw(newest(os.path.join(a.gw_cache, "gp_hulianwang_*.csv")), a.gw_db, a.site)
        else:
            cat = load_cs(newest(os.path.join(a.cs_cache, "gp_centispace_*.csv")), a.cs_db, a.site)
        el, dop = cat.sky.look(now)
        unc = [i for i, o in enumerate(cat.objs) if not o["codes"]]
        print("%s: %d objects in %s, %d uncoded" % (f, len(cat.objs), os.path.basename(cat.omm_path), len(unc)))
        for i in sorted(range(len(cat.objs)), key=lambda i: -np.nan_to_num(el[i], nan=-99)):
            if not el[i] >= a.attr_el:
                continue
            o = cat.objs[i]
            mark = "TARGET" if (not o["codes"] and el[i] >= a.el_min) else ("uncoded" if not o["codes"] else "")
            print("  %-34s %6d  el %5.1f  dop %+8.0f  codes %-12s %s"
                  % (o["name"], o["catnum"], el[i], dop[i], ",".join(map(str, o["codes"])) or "-", mark))


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--site", required=True, help="lat,lon,alt (deg, deg, m): GNSS_SITE")
    ap.add_argument("--families", default="gw,cs")
    ap.add_argument("--rest", default="http://localhost:12048", help="kotekan's REST server")
    ap.add_argument("--gw-cache", default=os.path.expanduser("~/.cache/guowang"))
    ap.add_argument("--cs-cache", default=os.path.expanduser("~/.cache/centispace"))
    ap.add_argument("--gw-db", required=False, default="", help="the GuoWang library (guowang_1202_db.json)")
    ap.add_argument("--cs-db", required=False, default="", help="the CentiSpace database (cs_db.json)")
    ap.add_argument("--out-dir", default="discover", help="discoveries.jsonl and state.json")
    ap.add_argument("--census-inbox", default="/home/kvand/gnss/builds/gwcensus/inbox/site_discover")
    ap.add_argument("--kotekan-config", default="", help="kotekan's config, for gps_time/frame0_nano and csk_g2")
    ap.add_argument("--el-min", type=float, default=25.0, help="a target's least elevation, deg")
    ap.add_argument("--el-hyst", type=float, default=3.0, help="a sweep stops below el-min less this")
    ap.add_argument("--attr-el", type=float, default=5.0, help="attribution and re-check horizon, deg")
    ap.add_argument("--margin-hz", type=float, default=2000.0, help="a sweep's hint margin")
    ap.add_argument("--attr-hz", type=float, default=2500.0, help="attribution tolerance")
    ap.add_argument("--recheck-margin-hz", type=float, default=1000.0)
    ap.add_argument("--rechecks", type=int, default=3)
    ap.add_argument("--need", type=int, default=2)
    ap.add_argument("--recheck-s", type=float, default=60.0)
    ap.add_argument("--min-gap-s", type=float, default=30.0, help="least time between counted checks")
    ap.add_argument("--max-wait-s", type=float, default=900.0, help="a candidate below the horizon this long expires")
    ap.add_argument("--max-shift-s", type=float, default=120.0, help="along-track shift searched for a hit")
    ap.add_argument("--pair-chips", type=float, default=2.0, help="CentiSpace pilot/data code-phase agreement")
    ap.add_argument("--resweep-s", type=float, default=300.0)
    ap.add_argument("--resume-s", type=float, default=3600.0, help="a partial sweep resumes within this")
    ap.add_argument("--pass-interval-s", type=float, default=2.0)
    ap.add_argument("--no-apply-cs", dest="apply_cs", action="store_false", help="report CentiSpace pairs only")
    ap.add_argument("--no-apply-single", dest="apply_single", action="store_false",
                    help="with --apply-cs, still report CentiSpace codes confirmed alone (else gated in: single_gate)")
    ap.add_argument("--single-min-snr", type=float, default=6.0,
                    help="--need of a single's detections at least this SNR to be applied")
    ap.add_argument("--single-max-offset-hz", type=float, default=1000.0,
                    help="a single's Doppler within this of its object's prediction to be applied")
    ap.add_argument("--found-keep-s", type=float, default=12 * 3600.0,
                    help="a found object its library did not take is a target again after this long")
    ap.add_argument("--repeat-s", type=float, default=12 * 3600.0,
                    help="least time between the two confirmations that send a GuoWang code to the census")
    ap.add_argument("--reload-s", type=float, default=60.0)
    ap.add_argument("--save-s", type=float, default=10.0)
    ap.add_argument("--poll-s", type=float, default=0.25)
    ap.add_argument("--plan", action="store_true", help="print targets and exit")
    a = ap.parse_args(argv)
    a.site = tuple(float(x) for x in a.site.split(","))
    if len(a.site) != 3:
        ap.error("--site lat,lon,alt")
    a.families = [f for f in a.families.split(",") if f]
    for f in a.families:
        if f not in FAMILIES:
            ap.error("unknown family %s" % f)
    a.frame0, a.gw_data = None, {}
    if a.kotekan_config:
        text = open(a.kotekan_config).read()
        m = re.search(r"^\s+frame0_nano:\s*(\d+)", text, re.M)
        a.frame0 = int(m.group(1)) / 1e9 if m else None
        m = re.search(r"^\s+csk_g2:\s*(\[\[.*?\]\])", text, re.M | re.S)  # [[ranging PRN, data G2'], ...]
        a.gw_data = {r: g2 + 1 for r, g2 in json.loads(m.group(1))} if m else {}
    return a


def main():
    a = parse_args()
    if a.plan:
        plan_report(a)
        return 0
    Daemon(a).run()


if __name__ == "__main__":
    sys.exit(main())
