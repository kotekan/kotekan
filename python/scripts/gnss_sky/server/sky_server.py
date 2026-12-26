#!/usr/bin/env python3
"""GNSS sky viewer server: the web app, the satellites' orbital elements, and a receiver's live
state.

Orbits are propagated in the browser (SGP4 on TLEs), so the server sends the elements once and
the receiver's state each second:

  /api/config    the site, and the receiver's signal chains
  /api/elements  TLEs for GPS, Galileo, BeiDou and GLONASS (Celestrak, PRNs mapped by
                 gps_beamtrack) and GuoWang (OMM elements); the SBAS GEOs come as fixed az/el
                 in the live state, from the broker's sky
  /api/gw_passes per GuoWang satellite, its newest pass the site census judged: heard or silent
  /api/stream    server-sent events: the live state, once a second
  /api/state     the live state, once
  /api/arcs      per satellite, the spans the receiver held lock over the last hours
  /api/sat?key=  one satellite: per-signal history and its ephemeris sources (&cat= the NORAD
                 number, for a GuoWang satellite's own broadcast ephemerides)
  /api/bits?key= one satellite: the newest nav symbol decisions of each decoded signal
  /api/position  the PVT self-survey: offsets from the site per signal, constellation and
                 array, each satellite's residual, and the joint state's per-satellite bias

The receiver side reads a kotekan GNSS broker's publisher (get_chains, <chain>/get_status,
get_sky), nav_decode's decode-health and decoded-ephemeris files, the GuoWang table, and the
cached broadcast ephemeris; and, as chains of their own, the QZSS L6 CSK stage (--l6-url) and the
semi-codeless GPS L2 P(Y) stage (--pw-url). Without --broker the viewer shows orbits alone.
"""

import argparse
import collections
import glob
import json
import math
import os
import re
import statistics
import sys
import threading
import time
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(os.path.dirname(HERE), "web")

CELESTRAK = "https://celestrak.org/NORAD/elements/gp.php?GROUP=%s&FORMAT=tle"
TLE_GROUPS = (("G", "gps-ops"), ("E", "galileo"), ("C", "beidou"), ("R", "glo-ops"))
# QZSS by catalogue number (Celestrak's gnss group lacks QZS-7, launched 2026-08-10): PRN per the
# Cabinet Office's assignments. QZS-1 (37158) is retired; QZS-5 is not launched.
QZSS_PRN_BY_NORAD = {
    42738: 194,
    42965: 195,
    49336: 196,
    42917: 199,
    62876: 200,
    100270: 201,
}
# The L6 CSK stage's symbol: 4 ms, its SNR the winning shift over the others' mean (as GW_1202).
L6_SYMBOL_S = 4e-3
ELEMENTS_RELOAD_S = 6 * 3600.0
# GuoWang on station: within SHELL_TOL_KM (mean altitude) of a shell the library's transmitting
# satellites occupy, at an inclination within SHELL_INC_DEG of it. On 11-25 the shells were
# 1149 km at 50 deg and 1168 km at 86.5 deg, each within 1 km; a new train raising its orbit sat
# 100 km below.
SHELL_TOL_KM = 10.0
SHELL_INC_DEG = 3.0
MU_EARTH_KM3_S2 = 398600.4418
R_EQ_KM = 6378.137
POLL_S = 1.0
SKY_EVERY_S = 10.0
FILES_EVERY_S = 5.0
# A BRDC record counts as a fine orbit within this of its toe: the broker's clock-grade window
# for dead reckoning (gnss_ephemeris.predict_all's default).
EPH_FINE_S = 4 * 3600.0
CHAINS_EVERY_S = 60.0
# Data components (--data-source): the symbol stages keep their SNRs as running averages, and
# their replies carry the kept symbols (0.2-0.7 MB each), so they are read at the history step.
DATA_EVERY_S = 5.0
# Lock history: one sample per signal every HIST_STEP_S, kept HIST_KEEP_S.
HIST_STEP_S = 5.0
HIST_KEEP_S = 4 * 3600.0
# GuoWang relays (CskRelays): how long a relayed satellite stays listed under its sender, and how
# much of the log is read back at start (about 10 min of CSK messages)
RELAY_KEEP_S = 600.0
RELAY_BACKFILL_BYTES = 4_000_000
SAVE_EVERY_S = 60.0
# Decoded-message events sent with the live state, s.
PROGRESS_S = 90.0
# Lock spans closer than this are drawn as one arc.
ARC_GAP_S = 60.0
# GPS time = unix + this - leap seconds; BRDC toe_gpst counts from the GPS epoch.
GPS_EPOCH_UNIX = 315964800.0
LEAP_S = 18.0


def log(msg):
    print("[gnss-sky %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def get_json(url, timeout=3.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def cs_codes(path):
    """{prn: (catnum, "P1" or "P2")} from the CentiSpace db (cs_db.json): prn = G2 shift + 1.
    P1 is each satellite's pilot, P2 its 2 ksps data code, at one code phase."""
    db = read_json(path) if path else None
    out = {}
    for name, s in (db or {}).get("satellites", {}).items():
        if s.get("g2_phase") is not None and s.get("norad"):
            out[int(s["g2_phase"]) + 1] = (int(s["norad"]), name.split()[-1])
    return out


def tle_by_catnr(catnr, cache_dir):
    """One satellite's TLE from Celestrak by catalogue number, cached for a day."""
    path = os.path.join(cache_dir, "tle_%d.txt" % catnr)
    try:
        if time.time() - os.path.getmtime(path) < 86400.0:
            with open(path) as f:
                return f.read().splitlines()
    except OSError:
        pass
    url = "https://celestrak.org/NORAD/elements/gp.php?CATNR=%d&FORMAT=tle" % catnr
    with urllib.request.urlopen(url, timeout=10.0) as r:
        lines = [x.rstrip() for x in r.read().decode().splitlines() if x.strip()]
    if len(lines) < 3 or not lines[1].startswith("1 "):
        raise ValueError("no TLE for %d" % catnr)
    os.makedirs(cache_dir, exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines[:3]) + "\n")
    return lines[:3]


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


# The level a cell must clear to hold signal: above CHORD's C/N0 estimator floor (-35 to -39 dB
# against the 25-35 deg median) and below the weakest real level (about -23 dB); it must hold
# for HORIZON_HOLD cells (1.5 deg).
HORIZON_FLOOR_DB = -25.0
HORIZON_HOLD = 3
# A set mask this far below the level's edge is lock held into the noise.
HORIZON_SLACK_DEG = 2.0


def level_edge(el_deg, db):
    """The lowest elevation (a cell's lower edge) from which the level holds above
    HORIZON_FLOOR_DB for HORIZON_HOLD cells, or None."""
    for j in range(len(el_deg) - HORIZON_HOLD + 1):
        cells = db[j : j + HORIZON_HOLD]
        if all(v is not None and v > HORIZON_FLOOR_DB for v in cells):
            return el_deg[j] - 0.5 * (el_deg[1] - el_deg[0])
    return None


def horizon(path, own):
    """The measured horizon (horizon_profile.py's file): per source, the elevation where
    setting satellites lose lock per 10-deg azimuth bin and the received level against
    elevation (dB against the source's 25-35 deg median). `own` names this receiver's source;
    None when there is no file.

    Where the set mask lies more than HORIZON_SLACK_DEG below the level's edge, or is null,
    the level's edge is the mask: there prompt lock outlived the signal (CHORD's north, behind
    its dishes, where lock held to 1-3 deg with the level on its floor up to 6-9 deg)."""
    doc = read_json(path) if path else None
    if not doc:
        return None
    sources = {}
    for k, v in doc["sources"].items():
        mask = list(v["mask_el_deg"])
        for i, db in enumerate(v["rel_db"]):
            e = level_edge(doc["el_deg"], db)
            if e is not None and (mask[i] is None or mask[i] < e - HORIZON_SLACK_DEG):
                mask[i] = e
        sources[k] = {"mask_el_deg": mask, "rel_db": v["rel_db"]}
    return {
        "az_deg": doc["az_deg"],
        "el_deg": doc["el_deg"],
        "own": own if own in doc["sources"] else None,
        "sources": sources,
    }


def gw_records(doc):
    """A GuoWang table's pass records. A corrected table (schema chord-gnss-gw-ephem/1) keeps
    them under "records_corr", its "records" holding one sentinel entry for older readers.
    """
    doc = doc or {}
    return doc["records_corr"] if "records_corr" in doc else doc.get("records", [])


def census_passes(doc):
    """Each GuoWang satellite's newest pass the site census judged (census.json, gw_census.py):
    {catnum: {"t": ISO UTC, "heard": bool}}. last.A is a confirmed track, an event text that
    carries the pass start as MM-DDTHH:MMZ (the year is the census's own, or the one before if
    that lies ahead of it); last.C is the end of a covered pass with no acquisition, in ISO.
    """
    gen = (doc or {}).get("generated_utc") or ""
    out = {}
    for s in (doc or {}).get("satellites", {}).values():
        last = s.get("last") or {}
        m = re.search(r"(\d\d)-(\d\d)T(\d\d):(\d\d)", last.get("A") or "")
        heard = None
        if m and len(gen) >= 4:
            heard = "%s-%s-%sT%s:%s:00Z" % ((gen[:4],) + m.groups())
            if heard > gen:
                heard = "%d%s" % (int(gen[:4]) - 1, heard[4:])
        silent = last.get("C")
        if s.get("cat") is None or not (heard or silent):
            continue
        if silent and (heard is None or silent > heard):
            out[int(s["cat"])] = {"t": silent, "heard": False}
        else:
            out[int(s["cat"])] = {"t": heard, "heard": True}
    return out


def read_site(path):
    """lat, lon, alt from the broker yaml's site block."""
    with open(path) as f:
        s = f.read()
    return [
        float(re.search(r"\n    %s: ([-0-9.eE+]+)" % k, s).group(1))
        for k in ("lat", "lon", "alt")
    ]


# The head of an observables log row, and the fields the lock history takes from it.
OBS_HEAD = re.compile(
    rb'\{"t": ?([0-9.]+), ?"t_gps": ?[-0-9.e]+, ?"sys": ?"(\w)", ?"prn": ?(\d+), ?"band": ?"(\w+)"'
)
OBS_FIELD = {
    k: re.compile(rb'"%s": ?(null|true|false|[-0-9.e]+)' % k.encode())
    for k in ("fleet_present", "cn0_prompt_dbhz", "cn0_kcoh_dbhz", "noise_probe")
}


def obs_value(line, k):
    m = OBS_FIELD[k].search(line)
    if not m or m.group(1) == b"null":
        return None
    v = m.group(1)
    return v == b"true" if v in (b"true", b"false") else float(v)


def seek_time(f, t):
    """Put a log file whose rows run in time at the first row near t (bisection on bytes)."""
    f.seek(0, 2)
    lo, hi = 0, f.tell()
    while hi - lo > 1 << 20:
        mid = (lo + hi) // 2
        f.seek(mid)
        f.readline()
        m = OBS_HEAD.match(f.readline())
        if not m or float(m.group(1)) >= t:
            hi = mid
        else:
            lo = mid
    f.seek(lo)
    if lo:
        f.readline()


def rnd(x, n=1):
    return None if x is None else round(float(x), n)


class Elements:
    """The satellites' elements, reloaded every ELEMENTS_RELOAD_S."""

    def __init__(
        self,
        gw_table,
        gw_db=None,
        cs_tle=None,
        cs_db=None,
        odd=None,
        cache_dir=None,
        gw_census=None,
    ):
        self.gw_table = gw_table
        self.gw_db = gw_db
        self.cs_tle = cs_tle
        self.cs_db = cs_db
        self.odd = odd
        self.cache_dir = cache_dir
        self.gw_census = gw_census
        self.census = (None, {})
        self.doc = None
        self.t = 0.0
        self.lock = threading.Lock()

    def get(self):
        with self.lock:
            if self.doc is None or time.time() - self.t > ELEMENTS_RELOAD_S:
                self.doc = self.load()
                self.t = time.time()
            return self.doc

    def gw_passes(self):
        """census_passes of --gw-census, read again when the file changes. The census judges
        each pass after it ends, so this moves on every pass, not with the elements."""
        try:
            mt = os.path.getmtime(self.gw_census)
        except (OSError, TypeError):
            return {}
        if self.census[0] != mt:
            doc = read_json(self.gw_census)
            if doc is not None:
                self.census = (mt, census_passes(doc))
        return self.census[1]

    def load(self):
        from gps_beamtrack import load_gps_satellites
        from sgp4.exporter import export_tle

        sats = []
        for sysc, group in TLE_GROUPS:
            try:
                by_prn = load_gps_satellites(CELESTRAK % group, max_age_s=86400.0)
            except Exception as e:
                log("%s elements unavailable (%s)" % (group, e))
                continue
            for prn, s in sorted(by_prn.items()):
                sats.append(
                    {
                        "key": "%s%02d" % (sysc, prn),
                        "sys": sysc,
                        "prn": prn,
                        "name": s.name,
                        "tle": list(export_tle(s.model)),
                    }
                )
        sats += self.load_qzss()
        sats += self.load_gw()
        sats += self.load_cs()
        self.mark_odd(sats)
        log("elements: %d satellites" % len(sats))
        return {"t": time.time(), "sats": sats}

    def load_qzss(self):
        out = []
        for norad, prn in sorted(QZSS_PRN_BY_NORAD.items(), key=lambda kv: kv[1]):
            try:
                name, l1, l2 = tle_by_catnr(norad, self.cache_dir)
            except Exception as e:
                log("QZSS %d elements unavailable (%s)" % (prn, e))
                continue
            out.append(
                {
                    "key": "J%02d" % prn,
                    "sys": "J",
                    "prn": prn,
                    "name": name.strip(),
                    "tle": [l1, l2],
                }
            )
        return out

    def load_gw(self):
        """GuoWang from the OMM file the GuoWang table names. A code number is shared by
        satellites far apart, so each carries the codes the library assigns it (--gw-db: every
        satellite with a known code phase, code = g2_phase + 1), and those the table's pass
        records assign it. The records alone cover only the passes in the table's window, so a
        satellite with none there when the elements were read would carry no code. A satellite
        the library holds silent (status no_transmission) carries "silent" (its silent close
        passes and the last check's date; the browser puts the census's newest judged pass,
        gw_passes, over it); one whose code only the table's "implied" records
        give (gw_implied.json: predicted by the site's assignment rule) carries "predicted".

        Each also carries its mean altitude (alt_km, from the elements' mean motion) and
        on_station: within SHELL_TOL_KM of a shell, the median altitude of the library's
        transmitting satellites at that inclination (within SHELL_INC_DEG). A satellite off
        every shell is still raising its orbit (or never reached one): not a navigation source,
        so the viewer neither counts nor labels it. With no transmitting satellite in the
        library every satellite is on station."""
        from sgp4 import omm
        from sgp4.api import Satrec
        from sgp4.exporter import export_tle

        doc = read_json(self.gw_table) if self.gw_table else None
        if not doc:
            return []
        codes = collections.defaultdict(set)
        db = read_json(self.gw_db) if self.gw_db else None
        silent, predicted, transmitting = {}, set(), set()
        for s in (db or {}).get("satellites", {}).values():
            if s.get("status") == "transmitting" and s.get("catnum"):
                transmitting.add(int(s["catnum"]))
            if s.get("g2_phase") is not None and s.get("catnum"):
                codes[int(s["catnum"])].add(int(s["g2_phase"]) + 1)
            if s.get("status") == "no_transmission" and s.get("catnum"):
                silent[int(s["catnum"])] = {
                    "passes": s.get("passes_silent"),
                    "checked": (s.get("last_checked_utc") or "")[:10],
                }
        for r in gw_records(doc):
            if "catnum" not in r:
                continue
            codes[int(r["catnum"])].add(int(r["prn"]))
            if r.get("implied"):
                predicted.add(int(r["catnum"]))
        path = doc.get("elements") or doc.get("tle")
        out = []
        try:
            with open(path) as f:
                rows = list(omm.parse_csv(f))
        except (OSError, TypeError, ValueError) as e:
            log("GuoWang elements unavailable (%s)" % e)
            return []
        orbit = {}
        for r in rows:
            try:
                n = float(r["MEAN_MOTION"]) * 2.0 * math.pi / 86400.0  # rad/s
                a_km = (MU_EARTH_KM3_S2 / (n * n)) ** (1.0 / 3.0)
                orbit[int(r["NORAD_CAT_ID"])] = (
                    a_km - R_EQ_KM,
                    float(r["INCLINATION"]),
                )
            except (KeyError, TypeError, ValueError, ZeroDivisionError):
                pass
        shells = []
        for alt, inc in sorted(v for c, v in orbit.items() if c in transmitting):
            near = [
                x
                for x in shells
                if abs(x[1] - inc) < SHELL_INC_DEG and abs(x[0] - alt) < 50.0
            ]
            if near:
                near[0][2].append(alt)
            else:
                shells.append([alt, inc, [alt]])
        shells = [(statistics.median(x[2]), x[1]) for x in shells]

        def on_station(cat):
            if not shells or cat not in orbit:
                return True
            alt, inc = orbit[cat]
            return any(
                abs(alt - a) <= SHELL_TOL_KM and abs(inc - i) < SHELL_INC_DEG
                for a, i in shells
            )

        for r in rows:
            s = Satrec()
            omm.initialize(s, r)
            cat = int(r["NORAD_CAT_ID"])
            out.append(
                {
                    "key": "W-%d" % cat,
                    "sys": "W",
                    "catnum": cat,
                    "name": r["OBJECT_NAME"],
                    "codes": sorted(codes.get(cat, ())),
                    "silent": silent.get(cat),
                    "predicted": cat in predicted,
                    "alt_km": round(orbit[cat][0]) if cat in orbit else None,
                    "on_station": on_station(cat),
                    "tle": list(export_tle(s)),
                }
            )
        log(
            "GuoWang shells %s; %d of %d satellites off station"
            % (
                ", ".join("%.0f km at %.1f deg" % x for x in shells) or "none",
                sum(1 for x in out if not x["on_station"]),
                len(out),
            )
        )
        return out

    def load_cs(self):
        """CentiSpace-1 from --cs-tle (its P1 entries' elements) and --cs-db (each code's G2
        shift and satellite). A satellite is keyed by its pilot, X<prn>, and carries both codes:
        pilot first, then the data code."""
        from sgp4.alpha5 import from_alpha5

        codes = cs_codes(self.cs_db)
        if not codes or not self.cs_tle:
            return []
        try:
            with open(self.cs_tle) as f:
                lines = [x.rstrip() for x in f if x.strip()]
        except OSError as e:
            log("CentiSpace elements unavailable (%s)" % e)
            return []
        tle = {}
        for i in range(0, len(lines) - 2, 3):
            tle[from_alpha5(lines[i + 1][2:7])] = [lines[i + 1], lines[i + 2]]
        roles = collections.defaultdict(dict)
        for prn, (cat, role) in codes.items():
            roles[cat][role] = prn
        out = []
        for cat, r in sorted(roles.items()):
            if cat in tle and "P1" in r:
                out.append(
                    {
                        "key": "X%d" % r["P1"],
                        "sys": "X",
                        "prn": r["P1"],
                        "catnum": cat,
                        "name": "CentiSpace-1 G05 %d" % cat,
                        "codes": [r["P1"], r.get("P2")],
                        "tle": tle[cat],
                    }
                )
        return out

    def mark_odd(self, sats):
        """Tag the --oddballs satellites ("odd": tag, title, note, chord), adding by catalogue
        number those their constellation's elements lack. An entry with "silent": true is known
        not to transmit: the satellite carries "silent" ({"listed": true}), drawn as GuoWang's."""
        reg = read_json(self.odd) if self.odd else None
        by_key = {s["key"]: s for s in sats}
        for key, e in (reg or {}).items():
            if key.startswith("_"):
                continue
            s = by_key.get(key)
            if s is None and e.get("norad"):
                try:
                    name, l1, l2 = tle_by_catnr(int(e["norad"]), self.cache_dir)
                except Exception as x:
                    log("%s elements unavailable (%s)" % (key, x))
                    continue
                s = {
                    "key": key,
                    "sys": key[0],
                    "prn": int(key[1:]),
                    "name": name,
                    "tle": [l1, l2],
                }
                sats.append(s)
            if s is not None:
                s["odd"] = {
                    k: e[k] for k in ("tag", "title", "note", "chord") if k in e
                }
                if e.get("silent"):
                    s["silent"] = {"listed": True}


class Brdc:
    """The newest cached broadcast-ephemeris file, parsed once per file. Read only: the broker
    owns the fetch."""

    def __init__(self, cache_glob):
        self.glob = cache_glob
        self.path = None
        self.eph = {}
        self.lock = threading.Lock()

    def get(self):
        import gnss_ephemeris as ge

        paths = sorted(glob.glob(self.glob), key=os.path.getmtime)
        if not paths:
            return {}
        with self.lock:
            if paths[-1] != self.path:
                try:
                    self.eph = ge.parse_rinex_nav(paths[-1])
                    self.path = paths[-1]
                except Exception as e:
                    log("BRDC %s unreadable (%s)" % (paths[-1], e))
            return self.eph


def data_sources(specs):
    """{chain: (label, url)} from --data-source CHAIN:LABEL=URL arguments."""
    out = {}
    for spec in specs or ():
        key, _, url = spec.partition("=")
        chain, _, label = key.partition(":")
        if chain and url:
            out[chain] = (label or chain, url.rstrip("/"))
    return out


def brdc_entry(recs, t_gpst):
    """The record in force at t_gpst (the newest toe not after it, else the first)."""
    best = None
    for e in recs:
        if e["toe_gpst"] <= t_gpst + 7200.0:
            best = e
    best = best or recs[0]
    iod = best.get("iode")
    return {
        "src": "brdc",
        "label": "Broadcast (IGS BRDC)",
        "toe_unix": best["toe_gpst"] + GPS_EPOCH_UNIX - LEAP_S,
        "iod": None if iod is None else int(iod),
        "health": best.get("health"),
        "n": len(recs),
    }


# decoder signal prefix -> constellation
SIG_SYS = {
    "GPS": "G",
    "GAL": "E",
    "BDS": "C",
    "SBAS": "S",
    "QZSS": "J",
    "GLO": "R",
    "GW": "W",
    "CS": "X",
}
CSK_FRAME_S = (
    2e-3  # GuoWang's frames, numbered by the receiver's sample count from time0
)


class Symbols:
    """The newest symbol decisions per satellite, read from the endpoints nav_decode reads
    (its --source SIGNAL=URL arguments, from the instances' env files) and any given as
    --symbols-source; with --csk-url also GuoWang's CSK shifts, one six-bit value per 2 ms
    frame."""

    def __init__(self, env_glob, extra=(), csk_url=None):
        self.src = {}
        for p in sorted(glob.glob(env_glob or "")):
            with open(p) as f:
                for sig, url in re.findall(r"([A-Z0-9_]+)=(http[^\s\"']+)", f.read()):
                    self.src[sig] = url.rstrip("/")
        for spec in extra or ():
            sig, _, url = spec.partition("=")
            if sig and url:
                self.src[sig] = url.rstrip("/")
        self.csk_url = csk_url.rstrip("/") if csk_url else None
        self.time0 = None

    def get(self, key):
        sysc, prn = key[:1], key[1:]
        if not prn.isdigit():
            return []
        out = []
        for sig, url in sorted(self.src.items()):
            if SIG_SYS.get(sig.split("_")[0]) != sysc:
                continue
            try:
                d = get_json(url + "/get_status", timeout=2.0)
            except Exception:
                continue
            rows = d if isinstance(d, list) else d.get("prns", [])
            for r in rows:
                o = r.get("nav_obs") if r.get("prn") == int(prn) else None
                if not o or not o.get("bits"):
                    continue
                out.append(
                    {
                        "signal": sig,
                        "t0": o["utc_ref"] - o.get("phase", 0) * o["rec_dt"],
                        "dt": float(o["br"]) * float(o["rec_dt"]),
                        "i": [b[0] for b in o["bits"]],
                        "s": [b[1] for b in o["bits"]],
                        "soft": o.get("soft"),
                        "snr": rnd(r.get("snr_db"), 1),
                    }
                )
        if sysc == "W" and self.csk_url:
            out += self.csk(int(prn))
        return out

    def csk(self, prn):
        """GuoWang's CSK symbols for one code: each frame's best shift (0..63) and its power."""
        try:
            if self.time0 is None:
                root = self.csk_url.rsplit("/", 1)[0]
                self.time0 = get_json(root + "/telescope/time0_ns")["time0_ns"] / 1e9
            rows = get_json(self.csk_url + "/get_status", timeout=2.0)
        except Exception:
            return []
        for r in rows if isinstance(rows, list) else []:
            sym = r.get("sym") if r.get("prn") == prn else None
            if not sym:
                continue
            id0 = sym[0][0]
            return [
                {
                    "signal": "GW_CSK",
                    "kind": "csk",
                    "t0": self.time0 + id0 * CSK_FRAME_S,
                    "dt": CSK_FRAME_S,
                    "i": [x[0] - id0 for x in sym],
                    "v": [x[1] for x in sym],
                    "db": [rnd(x[2], 1) for x in sym],
                    "snr": rnd(r.get("snr_db"), 1),
                }
            ]
        return []


def signal_capable(chains):
    """{chain: [PRN, ...]} for the chains whose signal only some satellites carry, from the IGS
    registry the broker reads for --signal-capability (gnss_broker.prnmap); a chain it proves
    nothing about is left out."""
    out = {}
    try:
        from gnss_broker import prnmap
    except Exception as e:
        log("signal capability unavailable (%s)" % e)
        return out
    for c in chains:
        try:
            cap = prnmap.registry_capable(c.get("signal"))
        except Exception:
            cap = None
        if cap:
            out[c["chain"]] = sorted(cap)
    return out


def tail_lines(path, nbytes):
    """The whole lines in the last nbytes of a file, oldest first."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - nbytes))
            data = f.read()
    except OSError:
        return []
    lines = data.split(b"\n")
    if size > nbytes:
        lines = lines[1:]
    return [ln for ln in lines if ln.strip()]


class CskRelays:
    """What each GuoWang sender relayed in the last RELAY_KEEP_S, read from guowang_csk's
    newest log: {code: {"t": its newest message with records, "last": that message's
    satellites, "seen": {sat key: t_unix of its newest record}}}. Each call parses only the
    lines appended since the last one."""

    def __init__(self, csk_dir):
        self.csk_dir = csk_dir
        self.path = None
        self.pos = 0
        self.last = collections.defaultdict(dict)
        self.packet = (
            {}
        )  # code -> (t_unix, [sat keys]) of its newest message with records

    def get(self, now):
        files = sorted(glob.glob(os.path.join(self.csk_dir or "", "gw_csk_*.jsonl")))
        if not files:
            return {}
        if files[-1] != self.path:
            # a new day's log starts from its beginning; the first one read, from its tail
            first = self.path is None
            self.path, self.pos = files[-1], 0
            if first:
                try:
                    self.pos = max(0, os.path.getsize(self.path) - RELAY_BACKFILL_BYTES)
                except OSError:
                    return {}
        try:
            with open(self.path, "rb") as f:
                f.seek(self.pos)
                data = f.read()
        except OSError:
            return {}
        end = (
            data.rfind(b"\n") + 1
        )  # whole lines only; a partial one waits for the next call
        for ln in data[:end].split(b"\n"):
            if b'"records": [{' not in ln:
                continue
            try:
                r = json.loads(ln)
            except ValueError:
                continue  # also the partial first line of a backfill
            got = self.last[r["code"]]
            keys = ["%s%02d" % (x["sys"], x["prn"]) for x in r["records"]]
            for k in keys:
                got[k] = round(r["t_unix"], 1)
            self.packet[r["code"]] = (round(r["t_unix"], 1), keys)
        self.pos += end
        cut = now - RELAY_KEEP_S
        for code in list(self.last):
            got = {k: t for k, t in self.last[code].items() if t >= cut}
            if got:
                self.last[code] = got
            else:
                del self.last[code]
                self.packet.pop(code, None)
        return {
            str(c): {"t": self.packet[c][0], "last": self.packet[c][1], "seen": dict(v)}
            for c, v in self.last.items()
        }


class Payload:
    """The decoded contents behind one satellite's nav row, for the viewer's message table:
    nav_decode's --payload-file entries (ephemeris, decode state, newest decode of each message
    type), GuoWang's own broadcast words rebuilt from gw_nav_table's subframe log, and the
    newest CSK message for a code from guowang_csk's log."""

    def __init__(self, payload_dir, gw_log, csk_dir):
        self.dir = payload_dir
        self.gw_log = gw_log
        self.csk_dir = csk_dir
        self.cache = {}  # path -> (mtime, doc)

    def _doc(self, path):
        try:
            m = os.path.getmtime(path)
        except OSError:
            return None
        hit = self.cache.get(path)
        if hit and hit[0] == m:
            return hit[1]
        d = read_json(path)
        self.cache[path] = (m, d)
        return d

    def get(self, key, signal):
        prn = key[1:]
        if not prn.isdigit():
            return {}
        prn = str(int(prn))  # nav_decode keys PRNs unpadded ("4", not "04")
        if signal == "GW_1202":
            return self.gw_words(int(prn))
        if signal == "GW_CSK":
            return self.csk_message(int(prn))
        for p in sorted(glob.glob(os.path.join(self.dir or "", "*.json"))):
            d = self._doc(p) or {}
            v = d.get("signals", {}).get(signal)
            if v and prn in v.get("prns", {}):
                return dict(v["prns"][prn], signal=signal, key=key, t=d.get("t"))
        return {}

    def gw_words(self, prn):
        """The newest complete issue's words of one GuoWang code, from the subframes logged
        over the last 20 minutes (pages 1-4 of an issue repeat every 12 s)."""
        try:
            import guowang1202_nav as gn
        except Exception as e:
            return {"error": "guowang1202_nav unavailable (%s)" % e}
        now = time.time()
        eph = gn.Ephemeris(shell=50)
        pages = {}
        for ln in tail_lines(self.gw_log or "", 3_000_000):
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            if r.get("prn") != prn or now - r.get("t_unix", 0) > 1200:
                continue
            bits = [int(c) for c in r["payload"]]
            eph.add(gn.Subframe(0, 1, r["page"], r["sow"], bits))
            pages["page %d" % r["page"]] = [
                (pages.get("page %d" % r["page"]) or [0])[0] + 1,
                r["t_unix"],
            ]
        issue = eph.latest()
        words = None
        if issue:
            toe, w = issue
            words = {k: (float(v) if hasattr(v, "item") else v) for k, v in w.items()}
            words["issue_toe"] = toe
        return {"signal": "GW_1202", "words": words, "msgs": pages, "t": now}

    def csk_message(self, code):
        """The newest CSK message decoded for a code: its header and relayed records."""
        files = sorted(glob.glob(os.path.join(self.csk_dir or "", "gw_csk_*.jsonl")))
        if not files:
            return {}
        n = {"with records": 0, "fill or none": 0}
        last = None
        for ln in tail_lines(files[-1], 4_000_000):
            if b'"code": %d,' % code not in ln:
                continue
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            if time.time() - r.get("t_unix", 0) > 600:
                continue
            n["with records" if r.get("records") else "fill or none"] += 1
            if r.get("records") or last is None or not last.get("records"):
                last = r
        if last is None:
            return {}
        return {
            "signal": "GW_CSK",
            "header": {
                k: last.get(k) for k in ("sender", "week", "sow", "nerr", "t_unix")
            },
            "records": last.get("records", []),
            "counts_10min": n,
            "t": last.get("t_unix"),
        }


class Health:
    """The receiver's health for the viewer's health menu: the bladeRF front end (its config and
    ADC statistics), kotekan's frame and drop counters, the services' states, GPU and CPU load,
    the clock (the broker's newest gps_l5 clock-frequency bias, the chains' time-base flags, the
    system clock's NTP offset), and the code discovery's targets and week of findings. Each part
    is cached for its own period."""

    # Without a stack target to read (FALLBACK_UNITS): the gx10's names.
    FALLBACK_UNITS = ("gnss-kotekan", "gnss-broker", "gnss-gw-csk", "gnss-gw-nav-table", "gnss-obs")

    def __init__(self, rest, broker, units_target=None, discover_dir=None):
        self.rest = rest.rstrip("/") if rest else None
        self.broker = broker
        self.discover_dir = discover_dir
        # The stack's systemd target, whose services the health menu lists: given, or this
        # server's own unit with "sky.service" replaced by ".target" (gnss-sky.service ->
        # gnss.target on the gx10, sa-sky.service -> sa.target on a site node).
        self.prefix = "gnss-"
        self.target = units_target
        if not self.target:
            try:
                unit = open("/proc/self/cgroup").read().strip().rsplit("/", 1)[-1]
                if unit.endswith("sky.service"):
                    self.prefix = unit[: -len("sky.service")]
                    self.target = self.prefix.rstrip("-") + ".target"
            except OSError:
                pass
        elif self.target.endswith(".target"):
            self.prefix = self.target[: -len(".target")] + "-"
        self.cache = {}  # part -> (t, value)
        self.frames = None  # (t, valve frames passed)
        self.cpu = None  # (busy, total) jiffies

    def _cached(self, part, period, fn):
        hit = self.cache.get(part)
        now = time.time()
        if hit and now - hit[0] < period:
            return hit[1]
        try:
            v = fn()
        except Exception as e:
            v = {"error": str(e)}
        self.cache[part] = (now, v)
        return v

    def get(self):
        if not self.rest:
            return {}
        return {
            "t": time.time(),
            "frontend": self._cached("fe", 30, self.frontend),
            "adc": self._cached(
                "adc", 2, lambda: get_json(self.rest + "/bladerf_input/adcstat", 2)
            ),
            "pipeline": self._cached("pipe", 2, self.pipeline),
            "units": self._cached("units", 15, self.units),
            "compute": self._cached("compute", 5, self.compute),
            "clock": self._cached("clock", 10, self.clock),
            "discover": self._cached("discover", 10, self.discover) if self.discover_dir else None,
        }

    def discover(self):
        """The code discovery (discover/code_discover.py state.json): each family's target and
        open candidates, and the new catalogue objects and codes found in the last 7 days."""
        with open(os.path.join(self.discover_dir, "state.json")) as fh:
            pub = json.load(fh).get("public") or {}
        return {
            "age_s": rnd(time.time() - pub["unix"], 0) if pub.get("unix") else None,
            "families": pub.get("families", {}),
            "recent": sorted(pub.get("recent", []), key=lambda r: r.get("unix", 0), reverse=True)[:40],
        }

    def frontend(self):
        c = get_json(self.rest + "/bladerf_input/get_config", 2)
        half = c["sample_rate"] / 2e6
        return {
            "lo_mhz": c["freq"] / 1e6,
            "band_mhz": [c["freq"] / 1e6 - half, c["freq"] / 1e6 + half],
            "fs_msps": c["sample_rate"] / 1e6,
            "gain_db": c.get("gain"),
            "gain_mode": c.get("gain_mode"),
            "bias_tee": c.get("bias_tee"),
            "ref_mhz": (c.get("ref_in_freq") or 0) / 1e6,
            "pll_locked": c.get("pll_locked"),
            "temp_c": rnd(c.get("rfic_temperature"), 1),
            "fw": c.get("fw_version"),
            "fpga": c.get("fpga_version"),
        }

    def pipeline(self):
        with urllib.request.urlopen(self.rest + "/metrics", timeout=2) as r:
            text = r.read().decode()
        m = {}
        valves = {}  # stage -> {passed, dropped}: /valve feeds the GPU, /pw_valve the P-code despread
        for ln in text.splitlines():
            if ln.startswith("#") or " " not in ln:
                continue
            k, v = ln.rsplit(" ", 1)
            name = k.split("{")[0]
            m[name] = m.get(name, 0.0) + float(v)
            if name in ("kotekan_valve_passed_frames_total", "kotekan_valve_dropped_frames_total"):
                st = re.search(r'stage_name="([^"]*)"', k)
                st = st.group(1) if st else ""
                valves.setdefault(st, {})[name.split("_")[2]] = float(v)
        main = valves.get("/valve") or {
            "passed": m.get("kotekan_valve_passed_frames_total", 0.0),
            "dropped": m.get("kotekan_valve_dropped_frames_total", 0.0),
        }
        now = time.time()
        passed = main.get("passed", 0.0)
        rate = None
        if self.frames and now > self.frames[0] and passed >= self.frames[1]:
            rate = (passed - self.frames[1]) / (now - self.frames[0])
        self.frames = (now, passed)
        return {
            "frames_per_s": rnd(rate, 2),
            "frames_expected": 62.5,
            "valve_dropped": main.get("dropped", 0.0),
            "other_valves_dropped": {
                st.lstrip("/"): v.get("dropped", 0.0) for st, v in valves.items() if st != "/valve"
            },
            "telem_dropped": m.get("kotekan_gnss_telem_dropped_frames_total", 0.0),
            "running": bool(m.get("kotekan_running")),
        }

    def units(self):
        import subprocess

        names = []
        if self.target:
            out = subprocess.run(
                ["systemctl", "--user", "show", "-p", "Wants", "--value", self.target],
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout
            names = sorted(n for n in out.split() if n.endswith(".service"))
        if not names:
            out = subprocess.run(
                ["systemctl", "--user", "list-units", "--no-legend", "--plain", "gnss-nav-decode@*"],
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout
            names = [n + ".service" for n in self.FALLBACK_UNITS] + [
                ln.split()[0] for ln in out.splitlines() if ln.strip()
            ]
        out = subprocess.run(
            ["systemctl", "--user", "show", "-p", "Id,ActiveState,ActiveEnterTimestampMonotonic,Type,Result"]
            + names,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout
        mono = time.monotonic()
        units = []
        for block in out.strip().split("\n\n"):
            kv = dict(ln.split("=", 1) for ln in block.splitlines() if "=" in ln)
            name = kv.get("Id", "").replace(".service", "")
            state = kv.get("ActiveState")
            # A oneshot that ran and exited cleanly is done, not down.
            if kv.get("Type") == "oneshot" and state == "inactive" and kv.get("Result") == "success":
                state = "done"
            t0 = int(kv.get("ActiveEnterTimestampMonotonic") or 0) / 1e6
            units.append(
                {
                    "name": name,
                    "label": name[len(self.prefix):] if name.startswith(self.prefix) else name,
                    "state": state,
                    "up_s": round(mono - t0) if t0 else None,
                }
            )
        return units

    def compute(self):
        import subprocess

        gpu = (
            subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,temperature.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            .stdout.strip()
            .split(",")
        )
        with open("/proc/stat") as f:
            v = [int(x) for x in f.readline().split()[1:]]
        busy, total = sum(v) - v[3] - v[4], sum(v)
        cpu = None
        if self.cpu and total > self.cpu[1]:
            cpu = 100.0 * (busy - self.cpu[0]) / (total - self.cpu[1])
        self.cpu = (busy, total)

        def num(x):
            try:
                return float(x)
            except ValueError:
                return None

        return {
            "gpu_util": num(gpu[0]) if gpu else None,
            "gpu_temp_c": num(gpu[1]) if len(gpu) > 1 else None,
            "gpu_power_w": num(gpu[2]) if len(gpu) > 2 else None,
            "cpu_util": rnd(cpu, 1),
            "cpus": os.cpu_count(),
        }

    def clock(self):
        import subprocess

        out = {}
        # The receiver clock's rate from the broker's tracker-fed joint state: since 11-25 every
        # chain takes its clock-frequency bias from it (freq-bias-joint), in reference chips/s
        # (10.23 Mcps), so the bias at L5 is the fractional rate times L5's carrier.
        if self.broker:
            try:
                t = get_json(self.broker + "/get_joint", 2).get("trk") or {}
                if t.get("clk_rate") is not None:
                    frac = float(t["clk_rate"]) / 10.23e6
                    out["joint"] = {
                        "bias_hz": round(frac * 1176.45e6, 2),
                        "ppb": round(frac * 1e9, 3),
                        "n_sats": t.get("n_sats"),
                        "clk_sigma": t.get("clk_sigma"),
                        "deaf": bool(t.get("deaf")),
                    }
            except Exception:
                pass
        j = (
            subprocess.run(
                [
                    "journalctl",
                    "--user",
                    "-u",
                    self.prefix + "broker.service",
                    "--since",
                    "-60s",
                    "-o",
                    "cat",
                    "--no-pager",
                    "-g",
                    "gps_l5 .*clock-freq bias",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            .stdout.strip()
            .splitlines()
        )
        if j:
            m = re.search(
                r"clock-freq bias ([+-]?\d+) Hz \(raw ([+-]?\d+), (\d+) sats", j[-1]
            )
            if m:
                out["freq_bias_hz"] = int(m.group(1))
                out["freq_bias_raw_hz"] = int(m.group(2))
                out["freq_bias_sats"] = int(m.group(3))
            elif "UNSOLVED" in j[-1]:
                out["freq_bias_hz"] = None
                out["freq_bias_note"] = "unsolved"
            else:
                # Too few fresh detections this cycle: the broker keeps its last solved value.
                m = re.search(r"clock-freq bias held ([+-]?\d+) Hz", j[-1])
                if m:
                    out["freq_bias_hz"] = int(m.group(1))
                    out["freq_bias_held"] = True
        if self.broker:
            d = get_json(self.broker + "/get_health", 2).get("chains", {})
            out["time_base_suspect"] = sorted(
                k for k, v in d.items() if v.get("time_base_suspect")
            )
        c = subprocess.run(
            ["chronyc", "tracking"], capture_output=True, text=True, timeout=5
        ).stdout
        m = re.search(r"System time\s*:\s*([\d.]+) seconds (slow|fast)", c)
        if m:
            out["ntp_offset_ms"] = round(
                float(m.group(1)) * 1e3 * (-1 if m.group(2) == "slow" else 1), 3
            )
        return out


class Receiver:
    """Polls the broker publisher and nav_decode's files into one live state."""

    def __init__(self, args):
        self.broker = args.broker.rstrip("/") if args.broker else None
        self.dh_dir = args.decode_health_dir
        self.prog_dir = args.nav_progress_dir
        self.navdec_dir = args.navdec_dir
        self.chains = []
        self.capable = {}
        self.t_chains = 0.0
        self.t_sky = 0.0
        self.t_files = 0.0
        self.t_hist = 0.0
        self.fixed = {}
        self.gw_pos = {}
        self.nav = {}
        self.decoded = {}
        self.ephq = {}
        self.brdc = None  # main() hands over the Brdc it serves
        self.state = {"t": time.time(), "ok": False, "sats": {}, "chains": []}
        self.hist = collections.defaultdict(collections.deque)
        self.cond = threading.Condition()
        self.seq = 0
        self.history_file = args.history_file
        self.cs = cs_codes(args.cs_db)  # CentiSpace's codes: P2 rows are not shown
        self.data_src = data_sources(args.data_source)
        self.l6_url = args.l6_url.rstrip("/") if args.l6_url else None
        self.l6_nsym = None
        self.pw_url = args.pw_url.rstrip("/") if args.pw_url else None
        self.data = {}
        self.t_data = 0.0
        self.t_save = time.time()
        self.load_history()
        self.seed = None
        if args.obs_glob:
            threading.Thread(
                target=self.seed_from_obs, args=(args.obs_glob,), daemon=True
            ).start()
        self.gw_table = args.gw_table
        self.gw_doc = (None, None)
        self.gw_relay = args.gw_relay
        self.relays = CskRelays(args.csk_log_dir)

    def seed_from_obs(self, obs_glob):
        """Lock history from before the saved history, read from the observables logs (one
        row per satellite and second), one sample per HIST_STEP_S. Handed to the poll thread,
        which owns the history."""
        t_start = time.time()
        cut = t_start - HIST_KEEP_S
        days = {time.strftime("%Y%m%d", time.gmtime(t)) for t in (cut, t_start)}
        first = {k: h[0][0] for k, h in list(self.hist.items()) if h}
        seeded = collections.defaultdict(list)
        n_lines = 0
        for p in sorted(glob.glob(obs_glob)):
            if not any(p.endswith("_%s.jsonl" % d) for d in days):
                continue
            with open(p, "rb") as f:
                seek_time(f, cut)
                last = {}
                for line in f:
                    n_lines += 1
                    m = OBS_HEAD.match(line)
                    if not m:
                        continue
                    t = float(m.group(1))
                    k = (
                        "%s%02d" % (m.group(2).decode(), int(m.group(3))),
                        m.group(4).decode(),
                    )
                    if (
                        t < cut
                        or t >= first.get(k, t_start)
                        or t - last.get(k, 0) < HIST_STEP_S
                    ):
                        continue
                    if obs_value(line, "noise_probe"):
                        continue
                    last[k] = t
                    cn0 = obs_value(line, "cn0_prompt_dbhz")
                    if cn0 is None:
                        cn0 = obs_value(line, "cn0_kcoh_dbhz")
                    seeded[k].append(
                        (round(t), rnd(cn0), bool(obs_value(line, "fleet_present")))
                    )
        self.seed = seeded
        log(
            "history: %d series seeded from the observables logs (%d rows read, %.0f s)"
            % (len(seeded), n_lines, time.time() - t_start)
        )

    def gw_eph(self, cat):
        """A GuoWang satellite's own ephemerides from the GuoWang table: the issues its
        low-rate channel broadcast and this receiver decoded."""
        try:
            mt = os.path.getmtime(self.gw_table)
        except (OSError, TypeError):
            return []
        if self.gw_doc[0] != mt:
            self.gw_doc = (mt, read_json(self.gw_table) or {})
        recs = [
            r
            for r in gw_records(self.gw_doc[1])
            if r.get("catnum") == cat and r.get("source") == "nav"
        ]
        if not recs:
            return []
        r = max(recs, key=lambda r: r["toe_gpst"])
        return [
            {
                "src": "gw_nav",
                "toe_unix": r["toe_gpst"] + GPS_EPOCH_UNIX - LEAP_S,
                "clk_ns": rnd(r.get("clk_s", 0) * 1e9, 1),
                "code": r.get("prn"),
                "n": len(recs),
            }
        ]

    def load_history(self):
        doc = read_json(self.history_file) if self.history_file else None
        cut = time.time() - HIST_KEEP_S
        for k, rows in (doc or {}).items():
            key, _, chain = k.partition("|")
            self.hist[(key, chain)] = collections.deque(
                tuple(r) for r in rows if r[0] >= cut
            )
        if doc:
            log("history: %d series from %s" % (len(doc), self.history_file))

    def save_history(self):
        doc = {"%s|%s" % k: list(h) for k, h in list(self.hist.items())}
        tmp = self.history_file + ".tmp"
        try:
            with open(tmp, "w") as f:
                json.dump(doc, f, separators=(",", ":"))
            os.replace(tmp, self.history_file)
        except OSError as e:
            log("history not saved (%s)" % e)

    def config(self):
        out = []
        for c in self.chains:
            e = {
                k: c.get(k)
                for k in (
                    "chain",
                    "label",
                    "short",
                    "sigid",
                    "constellation",
                    "rf_band",
                    "data_only",
                )
            } | {
                "carrier_mhz": rnd(c.get("carrier_hz", 0) / 1e6, 3),
                "capable": self.capable.get(c.get("chain")),
            }
            if e["chain"] in self.data_src:
                e["data_short"] = self.data_src[e["chain"]][0]
            if c.get("constellation") == "X":
                # CentiSpace: the data code joins its pilot's column (poll)
                e["data_short"] = e.get("data_short") or "%s-D" % e["short"]
                e["label"], e["short"] = "%s-P" % e["label"], "%s-P" % e["short"]
            out.append(e)
        if self.l6_url:
            out.append(
                {
                    "chain": "qzss_l6",
                    "label": "QZSS L6D",
                    "short": "L6D",
                    "sigid": "QZSS_L6D",
                    "constellation": "J",
                    "rf_band": "E6",
                    "data_only": True,
                    "carrier_mhz": 1278.75,
                    "capable": None,
                    "data_short": "L6E",
                }
            )
        if self.pw_url:
            # Beside the L2C chain whose models it despreads with.
            at = next(
                (i + 1 for i, e in enumerate(out) if e["chain"] == "gps_l2c"), len(out)
            )
            out.insert(
                at,
                {
                    "chain": "gps_l2py",
                    "label": "GPS L2 P(Y), semi-codeless",
                    "short": "L2 P(Y)",
                    "sigid": "GPS_L2W",
                    "constellation": "G",
                    "rf_band": "L2",
                    "data_only": False,
                    "carrier_mhz": 1227.6,
                    "capable": None,
                },
            )
        return out

    def pw(self, sats, chains):
        """The semi-codeless P(Y) stage (pw_despread) as a chain: a satellite is present while
        it tracks, with the C/N0 of its W-bit dumps (W squared out); a search shows it tracked
        but not present."""
        try:
            st = get_json(self.pw_url + "/get_status", timeout=2.0)
        except Exception:
            chains.append({"chain": "gps_l2py", "ok": False})
            return
        rows = st.get("satellites", []) if isinstance(st, dict) else []
        n = 0
        for r in rows:
            if not r.get("prn"):
                continue
            track = r.get("state") == "track"
            sats["G%02d" % int(r["prn"])]["sig"]["gps_l2py"] = {
                "present": track,
                "cn0": rnd(r.get("cn0_dbhz"), 1) if track else None,
                "cn0_src": "dumps" if track else None,
            }
            n += track
        chains.append(
            {"chain": "gps_l2py", "ok": True, "tracked": len(rows), "present": n}
        )

    def l6(self, sats, chains):
        """The L6 CSK stage (qzss_l6) as a chain: L6D, and L6E as its second component. Both carry
        data (no pilot); C/N0 from each code's symbol SNR as GuoWang's CSK; present while the
        stage keeps emitting symbols."""
        try:
            rows = get_json(self.l6_url + "/get_status", timeout=2.0)
        except Exception:
            chains.append({"chain": "qzss_l6", "ok": False})
            return
        n = 0
        for r in rows if isinstance(rows, list) else []:
            if not r.get("d_prn"):
                continue
            nsym = r.get("n_sym")
            present = (
                self.l6_nsym is not None and nsym is not None and nsym > self.l6_nsym
            )
            self.l6_nsym = nsym
            key = "J%02d" % int(r["d_prn"])
            for chain, snr in (
                ("qzss_l6", r.get("snr_db_d")),
                ("qzss_l6:data", r.get("snr_db_e")),
            ):
                if snr is None:
                    continue
                lin = 10.0 ** (float(snr) / 10.0) - 1.0
                cn0 = (
                    10.0 * math.log10(lin) - 10.0 * math.log10(L6_SYMBOL_S)
                    if lin > 0
                    else None
                )
                sats[key]["sig"][chain] = {
                    "cn0": rnd(cn0, 1) if cn0 is not None else None,
                    "present": present,
                }
            n += present
        chains.append(
            {"chain": "qzss_l6", "ok": True, "tracked": len(rows), "present": n}
        )

    def run(self):
        while True:
            t0 = time.time()
            try:
                self.poll()
            except Exception as e:
                log("poll failed (%s)" % e)
            time.sleep(max(0.05, POLL_S - (time.time() - t0)))

    def poll(self):
        now = time.time()
        if self.broker and now - self.t_chains > CHAINS_EVERY_S:
            try:
                self.chains = get_json(self.broker + "/get_chains")
                self.t_chains = now
                self.capable = signal_capable(self.chains)
            except Exception as e:
                log("broker chains unavailable (%s)" % e)
                self.t_chains = now - CHAINS_EVERY_S + 5.0
        if self.broker and now - self.t_sky > SKY_EVERY_S:
            self.t_sky = now
            try:
                self.read_sky(get_json(self.broker + "/get_sky"))
            except Exception as e:
                log("broker sky unavailable (%s)" % e)
        if now - self.t_files > FILES_EVERY_S:
            self.t_files = now
            self.read_files()
        sats = collections.defaultdict(lambda: {"sig": {}, "nav": {}})
        chains = []
        ok = False
        for c in self.chains:
            name = c["chain"]
            try:
                rows = get_json("%s/%s/get_status" % (self.broker, name))
                ok = True
            except Exception:
                chains.append({"chain": name, "ok": False})
                continue
            n_trk = n_pres = 0
            for r in rows if isinstance(rows, list) else []:
                if r.get("noise_probe") or not r.get("prn"):
                    continue
                cs = self.cs.get(int(r["prn"])) if c["constellation"] == "X" else None
                if cs and cs[1] == "P2":
                    continue  # CentiSpace's data codes come from --data-source, not a tracker
                key = "%s%02d" % (c["constellation"], int(r["prn"]))
                sats[key]["sig"][name] = self.signal(r)
                n_trk += 1
                n_pres += bool(r.get("fleet_present"))
            chains.append(
                {"chain": name, "ok": True, "tracked": n_trk, "present": n_pres}
            )
        if self.l6_url:
            self.l6(sats, chains)
        if self.pw_url:
            self.pw(sats, chains)
        if self.data_src and now - self.t_data >= DATA_EVERY_S:
            self.t_data = now
            self.data = self.read_data()
        for (key, chain), d in self.data.items():
            g = sats[key]["sig"].get(chain) if key in sats else None
            if g is not None:
                sats[key]["sig"][chain + ":data"] = dict(d, present=g["present"])
        for key, nav in self.nav.items():
            sats[key]["nav"] = {sig: dict(v) for sig, v in nav.items()}
        for key, sig, prog in self.read_progress(now):
            sats[key]["nav"].setdefault(sig, {})["prog"] = prog
        state = {
            "t": round(now, 3),
            "ok": ok,
            "chains": chains,
            "sats": dict(sats),
            "fixed": self.fixed,
            "gw_pos": self.gw_pos,
            "ephq": self.ephq,
            "relays": self.relays.get(now),
        }
        if self.seed is not None:
            for k, rows in self.seed.items():
                self.hist[k] = collections.deque(rows + list(self.hist.get(k, ())))
            self.seed = {}
        if now - self.t_hist >= HIST_STEP_S:
            self.t_hist = now
            self.record(state)
        if self.history_file and now - self.t_save >= SAVE_EVERY_S:
            self.t_save = now
            self.save_history()
        with self.cond:
            self.state = state
            self.seq += 1
            self.cond.notify_all()

    @staticmethod
    def signal(r):
        """The numbers a viewer shows for one get_status row. C/N0 is the prompt estimate
        where the broker kept one, else the ~1 s known-rate coherent fold."""
        cn0, src = r.get("cn0_prompt_db"), "prompt"
        if cn0 is None:
            cn0, src = r.get("cn0_kcoh_db"), "kcoh"
        return {
            "present": bool(r.get("fleet_present")),
            "cn0": rnd(cn0),
            "cn0_src": src if cn0 is not None else None,
            "dop": rnd(r.get("doppler_hz"), 1),
            "q": rnd(r.get("fleet_q"), 2),
            "lock_s": rnd(r.get("adr_lock_s"), 0),
        }

    def read_data(self):
        """{(key, chain): signal} for the data components despread beside the chains' pilots,
        from each symbol stage's decision SNR over one symbol of T s: C/N0 = SNR - 10 log10(2 T),
        since the in-phase projection holds half the noise. GuoWang's CSK stage (rows with csk_g2)
        gives the winning shift's power over the others' mean per 1 ms data half, so there
        C/N0 = 10 log10(10^(SNR/10) - 1) + 30."""
        out = {}
        now = time.time()
        sysc = {c["chain"]: c.get("constellation") for c in self.chains}
        for chain, (_, url) in self.data_src.items():
            if not sysc.get(chain):
                continue
            try:
                rows = get_json(url + "/get_status", timeout=2.0)
            except Exception:
                continue
            for r in rows if isinstance(rows, list) else []:
                o = r.get("nav_obs") or {}
                sym_s = r.get("sym_s") or float(o.get("br", 0)) * float(
                    o.get("rec_dt", 0)
                )
                if "csk_g2" in r:
                    sym_s = CSK_FRAME_S / 2
                if not r.get("prn") or not sym_s > 0 or r.get("snr_db") is None:
                    continue
                # the stages keep a set satellite's last row
                if r.get("age_s", 0) > 10 or now - r.get("utc_ref", now) > 10:
                    continue
                key = "%s%02d" % (sysc[chain], int(r["prn"]))
                snr = float(r["snr_db"])
                if "csk_g2" in r:
                    cn0 = (
                        10.0 * math.log10(max(10.0 ** (snr / 10.0) - 1.0, 1e-3)) + 30.0
                    )
                else:
                    cn0 = snr - 10.0 * math.log10(2.0 * sym_s)
                out[(key, chain)] = {"cn0": rnd(cn0), "cn0_src": "symbols"}
        return out

    def read_sky(self, rows):
        """The SBAS GEOs' and QZSS's fixed az/el (the browser uses a QZSS one only for a satellite
        with no elements, as QZS-7), and the broker's az/el for each live GuoWang code (the
        browser matches it to one of the satellites sharing the code)."""
        fixed, gw = {}, {}
        for x in rows:
            if x.get("const") in ("S", "J"):
                fixed["%s%d" % (x["const"], int(x["prn"]))] = [
                    rnd(x["az"], 2),
                    rnd(x["el"], 2),
                ]
            elif x.get("const") == "W":
                gw["W%02d" % int(x["prn"])] = [rnd(x["az"], 2), rnd(x["el"], 2)]
        self.fixed, self.gw_pos = fixed, gw

    def read_progress(self, now):
        """(key, signal, {n, ev}) from nav_decode's progress files: the decoded-message count
        and the times it grew in the last PROGRESS_S."""
        out = []
        for p in sorted(glob.glob(os.path.join(self.prog_dir or "", "*.json"))):
            d = read_json(p)
            if not d or now - float(d.get("t", 0)) > 30:
                continue
            for sig, v in d.get("signals", {}).items():
                for prn, x in v.get("prns", {}).items():
                    ev = [e for e in x.get("ev", []) if now - e[0] < PROGRESS_S]
                    key = "%s%02d" % (v["sys"], int(prn))
                    out.append((key, sig, {"n": x.get("n", 0), "ev": ev}))
        return out

    def read_files(self):
        nav = collections.defaultdict(dict)
        for p in sorted(glob.glob(os.path.join(self.dh_dir or "", "*.json"))):
            d = read_json(p)
            if not d:
                continue
            age = time.time() - float(d.get("t", 0))
            for s in d.get("sats", []):
                key = "%s%02d" % (s["sys"], int(s["prn"]))
                nav[key][s["signal"]] = {
                    "synced": bool(s.get("synced")),
                    "eph": bool(s.get("eph")),
                    "last_s": rnd((s.get("last_s") or 0) + age, 0),
                    "dpos_m": s.get("dpos_m"),
                }
        decoded = collections.defaultdict(list)
        for p in sorted(glob.glob(os.path.join(self.navdec_dir or "", "*.json"))):
            d = read_json(p)
            if not d:
                continue
            for e in d.get("eph", []):
                decoded["%s%02d" % (e["sys"], int(e["prn"]))].append(
                    {
                        "src": "nav",
                        "label": "Own nav message",
                        "signal": e["signal"],
                        "toe": e["eph"].get(e.get("toe_field")),
                        "dpos_m": e.get("dpos_m"),
                        "file_t": d.get("t_unix"),
                    }
                )
        self.nav, self.decoded = dict(nav), dict(decoded)
        self.ephq = self.eph_quality()

    def eph_quality(self):
        """{catalogue key: "fine" | "coarse"}: the orbit and clock the receiver holds for each
        satellite, as the dead reckoning would use it. Fine is centimetres to metres: a BRDC
        record within the broker's clock-grade window of now (EPH_FINE_S; GLONASS's shorter),
        a fresh ephemeris decoded from the satellite's own message, or for GuoWang a table
        record from its own broadcast covering now. Coarse is a TLE, OMM or almanac only:
        hundreds of metres to kilometres, enough to draw and to hint a search, not to dead-
        reckon a tracker. A satellite in neither has none (the browser shows it empty).
        """
        import gnss_ephemeris as ge

        out = {}
        t_gpst = time.time() - GPS_EPOCH_UNIX + LEAP_S
        for (sysc, prn), recs in (self.brdc.get() if self.brdc else {}).items():
            age = ge.GLONASS_MAX_AGE_S if sysc == "R" else EPH_FINE_S
            if ge.best_eph(recs, t_gpst, age) is not None:
                out["%s%02d" % (sysc, prn)] = "fine"
        for key in self.decoded:
            out[key] = "fine"
        doc = read_json(self.gw_table) if self.gw_table else None
        for r in gw_records(doc):
            if not r.get("catnum"):
                continue
            k = "W-%d" % int(r["catnum"])
            if r.get("source") == "nav" and r["t0_gpst"] <= t_gpst <= r["t1_gpst"]:
                out[k] = "fine"
            else:
                out.setdefault(k, "coarse")
        return out

    def record(self, state):
        t = round(state["t"])
        for key, s in state["sats"].items():
            for chain, g in s["sig"].items():
                h = self.hist[(key, chain)]
                h.append((t, g["cn0"], g["present"]))
        cut = t - HIST_KEEP_S
        for k in list(self.hist):
            h = self.hist[k]
            while h and h[0][0] < cut:
                h.popleft()
            if not h:
                del self.hist[k]

    def arcs(self):
        """{key: [[t0, t1, best C/N0], ...]}: the spans in which any signal was present."""
        by_key = collections.defaultdict(dict)
        for (key, _), h in list(self.hist.items()):
            for t, cn0, pres in list(h):
                if pres:
                    v = by_key[key].get(t)
                    by_key[key][t] = max(v or 0.0, cn0 or 0.0)
        out = {}
        for key, ts in by_key.items():
            spans = []
            for t in sorted(ts):
                if spans and t - spans[-1][1] <= ARC_GAP_S:
                    spans[-1][1] = t
                    spans[-1][2] = max(spans[-1][2], ts[t])
                else:
                    spans.append([t, t, ts[t]])
            out[key] = spans
        return out

    def sat(self, key, brdc, cat=None):
        hist = {chain: list(h) for (k, chain), h in list(self.hist.items()) if k == key}
        eph = list(self.decoded.get(key, []))
        if cat:
            eph += self.gw_eph(cat)
        doc = read_json(self.gw_relay) if self.gw_relay else None
        for r in (doc or {}).get("relay", []):
            if "%s%02d" % (r["sys"], r["prn"]) == key:
                eph.append(dict(r, src="gw_relay"))
        if brdc is not None and key[:1] in "GECRJ" and key[1:].isdigit():
            recs = brdc.get().get((key[0], int(key[1:])))
            if recs:
                t_gpst = time.time() - GPS_EPOCH_UNIX + LEAP_S
                eph.insert(0, brdc_entry(recs, t_gpst))
        return {"key": key, "hist": hist, "eph": eph}


class Position:
    """The PVT self-survey (gnss_pvt) from the observables logs, for the position menu: the
    position's offset from the configured site, never the site itself, solved per signal (one
    chain, one clock), per constellation and over the whole array (one clock per signal), with
    1-sigma errors and DOPs. Also each satellite's post-fit residual against the whole-array
    solution, the tracker-fed joint state's per-satellite bias, and an hour of the whole-array
    offset. GuoWang is solved alone and kept out of the array, from the satellites whose own
    broadcast orbit and clock the GuoWang table holds at the time (its "nav" records): the
    others ride on TLE elements and a theta that drifts microseconds a day. Recomputed
    at most every TTL_S. Everything is also solved with each measurement's Klobuchar delay, as
    the observables applied it, replaced by another ionosphere model's (`iono`, iono_models):
    the CODE global map (gnss_atmos.ionex_path) while one covers the moment, and the models
    whose coefficients the satellites broadcast. With Galileo HAS corrections in a
    nav_decode payload file, each of those is also solved from the measurements HAS corrects,
    moved from the broadcast orbit, clock and group delay to HAS's (gnss_has; `has`), and
    likewise with WAAS's GPS corrections from SBAS L5 (gnss_sbas; `sbas`)."""

    TTL_S = 15.0
    # GuoWang's batch solve (gnss_pvt.batch_solve): the window, and how far the GNSS solution may
    # move across it before the receiver is taken as not stationary.
    GW_BATCH_S = 600.0
    STATIC_SPREAD_M = 15.0
    # Position.smooth: each solution's exponential average for a receiver taken as fixed, its time
    # constant; a fix farther than the gate (or 5 sigma) is passed over, and the averaging counts
    # one independent fix per EMA_TCORR_S (carrier smoothing; the survey's figure).
    EMA_TAU_S = 600.0
    EMA_GATE_M = 20.0
    EMA_TCORR_S = 90.0
    MAX_AGE_S = (
        30.0  # newest row per satellite (gnss_pvt: the clock is common within it)
    )
    SMOOTH_S = 90.0
    MIN_EL_DEG = 15.0
    REF_CHIP_M = 299792458.0 / 10.23e6  # the joint state's reference chip
    # The solution fields served; lat/lon/alt/ecef are left out on purpose.
    KEEP = (
        "n_sats",
        "n_rejected",
        "d_e",
        "d_n",
        "d_u",
        "sigma_e",
        "sigma_n",
        "sigma_u",
        "resid_rms_m",
        "sigma0",
        "pdop",
        "hdop",
        "vdop",
        "n_groups",
    )

    def __init__(
        self,
        obs_glob,
        site,
        broker,
        site_yaml=None,
        scripts=None,
        gw_table=None,
        has_glob=None,
        mobile=False,
        payload_dir=None,
    ):
        self.glob = obs_glob
        self.payload_dir = payload_dir
        self.mobile = mobile
        self.ema = {}  # id(measurement set's hist) -> {solution key: running average}
        # orbit and clock corrections: {name: corrector}, each solved in add_corrected
        self.correctors = {}
        if has_glob:
            import gnss_has
            import gnss_sbas

            self.correctors = {
                "has": gnss_has.Corrector(has_glob),
                "sbas": gnss_sbas.Corrector(has_glob),
            }
        self.gw_table = gw_table
        self.gw_nav = (
            None,
            {},
        )  # (table mtime, {prn: [(t0_gpst, t1_gpst)]} of its nav records)
        self.site = site
        self.broker = broker
        # Where the site lives and the tool that moves it, for the menu's survey notice (paths
        # only; the site itself is never served).
        self.paths = {"site_yaml": site_yaml, "scripts": scripts}
        self.lock = threading.Lock()
        self.cache = (0.0, None)
        self.hist = collections.deque(maxlen=int(3600 / self.TTL_S))
        # each ionosphere model's solutions' hours, and with HAS: {key: deque}
        self.hists = collections.defaultdict(
            lambda: collections.deque(maxlen=int(3600 / self.TTL_S))
        )
        self.gim = None  # (path, gnss_atmos.Ionex) of the newest map found
        if obs_glob and site:
            threading.Thread(target=self.find_maps, daemon=True).start()

    def find_maps(self):
        """Every 10 min, the best map for today (fetched from CDDIS when needed), loaded when it
        changes. Off the request path: a fetch can take a minute."""
        import gnss_atmos

        while True:
            try:
                path = gnss_atmos.ionex_path(time.time())
                if path and (self.gim is None or self.gim[0] != path):
                    self.gim = (path, gnss_atmos.Ionex(path))
                    log("ionosphere map %s" % os.path.basename(path))
            except Exception as e:
                log("ionosphere map unavailable (%s)" % e)
            time.sleep(600)

    def get(self):
        if not self.glob or not self.site:
            return {}
        now = time.time()
        with self.lock:
            if now - self.cache[0] >= self.TTL_S:
                try:
                    out = self.compute(now)
                except Exception as e:
                    out = {"t": now, "error": str(e)}
                self.cache = (now, out)
            return self.cache[1]

    def gw_decoded(self, m):
        """Whether the GuoWang table holds a decoded broadcast issue ("nav" record) for this
        measurement's code at its time."""
        try:
            mt = os.path.getmtime(self.gw_table)
            if mt != self.gw_nav[0]:
                spans = collections.defaultdict(list)
                for r in gw_records(read_json(self.gw_table)):
                    if r.get("source") == "nav":
                        spans[int(r["prn"])].append(
                            (float(r["t0_gpst"]), float(r["t1_gpst"]))
                        )
                self.gw_nav = (mt, spans)
        except (OSError, TypeError, ValueError, KeyError):
            return False
        t = m["t"] - 315964800.0 + 18.0  # GPS time
        return any(a <= t <= b for a, b in self.gw_nav[1].get(int(m["prn"]), ()))

    def stationary(self, now):
        """Why the receiver cannot be taken as stationary over the GuoWang batch window, or None:
        --mobile, the configured site changed inside the window, or the GNSS "All" solution
        moved more than STATIC_SPREAD_M east or north across it."""
        if self.mobile:
            return "mobile receiver"
        t0 = now - self.GW_BATCH_S
        try:
            if (
                self.paths["site_yaml"]
                and os.path.getmtime(self.paths["site_yaml"]) > t0
            ):
                return "the configured site changed in the window"
        except OSError:
            pass
        h = [p for p in self.hist if p[0] >= t0]
        if len(h) >= 4:
            for i, name in ((1, "east"), (2, "north")):
                v = [p[i] for p in h]
                if max(v) - min(v) > self.STATIC_SPREAD_M:
                    return "the GNSS solution moved %.0f m %s in the window" % (
                        max(v) - min(v),
                        name,
                    )
        return None

    def gw_batch(self, now):
        """GuoWang over the last GW_BATCH_S from the satellites with their own decoded orbit and
        clock (gnss_pvt.batch_solve), only while the receiver is stationary: {refused: why} or
        the solution's fields with n_rows, span_s, the codes used and the codes it excluded
        ({code: median residual m against the others})."""
        import gnss_pvt

        why = self.stationary(now)
        if why:
            return {"refused": why}
        rows = gnss_pvt.rows_from_obs([self.glob], now - self.GW_BATCH_S, now, "W")
        rows = [r for r in rows if self.gw_decoded(r)]
        lat, lon, alt = self.site["lat"], self.site["lon"], self.site["alt"]
        r = gnss_pvt.batch_solve(rows, lat, lon, alt, min_el_deg=self.MIN_EL_DEG)
        if r is None:
            return {
                "refused": "%d rows from %d satellites with decoded orbits: too few, too short "
                "or a degenerate geometry" % (len(rows), len({x["prn"] for x in rows}))
            }
        out = self.keep(r)
        out.update(
            n_rows=r["n_rows"],
            span_s=round(r["span_s"]),
            window_s=self.GW_BATCH_S,
            codes=sorted({x["prn"] for x in rows}),
            excluded=r["excluded"],
        )
        return out

    def add_corrected(self, out, meas, now, key):
        """out["has"], out["sbas"]: the solutions with HAS's orbits, clocks and code biases, or
        WAAS's GPS orbits and clocks, on the measurements each corrects, if any; `key` names the
        measurement set for the solutions' hours. A signal a service corrects none of (for HAS
        BeiDou and GPS L5, no bias for its pilot; for WAAS all but GPS) stays in on the
        broadcast ones ("broadcast": its groups): every signal has its own receiver clock, so it
        does not disturb the corrected ones. A signal covered in part keeps only its corrected
        satellites, since one clock across both would mix the two conventions.
        out["waiting"][name]: the satellites in view the service has corrections for ("named")
        and those of them left out because the issue the corrections name is not held yet
        ("waiting": for GPS the downloaded BRDC lags each upload), whether or not any is
        corrected."""
        lat, lon, alt = self.site["lat"], self.site["lon"], self.site["alt"]
        for name, corrector in self.correctors.items():
            try:
                cm = corrector.apply(meas, lat, lon, alt)
            except Exception as e:
                log("%s corrections not applied (%s)" % (name, e))
                continue
            if corrector.named:
                out.setdefault("waiting", {})[name] = {
                    "named": sorted(corrector.named),
                    "waiting": sorted(corrector.waiting),
                }
            if cm:
                touched = {m["group"] for m in cm}
                rest = [m for m in meas if m["group"] not in touched]
                out[name] = self.solutions(cm + rest, now, self.hists[key + "+" + name])
                out[name]["n_corrected"] = len(cm)
                out[name]["broadcast"] = sorted({m["group"] for m in rest})

    def iono_models(self, now):
        """{key: (delay_m(measurement) or None, info)} of the ionosphere models available now
        beside the Klobuchar the observables applied: the CODE map while one covers the moment
        ("map"), and the models whose coefficients the satellites broadcast, from the
        decoders' payload files (gnss_atmos.decoded_iono): Galileo's NeQuick-G ("gal"),
        BeiDou's BDGIM ("bdgim") and BeiDou's Klobuchar ("bds"). A model's info: its label, the
        coefficients' signal and decode time, or the map's product."""
        import gnss_atmos

        lat, lon, alt = self.site["lat"], self.site["lon"], self.site["alt"]
        models = {}
        g = self.gim
        if g is not None and g[1].t0 <= now <= g[1].t1:
            models["map"] = (
                lambda m: g[1].slant_delay_m(
                    m["t"], lat, lon, m["el"], m["az"], m["f_hz"]
                ),
                {"label": "IGS map (CODE)", "product": os.path.basename(g[0])},
            )
        dec = gnss_atmos.decoded_iono(self.payload_dir) if self.payload_dir else {}
        if "gal" in dec:
            try:
                import gnss_nequick

                ai = dec["gal"]["c"]
                models["gal"] = (
                    lambda m: gnss_nequick.slant_delay_m(
                        ai,
                        m["t"],
                        lat,
                        lon,
                        alt,
                        m["el"],
                        m["az"],
                        gnss_nequick.orbit_height_m(m["sys"], int(m["prn"])),
                        m["f_hz"],
                    ),
                    dict(
                        label="NeQuick-G (Galileo)",
                        src=dec["gal"]["src"],
                        t_coef=dec["gal"]["t"],
                    ),
                )
            except Exception as e:  # the module or its data missing
                if not getattr(self, "_nequick_warned", False):
                    log("NeQuick-G unavailable (%s)" % e)
                    self._nequick_warned = True
        if "bdgim" in dec:
            al = dec["bdgim"]["c"]
            models["bdgim"] = (
                lambda m: gnss_atmos.bdgim_delay_m(
                    al, lat, lon, m["el"], m["az"], m["t"], m["f_hz"]
                ),
                dict(
                    label="BDGIM (BeiDou)",
                    src=dec["bdgim"]["src"],
                    t_coef=dec["bdgim"]["t"],
                ),
            )
        if "bds" in dec:
            c = dec["bds"]["c"]

            def bds(m, c=c):
                sow = (m["t"] - 315964800 + 18 - 14) % 604800  # BDT time of week
                return gnss_atmos.klobuchar_bds_delay_m(
                    c[:4], c[4:], lat, lon, m["el"], m["az"], sow, m["f_hz"]
                )

            models["bds"] = (
                bds,
                dict(
                    label="Klobuchar (BeiDou)",
                    src=dec["bds"]["src"],
                    t_coef=dec["bds"]["t"],
                ),
            )
        return models

    def compare_iono(self, sets):
        """Each model's slant delays against the map's on the same measurements, the map being
        the reference: "vs_map" {median_m, rms_m, n} of model - map at each signal's own
        frequency."""
        ref = {
            (s["key"], s["signal"]): s.get("iono_dm")
            for s in (sets.get("map") or {}).get("sats", [])
        }
        for key, sol in sets.items():
            if key == "map":
                continue
            d = [
                s["iono_dm"] - ref[(s["key"], s["signal"])]
                for s in sol.get("sats", [])
                if s.get("iono_dm") is not None
                and ref.get((s["key"], s["signal"])) is not None
            ]
            if d:
                d.sort()
                sol["vs_map"] = {
                    "median_m": round(d[len(d) // 2], 2),
                    "rms_m": round((sum(x * x for x in d) / len(d)) ** 0.5, 2),
                    "n": len(d),
                }

    def keep(self, r):
        if not r:
            return None
        return {
            k: round(r[k], 3) if isinstance(r[k], float) else r[k]
            for k in self.KEEP
            if k in r
        }

    def compute(self, now):
        import gnss_atmos
        import gnss_pvt

        lat, lon, alt = self.site["lat"], self.site["lon"], self.site["alt"]
        meas = gnss_pvt.measurements_from_obs(
            [self.glob], self.MAX_AGE_S, now, smooth_s=self.SMOOTH_S
        )
        # A code the batch excludes (its clock off through the window) is left out of the
        # instantaneous GuoWang fit too, which has too few satellites to find it.
        gwb = self.gw_batch(now)
        drop = set(gwb.get("excluded") or ())
        meas = [
            m
            for m in meas
            if m["sys"] != "W" or (self.gw_decoded(m) and int(m["prn"]) not in drop)
        ]
        out = self.solutions(meas, now, self.hist)
        ic = gnss_atmos.iono_params([], write=False)
        out["iono"] = {}
        for key, (fn, info) in self.iono_models(now).items():
            corr = []
            for m in meas:
                if not ic or not m.get("f_hz"):
                    continue
                d = fn(m)
                if d is None:
                    continue
                tow = (m["t"] - 315964800 + 18) % 604800  # GPS time of week
                ik = gnss_atmos.klobuchar_delay_m(
                    ic["alpha"], ic["beta"], lat, lon, m["el"], m["az"], tow, m["f_hz"]
                )
                corr.append(dict(m, resid_m=m["resid_m"] - (d - ik), iono_dm=d - ik))
            if corr:
                sol = self.solutions(corr, now, self.hists[key])
                sol.update(info)
                self.add_corrected(sol, corr, now, key)
                out["iono"][key] = sol
        self.compare_iono(out["iono"])
        self.add_corrected(out, meas, now, "klob")
        out["gw_batch"] = gwb
        joint = {}
        if self.broker:
            try:
                for k, v in (
                    (get_json(self.broker + "/get_joint", 2).get("trk") or {}).get(
                        "sats"
                    )
                    or {}
                ).items():
                    joint[k] = {
                        "b_m": round(v["b"] * self.REF_CHIP_M, 2),
                        "sigma_m": round(v["sigma"] * self.REF_CHIP_M, 2),
                        "n": v.get("n"),
                        "age_s": v.get("age_s"),
                    }
            except Exception:
                pass
        out.update(
            t=now,
            n_meas=len(meas),
            smooth_s=self.SMOOTH_S,
            max_age_s=self.MAX_AGE_S,
            min_el_deg=self.MIN_EL_DEG,
            joint=joint,
            ttl_s=self.TTL_S,
            paths=self.paths,
        )
        return out

    def solutions(self, meas, now, hist):
        """One measurement set's array, per-constellation and per-signal solutions, each
        satellite's post-fit residual against the array, and the array's hour of offsets.
        """
        import gnss_pvt

        lat, lon, alt = self.site["lat"], self.site["lon"], self.site["alt"]

        def solve(ms):
            return gnss_pvt.solve(ms, lat, lon, alt, min_el_deg=self.MIN_EL_DEG)

        array = [m for m in meas if m["sys"] != "W"]
        whole = solve(array)
        by_sys = {}
        for s in sorted({m["sys"] for m in array}):
            by_sys[s] = self.keep(
                solve([m for m in array if m["sys"] == s])["combined"]
            )
        sats = []
        for m, p in zip(array, gnss_pvt.post_fit_m(array, whole)):
            sats.append(
                {
                    "key": "%s%02d" % (m["sys"], int(m["prn"])),
                    "signal": m["group"],
                    "el": round(m["el"], 1),
                    "post_m": (
                        None if p is None or m["el"] < self.MIN_EL_DEG else round(p, 2)
                    ),
                    "sd_m": None if m.get("sd_m") is None else round(m["sd_m"], 2),
                    "n": m.get("n"),
                    "method": m.get("method"),
                    "iono_dm": (
                        None if m.get("iono_dm") is None else round(m["iono_dm"], 2)
                    ),
                    "has_m": None if m.get("has_m") is None else round(m["has_m"], 2),
                    "sbas_m": (
                        None if m.get("sbas_m") is None else round(m["sbas_m"], 2)
                    ),
                }
            )
        all_ = self.keep(whole["combined"])
        if all_:
            hist.append([round(now, 1), all_["d_e"], all_["d_n"], all_["d_u"]])
        out = {
            "all": all_,
            "by_sys": by_sys,
            "by_signal": {g: self.keep(r) for g, r in solve(meas)["groups"].items()},
            "sats": sats,
            "hist": list(hist),
        }
        self.smooth(out, self.ema.setdefault(id(hist), {}), now)
        return out

    def smooth(self, out, st, now):
        """out["ema"]: each solution of this measurement set averaged exponentially over
        EMA_TAU_S, keyed as the menu keys them ("all", "sys:G", "sig:gps_l5"), for a receiver
        taken as fixed; nothing under --mobile. A fix more than max(EMA_GATE_M, 5 sigma) from
        the average is passed over, and the fourth in a row re-seeds it (the antenna moved). A
        solution missing this cycle is held for EMA_TAU_S ("held_s"), so a spell with no
        geometry leaves the average in place. Until the exponential weight is the larger, each fix
        weighs as in a plain mean, so the first one does not linger. The sigmas are each fix's,
        scaled by the independent fixes the average spans: one per EMA_TCORR_S of carrier
        smoothing, as the survey takes it. Moving the configured site restarts this server
        (gnss_set_site), and with it every average."""
        if self.mobile:
            return
        sols = {"all": out["all"]}
        sols.update({"sys:" + k: v for k, v in out["by_sys"].items()})
        sols.update({"sig:" + k: v for k, v in out["by_signal"].items()})
        ema = {}
        for k in set(sols) | set(st):
            r, e = sols.get(k), st.get(k)
            if r:
                gate = max(
                    self.EMA_GATE_M, 5.0 * math.hypot(r["sigma_e"], r["sigma_n"])
                )
                far = (
                    e is not None
                    and math.hypot(r["d_e"] - e["d_e"], r["d_n"] - e["d_n"]) > gate
                )
                if e is None or (far and e["skips"] >= 3):
                    e = st[k] = dict(r, t=now, t0=now, skips=0, n=1)
                elif far:
                    e["skips"] += 1
                else:
                    # the plain mean of the fixes until the exponential weight takes over, so the
                    # first fix's error does not linger for a time constant
                    e["n"] += 1
                    a = max(
                        1.0 - math.exp(-(now - e["t"]) / self.EMA_TAU_S), 1.0 / e["n"]
                    )
                    for f in ("d_e", "d_n", "d_u", "sigma_e", "sigma_n", "sigma_u"):
                        e[f] += a * (r[f] - e[f])
                    for f in ("n_sats", "n_rejected", "resid_rms_m", "pdop"):
                        e[f] = r.get(f)
                    e["t"], e["skips"] = now, 0
            if e is None or now - e["t"] > self.EMA_TAU_S:
                st.pop(k, None)
                continue
            span = min(now - e["t0"] + self.TTL_S, 2.0 * self.EMA_TAU_S)
            scale = math.sqrt(min(1.0, self.EMA_TCORR_S / max(span, self.EMA_TCORR_S)))
            ema[k] = {
                f: e.get(f) for f in ("n_sats", "n_rejected", "resid_rms_m", "pdop")
            }
            ema[k].update({f: round(e[f], 2) for f in ("d_e", "d_n", "d_u")})
            ema[k].update(
                {f: round(e[f] * scale, 2) for f in ("sigma_e", "sigma_n", "sigma_u")}
            )
            ema[k].update(age_s=round(now - e["t0"]), held_s=round(now - e["t"]))
        out["ema"] = ema
        out["ema_tau_s"] = self.EMA_TAU_S


class Handler(SimpleHTTPRequestHandler):
    server_version = "gnss-sky"

    def __init__(self, *a, **kw):
        super().__init__(*a, directory=WEB, **kw)

    def log_message(self, fmt, *args):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def send_json(self, doc):
        body = json.dumps(doc, separators=(",", ":")).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        app = self.server.app
        rx = app["rx"]
        if u.path == "/api/config":
            return self.send_json(
                {
                    "site": app["site"],
                    "name": app["name"],
                    "nav": app["nav"],
                    "bar_key": app["bar_key"],
                    "chains": rx.config(),
                }
            )
        if u.path == "/api/elements":
            return self.send_json(app["elements"].get())
        if u.path == "/api/horizon":
            return self.send_json(horizon(app["horizon"], app["horizon_own"]))
        if u.path == "/api/gw_passes":
            return self.send_json(app["elements"].gw_passes())
        if u.path == "/api/state":
            return self.send_json(rx.state)
        if u.path == "/api/arcs":
            return self.send_json(rx.arcs())
        if u.path == "/api/sat":
            q = parse_qs(u.query)
            cat = q.get("cat", [""])[0]
            return self.send_json(
                rx.sat(
                    q.get("key", [""])[0],
                    app["brdc"],
                    int(cat) if cat.isdigit() else None,
                )
            )
        if u.path == "/api/health":
            return self.send_json(app["health"].get())
        if u.path == "/api/position":
            return self.send_json(app["position"].get())
        if u.path == "/api/payload":
            q = parse_qs(u.query)
            return self.send_json(
                app["payload"].get(q.get("key", [""])[0], q.get("signal", [""])[0])
            )
        if u.path == "/api/bits":
            key = parse_qs(u.query).get("key", [""])[0]
            return self.send_json(app["symbols"].get(key))
        if u.path == "/api/stream":
            return self.stream(rx)
        return super().do_GET()

    def stream(self, rx):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        seq = -1
        try:
            while True:
                with rx.cond:
                    rx.cond.wait_for(lambda: rx.seq != seq, timeout=15.0)
                    seq, state = rx.seq, rx.state
                body = json.dumps(state, separators=(",", ":"))
                self.wfile.write(("data: %s\n\n" % body).encode())
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument(
        "--name", default="", help="the receiver's name, shown in the title"
    )
    ap.add_argument(
        "--site-yaml",
        help="read lat/lon/alt from this broker yaml (keeps them off the command line)",
    )
    ap.add_argument("--lat", type=float)
    ap.add_argument("--lon", type=float)
    ap.add_argument("--alt", type=float, default=0.0)
    ap.add_argument(
        "--kotekan-scripts",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."),
        help="kotekan's python/scripts (gnss/gps_beamtrack, gnss/gnss_ephemeris)",
    )
    ap.add_argument("--broker", help="broker publisher, e.g. http://localhost:12060")
    ap.add_argument(
        "--units-target",
        help="the systemd target whose services the health menu lists (default: this server's own "
        "unit's, e.g. sa.target for sa-sky.service)",
    )
    ap.add_argument("--decode-health-dir")
    ap.add_argument(
        "--discover-dir",
        help="the code discovery's output (code_discover.py --out-dir), for the health menu's "
        "New objects",
    )
    ap.add_argument(
        "--bar-key",
        choices=("auto", "on", "off"),
        default="auto",
        help="the constellations panel's pilot/data key: auto shows it when a --data-source is "
        "given (a receiver that despreads data components beside its pilots)",
    )
    ap.add_argument(
        "--nav-lights",
        choices=("auto", "on", "off"),
        default="auto",
        help="each satellite's nav-sync light and the Nav decoding layer: auto shows them when "
        "--decode-health-dir is an existing directory (a receiver that decodes its data)",
    )
    ap.add_argument("--navdec-dir", help="nav_decode's --eph-out files")
    ap.add_argument("--nav-progress-dir", help="nav_decode's --progress-file files")
    ap.add_argument("--gw-table", help="GuoWang table (gw_ephem.json)")
    ap.add_argument(
        "--mobile",
        action="store_true",
        help="the receiver moves: no solve that assumes a stationary one (GuoWang's batch)",
    )
    ap.add_argument(
        "--gw-db", help="GuoWang library (guowang_1202_db.json): each satellite's code"
    )
    ap.add_argument(
        "--gw-census",
        help="GuoWang site census (census.json): each satellite heard or silent on its "
        "newest judged pass, over the library's status",
    )
    ap.add_argument(
        "--gw-relay",
        help="GNSS ephemerides relayed by GuoWang's high-rate channel (guowang_csk.py live)",
    )
    ap.add_argument(
        "--nav-sources",
        help="glob of nav_decode env files naming each decoder's symbol endpoint",
    )
    ap.add_argument(
        "--symbols-source",
        action="append",
        help="SIGNAL=URL: another symbol endpoint for the cards (e.g. GW_1202's gw_symbols)",
    )
    ap.add_argument(
        "--csk-url", help="GuoWang's CSK despread stage (gw_csk) for its shifts"
    )
    ap.add_argument(
        "--data-source",
        action="append",
        help="CHAIN:LABEL=URL: the symbol stage despreading a chain's data component beside its "
        "pilot (e.g. gps_l5:L5-I=http://localhost:12048/l5i_symbols), shown with the pilot",
    )
    ap.add_argument(
        "--l6-url", help="the QZSS L6 CSK stage (qzss_l6), shown as an L6D/L6E chain"
    )
    ap.add_argument(
        "--pw-url",
        help="the semi-codeless P(Y) stage (pw_despread), shown as a GPS L2 P(Y) chain",
    )
    ap.add_argument("--payload-dir", help="nav_decode's --payload-file files")
    ap.add_argument(
        "--kotekan-rest",
        help="kotekan's REST server, for the health menu (e.g. http://localhost:12048)",
    )
    ap.add_argument(
        "--gw-decoded-log", help="gw_nav_table's --log of decoded subframes"
    )
    ap.add_argument("--csk-log-dir", help="guowang_csk.py live's --log-dir")
    ap.add_argument("--cs-tle", help="CentiSpace-1 elements (bladerf/cs/cs05.tle)")
    ap.add_argument("--cs-db", help="CentiSpace-1 codes (bladerf/cs/cs_db.json)")
    ap.add_argument(
        "--oddballs",
        default=os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "oddballs.json"
        ),
        help="satellites to mark as exceptions in their constellation",
    )
    ap.add_argument(
        "--obs-glob",
        help="observables logs (<chain>_YYYYMMDD.jsonl) to fill the lock history at start",
    )
    ap.add_argument(
        "--history-file",
        default=os.path.expanduser("~/.cache/gnss-sky/history.json"),
        help="lock history kept across restarts ('' for none)",
    )
    ap.add_argument(
        "--brdc-glob",
        default=os.path.expanduser("~/.cache/kotekan_gps/BRDC*_MN.rnx.gz"),
        help="cached broadcast ephemeris files (read only)",
    )
    ap.add_argument(
        "--horizon",
        help="the measured horizon (fixtures/horizon/horizon_YYYYMMDD.json): "
        "its set masks and the received level near them, drawn on the sky",
    )
    ap.add_argument(
        "--horizon-own",
        help="this receiver's source in --horizon (site, chord): "
        "its mask shades the ground",
    )
    args = ap.parse_args()

    sys.path.insert(0, os.path.join(args.kotekan_scripts, "gnss"))
    sys.path.insert(0, os.path.join(args.kotekan_scripts, "gnss", "guowang"))
    if args.history_file:
        os.makedirs(os.path.dirname(args.history_file), exist_ok=True)
    if args.site_yaml:
        lat, lon, alt = read_site(args.site_yaml)
    elif args.lat is not None and args.lon is not None:
        lat, lon, alt = args.lat, args.lon, args.alt
    else:
        lat = lon = alt = None  # the browser picks a site (demo mode)

    rx = Receiver(args)
    brdc = Brdc(args.brdc_glob)
    rx.brdc = brdc
    threading.Thread(target=rx.run, daemon=True).start()
    elements = Elements(
        args.gw_table,
        args.gw_db,
        args.cs_tle,
        args.cs_db,
        args.oddballs,
        os.path.dirname(args.history_file) if args.history_file else None,
        args.gw_census,
    )
    threading.Thread(target=elements.get, daemon=True).start()
    srv = ThreadingHTTPServer((args.bind, args.port), Handler)
    srv.daemon_threads = True
    srv.app = {
        "site": None if lat is None else {"lat": lat, "lon": lon, "alt": alt},
        "name": args.name,
        "horizon": args.horizon,
        "horizon_own": args.horizon_own,
        "nav": args.nav_lights == "on"
        or (
            args.nav_lights == "auto"
            and bool(args.decode_health_dir)
            and os.path.isdir(args.decode_health_dir)
        ),
        "bar_key": args.bar_key == "on"
        or (args.bar_key == "auto" and bool(args.data_source)),
        "rx": rx,
        "elements": elements,
        "brdc": brdc,
        "symbols": Symbols(args.nav_sources, args.symbols_source, args.csk_url),
        "payload": Payload(args.payload_dir, args.gw_decoded_log, args.csk_log_dir),
        "health": Health(
            args.kotekan_rest,
            args.broker.rstrip("/") if args.broker else None,
            args.units_target,
            args.discover_dir,
        ),
        "position": Position(
            args.obs_glob,
            None if lat is None else {"lat": lat, "lon": lon, "alt": alt},
            args.broker.rstrip("/") if args.broker else None,
            site_yaml=args.site_yaml,
            scripts=args.kotekan_scripts,
            gw_table=args.gw_table,
            has_glob=(
                os.path.join(args.payload_dir, "nav_payload_*.json")
                if args.payload_dir
                else None
            ),
            payload_dir=args.payload_dir,
            mobile=args.mobile,
        ),
    }
    log("serving %s on :%d" % (WEB, args.port))
    srv.serve_forever()


if __name__ == "__main__":
    main()
