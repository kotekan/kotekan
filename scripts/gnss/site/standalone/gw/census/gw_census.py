#!/usr/bin/env python3
"""Site GuoWang transmission census (builds/gwcensus/SPEC.md): every GuoWang object's every pass
over the site antenna, judged from the logs the site already writes, and each satellite's state
(unknown, candidate, transmitting, silent, gone) with timestamped events and proposals for the
library fold.

    gw_census.py [--out-dir DIR | --dry-run] [--now ISO] [--start ISO]
                 [--replay-from ISO [--replay-until ISO] [--replay-step S]] [--apply-implied]

One run (the sa-gw-census timer, every 10 min) reads the new lines of the site's gw_1202
observables, the broker's search lines and kotekan's search detections, snapshots the GuoWang
table (each PRN's owner) and the pass feed's state (decoded issues, full-pass clock terms), reads
the peers' inbox (CHORD crossings, gx10 code days, the site's code discoveries), then judges every pass that set in
[last_done, now - 5 min] and no later than every source has been read:

    site/ledger_YYYYMMDD.jsonl            one line per pass (gzipped the next day)
    census.json                           per-satellite state and the measured thresholds
    events.jsonl                          starts, stops, code and theta events, flags
    proposals/proposals_YYYYMMDD.jsonl    library changes for guowang_census_fold.py
    digest.log                            one line per UTC day
    site/state/                           reader offsets, buffers, state

--dry-run writes under builds/gwcensus/dryrun/ only. The implied list is written only with
--apply-implied (never in a dry run or a replay); otherwise its plan goes to
proposals/gw_implied_next.json. Reads only; never prints the site.
"""
import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import census_cover as K  # noqa: E402
import census_inputs as I  # noqa: E402
import census_state as S  # noqa: E402
import implied_writer as W  # noqa: E402
from census_inputs import iso, parse_iso  # noqa: E402

G = K.G
GW = "/home/kvand/gnss/builds/gwcensus"
DRYRUN = os.path.join(GW, "dryrun")
RUN = "/home/kvand/gnss/standalone/run"
FINAL_S = 300.0  # a pass is judged 5 min after it sets
LOOKBACK_S = 45 * 60.0  # passes last under 25 min: the grid starts this far before the window
KEEP_BUF_S = LOOKBACK_S + K.SKY_S + 900.0  # rows, search lines and detections kept behind the window
MAX_SPAN_S = 6 * 3600.0  # one run judges at most this much (catching up after an outage)
OWN_KEEP_S = 6 * 3600.0
PREV_SLACK_S = 6 * 3600.0  # the set before an object's newest is looked for this far beyond STALE_S (the fetch is 2-hourly)
SCHEMA = "gw-census/1"
LEDGER_V = 1
GATE_TAG = {"declared": "decl", "presumed": "pres", "learned": "learn"}
# A learned gate reaches the library only after it has stood this long without a track south of it
# (12-09: DIGUI-166's gate, learned at 12:00Z, was cleared by a 48.5 N track at 13:50Z); a cleared
# gate that was proposed is withdrawn (gate_withdrawn).
GATE_STABLE_S = 7 * 86400.0
GATE_SWITCH_MIN = 2  # switch latitudes (gate_crossing edges) before a gate is learned
# theta proposals wait until the site's theta convention matches the library's: the median of
# (site theta - library theta) over THETA_POP_MIN satellites within THETA_POP_TOL_US of 0. 12-09:
# median +2.5 us over 91 passes, -59.7..+382.3 us, 11 within 1 us: the check fails, nothing proposed.
THETA_POP_MIN = 10
THETA_POP_TOL_US = 1.0
PROVISIONAL_RE = re.compile(r"\bOBJECT\b")  # catalogue placeholder names ('GUOWANG-30 OBJECT C')
# A track is its sender's whose position a broadcast issue decoded during it puts this close (gw_nav_table's
# MATCH_M; 6146 of 6208 consistent issues 12-09..12-13 lay within 2 km of their sender, the rest were stale sets).
ATTRIB_M = 20e3
SLOT_RULE_TIMEOUT_S = 240  # the slot rule takes 0.6 s (12-09); the unit's TimeoutStartSec is 600


def hms(u):
    return time.strftime("%H:%M:%S", time.gmtime(u))


def short(u):
    return time.strftime("%m-%dT%H:%MZ", time.gmtime(u))


def moved(s):
    """True while the satellite's newest element set lies over MOVED_KM from the set before it
    (Census.element_history)."""
    e = s.get("elem") or {}
    return e.get("km") is not None and e["km"] > K.MOVED_KM


def day_of(u):
    return time.strftime("%Y%m%d", time.gmtime(u))


def rnd(x, n=1):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


def plain(o):
    """json default: numpy scalars and arrays."""
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def dumps(o):
    return json.dumps(o, separators=(",", ":"), default=plain)


def append_lines(path, objs):
    if not objs:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as fh:
        fh.write("".join(dumps(o) + "\n" for o in objs))


def write_json(path, obj, indent=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = os.path.join(os.path.dirname(path), "." + os.path.basename(path) + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=indent, separators=None if indent else (",", ":"), sort_keys=True, default=plain)
    os.replace(tmp, path)


def proposal_id(kind, sat, key):
    return "p-" + hashlib.sha1(json.dumps([kind, sat, key], sort_keys=True, default=plain).encode()).hexdigest()[:12]


def ledger_line(cat, n, t, L, p, r, tr, thr, elem, mates, th, th_lib):
    """One pass's ledger line (site/ledger_YYYYMMDD.jsonl, SPEC.md 2.7), null and default fields
    left out. rise is the time of day (the pass ends at set, under 25 min later)."""
    k = int(np.argmax(L["el"]))
    line = dict(v=LEDGER_V, cat=cat, sat=n, rise=hms(t[0]), set=iso(t[-1]), el=rnd(L["el"][k]), az=int(round(L["az"][k])),
                lat=[rnd(L["lat"].min()), rnd(L["lat"].max())], csep=rnd(L["sep"].min()), code=p["code"],
                cs=None if p["cs"] == "none" else p["cs"], mates=(mates or None) if r["out"] in ("C", "W", "G", "U") else None,
                own_s=int(r["own_s"]) or None, exp=rnd(r["exp"]), thr=rnd(thr), cov_s=int(r["cov_s"]) or None, out=r["out"],
                why=r["why"], acq=None, nav=len(p["nav"]) or None, th=None, dth=None, gate=GATE_TAG.get((p["gate"] or {}).get("kind")),
                elem=elem[14:27] if elem.startswith("gp_hulianwang_") else elem)
    if tr or p["dets"] or p["foreign"] or p.get("weak"):
        acq = {}
        if tr:
            acq.update(t0=hms(tr["t0"]), t1=hms(tr["t1"]), cn0=tr["cn0"], dres=tr["dres"])
        if p["dets"]:
            acq["snr"] = round(max(x[1] for x in p["dets"]), 1)
        elif p.get("weak"):
            acq["weak"] = round(p["weak"], 1)
        if p["foreign"]:
            acq["snd"] = sorted({f["prn"] for f in p["foreign"]})
        line["acq"] = acq
    if th is not None:
        line["th"], line["dth"] = round(th, 3), (round(th - th_lib, 3) if th_lib is not None else None)
    return {key: v for key, v in line.items() if v is not None}


def object_name(sat, renamed):
    n = sat.name.replace("HULIANWANG", "").strip()
    return renamed.get(n, n)


def codes(lib, implied, slots, names):
    """{name: (g2 or None, cs)} for every name, and the PRN holders: all (library, implied and
    slot-predicted codes) and tabled (library and implied: the satellites in the site's table)."""
    code = {}
    imp = implied.get("satellites") or {}
    for n in names:
        e = lib.get(n) or {}
        sl = slots.get(n) or {}
        if e.get("g2_phase") is not None:
            code[n] = (int(e["g2_phase"]), "lib")
        elif (imp.get(n) or {}).get("g2_phase") is not None:
            code[n] = (int(imp[n]["g2_phase"]), "implied")
        elif sl.get("status") in ("predicted", "forced") and sl.get("g2") is not None:
            code[n] = (int(sl["g2"]), "slot_pred")
        elif sl.get("status") == "bounded":
            code[n] = (None, "slot_bounded")
        else:
            code[n] = (None, "none")
    holders, tabled = {}, {}
    for n, (g2, cs) in code.items():
        if g2 is None:
            continue
        holders.setdefault(g2 + 1, []).append(n)
        if cs in ("lib", "implied"):
            tabled.setdefault(g2 + 1, []).append(n)
    return code, holders, tabled


class Census:
    def __init__(self, a):
        self.a = a
        self.sd = os.path.join(a.out_dir, "site", "state")
        st = I.read_json(os.path.join(self.sd, "census_state.json"), {}) or {}
        self.fresh = not st
        self.st = st
        rd = st.get("readers", {})
        replay = a.replay_from is not None and not rd
        self.obs = I.ObsReader(a.obs_dir, rd.get("obs"), start_t=None if rd.get("obs") else a.start_t - KEEP_BUF_S)
        self.broker = I.BrokerReader(a.broker_log, rd.get("broker"), from_start=replay)
        self.kot = I.KotekanReader(a.kotekan_log, a.frame0_log, rd.get("kotekan"), from_start=replay)
        G.elements_at = self.elements_at  # attribution (gw_pass_fit.satellite_passes) on the census's element sets
        self.chord = I.Inbox(a.chord_inbox, "chord_crossings_*.jsonl", rd.get("chord"))
        self.gx10 = I.Inbox(a.gx10_inbox, "gx10_codes_*.jsonl", rd.get("gx10"))
        self.site_disc = I.Inbox(a.site_discover_inbox, "site_discover_*.jsonl", rd.get("site_discover"))
        for k, v in dict(last_done=a.start_t, u_done=a.start_t, eta_done=a.start_t, sats={}, own={"cov": [], "seg": {}},
                         issues=[], priors={}, navth=[], foreign=[], chord_pending=[], chord_seen=[], chord_held=[],
                         proposed={}, daily={}, flags={}).items():
            st.setdefault(k, v)
        self.model = S.Model(st.get("model"))
        self.buf = self.load_buf()
        self.elem_cache = {}
        self.log = getattr(a, "log", None) or (lambda m: None)

    # ------------------------------------------------------------------ state
    def load_buf(self):
        p = os.path.join(self.sd, "buffer.npz")
        b = dict(rows=I.empty_rows(), alive=np.zeros(0), dets=np.zeros((0, 4)), hb=np.zeros(0), srch=np.zeros((0, 2)))
        if os.path.exists(p):
            with np.load(p) as z:
                b["rows"] = {k: z["r_" + k] for k in I.OBS_KEYS}
                b["alive"], b["dets"] = z["alive"], z["dets"]
                if "hb" in z.files:
                    b["hb"], b["srch"] = z["hb"], z["srch"].reshape(-1, 2)
        return b

    def save(self):
        os.makedirs(self.sd, exist_ok=True)
        self.st["readers"] = dict(obs=self.obs.state(), broker=self.broker.state(), kotekan=self.kot.state(),
                                  chord=self.chord.state(), gx10=self.gx10.state(), site_discover=self.site_disc.state())
        self.st["model"] = self.model.state()
        write_json(os.path.join(self.sd, "census_state.json"), self.st)
        tmp = os.path.join(self.sd, ".buffer.npz")
        with open(tmp, "wb") as fh:
            np.savez(fh, alive=self.buf["alive"], dets=self.buf["dets"], hb=self.buf["hb"], srch=self.buf["srch"],
                     **{"r_" + k: v for k, v in self.buf["rows"].items()})
        os.replace(tmp, os.path.join(self.sd, "buffer.npz"))

    def event(self, now, kind, sat=None, **kw):
        e = S.event(kind, now, sat, **kw)
        self.events.append(e)
        if kind in ("start", "stop", "new_code", "code_change", "theta_jump"):
            self.count(now, kind)
        return e

    def count(self, t, key):
        d = self.st["daily"].setdefault(day_of(t), {})
        d[key] = d.get(key, 0) + 1

    def propose(self, now, kind, sat, cat, key, fields, evidence, basis):
        """A proposal line for the fold (gw-census-proposal/1); one per (kind, sat, key). An object
        still under a catalogue placeholder name gets no new_entry (it waits for its name)."""
        if kind == "new_entry" and PROVISIONAL_RE.search(sat):
            key2 = "provisional|%s" % sat
            if key2 not in self.st["flags"]:
                self.st["flags"][key2] = now
                self.event(now, "provisional_name_held", sat, catnum=cat, note="no new_entry until the object is named")
            return None
        pid = proposal_id(kind, sat, key)
        if pid in self.st["proposed"]:
            return pid
        self.st["proposed"][pid] = now
        p = dict(schema="gw-census-proposal/1", id=pid, made_utc=iso(now), kind=kind, sat=sat, catnum=cat)
        p.update(fields)
        p.update(evidence=[str(x) for x in evidence][-8:], basis=basis[:300])
        self.props.append(p)
        return pid

    # ------------------------------------------------------------------ inputs
    def load_elements(self, path):
        if path not in self.elem_cache:
            import guowang_passes as gp

            if len(self.elem_cache) >= 2:
                self.elem_cache.pop(next(iter(self.elem_cache)))
            self.elem_cache[path] = {int(s.model.satnum): s for s in gp.read_omm(path, G.ts(), name_filter="")}
        return self.elem_cache[path]

    def elements(self, t):
        """(path, {catnum: EarthSatellite}): the newest OMM set fetched at or before t in either cache."""
        path = I.elements_path(t, self.a.omm_dir, self.a.vm_omm_dir)
        if path is None:
            raise SystemExit("no OMM set at or before %s in %s or %s" % (iso(t), self.a.omm_dir, self.a.vm_omm_dir))
        return path, self.load_elements(path)

    def elements_at(self, t_unix, omm_dir=None):
        """gw_pass_fit.elements_at's contract on the census's sets (both caches): ({catnum: sat},
        path); the oldest set when none was fetched before t_unix."""
        path = I.elements_path(t_unix, self.a.omm_dir, self.a.vm_omm_dir)
        if path is None:
            sets = I.omm_sets(self.a.omm_dir, self.a.vm_omm_dir)
            if not sets:
                raise SystemExit("no OMM set in %s or %s" % (self.a.omm_dir, self.a.vm_omm_dir))
            path = sets[0][1]
        return self.load_elements(path), path

    def read_logs(self, now):
        a, b = self.a, self.buf
        rows, h_obs = self.obs.read(now, a.max_read)
        b["rows"] = I.concat_rows(b["rows"], rows)
        b["hb"] = np.unique(np.concatenate([b["hb"], self.obs.hb]))
        alive, h_br = self.broker.read(now, a.max_read)
        b["alive"] = np.unique(np.concatenate([b["alive"], alive]))
        dets, h_kt = self.kot.read(now, a.max_read)
        if self.kot.undated:
            self.log("kotekan log: a gw_search detection with no frame0 (record epoch / F-engine sample 0): held")
        b["dets"] = np.concatenate([b["dets"], dets])
        b["srch"] = I.merge_segments(np.concatenate([b["srch"], self.kot.srch]))
        return min(h_obs, h_br, h_kt)

    def snapshots(self, now):
        """The table's PRN owners and nav records, and the pass feed's issues and full-pass priors.
        The newest table snapshot rules from its creation - 600 s on (its records span -600 s to
        +3 h); earlier times keep the older snapshots'."""
        snap = I.ephem_snapshot(self.a.ephem)
        own = self.st["own"]
        if snap and snap[0] <= now and snap[0] > own.get("created", 0):
            created, recs = snap
            c0 = created - 600.0
            own["cov"] = [[x0, min(x1, c0)] for x0, x1 in own["cov"] if x0 < c0]
            seg = {}
            for prn, ss in own["seg"].items():
                kept = [[x0, min(x1, c0), n] for x0, x1, n in ss if x0 < c0]
                if kept:
                    seg[prn] = kept
            for r in recs:
                seg.setdefault(str(r["prn"]), []).append([r["t0"], r["t1"], r["name"]])
                if r["nav"]:
                    self.st["navth"].append([r["catnum"], r["toe"], r["theta_us"]])
            own["cov"].append([c0, max([r["t1"] for r in recs] + [created])])
            own["seg"], own["created"] = seg, created
        cut = now - OWN_KEEP_S
        own["cov"] = [c for c in own["cov"] if c[1] >= cut]
        own["seg"] = {p: v for p, v in ((p, [x for x in v if x[1] >= cut]) for p, v in own["seg"].items()) if v}
        nav = {(c, round(t)): [c, t, th] for c, t, th in self.st["navth"] if t >= cut}
        self.st["navth"] = sorted(nav.values())
        issues, priors, rx_const = I.live_state(self.a.live_state)
        seen = {(c, round(t)) for c, t, _p in self.st["issues"]}
        self.st["issues"] = [x for x in self.st["issues"] if x[1] >= cut] + [
            [c, t, p] for c, t, p in issues if (c, round(t)) not in seen and t <= now]
        self.fold_priors(now, priors, rx_const)

    def fold_priors(self, now, priors, rx_const):
        """Keep the pass feed's full-pass priors, each as [t_end, clk_off against the library's
        theta, rx_const]. A prior carries the theta_lib it was fitted against (th_lib; 0 for a
        satellite without one): against a library theta it is shifted onto it, and for a coded
        satellite without one it gives the first theta, proposed once."""
        for cat, q in priors.items():
            if q.get("t_end", 1e18) > now or rx_const is None:
                continue
            clk = q["clk_off_us"]
            if "th_lib" in q:
                e = self.lib.get(q.get("name")) or {}
                if e.get("theta_us") is None:
                    if e.get("g2_phase") is not None:
                        self.first_theta(now, q["name"], int(cat), q["th_lib"] + clk - rx_const, q["t_end"])
                    continue
                clk = float((clk + q["th_lib"] - e["theta_us"] + 1000.0) % 2000.0 - 1000.0)
            lst = self.st["priors"].setdefault(str(cat), [])
            if not any(abs(x[0] - q["t_end"]) < 1 for x in lst):
                lst.append([q["t_end"], clk, rx_const])
                del lst[:-6]

    def first_theta(self, now, n, cat, th, t_end):
        """A theta proposal for a coded satellite the library has no theta for, from one full-pass
        fit (theta modulo the 2 ms frame, rx_const out): it replaces theta_unknown_us, and the fold
        applies it as the entry's first."""
        if proposal_id("theta", n, "first") in self.st["proposed"]:
            return
        th = round(float((th + 1000.0) % 2000.0 - 1000.0), 3)
        self.propose(now, "theta", n, cat, "first", dict(
            theta_us=th, measured_utc=iso(t_end), orbit="tle",
            source="site census: full-pass fit to %s (gw_pass_feed prior, rx_const out)" % short(t_end),
            note="first theta: the library had none"),
            ["site theta %.3f us, pass to %s" % (th, short(t_end))], "site census first theta")
        self.event(now, "first_theta", n, theta_us=th, utc=iso(t_end))

    def owner_grid(self, prn, t, geo, tabled, cat_of):
        """Per grid sample: the satellite holding prn in the table ('' if none). Where no table
        snapshot covers a sample, the table's rule (one_per_prn with the site table's zenith
        boresight): the holder highest in the sky."""
        own = self.st["own"]
        names = np.array([""] * len(t), dtype=object)
        known = np.zeros(len(t), bool)
        for c0, c1 in own["cov"]:
            known |= (t >= c0) & (t <= c1)
        for x0, x1, n in own["seg"].get(str(prn), []):
            names[(t >= x0) & (t <= x1)] = n
        if (~known).any():
            best = np.full(len(t), -1e9)
            geo_names = np.array([""] * len(t), dtype=object)
            for n in tabled.get(prn, ()):
                L = geo.get(cat_of.get(n))
                if L is None:
                    continue
                m = (L["el"] >= 0.0) & (L["el"] > best)
                best[m], geo_names[m] = L["el"][m], n
            names[~known] = geo_names[~known]
        return names

    # ------------------------------------------------------------------ attribution
    def attribute(self, t_lo, t_hi, holders, sats, cat_of, geo, gt, now):
        """{name: [rows]}: each PRN's locked rows in [t_lo, t_hi] given to its holders by Doppler
        (gw_pass_fit.satellite_passes); rows matching no holder, in runs of TRACK_MIN_S that ended
        since u_done, go to the sender the broadcast issues decoded during them name, else are tested
        against every object in the sky by Doppler (foreign)."""
        R_all = self.buf["rows"]
        out = {}
        dec = I.decoded_window(os.path.join(self.a.run_dir, "gw", "decoded.jsonl"), t_lo, t_hi)
        m = (R_all["t"] >= t_lo) & (R_all["t"] <= t_hi) & ~np.isin(R_all["prn"], I.PROBE_PRNS)
        for prn in np.unique(R_all["prn"][m]):
            R = I.select_rows(R_all, m & (R_all["prn"] == prn))
            o = np.argsort(R["t"], kind="stable")
            R = {k: v[o] for k, v in R.items()}
            idx_all = np.arange(len(R["t"]))
            used = np.zeros(len(idx_all), bool)
            cands = [(n, {"catnum": cat_of[n]}) for n in holders.get(int(prn), ()) if cat_of.get(n) in sats]
            for gidx in np.split(idx_all, np.where(np.diff(R["t"]) > G.PASS_GAP_S)[0] + 1):
                if not cands or not len(gidx):
                    continue
                for name, _e, _sat, _omm, idx in G.satellite_passes(R, gidx, cands, R["t"]):
                    used[idx] = True
                    out.setdefault(name, []).append(dict(prn=int(prn), t=R["t"][idx], cn0=R["cn0_prompt_dbhz"][idx],
                                                         dop=R["dop_rec_hz"][idx]))
            for name, idx in self.foreign(int(prn), R, ~used, sats, cat_of, geo, gt, now, dec.get(int(prn), []),
                                          holders.get(int(prn), ())):
                out.setdefault(name, []).append(dict(prn=int(prn), t=R["t"][idx], cn0=R["cn0_prompt_dbhz"][idx],
                                                     dop=R["dop_rec_hz"][idx]))
        return out

    def issue_senders(self, lines, t0, t1, sats, name_of, geo, gt):
        """{name: n issues} of the catalogue objects that the broadcast issues among lines (one code's
        decoded subframes) whose pages were all decoded in [t0, t1] put within ATTRIB_M of where
        they say they are (either shell). Fill pages carry no orbit; a mis-dated issue (toe outside
        the window) is skipped."""
        import guowang1202_nav as gn
        import guowang_passes as gp
        from skyfield.framelib import itrs

        eph = gn.Ephemeris(shell=50)
        for tu, page, sow, bits in lines:
            if t0 <= tu <= t1 and not G.is_fill((bits, page)):
                eph.add(gn.Subframe(0, 1, page, sow, bits))
        out = {}
        for toe in sorted(eph.pages):
            if not eph.complete(toe):
                continue
            w = eph.words(toe)
            u = G.gpst_bdt(int(w["week"]), toe) - G.GPS_UTC + G.GPS_EPOCH
            if not t0 - 900.0 <= u <= t1 + 900.0:
                continue
            P = [gn.Ephemeris(shell=sh).position(w, toe) for sh in gn.SHELL]
            k = int(np.clip(np.searchsorted(gt, u), 0, len(gt) - 1))
            tt = gp.ts_unix(G.ts(), [u])
            best = None
            for cat, L in geo.items():
                if L["el"][k] < -5.0 or cat not in sats:
                    continue
                q = sats[cat].at(tt).frame_xyz(itrs).m[:, 0]
                d = min(float(np.linalg.norm(p - q)) for p in P)
                if d < ATTRIB_M and (best is None or d < best[0]):
                    best = (d, cat)
            if best is not None:
                n = name_of.get(best[1], str(best[1]))
                out[n] = out.get(n, 0) + 1
        return out

    def foreign(self, prn, R, free, sats, cat_of, geo, gt, now, lines=(), holders=()):
        """Rows of prn matching no holder by Doppler, in runs of TRACK_MIN_S that ended since u_done: a run
        goes to the sender its decoded broadcast issues name (issue_senders): returned as [(name, row
        indices)] when that is a holder of the code (its elements too far off for the Doppler match:
        DIGUI-138's 12-08 set, 0.75 s along track by 12-13), else an unexpected_sender event; a run with no
        issue is tested against every object in the sky by Doppler."""
        idx = np.where(free)[0]
        held = []
        if not len(idx):
            return held
        name_of = {c: n for n, c in cat_of.items()}
        for g in np.split(idx, np.where(np.diff(R["t"][idx]) > G.SPLIT_GAP_S)[0] + 1):
            t = R["t"][g]
            if t[-1] - t[0] < K.TRACK_MIN_S or len(g) < K.TRACK_MIN_ROWS or not self.st["u_done"] <= t[-1] < self.t_b:
                continue
            span = "%s-%s %d rows" % (short(t[0]), hms(t[-1]), len(g))
            by_issue = self.issue_senders(lines, t[0], t[-1], sats, name_of, geo, gt) if len(lines) else {}
            if by_issue:
                name = max(by_issue, key=by_issue.get)
                if name in holders:
                    held.append((name, g))
                    self.event(now, "holder_by_issue", name, prn=prn, track=span, issues=by_issue)
                    continue
                self.st["foreign"].append(dict(prn=prn, t0=float(t[0]), t1=float(t[-1]), n=int(len(g)), names=[name],
                                               by="issue"))
                self.event(now, "unexpected_sender", name, prn=prn, track=span, by="issue", issues=by_issue)
                s = self.st["sats"].get(name)
                if s is not None:
                    s["unexpected"] = (s["unexpected"] + [[float(t[0]), prn, "site"]])[-8:]
                continue
            k = int(np.clip(np.searchsorted(gt, 0.5 * (t[0] + t[-1])), 0, len(gt) - 1))
            cats = []
            for cat, L in geo.items():
                if L["el"][k] > 0:
                    pred, _el = K.doppler_pred(sats[cat], t)
                    if np.mean(np.abs(R["dop_rec_hz"][g] - pred) < G.DOP_MATCH_HZ) >= 0.5:
                        cats.append(cat)
            names = [name_of.get(c, str(c)) for c in cats]
            self.st["foreign"].append(dict(prn=prn, t0=float(t[0]), t1=float(t[-1]), n=int(len(g)), names=names))
            if len(names) == 1:
                self.event(now, "unexpected_sender", names[0], prn=prn, track=span)
                s = self.st["sats"].get(names[0])
                if s is not None:
                    s["unexpected"] = (s["unexpected"] + [[float(t[0]), prn, "site"]])[-8:]
            else:
                self.event(now, "ambiguous_track" if names else "unknown_track", None, prn=prn, sats=names or None, track=span)
        return held

    # ------------------------------------------------------------------ model
    def update_eta(self, h, acquire_snr):
        """eta from search detections against the concurrent prompt C/N0 of the same PRN."""
        R, D = self.buf["rows"], self.buf["dets"]
        lo, hi = self.st["eta_done"], h - 5.0
        if hi <= lo:
            return
        sel = D[(D[:, 0] > lo) & (D[:, 0] <= hi) & (D[:, 2] >= acquire_snr) & (D[:, 2] <= 50.0)] if len(D) else D
        for t, prn, snr, _dop in sel:
            m = (R["prn"] == int(prn)) & (np.abs(R["t"] - t) <= 3.0) & np.isfinite(R["cn0_prompt_dbhz"])
            if m.sum() >= 2:
                e = float(K.eta_of(snr, float(np.median(R["cn0_prompt_dbhz"][m]))))
                if e > 0:
                    self.model.log_eta.append(round(float(np.log10(e)), 4))
        self.st["eta_done"] = hi

    def params(self, beam_ok, now):
        sats = self.st["sats"]
        a_gw = self.model.a_gw(sats)
        sig = self.model.sigma(a_gw)
        eta = self.model.eta()
        c_det = K.c_det_db(eta)
        tt = {n: s.get("tracks", []) for n, s in sats.items()}
        p_miss, n_used = self.model.p_miss(tt, K.wilson)
        m = 1.645 * sig if sig is not None else None
        ok = beam_ok and sig is not None and a_gw is not None and not self.model.drift
        return dict(a_gw=rnd(a_gw, 2), sigma=rnd(sig, 2), m=rnd(m, 2), eta=rnd(eta, 3), n_eta=len(self.model.log_eta),
                    c_det=rnd(c_det, 2), thr=rnd(c_det + m, 2) if m is not None else None, model_ok=ok,
                    p_miss={k: float("%.3g" % v) for k, v in p_miss.items()}, n_pmiss=n_used, R=round(self.model.R(now)),
                    R_chord=self.model.r_chord(tt, K.wilson), theta_sigma_us=round(self.model.theta_sigma(), 4),
                    drift=self.model.drift)

    def drift_check(self, now, sig, beam_id):
        """model_drift: today's median of C/N0 minus the antenna shape moved from a_GW when the
        model was established on this beam map by more than 2 sigma_model."""
        m = self.model
        a_gw = m.a_gw(self.st["sats"])
        if m.ref is None or m.ref.get("beam_map") != beam_id:
            if a_gw is not None:
                m.ref, m.drift = dict(beam_map=beam_id, a_gw=a_gw), False
            return
        today = m.day.get(day_of(now), [])
        if sig is None or len(today) < m.SIGMA_MIN_N:
            return
        shift = S.Model.median(today) - m.ref["a_gw"]
        if (abs(shift) > 2.0 * sig) != m.drift:
            m.drift = not m.drift
            self.event(now, "model_drift", None, on=m.drift, shift_db=round(shift, 2), sigma_db=round(sig, 2),
                       note="no C outcomes until a new --beam-map" if m.drift else "cleared")

    # ------------------------------------------------------------------ one run
    def run(self, now):
        a, st = self.a, self.st
        self.events, self.props, self.ledger, self.evidence = [], [], [], []
        lib, renamed, theta_unknown = I.library(a.db)
        self.lib = lib
        implied = I.implied_list(a.implied)
        slots = I.slots(a.slots)
        gates = (I.read_json(a.gates, {}) or {}).get("gates", {})
        cfg = I.gw_search_config(a.site_yaml)
        cover_min = self.cover_min = max(30.0 * cfg["pass_interval_s"], 2.0 * cfg["hint_ttl_s"])
        self.kot.pass_interval_s = cfg["pass_interval_s"]
        beam_d = I.read_json(a.beam_map)
        beam = K.BeamModel(beam_d) if beam_d else None
        beam_id = "%s@%d" % (a.beam_map, os.path.getmtime(a.beam_map)) if beam_d else None
        h = self.read_logs(now)
        self.snapshots(now)
        t_a = st["last_done"]
        self.t_b = t_b = min(now - FINAL_S, h, t_a + MAX_SPAN_S)
        elem_path, sats = self.elements(max(t_b, t_a))
        names = {cat: object_name(s, renamed) for cat, s in sats.items()}
        self.renames(now, names)
        cat_of = {n: c for c, n in names.items()}
        code, holders, tabled = codes(lib, implied, slots, list(cat_of))
        self.code, self.holders = code, holders
        self.objects(now, sats, names, lib, slots, gates)
        self.element_history(now, sats, names, elem_path)
        self.update_eta(h, cfg["acquire_snr"])
        P = self.params(beam is not None, now)
        if t_b > t_a:
            self.judge_window(now, t_a, t_b, sats, names, cat_of, tabled, cfg, beam, P, cover_min, os.path.basename(elem_path))
            st["last_done"] = st["u_done"] = t_b
        P = self.params(beam is not None, now)
        ev = self.chord_evidence(now, sats, cat_of, P)
        ev += self.gx10_evidence(now, cat_of)
        ev += self.site_discover_evidence(now, cat_of)
        self.apply(now, ev, P)
        self.chord_passes(now)
        self.theta_events(now)
        self.drift_check(now, P["sigma"], beam_id)
        self.implied(now, implied, slots, cfg, theta_unknown)
        self.trim(now)
        self.write(now, P, elem_path)
        return dict(judged=len(self.ledger), events=len(self.events), proposals=len(self.props), t_b=t_b)

    def renames(self, now, names):
        """An object whose catalogue name changed (a provisional 'GUOWANG-30 OBJECT x' named, or a
        library rename) keeps its state: the state is moved to the new name by catnum."""
        S_ = self.st["sats"]
        by_cat = {}
        for n, s in S_.items():
            by_cat.setdefault(s["cat"], []).append(n)
        for cat, n in names.items():
            if n in S_:
                continue
            old = [m for m in by_cat.get(cat, []) if m not in names.values()]
            if not old:
                continue
            S_[n] = S_.pop(old[0])
            S_[n]["new_code"] = None  # a new_code held under the placeholder name is proposed again under this one
            for h in self.st["chord_held"]:
                if h["sat"] == old[0]:
                    h["sat"] = n
            self.event(now, "renamed", n, catnum=cat, old=old[0])

    def objects(self, now, sats, names, lib, slots, gates):
        """New, gone and returning objects; declared and presumed gates; slot-rule changes."""
        S_ = self.st["sats"]
        for cat, n in names.items():
            if n not in S_:
                S_[n] = S.bootstrap(n, cat, lib.get(n))
                if not self.fresh:
                    self.event(now, "new_object", n, catnum=cat, state=S_[n]["state"])
            s = S_[n]
            if s["state"] == "gone":
                s.update(state="unknown", since=iso(now))
                self.event(now, "returned", n, catnum=cat)
            s["seen"] = now
            s["incl"] = round(float(np.degrees(sats[cat].model.inclo)), 2)
            s["period_s"] = round(float(2 * np.pi / sats[cat].model.no_kozai * 60.0), 1)
            s["lib"]["status"], s["lib"]["g2"] = (lib.get(n) or {}).get("status"), (lib.get(n) or {}).get("g2_phase")
            if s["lib"]["pending"] and (s["lib"]["status"] == "transmitting") == (s["state"] == "transmitting"):
                s["lib"]["pending"] = None  # the library has the census's state
            g = gates.get(n)
            if g:
                if (s.get("gate") or {}).get("kind") != "declared":
                    s["gate"] = dict(kind="declared", lat=float(g["lat_deg"]))
                self.propose(now, "gate", n, cat, g["lat_deg"], dict(lat_gate=dict(g, kind="declared")),
                             [g.get("evidence", "")], "declared latitude gate (census gates.json)")
            elif s["incl"] >= K.POLAR_INCL_DEG and not s["south"] and (s.get("gate") or {}).get("kind") != "learned":
                s["gate"] = dict(kind="presumed", lat=K.GATE_LAT)
            sl = slots.get(n)
            if sl:
                for key in ("on_station", "unit"):
                    if s.get(key) is not None and sl.get(key) != s.get(key):
                        kind = "left_plane" if key == "unit" else ("on_station" if sl[key] else "off_station")
                        self.event(now, kind, n, **{"from": s.get(key), "to": sl.get(key)})
                    s[key] = sl.get(key)
                s["slot"] = sl.get("slot")
        for n, s in S_.items():
            if s["state"] != "gone" and s.get("seen") and now - s["seen"] > S.GONE_S:
                self.event(now, "gone", n, **{"from": s["state"]})
                s.update(state="gone", since=iso(now))

    def element_history(self, now, sats, names, elem_path):
        """Each object's newest element set against the one before it (K.moved_km), kept in its
        state as elem = {epoch, prev, km} while that set is the newest. The set before is the
        newest earlier OMM set with another epoch for the object, looked for STALE_S + PREV_SLACK_S
        back: an object with none there is stale by its age. While the two are over MOVED_KM apart
        the object gives no miss (N moved_elements, moved()), until a set agrees with the one
        before it. A track on such a set does not end that: DIGUI-226 was tracked at 13:27 on
        12-22 on its set of 04:06, taken while it drifted, and had left it by 20:49. The misses
        since the older set's epoch are withdrawn, and a stop that rested on them (S.withdraw)."""
        S_ = self.st["sats"]
        need = {}
        for cat, sat in sats.items():
            e = G.tle_epoch_unix(sat)
            if abs((S_[names[cat]].get("elem") or {}).get("epoch", 0.0) - e) > 1.0:
                need[cat] = e
        if not need:
            return
        t_set, before = I.omm_fetch_t(elem_path), {}
        for u, path in reversed(I.omm_sets(self.a.omm_dir, self.a.vm_omm_dir)):
            if u >= t_set:
                continue
            if u < t_set - K.STALE_S - PREV_SLACK_S or len(before) == len(need):
                break
            for cat, old in self.load_elements(path).items():
                if cat in need and cat not in before and abs(G.tle_epoch_unix(old) - need[cat]) > 1.0:
                    before[cat] = old
        for cat, e in need.items():
            n, old = names[cat], before.get(cat)
            s = S_[n]
            was = moved(s)
            km = K.moved_km(old, sats[cat]) if old is not None else None
            prev = G.tle_epoch_unix(old) if old is not None else None
            s["elem"] = dict(epoch=e, prev=prev, km=rnd(km, 2))
            if moved(s) and not was:
                text = "elements of %s are %.0f km from the set of %s" % (short(e), km, short(prev))
                self.event(now, "elements_moved", n, km=rnd(km), epoch=iso(e), prev=iso(prev))
                for x in S.withdraw(s, n, prev, text, now):
                    self.events.append(x)
                    if n in self.lib:
                        s["lib"]["pending"] = self.propose(now, "status", n, s["cat"], [True, x["at"]], dict(
                            transmitting=True, utc=x["at"]), x["evidence"], "site census stop withdrawn: " + text)
            elif was and not moved(s):
                self.event(now, "elements_settled", n, epoch=iso(e), km=rnd(km))

    def judge_window(self, now, t_a, t_b, sats, names, cat_of, tabled, cfg, beam, P, cover_min, elem):
        gt = np.arange(np.floor((t_a - LOOKBACK_S) / K.STEP_S) * K.STEP_S, t_b + 2 * K.STEP_S, K.STEP_S)
        geo = K.sample(sats, gt, K.site_frame())
        passes = K.find_passes(gt, geo, t_a, t_b)
        tracks = self.attribute(gt[0], t_b, self.holders, sats, cat_of, geo, gt, now)
        R = self.buf["rows"]
        sky = ~np.isin(R["prn"], I.PROBE_PRNS)
        o = np.argsort(R["t"][sky])
        sky_t, sky_p = R["t"][sky][o], R["prn"][sky][o]
        alive = np.sort(self.buf["alive"])
        D = self.buf["dets"]
        owners = {}
        ctx = dict(prns=cfg["prns"], alive=alive, beam=beam, thr=P["thr"] if P["thr"] is not None else np.inf,
                   model_ok=P["model_ok"], cover_min_s=cover_min, hb=np.sort(self.buf["hb"]), srch=self.buf["srch"])
        # A detection is evidence of transmission when its SNR is what a satellite at the covered
        # level (c_det + m) gives: SNR = 1 + eta 0.002 10^(thr / 10). Weaker ones are reported only.
        snr_cov = 1.0 + P["eta"] * 0.002 * 10.0 ** (P["thr"] / 10.0) if P["thr"] is not None else 0.0
        for cat, i0, i1 in sorted(passes, key=lambda x: (gt[x[2]], x[0])):
            n = names[cat]
            s = self.st["sats"][n]
            L = {k: v[i0 : i1 + 1] for k, v in geo[cat].items()}
            t = gt[i0 : i1 + 1]
            g2, cs = self.code.get(n, (None, "none"))
            prn = g2 + 1 if g2 is not None else None
            if prn is not None and prn not in owners:
                owners[prn] = self.owner_grid(prn, gt, geo, tabled, cat_of)
            owner = owners[prn][i0 : i1 + 1] if prn is not None else np.array([""] * len(t), dtype=object)
            a_db = S.Model.median(s["a"]) if s["a"] else P["a_gw"]
            tr = None
            rows = [x for x in tracks.get(n, []) if x["t"][-1] >= t[0] - 60 and x["t"][0] <= t[-1] + 60]
            if rows:
                tt = np.concatenate([x["t"] for x in rows])
                k = np.argsort(tt)
                tt, cn0 = tt[k], np.concatenate([x["cn0"] for x in rows])[k]
                dop = np.concatenate([x["dop"] for x in rows])[k]
                pred, _ = K.doppler_pred(sats[cat], tt)
                tr = K.track_summary(tt, cn0, dop - pred, t, L["lat"])
                tr.update(prn=rows[0]["prn"], rows_t=tt, rows_cn0=cn0)
            pdop = -L["rdot"] / G.C * G.CARR
            dets = []
            if prn is not None and len(D):
                for dt_, _p, snr, dop in D[(D[:, 1] == prn) & (D[:, 0] >= t[0]) & (D[:, 0] <= t[-1])]:
                    if abs(dop - np.interp(dt_, t, pdop)) <= K.DET_MATCH_HZ:
                        dets.append((float(dt_), float(snr)))
            weak = max([x[1] for x in dets if x[1] < snr_cov], default=None)
            dets = [x for x in dets if x[1] >= snr_cov]
            foreign = [f for f in self.st["foreign"] if n in f["names"] and f["t1"] >= t[0] and f["t0"] <= t[-1]]
            nav = [x for x in self.st["issues"] if x[0] == cat and t[0] - 300 <= x[1] <= t[-1] + 300]
            confirmed = K.is_confirmed(tr)
            p = dict(name=n, t=t, az=L["az"], el=L["el"], lat=L["lat"], own=owner == n, owner=[w for w in owner if w != n],
                     code=g2, cs=cs, prn=prn, gate=s.get("gate"), off_station=s.get("on_station") is False,
                     a_db=a_db if a_db is not None else -np.inf, track=tr if confirmed else None,
                     stale=t[-1] - G.tle_epoch_unix(sats[cat]) > K.STALE_S, moved=moved(s),
                     short=tr if (tr and not confirmed) else None, dets=dets, weak=weak, foreign=foreign, nav=nav,
                     sky=sky_t[sky_p != prn] if prn is not None else sky_t)
            r = K.judge(p, ctx)
            self.after_pass(now, n, cat, s, p, r, tr, L, t, beam, P, cover_min, elem)

    def after_pass(self, now, n, cat, s, p, r, tr, L, t, beam, P, cover_min, elem):
        """The ledger line, the model's samples and the state machine's evidence of one pass."""
        k = int(np.argmax(L["el"]))
        mates = sorted(m for m in self.holders.get(p["code"] + 1, []) if m != n) if p["code"] is not None else []
        line = ledger_line(cat, n, t, L, p, r, tr, P["thr"], elem, mates, self.site_theta(n, cat, t),
                           (self.lib.get(n) or {}).get("theta_us"))
        self.ledger.append(line)
        s["n"][r["out"]] = s["n"].get(r["out"], 0) + 1
        self.count(t[-1], "out_" + r["out"])
        if r["out"] == "N" and (r["why"] or "").startswith("owned:") and s["state"] == "transmitting":
            thief = self.st["sats"].get(r["why"][6:])
            if thief is not None:
                thief["steals"] = float(t[-1])
        text = "site %s %s el%.0f" % (r["out"], short(t[0]), L["el"][k])
        if r["out"] == "A":
            s["last"]["A"] = iso(tr["t1"] if tr else t[-1])
            self.track_done(now, n, cat, s, tr, p, r, L, t, beam, P, text, line)
            if r["cov_s"] >= cover_min:
                self.model.site_opp.append([float(t[-1]), n, 1])
        if s.get("incl", 0) >= K.POLAR_INCL_DEG and r["out"] in ("A", "C"):
            for i0, i1 in K.unheard_segments(t, r["loud_mask"], tr if r["out"] == "A" else None, cover_min):
                s["south_miss_lat"] = (s["south_miss_lat"] + [round(float(L["lat"][i0 : i1 + 1].max()), 2)])[-10:]
        if r["out"] == "C":
            ct, cl = t[r["cov_mask"]], L["lat"][r["cov_mask"]]
            s["last"]["C"] = iso(t[-1])
            self.model.site_opp.append([float(t[-1]), n, 0])
            self.evidence.append(dict(t=float(np.mean(ct)), sat=n, kind="miss", src="site", code=p["code"],
                                      code_only=p["cs"] != "lib", lat=[rnd(cl.min()), rnd(cl.max())],
                                      text="%s exp%.1f/thr%.1f cov%ds" % (text, r["exp"], P["thr"], r["cov_s"])))
        elif r["out"] == "U":
            self.evidence.append(dict(t=float(t[-1]), sat=n, kind="support", src="site", text="%s %s" % (text, dumps(line.get("acq")))))

    def track_done(self, now, n, cat, s, tr, p, r, L, t, beam, P, text, line):
        """A confirmed track: the satellite's level a[sat] (median of C/N0 minus the antenna
        shape), sigma_model and drift samples, E at acquisition, gate bookkeeping, a new code."""
        if tr is not None:
            ta, cn0 = tr["rows_t"], tr["rows_cn0"]
            el = np.interp(ta, t, L["el"])
            az = np.interp(ta, t, np.degrees(np.unwrap(np.radians(L["az"])))) % 360.0
            if beam is not None:
                x = cn0 - beam.shape(az, el)
                ok = np.isfinite(x)
                if ok.any():
                    s["a"] = (s["a"] + [round(float(np.median(x[ok])), 2)])[-20:]
                    sub = x[ok][:: max(1, int(K.STEP_S))]  # rows come at 1 Hz: one sample per 10 s
                    self.model.resid += [round(float(v), 2) for v in sub]
                    self.model.day.setdefault(day_of(ta[0]), []).extend(round(float(v), 2) for v in sub)
                    a_db = S.Model.median(s["a"])
                    e0 = a_db + beam.shape(az[:1], el[:1])[0]
                    if np.isfinite(e0):
                        self.model.acq_e.append(round(float(e0), 2))
            text = "%s cn0 %s %ds" % (text, tr["cn0"][0] if tr["cn0"] else "-", tr["s"])
            s["track_lat_min"] = (s["track_lat_min"] + [tr["lat"][0]])[-20:]
            gate = s.get("gate") or {}
            if tr["lat"][0] < K.GATE_LAT - K.GATE_SPREAD and not s["south"]:
                s["south"] = True
            if gate.get("kind") in ("presumed", "learned") and tr["lat"][0] < gate["lat"] - K.GATE_SPREAD:
                self.clear_gate(now, n, cat, s, tr, text)
            self.gate_crossing(now, n, s, tr, p, r, L, t, P)
            if p["cs"] in ("implied", "slot_pred"):
                sep = float(np.interp(tr["t0"], t, L["sep"]))  # CHORD's boresight separation at the detection
                self.new_code(now, n, cat, p["code"], "site census: %d s track of PRN %d at the TLE Doppler (median residual %s Hz)" % (
                    tr["s"], p["code"] + 1, tr["dres"]), tr["t0"], line.get("th"), round(sep, 2))
        s["tracks"] = [x for x in s.get("tracks", []) if x >= now - 2 * 86400.0] + [float(t[-1])]
        self.evidence.append(dict(t=tr["t0"] if tr else float(t[0]), t1=tr["t1"] if tr else float(t[-1]), sat=n, kind="track",
                                  src="site", lat=tr["lat"] if tr else None, text=text))

    def clear_gate(self, now, n, cat, s, tr, text):
        """A track south of a presumed or learned gate's line clears it; a learned gate already
        proposed to the library is withdrawn there (gate_withdrawn)."""
        gate = s.get("gate") or {}
        s["gate"] = None
        if gate.get("kind") != "learned":
            return
        self.event(now, "gate_cleared", n, gate=gate["kind"], track_lat=tr["lat"])
        s["switch_lat"] = []
        if gate.get("proposed"):
            self.propose(now, "gate_withdrawn", n, cat, [gate["lat"], gate.get("since")],
                         dict(lat_gate=dict(lat_deg=gate["lat"], kind="learned"), utc=iso(tr["t0"])),
                         [text], "learned latitude gate withdrawn: a track at %.1f-%.1f N" % tuple(tr["lat"]))

    def gate_crossing(self, now, n, s, tr, p, r, L, t, P):
        """A polar satellite heard on only part of a covered pass: a track that ends (or starts)
        with at least cover_min of the pass still (already) owned and loud after (before) it, as
        a covered miss needs. Logged with the latitude and heading where the track ends (starts)."""
        if s.get("incl", 0) < K.POLAR_INCL_DEG or P["thr"] is None:
            return
        loud = p["own"] & (r["E"] >= P["thr"])
        heading = lambda j: "N" if L["lat"][min(j + 1, len(t) - 1)] > L["lat"][max(j - 1, 0)] else "S"
        for edge, side in ((tr["t1"], t > tr["t1"]), (tr["t0"], t < tr["t0"])):
            if K.STEP_S * (loud & side).sum() >= self.cover_min:
                j = min(int(np.searchsorted(t, edge)), len(t) - 1)
                lat = round(float(np.interp(edge, t, L["lat"])), 2)
                self.event(now, "gate_crossing", n, utc=iso(edge), lat=lat,
                           heading=heading(j), edge="end" if edge == tr["t1"] else "start", loud_s=int(K.STEP_S * (loud & side).sum()))
                s["switch_lat"] = (s.get("switch_lat", []) + [lat])[-10:]

    def new_code(self, now, n, cat, g2, source, t0, th, sep):
        """new_code: a confirmed track of a satellite on its implied or slot-rule code (once per
        code)."""
        s = self.st["sats"][n]
        if s.get("new_code") == g2:
            return
        s["new_code"] = g2
        self.event(now, "new_code", n, g2=g2, prn=g2 + 1, utc=iso(t0))
        self.code_proposal(now, n, cat, g2, dict(g2_phase=g2, old_g2=None, theta_us=th, measured_utc=iso(t0), orbit="tle",
                                                 source=source, note="site census new_code", sep_deg=sep))

    def code_proposal(self, now, n, cat, g2, fields):
        if n in self.lib:
            self.propose(now, "code", n, cat, g2, fields, [fields["source"]], fields["note"])
        else:
            keep = {k: v for k, v in fields.items() if k in ("theta_us", "orbit", "source", "note", "sep_deg")}
            self.propose(now, "new_entry", n, cat, g2, dict(g2_phase=g2, transmitting=True, utc=fields["measured_utc"], **keep),
                         [fields["source"]], "a census track of an object not in the library")

    def site_theta(self, n, cat, t):
        """The site's theta for a pass: the feed's full-pass prior (theta_lib + clk_off - rx_const,
        gw_pass_feed.py:324), else a matched nav record's -clk_s."""
        th_lib = (self.lib.get(n) or {}).get("theta_us")
        for t_end, clk_off, rx in self.st["priors"].get(str(cat), []):
            if t[0] <= t_end <= t[-1] + 60 and th_lib is not None:
                return th_lib + clk_off - rx
        v = [th for c, toe, th in self.st["navth"] if c == cat and t[0] - 300 <= toe <= t[-1] + 300]
        return float(np.median(v)) if v else None

    # ------------------------------------------------------------------ peers
    def chord_evidence(self, now, sats, cat_of, P):
        """CHORD crossings (spec 3.2): covered within R_chord, not ambiguous, gate on, with a
        baseline. tracked on its code: a track; power_no_lane: not a miss; no_power: a miss.
        Wider (to 30 deg) or ambiguous crossings are supporting only."""
        st = self.st
        for d in self.chord.read():
            c = I.chord_crossing(d)
            if c is None:
                self.chord.bad += 1
            else:
                st["chord_pending"].append(c)
        name_of = {c: n for n, c in cat_of.items()}
        out, keep, frame = [], [], None
        for c in sorted(st["chord_pending"], key=lambda x: x["t"]):
            if c["t"] > now:
                keep.append(c)
                continue
            if any(x[0] == c["catnum"] and abs(x[1] - c["t"]) <= 60 for x in st["chord_seen"]):
                continue
            st["chord_seen"].append([c["catnum"], c["t"]])
            n = name_of.get(c["catnum"], c["name"])
            s = st["sats"].get(n)
            if s is None:
                continue
            gate_on = True
            if s.get("gate") and c["catnum"] in sats:
                frame = frame or K.site_frame()
                L = K.sample({c["catnum"]: sats[c["catnum"]]}, np.array([c["t"]]), frame)[c["catnum"]]
                gate_on = bool(K.gate_mask(L["lat"], s["gate"])[0])
            clean = not c["ambiguous"] and c["baseline"] and gate_on
            g2, cs = self.code.get(n, (None, None))
            on_code = c["outcome"] == "tracked" and g2 is not None and c["prn"] == g2 + 1
            if clean and c["sep"] <= 5.0:
                self.model.chord_opp.append([c["t"], n, c["outcome"], c["sep"]])
            covered = clean and c["sep"] <= P["R_chord"]
            ev = dict(t=c["t"], sat=n, src="chord", text="chord %s %s %.1fdeg" % (c["outcome"], short(c["t"]), c["sep"]))
            if covered and on_code:
                out.append(dict(ev, kind="track"))
                s["tracks"] = [x for x in s.get("tracks", []) if x >= now - 2 * 86400.0] + [c["t"]]
                if cs in ("implied", "slot_pred"):
                    self.new_code(now, n, c["catnum"], g2, "CHORD crossing %.1f deg: PRN %d tracked" % (c["sep"], c["prn"]),
                                  c["t"], None, c["sep"])
            elif covered and c["outcome"] == "tracked":
                out.append(dict(ev, kind="support"))
                if c["prn"] is not None:
                    s["unexpected"] = (s["unexpected"] + [[c["t"], c["prn"], "chord"]])[-8:]
            elif covered and c["outcome"] == "power_no_lane":
                out.append(dict(ev, kind="power_no_lane"))
            elif covered and c["outcome"] == "no_power":
                # no miss on elements that have moved or are stale: CHORD looked where they put it
                if not moved(s) and c["t"] - (s.get("elem") or {}).get("epoch", c["t"]) <= K.STALE_S:
                    out.append(dict(ev, kind="miss"))
            elif c["outcome"] in ("tracked", "power_no_lane") and c["sep"] <= 30.0:
                out.append(dict(ev, kind="support"))
            if covered:
                s["last"]["chord"] = "%s %s %.1f" % (iso(c["t"]), c["outcome"], c["sep"])
                if c["outcome"] in ("tracked", "no_power") and n in self.lib and (on_code or c["outcome"] == "no_power"):
                    st["chord_held"].append(dict(sat=n, t=c["t"], sep=c["sep"], found=on_code))
        st["chord_pending"] = keep
        st["chord_seen"] = [x for x in st["chord_seen"] if x[1] >= now - 3 * 86400.0]
        return out

    def gx10_evidence(self, now, cat_of):
        """gx10 code days: an attributed run is a track (a sender-key identity: on another code it
        is a code event); an unattributed one supports every holder of the code. Positive only."""
        out = []
        name_of = {c: n for n, c in cat_of.items()}
        for d in self.gx10.read():
            g = I.gx10_code_day(d)
            if g is None:
                self.gx10.bad += 1
                continue
            out += self.code_runs(now, name_of, g, "gx10", "gx10 code %d %s-%s", "broadcast",
                                  "gx10 sender-key attribution, %s", "gx10 code day")
        return out

    def site_discover_evidence(self, now, cat_of):
        """The site's code discoveries (discover/code_discover.py): a code confirmed by re-checks at
        an uncoded object's TLE Doppler, taken as a gx10 code day attributed to that object.
        Positive only."""
        name_of = {c: n for n, c in cat_of.items()}
        out = []
        for d in self.site_disc.read():
            g = I.site_discover(d)
            if g is None:
                self.site_disc.bad += 1
                continue
            how = "site code discovery at the TLE Doppler (%s re-checks, chance %.1g), %%s" % (g["rechecks"], g["chance_p"])
            out += self.code_runs(now, name_of, g, "site", "site discover code %d %s-%s", "tle", how, "site code discovery",
                                  confirm_implied=True)
        return out

    def code_runs(self, now, name_of, g, src, text_fmt, orbit, source_fmt, note, confirm_implied=False):
        """A code day's runs (gx10_code_day's dict): an attributed run is a track, and a code event
        and proposal when the code is not the satellite's (with confirm_implied, also when it is
        its implied or slot-rule code: new_code, as a CHORD track on it); an unattributed one
        supports every holder of the code."""
        out = []
        for t0, t1 in g["runs"]:
            if t0 > now:
                continue
            text = text_fmt % (g["g2"], short(t0), hms(t1))
            if not g["attributed"]:
                out += [dict(t=t0, sat=n, kind="support", src=src, text=text) for n in self.holders.get(g["prn"], [])]
            for cat, nm in g["attributed"]:
                n = name_of.get(cat, nm)
                s = self.st["sats"].get(n)
                if s is None:
                    continue
                out.append(dict(t=t0, t1=t1, sat=n, kind="track", src=src, text=text))
                s["tracks"] = [x for x in s.get("tracks", []) if x >= now - 2 * 86400.0] + [t0]
                if self.code.get(n, (None,))[0] != g["g2"] and (self.lib.get(n) or {}).get("g2_phase") != g["g2"]:
                    self.event(now, "code_change" if s["lib"]["g2"] is not None else "new_code", n, g2=g["g2"],
                               old_g2=s["lib"]["g2"], source=src)
                    self.code_proposal(now, n, cat, g["g2"], dict(
                        g2_phase=g["g2"], old_g2=s["lib"]["g2"], theta_us=None, measured_utc=iso(t0), orbit=orbit,
                        source=source_fmt % text, note=note, sep_deg=None))
                elif confirm_implied and self.code.get(n, (None, None))[1] in ("implied", "slot_pred"):
                    self.new_code(now, n, cat, g["g2"], source_fmt % text, t0, None, None)
        return out

    # ------------------------------------------------------------------ state machine
    def apply(self, now, ev, P):
        for e in sorted(self.evidence + ev, key=lambda x: (x["t"], x["sat"])):
            s = self.st["sats"].get(e["sat"])
            if s is None:
                continue
            for x in S.apply(s, e["sat"], e, P["p_miss"], P["R"], s.get("period_s", 6480.0), K.GATE_LAT, now):
                self.events.append(x)
                if x["kind"] in ("start", "stop"):
                    self.count(now, x["kind"])
                    self.status_proposal(now, e["sat"], s, x)
        self.evidence = []
        for n, s in self.st["sats"].items():
            self.code_change(now, n, s)
            self.learn_gate(now, n, s)

    def status_proposal(self, now, n, s, ev):
        """A library status change for a library satellite; a new silent entry for an object
        not in the library (a start there comes with its code: code_proposal)."""
        tx = ev["kind"] == "start"
        basis = "site census %s: %s" % (ev["kind"], "; ".join(ev.get("evidence", [])))
        if n in self.lib:
            if (self.lib[n].get("status") == "transmitting") == tx:
                return
            s["lib"]["pending"] = self.propose(now, "status", n, s["cat"], [tx, ev["at"]], dict(
                transmitting=tx, utc=ev["at"], est_change_utc=ev.get("est_change_utc"), p=ev.get("p")), ev.get("evidence", []), basis)
        elif not tx:
            s["lib"]["pending"] = self.propose(now, "new_entry", n, s["cat"], [tx, ev["at"]], dict(
                g2_phase=None, transmitting=False, utc=ev["at"], est_change_utc=ev.get("est_change_utc")), ev.get("evidence", []), basis)

    def code_change(self, now, n, s):
        """A satellite on a PRN other than its code + 1, on two tracks at least 0.75 of an orbit
        apart (spec 3.5)."""
        g2 = s["lib"].get("g2")
        by = {}
        for t, prn, *_ in s["unexpected"]:
            if g2 is None or prn != g2 + 1:
                by.setdefault(prn, []).append(t)
        for prn, ts in by.items():
            if max(ts) - min(ts) >= 0.75 * s.get("period_s", 6480.0) and s.get("code_changed") != prn:
                s["code_changed"] = prn
                self.event(now, "code_change", n, old_g2=g2, g2=prn - 1, tracks=[iso(x) for x in ts[-4:]])
                self.code_proposal(now, n, s["cat"], prn - 1, dict(
                    g2_phase=prn - 1, old_g2=g2, theta_us=None, measured_utc=iso(max(ts)), orbit="tle",
                    source="site census: %d tracks of PRN %d at %s's TLE Doppler" % (len(ts), prn, n), note="code change", sep_deg=None))

    def learn_gate(self, now, n, s):
        """gate_learned (polar objects), census-only at first: >= GATE_SWITCH_MIN switch latitudes
        (gate_crossing: a track that ends or starts while the pass is still covered), L = the
        HIGHEST of them (the cautious edge: the census judges only north of L); >= 3 tracks, none
        starting south of L - GATE_SPREAD; >= 2 covered unheard segments wholly south of L -
        GATE_SPREAD. The gate is proposed to the library once it has stood GATE_STABLE_S (a track
        south of it clears it first; a proposed one is then withdrawn: track_done)."""
        g = s.get("gate") or {}
        if g.get("kind") == "learned":
            if not g.get("proposed") and now - g.get("since", now) >= GATE_STABLE_S:
                g["proposed"] = True
                ev = g.get("evidence", "")
                self.propose(now, "gate", n, s["cat"], [g["lat"], g.get("since")], dict(lat_gate=dict(
                    lat_deg=g["lat"], kind="learned", evidence=ev, utc=iso(g["since"]))),
                    [ev, "stood %.1f days" % ((now - g["since"]) / 86400.0)], "latitude gate learned by the site census")
            return
        sw = s.get("switch_lat", [])
        if s.get("incl", 0) < K.POLAR_INCL_DEG or len(s["track_lat_min"]) < 3 or g.get("kind") == "declared" or len(sw) < GATE_SWITCH_MIN:
            return
        L = max(sw)
        if min(s["track_lat_min"]) < L - K.GATE_SPREAD:
            return
        south = [x for x in s["south_miss_lat"] if x < L - K.GATE_SPREAD]
        if len(south) < 2:
            return
        ev = "%d switch latitudes %.1f-%.1f N, %d tracks north of %.1f N, %d covered passes south of %.1f N unheard" % (
            len(sw), min(sw), L, len(s["track_lat_min"]), L - K.GATE_SPREAD, len(south), L - K.GATE_SPREAD)
        s["gate"] = dict(kind="learned", lat=round(L, 1), since=now, evidence=ev, proposed=False)
        self.event(now, "gate_learned", n, lat=round(L, 1), evidence=ev, note="census-only until it stands %d days" % (GATE_STABLE_S // 86400))

    def chord_passes(self, now):
        """Covered CHORD crossings that agree with the census state become library passes; the
        others wait, up to 7 days, for the state to agree."""
        keep = []
        for h in self.st["chord_held"]:
            s = self.st["sats"].get(h["sat"])
            if s is None:
                continue
            if (h["found"] and s["state"] == "transmitting") or (not h["found"] and s["state"] == "silent"):
                self.propose(now, "pass", h["sat"], s["cat"], [round(h["t"]), h["found"]],
                             dict(utc=iso(h["t"]), sep_deg=round(h["sep"], 2), found=h["found"]),
                             ["chord %s %.1f deg %s" % ("tracked" if h["found"] else "no_power", h["sep"], iso(h["t"]))],
                             "CHORD crossing agreeing with the census state (%s)" % s["state"])
            elif now - h["t"] < 7 * 86400.0:
                keep.append(h)
        self.st["chord_held"] = keep

    def theta_population(self):
        """(n, median us) of (site theta - library theta) over satellites with a site theta: the
        newest per satellite."""
        d = []
        for n, s in self.st["sats"].items():
            th_lib = (self.lib.get(n) or {}).get("theta_us")
            if th_lib is not None and s["theta"]:
                d.append(s["theta"][-1][1] - th_lib)
        return len(d), S.Model.median(d)

    def theta_events(self, now):
        """theta_jump: the site's theta off the library's by more than 5 sigma_pop, confirmed by a
        second pass at least 0.75 of an orbit away within 3 sigma_pop. Proposed only while the
        population check holds (the site and the library share a theta convention: the median
        offset over THETA_POP_MIN satellites within THETA_POP_TOL_US of 0); else one
        theta_convention flag a day and no proposal."""
        sig = self.model.theta_sigma()
        jumps = []
        for n, s in self.st["sats"].items():
            th_lib = (self.lib.get(n) or {}).get("theta_us")
            for t_end, clk_off, rx in self.st["priors"].get(str(s["cat"]), []):
                if th_lib is None or any(abs(x[0] - t_end) < 1 for x in s["theta"]):
                    continue
                th = th_lib + clk_off - rx
                prev = [x for x in s["theta"] if t_end - x[0] >= 0.75 * s.get("period_s", 6480.0)]
                if prev and t_end - prev[-1][0] < 86400.0:
                    self.model.theta_d.append(round(th - prev[-1][1], 4))
                s["theta"] = (s["theta"] + [[t_end, round(th, 4)]])[-6:]
                ok = [x for x in prev if abs(x[1] - th) <= 3 * sig]
                if abs(th - th_lib) <= 5 * sig or not ok:
                    continue
                if s["theta_proposed"] is not None and abs(s["theta_proposed"] - th) <= 5 * sig:
                    continue
                jumps.append((n, s, th_lib, th, t_end, ok[-1]))
        if not jumps:
            return
        n_pop, med = self.theta_population()
        if n_pop < THETA_POP_MIN or med is None or abs(med) > THETA_POP_TOL_US:
            key = "theta_convention|%s" % day_of(now)
            if key not in self.st["flags"]:
                self.st["flags"][key] = now
                self.event(now, "theta_convention", None, n_sats=n_pop, median_us=rnd(med, 3), tol_us=THETA_POP_TOL_US,
                           held=len(jumps), note="site theta minus library theta is not centred on 0: no theta proposals")
            return
        for n, s, th_lib, th, t_end, o in jumps:
            val = round(0.5 * (th + o[1]), 3)
            s["theta_proposed"] = val
            self.event(now, "theta_jump", n, theta_lib_us=th_lib, theta_site_us=val, sigma_pop_us=round(sig, 3))
            self.propose(now, "theta", n, s["cat"], val, dict(
                theta_us=val, measured_utc=iso(t_end), source="site census: full-pass fits %s and %s (gw_pass_feed prior, rx_const out)" % (
                    short(o[0]), short(t_end)), note="theta_lib %.3f us; the passes agree within 3 sigma_pop (%.3f us)" % (th_lib, sig)),
                ["site theta %.3f at %s" % (o[1], short(o[0])), "site theta %.3f at %s" % (th, short(t_end)),
                 "population median %+.3f us over %d satellites" % (med, n_pop)],
                "site theta jump over 5 sigma_pop")

    # ------------------------------------------------------------------ implied list
    def implied(self, now, implied, slots, cfg, theta_unknown):
        nxt, evs = W.plan(implied, slots, self.lib, self.st["sats"], cfg["prns"], theta_unknown, now)
        h = W.plan_hash(nxt)  # without 'since': a new entry's since is the run's time
        # Applying writes whenever the list on disk differs from the plan; a dry run proposes each plan once.
        changed = W.strip_since(nxt) != W.strip_since(implied) and (self.a.apply_implied or self.st.get("implied_plan") != h)
        for e in evs:
            if e["kind"] in ("flag_site_prn", "implied_disagree"):
                key = "%s|%s|%s" % (e["kind"], e["sat"], e.get("prn", e.get("hand_g2")))
                if key in self.st["flags"]:
                    continue
                self.st["flags"][key] = now
                if e["kind"] == "flag_site_prn" and e["sat"] in self.st["sats"]:
                    self.st["sats"][e["sat"]]["flag_site_prn"] = True
            elif not changed:
                continue
            self.event(now, e.pop("kind"), e.pop("sat"), **e)
        if not changed:
            return
        if self.a.apply_implied:
            W.apply(self.a.implied, nxt, os.path.join(os.path.dirname(self.a.implied), "implied_history"))
            self.event(now, "implied_written", None, sha=h, n=len(nxt["satellites"]))
        else:
            write_json(os.path.join(self.a.out_dir, "proposals", "gw_implied_next.json"), nxt, indent=1)
            self.event(now, "implied_plan", None, sha=h, n=len(nxt["satellites"]))
        self.st["implied_plan"] = h

    # ------------------------------------------------------------------ outputs
    def trim(self, now):
        keep = self.st["last_done"] - KEEP_BUF_S
        b = self.buf
        b["rows"] = I.select_rows(b["rows"], b["rows"]["t"] >= keep)
        b["alive"] = b["alive"][b["alive"] >= keep]
        b["dets"] = b["dets"][b["dets"][:, 0] >= keep] if len(b["dets"]) else b["dets"]
        b["hb"] = b["hb"][b["hb"] >= keep]
        b["srch"] = b["srch"][b["srch"][:, 1] >= keep] if len(b["srch"]) else b["srch"]
        self.st["foreign"] = [f for f in self.st["foreign"] if f["t1"] >= keep]
        self.st["proposed"] = {k: v for k, v in self.st["proposed"].items() if v >= now - 30 * 86400.0}
        self.st["daily"] = {k: v for k, v in self.st["daily"].items() if k >= day_of(now - 3 * 86400.0)}
        self.model.trim(now)

    def census_json(self, now, P, elem_path):
        out = {}
        for n, s in sorted(self.st["sats"].items()):
            g2, cs = self.code.get(n, (None, "none"))
            mates = sorted(m for m in self.holders.get(g2 + 1, []) if m != n) if g2 is not None else []
            _h, p, _span = S.stop_rule(s["misses"], P["p_miss"], P["R"], s.get("period_s", 6480.0))
            e = dict(cat=s["cat"], state=s["state"], since=s["since"], est_change=s["est_change"], unit=s.get("unit"),
                     slot=s.get("slot"), code=dict(g2=g2, status=cs, mates=mates), gate=s.get("gate"),
                     a_db=S.Model.median(s["a"]) if s["a"] else None,
                     run=dict(miss=len(s["misses"]), p=float("%.2g" % p)) if s["misses"] else None,
                     probe=dict(miss=len(s["probe"]), unheard=s["code_unheard"]) if s["probe"] else None,
                     last=s["last"] or None, n={k: v for k, v in s["n"].items() if v} or None,
                     theta=s["theta"][-1][1] if s["theta"] else None,
                     elements_moved_km=s["elem"]["km"] if moved(s) else None,
                     lib=dict(status=s["lib"]["status"], pending=s["lib"]["pending"]))
            out[n] = {k: v for k, v in e.items() if v is not None}
        params = dict(P, elements=os.path.basename(elem_path), last_done=iso(self.st["last_done"]), beam_map=self.a.beam_map,
                      chord_bad_lines=self.chord.bad, gx10_bad_lines=self.gx10.bad,
                      site_discover_bad_lines=self.site_disc.bad)
        acq = self.model.acq_e
        if len(acq) >= 50 and P["thr"] is not None:
            p95 = float(np.percentile(acq, 95))
            params["acq_e_p95"] = round(p95, 2)
            params["acq_check"] = "ok" if abs(p95 - P["thr"]) <= 1.0 else "FLAG: E at acquisition p95 %.1f vs c_det + m %.1f" % (p95, P["thr"])
        return dict(schema=SCHEMA, generated_utc=iso(now), params=params, satellites=out)

    def digest(self, now, P):
        """One line for the previous UTC day, at the first run after 00:10Z."""
        day = day_of(now - 86400.0)
        if now % 86400.0 < 600.0 or self.st.get("digest_day") == day:
            return
        d = self.st["daily"].get(day)
        if not d:
            return
        states = {}
        for s in self.st["sats"].values():
            states[s["state"]] = states.get(s["state"], 0) + 1
        outs = " ".join("%s %d" % (o, d.get("out_" + o, 0)) for o in "ACWGUN")
        line = ("%s-%s-%s %d obj: tx %d silent %d cand %d unk %d gone %d; passes %d (%s); starts %d stops %d; newcode %d "
                "codechange %d thetajump %d; p_miss site %.3g chord %.3g; c_det %s m %s; R %d; R_chord %.1f%s%s" % (
                    day[:4], day[4:6], day[6:], len(self.st["sats"]), states.get("transmitting", 0), states.get("silent", 0),
                    states.get("candidate", 0), states.get("unknown", 0), states.get("gone", 0),
                    sum(d.get("out_" + o, 0) for o in "ACWGUN"), outs, d.get("start", 0), d.get("stop", 0), d.get("new_code", 0),
                    d.get("code_change", 0), d.get("theta_jump", 0), P["p_miss"]["site"], P["p_miss"]["chord"], P["c_det"], P["m"],
                    P["R"], P["R_chord"], "; MODEL DRIFT" if P["drift"] else "",
                    "; " + self.acq_flag if getattr(self, "acq_flag", None) else ""))
        with open(os.path.join(self.a.out_dir, "digest.log"), "a") as fh:
            fh.write(line + "\n")
        self.st["digest_day"] = day
        self.events.append(S.event("digest", now, None, line=line))

    def gzip_old(self, now):
        """Gzip the ledgers of earlier days at the first run after 01:00Z."""
        if now % 86400.0 < 3600.0 or self.st.get("gzip_day") == day_of(now):
            return
        sd = os.path.join(self.a.out_dir, "site")
        for f in sorted(os.listdir(sd)) if os.path.isdir(sd) else []:
            if f.startswith("ledger_") and f.endswith(".jsonl") and f[7:15] < day_of(now):
                src = os.path.join(sd, f)
                tmp = os.path.join(sd, "." + f + ".gz.tmp")
                with open(tmp, "wb") as raw:
                    if os.path.exists(src + ".gz"):  # late lines of a day gzipped before: a further gzip member
                        with open(src + ".gz", "rb") as old:
                            shutil.copyfileobj(old, raw)
                    with open(src, "rb") as fi, gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=9) as fo:
                        shutil.copyfileobj(fi, fo)
                os.replace(tmp, src + ".gz")
                os.remove(src)
        self.st["gzip_day"] = day_of(now)

    def write(self, now, P, elem_path):
        by_day = {}
        for line in self.ledger:
            by_day.setdefault(line["set"][:10].replace("-", ""), []).append(line)
        for d, lines in sorted(by_day.items()):
            append_lines(os.path.join(self.a.out_dir, "site", "ledger_%s.jsonl" % d), lines)
        cj = self.census_json(now, P, elem_path)
        self.acq_flag = cj["params"].get("acq_check") if str(cj["params"].get("acq_check", "")).startswith("FLAG") else None
        self.digest(now, P)
        append_lines(os.path.join(self.a.out_dir, "events.jsonl"), self.events)
        append_lines(os.path.join(self.a.out_dir, "proposals", "proposals_%s.jsonl" % day_of(now)), self.props)
        write_json(os.path.join(self.a.out_dir, "census.json"), cj)
        self.gzip_old(now)
        self.save()


def refresh_slots(a, log):
    """Run gw_slot_rule.py when the newest OMM set is newer than slots.json (spec 5.1)."""
    if not a.slot_rule or not os.path.exists(a.slot_rule):
        return
    sets = I.omm_sets(a.omm_dir, a.vm_omm_dir)
    if not sets or (os.path.exists(a.slots) and os.path.getmtime(a.slots) >= os.path.getmtime(sets[-1][1])):
        return
    try:
        r = subprocess.run([sys.executable, "-I", a.slot_rule, "--out", a.slots], capture_output=True, text=True,
                           timeout=SLOT_RULE_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        log("gw_slot_rule.py took over %d s: the previous slots.json is kept" % SLOT_RULE_TIMEOUT_S)
        return
    if r.returncode:
        log("gw_slot_rule.py failed (%d): %s" % (r.returncode, r.stderr.strip()[-300:]))


def parse_time(s):
    if s is None:
        return None
    try:
        return float(s)
    except ValueError:
        return parse_iso(s if len(s) > 16 else s + ":00")


def args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", default=GW)
    ap.add_argument("--dry-run", action="store_true", help="write under %s only" % DRYRUN)
    ap.add_argument("--now", help="ISO or unix (default: the clock)")
    ap.add_argument("--start", help="the first set time judged when there is no state (default: now - 65 min)")
    ap.add_argument("--replay-from", help="judge from this time, in slices, from a fresh state (logs read from their start)")
    ap.add_argument("--replay-until")
    ap.add_argument("--replay-step", type=float, default=600.0)
    ap.add_argument("--run-dir", default=RUN, help="the site's run directory (obs/, gw/, runs/live/)")
    ap.add_argument("--obs-dir")
    ap.add_argument("--broker-log")
    ap.add_argument("--kotekan-log")
    ap.add_argument("--frame0-log")
    ap.add_argument("--ephem")
    ap.add_argument("--live-state")
    ap.add_argument("--db", help="the library (the site copy)")
    ap.add_argument("--implied", help="the site's implied list")
    ap.add_argument("--apply-implied", action="store_true", help="write the implied list (KV's go only)")
    ap.add_argument("--omm-dir", default="/home/kvand/gnss/standalone/home/.cache/guowang")
    ap.add_argument("--vm-omm-dir", default="/home/kvand/.cache/guowang")
    ap.add_argument("--beam-map", default="/home/kvand/gnss/builds/standalone-bringup/beammap/night_1010.json")
    ap.add_argument("--site-yaml", default="/home/kvand/gnss/standalone/config/bladerf_site.yaml")
    ap.add_argument("--gates", default=os.path.join(HERE, "gates.json"))
    ap.add_argument("--slots", help="gw_slot_rule.py's output (default OUT_DIR/slots.json)")
    ap.add_argument("--slot-rule", default="/home/kvand/gnss/gw1202-wt/python/scripts/gnss/guowang/gw_slot_rule.py")
    ap.add_argument("--chord-inbox", default=os.path.join(GW, "inbox", "chord"))
    ap.add_argument("--gx10-inbox", default=os.path.join(GW, "inbox", "gx10"))
    ap.add_argument("--site-discover-inbox", default=os.path.join(GW, "inbox", "site_discover"),
                    help="the site's code discoveries (discover/code_discover.py)")
    ap.add_argument("--max-read-mb", type=float, default=600.0)
    a = ap.parse_args(argv)
    run = a.run_dir
    for k, v in dict(obs_dir=os.path.join(run, "obs"), broker_log=os.path.join(run, "runs", "live", "sa-broker.log"),
                     kotekan_log=os.path.join(run, "runs", "live", "sa-kotekan.log"), frame0_log=os.path.join(run, "obs", "gw_1202.log"),
                     ephem=os.path.join(run, "gw", "gw_ephem.json"), live_state=os.path.join(run, "gw", "gw_site_live_state.json"),
                     db=os.path.join(run, "gw", "guowang_1202_db.json"), implied=os.path.join(run, "gw", "gw_implied.json")).items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    if a.dry_run:
        if a.out_dir == GW:
            a.out_dir = DRYRUN
        if os.path.commonpath([os.path.abspath(a.out_dir), DRYRUN]) != DRYRUN:
            ap.error("--dry-run writes under %s only" % DRYRUN)
        if a.apply_implied:
            ap.error("--apply-implied is not allowed in a dry run")
    if a.slots is None:
        a.slots = os.path.join(a.out_dir, "slots.json")
    a.max_read = int(a.max_read_mb * (1 << 20))
    a.now_t = parse_time(a.now) or time.time()
    a.replay_from = parse_time(a.replay_from)
    a.replay_until = parse_time(a.replay_until)
    if a.replay_from is not None:
        a.start_t = a.replay_from
        a.apply_implied = False
    else:
        a.start_t = parse_time(a.start) or a.now_t - FINAL_S - 3600.0
    return a


def main(argv=None):
    a = args(argv)
    log = lambda m: print("%s %s" % (time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), m), flush=True)
    os.makedirs(a.out_dir, exist_ok=True)
    a.log = log
    if a.replay_from is None:
        refresh_slots(a, log)
    c = Census(a)
    if a.replay_from is None:
        nows = [a.now_t]
    else:
        nows = [float(x) for x in np.arange(a.replay_from + a.replay_step, (a.replay_until or a.now_t) + 1, a.replay_step)]
    for now in nows:
        t0 = time.time()
        r = c.run(now)
        log("now %s: judged %d passes to %s, %d events, %d proposals (%.1f s)" % (
            iso(now), r["judged"], iso(r["t_b"]), r["events"], r["proposals"], time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
