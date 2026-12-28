#!/usr/bin/env python3
"""GuoWang per-pass terms, live, from the site receiver's tracking (GW fix (a)): what CHORD needs to
seed a GuoWang satellite whose TLE and library theta alone are too far off.

    gw_pass_feed.py --out OUTBOX/gw_site_live.json --state STATE.json [--every-s 30]

Every --every-s, the new rows of the site's obs logs (gw_1202; gps_l5 and gps_l2c for the receiver
clock) are read, and every satellite tracked in the last 5 min gets the fit gw_pass_fit.py validated
offline (12-09: 48 full passes against the broadcast arcs, clk_off +0.010 +- 0.072 us, dt +0.7 +- 2.7
ms): theta - theta_lib = clk_off + dt * rdot_inertial / c over its pass so far, with its previous
pass (under PRIOR_MAX_AGE_S) as a prior: clk_off held, dt advanced by DT_DRIFT_S_H and moved onto the
current elements. A term is written while the fit's formal model sigma over the next minute's range
rates is at most --gate-us; its clk_sigma_s is 3 x that, at least 0.1 us, and never above 0.2 us
(CHORD's seed gate is 0.5 chip = 0.244 us). Each term is in the table's arc convention: the receiver
constant (measured minus a broadcast arc's arrival with gw_nav_table's --clock-offset-us) is
measured here, on the arcs the site decodes, as a median over the last 3 h of issues of at least
REF_MIN_ROWS rows, and taken out (12-09: +0.073..+0.089 us hour by hour through the evening, so the
ionosphere moves it little).

The TLE is the newest element set in --omm-dir, by default the cache of the VM's table builder
(gw_ephem_table.py, every 2 min): the table CHORD reads tables every satellite from that set, and a
term applies only to records of the elements it was fitted against (gw_nav_table matches the TLE
epoch), so every cycle refits each pass on that set.

The outbox (schema site-gw-live/1, written atomically when it changes, and at least every
HEARTBEAT_S so a reader can tell a stopped feed by generated_unix) lists every term, with or
without an arc for its satellite: gw_nav_table decides which records take one. It also lists, as
arc_checks, every broadcast issue the site tracked in the last ARC_CHECK_KEEP_S: the median of the
measured arrival minus the arrival the issue's arc predicts (orbit and clock, no TLE), less the
receiver constant. An issue far off is a sender broadcasting a wrong clock (12-09: three senders
1.2-1.5 us off on every issue). As sat_clocks, it lists each satellite's clock as its newest
CLOCK_ROWS rows measure it (us, on the broadcast clock's scale, modulo 2 ms) and when: gw_nav_table
puts it on every arc of the satellite that is far from it, also on an issue no row has reached yet.
And, as sat_checks, each sender's error where its last two passes agree on it, kept SAT_CHECK_KEEP_S:
gw_nav_table puts it on the sender's own-orbit records and on its arcs while no clock is measured. A
full pass (range
rate spanning 8 km/s, clk_err under 0.05 us, fitted without a prior) becomes the next pass's prior
(--state). Never prints the site.
"""
import argparse
import calendar
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gw_pass_fit as G  # noqa: E402

VM_OMM_DIR = "/home/kvand/.cache/guowang"  # read only: the VM table builder's cache
OMM_EVERY_S = 10.0  # how often the cache is looked at for a newer set
KEEP_ROWS_S = 45 * 60.0
KEEP_CLK_S = 3 * 3600.0
RECENT_S = 300.0  # a satellite tracked this recently has a current pass
ENDED_S = 120.0  # no rows for this long: the pass has ended
REF_WINDOW_S = 3 * 3600.0
ARC_CHECK_KEEP_S = 1800.0
SAT_CHECK_KEEP_S = 48 * 3600.0
# A pass's error takes its issues within SAT_AGREE_US of their median, SAT_MIN_ISSUES or more, and a
# sender's check two passes within SAT_AGREE_US: a wrong clock of the sender is on every pass (eight
# senders, 0.06 us apart pass to pass, 12-24..27), an issue's or a pass's own error is not (12-24:
# DIGUI-109, one issue -1.11 us and the next +0.02).
SAT_AGREE_US = 0.15
SAT_MIN_ISSUES = 2
PASS_ISSUES_GAP_S = 1800.0  # issues farther apart are of two passes
# The newest rows a satellite's clock is measured on (a row scatters 5 ns, 10 ns at the 90th
# percentile, 12-24..27), and how long the table may use it.
CLOCK_ROWS = 20
CLOCK_KEEP_S = 900.0
# The receiver constant takes issues of this many rows only.
REF_MIN_ROWS = 100
HEARTBEAT_S = 60.0
ARCS_EVERY_S = 60.0
CORR_SIG_MIN_US, CORR_SIG_MAX_US = G.CORR_SIG_MIN_US, G.CORR_SIG_MAX_US
ROW_KEYS = G.ROW_KEYS


_elements_at = G.elements_at


def newest_elements(omm_dir):
    """gw_pass_fit.elements_at in place of its own: the newest set in omm_dir, whatever the time
    asked, so passes, arcs and terms all use the elements the VM's table is built from."""

    last = [0.0, None]  # when the directory was last looked at, and what it gave

    def at(t_unix, _omm_dir=None):
        now = time.time()
        if last[1] is None or not 0.0 <= now - last[0] < OMM_EVERY_S:
            last[:] = now, _elements_at(now, omm_dir)
        return last[1]

    return at


def log(msg):
    sys.stdout.write("%s %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), msg))
    sys.stdout.flush()


def omm_fetch_unix(path):
    s = os.path.basename(path)[len("gp_hulianwang_") : -4]
    return float(calendar.timegm(time.strptime(s, "%Y%m%dT%H%M%SZ")))


class Tail:
    """The new complete lines of a day's obs log. Around 00:00Z two days' logs are read in turn, so
    each keeps its own offset."""

    def __init__(self, band):
        self.band, self.offs = band, {}  # path -> bytes read

    def lines(self, day):
        path = os.path.join(G.OBS, "%s_%s.jsonl" % (self.band, day))
        if not os.path.exists(path):
            return []
        off = self.offs.setdefault(path, 0)
        with open(path, "rb") as fh:
            fh.seek(off)
            data = fh.read()
        k = data.rfind(b"\n")
        if k < 0:
            return []
        self.offs[path] = off + k + 1
        return data[:k].split(b"\n")


class Feed:
    def __init__(self, a):
        self.a = a
        self.rows = {}  # code -> {key: list}
        self.res = {1e-3: {}, 20e-3: {}}  # period -> {bin: {prn: [code_resid_m]}}
        self.bin_clk = {1e-3: {}, 20e-3: {}}  # period -> {bin: clock_ns or None}, until a row is added to the bin
        self.tails = {"gw": Tail("gw_1202"), 1e-3: Tail("gps_l5"), 20e-3: Tail("gps_l2c")}
        self.lib, self.lib_mtime = {}, 0.0
        self.arcs, self.arcs_t = {}, 0.0
        self.issue_mma = {}  # (catnum, toe_gpst) -> (t_unix, median measured minus arc (us), rows, prn)
        self.sat_clk = {}  # catnum -> (gpst, clock (us) less the receiver constant, prn)
        self.state = {"prior": {}, "rx_const_us": None, "sat_passes": {}}
        if os.path.exists(a.state):
            with open(a.state) as fh:
                self.state.update(json.load(fh))
        # the issue checks behind the receiver constant survive a restart (REF_WINDOW_S of them)
        for cat, toe, t, m, n, prn in self.state.pop("issues", []):
            self.issue_mma[(cat, toe)] = (t, m, n, prn)
        self.last_out, self.last_write = None, 0.0

    # ------------------------------------------------------------------ input
    def read(self, now):
        days = sorted({time.strftime("%Y%m%d", time.gmtime(now - 120)), time.strftime("%Y%m%d", time.gmtime(now))})
        for day in days:
            for line in self.tails["gw"].lines(day):
                if b'"prompt_lock":true' not in line or b'"noise_probe":false' not in line:
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("rec_hop") is None or r.get("cp_rec_chips") is None or r.get("dop_rec_hz") is None:
                    continue
                d = self.rows.setdefault(r["prn"], {k: [] for k in ROW_KEYS})
                for k in ROW_KEYS:
                    v = r.get(k)
                    d[k].append(np.nan if v is None else v)
            for period in (1e-3, 20e-3):
                for line in self.tails[period].lines(day):
                    if b'"code_resid_src":"trk"' not in line or b'"noise_probe":true' in line:
                        continue
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if r.get("code_resid_m") is None or r.get("fleet_present") is False:
                        continue
                    if r.get("code_resid_sign") != "meas-model":
                        continue
                    b = int(r["t"] // G.CLK_BIN_S)
                    self.res[period].setdefault(b, {}).setdefault(r["prn"], []).append(r["code_resid_m"])
                    self.bin_clk[period].pop(b, None)
        for code in list(self.rows):
            d = self.rows[code]
            keep = np.asarray(d["t"]) >= now - KEEP_ROWS_S
            if not keep.all():
                for key in ROW_KEYS:
                    d[key] = [v for v, m in zip(d[key], keep) if m]
            if not d["t"]:
                del self.rows[code]
        for period in self.res:
            for b in [b for b in self.res[period] if b * G.CLK_BIN_S < now - KEEP_CLK_S]:
                del self.res[period][b]
                self.bin_clk[period].pop(b, None)

    @staticmethod
    def bin_clock(sats, P):
        """One bin's clock (ns) from its satellites' code residuals (m), modulo the code period P (m)."""
        meds = [float(np.median(v)) for v in sats.values()]
        m0 = float(np.median(meds))
        vals = [m0 + (v - m0 + P / 2) % P - P / 2 for v in meds]
        m1 = float(np.median(vals))
        kept = [v for v in vals if abs(v - m1) <= 60.0]
        return float(np.mean(kept)) / G.C * 1e9 if len(kept) >= 4 else None

    def clock(self):
        """{bin: clock_ns}, gw_pass_fit.rx_clock's arithmetic on the bins held."""
        out = {}
        for period in (1e-3, 20e-3):
            held = self.bin_clk[period]
            for b, sats in self.res[period].items():
                if b not in held:
                    held[b] = self.bin_clock(sats, period * G.C)
            per = {b: held[b] for b in self.res[period] if held[b] is not None}
            out[period] = per
        clk = {}
        for b, v in out[1e-3].items():
            ms = out[20e-3].get(b)
            clk[b] = v + round(((ms - v) if ms is not None else 0.0) / 1e6) * 1e6
        return clk

    def library(self):
        m = os.path.getmtime(G.DB)
        if m != self.lib_mtime:
            self.lib, self.lib_mtime = G.library(), m
        return self.lib

    # ------------------------------------------------------------------ fits
    def prior_for(self, cat, P, sat, omm):
        q = self.state["prior"].get(str(cat))
        if not q or "omm_fetch_unix" not in q or P["first_lock"] - q["t_end"] > G.PRIOR_MAX_AGE_S or P["first_lock"] < q["t_end"]:
            return None
        age_h = (float(np.median(P["t"])) - q["t_ref"]) / 3600.0
        shift = 0.0
        if q["omm"] != omm and os.path.exists(q["omm"]):
            old, _ = _elements_at(q["omm_fetch_unix"], self.a.omm_dir)
            if cat in old:
                shift = G.along_shift_s(old[cat], sat, float(np.median(P["g"])))
        # clk_off is against the theta_lib it was fitted with (0 before the library had one)
        clk = q["clk_off_us"] + q.get("th_lib", P["th_lib"]) - P["th_lib"]
        med = float(np.median(P["y"]))
        clk = float(G.wrap_us(clk - med, G.FRAME_US)) + med
        return (clk, float(np.hypot(G.CLK_PRIOR_US, G.CLK_PRIOR_US_H * age_h)),
                q["dt_s"] + G.DT_DRIFT_S_H * age_h + shift, float(np.hypot(G.DT_PRIOR_S, G.DT_PRIOR_S_H * age_h)))

    def rd_ahead(self, P, now):
        """Inertial range rates over the next minute (the pass's last minute once it has ended)."""
        t_end = P["t"][-1]
        u = np.arange(now, now + 60.0, 5.0) if now - t_end < ENDED_S else np.arange(t_end - 60.0, t_end, 5.0)
        g = u - G.GPS_EPOCH + G.GPS_UTC
        grid = G.Grid(P["sat"], g[0] - 30, g[-1] + 30)
        L = G.look(grid.state, g)
        rd = L["rdot_i"][L["el"] >= G.EL_MIN]
        return rd if len(rd) else P["L"]["rdot_i"][-12:]

    def update_ref(self, P, cat, now):
        arcs = self.arcs.get(cat)
        if not arcs:
            return
        T = G.arc_truth(P, arcs)
        if T is None:
            return
        for j in np.unique(T["issue"]):
            q = T["issue"] == j
            if q.sum() >= 20:
                self.issue_mma[(cat, round(arcs[j]["toe_gpst"]))] = (
                    now, float(np.median(T["mma"][q])), int(q.sum()), int(arcs[j]["prn"]))
        if len(T["m"]) >= CLOCK_ROWS:
            k = slice(-CLOCK_ROWS, None)
            self.sat_clk[cat] = (float(np.median(P["g"][T["m"][k]])), float(np.median(T["clk_us"][k] - T["mma"][k])),
                                 int(arcs[0]["prn"]))

    def rx_const(self, now):
        v = [m for (t, m, n, _) in self.issue_mma.values() if t >= now - REF_WINDOW_S and n >= REF_MIN_ROWS]
        if len(v) >= 5:
            med = float(np.median(v))
            good = [x for x in v if abs(x - med) <= G.ISSUE_BAD_US]
            if len(good) >= 5:
                self.state["rx_const_us"] = round(float(np.median(good)), 4)
                self.state["rx_const_n"] = len(good)
        return self.state["rx_const_us"]

    def sat_checks(self, ref, now):
        """Each sender's broadcast-clock error where its last two passes agree on it to SAT_AGREE_US: the
        newest pass's, with the two passes' number of issues and the newest one's time. A pass's error is the
        median of its issues' measured minus arc arrival (REF_MIN_ROWS rows or more) less the receiver
        constant, over the SAT_MIN_ISSUES or more within SAT_AGREE_US of it, or None when its issues
        disagree; the state keeps each sender's last two for SAT_CHECK_KEEP_S."""
        by = {}
        for (cat, toe), (t, m, n, prn) in sorted(self.issue_mma.items()):
            if t >= now - REF_WINDOW_S and n >= REF_MIN_ROWS:
                v = by.setdefault(cat, [])
                if v and toe - v[-1][0] > PASS_ISSUES_GAP_S:
                    v.clear()
                v.append((toe, t, m - ref, prn))
        kept = self.state["sat_passes"]
        for cat, v in by.items():
            if len(v) < SAT_MIN_ISSUES:
                continue
            med = float(np.median([e for _, _, e, _ in v]))
            good = [e for _, _, e, _ in v if abs(e - med) <= SAT_AGREE_US]
            p = dict(catnum=int(cat), prn=v[-1][3], n_issues=len(good), t_unix=round(max(t for _, t, _, _ in v), 1),
                     arc_err_us=round(float(np.median(good)), 4) if len(good) >= SAT_MIN_ISSUES else None)
            old = kept.setdefault(str(cat), [])
            if old and v[0][0] - G.GPS_UTC + G.GPS_EPOCH <= old[-1]["t_unix"]:
                old.pop()  # this pass, some issues ago
            kept[str(cat)] = old[-1:] + [p]
        out = []
        for cat in list(kept):
            kept[cat] = [p for p in kept[cat] if p["t_unix"] >= now - SAT_CHECK_KEEP_S]
            if not kept[cat]:
                del kept[cat]
                continue
            e = [p["arc_err_us"] for p in kept[cat]]
            if len(e) == 2 and None not in e and abs(e[0] - e[1]) <= SAT_AGREE_US:
                out.append(dict(kept[cat][1], n_issues=sum(p["n_issues"] for p in kept[cat])))
        return sorted(out, key=lambda k: k["catnum"])

    def cycle(self, now):
        self.read(now)
        segs = G.clock_segments(self.clock())
        if not segs:
            log("no receiver clock yet")
            return
        lib = self.library()
        if now - self.arcs_t >= ARCS_EVERY_S:
            self.arcs, self.arcs_t = G.build_arcs(lib, now - KEEP_ROWS_S, now), now
        terms = []
        for code, d in self.rows.items():
            if code not in lib:
                continue
            R = {k: (np.array(v, dtype=np.int64) if k == "rec_hop" else np.array(v, float)) for k, v in d.items()}
            o = np.argsort(R["t"])
            R = {k: v[o] for k, v in R.items()}
            if R["t"][-1] < now - RECENT_S:
                continue
            ck = G.clock_at(segs, R["t"])
            ok = np.where(np.isfinite(ck))[0]
            if len(ok) < 20:
                continue
            cut = np.where(np.diff(R["t"][ok]) > G.PASS_GAP_S)[0] + 1
            gidx = np.split(ok, cut)[-1]
            for name, entry, sat, omm, idx in G.satellite_passes(R, gidx, lib[code], R["t"]):
                if len(idx) < 20 or R["t"][idx[-1]] < now - RECENT_S:
                    continue
                P = G.make_pass(R, ck, idx, entry, sat)
                if len(P["t"]) < 20:
                    continue
                cat = int(entry["catnum"])
                self.update_ref(P, cat, now)
                prior = self.prior_for(cat, P, sat, omm)
                sel = np.ones(len(P["t"]), bool)
                f = G.fit_prior(P, sel, prior) if prior else G.fit_pass(P, "clk_dt")
                sig = G.sigma_pred_max(f, self.rd_ahead(P, now))
                ended = now - P["t"][-1] >= ENDED_S
                if not prior:
                    full = f["rd_span_mps"] > 8000 and f["clk_err_us"] < 0.05
                else:
                    ff = G.fit_pass(P, "clk_dt")
                    full = ff["rd_span_mps"] > 8000 and ff["clk_err_us"] < 0.05
                    f_full = ff
                if ended and full:
                    src = f if not prior else f_full
                    self.state["prior"][str(cat)] = dict(
                        clk_off_us=src["clk_off_us"], dt_s=src["dt_s"], t_ref=float(np.median(P["t"])),
                        t_end=float(P["t"][-1]), omm=omm, omm_fetch_unix=omm_fetch_unix(omm), name=name,
                        th_lib=P["th_lib"])
                terms.append(self.term(code, name, cat, sat, P, f, sig, prior, ended, now))
        ref = self.rx_const(now)
        out = dict(schema="site-gw-live/1", rx_const_us=ref, rx_const_n=self.state.get("rx_const_n"),
                   clock_offset_us=self.a.clock_offset_us, gate_us=self.a.gate_us,
                   terms=[t for t in terms if t is not None])
        for t in out["terms"]:
            self.finish(t, ref)
        if ref is not None:
            out["arc_checks"] = [
                dict(catnum=cat, prn=prn, toe_gpst=toe, n_rows=n, arc_err_us=round(m - ref, 4))
                for (cat, toe), (t, m, n, prn) in sorted(self.issue_mma.items()) if t >= now - ARC_CHECK_KEEP_S]
            g = now - G.GPS_EPOCH + G.GPS_UTC
            out["sat_clocks"] = [dict(catnum=cat, prn=prn, gpst=round(t, 1), clk_us=round(c + ref, 4))
                                 for cat, (t, c, prn) in sorted(self.sat_clk.items()) if t >= g - CLOCK_KEEP_S]
            out["sat_checks"] = self.sat_checks(ref, now)
        self.write(out, now)

    def term(self, code, name, cat, sat, P, f, sig, prior, ended, now):
        return dict(prn=int(code), name=name, catnum=cat,
                    tle_epoch_gpst=round(G.tle_epoch_unix(sat) - G.GPS_EPOCH + G.GPS_UTC, 3),
                    first_lock_gpst=round(P["first_lock"] - G.GPS_EPOCH + G.GPS_UTC, 1),
                    fit_from_gpst=round(float(P["t"][0]) - G.GPS_EPOCH + G.GPS_UTC, 1),
                    fit_to_gpst=round(float(P["t"][-1]) - G.GPS_EPOCH + G.GPS_UTC, 1),
                    ended=bool(ended), n_rows=int(f["n_rows"]), prior=bool(prior),
                    theta_lib_us=float(P["th_lib"]), clk_off_us=round(f["clk_off_us"], 4),
                    clk_err_us=round(f["clk_err_us"], 4), dt_s=round(f["dt_s"], 5), dt_err_s=round(f["dt_err_s"], 5),
                    sig_pred_us=round(sig, 4), gated=bool(sig <= self.a.gate_us and f["clk_err_us"] <= 0.05))

    def finish(self, t, ref):
        """The table terms (gw_pass_fit.corr_block's form) for a gated term; nothing without a
        measured receiver constant."""
        if not t["gated"] or ref is None:
            t["gated"] = False
            return
        sig = min(max(3.0 * t["sig_pred_us"], CORR_SIG_MIN_US), CORR_SIG_MAX_US)
        theta = t["theta_lib_us"] + t["clk_off_us"] - ref
        t["clk_sigma_s"] = round(sig * 1e-6, 10)
        t["corr"] = dict(along_dt_s=t["dt_s"], dR_m=0.0, dN_m=0.0, clk_s=round(-theta * 1e-6, 12), clk_rate=0.0,
                         clk_ref_gpst=round(0.5 * (t["fit_from_gpst"] + t["fit_to_gpst"]), 1), src="site",
                         dt_err_s=t["dt_err_s"], clk_off_us=t["clk_off_us"], rx_const_us=ref, n_rows=t["n_rows"])

    def write(self, out, now):
        body = json.dumps(out, sort_keys=True)
        if body != self.last_out or now - self.last_write >= HEARTBEAT_S:
            changed = body != self.last_out
            tmp = self.a.out + ".tmp"
            with open(tmp, "w") as fh:
                fh.write(json.dumps(dict(out, generated_unix=round(now, 1)), sort_keys=True))
            os.replace(tmp, self.a.out)
            self.last_out, self.last_write = body, now
            if not changed:
                return self.save_state()
            g = [t for t in out["terms"] if t["gated"]]
            log("terms %d, gated %d (%s); rx_const %s us (n %s)" % (
                len(out["terms"]), len(g), " ".join("%s:%+.3f/%.3f" % (t["name"], t["clk_off_us"], t["sig_pred_us"])
                                                    for t in g), out["rx_const_us"], out["rx_const_n"]))
        self.save_state()

    def save_state(self):
        cut = time.time() - REF_WINDOW_S
        issues = [[cat, toe, t, m, n, prn] for (cat, toe), (t, m, n, prn) in self.issue_mma.items() if t >= cut]
        tmp = self.a.state + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(dict(self.state, issues=issues), fh, sort_keys=True)
        os.replace(tmp, self.a.state)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--every-s", type=float, default=30.0)
    ap.add_argument("--gate-us", type=float, default=0.05)
    ap.add_argument("--omm-dir", default=VM_OMM_DIR, help="the element sets (the VM table builder's)")
    ap.add_argument("--clock-offset-us", type=float, default=G.CLOCK_OFFSET_US,
                    help="the table's arc offset (gw_nav_table --clock-offset-us): the terms' convention")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--no-doppler", action="store_true", help="theta rows only (gw_pass_fit.DOPPLER off)")
    a = ap.parse_args()
    G.DOPPLER = not a.no_doppler
    G.elements_at = newest_elements(a.omm_dir)
    G.CLOCK_OFFSET_US = a.clock_offset_us  # arc_truth's arc arrivals, so rx_const and the terms follow it
    feed = Feed(a)
    while True:
        t = time.time()
        try:
            feed.cycle(t)
        except Exception as e:  # a bad cycle must not end the feed; the outbox keeps its last terms
            log("cycle failed: %r" % (e,))
            if a.once:
                raise
        if a.once:
            break
        time.sleep(max(1.0, a.every_s - (time.time() - t)))


if __name__ == "__main__":
    main()
