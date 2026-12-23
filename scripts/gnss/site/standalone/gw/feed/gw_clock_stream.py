#!/usr/bin/env python3
"""gw_clock_stream.py: once a second, every GuoWang satellite the site is tracking, as the correction
CHORD would apply to the table's TLE record over the next --horizon-s, with that horizon's sigma.

The same fit as gw_pass_feed (gw_pass_fit: theta - theta_lib = clk_off + dt * rdot_i / c over the
pass's rows and their carrier Doppler, with the previous pass as a prior), but run every second on the
rows so far and gated on the predicted error over the horizon alone: a correction refreshed every
second only has to hold for the next few seconds, and that is good to ~0.01-0.05 us within tens of
full-precision rows (kotekan.fp1), long before clk_off and dt separate.

The receiver clock comes from 5 s bins of the GPS L5/L2C code residuals, as gw_pass_fit.rx_clock,
extrapolated along the newest segment's line for at most CLK_EXTRAP_S past its last bin. The priors
and the receiver constant are the file feed's (its --state, read, never written).

One JSON object per satellite per second, as a UDP datagram to --udp HOST:PORT and as a line of --log
when given. With --terms-out the same, as table terms (gw_pass_feed's site-gw-live/1 term form) for
CHORD's gw_nav_table --site-stream, rewritten every second: a term per satellite held now, gated on the
--horizon-s error or, until that fit gates, a first-lock term (below), and a "last_pass" term per satellite from its last pass on the same elements, whose
sigma gw_nav_table grows from SIGMA0_US at SIGMA_RATE_US_H (pass-to-pass clock wander, 12-10).

A first-lock term carries the clock of the newest rows with dt 0, from the site's first locked row on (rows
above the horizon, not the fit's 10 deg): CHORD dead-reckons off the site's lock as the satellite rises
(KV 12-12). Over 63 rises (12-12 00:00-01:22Z, builds/gw_firstlock/replay.py) its error h s on, against the
rows the site measured then, was median / p90 0.011 / 0.061 us at 2 s, 0.044 / 0.155 at 10 s and 0.067 /
0.217 at 30 s from the first row on, under CHORD's half chip (0.244 us); the fit gated a median 43 s (p90
68 s) after first lock. A clk + dt fit on the first rows does worse: its dt is noise.

    gw_clock_stream.py --state /home/kvand/gnss/standalone/run/gw/gw_site_live_state.json \\
        --log /home/kvand/gnss/standalone/run/gw/stream/gw_clock_stream_YYYYMMDD.jsonl [--udp host:port]
"""
import argparse
import json
import os
import socket
import time

import numpy as np

import gw_pass_feed as F
import gw_pass_fit as G

G.CLK_BIN_S = 5.0  # finer than the file feed's 30 s, so the newest clock is seconds old
CLK_EXTRAP_S = 30.0  # past the newest clock bin, at most this far along the segment's line
CLK_FIT_BINS = 6  # bins of the newest segment the extrapolation line is fitted to
ACTIVE_S = 5.0  # a pass with a row this recent is streamed
# The fit uses the pass's last FIT_WINDOW_S: over a whole long pass the two terms cannot absorb the
# TLE's radial error, and the newest rows drift ~0.1 us off the fit (stream_eval, 12-09).
FIT_WINDOW_S = 240.0
# Step this far past each whole second: the obs writers poll on the whole seconds (gnss_observables).
STEP_PHASE_S = 0.35
STATE_EVERY_S = 30.0  # re-read the file feed's state (priors, receiver constant)
START_BACK_BYTES = 120 * 2**20  # start each obs log this far from its end (> F.KEEP_ROWS_S of rows)
# Table terms (--terms-out): gated when the horizon's error is at most GATE_US, whether or not clk_off and
# dt have separated (CHORD sits beside the site: it needs their sum now, not the split); clk_sigma_s 3 x
# the horizon's error, between 0.1 and 0.2 us.
GATE_US = 0.05
SIGMA_MIN_US, SIGMA_MAX_US = 0.1, 0.2
FIT_MIN_ROWS = 5  # rows (at EL_FIT and over) before a pass's first fit; the horizon gate judges the fit
EL_FIT = 10.0  # the fit's rows, as the file feed's (gw_pass_fit.EL_MIN)
EL_STREAM = 0.0  # every row above the horizon is streamed (first-lock terms)
# First-lock terms: the clock of the newest FIRST_ROWS rows, dt 0; their sigma over the horizon (the
# replay's p90 at 10 s) and the clk_sigma_s posted.
FIRST_ROWS = 3
FIRST_SIG_US = 0.155
FIRST_CLK_SIGMA_US = 0.2
# A last-pass prior: its sigma from the pass's end, and how far ahead it is offered (the TLE table's span).
SIGMA0_US, SIGMA_RATE_US_H = 0.05, 0.16
PRIOR_AHEAD_S = 3 * 3600.0


class Stream(F.Feed):
    def __init__(self, a):
        super().__init__(a)
        self.state_t = time.time()
        for tail in self.tails.values():
            for t in (self.state_t - 120, self.state_t):
                path = os.path.join(G.OBS, "%s_%s.jsonl" % (tail.band, time.strftime("%Y%m%d", time.gmtime(t))))
                if os.path.exists(path):
                    tail.offs[path] = max(0, os.path.getsize(path) - START_BACK_BYTES)
        self.sock, self.dest = None, None
        if a.udp:
            host, port = a.udp.rsplit(":", 1)
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.dest = (host, int(port))

    def save_state(self):
        """The file feed owns the state."""

    def refresh_state(self, now):
        if now - self.state_t < STATE_EVERY_S or not os.path.exists(self.a.state):
            return
        try:
            with open(self.a.state) as fh:
                s = json.load(fh)
        except (OSError, ValueError):
            return
        self.state.update(prior=s.get("prior", {}), rx_const_us=s.get("rx_const_us"),
                          rx_const_n=s.get("rx_const_n"))
        self.state_t = now

    def clock_now(self, segs, t):
        """Receiver clock (ns) at unix times t: gw_pass_fit.clock_at, then the newest segment's line
        out to CLK_EXTRAP_S past its last bin."""
        if not segs:
            return np.full(len(t), np.nan)
        ck = G.clock_at(segs, t)
        b, v = segs[-1]
        tc = (b[-CLK_FIT_BINS:] + 0.5) * G.CLK_BIN_S
        if len(tc) >= 2:
            k = np.polyfit(tc - tc[-1], v[-CLK_FIT_BINS:], 1)
            m = np.isnan(ck) & (t > tc[-1]) & (t <= tc[-1] + CLK_EXTRAP_S)
            ck[m] = np.polyval(k, t[m] - tc[-1])
        return ck

    def step(self, now):
        self.read(now)
        self.refresh_state(now)
        lib = self.library()
        ref = self.state.get("rx_const_us")
        segs = G.clock_segments(self.clock())
        out = []
        for code, d in self.rows.items():
            if code not in lib or not d["t"] or d["t"][-1] < now - ACTIVE_S:
                continue
            R = {k: (np.array(v, dtype=np.int64) if k == "rec_hop" else np.array(v, float)) for k, v in d.items()}
            o = np.argsort(R["t"])
            R = {k: v[o] for k, v in R.items()}
            ck = self.clock_now(segs, R["t"])
            ok = np.where(np.isfinite(ck))[0]
            if not len(ok):
                continue
            cut = np.where(np.diff(R["t"][ok]) > G.PASS_GAP_S)[0] + 1
            gidx = np.split(ok, cut)[-1]
            for name, entry, sat, omm, idx in G.satellite_passes(R, gidx, lib[code], R["t"]):
                if R["t"][idx[-1]] < now - ACTIVE_S:
                    continue
                P = G.make_pass(R, ck, idx, entry, sat)
                if not len(P["t"]):
                    continue
                cat = int(entry["catnum"])
                prior = self.prior_for(cat, P, sat, omm)
                sel = (P["t"] >= P["t"][-1] - FIT_WINDOW_S) & (P["el"] >= EL_FIT)
                f, sig = None, np.inf
                if sel.sum() >= FIT_MIN_ROWS:
                    try:
                        f = G.fit_prior(P, sel, prior) if prior else G.fit_pass(P, "clk_dt", sel=sel)
                        sig = G.sigma_pred_max(f, self.rd_horizon(P, now))
                    except np.linalg.LinAlgError:
                        f = None  # too few rows kept by the clipping: a first-lock term this second
                if f is None or not sig <= GATE_US:
                    y = P["y"][-FIRST_ROWS:]
                    f = dict(model="first_lock", clk_off_us=float(np.mean(y)), dt_s=0.0, n_rows=len(y),
                             clk_err_us=float(np.std(y)))
                    sig = FIRST_SIG_US
                m = self.message(code, name, cat, sat, P, f, sig, prior, ref, now)
                m["clk_err_us"] = round(float(f.get("clk_err_us", 0.0)), 4)
                out.append(m)
        self.emit(out, now)
        if self.a.terms_out:
            self.write_terms(out, lib, ref, now)

    def write_terms(self, msgs, lib, ref, now):
        """The table terms (--terms-out): one per satellite held now, then the priors."""
        gps = lambda u: u - G.GPS_EPOCH + G.GPS_UTC
        terms = []
        for m in msgs:
            if "corr" not in m:
                continue
            first = m["model"] == "first_lock"
            gated = first or m["sig_h_us"] <= GATE_US
            sigma_us = FIRST_CLK_SIGMA_US if first else min(SIGMA_MAX_US, max(SIGMA_MIN_US, 3 * m["sig_h_us"]))
            c = dict(m["corr"], clk_ref_gpst=round(gps(m["t_row_unix"]), 3), n_rows=m["n_rows"])
            if first:
                c["src"] = "site-first-lock"
            terms.append(dict(catnum=m["catnum"], prn=m["prn"], name=m["name"], ended=False, gated=gated,
                              tle_epoch_gpst=m["tle_epoch_gpst"], first_lock_gpst=m["first_lock_gpst"],
                              fit_to_gpst=round(gps(m["t_row_unix"]), 3), sig_pred_us=m["sig_h_us"],
                              clk_sigma_s=round(sigma_us * 1e-6, 10), corr=c))
        held = {t["catnum"] for t in terms}
        sats, omm = G.elements_at(now)
        theta_lib = {n: e.get("theta_us") for es in lib.values() for n, e in es}
        for cat, q in (self.state.get("prior") or {}).items():
            cat = int(cat)
            th = q.get("th_lib", theta_lib.get(q.get("name")))  # the theta_lib clk_off was fitted against
            if cat in held or ref is None or th is None or q.get("omm") != omm or cat not in sats:
                continue  # held now, no theta, or fitted on other elements: dt means nothing here
            age_h = (now - q["t_end"]) / 3600.0
            theta = th + q["clk_off_us"] - ref
            corr = dict(along_dt_s=q["dt_s"], dR_m=0.0, dN_m=0.0, clk_s=round(-theta * 1e-6, 12), clk_rate=0.0,
                        clk_ref_gpst=round(gps(q["t_end"]), 3), src="site-prior")
            terms.append(dict(catnum=cat, name=q.get("name"), last_pass=True, ended=True, gated=True,
                              tle_epoch_gpst=round(gps(G.tle_epoch_unix(sats[cat])), 3),
                              first_lock_gpst=round(gps(q["t_end"]) + 300.0, 3),
                              fit_to_gpst=round(gps(now + PRIOR_AHEAD_S), 3),
                              sigma_ref_gpst=round(gps(q["t_end"]), 3), sigma0_s=SIGMA0_US * 1e-6,
                              sigma_rate=SIGMA_RATE_US_H * 1e-6 / 3600.0,
                              clk_sigma_s=round((SIGMA0_US + SIGMA_RATE_US_H * max(0.0, age_h)) * 1e-6, 10),
                              corr=corr))
        doc = dict(schema="site-gw-stream/1", generated_unix=round(now, 3), rx_const_us=ref,
                   clock_offset_us=G.CLOCK_OFFSET_US, terms=terms)
        tmp = self.a.terms_out + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(doc, fh, separators=(",", ":"))
        os.replace(tmp, self.a.terms_out)

    def rd_horizon(self, P, now):
        """Inertial range rates over the next --horizon-s."""
        u = np.arange(now, now + self.a.horizon_s + 1e-6, 1.0)
        g = u - G.GPS_EPOCH + G.GPS_UTC
        L = G.look(G.Grid(P["sat"], g[0] - 30, g[-1] + 30).state, g)
        return L["rdot_i"]

    def message(self, code, name, cat, sat, P, f, sig, prior, ref, now):
        m = dict(v=1, kind="gw-clk", t_gen_unix=round(now, 3), t_row_unix=round(float(P["t"][-1]), 3),
                 prn=int(code), name=name, catnum=cat,
                 tle_epoch_gpst=round(G.tle_epoch_unix(sat) - G.GPS_EPOCH + G.GPS_UTC, 3),
                 first_lock_gpst=round(P["first_lock"] - G.GPS_EPOCH + G.GPS_UTC, 1),
                 n_rows=int(f["n_rows"]), n_dop=int(f.get("n_dop", 0)), model=f["model"], prior=bool(prior),
                 theta_lib_us=float(P["th_lib"]),
                 clk_off_us=round(f["clk_off_us"], 4), dt_s=round(f["dt_s"], 5),
                 horizon_s=self.a.horizon_s, sig_h_us=round(sig, 4), rx_const_us=ref)
        if ref is not None:
            theta = m["theta_lib_us"] + m["clk_off_us"] - ref
            m["corr"] = dict(along_dt_s=m["dt_s"], dR_m=0.0, dN_m=0.0, clk_s=round(-theta * 1e-6, 12),
                             clk_rate=0.0, clk_sigma_s=round(sig * 1e-6, 10), src="site-stream")
        return m

    def emit(self, msgs, now):
        if not msgs or (self.sock is None and not self.a.log):
            return
        lines = [json.dumps(m, separators=(",", ":"), sort_keys=True) for m in msgs]
        if self.sock is not None:
            for s in lines:
                try:
                    self.sock.sendto(s.encode(), self.dest)
                except OSError:
                    pass
        if not self.a.log:
            return
        day = time.strftime("%Y%m%d", time.gmtime(now))
        path = self.a.log.replace("YYYYMMDD", day)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a") as fh:
            fh.write("".join(s + "\n" for s in lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True, help="the file feed's state (read only)")
    ap.add_argument("--log", help="JSONL path; YYYYMMDD is the UTC day (~1 GB a day: tests only)")
    ap.add_argument("--terms-out", help="table terms for gw_nav_table --site-stream, rewritten every step")
    ap.add_argument("--udp", help="HOST:PORT for one datagram per satellite per second")
    ap.add_argument("--horizon-s", type=float, default=10.0)
    ap.add_argument("--every-s", type=float, default=1.0)
    ap.add_argument("--omm-dir", default=F.VM_OMM_DIR, help="the element sets (the VM table builder's)")
    ap.add_argument("--clock-offset-us", type=float, default=G.CLOCK_OFFSET_US)
    ap.add_argument("--no-doppler", action="store_true", help="theta rows only (gw_pass_fit.DOPPLER off)")
    a = ap.parse_args()
    G.DOPPLER = not a.no_doppler
    a.out, a.gate_us = None, None  # Feed's file-output fields, unused here
    G.elements_at = F.newest_elements(a.omm_dir)
    G.CLOCK_OFFSET_US = a.clock_offset_us
    G.EL_MIN = EL_STREAM  # make_pass keeps every row above the horizon; the fit selects EL_FIT and over
    s = Stream(a)
    while True:
        t = time.time()
        try:
            s.step(t)
        except Exception as e:  # a bad second must not end the stream
            F.log("step failed: %r" % (e,))
        now = time.time()
        time.sleep(max(0.05, a.every_s - (now - STEP_PHASE_S) % a.every_s))


if __name__ == "__main__":
    main()
