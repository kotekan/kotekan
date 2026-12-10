#!/usr/bin/env python3
"""gw_clock_stream.py: once a second, every GuoWang satellite the site is tracking, as the correction
CHORD would apply to the table's TLE record over the next --horizon-s, with that horizon's sigma.

The same fit as gw_pass_feed (gw_pass_fit: theta - theta_lib = clk_off + dt * rdot_i / c over the
pass's rows, with the previous pass as a prior), but run every second on the rows so far and gated
on the predicted error over the horizon alone: a correction refreshed every second only has to hold
for the next few seconds, and that is good to ~0.01-0.05 us within tens of full-precision rows
(kotekan.fp1), long before clk_off and dt separate.

The receiver clock comes from 5 s bins of the GPS L5/L2C code residuals, as gw_pass_fit.rx_clock,
extrapolated along the newest segment's line for at most CLK_EXTRAP_S past its last bin. The priors
and the receiver constant are the file feed's (its --state, read, never written).

One JSON object per satellite per second, as a UDP datagram to --udp HOST:PORT when given and as a
line of --log. This is the site half of the stream; nothing on CHORD reads it yet.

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


class Stream(F.Feed):
    def __init__(self, a):
        super().__init__(a)
        self.state_t = time.time()
        day = time.strftime("%Y%m%d", time.gmtime(self.state_t))
        for tail in self.tails.values():
            path = os.path.join(G.OBS, "%s_%s.jsonl" % (tail.band, day))
            if os.path.exists(path):
                tail.path, tail.off = path, max(0, os.path.getsize(path) - START_BACK_BYTES)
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
            if len(ok) < 20:
                continue
            cut = np.where(np.diff(R["t"][ok]) > G.PASS_GAP_S)[0] + 1
            gidx = np.split(ok, cut)[-1]
            for name, entry, sat, omm, idx in G.satellite_passes(R, gidx, lib[code], R["t"]):
                if len(idx) < 20 or "theta_us" not in entry or R["t"][idx[-1]] < now - ACTIVE_S:
                    continue
                P = G.make_pass(R, ck, idx, entry, sat)
                if len(P["t"]) < 20:
                    continue
                cat = int(entry["catnum"])
                prior = self.prior_for(cat, P, sat, omm)
                sel = P["t"] >= P["t"][-1] - FIT_WINDOW_S
                f = G.fit_prior(P, sel, prior) if prior else G.fit_pass(P, "clk_dt", sel=sel)
                sig = G.sigma_pred_max(f, self.rd_horizon(P, now))
                out.append(self.message(code, name, cat, sat, P, f, sig, prior, ref, now))
        self.emit(out, now)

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
                 n_rows=int(f["n_rows"]), prior=bool(prior), theta_lib_us=float(P["th_lib"]),
                 clk_off_us=round(f["clk_off_us"], 4), dt_s=round(f["dt_s"], 5),
                 horizon_s=self.a.horizon_s, sig_h_us=round(sig, 4), rx_const_us=ref)
        if ref is not None:
            theta = m["theta_lib_us"] + m["clk_off_us"] - ref
            m["corr"] = dict(along_dt_s=m["dt_s"], dR_m=0.0, dN_m=0.0, clk_s=round(-theta * 1e-6, 12),
                             clk_rate=0.0, clk_sigma_s=round(sig * 1e-6, 10), src="site-stream")
        return m

    def emit(self, msgs, now):
        if not msgs:
            return
        lines = [json.dumps(m, separators=(",", ":"), sort_keys=True) for m in msgs]
        if self.sock is not None:
            for s in lines:
                try:
                    self.sock.sendto(s.encode(), self.dest)
                except OSError:
                    pass
        day = time.strftime("%Y%m%d", time.gmtime(now))
        path = self.a.log.replace("YYYYMMDD", day)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a") as fh:
            fh.write("".join(s + "\n" for s in lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True, help="the file feed's state (read only)")
    ap.add_argument("--log", required=True, help="JSONL path; YYYYMMDD is the UTC day")
    ap.add_argument("--udp", help="HOST:PORT for one datagram per satellite per second")
    ap.add_argument("--horizon-s", type=float, default=10.0)
    ap.add_argument("--every-s", type=float, default=1.0)
    ap.add_argument("--omm-dir", default=F.VM_OMM_DIR, help="the element sets (the VM table builder's)")
    ap.add_argument("--clock-offset-us", type=float, default=G.CLOCK_OFFSET_US)
    a = ap.parse_args()
    a.out, a.gate_us = None, None  # Feed's file-output fields, unused here
    G.elements_at = F.newest_elements(a.omm_dir)
    G.CLOCK_OFFSET_US = a.clock_offset_us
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
