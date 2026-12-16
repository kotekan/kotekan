#!/usr/bin/env python3
"""Tracks GnssSqLine's squared lines and sends the mirror rotation of each as MPHS: for
satellites with no known code (SVN 49), whose only phase is the squared carrier's.

Each line's reference carrier is c(t) = -range(t) / lambda - lo_err_hz t, the range from an
orbit (tle:NORAD, from CelesTrak through gnss_oddsat_pointing, or prn:N, the broadcast
ephemeris less the satellite clock). Every --model-s its quadratic goes to the stage's
set_models, which keeps the line inside a dump's bandwidth. A dump's line phase is its
wipe_cycles + arg(z) / 2 pi, so its residual against 2 c(t) does not depend on the posted model.

The receiver clock wanders ~0.03 Hz at twice L2, more than the line's loop can follow at its
S/N, so it is removed first: clk(t), metres, from the L2C chain's fleet ADR (fadr_dop_cycles
lambda less the broadcast range, tropo and satellite clock; deep_snr 10 or more), the median of
each second's step over the satellites, the lines' own PRNs left out. The aided residual
u exp(+i 2 pi 2 clk / lambda) holds only the line's own clock and orbit error, psi(t): acquired
over --acq-s by a periodogram, then tracked by a linear fit over the last --loop-s, in --block-s
blocks.
The rotation is 2 c(t) + psi(t) - 2 clk(t) / lambda; its quadratic over the last --fit-s goes
out as MPHS (mirror_phase's format; prn the line's id: 1000 + SVN for a satellite with no
PRN) to --server and the check stage. A line whose window S/N stays under --lose-snr for
--lose-s reacquires, as a new arc.

    sq_line.py --lines 1049:tle:34661,26:prn:26 [--server HOST:PORT] [--check mirror/check]
"""

import argparse
import json
import os
import time
import urllib.request
from fractions import Fraction

import numpy as np
from sgp4.api import Satrec

import gnss_brdc_supply as bs
import gnss_ephemeris as ge
import gnss_oddsat_pointing as op
from gnss_skytime import site_of
from mirror_phase import Geometry, Stream, fit, get, post

C = 299792458.0
LAM = C / 1227.6e6
SITE_YAML = os.environ.get("GNSS_SITE_YAML", "/home/lwlab/gnss/bladerf/broker/chains_l5.yaml")
GPS_EPOCH_UNIX_S, LEAP_S = 315964800, 18


class SiteGeometry(object):
    """Geometry for a receiver with no mirror band (--band ''): the LO error from bladeRFInput,
    sample 0 at frame0 in GPS time, and the MPHS epoch grid from --channel-hz / --grid-offset-ns."""

    def __init__(self, rest, channel_hz, grid_offset_ns):
        cfg = get(rest + "/config")
        self.fs = Fraction(round(float(cfg["sample_rate"])))
        self.fft_len = int(cfg["fft_length"])
        self.lo_err_hz = float(get(rest + "/bladerf_input/get_config")["lo_err_hz"])
        frame0_ns = int(cfg["gps_time"]["frame0_nano"])
        self.gpst0_ns = frame0_ns - GPS_EPOCH_UNIX_S * 10**9 + LEAP_S * 10**9
        self.grid_offset_ns = int(grid_offset_ns)
        self.period_ns = round(1e9 / float(channel_hz))

    def gpst_ns(self, s):
        return self.gpst0_ns + int(Fraction(s) * 10**9 / self.fs)


def band_geometry(rest, band):
    """mirror_phase's Geometry for a receiver with a mirror band (the MIRR records' grid), with
    the two fields SiteGeometry adds: fft_len and the LO error (bladeRFInput's, as the band's
    get_clock serves it)."""
    geo = Geometry(rest, band)
    geo.fft_len = int(get(rest + "/config")["fft_length"])
    geo.lo_err_hz = float(get(rest + "/" + band + "/get_clock")["lo_err_hz"])
    return geo


def post_json(url, body):
    req = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.load(r)


class Orbit(object):
    """A line's range (m), on a 1 s grid refilled every few minutes, interpolated."""

    def __init__(self, spec, site):
        kind, num = spec.split(":")
        self.kind, self.num, self.site = kind, int(num), site
        self.r = np.array(ge._ecef_of_llh(*site))
        self.sat, self.t_tle, self.eph, self.t_eph = None, 0.0, None, 0.0
        self.grid = self.rng = None

    def _range(self, t):
        if self.kind == "tle":
            if time.time() - self.t_tle > 3600:
                self.sat, self.t_tle = Satrec.twoline2rv(*op.tle(self.num)), time.time()
            p, _ = op.ecef_state(self.sat, t)
            tau = np.linalg.norm(p - self.r) / C
            p, _ = op.ecef_state(self.sat, t - tau)
            return float(np.linalg.norm(p - self.r))
        v = ge.predict_all(self.eph, *self.site, t, tropo=True, sysc="G").get(
            ("G", self.num)
        )
        if v is None:
            return np.nan
        return v["range_m"] + v["tropo_m"] - C * v["sat_clk_s"]

    def range(self, t):
        t = np.atleast_1d(t)
        if self.grid is None or t.min() < self.grid[0] or t.max() > self.grid[-1]:
            if self.kind == "prn" and time.time() - self.t_eph > 600:
                self.eph, self.t_eph = ge.parse_rinex_nav(bs.cached_brdc()), time.time()
            t0 = np.floor(t.min()) - 10
            self.grid = np.arange(t0, t0 + 300.0)
            self.rng = np.array([self._range(x) for x in self.grid])
        return np.interp(t, self.grid, self.rng)


class Clock(object):
    """The receiver clock (m, arbitrary origin) at whole seconds, from the fleet ADR."""

    def __init__(self, site, skip):
        self.site, self.skip = site, skip
        self.eph, self.t_eph = None, 0.0
        self.hist = {}  # prn: [(t, y, arc)]
        self.t, self.clk = [], []

    def add(self, rows, geo, frame0):
        if time.time() - self.t_eph > 600:
            self.eph, self.t_eph = ge.parse_rinex_nav(bs.cached_brdc()), time.time()
        now = time.time()
        sky = ge.predict_all(self.eph, *self.site, now, tropo=True, sysc="G")
        for r in rows:
            p = r.get("prn")
            v = sky.get(("G", p))
            if (
                p in self.skip
                or v is None
                or r.get("fadr_dop_cycles") is None
                or not r.get("fadr_hop")
                or (r.get("deep_snr") or 0) < 10
            ):
                continue
            t = frame0 + int(r["fadr_hop"]) * geo.fft_len / float(geo.fs)
            model = (
                v["range_m"]
                + v["tropo_m"]
                - C * v["sat_clk_s"]
                + v["range_rate_mps"] * (t - now)
            )
            y = -float(r["fadr_dop_cycles"]) * LAM - model
            h = self.hist.setdefault(p, [])
            if not h or t > h[-1][0]:
                h.append((t, y, r["fadr_hop0"]))
            while h and t - h[0][0] > 30:
                h.pop(0)
        # Each whole second after the last that every recent satellite has passed.
        ends = [h[-1][0] for h in self.hist.values() if h and now - h[-1][0] < 10]
        if len(ends) < 3:
            return
        last = np.floor(min(ends))
        T = self.t[-1] + 1 if self.t else last
        while T <= last:
            inc = []
            for h in self.hist.values():
                a = [x for x in h if x[2] == h[-1][2]]
                tt = np.array([x[0] for x in a])
                if len(a) >= 2 and tt[0] <= T - 1 and tt[-1] >= T:
                    yy = np.array([x[1] for x in a])
                    inc.append(np.interp(T, tt, yy) - np.interp(T - 1, tt, yy))
            step = (
                np.median(inc)
                if len(inc) >= 3
                else (self.clk[-1] - self.clk[-2] if len(self.clk) > 1 else 0.0)
            )
            self.t.append(T)
            self.clk.append(self.clk[-1] + step if self.clk else 0.0)
            T += 1
        del self.t[:-600], self.clk[:-600]

    def at(self, t):
        """clk at t, linear past the last second; None before the first."""
        if len(self.t) < 2:
            return None
        tt, cc = np.array(self.t), np.array(self.clk)
        out = np.interp(t, tt, cc)
        late = t > tt[-1]
        return np.where(late, cc[-1] + (cc[-1] - cc[-2]) * (t - tt[-1]), out)


class Line(object):
    """One line's residual blocks, acquisition and loop."""

    def __init__(self, lid, a):
        self.id, self.a = lid, a
        self.bt, self.bz = [], []  # block times and aided sums
        self.acc_t, self.acc_z = [], []
        self.state, self.arc = "acquire", 0
        self.psi0 = self.f = self.t0 = 0.0
        self.snr, self.t_low = 0.0, None
        self.hist = []

    def add(self, t, u):
        """Aided dumps (time-ordered) into --block-s blocks."""
        self.acc_t += list(t)
        self.acc_z += list(u)
        while self.acc_t and self.acc_t[-1] - self.acc_t[0] >= self.a.block_s:
            k = int(np.searchsorted(self.acc_t, self.acc_t[0] + self.a.block_s))
            self.bt.append(float(np.mean(self.acc_t[:k])))
            self.bz.append(complex(np.sum(self.acc_z[:k])))
            del self.acc_t[:k], self.acc_z[:k]
        keep = int(max(self.a.acq_s, self.a.loop_s) / self.a.block_s) + 1
        del self.bt[:-keep], self.bz[:-keep]

    def psi(self, t):
        return self.psi0 + self.f * (t - self.t0)

    def step(self):
        if len(self.bt) < 2:
            return
        t, z = np.array(self.bt), np.array(self.bz)
        if self.state == "acquire":
            if t[-1] - t[0] < self.a.acq_s * 0.95:
                return
            df = np.arange(-self.a.acq_hz, self.a.acq_hz, 0.25 / self.a.acq_s)
            tc = t - t[-1]
            S = np.exp(-2j * np.pi * np.outer(df, tc)) @ z
            P = np.abs(S) ** 2
            k = int(np.argmax(P))
            self.snr = float(np.sqrt(P[k] / np.median(P)))
            if self.snr >= self.a.acq_snr:
                self.state, self.arc = "track", self.arc + 1
                self.f, self.t0 = float(df[k]), float(t[-1])
                self.psi0 = float(np.angle(S[k]) / (2 * np.pi))
                self.t_low, self.hist = None, []
                print(
                    "line %d: acquired %+.3f Hz, S/N %.1f, arc %d"
                    % (self.id, self.f, self.snr, self.arc)
                )
            return
        m = t > t[-1] - self.a.loop_s
        t, z = t[m], z[m]
        e = z * np.exp(-2j * np.pi * self.psi(t))
        noise = np.sqrt(np.sum(np.abs(e) ** 2))
        self.snr = float(abs(e.sum()) / noise) if noise > 0 else 0.0
        if self.snr < self.a.lose_snr:
            self.t_low = self.t_low or t[-1]
            if t[-1] - self.t_low > self.a.lose_s:
                print("line %d: lost (S/N %.1f)" % (self.id, self.snr))
                self.state = "acquire"
            return
        self.t_low = None
        # The phase of each second's sum against the model, fitted with a line; the model moves
        # to it at the window's end, its rate halfway.
        sec = np.floor((t - t[0]) / 1.0).astype(int)
        ts = np.array([t[sec == s].mean() for s in np.unique(sec)])
        ph = np.unwrap(np.angle([e[sec == s].sum() for s in np.unique(sec)])) / (
            2 * np.pi
        )
        if len(ts) < 3:
            return
        c = np.polyfit(ts - t[-1], ph, 1)
        self.psi0, self.t0 = self.psi(t[-1]) + c[1], float(t[-1])
        self.f += 0.5 * c[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rest", default="http://localhost:12048")
    ap.add_argument("--stage", default="sq_line")
    ap.add_argument("--broker", default="http://127.0.0.1:12060")
    ap.add_argument("--chain", default="gps_l2c")
    ap.add_argument("--band", default="mirror/band")
    ap.add_argument("--channel-hz", type=float, default=195312.5, help="MPHS epoch grid, --band '' only")
    ap.add_argument("--grid-offset-ns", type=int, default=0, help="MPHS epoch grid, --band '' only")
    ap.add_argument("--check", default="", help="the mirror check stage, '' for none")
    ap.add_argument("--server", default="", help="HOST:PORT of the MPHS receiver")
    ap.add_argument(
        "--lines", default="1049:tle:34661", help="ID:tle:NORAD or ID:prn:N, ..."
    )
    ap.add_argument("--model-s", type=float, default=2.0)
    ap.add_argument("--block-s", type=float, default=0.1)
    ap.add_argument("--acq-s", type=float, default=30.0)
    ap.add_argument(
        "--acq-hz", type=float, default=2.0, help="the search's reach, squared Hz"
    )
    ap.add_argument("--acq-snr", type=float, default=6.0)
    ap.add_argument("--loop-s", type=float, default=10.0)
    ap.add_argument("--lose-snr", type=float, default=3.0)
    ap.add_argument("--lose-s", type=float, default=30.0)
    ap.add_argument("--fit-s", type=float, default=5.0)
    ap.add_argument("--poll-s", type=float, default=0.5)
    ap.add_argument(
        "--log", default="", help="FILE for each update's rotations, as JSON lines"
    )
    a = ap.parse_args()

    site = site_of(SITE_YAML)
    specs = [x.split(":", 1) for x in a.lines.split(",")]
    orbits = {int(i): Orbit(s, site) for i, s in specs}
    lines = {i: Line(i, a) for i in orbits}
    skip = {int(s.split(":")[1]) for _, s in specs if s.startswith("prn:")}
    clock = Clock(site, skip)
    cfg = get(a.rest + "/config")
    frame0 = int(cfg["gps_time"]["frame0_nano"]) * 1e-9
    stage = a.rest + "/" + a.stage
    st = get(stage + "/get_status")
    centre = int(st["centre_samples"])
    stream = Stream(a.server) if a.server else None
    geo, t_geo, after, t_model, t_print = None, 0.0, 0, 0.0, 0.0
    pend = []  # dumps waiting for the clock
    ref = {}  # line id: c at its first model (keeps the posted carrier small)
    while True:
        time.sleep(a.poll_s)
        try:
            if time.time() - t_geo > 10:
                geo = (band_geometry(a.rest, a.band) if a.band
                       else SiteGeometry(a.rest, a.channel_hz, a.grid_offset_ns))
                t_geo = time.time()
            rows = get(a.broker + "/" + a.chain + "/get_status")
            d = post_json(stage + "/get_dumps", {"after": after})
        except (OSError, RuntimeError, KeyError) as e:
            print("poll:", e)
            continue
        fs, lo_err = float(geo.fs), geo.lo_err_hz
        clock.add(rows, geo, frame0)
        if d["n"]:
            after = d["n"][-1]
            pend.append({k: np.array(v) for k, v in d.items()})

        def carrier(lid, t):
            return -orbits[lid].range(t) / LAM - lo_err * (t - frame0)

        # Models to the stage: each line's carrier quadratic about now (the input is ~0.1 s
        # behind).
        if time.time() - t_model > a.model_s:
            t_now = np.floor(time.time())
            s_now = int(round((t_now - frame0) * fs))
            tt = t_now + np.linspace(-1.0, a.model_s + 3.0, 21)
            models = []
            for lid in orbits:
                c = carrier(lid, tt)
                if not np.all(np.isfinite(c)):
                    continue
                ref.setdefault(lid, np.floor(c[0]))
                p = np.polyfit(tt - t_now, c - ref[lid], 2)
                models.append(
                    {
                        "id": lid,
                        "sample": s_now,
                        "carrier_cycles": float(p[2]),
                        "doppler_hz": float(p[1]),
                        "doppler_hz_per_s": float(2 * p[0]),
                    }
                )
            post(stage + "/set_models", {"models": models})
            t_model = time.time()

        # Dumps the clock covers: residual against 2 c, aided, into the lines.
        while pend:
            b = pend[0]
            t = frame0 + (b["sample0"] + centre) / fs
            if len(clock.t) < 2 or t[-1] > clock.t[-1]:
                break
            pend.pop(0)
            clk = clock.at(t)
            for lid, ln in lines.items():
                m = (b["id"] == lid) & np.isfinite(t)
                if not m.any() or lid not in ref:
                    continue
                z = (b["re"][m] + 1j * b["im"][m]) / b["sigma"][m]
                r = b["wipe_cycles"][m] - 2 * (carrier(lid, t[m]) - ref[lid])
                u = z * np.exp(2j * np.pi * (r + 2 * clk[m] / LAM))
                ok = np.isfinite(u)
                ln.add(t[m][ok], u[ok])
        del pend[:-200]

        models = []
        for lid, ln in lines.items():
            ln.step()
            if ln.state != "track" or not ln.bt:
                continue
            t = ln.bt[-1]
            rot = (
                2 * (carrier(lid, t) - ref[lid])
                + ln.psi(t)
                - 2 * float(clock.at(t)) / LAM
            )
            if not np.all(np.isfinite(rot)):
                # No orbit (set, or no ephemeris): acquire again when it is back.
                ln.state, ln.bt, ln.bz = "acquire", [], []
                continue
            s = int(round((t - frame0) * fs))
            if ln.hist and s <= ln.hist[-1][0]:
                continue  # no new block since the last update
            ln.hist.append((s, float(np.squeeze(rot))))
            if a.log:
                with open(a.log, "a") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "id": lid,
                                "sample": s,
                                "rot": ln.hist[-1][1],
                                "snr": ln.snr,
                                "arc": ln.arc,
                            }
                        )
                        + "\n"
                    )
            while ln.hist and (s - ln.hist[0][0]) / fs > a.fit_s:
                ln.hist.pop(0)
            if len(ln.hist) < 5:
                continue
            mo, rms = fit(ln.hist, geo)
            mo.update(
                prn=lid,
                arc_id=ln.arc,
                fit_rms_cycles=rms,
                fit_span_s=(ln.hist[-1][0] - ln.hist[0][0]) / fs,
            )
            models.append(mo)
        if stream:
            stream.send(models)
        if a.check and models:
            try:
                post(a.rest + "/" + a.check + "/set_phase", models)
            except OSError as e:
                print("set_phase:", e)
        if time.time() - t_print > 10:
            t_print = time.time()
            print(
                time.strftime("%H:%M:%SZ", time.gmtime()),
                " ".join(
                    "%d:%s S/N %.1f f %+.3f" % (i, ln.state, ln.snr, ln.f)
                    for i, ln in lines.items()
                ),
                "clk %d s" % len(clock.t),
                flush=True,
            )


if __name__ == "__main__":
    main()
