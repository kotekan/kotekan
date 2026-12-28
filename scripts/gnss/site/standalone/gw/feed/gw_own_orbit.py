#!/usr/bin/env python3
"""GuoWang own orbits: each satellite's orbit fitted to its own decoded broadcast issues, forecast over its
passes of the next HORIZON_S (gw_nav_table.py --own-orbit takes them in place of the TLE records they span).

    gw_own_orbit.py --out gw_own_orbit.json [--state gw_own_orbit_state.json]

A broadcast issue is good to ~1 cm, but only over toe - 100 .. toe + 600 s, so a pass starts on the TLE
(~0.4 km along track, ~11 Hz of Doppler at 1-2 h) until its first issue decodes (p50 34 s, p90 67 s), and a
crossing with no issue stays on it. Here (builds/orbitfc_1213, 12-09..12-13, 114 satellites):
- the orbit: a numerical orbit (EIGEN-6S to degree and order 20, RK8 with a 120 s step, orbit_rk.c), its
  6-element state at the newest issue's toe fitted to every issue of the satellite in the FIT_SPAN_S before
  it, plus a radial offset held at DR_SHELL (the broadcast sits that far above the dynamical orbit that fits
  it; a fit that ignores it drifts ~27 m/h along track);
- this code's forecast from the end of each pass against the later confirmed issues (12-11..12-13,
  builds/ownorbit_1213/backtest3.py), along track p50/p90: 1-3 h 1.8/5.7 m (a fit of two passes or more)
  and 5.6/19 m (one pass), 6-12 h 6.8/17 m and 22/84 m, 12-24 h 39/73 m and 65/329 m; the TLE's
  290-820 / 800-2100 m by its age;
- an issue is used once another of the satellite's confirms it (screen);
- a manoeuvre (DIGUI-97 moved ~330 m along track on 12-13): a new issue further from the standing forecast
  than manoeuvre_m(age) starts the fit window at its own pass from then on.
The clock: the newest issue's af0 + af1 extrapolated, with clk_sigma_s from CLK_SIGMA (the broadcast clock
extrapolated pass to pass, 48 h: |error| p90 64 ns at 1-3 h, 258 ns at 6-12 h, 1.7 us at 12-24 h), or
CLK_SIGMA_TLE_S for an old clock sent again (guowang1202_nav.old_clock). A
few satellites' clocks jump (0.5-280 us between passes): one whose own issues last missed that by
JUMP_X has its largest such miss as clk_sigma_s until a pass starts without one (12-15..12-24, 139
satellites, 5598 pass starts: 62 marked, 22 of the 75 misses over 5 sigma among them).

Every EVERY_S the issues of the last WINDOW_S are read (gw_pass_fit.build_arcs: decoded.jsonl, attributed to
their library satellite by TLE within 20 km), a satellite whose newest issue changed is refitted, and each
fitted satellite's passes over CHORD (guowang_passes.SITE; the site receiver is beside it) in the next
HORIZON_S and within MAX_AGE_S of its fit are written: ITRS position and velocity on the GPST GRID_S grid,
padded PAD_S beyond the horizon, so that one file serves every table built for the site.
"""
import argparse
import ctypes
import json
import math
import os
import subprocess
import time

import numpy as np

import gw_pass_fit as G
import guowang1202_nav as gn  # on the path from gw_pass_fit

HERE = os.path.dirname(os.path.abspath(__file__))
GFC = os.path.join(HERE, "eigen6s_n20.gfc")
NMAX = 20
STEP_S = 120.0
FIT_SPAN_S = 6 * 3600.0
MAX_AGE_S = 30 * 3600.0
WINDOW_S = FIT_SPAN_S + MAX_AGE_S
EVERY_S = 300.0
HORIZON_S = 6 * 3600.0
VIS_STEP_S = 30.0
EL_MIN_DEG = -3.0
PAD_S = 120.0
GRID_S = 10.0
GROUP_GAP_S = 1200.0  # issues further apart start a new pass
ARC = (-100.0, 600.0)
SAMPLE_S = 50.0
CLIP_M = 100.0
# An issue is confirmed by another of the satellite's within NEIGHBOUR_S whose arc puts it within
# AGREE_M of where its own does (an issue is good to ~1 cm over its arc); one with neighbours and
# no such agreement is left out (garbage, mixed pages), one with no neighbour ("alone") is used
# only where the standing orbit puts it within manoeuvre_m.
NEIGHBOUR_S = 600.0
AGREE_M = 20.0
DR_SHELL = {50: 1.83, 86: 1.45}
# The clock's uncertainty by the age of the newest issue (h, s); never above the TLE record's.
CLK_SIGMA = ((0.0, 10e-9), (2.0, 60e-9), (9.0, 260e-9), (18.0, 1.7e-6), (30.0, 3e-6))
CLK_SIGMA_TLE_S = 5e-6
JUMP_X = 10.0


def manoeuvre_m(age_s):
    """A new issue this far along track from the standing forecast is a manoeuvre: 3 x the forecast's
    p90 at that age (two passes or more), at least 50 m."""
    return max(50.0, 3.0 * float(np.interp(age_s / 3600.0, (2.0, 4.5, 9.0, 18.0, 27.0), (6.0, 11.0, 30.0, 84.0, 88.0))))


def clk_sigma_s(age_s, jump_s=0.0):
    h, s = zip(*CLK_SIGMA)
    return max(jump_s, min(CLK_SIGMA_TLE_S, float(np.interp(age_s / 3600.0, h, s))))


def clk_jump_s(arcs):
    """The largest miss (s) of an issue's clock, extrapolated to the next issue, over JUMP_X times
    clk_sigma_s among arcs (one satellite's, toe order); 0 without one, or once a later pass started
    without one."""
    g = groups(arcs)
    jump = 0.0
    for a, b, ga, gb in zip(arcs, arcs[1:], g, g[1:]):
        dt = b["toe_gpst"] - a["toe_gpst"]
        miss = abs(a["eph"].clock(a["w"], a["toe"] + dt) - b["eph"].clock(b["w"], b["toe"]))
        if miss > JUMP_X * clk_sigma_s(dt):
            jump = max(jump, miss)
        elif gb != ga:
            jump = 0.0
    return jump


# ------------------------------------------------------------------ the propagator (orbit_rk.c)
_LIB = []


def lib(cache_dir):
    """orbit_rk.c, built into cache_dir when its .so is missing or older, with DOP853's tableau and the
    EIGEN-6S field set."""
    if _LIB:
        return _LIB[0]
    from scipy.integrate._ivp import dop853_coefficients as dc

    src = os.path.join(HERE, "orbit_rk.c")
    so = os.path.join(cache_dir, "orbit_rk.so")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        os.makedirs(cache_dir, exist_ok=True)
        subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", so + ".tmp", src, "-lm"], check=True)
        os.replace(so + ".tmp", so)
    L = ctypes.CDLL(so)
    dp = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    L.propagate.argtypes = [ctypes.c_int, dp, dp, dp, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_int,
                            dp, dp, dp, dp]
    L.propagate.restype = None
    L.set_field.argtypes = [ctypes.c_int, ctypes.c_double, ctypes.c_double, dp, dp]
    L.set_field.restype = None
    gm, re, C, S = read_field(GFC, NMAX)
    L.set_field(NMAX, gm, re, C.ravel(), S.ravel())
    n = dc.N_STAGES
    _LIB.append((L, np.ascontiguousarray(dc.A[:n, :n], dtype=float).ravel(),
                 np.ascontiguousarray(dc.B, dtype=float), np.ascontiguousarray(dc.C[:n], dtype=float), n))
    return _LIB[0]


def read_field(path, nmax):
    """(GM, radius, C, S) of an ICGEM .gfc to degree and order nmax, unnormalised, C[0, 0] = 1."""
    C = np.zeros((nmax + 1, nmax + 1))
    S = np.zeros((nmax + 1, nmax + 1))
    gm = re = None
    with open(path) as fh:
        for line in fh:
            f = line.split()
            if not f:
                continue
            if f[0] == "earth_gravity_constant":
                gm = float(f[1])
            elif f[0] == "radius":
                re = float(f[1])
            elif f[0] in ("gfc", "gfct"):
                n, m = int(f[1]), int(f[2])
                if n <= nmax and m <= nmax:
                    C[n, m], S[n, m] = float(f[3].replace("D", "e")), float(f[4].replace("D", "e"))
    for n in range(nmax + 1):
        for m in range(n + 1):
            N = math.exp(0.5 * (math.log((1 if m == 0 else 2) * (2 * n + 1)) + math.lgamma(n - m + 1)
                                - math.lgamma(n + m + 1)))
            C[n, m] *= N
            S[n, m] *= N
    C[0, 0] = 1.0
    return gm, re, np.ascontiguousarray(C), np.ascontiguousarray(S)


def propagate(L, X0, t_out, theta0):
    """States X0 (K x 6, TEME, m and m/s) at t = 0 to the times t_out (s, either sign): positions
    K x n x 3 (cubic Hermite between the RK8 steps; 120 s agrees with 30 s to < 1 mm over 30 h)."""
    L, A, B, Cc, S = L
    X0 = np.ascontiguousarray(X0, dtype=float)
    K = X0.shape[0]
    th = np.full(K, theta0)
    at = np.zeros(K)
    t_out = np.asarray(t_out, float)
    out = np.zeros((K, len(t_out), 3))
    for sgn in (-1.0, 1.0):
        sel = np.where((t_out < 0) if sgn < 0 else (t_out >= 0))[0]
        if not len(sel):
            continue
        tq = np.abs(t_out[sel])
        nstep = int(math.ceil(tq.max() / STEP_S)) + 1
        h = sgn * STEP_S
        nodes = np.zeros((nstep + 1, K, 6))
        L.propagate(K, X0, th, at, 0, h, nstep, S, A, B, Cc, nodes.reshape(-1))
        k = np.clip((tq // STEP_S).astype(int), 0, nstep - 1)
        s = ((tq - k * STEP_S) / STEP_S)[:, None, None]
        p0, p1, v0, v1 = nodes[k, :, :3], nodes[k + 1, :, :3], nodes[k, :, 3:], nodes[k + 1, :, 3:]
        s2, s3 = s * s, s * s * s
        p = (2 * s3 - 3 * s2 + 1) * p0 + (s3 - 2 * s2 + s) * h * v0 + (-2 * s3 + 3 * s2) * p1 + (s3 - s2) * h * v1
        out[:, sel, :] = np.transpose(p, (1, 0, 2))
    return out


def broadcast_like(P, dr):
    """The broadcast orbit's positions from the dynamical orbit's P: dr above it."""
    return P + dr * P / np.linalg.norm(P, axis=-1)[..., None]


def fit(L, t_s, p_s, iss, X0, theta0, dr):
    """Gauss-Newton on the 6-element state at t = 0 against the broadcast samples p_s (TEME) at t_s (s
    from the epoch), the radial offset held at dr. An issue (iss labels each sample's) whose rms is
    over max(5 x the median issue's, CLIP_M) is dropped once. Returns (state, rms m, issues dropped)."""
    dx = np.array([1.0, 1.0, 1.0, 1e-3, 1e-3, 1e-3])
    keep = np.ones(len(t_s), bool)
    x = np.array(X0, float)
    dropped = 0
    for rnd in range(2):
        for _ in range(6):
            Sx = np.vstack([x] + [x + np.eye(6)[k] * dx[k] for k in range(6)])
            P = broadcast_like(propagate(L, Sx, t_s, theta0), dr)
            r = (p_s - P[0])[keep].ravel()
            J = np.stack([((P[k + 1] - P[0]) / dx[k])[keep].ravel() for k in range(6)], 1)
            step, *_ = np.linalg.lstsq(J, r, rcond=None)
            x += step
            if np.max(np.abs(step[:3])) < 0.01 and np.max(np.abs(step[3:])) < 1e-5:
                break
        e2 = np.sum((p_s - broadcast_like(propagate(L, x[None], t_s, theta0)[0], dr)) ** 2, 1)
        if rnd:
            break
        ids = np.unique(iss)
        rms_i = np.array([np.sqrt(np.mean(e2[iss == i])) for i in ids])
        bad = ids[rms_i > max(5 * np.median(rms_i), CLIP_M)]
        if not len(bad) or len(bad) == len(ids):
            break
        keep = ~np.isin(iss, bad)
        dropped = len(bad)
    return x, float(np.sqrt(np.mean(e2[keep]))), dropped


# ------------------------------------------------------------------ frames and times
def unix_of_gpst(g):
    return np.asarray(g, float) - G.GPS_UTC + G.GPS_EPOCH


def rotations(u):
    """(ITRS from GCRS, TEME from GCRS) rotations at unix times u: 3 x 3 x n each (skyfield)."""
    import guowang_passes as gp
    from skyfield.framelib import itrs
    from skyfield.sgp4lib import TEME

    t = gp.ts_unix(G.ts(), np.atleast_1d(u))
    return itrs.rotation_at(t), TEME.rotation_at(t)


def itrs_to_teme(u, r):
    Ri, Rt = rotations(u)
    return np.einsum("ijn,nj->ni", Rt, np.einsum("jin,nj->ni", Ri, r))


def teme_to_itrs(u, r):
    Ri, Rt = rotations(u)
    return np.einsum("ijn,nj->ni", Ri, np.einsum("jin,nj->ni", Rt, r))


def gmst82(u):
    import guowang_passes as gp
    from skyfield.sgp4lib import theta_GMST1982

    t = gp.ts_unix(G.ts(), [u])
    return float(theta_GMST1982(t.whole, t.ut1_fraction)[0][0])


def rtn(p, v, d):
    """d (n x 3) in the radial / along / cross frame of p, v (n x 3)."""
    R = p / np.linalg.norm(p, axis=1)[:, None]
    C = np.cross(p, v)
    C /= np.linalg.norm(C, axis=1)[:, None]
    A = np.cross(C, R)
    return np.stack([np.einsum("ij,ij->i", d, R), np.einsum("ij,ij->i", d, A), np.einsum("ij,ij->i", d, C)], 1)


# ------------------------------------------------------------------ issues, fits, forecasts
def samples(arc):
    """An issue's broadcast arc in TEME: (unix times, positions) every SAMPLE_S over toe - 100 .. +600 s,
    and its position and inertial velocity at toe."""
    off = np.concatenate([np.arange(ARC[0], ARC[1] + 0.1, SAMPLE_S), [0.0, -0.5, 0.5]])
    u = float(unix_of_gpst(arc["toe_gpst"])) + off
    p = np.array([arc["eph"].position(arc["w"], arc["toe"] + o) for o in off])
    T = itrs_to_teme(u, p)
    return u[:-3], T[:-3], T[-3], T[-1] - T[-2]


def screen(arcs):
    """Per arc (toe order): "ok", "bad" or "alone" (see NEIGHBOUR_S)."""
    st = ["alone"] * len(arcs)
    for i, a in enumerate(arcs):
        for j in range(i + 1, len(arcs)):
            b = arcs[j]
            dt = b["toe_gpst"] - a["toe_gpst"]
            if dt > NEIGHBOUR_S:
                break
            d = np.linalg.norm(a["eph"].position(a["w"], a["toe"] + dt + 150.0)
                               - b["eph"].position(b["w"], b["toe"] + 150.0))
            for k in (i, j):
                if d < AGREE_M:
                    st[k] = "ok"
                elif st[k] == "alone":
                    st[k] = "bad"
    return st


def in_window(arcs, u0, u1):
    """The arcs whose toe lies in the window their pages were read in (a mis-dated issue's words
    put its toe days off: code 1519, 12-09..12-13)."""
    return [a for a in arcs if u0 - 900.0 <= unix_of_gpst(a["toe_gpst"]) <= u1 + 900.0]


def groups(arcs):
    """Each arc's pass number (arcs in toe order)."""
    g, out = 0, []
    for i, a in enumerate(arcs):
        if i and a["toe_gpst"] - arcs[i - 1]["toe_gpst"] > GROUP_GAP_S:
            g += 1
        out.append(g)
    return out


class Sat:
    """One satellite's standing fit."""

    def __init__(self, cat):
        self.cat = cat
        self.key = None  # (newest toe_gpst, issues in the window) of the standing fit
        self.since_gpst = -np.inf  # the fit window starts here after a manoeuvre
        self.fit = None
        self.check = None

    def forecast_teme(self, L, u):
        """Broadcast-like TEME positions at unix times u from the standing fit."""
        f = self.fit
        return broadcast_like(propagate(L, np.array([f["X"]]), np.asarray(u) - f["epoch_u"], f["theta0"])[0],
                              f["dr"])

    def forecast(self, L, u):
        """Broadcast-like ITRS positions at unix times u from the standing fit."""
        return teme_to_itrs(u, self.forecast_teme(L, u))

    def offset(self, L, arc):
        """The standing forecast less arc's broadcast at its toe: (radial, along, cross) m."""
        _, _, p, v = samples(arc)
        q = self.forecast_teme(L, np.array([float(unix_of_gpst(arc["toe_gpst"]))]))[0]
        return rtn(p[None], v[None], (q - p)[None])[0]

    def update(self, L, arcs, log):
        """Refit on arcs (this satellite's, toe order) when its newest usable issue changed. True if
        refitted."""
        st = screen(arcs)
        usable = []
        for a, k in zip(arcs, st):
            if k == "ok":
                usable.append(a)
            elif k == "alone" and self.fit is not None:
                age = abs(a["toe_gpst"] - self.fit["epoch_gpst"])
                if abs(self.offset(L, a)[1]) <= manoeuvre_m(age):
                    usable.append(a)
        if not usable:
            return False
        newest = usable[-1]
        ok_newest = st[arcs.index(newest)] == "ok"
        if self.fit is not None and newest["toe_gpst"] > self.fit["epoch_gpst"]:
            # the standing forecast against the new issue, before it joins the fit
            d = self.offset(L, newest)
            age = newest["toe_gpst"] - self.fit["epoch_gpst"]
            self.check = dict(age_h=round(age / 3600.0, 2), radial_m=round(float(d[0]), 1),
                              along_m=round(float(d[1]), 1), cross_m=round(float(d[2]), 1),
                              ok=ok_newest)
            if ok_newest and abs(d[1]) > manoeuvre_m(age):
                g = groups(usable)
                self.since_gpst = min(a["toe_gpst"] for a, k in zip(usable, g) if k == g[-1])
                log("%s: MANOEUVRE? new issue %.0f m along track from the %.1f h forecast (limit %.0f m): "
                    "fitting from its pass on" % (newest["name"], d[1], age / 3600.0, manoeuvre_m(age)))
        use = [a for a in usable if a["toe_gpst"] >= max(newest["toe_gpst"] - FIT_SPAN_S, self.since_gpst)]
        key = (newest["toe_gpst"], len(use))
        if key == self.key:
            return False
        epoch_u = float(unix_of_gpst(newest["toe_gpst"]))
        su, sp, iss = [], [], []
        X0 = None
        for i, a in enumerate(use):
            u, p, p0, v0 = samples(a)
            su.append(u)
            sp.append(p)
            iss.append(np.full(len(u), i))
            if a is newest:
                X0 = np.concatenate([p0, v0])
        su, sp, iss = np.concatenate(su), np.concatenate(sp), np.concatenate(iss)
        theta0 = gmst82(epoch_u)
        dr = DR_SHELL[newest["shell"]]
        # the dynamical orbit sits dr below the broadcast one
        X0[:3] -= dr * X0[:3] / np.linalg.norm(X0[:3])
        X, rms, dropped = fit(L, su - epoch_u, sp, iss, X0, theta0, dr)
        self.key = key
        self.fit = dict(X=X.tolist(), epoch_u=epoch_u, epoch_gpst=newest["toe_gpst"], theta0=theta0, dr=dr,
                        rms_m=round(rms, 2), dropped=dropped, n_issues=len(use), n_passes=len(set(groups(use))),
                        span_h=round((newest["toe_gpst"] - use[0]["toe_gpst"]) / 3600.0, 2), prn=newest["prn"],
                        name=newest["name"], shell=newest["shell"], w=newest["w"], toe=newest["toe"],
                        eph=newest["eph"], clk_jump_s=clk_jump_s(usable))
        return True

    def summary(self):
        f = self.fit
        out = {k: f[k] for k in ("prn", "name", "shell", "epoch_gpst", "rms_m", "dropped", "n_issues", "n_passes",
                                 "span_h", "dr", "clk_jump_s")}
        if self.check:
            out["check"] = self.check
        if np.isfinite(self.since_gpst):
            out["since_gpst"] = self.since_gpst
        return out


def site_ecef():
    """CHORD's position (guowang_passes.SITE): ECEF (m), lat and lon (rad)."""
    import guowang_passes as gp
    from gnss_ephemeris import _ecef_of_llh

    S = gp.SITE
    return np.array(_ecef_of_llh(S["lat"], S["lon"], S["h"])), math.radians(S["lat"]), math.radians(S["lon"])


def elevation_deg(rx, lat, lon, P):
    up = np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)])
    d = P - rx
    return np.degrees(np.arcsin(d @ up / np.linalg.norm(d, axis=1)))


def passes(L, s, u0, u1, site):
    """The satellite's passes in [u0, u1] (unix) from its standing fit: [(g0, g1)] GPST on the GRID_S
    grid, padded PAD_S beyond where it is above EL_MIN_DEG."""
    rx, lat, lon = site
    u = np.arange(u0, u1, VIS_STEP_S)
    if not len(u):
        return []
    up = elevation_deg(rx, lat, lon, s.forecast(L, u)) > EL_MIN_DEG
    out = []
    for run in np.split(np.arange(len(u)), np.where(np.diff(up.astype(int)) != 0)[0] + 1):
        if not up[run[0]]:
            continue
        g0 = float(u[run[0]] - PAD_S + G.GPS_UTC - G.GPS_EPOCH)
        g1 = float(u[run[-1]] + PAD_S + G.GPS_UTC - G.GPS_EPOCH)
        out.append((math.floor(g0 / GRID_S) * GRID_S, math.ceil(g1 / GRID_S) * GRID_S))
    return out


def records(L, sats, now_u, site):
    """Each fitted satellite's passes of the next HORIZON_S within MAX_AGE_S of its fit: ITRS position and
    velocity (+-0.5 s) on the GRID_S grid, and the newest issue's clock (without the receiver's offset)
    at the pass's middle with its rate."""
    out = []
    for s in sats.values():
        f = s.fit
        u1 = min(now_u + HORIZON_S, unix_of_gpst(f["epoch_gpst"] + MAX_AGE_S))
        # from an hour back, so that a pass under way is whole
        for g0, g1 in passes(L, s, now_u - 3600.0, u1, site):
            if g1 < now_u + G.GPS_UTC - G.GPS_EPOCH:
                continue
            g = np.arange(g0, g1 + 0.5 * GRID_S, GRID_S)
            u = unix_of_gpst(g)
            q = s.forecast(L, np.concatenate([u, u - 0.5, u + 0.5])).reshape(3, len(u), 3)
            mid = 0.5 * (g0 + g1)
            age = mid - f["epoch_gpst"]
            out.append(dict(catnum=s.cat, prn=f["prn"], name=f["name"], t0_gpst=g0, t1_gpst=float(g[-1]), dt=GRID_S,
                            pos=np.round(q[0], 3).tolist(), vel=np.round(q[2] - q[1], 4).tolist(),
                            clk_s=f["eph"].clock(f["w"], f["toe"] + age), clk_rate=f["w"]["af1"], clk_ref_gpst=mid,
                            clk_sigma_s=CLK_SIGMA_TLE_S if gn.old_clock(f["w"]) else clk_sigma_s(age, f["clk_jump_s"]),
                            fit_epoch_gpst=f["epoch_gpst"], age_s=round(age, 1),
                            source="own"))
    return out


def write(doc, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(doc, fh)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--state", help="the manoeuvre boundaries, kept across restarts")
    ap.add_argument("--cache-dir", default=os.path.join(G.SITE_RUN, "gw", "orbit"),
                    help="where orbit_rk.so is built")
    ap.add_argument("--once", action="store_true", help="one pass, then exit")
    a = ap.parse_args()

    def log(msg):
        print(time.strftime("%H:%M:%S ", time.gmtime()) + msg, flush=True)

    L = lib(a.cache_dir)
    site = site_ecef()
    sats = {}
    if a.state and os.path.exists(a.state):
        with open(a.state) as fh:
            for c, g in json.load(fh).get("since_gpst", {}).items():
                sats.setdefault(int(c), Sat(int(c))).since_gpst = g
    while True:
        t0 = time.time()
        arcs = G.build_arcs(G.library(), t0 - WINDOW_S, t0)
        n_fit = 0
        for cat, A in arcs.items():
            A = in_window(sorted(A, key=lambda x: x["toe_gpst"]), t0 - WINDOW_S, t0)
            if not A:
                continue
            s = sats.setdefault(cat, Sat(cat))
            try:
                n_fit += s.update(L, A, log)
            except (np.linalg.LinAlgError, ValueError) as e:
                log("%s: fit failed (%s)" % (A[-1]["name"], e))
        now_gpst = t0 + G.GPS_UTC - G.GPS_EPOCH
        fitted = {c: s for c, s in sats.items() if s.fit is not None and now_gpst - s.fit["epoch_gpst"] < MAX_AGE_S}
        recs = records(L, fitted, t0, site)
        write(dict(schema="gw-own-orbit/2", generated_unix=round(time.time(), 1),
                   fits={str(c): s.summary() for c, s in sorted(fitted.items())}, records=recs), a.out)
        if a.state:
            write(dict(since_gpst={str(c): s.since_gpst for c, s in sats.items() if np.isfinite(s.since_gpst)}),
                  a.state)
        log("%d satellites fitted (%d refitted), %d records, %.1f s" % (len(fitted), n_fit, len(recs),
                                                                        time.time() - t0))
        if a.once:
            break
        time.sleep(max(1.0, EVERY_S - (time.time() - t0)))


if __name__ == "__main__":
    main()
