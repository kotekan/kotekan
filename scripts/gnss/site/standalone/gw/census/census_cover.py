"""Passes, the coverage model and each pass's outcome for the site GuoWang census (SPEC.md
sections 2.1, 2.3-2.6).

A pass is an object's run above the horizon on a STEP_S grid, kept if it reaches EL_MIN. Each grid
sample carries az, el, range rate, sub-satellite latitude and the separation from CHORD's
boresight. A sample is covered when the satellite owns its PRN in the table, the PRN is searched,
the search was alive, the sky was alive, the expected C/N0 clears the detection threshold with
margin, and the latitude gate is on.
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "feed"))
import gw_pass_fit as G  # noqa: E402  (read only: geometry, site, matching)

STEP_S = 10.0
EL_MIN = G.EL_MIN  # gw_pass_fit.py: the passes the site's terms use
ALIVE_S = 20.0  # 'narrowed search' is logged every 10 s while the search runs
SKY_S = 1800.0  # another GuoWang satellite tracked this close in time: the sky is alive
HB_S = 5.0  # the observables' noise-probe rows come every second: 5 s is four missing rows
STALE_S = 36 * 3600.0  # an object's elements older than this at the pass: N stale_elements. Of the
# gaps between successive sets of a satellite with a code (2026-11-12..12-28, both caches), 0.6 % of
# those of 12-24 h ended with the satellite over MOVED_KM from where the older set put it, 10 % of
# 24-36 h, 22 % of 36-48 h and 71 % over 72 h. The elements are over 36 h old 4 % of the time (over
# 24 h: 12 %, and a third of the satellites on the catalogue's slow days)
MOVED_KM = 5.0  # a set this far from the set before it, at its own epoch: N moved_elements. Sets
# with the same mean motion differ by at most 2.2 km (33,282 pairs up to 96 h apart); a manoeuvre
# by tens to thousands (DIGUI-226 on 12-22: 889 km)
TRACK_MIN_S = 60.0  # a confirmed track: this long within DOP_MATCH_HZ (spec 2.3)
TRACK_MIN_ROWS = 30  # rows come at 1 Hz; half of TRACK_MIN_S must be there
DET_MATCH_HZ = 750.0  # a search detection: the hint's +-500 Hz plus the 250 Hz Doppler step
GATE_LAT = 59.8  # the highest switch latitude seen on the gated polar satellites (spec 2.5)
GATE_SPREAD = 2.0  # the spread of the observed switch latitudes (58.2-59.8 N)
POLAR_INCL_DEG = 60.0  # 'polar or high-inclination': the shells are at 50 deg and ~86 deg
CARR = G.CARR


# --------------------------------------------------------------------------- geometry


def site_frame():
    """(rx ECEF, east, north, up) of the site antenna (rxsite; never printed)."""
    lat, lon, h, rx, up = G.site()
    la, lo = math.radians(lat), math.radians(lon)
    east = np.array([-math.sin(lo), math.cos(lo), 0.0])
    north = np.array([-math.sin(la) * math.cos(lo), -math.sin(la) * math.sin(lo), math.cos(la)])
    return rx, east, north, up


def geodetic_lat(p):
    """Geodetic latitude (deg) of ECEF points p (m), WGS84."""
    a, f = 6378137.0, 1 / 298.257223563
    e2 = f * (2 - f)
    r = np.hypot(p[:, 0], p[:, 1])
    lat = np.arctan2(p[:, 2], r * (1 - e2))
    for _ in range(4):
        n = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
        h = r / np.cos(lat) - n
        lat = np.arctan2(p[:, 2], r * (1 - e2 * n / (n + h)))
    return np.degrees(lat)


def look_grid(p, v, frame):
    """az, el, range rate (ECEF, m/s), latitude and CHORD separation for ITRS p, v (n, 3)."""
    rx, east, north, up = frame
    d = p - rx
    rho = np.linalg.norm(d, axis=1)
    u = d / rho[:, None]
    el = np.degrees(np.arcsin(np.clip(u @ up, -1, 1)))
    az = np.degrees(np.arctan2(u @ east, u @ north)) % 360.0
    rdot = np.einsum("ij,ij->i", u, v)
    return dict(az=az, el=el, rdot=rdot, lat=geodetic_lat(p), sep=G.boresight_sep(p))


def sample(sats, t, frame):
    """{catnum: look_grid} for every satellite at unix times t."""
    from skyfield.framelib import itrs
    import guowang_passes as gp

    tt = gp.ts_unix(G.ts(), t)
    out = {}
    for cat, sat in sats.items():
        pos, vel = sat.at(tt).frame_xyz_and_velocity(itrs)
        out[cat] = look_grid(pos.m.T, vel.m_per_s.T, frame)
    return out


def find_passes(t, geo, set_from, set_to):
    """[(catnum, i0, i1)]: runs of samples with el >= 0 (indices i0..i1 inclusive) that rise inside
    the grid, set in [set_from, set_to) and reach EL_MIN."""
    out = []
    for cat, L in geo.items():
        up = L["el"] >= 0.0
        if not up.any():
            continue
        edges = np.diff(up.astype(int))
        starts = list(np.where(edges == 1)[0] + 1)
        ends = list(np.where(edges == -1)[0])
        if up[0]:
            starts = [0] + starts
        if up[-1]:
            ends = ends + [len(up) - 1]
        for i0, i1 in zip(starts, ends):
            if i0 == 0 or i1 == len(up) - 1:
                continue  # risen before the grid or not yet set
            if not set_from <= t[i1] < set_to or L["el"][i0 : i1 + 1].max() < EL_MIN:
                continue
            out.append((cat, int(i0), int(i1)))
    return out


def doppler_pred(sat, t):
    """(Doppler Hz, el deg) of sat at reception unix times t: gw_pass_fit's TLE geometry (light
    time, Sagnac), -rdot / c * carrier, as gw_pass_fit.satellite_passes matches rows."""
    g = np.asarray(t, float) - G.GPS_EPOCH + G.GPS_UTC
    grid = G.Grid(sat, g[0] - 60, g[-1] + 60)
    L = G.look(grid.state, g)
    return -L["rdot"] / G.C * CARR, L["el"]


# --------------------------------------------------------------------------- the antenna's sky


class BeamModel:
    """Expected C/N0 E = a[sat] + g_gw(el) + r(az, el) (beam_map.py): g the gw_1202 elevation curve
    (5 deg bins), r the GuoWang cells with n >= 50, else the all-systems cells, else 0; below the
    gw_1202 tracked horizon (1st percentile of elevation per 10 deg of azimuth) E is -inf."""

    def __init__(self, d):
        self.az_step, self.el_step = d.get("az_step", 10), d.get("el_step", 5)
        g = d["elevation_curve_db"]["gw_1202"]
        self.g = np.array([np.nan if v is None else v for v in g], float)
        nz, ne = 360 // self.az_step, 90 // self.el_step
        self.r = np.zeros((nz, ne))
        for c in d.get("cells", []):
            self.r[c["az0"] // self.az_step, c["el0"] // self.el_step] = c["resid_db"]
        for c in d.get("gw_cells", []):
            if c["n"] >= 50:
                self.r[c["az0"] // self.az_step, c["el0"] // self.el_step] = c["resid_db"]
        hz = d["horizon_el_p01"]
        h_gw, h_all = hz.get("gw_1202") or [None] * nz, hz.get("all") or [None] * nz
        self.horizon = np.array([a if a is not None else (b if b is not None else EL_MIN) for a, b in zip(h_gw, h_all)])

    def shape(self, az, el):
        """g(el) + r(az, el), -inf below the horizon or where the curve has no value."""
        az, el = np.asarray(az, float), np.asarray(el, float)
        ia = (np.floor(az / self.az_step).astype(int)) % len(self.horizon)
        ie = np.clip(np.floor(el / self.el_step).astype(int), 0, len(self.g) - 1)
        s = self.g[ie] + self.r[ia, ie]
        s = np.where(np.isfinite(s), s, -np.inf)
        return np.where(el >= self.horizon[ia], s, -np.inf)


def c_det_db(eta):
    """The C/N0 at which the search's statistic reaches its threshold: SNR = peak / mean over
    k incoherent 2 ms windows ~ 1 + eta * 10^(C/N0 / 10) * 0.002, so SNR 6 needs
    10 log10(5 / (eta 0.002)) dB-Hz (34.0 at eta 1)."""
    return 10.0 * math.log10(5.0 / (eta * 0.002))


def eta_of(snr, cn0):
    """eta per (detection SNR, concurrent prompt C/N0) pair: (SNR - 1) / (0.002 * 10^(C/N0/10))."""
    return (np.asarray(snr) - 1.0) / (0.002 * 10.0 ** (np.asarray(cn0) / 10.0))


def wilson(k, n, z=1.645):
    """(lower, upper) one-sided 95 % Wilson bounds of a rate k / n."""
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


# --------------------------------------------------------------------------- one pass


def near_any(t, times, tol):
    """True where some value of sorted `times` lies within tol of t."""
    if not len(times):
        return np.zeros(len(t), bool)
    k = np.searchsorted(times, t)
    lo = np.abs(t - times[np.clip(k - 1, 0, len(times) - 1)]) <= tol
    hi = np.abs(times[np.clip(k, 0, len(times) - 1)] - t) <= tol
    return lo | hi


def in_segments(t, seg, tol):
    """True where t lies within tol of one of the sorted, merged [t0, t1] segments (n, 2)."""
    seg = np.asarray(seg, float).reshape(-1, 2)
    t = np.asarray(t, float)
    if not len(seg):
        return np.zeros(len(t), bool)
    k = np.clip(np.searchsorted(seg[:, 0], t + tol, side="right") - 1, 0, len(seg) - 1)
    return (t >= seg[k, 0] - tol) & (t <= seg[k, 1] + tol)


def gate_mask(lat, gate):
    """True where the gate lets the satellite be judged (on-region; no gate: everywhere)."""
    if not gate:
        return np.ones(len(lat), bool)
    return lat >= gate["lat"]


def judge(p, ctx):
    """The pass's coverage and outcome. p: dict(name, t (samples), az, el, lat, own (bool per
    sample), owner (the other owner's name per sample, '' if none), code, cs, prn, gate, off_station,
    a_db, track (matched rows summary or None), short (a shorter matched track), dets (matched
    detections), foreign (unexpected/ambiguous senders), nav (decoded issues)). ctx: dict(prns,
    alive (sorted times), sky (sorted times of other satellites' rows, per PRN excluded by the
    caller), beam, thr, model_ok, cover_min_s, hb (sorted noise-probe seconds), srch (the search
    thread's [t0, t1] segments)); p may carry stale (elements older than STALE_S) and moved (the
    newest set over MOVED_KM from the one before it). Returns dict(cov_s, cov_out_s, own_s, exp,
    out, why)."""
    t, n = p["t"], len(p["t"])
    E = p["a_db"] + ctx["beam"].shape(p["az"], p["el"]) if ctx["beam"] is not None else np.full(n, -np.inf)
    own = p["own"]
    searched = p["prn"] is not None and p["prn"] in ctx["prns"]
    alive = near_any(t, ctx["alive"], ALIVE_S)
    sky = near_any(t, p["sky"], SKY_S)
    # the observables' heartbeat (noise-probe rows) and the search thread's own passes (kotekan);
    # a ctx without them (unit tests of other rules) counts as alive
    hb = near_any(t, ctx["hb"], HB_S) if ctx.get("hb") is not None else np.ones(n, bool)
    srch = in_segments(t, ctx["srch"], ALIVE_S) if ctx.get("srch") is not None else np.ones(n, bool)
    hint = own & searched & alive & hb & srch & sky
    loud = E >= ctx["thr"]
    on = gate_mask(p["lat"], p["gate"])
    cov = hint & loud & on
    cov_out = hint & loud & ~on
    r = dict(own_s=STEP_S * own.sum(), cov_s=STEP_S * cov.sum(), cov_out_s=STEP_S * cov_out.sum(),
             exp=float(np.max(E)) if n else -np.inf, why=None, cov_mask=cov, loud_mask=hint & loud, E=E)
    if p.get("track"):
        r["out"] = "A"
    elif p.get("nav"):
        r["out"] = "A"
    elif p.get("short") or p.get("dets") or p.get("foreign"):
        r["out"] = "U"
    elif p.get("stale"):
        r["out"], r["why"] = "N", "stale_elements"
    elif p.get("moved"):
        r["out"], r["why"] = "N", "moved_elements"
    elif p["code"] is None or p["cs"] not in ("lib", "implied"):
        r["out"], r["why"] = "N", ("off_station" if p.get("off_station") else ("notabled" if p["code"] is not None else "nocode"))
    elif not searched:
        r["out"], r["why"] = "N", "prn_not_searched"
    elif not own.any():
        others = [o for o in p["owner"] if o]
        r["out"] = "N"
        r["why"] = ("owned:" + max(set(others), key=others.count)) if others else "notabled"
    elif not (own & alive).any():
        r["out"], r["why"] = "N", "search_down"
    elif not (own & alive & hb).any():
        r["out"], r["why"] = "N", "obs_down"
    elif not (own & alive & hb & srch).any():
        r["out"], r["why"] = "N", "search_stalled"
    elif not hint.any():
        r["out"], r["why"] = "N", "sky_dead"
    elif not ctx["model_ok"]:
        r["out"], r["why"] = "N", "model"
    elif r["cov_s"] >= ctx["cover_min_s"]:
        r["out"] = "C"
    elif r["cov_out_s"] >= ctx["cover_min_s"]:
        r["out"] = "G"
    elif r["cov_s"] > 0 or r["cov_out_s"] > 0:
        r["out"] = "W"
    else:
        r["out"], r["why"] = "N", "low_el"
    if not ctx["model_ok"] and r["out"] in ("A", "U"):
        r["cov_s"] = 0.0  # no covered opportunity without a model
    return r


def track_summary(t, cn0, dres, el_pass_t, lat_pass):
    """A matched run's summary: t0, t1, span, rows, C/N0 median and max, median Doppler residual,
    latitude range (the pass samples' latitude at the rows)."""
    lat = np.interp(t, el_pass_t, lat_pass)
    c = cn0[np.isfinite(cn0)]
    return dict(t0=float(t[0]), t1=float(t[-1]), s=float(t[-1] - t[0]), n=int(len(t)),
                cn0=[round(float(np.median(c)), 1), round(float(np.max(c)), 1)] if len(c) else None,
                dres=round(float(np.median(np.abs(dres))), 1) if len(dres) else None,
                lat=[round(float(lat.min()), 1), round(float(lat.max()), 1)])


def unheard_segments(t, loud, tr, min_s):
    """Max latitude index ranges [(i0, i1)] of the runs of covered samples (loud: hinted and above
    the threshold, gate ignored) outside the track (30 s margin), at least min_s long."""
    m = loud.copy()
    if tr is not None:
        m &= ~((t >= tr["t0"] - 30.0) & (t <= tr["t1"] + 30.0))
    out, i = [], 0
    while i < len(m):
        if not m[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(m) and m[j + 1]:
            j += 1
        if STEP_S * (j - i + 1) >= min_s:
            out.append((i, j))
        i = j + 1
    return out


def moved_km(old, new):
    """How far the element set `new` lies, at its own epoch, from where `old`, the object's set
    before it, puts the object (km, TEME); None when either does not propagate."""
    m = new.model
    e0, r0, _ = old.model.sgp4(m.jdsatepoch, m.jdsatepochF)
    e1, r1, _ = m.sgp4(m.jdsatepoch, m.jdsatepochF)
    return None if e0 or e1 else float(np.linalg.norm(np.subtract(r0, r1)))


def is_confirmed(tr):
    return tr is not None and tr["s"] >= TRACK_MIN_S and tr["n"] >= TRACK_MIN_ROWS
