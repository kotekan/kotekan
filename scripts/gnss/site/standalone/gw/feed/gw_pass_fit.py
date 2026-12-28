#!/usr/bin/env python3
"""GuoWang per-pass clock offset and along-track shift from the site receiver's gw_1202 rows
(GW fix (a), offline prototype; cs_pass_feed.py's fit carried over to GuoWang).

    gw_pass_fit.py [--day 20261209] [--since HH:MM] [--until HH:MM] [--codes 1586,1554] [--out DIR]

Run on cf06 (/home/kvand/gnss/venv/bin/python3 -I). Reads the site's obs logs (gw_1202, gps_l5,
gps_l2c; parsed once into OUT/cache_DAY.npz), gw/guowang_1202_db.json, gw/decoded.jsonl and the
site's OMM sets; writes OUT/passes_DAY.json and OUT/passes_DAY.txt. Never prints the site.

Per locked gw_1202 row (prompt_lock, not a noise probe) the record's replica phase at its first
sample (phys_chips of cp_rec_chips/dop_rec_hz at rec_hop; 2.046 Mcps, 2046 chips, 1202.025 MHz)
gives the GPST arrival of chip 0, with the receiver clock from the GPS L5 rows (L2C for the whole
ms) per 30 s bin as live_theta.py does, interpolated within the stretches between time-base
re-anchors (receiver restarts step it by tens to hundreds of us; the bins around a step are
dropped). Then

    theta = (t_arr - (range + troposphere) / c) mod 1 ms

with the range from the satellite's TLE: the OMM set the site's table builder had at the time,
skyfield ITRS on a 10 s GPST grid, cubic Hermite, light time and Sagnac (gw_ephem_table.py,
gnss_ephemeris._gw_grid/_sat_geometry), troposphere gnss_atmos's. t_arr is formed modulo 1 ms in
integers: live_theta.py forms it in float64 ns (~1.48e18, spacing 256 ns).

Rows group into passes per code (a gap over 10 min starts a new one); codes are shared, so each
row is given to the library satellite of its code whose TLE Doppler is within 50 Hz of the row's
(the others are kHz off), and a pass is one satellite's run. Per pass (rows above 10 deg):

    theta - theta_lib = clk_off + dt * rdot_i / c

theta_lib the library's theta, rdot_i = u . v_inertial (the range's partial by _gw_state's
along_dt_s, an inertial shift; u . v_ecef is off by up to ~300 m/s), each row weighted by
sigma^2 = FLOOR^2 + qb^2 / 3 (qb the float32-Doppler bound, live_theta.py). Two variants are
fitted for comparison: + dR * u.rhat / c, and + a clock rate.

The clk_dt fit also takes each row's carrier Doppler (DOPPLER; --no-doppler for theta alone): the
measured Doppler dop_rec_hz - carrier_hz_resid less the TLE's, -f_c/c * rdot / (1 + rdot_i/c), is
f0 + dt * d/dt(-f_c/c * rdot_i), with f0 the pass's frequency offset (a prior 0 +- F0_PRIOR_HZ),
at DOP_SIG_HZ per row. clk_off and dt separate only as rdot_i turns, f0 and dt as soon as the
Doppler rate changes. A search-driven row's dop_rec_hz is the table's, and carrier_hz_resid the
carrier measured against it: doppler_rows takes such rows only with DOP_SEARCH_ROWS. dop_rec_hz is
float32: at GuoWang's 23 kHz its spacing is 0.002 Hz.

Validation against the broadcast orbits: every issue in decoded.jsonl (four pages, not a fill
sender) matched to its satellite and shell as gw_nav_table.sender does gives, inside its arc, the
arrival the table's arc predicts (clock af0 + af1 (t - toc) plus --clock-offset-us 0.47). The
median of measured minus arc over all issues is the receiver constant; issues more than
ISSUE_BAD_US from it are not used as truth. Per pass: the terms the arc itself implies, and the
fit's model error against the arc over the pass. Then, as a live feed would run it, the fit
every 30 s on the rows so far and its error over the next 60 / 120 s (and at CHORD's boresight,
30 s on), without and with the satellite's previous pass as a prior (clk_off held, dt advanced
by DT_DRIFT_S_H and moved onto new elements). A pass whose fit pins the model gets the corr block
cs_corr_apply.py would put on its table record (corr_block).
"""
import argparse
import calendar
import glob
import json
import math
import os
import statistics
import sys
import time
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WT = "/home/kvand/gnss/standalone-wt"
BROKER = "/home/kvand/gnss/gnss-broker/python/scripts/gnss"
SITE_RUN = "/home/kvand/gnss/standalone/run"
# Intervals [from_unix, to_unix or null] in which the site kotekan wrote record slot 2 at slot 1's
# float32 Doppler (gnssTrackChain, build fp1): rows there carry no float32-Doppler error, so qb
# is 0. The deploy and rollback steps edit it; a missing file means no such interval.
RECORD_PRECISION = os.path.join(SITE_RUN, "record_precision.json")
os.environ.setdefault("GNSS_SITE_YAML", os.path.join(SITE_RUN, "broker", "chains_l5.yaml"))
sys.path.insert(0, os.path.join(WT, "scripts/gnss/site/standalone/cs/p2_symbols"))
sys.path.insert(0, os.path.join(WT, "python/scripts/gnss"))
sys.path.insert(0, os.path.join(HERE, *[".."] * 6, "python/scripts/gnss/guowang"))
import guowang1202_nav  # noqa: E402,F401  (this checkout's; guowang_passes is gnss-broker's)

sys.path.insert(0, os.path.join(BROKER, "guowang"))
from gnss_broker.trkresid import phys_chips  # noqa: E402
import rxsite  # noqa: E402  (site: used, never printed)

C = 299792458.0
K_US = 1e6 / C  # us per metre
W_E = 7.2921151467e-5  # gnss_ephemeris.OMEGA_E["W"]
FS, HOP = 122880000, 64
HPS = Fraction(FS, HOP)
FRAME0_S = 1795132800  # gps_time frame0 (integer seconds)
GPS_EPOCH, GPS_UTC = 315964800, 18
BDT_GPST = -14.0
CHIP, CARR, LEN = 2046000.0, 1202025000.0, 2046
# The tracker holds GW_1202 as one 2 ms frame, the 2046-chip code then a zeroed data half
# (gnssSignal.hpp), so its code phase resolves the frame half that the code alone cannot.
FRAME_LEN, FRAME_US = 4092, 2000.0
CLK_BIN_S = 30.0
PASS_GAP_S = 600.0
FLOOR = 0.085  # us: cs_pass_feed's floor, refitted below from the arcs
CLOCK_OFFSET_US = 0.47  # gw_nav_table --clock-offset-us on cx40 and on the VM table
OBS = os.path.join(SITE_RUN, "obs")
DB = os.path.join(SITE_RUN, "gw", "guowang_1202_db.json")
DECODED = os.path.join(SITE_RUN, "gw", "decoded.jsonl")
OMM_DIR = "/home/kvand/gnss/standalone/home/.cache/guowang"

iso = lambda u: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(u))
hms = lambda u: time.strftime("%H:%M:%S", time.gmtime(u))


def t_of(line):
    return float(line[5 : line.index(",", 5)])


# --------------------------------------------------------------------------- rows


# search_snr marks a row the search drove (doppler_rows)
ROW_KEYS = ("t", "rec_hop", "cp_rec_chips", "dop_rec_hz", "doppler_hz", "carrier_hz_resid", "cn0_prompt_dbhz",
            "cn0_coh_dbhz", "sat_clk_s", "dll_disc", "search_snr")


def load_gw_rows(path, t0, t1):
    """Locked gw_1202 rows in [t0, t1) as {prn: dict of arrays}."""
    keys = ROW_KEYS
    per = {}
    with open(path) as f:
        for line in f:
            if '"prompt_lock":true' not in line or '"noise_probe":false' not in line:
                continue
            t = t_of(line)
            if not t0 <= t < t1:
                continue
            r = json.loads(line)
            if r.get("rec_hop") is None or r.get("cp_rec_chips") is None or r.get("dop_rec_hz") is None:
                continue
            d = per.setdefault(r["prn"], {k: [] for k in keys})
            for k in keys:
                v = r.get(k)
                d[k].append(np.nan if v is None else v)
    out = {}
    for prn, d in per.items():
        o = np.argsort(d["t"])
        out[prn] = {k: (np.array(v, dtype=np.int64)[o] if k == "rec_hop" else np.array(v, float)[o]) for k, v in d.items()}
    return out


def chain_clock(path, t0, t1, period_s):
    """{bin: clock_ns} from a GPS chain's tracker residuals (live_theta.chain_clock: per
    CLK_BIN_S bin each satellite's median residual, unwrapped onto the median satellite's period,
    trimmed at 60 m, averaged; >= 4 satellites)."""
    per = {}
    period = period_s * C
    with open(path) as f:
        for line in f:
            if '"code_resid_src":"trk"' not in line or '"noise_probe":true' in line:
                continue
            t = t_of(line)
            if not t0 <= t < t1:
                continue
            r = json.loads(line)
            if r.get("code_resid_m") is None or r.get("fleet_present") is False:
                continue
            if r.get("code_resid_sign") != "meas-model":
                continue
            per.setdefault(int(t // CLK_BIN_S), {}).setdefault(r["prn"], []).append(r["code_resid_m"])
    out = {}
    for b, sats in per.items():
        meds = [statistics.median(v) for v in sats.values()]
        m0 = statistics.median(meds)
        vals = [m0 + (v - m0 + period / 2) % period - period / 2 for v in meds]
        m1 = statistics.median(vals)
        kept = [v for v in vals if abs(v - m1) <= 60.0]
        if len(kept) >= 4:
            out[b] = (statistics.fmean(kept) / C * 1e9, len(kept))
    return out


def rx_clock(day, t0, t1):
    """{bin: clock_ns}: L5's per bin, its whole ms from L2C where L2C has the bin
    (live_theta.l2c_clock)."""
    fine = chain_clock(os.path.join(OBS, "gps_l5_%s.jsonl" % day), t0, t1, 1e-3)
    ms = chain_clock(os.path.join(OBS, "gps_l2c_%s.jsonl" % day), t0, t1, 20e-3)
    out = {}
    for b, (v, n) in fine.items():
        out[b] = v + round(((ms[b][0] - v) if b in ms else 0.0) / 1e6) * 1e6
    return out, fine, ms


def load_cached(day, t0, t1, cache):
    """Rows and clock, parsed once into an npz cache (the logs are hundreds of MB)."""
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        if float(z["t0"]) == t0 and float(z["t1"]) == t1:
            return z["rows"].item(), z["clk"].item(), z["l5"].item(), z["l2c"].item()
    rows = load_gw_rows(os.path.join(OBS, "gw_1202_%s.jsonl" % day), t0, t1)
    clk, l5, l2c = rx_clock(day, t0 - 120, t1 + 120)
    np.savez(cache, t0=t0, t1=t1, rows=np.array(rows, dtype=object), clk=np.array(clk, dtype=object),
             l5=np.array(l5, dtype=object), l2c=np.array(l2c, dtype=object))
    return rows, clk, l5, l2c


CLK_JUMP_NS = 200.0  # a step this big between bins is a time-base re-anchor (a receiver restart)
CLK_SETTLE_BINS = 4  # bins dropped after a re-anchor: the clock moves by ~100-200 ns for ~1.5 min


def clock_segments(clk):
    """[(bins, values)] of the receiver clock between time-base re-anchors (steps over
    CLK_JUMP_NS or gaps over 2 bins), each less its first CLK_SETTLE_BINS bins and its last bin
    (a bin holding the step mixes the two time bases)."""
    bins = np.array(sorted(clk))
    v = np.array([clk[b] for b in bins])
    cut = np.where((np.abs(np.diff(v)) > CLK_JUMP_NS) | (np.diff(bins) > 2))[0] + 1
    segs = []
    for i, (b, x) in enumerate(zip(np.split(bins, cut), np.split(v, cut))):
        lo = CLK_SETTLE_BINS if i > 0 else 0
        b, x = b[lo:-1], x[lo:-1]
        if len(b) >= 2:
            segs.append((b, x))
    return segs


def clock_at(segs, t):
    """Receiver clock (ns) at unix times t: linear between bin centres inside one segment of
    clock_segments, NaN outside every segment (no bridging of a re-anchor)."""
    out = np.full(len(t), np.nan)
    for b, v in segs:
        tc = (b + 0.5) * CLK_BIN_S
        m = (t >= tc[0] - 0.5 * CLK_BIN_S) & (t <= tc[-1] + 0.5 * CLK_BIN_S)
        out[m] = np.interp(t[m], tc, v)
    return out


def arrivals(R, clk_ns):
    """(t_arr_gpst_s, t_arr_ms_ns, qb_us, t_arr_frame_ns) per row: the GPST arrival of chip 0 (s,
    float, for the geometry), the same modulo 1 ms and modulo the 2 ms frame in ns, formed without
    the float64 spacing of ~1.5e18 ns: frame0 is a whole second, and a hop is 3125/6 ns exactly.
    The frame's whole ms needs the receiver clock's, which rx_clock takes from L2C."""
    hop = R["rec_hop"]
    ph2 = np.array([phys_chips(c, d, int(h), HPS, CHIP, CARR, FRAME_LEN)
                    for c, d, h in zip(R["cp_rec_chips"], R["dop_rec_hz"], hop)])
    ph = ph2 % LEN
    rx_ms_ns = (hop * 3125 % 6000000).astype(float) / 6.0  # (rec_hop * 3125/6 ns) mod 1 ms, exact to 1/6 ns
    t_ms_ns = rx_ms_ns - clk_ns - ph / CHIP * 1e9  # mod 1 ms taken later
    t_fr_ns = (hop * 3125 % 12000000).astype(float) / 6.0 - clk_ns - ph2 / CHIP * 1e9  # mod 2 ms later
    t_gpst = (FRAME0_S - GPS_EPOCH + GPS_UTC) + hop * (HOP / FS) - clk_ns * 1e-9 - ph / CHIP
    ulp = np.spacing(np.abs(R["dop_rec_hz"]).astype(np.float32)).astype(float)
    qb = hop / float(HPS) * ulp / 2 / CARR * 1e6
    qb[exact_rows(np.asarray(R["t"], float))] = 0.0
    return t_gpst, t_ms_ns, qb, t_fr_ns


def exact_rows(t_unix, path=RECORD_PRECISION):
    """True where a row's time falls in a RECORD_PRECISION interval."""
    out = np.zeros(len(t_unix), bool)
    try:
        with open(path) as fh:
            spans = json.load(fh)["exact"]
    except (OSError, ValueError, KeyError):
        return out
    for a, b in spans:
        out |= (t_unix >= a) & (t_unix < (np.inf if b is None else b))
    return out


# --------------------------------------------------------------------------- elements and geometry

_TS = []


def ts():
    if not _TS:
        from skyfield.api import load

        _TS.append(load.timescale())
    return _TS[0]


def omm_sets(omm_dir=OMM_DIR):
    """[(fetch unix, path)] of the site's OMM CSVs, oldest first (gw_ephem_table --fetch keeps them
    under the fetch time)."""
    out = []
    for p in glob.glob(os.path.join(omm_dir, "gp_hulianwang_*.csv")):
        s = os.path.basename(p)[len("gp_hulianwang_") : -4]
        out.append((calendar.timegm(time.strptime(s, "%Y%m%dT%H%M%SZ")), p))
    return sorted(out)


_SATS = {}


def elements_at(t_unix, omm_dir=OMM_DIR):
    """{catnum: EarthSatellite} from the newest OMM set fetched at or before t_unix (what the
    site's table builder had), and that set's path."""
    import guowang_passes as gp

    sets = omm_sets(omm_dir)
    cand = [p for u, p in sets if u <= t_unix] or [sets[0][1]]
    path = cand[-1]
    if path not in _SATS:
        _SATS[path] = {int(s.model.satnum): s for s in gp.read_omm(path, ts(), name_filter="")}
    return _SATS[path], path


def tle_epoch_unix(sat):
    return float(sat.epoch.utc_datetime().timestamp())


class Grid:
    """A satellite's ITRS position/velocity on a 10 s GPST grid (gw_ephem_table.state_grid),
    read as gnss_ephemeris._gw_grid reads it, with _gw_state's along_dt_s shift."""

    STEP = 10.0

    def __init__(self, sat, g0, g1):
        from skyfield.framelib import itrs
        import guowang_passes as gp

        g0 = math.floor(g0 / self.STEP) * self.STEP
        n = int(math.ceil((g1 - g0) / self.STEP)) + 1
        utc0 = g0 - GPS_UTC + GPS_EPOCH
        t = gp.ts_unix(ts(), [utc0 + k * self.STEP for k in range(n)])
        pos, vel = sat.at(t).frame_xyz_and_velocity(itrs)
        self.g0, self.n = g0, n
        self.p, self.v = pos.m.T.copy(), vel.m_per_s.T.copy()

    def state(self, g, dt=0.0):
        """ITRS position, velocity at GPST g (array), the satellite moved dt s along its inertial
        orbit (_gw_state)."""
        x = (np.asarray(g, float) + dt - self.g0) / self.STEP
        k = np.clip(np.floor(x).astype(int), 0, self.n - 2)
        s = (x - k)[:, None]
        s2, s3 = s * s, s * s * s
        h00, h10, h01, h11 = 2 * s3 - 3 * s2 + 1, s3 - 2 * s2 + s, -2 * s3 + 3 * s2, s3 - s2
        d00, d10, d01, d11 = 6 * s2 - 6 * s, 3 * s2 - 4 * s + 1, -6 * s2 + 6 * s, 3 * s2 - 2 * s
        p0, p1, v0, v1 = self.p[k], self.p[k + 1], self.v[k], self.v[k + 1]
        h = self.STEP
        p = h00 * p0 + h10 * h * v0 + h01 * p1 + h11 * h * v1
        v = (d00 * p0 + d10 * h * v0 + d01 * p1 + d11 * h * v1) / h
        if dt:
            p, v = rotz(p, W_E * dt), rotz(v, W_E * dt)
        return p, v


def rotz(p, a):
    """Rotate about z by +a (gnss_ephemeris._gw_state's turn back by the Earth's rotation)."""
    c, s = np.cos(a), np.sin(a)
    return np.stack([p[:, 0] * c - p[:, 1] * s, p[:, 0] * s + p[:, 1] * c, p[:, 2]], 1)


_SITE = []


def site():
    if not _SITE:
        (lat, lon, h), xyz, up = rxsite.rx_ecef()
        _SITE.append((lat, lon, h, np.asarray(xyz, float), np.asarray(up, float)))
    return _SITE[0]


def look(state_fn, g_rx):
    """Light time and Sagnac (gnss_ephemeris._sat_geometry) for reception GPST g_rx (array):
    dict(rho, el, rdot (ECEF velocity), rdot_i (inertial: the along_dt_s partial), ur, un, tropo,
    p (transmit position in the reception frame))."""
    lat, lon, h, rx, up = site()
    tau = np.full(len(g_rx), 0.006)
    for _ in range(3):
        p, v = state_fn(g_rx - tau)
        th = W_E * tau
        pr = rotz(p, -th)
        d = pr - rx
        rho = np.linalg.norm(d, axis=1)
        tau = rho / C
    vr = rotz(v, -th)
    u = d / rho[:, None]
    el = np.degrees(np.arcsin(u @ up))
    vin = vr + np.cross([0.0, 0.0, W_E], pr)
    rhat = pr / np.linalg.norm(pr, axis=1)[:, None]
    nh = np.cross(pr, vin)
    nh /= np.linalg.norm(nh, axis=1)[:, None]
    import gnss_atmos  # the broker's Saastamoinen slant delay (dead-reckon --tropo default)

    zen = gnss_atmos.tropo_zenith_m(lat, h)
    tropo = np.array([zen * gnss_atmos.tropo_mapping(max(e, 3.0)) for e in el])
    return dict(rho=rho, el=el, rdot=np.einsum("ij,ij->i", u, vr), rdot_i=np.einsum("ij,ij->i", u, vin),
                ur=np.einsum("ij,ij->i", u, rhat), un=np.einsum("ij,ij->i", u, nh), tropo=tropo, p=pr, v=vr)


def doppler_tle(state_fn, g_rx, L, h=0.5):
    """The carrier Doppler (Hz) at reception GPST g_rx, -f_c/c * d(rho)/dt = -f_c/c * rdot / (1 +
    rdot_i/c) with L = look(state_fn, g_rx), and its partial by along_dt_s (Hz per s),
    -f_c/c * d(rdot_i)/dt by central difference over +-h s at L's light time."""
    rx = site()[3]
    th = W_E * L["rho"] / C
    rdi = []
    for s in (h, -h):
        p, v = state_fn(g_rx + s - L["rho"] / C)
        pr = rotz(p, -th)
        d = pr - rx
        u = d / np.linalg.norm(d, axis=1)[:, None]
        rdi.append(np.einsum("ij,ij->i", u, rotz(v, -th) + np.cross([0.0, 0.0, W_E], pr)))
    return -CARR / C * L["rdot"] / (1.0 + L["rdot_i"] / C), -CARR / C * (rdi[0] - rdi[1]) / (2 * h)


BORESIGHT = (180.0, 62.70)  # CHORD's dish pointing (guowang_passes.BORESIGHT), az/el deg


def boresight_sep(p):
    """Angle (deg) of each satellite position p (ITRS, m) from CHORD's boresight as seen from the
    site receiver (CHORD is ~80 m away: the same to a few arcseconds)."""
    lat, lon, h, rx, up = site()
    la, lo = math.radians(lat), math.radians(lon)
    east = np.array([-math.sin(lo), math.cos(lo), 0.0])
    north = np.array([-math.sin(la) * math.cos(lo), -math.sin(la) * math.sin(lo), math.cos(la)])
    az, el = (math.radians(x) for x in BORESIGHT)
    b = math.cos(el) * math.sin(az) * east + math.cos(el) * math.cos(az) * north + math.sin(el) * up
    d = p - rx
    u = d / np.linalg.norm(d, axis=1)[:, None]
    return np.degrees(np.arccos(np.clip(u @ b, -1, 1)))


def wrap_us(x, period=1000.0):
    return (np.asarray(x) + period / 2) % period - period / 2


# --------------------------------------------------------------------------- satellites and passes


def library(path=DB):
    """{code: [(name, entry)]} of the library satellites with a code (PRN = G2' phase + 1)."""
    with open(path) as fh:
        db = json.load(fh)["satellites"]
    by = {}
    for n, s in db.items():
        if s.get("g2_phase") is not None and s.get("catnum") is not None:
            by.setdefault(int(s["g2_phase"]) + 1, []).append((n, s))
    return by


DOP_MATCH_HZ = 50.0  # a row belongs to the candidate whose TLE Doppler is this close (others are kHz off)
SPLIT_GAP_S = 60.0


def satellite_passes(R, idx, cands, t_clk):
    """[(name, entry, sat, omm_path, rows)] for the rows idx of one code's gap-defined pass: each
    row goes to the library satellite of the code whose TLE Doppler (-rdot/c * carrier) is within
    DOP_MATCH_HZ of dop_rec_hz (the code is shared: a satellite hands over to another within
    minutes); runs of one satellite split at gaps over SPLIT_GAP_S."""
    sats, path = elements_at(R["t"][idx[0]])
    g = (FRAME0_S - GPS_EPOCH + GPS_UTC) + R["rec_hop"][idx] * (HOP / FS)
    best = np.full(len(idx), -1)
    bestr = np.full(len(idx), np.inf)
    objs = []
    for j, (n, s) in enumerate(cands):
        sat = sats.get(int(s["catnum"]))
        objs.append(sat)
        if sat is None:
            continue
        grid = Grid(sat, g[0] - 60, g[-1] + 60)
        L = look(grid.state, g)
        r = np.abs(R["dop_rec_hz"][idx] - (-L["rdot"] / C * CARR))
        m = (r < bestr) & (r < DOP_MATCH_HZ) & (L["el"] > -2)
        best[m], bestr[m] = j, r[m]
    out = []
    t = R["t"][idx]
    k0 = 0
    for k in range(1, len(idx) + 1):
        if k == len(idx) or best[k] != best[k0] or t[k] - t[k - 1] > SPLIT_GAP_S:
            if best[k0] >= 0:
                n, s = cands[best[k0]]
                out.append((n, s, objs[best[k0]], path, idx[k0:k]))
            k0 = k
    # merge runs of one satellite that a few unmatched rows split
    merged = []
    for p in out:
        if merged and merged[-1][0] == p[0] and t_clk[p[4][0]] - t_clk[merged[-1][4][-1]] <= SPLIT_GAP_S:
            q = merged[-1]
            merged[-1] = (q[0], q[1], q[2], q[3], np.concatenate([q[4], p[4]]))
        else:
            merged.append(p)
    return merged


# --------------------------------------------------------------------------- broadcast arcs


def is_fill(payload):
    """gw_nav_table.is_fill: a fill page's last 24 bytes all read 0x2d + 8 (page - 1)."""
    b = np.packbits(np.asarray(payload[0][: len(payload[0]) // 8 * 8], dtype=np.uint8))
    return bool(np.all(b[-24:] == 0x2D + 8 * (payload[1] - 1)))


def seek_time(fh, t):
    """Moves fh, a binary file of decoded.jsonl's lines (in t_unix order), to the first line at t or
    later, or up to 64 kB before it."""
    lo, hi = 0, os.fstat(fh.fileno()).st_size
    while hi - lo > 65536:
        mid = (lo + hi) // 2
        fh.seek(mid)
        fh.readline()
        try:
            early = json.loads(fh.readline())["t_unix"] < t
        except (ValueError, KeyError):
            early = False
        lo, hi = (mid, hi) if early else (lo, mid)
    fh.seek(lo)
    if lo:
        fh.readline()


def gpst_bdt(week, sow):
    return (week + 1356) * 604800.0 + sow - BDT_GPST


def build_arcs(lib, t0, t1, path=DECODED):
    """{catnum: [arc]} from the receiver's decoded subframes (gw_nav_table's --log): every issue
    with its four pages, not a fill sender, matched to the library satellite of its code and the
    shell that put it within 20 km of that satellite's TLE (gw_nav_table.sender). An arc is
    dict(prn, catnum, name, shell, w, toe_gpst, eph); it is valid toe - 100 s .. toe + 600 s. An
    issue without a clock (guowang1202_nav.has_clock) is left out."""
    import guowang1202_nav as gn

    ephs = {}
    with open(path, "rb") as fh:
        seek_time(fh, t0 - 900)
        for line in fh:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get("t_unix", 0) > t1 + 900:
                break
            if d.get("t_unix", 0) < t0 - 900:
                continue
            bits = np.frombuffer(d["payload"].encode(), dtype=np.uint8) - 48
            if is_fill((bits, d["page"])):
                continue
            sf = gn.Subframe(0, 1, d["page"], d["sow"], bits)
            ephs.setdefault(d["prn"], gn.Ephemeris(shell=50)).add(sf)
    arcs = {}
    issues = [(prn, toe, e) for prn, e in sorted(ephs.items()) for toe in sorted(e.pages)]
    for prn, toe, eph in issues:
        if not eph.complete(toe):
            continue
        w = eph.words(toe)
        if not gn.has_clock(w):
            continue
        g_toe = gpst_bdt(int(w["week"]), toe)
        u_toe = g_toe - GPS_UTC + GPS_EPOCH
        sats, _ = elements_at(u_toe)
        best = None
        for n, s in lib.get(prn, []):
            sat = sats.get(int(s["catnum"]))
            if sat is None:
                continue
            grid = Grid(sat, g_toe - 20, g_toe + 20)
            p_tle = grid.state(np.array([g_toe]))[0][0]
            for shell in gn.SHELL:
                p = gn.Ephemeris(shell=shell).position(w, toe)
                dd = float(np.linalg.norm(p - p_tle))
                if dd < 20e3 and (best is None or dd < best[0]):
                    best = (dd, n, s, shell)
        if best is None:
            continue
        arcs.setdefault(int(best[2]["catnum"]), []).append(
            dict(prn=prn, catnum=int(best[2]["catnum"]), name=best[1], shell=best[3], w=w, toe=toe,
                 toe_gpst=g_toe, eph=gn.Ephemeris(shell=best[3]), tle_sep_m=round(best[0])))
    return arcs


def arc_for(arcs, g):
    """Per GPST in g, the arc whose toe is nearest among those valid there (index or -1)."""
    best = np.full(len(g), -1)
    dist = np.full(len(g), np.inf)
    for j, a in enumerate(arcs):
        x = g - a["toe_gpst"]
        m = (x >= -100) & (x <= 600) & (np.abs(x - 250) < dist)
        best[m], dist[m] = j, np.abs(x - 250)[m]
    return best


def arc_state_fn(a):
    """state_fn for look(): the broadcast orbit's ECEF position (velocity by central difference)."""
    w, eph = a["w"], a["eph"]
    base = (int(w["week"]) + 1356) * 604800.0 - BDT_GPST

    def fn(g):
        sow = g - base
        p = np.array([eph.position(w, s) for s in sow])
        v = np.array([eph.position(w, s + 0.5) - eph.position(w, s - 0.5) for s in sow])
        return p, v

    return fn


def arc_clock_s(a, g):
    w = a["w"]
    sow = g - ((int(w["week"]) + 1356) * 604800.0 - BDT_GPST)
    return np.array([a["eph"].clock(w, s) for s in sow])


# --------------------------------------------------------------------------- the fit


def wfit(A, y, sig, clip=4.0, iters=5, blk=None, prior=None):
    """Weighted least squares with clipping at clip x the MAD of the normalised residuals, each block
    of rows (blk: 0 theta, 1 Doppler; None: all theta) on its own, and Gaussian priors as pseudo-rows
    prior = (Ap, yp), already normalised and never clipped. The final solve and the covariance weight
    each block by 1 / max(chi_b, 1), the priors with the theta block: (sol, errors, keep, chi of the
    theta block, unweighted rms of the kept theta rows, cov, chi of the Doppler block or None)."""
    blk = np.zeros(len(y), int) if blk is None else blk
    Ap, yp = prior if prior is not None else (np.zeros((0, A.shape[1])), np.zeros(0))
    Aw, yw = A / sig[:, None], y / sig
    keep = np.ones(len(y), bool)
    for _ in range(iters):
        sol, *_ = np.linalg.lstsq(np.vstack([Aw[keep], Ap]), np.append(yw[keep], yp), rcond=None)
        res = yw - Aw @ sol
        for b in np.unique(blk):
            m = blk == b
            s = 1.4826 * np.median(np.abs(res[keep & m] - np.median(res[keep & m])))
            keep[m] = np.abs(res[m]) < clip * max(s, 1e-6)
    sol, *_ = np.linalg.lstsq(np.vstack([Aw[keep], Ap]), np.append(yw[keep], yp), rcond=None)
    res = yw - Aw @ sol
    chi = {b: float(res[keep & (blk == b)].std()) if (keep & (blk == b)).any() else 1.0 for b in np.unique(blk)}
    sc = np.array([max(chi[b], 1.0) for b in blk])
    c0 = max(chi.get(0, 1.0), 1.0)
    M = np.vstack([Aw[keep] / sc[keep, None], Ap / c0])
    sol, *_ = np.linalg.lstsq(M, np.append(yw[keep] / sc[keep], yp / c0), rcond=None)
    cov = np.linalg.inv(M.T @ M)
    k0 = keep & (blk == 0)
    return sol, np.sqrt(np.diag(cov)), keep, chi.get(0, 0.0), float((y - A @ sol)[k0].std()), cov, chi.get(1)


MODELS = {"clk_dt": ("clk", "dt"), "clk_dt_dR": ("clk", "dt", "dR"), "clk_dt_rate": ("clk", "dt", "rate")}


def design(L, t, model, t_ref):
    cols = {"clk": np.ones(len(t)), "dt": K_US * L["rdot_i"], "dR": K_US * L["ur"], "dN": K_US * L["un"],
            "rate": (t - t_ref) * 1e-3}  # rate in ns/s
    return np.stack([cols[c] for c in MODELS[model]], 1)


# The Doppler block (clk_dt only): each row's measured carrier Doppler less the TLE's (make_pass),
# dres = f0 + dt * drate, with f0 (Hz) the pass's frequency offset, fitted with the theta rows.
# DOPPLER = False is the theta-only fit. Per row the Doppler scatters 0.12-0.18 Hz (MAD) about the
# broadcast arcs' at >= 10 deg (12-12/13); a block chi over 1 widens DOP_SIG_HZ in wfit. f0 against the
# TLE is -0.2..+0.5 Hz (p10..p90) over whole passes.
DOPPLER = True
DOP_MIN_ROWS = 5
DOP_SIG_HZ = 0.2
DOP_DLL_MAX = 0.5  # chip: a row with a pegged DLL is not tracking
DOP_SEARCH_ROWS = True  # carrier_hz_resid measures the carrier on search-driven rows too (12-13 replay: dt 15 ms p50)
F0_PRIOR_HZ = 1.0  # sigma of a prior f0 = 0, or None for none


def stack(P, sel, model):
    """The rows a fit of `model` takes: the theta rows sel, then (DOPPLER, clk_dt) the Doppler rows
    among them, with an f0 column: (A, y, sig, blk), blk 0 theta, 1 Doppler."""
    A = design(P["L"], P["t"], model, P["t_ref"])[sel]
    y, sig = P["y"][sel], P["sig"][sel]
    blk = np.zeros(len(y), int)
    d = sel & P["dok"] if DOPPLER and model == "clk_dt" and "dok" in P else np.zeros(len(P["t"]), bool)
    if d.sum() < DOP_MIN_ROWS:
        return A, y, sig, blk
    Ad = np.zeros((int(d.sum()), A.shape[1] + 1))
    Ad[:, 1], Ad[:, -1] = P["drate"][d], 1.0
    A = np.vstack([np.hstack([A, np.zeros((len(y), 1))]), Ad])
    return (A, np.append(y, P["dres"][d]), np.append(sig, np.full(len(Ad), DOP_SIG_HZ)),
            np.append(blk, np.ones(len(Ad), int)))


def f0_prior(A, blk):
    """The f0 prior (F0_PRIOR_HZ) as a pseudo-row (Ap, yp) for stack's rows: none without Doppler rows."""
    if not (blk == 1).any() or F0_PRIOR_HZ is None:
        return np.zeros((0, A.shape[1])), np.zeros(0)
    Ap = np.zeros((1, A.shape[1]))
    Ap[0, -1] = 1.0 / F0_PRIOR_HZ
    return Ap, np.zeros(1)


def doppler_terms(out, sol, e, keep, blk, chi_d):
    """f0 and the Doppler rows' count and chi into a fit's output."""
    if (blk == 1).any():
        out.update(f0_hz=float(sol[-1]), f0_err_hz=float(e[-1]), n_dop=int((keep & (blk == 1)).sum()),
                   chi_dop=round(chi_d, 2))
    else:
        out["n_dop"] = 0


def fit_pass(P, model="clk_dt", sel=None):
    """The pass's terms under `model`: dict(clk_off_us, dt_s, [dR_m], [rate_ns_s], [f0_hz], errors,
    rms_us, chi, n_rows, n_dop, dt_halves_s, rd_span_mps)."""
    m = np.ones(len(P["t"]), bool) if sel is None else sel
    A, y, sig, blk = stack(P, m, model)
    t = P["t"][m]
    sol, e, keep, chi, rms, cov, chi_d = wfit(A, y, sig, blk=blk, prior=f0_prior(A, blk))
    k0 = keep[blk == 0]
    names = MODELS[model]
    out = dict(model=model, n_rows=int(k0.sum()), n_in=int(m.sum()), chi=round(chi, 2), rms_us=round(rms, 3),
               fit_window_utc=[iso(t[k0].min()), iso(t[k0].max())])
    unit = {"clk": ("clk_off_us", "clk_err_us"), "dt": ("dt_s", "dt_err_s"), "dR": ("dR_m", "dR_err_m"),
            "rate": ("rate_ns_s", "rate_err_ns_s")}
    for j, nm in enumerate(names):
        out[unit[nm][0]], out[unit[nm][1]] = float(sol[j]), float(e[j])
    doppler_terms(out, sol, e, keep, blk, chi_d)
    rd = P["L"]["rdot_i"][m][k0]
    out["rd_span_mps"] = float(np.ptp(rd)) if len(rd) else 0.0
    out["sol"], out["cov"] = sol, cov
    if k0.sum() >= 60 and model == "clk_dt":
        At, yt, st = A[blk == 0][:, :2], y[blk == 0], sig[blk == 0]
        mid = np.median(t[k0])
        hs = []
        for h in (k0 & (t < mid), k0 & (t >= mid)):
            s, *_ = np.linalg.lstsq(At[h] / st[h, None], yt[h] / st[h], rcond=None)
            hs.append(float(s[1]))
        out["dt_halves_s"] = hs
    return out


def fit_prior(P, sel, prior):
    """clk_dt fit of the rows sel with Gaussian priors prior = (clk_us, clk_sig_us, dt_s, dt_sig_s)
    as pseudo-rows (never clipped); same output as fit_pass."""
    A, y, sig, blk = stack(P, sel, "clk_dt")
    c0, cs, d0, ds = prior
    Ap = np.zeros((2, A.shape[1]))
    Ap[0, 0], Ap[1, 1] = 1.0 / cs, 1.0 / ds
    yp = np.array([c0 / cs, d0 / ds])
    Af, yf = f0_prior(A, blk)
    sol, e, keep, chi, rms, cov, chi_d = wfit(A, y, sig, blk=blk, prior=(np.vstack([Ap, Af]), np.append(yp, yf)))
    out = dict(model="clk_dt", sol=sol, cov=cov, clk_off_us=float(sol[0]), clk_err_us=float(e[0]), dt_s=float(sol[1]),
               dt_err_s=float(e[1]), n_rows=int((keep & (blk == 0)).sum()), chi=round(chi, 2))
    doppler_terms(out, sol, e, keep, blk, chi_d)
    return out


def along_shift_s(sat_old, sat_new, g):
    """delta (s) with old(t) ~ new(t + delta) at GPST g: the old elements' along-track offset from
    the new ones over the new ones' inertial speed. A dt measured against the old elements is
    dt_old + delta against the new."""
    go, gn_ = Grid(sat_old, g - 30, g + 30), Grid(sat_new, g - 30, g + 30)
    po, _ = go.state(np.array([g]))
    pn, vn = gn_.state(np.array([g]))
    vin = vn + np.cross([0.0, 0.0, W_E], pn)
    d, v = (po - pn)[0], vin[0]
    return float(d @ v / (v @ v))


def predict_us(P, f, idx=None):
    """The fit's model of y at the pass's rows (linear in the terms)."""
    A = design(P["L"], P["t"], f["model"], P["t_ref"])
    v = A @ f["sol"][: A.shape[1]]
    return v if idx is None else v[idx]


# --------------------------------------------------------------------------- per pass

EL_MIN = 10.0
PREFIX_S = (60, 90, 120, 150, 180, 240, 300, 420, 600)


def entry_theta(entry):
    """The library theta (us), or 0 for a satellite without one: the fit is only referenced to
    it (every term is theta_lib + clk_off), and theta modulo the 2 ms frame needs no branch."""
    th = entry.get("theta_us")
    return 0.0 if th is None else float(th)


def doppler_rows(R):
    """The rows whose carrier Doppler is a measurement: the DLL on the code (|dll_disc| under
    DOP_DLL_MAX) and closed loop (no search_snr), or with DOP_SEARCH_ROWS a search-driven row with a
    prompt C/N0. dop_rec_hz is the Doppler the record ran (the table's on a search-driven row) and
    carrier_hz_resid the carrier error measured against it."""
    closed = ~np.isfinite(R["search_snr"])
    if DOP_SEARCH_ROWS:
        closed |= np.isfinite(R["cn0_prompt_dbhz"])
    return closed & (np.abs(R["dll_disc"]) < DOP_DLL_MAX)


def make_pass(R, ck, idx, entry, sat):
    """The pass's rows with clock, theta and TLE geometry: dict(t, g, tfr, y, sig, qb, L, t_ref, el),
    and the Doppler block's rows: dres (measured carrier Doppler, dop_rec_hz - carrier_hz_resid, less
    the TLE's), drate (its partial by along_dt_s) and dok (doppler_rows).
    theta is modulo the 2 ms frame, so y = theta - theta_lib carries no 1 ms branch from theta_lib."""
    sub = {k: v[idx] for k, v in R.items()}
    tg, _, qb, tfr = arrivals(sub, ck[idx])
    grid = Grid(sat, tg[0] - 120, tg[-1] + 120)
    L = look(grid.state, tg)
    th = ((tfr - (L["rho"] + L["tropo"]) / C * 1e9) % (FRAME_US * 1e3)) / 1e3
    th_lib = entry_theta(entry)
    y = wrap_us(th - th_lib, FRAME_US)
    med = np.median(y)
    y = wrap_us(y - med, FRAME_US) + med
    t_unix = tg - GPS_UTC + GPS_EPOCH
    keep = L["el"] >= EL_MIN
    D, dD = doppler_tle(grid.state, tg, L)
    P = dict(t=t_unix[keep], g=tg[keep], tfr=tfr[keep], y=y[keep], qb=qb[keep], th_lib=th_lib,
             sig=np.sqrt(FLOOR ** 2 + qb[keep] ** 2 / 3), cn0=sub["cn0_prompt_dbhz"][keep],
             sat_clk_s=sub["sat_clk_s"][keep], dll=sub["dll_disc"][keep],
             dres=(sub["dop_rec_hz"] - sub["carrier_hz_resid"] - D)[keep], drate=dD[keep])
    P["dok"] = doppler_rows(sub)[keep] & np.isfinite(P["dres"])
    P["L"] = {k: v[keep] for k, v in L.items()}
    P["el"] = P["L"]["el"]
    P["sep"] = boresight_sep(P["L"]["p"])
    P["grid"], P["sat"] = grid, sat
    P["t_ref"] = float(np.median(P["t"])) if keep.any() else 0.0
    P["first_lock"] = float(t_unix[0])
    return P


def arc_truth(P, arcs):
    """Per row with a broadcast arc: dict(m (rows), mma (measured minus the arc's arrival with
    the table's CLOCK_OFFSET_US, us, modulo the 2 ms frame), y_arc (y as the arc predicts it: its
    clock and orbit against the TLE and the library theta), issue (arc index per row), and the arc
    orbit's offsets from the TLE: dt_geo_s (along track / speed), dR_geo_m, dN_geo_m)."""
    j = arc_for(arcs, P["g"])
    m = np.where(j >= 0)[0]
    if not len(m):
        return None
    rho, tro, clk = np.zeros(len(m)), P["L"]["tropo"][m], np.zeros(len(m))
    pa = np.zeros((len(m), 3))
    for jj in np.unique(j[m]):
        q = np.where(j[m] == jj)[0]
        La = look(arc_state_fn(arcs[jj]), P["g"][m[q]])
        rho[q], pa[q] = La["rho"], La["p"]
        clk[q] = arc_clock_s(arcs[jj], P["g"][m[q]] - La["rho"] / C)
    a_arc = -(clk * 1e6 + CLOCK_OFFSET_US) + (rho + tro) / C * 1e6  # arrival the table's arc predicts
    mma = wrap_us(P["tfr"][m] / 1e3 - a_arc, FRAME_US)
    med = np.median(P["y"][m])
    y_arc = -(clk * 1e6 + CLOCK_OFFSET_US) - P["th_lib"] + (rho - P["L"]["rho"][m]) / C * 1e6
    y_arc = wrap_us(y_arc - med, FRAME_US) + med
    p_t, v_t = P["L"]["p"][m], P["L"]["v"][m]
    vin = v_t + np.cross([0.0, 0.0, W_E], p_t)
    d = pa - p_t
    rhat = p_t / np.linalg.norm(p_t, axis=1)[:, None]
    nh = np.cross(p_t, vin)
    nh /= np.linalg.norm(nh, axis=1)[:, None]
    spd = np.linalg.norm(vin, axis=1)
    return dict(m=m, mma=mma, y_arc=y_arc, clk_us=clk * 1e6, issue=j[m],
                dt_geo_s=float(np.median(np.einsum("ij,ij->i", d, vin) / spd ** 2)),
                dR_geo_m=float(np.median(np.einsum("ij,ij->i", d, rhat))),
                dN_geo_m=float(np.median(np.einsum("ij,ij->i", d, nh))))


def good_subset(T, bad):
    """T restricted to the rows of issues not in `bad` (None if nothing is left)."""
    k = ~np.isin(T["issue"], list(bad))
    if k.sum() < 20:
        return None
    out = dict(T)
    for key in ("m", "mma", "y_arc", "clk_us", "issue"):
        out[key] = T[key][k]
    return out


def model_error(P, f, T, ref):
    """(rms, max abs, errors) over T's rows of the fit's model minus the arc's, the arc taken
    with the receiver constant measured on the arcs (ref: measured minus arc, us)."""
    e = predict_us(P, f, T["m"]) - (T["y_arc"] + ref)
    return float(np.sqrt(np.mean(e ** 2))), float(np.max(np.abs(e))), e


def sigma_pred_max(f, rd):
    """The fit's formal 1-sigma model error (us), largest over the range rates rd: the clock and
    dt terms' covariance at [1, K * rdot]."""
    if f["model"] != "clk_dt":
        return float("nan")
    a = np.stack([np.ones(len(rd)), K_US * rd], 1)
    return float(np.sqrt(np.max(np.einsum("ij,jk,ik->i", a, f["cov"][:2, :2], a))))


def summarise(f):
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in f.items() if k not in ("sol", "cov")}


RUN_STEP_S, LOOKAHEAD_S, LATENCY_S = 30.0, (60.0, 120.0), 30.0


def running(P, full, Tg, ref, prior=None):
    """The fit as a live feed would hold it: every RUN_STEP_S after first lock, the terms from the
    rows so far, and their error over the rows of the next LOOKAHEAD_S (against the arcs where
    there are good ones, and against the whole pass's fit); plus, where the pass comes within
    10 deg of CHORD's boresight, the error there of the terms LATENCY_S before."""
    out = []
    t = P["t"]
    model_full = predict_us(P, full)
    y_arc = None
    if Tg is not None:
        y_arc = np.full(len(t), np.nan)
        y_arc[Tg["m"]] = Tg["y_arc"] + ref
    T = P["first_lock"] + (30.0 if prior else 60.0)
    while T < t[-1]:
        sel = t <= T
        if sel.sum() >= (5 if prior else 20):
            f = fit_prior(P, sel, prior) if prior else fit_pass(P, "clk_dt", sel)
            mod = predict_us(P, f)
            q = dict(after_s=round(T - P["first_lock"]), n=int(sel.sum()), sig_pred_now_us=None)
            for L in LOOKAHEAD_S:
                w = (t > T) & (t <= T + L)
                if not w.any():
                    continue
                q["vs_full_max_%d" % L] = round(float(np.max(np.abs(mod[w] - model_full[w]))), 3)
                if y_arc is not None and np.isfinite(y_arc[w]).any():
                    q["vs_arc_max_%d" % L] = round(float(np.nanmax(np.abs(mod[w] - y_arc[w]))), 3)
                if L == LOOKAHEAD_S[0]:
                    q["sig_pred_now_us"] = round(sigma_pred_max(f, P["L"]["rdot_i"][w]), 3)
            out.append(q)
        T += RUN_STEP_S
    beam = None
    k = int(np.argmin(P["sep"]))
    if P["sep"][k] < 10.0:
        tb = t[k]
        sel = t <= tb - LATENCY_S
        w = np.abs(t - tb) <= 30.0
        beam = dict(t_utc=iso(tb), sep_deg=round(float(P["sep"][k]), 2), el=round(float(P["el"][k]), 1),
                    after_first_lock_s=round(tb - P["first_lock"]))
        if sel.sum() >= (5 if prior else 20):
            f = fit_prior(P, sel, prior) if prior else fit_pass(P, "clk_dt", sel)
            mod = predict_us(P, f)
            beam["vs_full_max_us"] = round(float(np.max(np.abs(mod[w] - model_full[w]))), 3)
            if y_arc is not None and np.isfinite(y_arc[w]).any():
                beam["vs_arc_max_us"] = round(float(np.nanmax(np.abs(mod[w] - y_arc[w]))), 3)
            beam["sig_pred_us"] = round(sigma_pred_max(f, P["L"]["rdot_i"][w]), 3)
    return dict(steps=out, beam=beam)


# The prior for a pass from the satellite's previous full pass (tonight, 12-09: clk_off moved by
# 0.19 us median, 0.72 p90 between passes ~2 h apart; dt grew by 0.022 s/h, 0.019-0.032 p10-p90,
# on every satellite under one element set).
PRIOR_MAX_AGE_S = 4 * 3600.0
CLK_PRIOR_US, CLK_PRIOR_US_H = 0.2, 0.25
DT_DRIFT_S_H, DT_PRIOR_S, DT_PRIOR_S_H = 0.022, 0.005, 0.006

# A pass's corr is written only from a fit that pins the model over the pass: range-rate span over
# 8 km/s (past closest approach), clk_err under 0.05 us, and 3 x the formal model sigma within
# CORR_SIG_MAX_US. Its clk_sigma_s is 3 x the formal sigma, at least CORR_SIG_MIN_US: on the arcs
# (12-09) the full-pass model error was 0.06 us rms median, 0.13 p90, at a formal 0.03.
CORR_SIG_MIN_US, CORR_SIG_MAX_US = 0.1, 0.2


def corr_block(r, f, P, ref):
    """The table record's terms for this pass (cs_corr_apply.py's corr; gnss_ephemeris._gw_state,
    _gw_clk): the record's clk_s set to 0 (its baked -theta_lib taken out, as cs_corr_apply --db
    does) and corr.clk_s the whole clock, in the arc convention (the receiver constant measured on
    the arcs taken out). None when the pass does not pin the model."""
    sig = 3.0 * f["sig_pred_max_us"]
    if f["rd_span_mps"] < 8000 or f["clk_err_us"] > 0.05 or not sig <= CORR_SIG_MAX_US:
        return None
    sig = max(sig, CORR_SIG_MIN_US)
    from sgp4.exporter import export_tle

    w0, w1 = (calendar.timegm(time.strptime(x, "%Y-%m-%dT%H:%M:%SZ")) for x in f["fit_window_utc"])
    theta = r["theta_lib_us"] + f["clk_off_us"] - ref
    return dict(
        match=dict(prn=r["code"], catnum=r["catnum"], name=r["name"],
                   tle_epoch_gpst=round(tle_epoch_unix(P["sat"]) - GPS_EPOCH + GPS_UTC, 3),
                   line1=export_tle(P["sat"].model)[0]),
        clk_s=0.0,
        clk_sigma_s=round(sig * 1e-6, 10),
        corr=dict(along_dt_s=round(f["dt_s"], 4), dR_m=0.0, dN_m=0.0,
                  clk_s=round(-theta * 1e-6, 12), clk_rate=0.0,
                  clk_ref_gpst=round(0.5 * (w0 + w1) - GPS_EPOCH + GPS_UTC, 1),
                  src="site", dt_from="fit %s..%s" % tuple(f["fit_window_utc"]),
                  dt_err_s=round(f["dt_err_s"], 4), clk_off_us=round(f["clk_off_us"], 3),
                  rx_const_us=round(ref, 3), n_rows=f["n_rows"]))


ISSUE_BAD_US = 0.3  # an issue whose measured-minus-arc median is this far from the night's is not truth


def run(a):
    day = a.day
    d0 = calendar.timegm(time.strptime(day, "%Y%m%d"))
    hm = lambda s: d0 + int(s[:2]) * 3600 + int(s[3:5]) * 60
    t0, t1 = hm(a.since), hm(a.until)
    rows, clk, l5, l2c = load_cached(day, t0, t1, os.path.join(a.out, "cache_%s.npz" % day))
    segs = clock_segments(clk)
    lib = library()
    arcs = build_arcs(lib, t0, t1)
    codes = sorted(rows) if not a.codes else [int(c) for c in a.codes.split(",")]
    passes = []
    for prn in codes:
        R = rows.get(prn)
        if R is None or prn not in lib:
            continue
        ck = clock_at(segs, R["t"])
        ok = np.where(np.isfinite(ck))[0]
        if len(ok) < 30:
            continue
        cut = np.where(np.diff(R["t"][ok]) > PASS_GAP_S)[0] + 1
        for gidx in np.split(ok, cut):
            if len(gidx) < 30:
                continue
            for name, entry, sat, omm, idx in satellite_passes(R, gidx, lib[prn], R["t"]):
                if len(idx) < 30:
                    continue
                P = make_pass(R, ck, idx, entry, sat)
                if len(P["t"]) < 30:
                    continue
                cat = int(entry["catnum"])
                rec = dict(code=prn, name=name, catnum=cat, n_arcs_tonight=len(arcs.get(cat, [])),
                           omm=os.path.basename(omm), tle_epoch_utc=iso(tle_epoch_unix(sat)),
                           first_lock_utc=iso(P["first_lock"]), start_utc=iso(P["t"][0]), end_utc=iso(P["t"][-1]),
                           n_rows=int(len(P["t"])), el_max=round(float(P["el"].max()), 1),
                           theta_lib_us=P["th_lib"], cn0_med=round(float(np.nanmedian(P["cn0"])), 1),
                           qb_med_us=round(float(np.median(P["qb"])), 2),
                           site_model_clk_us=sorted(set(np.round(P["sat_clk_s"][np.isfinite(P["sat_clk_s"])] * 1e6, 2).tolist()))[:6])
                fits = {mdl: fit_pass(P, mdl) for mdl in MODELS}
                f = fits["clk_dt"]
                f["sig_pred_max_us"] = sigma_pred_max(f, P["L"]["rdot_i"])
                rec["fits"] = {k: summarise(v) for k, v in fits.items()}
                rec["_P"], rec["_fits"] = P, fits
                rec["_T"] = arc_truth(P, arcs.get(cat, []))
                passes.append(rec)
    # the receiver constant on the arcs, per issue, and the issues that are not truth
    iss = []
    for r in passes:
        T = r["_T"]
        if T is None:
            continue
        for jj in np.unique(T["issue"]):
            q = T["issue"] == jj
            if q.sum() >= 20:
                iss.append((r["catnum"], r["name"], jj, int(q.sum()), float(np.median(T["mma"][q]))))
    ref = float(np.median([x[4] for x in iss]))
    bad = {(c, j) for c, n, j, k, v in iss if abs(v - ref) > ISSUE_BAD_US}
    bad_sats = {}
    for c, n, j, k, v in iss:
        bad_sats.setdefault((c, n), []).append((round(v - ref, 2), k, (c, j) in bad))
    print("receiver constant on the arcs: measured - arc(+%.2f us) median %+.3f us over %d issues; %d issues off by > %.1f us"
          % (CLOCK_OFFSET_US, ref, len(iss), len(bad), ISSUE_BAD_US))
    for (c, n), v in sorted(bad_sats.items()):
        if any(x[2] for x in v):
            print("   %s %d: per issue (offset us, rows, bad) %s" % (n, c, v))
    for r in passes:
        P, fits, T = r["_P"], r["_fits"], r["_T"]
        f = fits["clk_dt"]
        Tg = None
        if T is not None:
            Tg = good_subset(T, {j for c, j in bad if c == r["catnum"]})
            r["arc"] = dict(n_rows=int(len(T["m"])), n_issues=int(len(np.unique(T["issue"]))),
                            n_rows_good=0 if Tg is None else int(len(Tg["m"])),
                            meas_minus_arc_med_us=round(float(np.median(T["mma"])), 3),
                            dt_geo_s=round(T["dt_geo_s"], 4), dR_geo_m=round(T["dR_geo_m"], 1), dN_geo_m=round(T["dN_geo_m"], 1))
        if Tg is not None:
            v = r["arc"]
            v["meas_minus_arc_good_med_us"] = round(float(np.median(Tg["mma"])), 3)
            v["meas_minus_arc_good_sd_us"] = round(float(np.std(Tg["mma"])), 3)
            sel = np.zeros(len(P["t"]), bool)
            sel[Tg["m"]] = True
            Pt = dict(P, y=np.zeros(len(P["t"])), sig=np.ones(len(P["t"])), dok=np.zeros(len(P["t"]), bool))
            Pt["y"][Tg["m"]] = Tg["y_arc"] + ref
            for mdl, fm in fits.items():
                ft = fit_pass(Pt, mdl, sel)
                rms, mx, _ = model_error(P, fm, Tg, ref)
                _, mx0, _ = model_error(P, ft, Tg, ref)
                v[mdl] = dict(fit_vs_arc_rms_us=round(rms, 3), fit_vs_arc_max_us=round(mx, 3),
                              arc_terms=dict(clk_off_us=round(ft["clk_off_us"], 3), dt_s=round(ft["dt_s"], 4),
                                             **({"dR_m": round(ft["dR_m"], 1)} if "dR_m" in ft else {}),
                                             **({"rate_ns_s": round(ft["rate_ns_s"], 3)} if "rate_ns_s" in ft else {})),
                              arc_terms_resid_max_us=round(mx0, 3))
        # prefix fits: the terms as they stand T_s after first lock, against the whole pass's
        # fit and the arcs, over the whole pass
        pre = []
        for T_s in PREFIX_S:
            sel = P["t"] <= P["first_lock"] + T_s
            if sel.sum() < 20:
                continue
            fp = fit_pass(P, "clk_dt", sel)
            dv = predict_us(P, fp) - predict_us(P, f)
            q = dict(after_s=T_s, n=fp["n_rows"], clk_off_us=round(fp["clk_off_us"], 3), clk_err_us=round(fp["clk_err_us"], 3),
                     dt_s=round(fp["dt_s"], 4), dt_err_s=round(fp["dt_err_s"], 4),
                     sig_pred_max_us=round(sigma_pred_max(fp, P["L"]["rdot_i"]), 3),
                     vs_full_max_us=round(float(np.max(np.abs(dv))), 3))
            if Tg is not None:
                q["vs_arc_rms_us"], q["vs_arc_max_us"] = (round(x, 3) for x in model_error(P, fp, Tg, ref)[:2])
            pre.append(q)
            if sel.all():
                break
        r["prefix"] = pre
        r["corr"] = corr_block(r, f, P, ref)
        r["running"] = running(P, f, Tg, ref)
        r["min_sep_deg"] = round(float(P["sep"].min()), 2)
        r["_Tg"] = Tg
        print_pass(r)
    # the previous full pass's terms as a prior for this pass's running fit: clk_off held, dt
    # advanced by DT_DRIFT_S_H and moved onto this pass's elements
    by = {}
    for r in passes:
        by.setdefault(r["catnum"], []).append(r)
    for cat, rs in by.items():
        last = None
        for r in rs:
            P, f = r["_P"], r["_fits"]["clk_dt"]
            if last is not None and P["first_lock"] - last["_P"]["t"][-1] < PRIOR_MAX_AGE_S:
                lf, lP = last["_fits"]["clk_dt"], last["_P"]
                age_h = (P["t_ref"] - lP["t_ref"]) / 3600.0
                g_mid = float(np.median(P["g"]))
                shift = 0.0 if last["omm"] == r["omm"] else along_shift_s(lP["sat"], P["sat"], g_mid)
                pr = (lf["clk_off_us"], float(np.hypot(CLK_PRIOR_US, CLK_PRIOR_US_H * age_h)),
                      lf["dt_s"] + DT_DRIFT_S_H * age_h + shift, float(np.hypot(DT_PRIOR_S, DT_PRIOR_S_H * age_h)))
                r["prior"] = dict(from_pass=last["start_utc"], clk_off_us=round(pr[0], 3), clk_sig_us=round(pr[1], 3),
                                  dt_s=round(pr[2], 4), dt_sig_s=round(pr[3], 4), elements_shift_s=round(shift, 4),
                                  prior_minus_fit_clk_us=round(pr[0] - f["clk_off_us"], 3), prior_minus_fit_dt_s=round(pr[2] - f["dt_s"], 4))
                r["running_prior"] = running(P, f, r["_Tg"], ref, pr)
            if f["rd_span_mps"] > 8000 and f["clk_err_us"] < 0.05:
                last = r
    # consecutive full passes of a satellite: the last pass's terms on the next pass
    by = {}
    for r in passes:
        if r["_fits"]["clk_dt"]["rd_span_mps"] > 8000:
            by.setdefault(r["catnum"], []).append(r)
    for cat, rs in by.items():
        for p0, p1 in zip(rs, rs[1:]):
            P1 = p1["_P"]
            f0, f1 = p0["_fits"]["clk_dt"], p1["_fits"]["clk_dt"]
            dv = predict_us(P1, f0) - predict_us(P1, f1)
            x = dict(prev_start_utc=p0["start_utc"], same_omm=p0["omm"] == p1["omm"],
                     d_clk_off_us=round(f1["clk_off_us"] - f0["clk_off_us"], 3), d_dt_s=round(f1["dt_s"] - f0["dt_s"], 4),
                     prev_terms_vs_own_max_us=round(float(np.max(np.abs(dv))), 3))
            if p1["_Tg"] is not None:
                x["prev_terms_vs_arc_max_us"] = round(model_error(P1, f0, p1["_Tg"], ref)[1], 3)
            p1["from_previous_pass"] = x
    for r in passes:
        for k in ("_P", "_fits", "_T", "_Tg"):
            r.pop(k)
    out = dict(schema="gw-pass-fit/0", generated_utc=iso(time.time()), day=day, since_utc=iso(t0), until_utc=iso(t1),
               model="theta - theta_lib = clk_off + dt * rdot_i / c (+ dR * u.rhat / c, + rate * (t - t_ref))",
               doppler=dict(on=DOPPLER, sig_hz=DOP_SIG_HZ, f0_prior_hz=F0_PRIOR_HZ, search_rows=DOP_SEARCH_ROWS),
               clock_offset_us=CLOCK_OFFSET_US, receiver_constant_meas_minus_arc_us=round(ref, 3),
               issues=len(iss), issues_bad=sorted([list(map(int, b)) for b in bad]),
               floor_us=FLOOR, el_min_deg=EL_MIN,
               clock_segments=[[iso(b[0] * CLK_BIN_S), iso((b[-1] + 1) * CLK_BIN_S)] for b, _ in segs],
               arcs_by_catnum={str(c): len(v) for c, v in arcs.items()}, passes=passes)
    path = os.path.join(a.out, "passes_%s.json" % day)
    with open(path + ".tmp", "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    os.replace(path + ".tmp", path)
    print("wrote", path)
    write_table(out, os.path.join(a.out, "passes_%s.txt" % day))
    return out


def write_table(out, path):
    """One line per pass: the clk_dt fit, and the arc check where there are good arc rows."""
    lines = ["# gw_pass_fit.py %s, %s..%s; receiver constant (measured - arc at +%.2f us) %+.3f us; theta = theta_lib + clk_off"
             % (out["generated_utc"], out["since_utc"], out["until_utc"], out["clock_offset_us"], out["receiver_constant_meas_minus_arc_us"]),
             "# full = range-rate span > 8 km/s; corr = a corr block was written (see passes_DAY.json)",
             "%4s %-10s %6s %4s %-8s %-8s %4s %3s %10s %6s %8s %6s %6s %5s %4s %4s | %8s %9s %8s"
             % ("code", "name", "catnum", "arcs", "start", "end", "n", "el", "clk_off_us", "err", "dt_s", "err", "rms_us", "chi", "full", "corr",
                "meas-arc", "arc_clk", "arc_dt")]
    for r in out["passes"]:
        f = r["fits"]["clk_dt"]
        v = r.get("arc") or {}
        lines.append("%4d %-10s %6d %4d %-8s %-8s %4d %3.0f %+10.3f %6.3f %+8.4f %6.4f %6.3f %5.2f %4s %4s | %8s %9s %8s" % (
            r["code"], r["name"], r["catnum"], r["n_arcs_tonight"], r["start_utc"][11:19], r["end_utc"][11:19], r["n_rows"], r["el_max"],
            f["clk_off_us"], f["clk_err_us"], f["dt_s"], f["dt_err_s"], f["rms_us"], f["chi"], "y" if f["rd_span_mps"] > 8000 else "-",
            "y" if r.get("corr") else "-",
            ("%+.3f" % v["meas_minus_arc_good_med_us"]) if "meas_minus_arc_good_med_us" in v else "-",
            ("%+.3f" % v["clk_dt"]["arc_terms"]["clk_off_us"]) if "clk_dt" in v else "-",
            ("%+.4f" % v["clk_dt"]["arc_terms"]["dt_s"]) if "clk_dt" in v else "-"))
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote", path)


def print_pass(r):
    f = r["fits"]["clk_dt"]
    s = "%4d %-15s %6d arcs %3d  %s-%s n %4d el %2.0f  clk_off %+9.3f +- %.3f  dt %+.4f +- %.4f  rms %.3f chi %.2f sigp %.3f" % (
        r["code"], r["name"], r["catnum"], r["n_arcs_tonight"], r["start_utc"][11:19], r["end_utc"][11:19], r["n_rows"],
        r["el_max"], f["clk_off_us"], f["clk_err_us"], f["dt_s"], f["dt_err_s"], f["rms_us"], f["chi"], f["sig_pred_max_us"])
    v = r.get("arc")
    if v and "clk_dt" in v:
        s += "\n      arc %d/%d good rows: meas-arc %+.3f (sd %.3f); arc terms clk_off %+.3f dt %+.4f (geo dt %+.4f dR %+.0f dN %+.0f); fit-vs-arc rms %.3f max %.3f; arc-terms resid max %.3f" % (
            v["n_rows_good"], v["n_rows"], v["meas_minus_arc_good_med_us"], v["meas_minus_arc_good_sd_us"],
            v["clk_dt"]["arc_terms"]["clk_off_us"], v["clk_dt"]["arc_terms"]["dt_s"], v["dt_geo_s"], v["dR_geo_m"], v["dN_geo_m"],
            v["clk_dt"]["fit_vs_arc_rms_us"], v["clk_dt"]["fit_vs_arc_max_us"], v["clk_dt"]["arc_terms_resid_max_us"])
    elif v:
        s += "\n      arc: no good issue rows (%d rows, meas-arc %+.3f)" % (v["n_rows"], v["meas_minus_arc_med_us"])
    print(s, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--day", default="20261209")
    ap.add_argument("--since", default="00:56")
    ap.add_argument("--until", default="04:30")
    ap.add_argument("--codes", help="comma list (default: every tracked code)")
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--no-doppler", action="store_true", help="theta rows only (the fit before the Doppler block)")
    a = ap.parse_args()
    global DOPPLER
    DOPPLER = not a.no_doppler
    return run(a)


if __name__ == "__main__":
    main()
