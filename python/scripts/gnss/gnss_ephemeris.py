#!/usr/bin/env python3
"""Broadcast-ephemeris prediction: parse the IGS multi-GNSS BRDC RINEX 3 nav file and predict
per-satellite position, range, range rate and satellite clock, the precision a TLE/almanac
lacks (TLE: km orbits, no usable clock; BRDC: ~1-2 m orbits, ~5 ns clocks, refreshed about
every 2 h).

This is the precision layer under the broker's dead reckoning: with BRDC and a receiver clock
known to ~300 ns, every visible satellite's code phase is predictable to about the same, so the
search serves as bootstrap, fallback and integrity monitor (gnss_broker/deadreckon solves the
clock).

Supports GPS (G), Galileo (E), BeiDou (C; BDT = GPST - 14 s) and GLONASS (R; a PZ-90.11 state
vector integrated by Runge-Kutta rather than a Keplerian set). BeiDou GEO records get the
MEO/IGSO equations; the ICD's GEO rotation is not applied. Pure stdlib and math.

Usage:
    from gnss_ephemeris import fetch_brdc, parse_rinex_nav, predict_all
    paths = fetch_brdc()                         # cached nav files, best-first
    eph = parse_rinex_nav(paths)                 # {(sys, prn): [records]}
    pred = predict_all(eph, lat, lon, alt, t_utc)  # {(sys,prn): dict(az, el, range_m,
                                                   #   range_rate_mps, sat_clk_s, ...)}
"""
import bisect
import gzip
import math

import gnss_atmos
import threading
import warnings
from datetime import datetime, timezone

C_LIGHT = 299792458.0
GPS_UTC_LEAP = 18.0  # GPST - UTC, s; update at the next leap second
BDT_GPST = -14.0  # BDT = GPST - 14 s
# A nav file's header comment marking TLE-derived pointing records (gnss_oddsat_pointing.py),
# and the clock sigma its records carry: unknown, so far more than any code period.
POINTING_MARK = "NOT BROADCAST DATA"
POINTING_CLK_SIGMA_S = 1e-3
GPS_EPOCH = datetime(1980, 1, 6, tzinfo=timezone.utc)

# Gravitational parameter / earth rotation per constellation ICD (S: WGS84, the MT9 frame;
# J: IS-QZSS-PNT gives the GPS values).
MU = {
    "G": 3.986005e14,
    "J": 3.986005e14,
    "E": 3.986004418e14,
    "C": 3.986004418e14,
    "R": 3.986004418e14,
    "S": 3.986004418e14,
}
OMEGA_E = {
    "G": 7.2921151467e-5,
    "J": 7.2921151467e-5,
    "E": 7.2921151467e-5,
    "C": 7.292115e-5,
    "R": 7.292115e-5,
    "S": 7.2921151467e-5,
    "W": 7.2921151467e-5,  # GuoWang: TLE tables in ITRS (load_gw_table)
    "X": 7.2921151467e-5,  # CentiSpace-1: TLE tables in ITRS (load_gw_table)
}
# Constellations with no broadcast ephemeris, carried by TLE tables (load_gw_table): GuoWang (W)
# and CentiSpace-1 (X). Their records interpolate a table, keep a constant clock, carry no
# group delay and exist only during a pass.
TLE_SYS = ("W", "X")
# RINEX numbers QZSS satellites Jnn = PRN - 192 (J09 = PRN 201, QZS-7). The records are keyed by
# the PRN, the number the L5 code table and the chains use, as SBAS is.
QZSS_PRN_OFFSET = 192
# The L5 and L2C bits of the QZSS health word (IS-QZSS-PNT 4.1.2.3: of the 6-bit word in RINEX,
# 32 is L1, 16 L1C/A, 8 L2C, 4 L5, 2 L1C, 1 L1C/B).
QZSS_HEALTH_L5 = 4
QZSS_HEALTH_L2 = 8
# PZ-90.11 (GLONASS ICD): the oblateness term of the equations of motion. PZ-90.11 and ITRF
# agree to centimetres, so no frame transform is applied to the result.
A_E_PZ90 = 6378136.0
J2_PZ90 = 1082.62575e-6
GLONASS_STEP_S = 60.0  # RK4 step; the ICD's recommended maximum
GLONASS_INTENDED_S = 900.0  # a record is meant for +-15 min about its epoch tb
# The clock-grade window for an R record. The state-vector propagation, judged against the
# next record (docs/CHORD_MULTIBAND.md section 6), errs 18 m line-of-sight median (0.6 chip at
# 10.23 Mcps, p90 1.5 chips) at 2 h and 117 m at 4 h, where the Keplerian systems hold for
# the default 4 h; 2.5 h keeps a seed inside the spectrum fit's capture while leaving the
# hourly merge's 35-95 min record age nearly an hour of slack.
GLONASS_MAX_AGE_S = 9000.0
# A GEO's MT9 state vector (RINEX S record, 256 s cadence in the BRDC) propagated with J2 and the
# Sun and the Moon (sbas_state "perturbed") errs a median 6-8 m against the later records at
# 30-60 min of age, 13-14 m at 60-90 min and 19-23 m at 90-120 min (WAAS 131/133/135,
# 2026-12-12); an L5 chip is 29.3 m and a chain seeds from a record 0.3-1.5 h old.
SBAS_MAX_AGE_S = 7200.0
SBAS_STEP_S = 60.0  # RK4 step of the SBAS propagation (sbas_state), as GLONASS's
# How sbas_state carries an S record away from its epoch: "perturbed" integrates the state
# vector with J2 and the Sun and the Moon as point masses, "twobody" as a point-mass orbit (the
# default from 2026-10-23 to 12-12), "constaccel" is the MT9 polynomial pos + vel t + acc t^2 / 2
# (the first model). The function's `model` keyword overrides.
SBAS_MODEL = "perturbed"
# The perturbations of the "perturbed" model at the geostationary radius: Earth's oblateness
# ~8e-6 m/s^2, the Moon ~7e-6, the Sun ~3e-6. The two-body orbit leaves them out, ~65 m of
# drift an hour.
J2_WGS84 = 1.08262668e-3
RE_WGS84 = 6378137.0
MU_SUN = 1.32712440018e20
MU_MOON = 4.9028e12
# GPST - UTC (18 s since 2017) and TT - UTC: they only place the Sun and the Moon, where a
# minute moves the Moon by 0.01 deg.
_GPST_UTC_S = 18.0
_TT_UTC_S = 69.184
# GLONASS L3OC per-satellite timing against the FDMA broadcast clock (#210). The broadcast
# clock (-tau_n) is fitted to the FDMA L1/L2 signals; some satellites transmit the CDMA L3OC
# code with a large, stable offset from it: the two GLONASS-K2 (SVN 803, 804) ~135-138 m EARLY,
# the three newest K1+/K1B (807, 808, 813) ~41-44 m LATE, the rest within +-3 m. Measured as
# P - model on IGS stations' C3Q pseudoranges with this module's model and the FDMA clock, the
# GPS-L5 station clock removed (fixtures/jointstate/glo_l3_station.py; CHWK and WILL full days
# 2026-10-09/15/18, CHWK, WILL and BREW 2026-10-12 04-12Z), each station-day referred to its
# median over the constellation: the constellation-common part is the receiver's inter-system
# bias, which a chain's own clock or, for the model-primary glo_l3oc chain on the joint clock,
# the per-satellite trims absorb; a common level moves nothing here. Station-days agree to 1 m
# on the K2 pair and 4-8 m on the K1 three (10-12 and BREW read low: the FDMA clock's
# day-to-day). CAS DCB publishes no GLONASS C3 lines, so this is the only
# source. Metres of pseudorange residual, P - model; the clock term is -value / c. Keyed by
# SVN because the slot assignments change (803 moved from slot R26 to R08 on 2026-09-25); the
# slot history is igs_satellite_metadata.snx's SATELLITE/PRN block for these SVNs. A slot
# with no entry is at the datum (0.0). 1.3-4.7 chips at 10.23 Mcps: without this term the
# seed lands on a grating lobe of the sparse comb (95.9 m) and the tracker parks there.
GLO_L3_BIAS_M = {803: -135.2, 804: -138.2, 807: +41.0, 808: +43.1, 813: +41.9}
# (slot, SVN, valid from, valid to or None), UTC; the SNX's epochs. Re-measuring: the station
# tool adds this term back for R, so its output stays the FDMA offset, not the remainder.
GLO_SLOT_SVN = (
    (26, 803, "2025-02-01T04:31", "2026-09-25T06:15"),
    (8, 803, "2026-09-25T06:30", None),
    (27, 804, "2025-03-02T00:00", "2025-12-24T05:22"),
    (6, 804, "2025-12-24T05:22:30", None),
    (19, 807, "2025-05-16T21:45", None),
    (20, 808, "2025-10-16T01:00", None),
    (23, 813, "2026-09-17T06:00", None),
)


def _gpst_of_iso(s):
    return (
        datetime.fromisoformat(s).replace(tzinfo=timezone.utc) - GPS_EPOCH
    ).total_seconds() + GPS_UTC_LEAP


_GLO_SLOT_SVN_GPST = tuple(
    (slot, svn, _gpst_of_iso(t0), None if t1 is None else _gpst_of_iso(t1))
    for slot, svn, t0, t1 in GLO_SLOT_SVN
)


def glonass_svn(slot, t_gpst):
    """The SVN in GLONASS `slot` at `t_gpst` per GLO_SLOT_SVN, or None when the history has no
    entry (only the SVNs with an L3OC bias are listed)."""
    for s, svn, t0, t1 in _GLO_SLOT_SVN_GPST:
        if s == slot and t_gpst >= t0 and (t1 is None or t_gpst < t1):
            return svn
    return None


def glonass_l3_bias_s(slot, t_gpst):
    """Seconds to ADD to the FDMA broadcast clock so it refers to the L3OC code of the satellite
    in `slot` at `t_gpst` (GLO_L3_BIAS_M, keyed by SVN through GLO_SLOT_SVN): a satellite whose
    L3OC code arrives late (P - model positive) gets a negative term. 0.0 off the table."""
    svn = glonass_svn(slot, t_gpst)
    if svn is None:
        return 0.0
    return -GLO_L3_BIAS_M.get(svn, 0.0) / C_LIGHT


F_REL = -4.442807633e-10  # relativistic clock coefficient (s/sqrt(m))


# ---------------------------------------------------------------------------------------
# The BRDC supply (fetch, cache, merge) is gnss_brdc_supply. fetch_brdc is re-exported for
# callers that reach it through this module (the broker, gnss_beam_cube, gen_fleet).
from gnss_brdc_supply import fetch_brdc  # noqa: F401  (re-exported)


def _f(s):
    """RINEX float field ('D' exponents, blanks)."""
    s = s.strip().replace("D", "E").replace("d", "E")
    return float(s) if s else 0.0


def parse_rinex_nav(paths):
    """RINEX 3 mixed nav -> {(sys, prn): [eph dicts sorted by toe_gpst]}. G/E/C/R.

    `paths` is a single path or a list of paths (fetch_brdc returns a list). A list is merged
    per PRN: the union of every source's records, deduplicated by toe, so a satellite missing
    or stale in one product (a frozen daily, the sparse station-hourly merge) is filled from
    another. A file that fails to parse is skipped. The first path wins a same-toe tie, so
    pass sources best-first."""
    if isinstance(paths, (list, tuple)):
        merged = {}
        for p in paths:
            try:
                one = _parse_rinex_nav_file(p)
            except Exception:
                continue
            for key, recs in one.items():
                b = merged.setdefault(key, {})
                for e in recs:
                    b.setdefault(
                        round(e["toe_gpst"], 3), e
                    )  # first (best) source wins same toe
        out = {
            k: sorted(v.values(), key=lambda e: e["toe_gpst"])
            for k, v in merged.items()
        }
    else:
        out = _parse_rinex_nav_file(paths)
    return {
        k: EphRecords(_pointing_only(v) if k[0] == "C" else v) for k, v in out.items()
    }


def _pointing_only(recs):
    """A BeiDou satellite's pointing records (POINTING_MARK) alone where it has any, else recs
    as they are. It has them because no broadcast product carries it, so a broadcast record of
    its PRN is another satellite's."""
    return [e for e in recs if e.get("pointing")] or recs


def glonass_freq_channels(paths=None):
    """{slot: frequency-channel number k} for GLONASS, read from the same BRDC files everything
    else uses. `paths` defaults to fetch_brdc().

    GLONASS is FDMA: every satellite transmits the same 511-chip code and is separated by
    carrier, satellite k sitting at 1246.0 + k*0.4375 MHz on L2. A receiver needs k per
    satellite before it can search, and k is not in the TLE or the satellite name and is
    reassigned as satellites are replaced, so a hardcoded table goes stale.

    parse_rinex_nav() also yields k (e["k"]), but parses every system's full records; this
    reads the one integer and nothing else.

    RINEX 3 GLONASS record = 4 lines: epoch/clock, then X/X'/X''/health, Y/Y'/Y''/freq num,
    Z/Z'/Z''/age; k is the 4th field of the second orbit line. Returns {} if nothing parses.
    k is not unique across the constellation: antipodal satellites share a channel (they are
    never simultaneously visible), so expect ~14 distinct values over ~24 satellites.
    """
    if paths is None:
        paths = fetch_brdc()
    if isinstance(paths, str):
        paths = [paths]
    out = {}
    for path in paths:
        try:
            op = gzip.open if str(path).endswith(".gz") else open
            with op(path, "rt", errors="replace") as f:
                lines = f.readlines()
        except Exception:
            continue
        i = 0
        while i < len(lines) and "END OF HEADER" not in lines[i]:
            i += 1
        i += 1
        while i + 3 < len(lines):
            line = lines[i]
            if not line.startswith("R"):
                i += 1
                continue
            try:
                slot = int(line[1:3])
                k = int(round(_f(lines[i + 2][61:80])))
            except Exception:
                i += 1
                continue
            i += 4
            if -7 <= k <= 6 and 1 <= slot <= 32:
                out.setdefault(slot, k)  # first (best) source wins
    return out


def _parse_rinex_nav_file(path):
    """Parse one RINEX 3 mixed-nav file -> {(sys, prn): [eph dicts sorted by toe_gpst]}.

    A file whose header comments carry POINTING_MARK (gnss_oddsat_pointing.py's TLE-derived
    records) gives each record clk_sigma_s = POINTING_CLK_SIGMA_S: its clock is unknown, so
    the broker seeds it from the search and keeps it out of its clock solves."""
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", errors="replace") as f:
        lines = f.readlines()
    i = 0
    pointing = False
    while i < len(lines) and "END OF HEADER" not in lines[i]:
        pointing |= POINTING_MARK in lines[i]
        i += 1
    i += 1
    out = {}
    # broadcast orbit line counts per system (RINEX 3): G/E/C/J use 7 orbit lines, R and S 3.
    while i < len(lines):
        line = lines[i]
        sysc = line[0] if line else ""
        if sysc not in "GECRSJ":
            i += 1
            continue
        norb = 3 if sysc in "RS" else 7
        try:
            prn = int(line[1:3])
            yy, mo, dd, hh, mi, ss = (
                int(line[4:8]),
                int(line[9:11]),
                int(line[12:14]),
                int(line[15:17]),
                int(line[18:20]),
                int(line[21:23]),
            )
            af = [_f(line[23:42]), _f(line[42:61]), _f(line[61:80])]
            orb = []
            for k in range(1, norb + 1):
                l2 = lines[i + k]
                orb += [_f(l2[4:23]), _f(l2[23:42]), _f(l2[42:61]), _f(l2[61:80])]
        except Exception:
            i += 1
            continue
        i += norb + 1
        toc = datetime(
            yy, mo, dd, hh, mi, ss, tzinfo=timezone.utc
        )  # in the system's own time
        toc_gpst = (toc - GPS_EPOCH).total_seconds()
        if sysc == "C":
            toc_gpst -= BDT_GPST  # BDT epoch -> GPST seconds-since-GPS-epoch
        if sysc == "S":
            # SBAS GEO: epoch in GPS time, orbit lines X/X'/X''/health, Y/Y'/Y''/URA, Z/Z'/Z''/IODN
            # in km (RINEX 3.04 table A14); propagated by sbas_state.
            e = _sbas_record(prn, af, orb, toc_gpst)
            if e is not None:
                out.setdefault((sysc, e["prn"]), []).append(
                    e
                )  # keyed by the PRN (S31 -> 131)
            continue
        if sysc == "R":
            e = _glonass_record(prn, af, orb, toc_gpst + GPS_UTC_LEAP)
            if e is not None:
                if pointing:
                    e["clk_sigma_s"] = POINTING_CLK_SIGMA_S
                out.setdefault((sysc, prn), []).append(e)
            continue
        if sysc == "J":
            prn += QZSS_PRN_OFFSET  # the GPS record layout; QZSST = GPST
        e = dict(
            sys=sysc,
            prn=prn,
            af0=af[0],
            af1=af[1],
            af2=af[2],
            crs=orb[1],
            dn=orb[2],
            m0=orb[3],
            cuc=orb[4],
            ecc=orb[5],
            cus=orb[6],
            sqrta=orb[7],
            toe_sow=orb[8],
            cic=orb[9],
            omega0=orb[10],
            cis=orb[11],
            i0=orb[12],
            crc=orb[13],
            omega=orb[14],
            omegadot=orb[15],
            # health = BROADCAST ORBIT 6 field 2 (orb[21]): SV health (G/E/J), SatH1 (C).
            # Field 2 of orbit line 7 (orb[25]) is a different quantity in every system
            # (GPS fit interval, BeiDou AODC), and predict_all's health gate reads this one.
            idot=orb[16],
            week=orb[18],
            health=orb[21],
            toc_gpst=toc_gpst,
            # Fields the orbit model does not need: subframe 1's URA/IODC/TGD/L2 flags and
            # subframes 2/3's IODE (read by group_delay_s and sky._lnav_brdc_xcheck).
            # ORBIT 1 = [IODE, Crs, dn, M0] (0-3); ORBIT 5 = [IDOT, L2 codes, week,
            # L2P flag] (16-19); ORBIT 6 = [accuracy, health, TGD, IODC] (20-23). The names
            # are GPS's; Galileo's l2_codes is its data-sources word and tgd/iodc are
            # BGD(E1,E5a)/BGD(E1,E5b), BeiDou's tgd/iodc are TGD1/TGD2 (see group_delay_s).
            iode=orb[0],
            l2_codes=orb[17],
            l2p_flag=orb[19],
            accuracy=orb[20],
            tgd=orb[22],
            iodc=orb[23],
        )
        # toe as absolute GPST: the RINEX week field is the system's own week count (GPS,
        # Galileo and QZSS: the GPS-aligned continuous week; BeiDou: the BDT week, epoch
        # 2006-01-01).
        if sysc in "GEJ":
            e["toe_gpst"] = e["week"] * 604800.0 + e["toe_sow"]
        else:
            e["toe_gpst"] = (e["week"] + 1356.0) * 604800.0 + e["toe_sow"] - BDT_GPST
        if pointing:
            e["clk_sigma_s"] = POINTING_CLK_SIGMA_S
            e["pointing"] = True
        if e["sqrta"] > 1000.0:  # sanity: reject empty/garbled records
            out.setdefault((sysc, prn), []).append(e)
        # (NavIC records are skipped by the sysc filter.)
    for k in out:
        out[k] = EphRecords(sorted(out[k], key=lambda e: e["toe_gpst"]))
    return out


def _sbas_record(prn, af, orb, toe_gpst):
    """SBAS S record -> eph dict: ECEF (WGS84) position, velocity and acceleration in metres at
    the record epoch (GPS time), the clock aGf0 + aGf1 (t - toc). PRNs are the RINEX S number
    + 100 (S31 = PRN 131, WAAS). A GEO's state carried by sbas_state ("perturbed") is good to
    ~20 m, two thirds of an L5 chip, for 2 h from its epoch; SBAS_MAX_AGE_S bounds it."""
    # RINEX writes the state in km, km/s, km/s^2. The rapid BRDC (BRDC00WRD_R) carries the
    # GAGAN records (S27, S28) in metres, 1000x too far, which a horizon test then passes
    # (2026-10-20: the broker listed PRNs 127/128 as up from DRAO). A geocentric radius above
    # 1e6 km is not an orbit, so it is read as metres; outside 30,000-50,000 km (GEO/IGSO) the
    # record is dropped.
    scale = 1e3
    r_km = math.sqrt(orb[0] ** 2 + orb[4] ** 2 + orb[8] ** 2)
    if r_km > 1.0e6:
        scale = 1.0
        r_km *= 1e-3
    if not 3.0e4 <= r_km <= 5.0e4:
        return None
    return dict(
        sys="S",
        prn=prn + 100,
        af0=af[0],
        af1=af[1],
        frame_time=af[2],
        pos=(orb[0] * scale, orb[4] * scale, orb[8] * scale),
        vel=(orb[1] * scale, orb[5] * scale, orb[9] * scale),
        acc=(orb[2] * scale, orb[6] * scale, orb[10] * scale),
        health=orb[3],
        ura=orb[7],
        iodn=orb[11],
        toc_gpst=toe_gpst,
        toe_gpst=toe_gpst,
    )


# Integrated states kept for the next call: every chain asks for the same satellites every pass, at
# epochs seconds apart and up to a day (geometry callers) past the record's own.
_GRIDS_MAX = 256
_GRID_STEPS = 1500  # kept per record: past them (a day at 60 s) a call integrates on alone
_grids = {}
_grids_lock = threading.Lock()


class _Grid:
    """One record's states at whole steps from its epoch, in one direction of time, and what each
    step's derivative was taken with. Lists only grow, so a reader needs no lock."""

    def __init__(self, s0):
        self.states = [s0]
        self.args = []
        self.lock = threading.Lock()


def _rk4(deriv, s, h, arg):
    """One 4th-order Runge-Kutta step of h seconds."""
    k1 = deriv(s, arg)
    k2 = deriv([s[i] + 0.5 * h * k1[i] for i in range(6)], arg)
    k3 = deriv([s[i] + 0.5 * h * k2[i] for i in range(6)], arg)
    k4 = deriv([s[i] + h * k3[i] for i in range(6)], arg)
    return tuple(
        s[i] + h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) for i in range(6)
    )


def _integrate(name, e, s0, dt, step, deriv, arg_of):
    """The state `dt` seconds from `s0`, the state of record `e` at its epoch: whole steps of
    `step`, shared by all callers and threads, then one step of what is left. arg_of(tau) is the
    second argument of `deriv` for the whole step whose midpoint is tau seconds from the epoch, and
    serves the last, shorter step too. The result depends on the record and dt alone, not on what
    was asked before, and is continuous in dt."""
    h = math.copysign(step, dt)
    key = (name, h, e["toe_gpst"], tuple(s0), tuple(e["acc"]))
    g = _grids.get(key)
    if g is None:
        with _grids_lock:
            g = _grids.get(key)
            if g is None:
                while len(_grids) >= _GRIDS_MAX:
                    del _grids[next(iter(_grids))]  # the oldest
                g = _grids[key] = _Grid(tuple(s0))
    n_step = int(abs(dt) / step)
    k = min(n_step, _GRID_STEPS)
    if len(g.args) <= k:
        with g.lock:
            while len(g.args) <= k:
                n = len(g.args)
                if len(g.states) <= n:
                    g.states.append(_rk4(deriv, g.states[n - 1], h, g.args[n - 1]))
                g.args.append(arg_of((n + 0.5) * h))
    s, arg = g.states[k], g.args[k]
    while k < n_step:
        s, k = _rk4(deriv, s, h, arg), k + 1
        arg = arg_of((k + 0.5) * h)
    return _rk4(deriv, s, dt - k * h, arg)


def _twobody_deriv(s, _=None):
    """d/dt of the inertial state (x, y, z, vx, vy, vz) under point-mass gravity (WGS84 GM)."""
    x, y, z, vx, vy, vz = s
    r2 = x * x + y * y + z * z
    g = -MU["S"] / (r2 * math.sqrt(r2))
    return (vx, vy, vz, g * x, g * y, g * z)


def _jd_utc(t_gpst):
    """Julian date (UTC) of GPS time t_gpst."""
    return (t_gpst + 315964800.0 - _GPST_UTC_S) / 86400.0 + 2440587.5


def _gmst_rad(t_gpst):
    """Greenwich mean sidereal angle (IAU 1982, UT1 ~ UTC), radians."""
    d = _jd_utc(t_gpst) - 2451545.0
    t = d / 36525.0
    g = 280.46061837 + 360.98564736629 * d + 0.000387933 * t * t
    return math.radians(g % 360.0)


def _ecl_to_equ(r, lon, lat):
    """Ecliptic (of date) spherical -> equatorial Cartesian, metres."""
    eps = math.radians(23.43929111)
    x = r * math.cos(lon) * math.cos(lat)
    y = r * math.sin(lon) * math.cos(lat)
    z = r * math.sin(lat)
    return (x, y * math.cos(eps) - z * math.sin(eps), y * math.sin(eps) + z * math.cos(eps))


def _sun_eci(t_gpst):
    """The Sun in the equatorial frame of date, metres: the low-precision series of Montenbruck
    and Gill (Satellite Orbits, 3.3.2), ~0.1 deg, ample for a perturbation of 3e-6 m/s^2."""
    t = (_jd_utc(t_gpst) + _TT_UTC_S / 86400.0 - 2451545.0) / 36525.0
    m = math.radians(357.5256 + 35999.049 * t)
    lon = math.radians(282.9400 + 1.3972 * t) + m + math.radians(
        (6892.0 * math.sin(m) + 72.0 * math.sin(2.0 * m)) / 3600.0
    )
    r = (149.619 - 2.499 * math.cos(m) - 0.021 * math.cos(2.0 * m)) * 1e9
    return _ecl_to_equ(r, lon, 0.0)


def _moon_eci(t_gpst):
    """The Moon in the equatorial frame of date, metres: Montenbruck and Gill's low-precision
    series (3.3.2), a few arcminutes and ~500 km."""
    t = (_jd_utc(t_gpst) + _TT_UTC_S / 86400.0 - 2451545.0) / 36525.0
    rad = math.radians
    l0 = rad((218.31617 + 481267.88088 * t) % 360.0)
    l = rad((134.96292 + 477198.86753 * t) % 360.0)
    lp = rad((357.52543 + 35999.04944 * t) % 360.0)
    f = rad((93.27283 + 483202.01873 * t) % 360.0)
    d = rad((297.85027 + 445267.11135 * t) % 360.0)
    sn = math.sin
    lon = l0 + rad(
        (
            22640 * sn(l) + 769 * sn(2 * l) - 4586 * sn(l - 2 * d) + 2370 * sn(2 * d)
            - 668 * sn(lp) - 412 * sn(2 * f) - 212 * sn(2 * l - 2 * d)
            - 206 * sn(l + lp - 2 * d) + 192 * sn(l + 2 * d) - 165 * sn(lp - 2 * d)
            + 148 * sn(l - lp) - 125 * sn(d) - 110 * sn(l + lp) - 55 * sn(2 * f - 2 * d)
        )
        / 3600.0
    )
    lat = rad(
        (
            18520 * sn(f + lon - l0 + rad((412 * sn(2 * f) + 541 * sn(lp)) / 3600.0))
            - 526 * sn(f - 2 * d) + 44 * sn(l + f - 2 * d) - 31 * sn(-l + f - 2 * d)
            - 25 * sn(-2 * l + f) - 23 * sn(lp + f - 2 * d) + 21 * sn(-l + f)
            + 11 * sn(-lp + f - 2 * d)
        )
        / 3600.0
    )
    cs = math.cos
    r = (
        385000.0 - 20905 * cs(l) - 3699 * cs(2 * d - l) - 2956 * cs(2 * d) - 570 * cs(2 * l)
        + 246 * cs(2 * l - 2 * d) - 205 * cs(lp - 2 * d) - 171 * cs(l + 2 * d)
        - 152 * cs(l + lp - 2 * d)
    ) * 1e3
    return _ecl_to_equ(r, lon, lat)


def _perturbed_deriv(s, bodies):
    """d/dt of the state (x, y, z, vx, vy, vz) in the inertial frame of sbas_state: the point
    mass, J2 (the frame's z is Earth's axis) and each of `bodies` ((GM, position) in the same
    frame) as a third body, the satellite's acceleration less Earth's."""
    x, y, z, vx, vy, vz = s
    r2 = x * x + y * y + z * z
    rn = math.sqrt(r2)
    g = -MU["S"] / (r2 * rn)
    k = 1.5 * J2_WGS84 * MU["S"] * RE_WGS84 * RE_WGS84 / (r2 * r2 * rn)
    zz = 5.0 * z * z / r2
    ax = g * x + k * x * (zz - 1.0)
    ay = g * y + k * y * (zz - 1.0)
    az = g * z + k * z * (zz - 3.0)
    for mu_b, (bx, by, bz) in bodies:
        dx, dy, dz = bx - x, by - y, bz - z
        d3 = (dx * dx + dy * dy + dz * dz) ** 1.5
        b3 = (bx * bx + by * by + bz * bz) ** 1.5
        ax += mu_b * (dx / d3 - bx / b3)
        ay += mu_b * (dy / d3 - by / b3)
        az += mu_b * (dz / d3 - bz / b3)
    return (vx, vy, vz, ax, ay, az)


def sbas_state(e, t_gpst, model=None):
    """ECEF (WGS84) position (m) and velocity (m/s) of an SBAS GEO at t_gpst from its MT9 state
    vector (RINEX S record), by `model` (SBAS_MODEL when None).

    "perturbed" (the default): the record's (position, velocity) is taken into an inertial frame
    whose axes coincide with ECEF at the record epoch (the velocity gains omega x r), integrated
    by 4th-order Runge-Kutta at SBAS_STEP_S (_integrate) under the point mass, J2 and the Sun and the
    Moon (_sun_eci, _moon_eci, placed once per step at its midpoint and turned into the frame by
    the Greenwich sidereal angle at the epoch), and rotated back to ECEF by the Earth rotation
    over the elapsed time. Against the later records of the WAAS GEOs (the BRDC of 2026-12-12,
    each record propagated to every later one): median position error 6-8 m at 30-60 min of age,
    13-14 m at 60-90 min and 19-23 m at 90-120 min, against 32-37, 83-108 and 157-226 m for
    "twobody". An L5 chip is 29.3 m, the trackers pull in +-0.5 chip and the fleet trim reaches
    +-1.47; the BRDC lands about hourly and 15-20 min late, so 0.3-1.5 h of age is the norm.

    "twobody": the same integration under the point mass alone. The record's acceleration is
    unused by both: it is the ECEF acceleration at MT9's 1.25e-5 m/s^2 LSB (DO-229), coarser than
    the perturbations themselves.

    "constaccel": the MT9 polynomial pos + vel dt + acc dt^2 / 2, the ICD's extrapolation for
    minutes about the epoch.

    Past SBAS_MAX_AGE_S from the epoch a warning is raised, as glonass_state does past its
    intended window; predict_all's clock-grade window stops there."""
    if model is None:
        model = SBAS_MODEL
    dt = t_gpst - e["toe_gpst"]
    if abs(dt) > SBAS_MAX_AGE_S:
        warnings.warn("SBAS record propagated beyond 2 h of its epoch", stacklevel=2)
    if model == "constaccel":
        pos = tuple(
            e["pos"][i] + e["vel"][i] * dt + 0.5 * e["acc"][i] * dt * dt
            for i in range(3)
        )
        vel = tuple(e["vel"][i] + e["acc"][i] * dt for i in range(3))
        return pos, vel
    if model not in ("twobody", "perturbed"):
        raise ValueError("sbas_state: unknown model %r" % (model,))
    w = OMEGA_E["S"]
    x, y, z = e["pos"]
    vx, vy, vz = e["vel"]
    # Inertial axes = ECEF axes at the epoch: the position carries over, the velocity gains the
    # frame's own motion omega x r = (-w y, w x, 0).
    s = [x, y, z, vx - w * y, vy + w * x, vz]
    if model == "twobody":
        s = _integrate(model, e, s, dt, SBAS_STEP_S, _twobody_deriv, lambda tau: None)
    else:
        g0 = _gmst_rad(e["toe_gpst"])
        c0, s0 = math.cos(g0), math.sin(g0)

        def bodies(tau):
            tm = e["toe_gpst"] + tau
            return tuple(
                (mu_b, (c0 * px + s0 * py, c0 * py - s0 * px, pz))
                for mu_b, (px, py, pz) in ((MU_SUN, _sun_eci(tm)), (MU_MOON, _moon_eci(tm)))
            )

        s = _integrate(model, e, s, dt, SBAS_STEP_S, _perturbed_deriv, bodies)
    # ECEF has turned eastward by w dt since the epoch: take omega x r back out of the velocity
    # and rotate both vectors about z by -w dt.
    x, y, z, vx, vy, vz = s
    vx, vy = vx + w * y, vy - w * x
    c, sn = math.cos(w * dt), math.sin(w * dt)
    return (c * x + sn * y, c * y - sn * x, z), (c * vx + sn * vy, c * vy - sn * vx, vz)


def _glonass_record(prn, af, orb, tb_gpst):
    """GLONASS R record -> eph dict. The three orbit lines carry X/X'/X''/health, Y/Y'/Y''/k and
    Z/Z'/Z''/age in PZ-90.11 km; stored here in metres. The epoch is tb in UTC, so the caller
    passes it as GPST. af0/af1 are the RINEX fields (-tau_n, +gamma_n), the same sign convention
    as the G/E/C clock polynomial, so the clock reads af0 + af1 * (t - toc) for every system."""
    pos = (orb[0] * 1e3, orb[4] * 1e3, orb[8] * 1e3)
    if (
        math.sqrt(sum(p * p for p in pos)) < 1.0e6
    ):  # sanity: reject empty/garbled records
        return None
    return dict(
        sys="R",
        prn=prn,
        af0=af[0],
        af1=af[1],
        frame_time=af[2],
        pos=pos,
        vel=(orb[1] * 1e3, orb[5] * 1e3, orb[9] * 1e3),
        acc=(orb[2] * 1e3, orb[6] * 1e3, orb[10] * 1e3),
        health=orb[3],
        k=int(round(orb[7])),
        age=orb[11],
        toc_gpst=tb_gpst,
        toe_gpst=tb_gpst,
    )


def _glonass_deriv(s, acc):
    """d/dt of the state (x, y, z, vx, vy, vz) in the rotating PZ-90.11 frame: central + J2
    gravity, centrifugal and Coriolis terms, and the record's lunisolar acceleration held
    constant (GLONASS ICD equations of motion)."""
    x, y, z, vx, vy, vz = s
    r2 = x * x + y * y + z * z
    r = math.sqrt(r2)
    mu = MU["R"]
    w = OMEGA_E["R"]
    g = -mu / (r2 * r)
    j = -1.5 * J2_PZ90 * mu * A_E_PZ90 * A_E_PZ90 / (r2 * r2 * r)
    z5 = 5.0 * z * z / r2
    return (
        vx,
        vy,
        vz,
        g * x + j * x * (1.0 - z5) + w * w * x + 2.0 * w * vy + acc[0],
        g * y + j * y * (1.0 - z5) + w * w * y - 2.0 * w * vx + acc[1],
        g * z + j * z * (3.0 - z5) + acc[2],
    )


def glonass_state(e, t_gpst):
    """PZ-90.11 ECEF position (m) and velocity (m/s) at t_gpst: 4th-order Runge-Kutta from the
    record's state at tb, at GLONASS_STEP_S (_integrate). A record is meant for +-15 min about tb;
    further is allowed with a warning, since the oblateness-only model drifts past that."""
    dt = t_gpst - e["toe_gpst"]
    if abs(dt) > GLONASS_INTENDED_S:
        warnings.warn(
            "GLONASS record propagated beyond 15 min of its epoch", stacklevel=2
        )
    s = _integrate(
        "R",
        e,
        tuple(e["pos"]) + tuple(e["vel"]),
        dt,
        GLONASS_STEP_S,
        _glonass_deriv,
        lambda tau: e["acc"],
    )
    return tuple(s[:3]), tuple(s[3:])


def load_gw_table(path, transits=False, sys="W"):
    """GuoWang (no broadcast ephemeris, #227): {(sys, prn): [record, ...]} from the table
    scripts/gnss/site/gw_ephem_table.py writes, one record per satellite pass segment: ITRS
    position and velocity on a regular grid (t0_gpst, dt), from the satellite's TLE (SGP4,
    propagated off the broker; the broker interpolates). prn = the satellite's G2' phase + 1.
    The records carry health 0 and a constant clock, clk_s = -theta: each satellite starts its
    code theta after every UTC 2 ms boundary (guowang_1202_db.json), so the code-phase model
    treats it as a satellite clock offset; the frequencies match the TLE Doppler to ~10 ppb.

    With `transits`, the table's "transits" instead: every satellite's passes near the
    boresight, code known or not, keyed ("W", catalogue number) and with no clock. They are
    geometry for the transit sky (sky.transit_sky) only.

    `sys` is the constellation the table is for: W (GuoWang) or X (CentiSpace-1, the same table
    format from the same script, theta from its own pass fits); TLE_SYS lists both.

    A corrected table (schema chord-gnss-gw-ephem/1, scripts/gnss/site/cs_corr_apply.py) keeps
    its records under "records_corr": their grid is the elements alone, and a record's "corr"
    holds what was measured on top (along-track shift, radial and normal offsets, a clock
    line; _gw_state and _gw_clk apply it). Its "records" is one entry that a reader without
    "corr" fails on, so that reader keeps its last table and never tracks an uncorrected one."""
    import json

    with open(path) as fh:
        doc = json.load(fh)
    out = {}
    key = "transits" if transits else ("records_corr" if "records_corr" in doc else "records")
    for r in doc.get(key, []):
        r = dict(r, sys=sys, health=0)
        out.setdefault((sys, int(r["catnum" if transits else "prn"])), []).append(r)
    return out


def _gw_grid(e, t_gpst):
    """Cubic Hermite interpolation of a GuoWang table record (position and velocity at the
    grid points); a few ms past either end (the light-time step) is extrapolated."""
    pos, vel, dt = e["pos"], e["vel"], float(e["dt"])
    n = len(pos)
    x = (t_gpst - float(e["t0_gpst"])) / dt
    k = min(max(int(math.floor(x)), 0), n - 2)
    s = x - k
    s2, s3 = s * s, s * s * s
    h00, h10, h01, h11 = 2 * s3 - 3 * s2 + 1, s3 - 2 * s2 + s, -2 * s3 + 3 * s2, s3 - s2
    d00, d10, d01, d11 = (
        6 * s2 - 6 * s,
        3 * s2 - 4 * s + 1,
        -6 * s2 + 6 * s,
        3 * s2 - 2 * s,
    )
    p0, p1, v0, v1 = pos[k], pos[k + 1], vel[k], vel[k + 1]
    p = tuple(
        h00 * p0[i] + h10 * dt * v0[i] + h01 * p1[i] + h11 * dt * v1[i]
        for i in range(3)
    )
    v = tuple(
        (d00 * p0[i] + d10 * dt * v0[i] + d01 * p1[i] + d11 * dt * v1[i]) / dt
        for i in range(3)
    )
    return p, v


def _gw_state(e, t_gpst):
    """A TLE-table record's ITRS position and velocity at t_gpst, with the record's correction
    ("corr", optional: a measured per-pass term on top of the elements) applied:

        position(t) = orbit(t + along_dt_s) + dR_m * rhat + dN_m * nhat

    along_dt_s shifts the satellite along its inertial orbit (> 0: ahead of the elements; not
    the record's "dt", its grid step), so the grid is read that much later and turned back by
    the Earth's rotation over it; rhat is radial and nhat the orbit normal (r x v_inertial).
    The grid must then be the elements alone, with nothing baked in. The clock terms of "corr"
    are sat_pos_clk's (_gw_clk); they add to clk_s, so a sweep step's own offset survives."""
    c = e.get("corr")
    if not c:
        return _gw_grid(e, t_gpst)
    d = float(c.get("along_dt_s", 0.0))
    p, v = _gw_grid(e, t_gpst + d)
    w = OMEGA_E[e["sys"]]
    if d:
        cs, sn = math.cos(w * d), math.sin(w * d)
        p = (p[0] * cs - p[1] * sn, p[0] * sn + p[1] * cs, p[2])
        v = (v[0] * cs - v[1] * sn, v[0] * sn + v[1] * cs, v[2])
    dr, dn = float(c.get("dR_m", 0.0)), float(c.get("dN_m", 0.0))
    if dr or dn:
        r = math.sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2])
        rh = (p[0] / r, p[1] / r, p[2] / r)
        vi = (v[0] - w * p[1], v[1] + w * p[0], v[2])  # inertial velocity, ITRS axes
        n = (p[1] * vi[2] - p[2] * vi[1], p[2] * vi[0] - p[0] * vi[2], p[0] * vi[1] - p[1] * vi[0])
        nn = math.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2])
        nh = (n[0] / nn, n[1] / nn, n[2] / nn)
        # In the rotating frame rhat turns with the satellite and nhat (fixed inertially)
        # turns back with the Earth: d(nhat)/dt = -omega x nhat.
        vr = sum(v[i] * rh[i] for i in range(3))
        rhd = tuple((v[i] - vr * rh[i]) / r for i in range(3))
        nhd = (w * nh[1], -w * nh[0], 0.0)
        p = tuple(p[i] + dr * rh[i] + dn * nh[i] for i in range(3))
        v = tuple(v[i] + dr * rhd[i] + dn * nhd[i] for i in range(3))
    return p, v


def _gw_clk(e, t_gpst):
    """A TLE-table record's clock (s): clk_s, plus its correction's offset and line:
    clk_s + corr.clk_s + corr.clk_rate * (t - corr.clk_ref_gpst)."""
    clk = float(e.get("clk_s", 0.0))
    c = e.get("corr")
    if c:
        clk += float(c.get("clk_s", 0.0))
        if c.get("clk_rate"):
            clk += float(c["clk_rate"]) * (t_gpst - float(c.get("clk_ref_gpst", e["toe_gpst"])))
    return clk


def sat_pos_clk(e, t_gpst):
    """ICD propagation -> ECEF position (m), velocity (m/s), clock offset (s): Kepler for
    G/E/C, the integrated state vector for R, the interpolated TLE table for W (GuoWang).
    t_gpst = seconds since the GPS epoch (continuous, no week rollover)."""
    if e["sys"] in TLE_SYS:
        pos, vel = _gw_state(e, t_gpst)
        return pos, vel, _gw_clk(e, t_gpst)
    if e["sys"] == "S":
        pos, vel = sbas_state(e, t_gpst)
        return pos, vel, e["af0"] + e["af1"] * (t_gpst - e["toc_gpst"])
    if e["sys"] == "R":
        pos, vel = glonass_state(e, t_gpst)
        # -tau_n + gamma_n * (t - tb); the ICD folds the relativistic term into tau_n.
        return pos, vel, e["af0"] + e["af1"] * (t_gpst - e["toc_gpst"])
    mu = MU[e["sys"]]
    om_e = OMEGA_E[e["sys"]]
    a = e["sqrta"] ** 2
    n = math.sqrt(mu / a ** 3) + e["dn"]
    tk = t_gpst - e["toe_gpst"]
    m = e["m0"] + n * tk
    ek = m
    for _ in range(12):
        ek = m + e["ecc"] * math.sin(ek)
    sv = math.sqrt(1 - e["ecc"] ** 2)
    vk = math.atan2(sv * math.sin(ek), math.cos(ek) - e["ecc"])
    phi = vk + e["omega"]
    s2p, c2p = math.sin(2 * phi), math.cos(2 * phi)
    du = e["cus"] * s2p + e["cuc"] * c2p
    dr = e["crs"] * s2p + e["crc"] * c2p
    di = e["cis"] * s2p + e["cic"] * c2p
    u = phi + du
    r = a * (1 - e["ecc"] * math.cos(ek)) + dr
    ik = e["i0"] + di + e["idot"] * tk
    om = e["omega0"] + (e["omegadot"] - om_e) * tk - om_e * e["toe_sow"]
    x, y = r * math.cos(u), r * math.sin(u)
    so, co = math.sin(om), math.cos(om)
    si, ci = math.sin(ik), math.cos(ik)
    X = x * co - y * ci * so
    Y = x * so + y * ci * co
    Z = y * si
    # Velocity by central difference over +-0.5 s. A forward difference estimates v(t + h/2), a
    # 0.25 s time-tag offset: at a 0.37 Hz/s Doppler rate that is 0.024 m/s, 0.09 Hz at L5, six
    # times the ~15 mHz a 0.1 rad phase budget over a 1 s window allows. The central form's
    # leading error is (h^2/6)*jerk, ~3e-6 m/s at GPS altitude.
    dt = 0.5
    e2 = dict(e)
    pp = _pos_only(e2, t_gpst + dt)
    pm = _pos_only(e2, t_gpst - dt)
    V = tuple((pp[k] - pm[k]) / (2.0 * dt) for k in range(3))
    # clock: polynomial + relativistic
    tc = t_gpst - e["toc_gpst"]
    clk = (
        e["af0"]
        + e["af1"] * tc
        + e["af2"] * tc * tc
        + F_REL * e["ecc"] * e["sqrta"] * math.sin(ek)
    )
    return (X, Y, Z), V, clk


# -- Broadcast group delay ----------------------------------------------------------------
# Carrier frequencies (Hz) and the gamma = (f_ref/f_signal)^2 scalings the ICDs use.
F_E1 = F_L1 = 1575.42e6
F_L2 = 1227.60e6
F_E5A = F_L5 = 1176.45e6
F_E5B = 1207.14e6
GAMMA_L1L2 = (F_L1 / F_L2) ** 2  # 1.64694
GAMMA_E1E5A = (F_E1 / F_E5A) ** 2  # 1.79329
GAMMA_E1E5B = (F_E1 / F_E5B) ** 2  # 1.70325

# RINEX 3 GAL dataSources bits (BROADCAST ORBIT 5 field 2, parsed into e["l2_codes"]):
# bit 8 = clock referenced to (E5a, E1)  [F/NAV];  bit 9 = referenced to (E5b, E1)  [I/NAV].
_GAL_CLK_E5A = 0x100
_GAL_CLK_E5B = 0x200


def group_delay_s(e, signal, dcb=None):
    """Seconds to add to the broadcast clock so it refers to `signal`'s own code phase.

    The broadcast clock is fitted to some other signal combination (GPS LNAV to L1/L2, Galileo
    F/NAV to E1/E5a and I/NAV to E1/E5b, BeiDou D1/D2 to B3I), so a single-frequency user of
    any other signal owes the corresponding group-delay differential.

    A constellation-common part is degenerate with the receiver clock, so a chain that solves
    its own clock never sees it. What this buys is the per-satellite spread (GPS TGD spans tens
    of ns, BeiDou TGD +-45 ns: tenths of a chip at 10.23 Mchip/s), which otherwise lands in
    the satellite's code bias. It does not move a constellation offset.

    The Galileo BRDC mixes F/NAV and I/NAV records and best_eph picks by toe alone, so the clock
    reference a satellite gets can change at a refresh. Both cross-type conversions follow the
    ICD identity t_E1 = t_IF_a - BGD_a = t_IF_b - BGD_b, so a record-type change does not step
    the satellite's clock by the BGD difference.

    Returns 0.0 for a signal not handled below (Galileo E6 and GLONASS L2OC among them) and
    when the term is unavailable rather than guessing, notably BeiDou B2a and B1C, whose
    TGD_B2ap and TGD_B1Cp are in B-CNAV2 and B-CNAV1 and absent from RINEX 3 (which carries
    only TGD1 B1I/B3I and TGD2 B2I/B3I).

    GLONASS L3OC has no broadcast term and no DCB line; its per-satellite offset from the FDMA
    clock is this module's own measured table (glonass_l3_bias_s, #210), looked up by the slot
    and the record's epoch, so a slot reassignment changes the term with the satellite.
    """
    if not signal:
        return 0.0
    sig = str(signal).lower()
    sysc = e.get("sys")
    if sysc in TLE_SYS:
        return 0.0  # no clock model, no group delay (load_gw_table)
    if sysc == "R":
        if "l3" in sig:
            return glonass_l3_bias_s(
                int(e.get("prn") or 0), float(e.get("toe_gpst") or 0.0)
            )
        return 0.0
    # Measured DCBs (gnss_dcb.signal_bias_s) take precedence when loaded. They cover GPS L1 C/A,
    # L5 and L2C, Galileo E1, E5a and E5b and BeiDou B1I, B2a and B2b (B2a's broadcast term is
    # not in RINEX 3 at all) and return None otherwise, so a missing pair falls through to the
    # broadcast term for that satellite alone. The product is zero-mean per constellation, so it
    # carries the per-satellite spread and no constellation-common level; only the broadcast term
    # has one.
    if dcb:
        try:
            import gnss_dcb as _dcbmod

            _inav = (
                bool(int(e.get("l2_codes") or 0) & _GAL_CLK_E5B)
                if sysc == "E"
                else False
            )
            _v = _dcbmod.signal_bias_s(
                dcb, sysc, int(e.get("prn") or 0), sig, gal_inav=_inav
            )
            if _v is not None and math.isfinite(_v):
                return _v
        except Exception:
            pass
    tgd = float(e.get("tgd") or 0.0)  # G, J: TGD | E: BGD(E1,E5a) | C: TGD1(B1I,B3I)
    tgd2 = float(e.get("iodc") or 0.0)  # E: BGD(E1,E5b) | C: TGD2(B2I,B3I) | G: IODC
    if sysc in ("G", "J"):
        # L5: IS-GPS-705's term is -TGD + ISC_L5I5 (the form the DCB path computes). ISC_L5I5
        # is CNAV-only and not in RINEX 3, so it is taken as 0. Scaling TGD as 1/f^2
        # (gamma_15 * TGD) would assume ISC_L5I5 = (1 - gamma_15) * TGD, which the ICD does not.
        # QZSS L5 has the same term (IS-QZSS-PNT), with ISC_L5Q5 taken as 0 likewise.
        if "l5" in sig:
            return -tgd
        # L2C: IS-GPS-200's term is -TGD + ISC_L2C, and ISC_L2C is CNAV-only too. TGD is
        # defined on L1P/L2P, so -gamma_12 * TGD is the L2P term exactly, and L2C on the same
        # carrier differs from it only by its code bias against P(Y). Per satellite it fits the
        # CAS product's L2C biases to about 1 ns rms, where -TGD leaves about 5 ns.
        # QZSS: the LNAV clock of the satellites that send L2C is the L1C/A-L2C iono-free
        # clock, so ISC_L2C = (1 - gamma_12) * TGD and -gamma_12 * TGD is the L2C term exactly
        # (IS-QZSS-PNT 5.8.1).
        if "l2c" in sig:
            return -GAMMA_L1L2 * tgd
        if "l1" in sig:
            return -tgd
        return 0.0
    if sysc == "E":
        ds = int(e.get("l2_codes") or 0)
        ref_a = bool(
            ds & _GAL_CLK_E5A
        )  # F/NAV: clock is the E1/E5a iono-free combination
        ref_b = bool(
            ds & _GAL_CLK_E5B
        )  # I/NAV: clock is the E1/E5b iono-free combination
        if not (ref_a or ref_b):
            ref_a = True  # unflagged records: treat as F/NAV, the ICD default
        if "e5a" in sig:
            if ref_a:
                return -GAMMA_E1E5A * tgd
            # I/NAV record used for E5a: t_IF_a = t_IF_b + BGD_a - BGD_b, then apply E5a's own.
            return -(GAMMA_E1E5A - 1.0) * tgd - tgd2
        if "e5b" in sig:
            if ref_b:
                return -GAMMA_E1E5B * tgd2
            # F/NAV record used for E5b, the mirror of the above.
            return -tgd - (GAMMA_E1E5B - 1.0) * tgd2
        if "e1" in sig:
            return -(tgd if ref_a else tgd2)
        return 0.0
    if sysc == "C":
        # The D1/D2 clock is B3I-referenced. B2b shares B2I's carrier (1207.14 MHz), so TGD2
        # applies to it; B2a (1176.45 MHz) needs TGD_B2ap, which RINEX 3 does not carry, so it
        # gets 0 rather than a borrowed TGD2. TGD1 is B1I's term; B1C needs TGD_B1Cp from
        # B-CNAV1, also absent from RINEX 3, so B1C gets 0 for the same reason.
        if "b2b" in sig:
            return -tgd2
        if "b1i" in sig:
            return -tgd
        return 0.0
    return 0.0


def _pos_only(e, t_gpst):
    if e["sys"] in TLE_SYS:
        return _gw_state(e, t_gpst)[0]
    if e["sys"] == "S":
        return sbas_state(e, t_gpst)[0]
    if e["sys"] == "R":
        return glonass_state(e, t_gpst)[0]
    mu = MU[e["sys"]]
    om_e = OMEGA_E[e["sys"]]
    a = e["sqrta"] ** 2
    n = math.sqrt(mu / a ** 3) + e["dn"]
    tk = t_gpst - e["toe_gpst"]
    m = e["m0"] + n * tk
    ek = m
    for _ in range(12):
        ek = m + e["ecc"] * math.sin(ek)
    sv = math.sqrt(1 - e["ecc"] ** 2)
    vk = math.atan2(sv * math.sin(ek), math.cos(ek) - e["ecc"])
    phi = vk + e["omega"]
    s2p, c2p = math.sin(2 * phi), math.cos(2 * phi)
    u = phi + e["cus"] * s2p + e["cuc"] * c2p
    r = a * (1 - e["ecc"] * math.cos(ek)) + e["crs"] * s2p + e["crc"] * c2p
    ik = e["i0"] + e["cis"] * s2p + e["cic"] * c2p + e["idot"] * tk
    om = e["omega0"] + (e["omegadot"] - om_e) * tk - om_e * e["toe_sow"]
    x, y = r * math.cos(u), r * math.sin(u)
    so, co = math.sin(om), math.cos(om)
    si, ci = math.sin(ik), math.cos(ik)
    return (x * co - y * ci * so, x * so + y * ci * co, y * si)


def _ecef_of_llh(lat, lon, alt):
    a, f = 6378137.0, 1 / 298.257223563
    e2 = f * (2 - f)
    sl, cl = math.sin(math.radians(lat)), math.cos(math.radians(lat))
    so, co = math.sin(math.radians(lon)), math.cos(math.radians(lon))
    N = a / math.sqrt(1 - e2 * sl * sl)
    return ((N + alt) * cl * co, (N + alt) * cl * so, (N * (1 - e2) + alt) * sl)


def _range_m(e, rx, lat, lon, t):
    """Range (m) from rx to satellite record e at reception time t (light time and Sagnac as in
    predict_all)."""
    tau = 0.075
    for _ in range(2):
        pos = sat_pos_clk(e, t - tau)[0]
        th = OMEGA_E[e["sys"]] * tau
        pos_rx = (
            pos[0] * math.cos(th) + pos[1] * math.sin(th),
            -pos[0] * math.sin(th) + pos[1] * math.cos(th),
            pos[2],
        )
        tau = _azel(rx, pos_rx, lat, lon)[2] / C_LIGHT
    return tau * C_LIGHT


def _azel(rx, sat, lat, lon):
    dx = [s - r for s, r in zip(sat, rx)]
    sl, cl = math.sin(math.radians(lat)), math.cos(math.radians(lat))
    so, co = math.sin(math.radians(lon)), math.cos(math.radians(lon))
    e = -so * dx[0] + co * dx[1]
    n = -sl * co * dx[0] - sl * so * dx[1] + cl * dx[2]
    u = cl * co * dx[0] + cl * so * dx[1] + sl * dx[2]
    rng = math.sqrt(sum(d * d for d in dx))
    return math.degrees(math.atan2(e, n)) % 360.0, math.degrees(math.asin(u / rng)), rng


def gpst_of_utc(t_utc):
    """datetime UTC (or unix seconds) -> continuous GPST seconds since the GPS epoch."""
    if isinstance(t_utc, (int, float)):
        t_utc = datetime.fromtimestamp(t_utc, tz=timezone.utc)
    return (t_utc - GPS_EPOCH).total_seconds() + GPS_UTC_LEAP


# Satellites predict_all's health gate counts as healthy, keyed (sys, prn): they broadcast a
# non-zero health word but transmit, and the chains track them and use their measurements like
# any other's. Each entry names the satellite and the evidence.
HEALTH_GATE_EXEMPT = {
    # Galileo GSAT0202, launched 2014 into an eccentric orbit. I/NAV health 130 (E1-B and E5b
    # "out of service"), F/NAV 16 (E5a), yet it passed 2.0 deg from boresight on 2026-10-31
    # 00:47Z at ~+13 dB per input in the E5a, E5b and E6 lobes while no chain tracked it.
    ("E", 14): "GSAT0202",
    # Galileo GSAT0201, GSAT0202's twin: the same orbit type and the same health words.
    ("E", 18): "GSAT0201",
    # Galileo GSAT0209: the same health words on 2026-11-25. Up 07:15-14:10Z and never within
    # 29 deg of boresight, with no lane it raised the projected residual in the E5a, E5b and E6
    # lobes by 4 dB.
    ("E", 9): "GSAT0209",
    # QZSS QZS-7 (J09, PRN 201) at 175 W, not yet in service: health 55, the L5 bit set.
    # On 2026-11-25 its L5 signal was in the visibilities all night from az 243 el 11-16, a mode
    # fixed in the array frame with the spectrum of a 10.23 Mcps code at 1176.45 MHz.
    ("J", 201): "QZS-7",
}


class EphRecords(list):
    """One satellite's records, as parse_rinex_nav returns them: a list that carries best_eph's
    index of it. Every chain asks for every satellite's record several times a pass, and a
    scan of a list of a hundred records each time was half the cost of predict_all.

    toe_index is (length, the toes in ascending order, each one's place in the list), built at
    the first query. It lives on the list so that it is dropped with the records at a re-parse.
    The records are not edited after the parse; a list whose length changed is indexed again.
    """

    toe_index = None


def best_eph(records, t_gpst, max_age=14400.0):
    """The record whose toe is nearest t, within max_age (default 4 h); None if all stale.
    Of several equally near, the first in `records`. A GuoWang table record (load_gw_table) is
    valid only inside its segment, so for those the covering segment is taken and max_age does
    not apply."""
    if records and records[0].get("sys") in TLE_SYS:
        cand = [e for e in records if e["t0_gpst"] <= t_gpst <= e["t1_gpst"]]
        return min(cand, key=lambda e: abs(t_gpst - e["toe_gpst"])) if cand else None
    if not isinstance(records, EphRecords):
        cand = [e for e in records if abs(t_gpst - e["toe_gpst"]) < max_age]
        return min(cand, key=lambda e: abs(t_gpst - e["toe_gpst"])) if cand else None
    ent = records.toe_index
    if ent is None or ent[0] != len(records):
        toe = [e["toe_gpst"] for e in records]
        order = sorted(range(len(toe)), key=toe.__getitem__)
        ent = records.toe_index = (len(toe), [toe[i] for i in order], order)
    n, toes, order = ent
    # The nearest toe is one of the two that bracket t.
    i = bisect.bisect_left(toes, t_gpst)
    near = abs(t_gpst - toes[i - 1]) if i > 0 else None
    if i < n and (near is None or abs(t_gpst - toes[i]) < near):
        near = abs(t_gpst - toes[i])
    if near is None or not near < max_age:
        return None
    # Equally near toes (a repeated toe, or one each side of t) sit next to the bracket.
    first = n
    j = i - 1
    while j >= 0 and abs(t_gpst - toes[j]) == near:
        first = min(first, order[j])
        j -= 1
    j = i
    while j < n and abs(t_gpst - toes[j]) == near:
        first = min(first, order[j])
        j += 1
    return records[first]


def _sat_geometry(e, rx, lat, lon, t, mask_deg):
    """One record seen from rx at reception time t (GPST): (az, el, range_m, range_rate_mps,
    clock_s, range_acc_mps2), or None below mask_deg. range_acc_mps2 is None except for W."""
    # light-time + Sagnac: two iterations are plenty
    tau = 0.075
    for _ in range(2):
        pos, vel, clk = sat_pos_clk(e, t - tau)
        # rotate the sat position into the ECEF frame at reception time
        th = OMEGA_E[e["sys"]] * tau
        px = pos[0] * math.cos(th) + pos[1] * math.sin(th)
        py = -pos[0] * math.sin(th) + pos[1] * math.cos(th)
        pos_rx = (px, py, pos[2])
        az, el, rng = _azel(rx, pos_rx, lat, lon)
        tau = rng / C_LIGHT
    if el < mask_deg:
        return None
    # vel is in the transmit-epoch frame, like pos: rotate it by the same angle so the
    # range rate is taken in the reception frame.
    vel_rx = (
        vel[0] * math.cos(th) + vel[1] * math.sin(th),
        -vel[0] * math.sin(th) + vel[1] * math.cos(th),
        vel[2],
    )
    # The light time tau = rng/c changes by rr/c per second, which moves the transmit epoch
    # (scaling vel_rx by 1 - rr/c) and the Sagnac angle (d(pos_rx)/d(th) = (py, -px, 0)).
    # With a = u.vel_rx and b = u.(py, -px, 0) for the unit line of sight u,
    # rr = a*(1 - rr/c) + omega*b*rr/c, solved for rr. The terms are up to a few mm/s.
    a = sum((p - r) * v for p, r, v in zip(pos_rx, rx, vel_rx)) / rng
    b = (px * rx[1] - py * rx[0]) / rng
    rr = a / (1.0 + (a - OMEGA_E[e["sys"]] * b) / C_LIGHT)
    range_acc = None
    if e["sys"] in TLE_SYS:
        # LEO: the range acceleration (~30 m/s^2 near the beam) moves the code epoch by a
        # chip in a few seconds, so cp_predicted carries the range quadratically for W and X.
        r_m, r_p = (
            _range_m(e, rx, lat, lon, t - 1.0),
            _range_m(e, rx, lat, lon, t + 1.0),
        )
        range_acc = r_p - 2.0 * rng + r_m
    return az, el, rng, rr, clk, range_acc


def predict_all(
    eph,
    lat,
    lon,
    alt,
    t_utc,
    mask_deg=0.0,
    max_age=14400.0,
    signal=None,
    dcb=None,
    health_gate=True,
    tropo=False,
    iono=None,
    sysc=None,
    memo=None,
):
    """Per visible satellite: az/el, geometric range (m) with the Earth-rotation (Sagnac)
    correction, range rate (m/s) and satellite clock (s). The receiver clock is not included:
    solving it from measured minus predicted is the time bootstrap.

    Atmosphere, as separate one-way delays (m) to add to range_m, so a consumer that wants
    geometry only keeps it: `tropo=True` fills tropo_m with the Saastamoinen slant delay from
    the site (gnss_atmos); `iono=(alpha, beta, f_hz)` fills iono_m with the Klobuchar delay at
    carrier f_hz. Both are 0.0 when off.

    max_age (s) is the toe validity window (default 4 h). Geometry-only callers (gnss_observables,
    sky.transit_sky, the beam cube) widen it so a stale or offline-cached ephemeris still yields
    az/el through a network gap; Keplerian propagation stays sub-degree and within a few km for
    many hours past toe. Dead reckoning, which needs the clock, keeps the default; toe_age_s is
    per satellite so a consumer can still gate on freshness. GLONASS records are state vectors
    integrated from tb, so a window at or under the default is cut to GLONASS_MAX_AGE_S for R.

    `signal` (with `dcb`) refers sat_clk_s to that signal's code (group_delay_s; tgd_s is the
    correction applied). signal=None leaves the broadcast clock as it is.

    health_gate=False keeps unhealthy records (BeiDou and SBAS are never gated, see below) and
    marks their rows `unhealthy`: an unhealthy satellite still transmits and still captures the
    array, so the chains' skies set it to track and lane the satellite, and keep a marked row
    out of every shared estimate. The key is absent on a healthy row. Science callers keep the
    gate. The HEALTH_GATE_EXEMPT satellites count as healthy.

    `sysc` predicts one constellation only, for a caller that reads no other: the rows are
    those of the full call. `memo` is a dict the caller owns and passes to several calls of one
    pass, so calls at one epoch propagate each record once whatever their other options (the
    dead-reckon sky and the transit sky); it must not outlive the pass or be shared between
    threads."""
    t = gpst_of_utc(t_utc)
    rx = _ecef_of_llh(lat, lon, alt)
    out = {}
    for key, recs in eph.items():
        if sysc is not None and key[0] != sysc:
            continue
        # A clock-grade window (the default or tighter) is cut to GLONASS_MAX_AGE_S for R;
        # geometry callers that widened it keep their window.
        e = best_eph(
            recs,
            t,
            min(max_age, GLONASS_MAX_AGE_S)
            if key[0] == "R" and max_age <= 14400.0
            else min(max_age, SBAS_MAX_AGE_S)
            if key[0] == "S" and max_age <= 14400.0
            else max_age,
        )
        if e is None:
            continue
        health = e.get("health", 0)
        if key[0] == "J":
            # QZSS health is per signal, and the L1C/A and L1C/B bits are never both clear
            # (one satellite sends only one of the two), so the whole word is non-zero on a
            # healthy satellite. The gate reads the bit of the signal the chains track: L2C
            # for an L2C signal, otherwise L5.
            health = int(health) & (
                QZSS_HEALTH_L2 if "l2c" in str(signal or "").lower() else QZSS_HEALTH_L5
            )
        # SBAS is exempt too: the RINEX S health is MT17's status bitmask (ranging /
        # corrections / integrity flags; WAAS reads 31 with the signal on the air),
        # and a lane direction (#190) needs the transmission, not a ranging licence.
        # BeiDou is exempt: SatH1 describes B1I, so a BDS-3 satellite can carry SatH1 = 1
        # while the signal a chain tracks is fine, and the gate would drop it.
        # TODO: try the strict gate for C on sky; if no healthy satellite is lost, remove
        # the exemption.
        unhealthy = (
            health not in (0, 0.0)
            and key[0] not in "CS"
            and key not in HEALTH_GATE_EXEMPT
        )
        if unhealthy and health_gate:
            continue
        if memo is None:
            geo = _sat_geometry(e, rx, lat, lon, t, mask_deg)
        else:
            # The entry holds the record, so its id stays its own while the memo lives.
            mk = (id(e), t, lat, lon, alt, mask_deg)
            hit = memo.get(mk)
            if hit is None:
                hit = memo[mk] = (e, _sat_geometry(e, rx, lat, lon, t, mask_deg))
            geo = hit[1]
        if geo is None:
            continue
        az, el, rng, rr, clk, range_acc = geo
        # Refer the broadcast clock to `signal` (group_delay_s). Only dead reckoning passes
        # one; signal=None leaves the clock as broadcast.
        _gd = group_delay_s(e, signal, dcb)
        out[key] = dict(
            az=az,
            el=el,
            range_m=rng,
            range_rate_mps=rr,
            sat_clk_s=clk + _gd,
            tgd_s=_gd,
            toe_age_s=t - e["toe_gpst"],
            tropo_m=gnss_atmos.tropo_delay_m(el, lat, alt) if tropo else 0.0,
            iono_m=(
                gnss_atmos.klobuchar_delay_m(
                    iono[0], iono[1], lat, lon, el, az, t % 604800.0, iono[2]
                )
                if iono
                else 0.0
            ),
        )
        if e["sys"] in TLE_SYS:
            out[key]["range_acc_mps2"] = range_acc
        # How well the record knows the clock: a GuoWang TLE record's library theta to
        # microseconds, the sender's own broadcast bias to tens of nanoseconds, a pointing
        # record (POINTING_MARK) not at all.
        if e["sys"] in TLE_SYS or "clk_sigma_s" in e:
            out[key]["clk_sigma_s"] = float(e.get("clk_sigma_s", 0.0))
        if unhealthy:
            out[key]["unhealthy"] = True
    return out
