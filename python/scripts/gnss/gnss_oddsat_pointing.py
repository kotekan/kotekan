#!/usr/bin/env python3
"""Pointing records for satellites no broadcast product carries, from their TLEs, for the broker.

Some satellites transmit in our bands but are in no broadcast-ephemeris product: a GLONASS spare
(COSMOS 2433, which CHORD reads near the L2 channel k = 8), the BeiDou-3S experimental M2-S. To
search for them, track them and read their own navigation messages, the broker needs a
prediction of where they are. This writes one, a RINEX 3.04 navigation file the broker reads
after the BRDC sources (--extra-nav, gnss_brdc_supply.EXTRA_NAV):

* GLONASS (R): the SGP4 state at each epoch in the Earth-fixed frame, with no lunisolar
  acceleration, health 0 and the frequency channel given (the carrier is k x 437.5 kHz).
* BeiDou (C): the osculating Kepler elements at each epoch, J2's node rate as OMEGA DOT, no
  harmonic corrections.

Each satellite gets an epoch every --step-s over [hour - 1 h, hour + 7 h). The orbit is the
TLE's, good to kilometres, and the clock is unknown (zero). The header carries
gnss_ephemeris.POINTING_MARK, so the records read back with an unknown clock (clk_sigma_s): the
broker seeds them from its search, never from the model, and keeps them out of its clock solves.
These records are pointing only. They are never broadcast data and are not to be served as such.

A GLONASS satellite with decoded records of its own (--history: the RINEX files those are
written to, as the broker's --extra-nav reads them) instead gets records predicted from its
newest one, while that is at most PREDICT_MAX_AGE_S old: the state carried by a long-arc model
(predict_states) and the broadcast clock -tau_n + gamma_n (t - tb). Only the epochs more than
15 min after that record are written; the decoded records cover the rest. The header names
each such satellite after gnss_ephemeris.PREDICTED_MARK, so its records read back with
clk_sigma_s = PREDICTED_CLK_SIGMA_S: within half an L2OF chip, so the broker seeds the
satellite from the model when it rises, and marked unhealthy, so it enters no clock solve or
other shared estimate.

A BeiDou satellite the clock relay names (--clock: gx10_clock.json, written by the gx10 from the
satellite's own D1 time against its GPST and the TLE range) gets that clock in its records, while
the relay vouches for it (valid_until_bdt), and a header comment after
gnss_ephemeris.RELAYED_CLOCK_MARK gives the records the relay's sigma (tens of microseconds). That
places the satellite's whole code period (the millisecond of SV time that picks a B3I NH20 or B2a
pilot-secondary segment), never a chip: the broker still seeds the phase within the period from
another chain's track.

A satellite with its own decoded ephemeris (decoded_eph.Reader over --decoded) is left out, so
the broker falls back to the decoded orbit (it prefers any record in the BRDC store). Once the
decoded issues age out, the satellite's pointing records come back for its next pass.

    gnss_oddsat_pointing.py --out pointing.rnx --sats R25:32275:8,R28:32275:7,C58:40748
        [--decoded DIR_OR_FILE,...] [--history RINEX_OR_GLOB,...] [--clock JSON]
        [--every-s 300] [--once]

--sats: SYS PRN : NORAD catalogue number [: GLONASS frequency channel]. Several PRNs may share
one satellite (twin slots for an unknown channel, or candidate codes). The TLEs come from
CelesTrak by catalogue number, cached in ~/.cache/kotekan_gps/oddsat_tle (or $GNSS_ODDSAT_TLE_DIR)
for TLE_MAX_AGE_S and used from the cache when the network fails.
"""

import argparse
import glob
import json
import math
import os
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np
from sgp4.api import Satrec, jday

import gnss_ephemeris as ge

TLE_DIR = os.environ.get("GNSS_ODDSAT_TLE_DIR") or os.path.join(
    os.path.expanduser("~"), ".cache", "kotekan_gps", "oddsat_tle"
)
TLE_URL = "https://celestrak.org/NORAD/elements/gp.php?CATNR=%d&FORMAT=TLE"
TLE_MAX_AGE_S = 12 * 3600.0
J2 = 1.08262668e-3
RE_M = 6378137.0
FDMA_SPACING_HZ = 437500.0
# The long-arc model of predict_states: the ICD's central and J2 terms (PZ-90.11), C22/S22
# (EGM2008, unnormalized) and the Sun and Moon as point masses. Against gx10's decodes of R25
# (2026-11-27/28), 6-22 h ahead: 50-330 m in 3D, at most 95 m on the line of sight from CHORD
# (0.16 L2OF chip), the clock within 55 ns. C22/S22 belong: for GLONASS (17 revolutions in 8
# sidereal days) they force the orbit at 2 (n - w_E), within 6% of its own rate n, and without
# them it errs up to 330 m more. The record's constant lunisolar term errs kilometres at 12 h.
C22, S22 = 1.574601e-6, -0.903869e-6
GM_SUN, GM_MOON = 1.32712440018e20, 4.9028e12
AU_M = 1.495978707e11
W_ERA = 7.2921151467e-5  # the Earth's rotation rate in inertial space
PREDICT_STEP_S = 30.0  # RK4 step: 4 mm from a 10 s step over 22 h
# Predict from a decoded record at most this old; past it the satellite gets the TLE's records.
PREDICT_MAX_AGE_S = 86400.0


def parse_sats(spec):
    """[(sys, prn, norad, k or None)] from "R25:32275:8,C58:40748"."""
    out = []
    for item in spec.split(","):
        f = item.strip().split(":")
        if not f[0]:
            continue
        sysc, prn, norad = f[0][0].upper(), int(f[0][1:]), int(f[1])
        k = int(f[2]) if len(f) > 2 and f[2] != "" else None
        if sysc not in "RC" or (sysc == "R" and k is None):
            raise SystemExit(
                "--sats %s: R needs its frequency channel, only R and C" % item
            )
        out.append((sysc, prn, norad, k))
    return out


def tle(norad, now=None):
    """The (line1, line2) for a catalogue number: the cache while fresh, else CelesTrak, else
    the stale cache."""
    now = time.time() if now is None else now
    path = os.path.join(TLE_DIR, "%d.txt" % norad)
    have = None
    try:
        with open(path) as f:
            lines = [ln.rstrip() for ln in f if ln.strip()]
        have = (lines[-2], lines[-1])
        if now - os.path.getmtime(path) < TLE_MAX_AGE_S:
            return have
    except (OSError, IndexError):
        pass
    try:
        req = urllib.request.Request(
            TLE_URL % norad, headers={"User-Agent": "gnss-tle"}
        )
        text = urllib.request.urlopen(req, timeout=20).read().decode()
        lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
        l1 = next(ln for ln in lines if ln.startswith("1 "))
        l2 = next(ln for ln in lines if ln.startswith("2 "))
        os.makedirs(TLE_DIR, exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            f.write("\n".join(lines) + "\n")
        os.replace(tmp, path)
        return l1, l2
    except Exception as e:  # noqa: BLE001 -- the network fails in many ways
        if have is None:
            raise RuntimeError("no TLE for %d: %s" % (norad, e)) from e
        print(
            "TLE %d: refresh failed (%s); the cached one is used" % (norad, e),
            flush=True,
        )
        return have


def _gmst(t_utc):
    """Greenwich mean sidereal angle (rad) at unix time t_utc (UT1 ~ UTC)."""
    jd = t_utc / 86400.0 + 2440587.5
    d = jd - 2451545.0
    tt = d / 36525.0
    deg = (
        280.46061837 + 360.98564736629 * d + 0.000387933 * tt * tt - tt**3 / 38710000.0
    )
    return math.radians(deg % 360.0)


def ecef_state(sat, t_utc):
    """SGP4 position (m) and Earth-fixed velocity (m/s) at unix time t_utc, TEME rotated by the
    mean sidereal angle (no polar motion: metres against a TLE's kilometres)."""
    dt = datetime.fromtimestamp(t_utc, timezone.utc)
    jd, fr = jday(
        dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second + dt.microsecond * 1e-6
    )
    err, r, v = sat.sgp4(jd, fr)
    if err:
        raise RuntimeError("sgp4 error %d" % err)
    g = _gmst(t_utc)
    c, s = math.cos(g), math.sin(g)
    rot = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    pos = rot @ (np.array(r) * 1e3)
    vel = rot @ (np.array(v) * 1e3)
    w = ge.OMEGA_E[
        "C"
    ]  # the frame rotation; PZ-90 and CGCS2000 differ in the 10th digit
    vel = vel - np.cross([0.0, 0.0, w], pos)
    return pos, vel


def sun_moon(t_utc):
    """Earth-fixed positions (m) of the Sun and the Moon at unix time t_utc: Meeus's
    low-accuracy Sun and Montenbruck & Gill's lunar series, of date, the mean obliquity, rotated
    by the mean sidereal angle (0.01 and 0.06 deg from astropy's ITRS, ample for the tides)."""
    T = ((t_utc + 69.184) / 86400.0 - 10957.5) / 36525.0  # TT centuries from J2000
    rad, sin, cos = math.radians, math.sin, math.cos
    asec = math.pi / 648000.0
    m = rad(357.52911 + 35999.05029 * T)
    c = rad(
        (1.914602 - 0.004817 * T) * sin(m)
        + (0.019993 - 0.000101 * T) * sin(2 * m)
        + 0.000289 * sin(3 * m)
    )
    ecc = 0.016708634 - 0.000042037 * T
    rs = AU_M * 1.000001018 * (1 - ecc * ecc) / (1 + ecc * cos(m + c))
    lam = rad(280.46646 + 36000.76983 * T) + c
    sun = (rs * cos(lam), rs * sin(lam), 0.0)
    L0 = rad(218.31617 + 481267.88088 * T)
    l = rad(134.96292 + 477198.86753 * T)
    lp = rad(357.52543 + 35999.04944 * T)
    F = rad(93.27283 + 483202.01873 * T)
    D = rad(297.85027 + 445267.11135 * T)
    lam = L0 + asec * (
        22640 * sin(l)
        + 769 * sin(2 * l)
        - 4586 * sin(l - 2 * D)
        + 2370 * sin(2 * D)
        - 668 * sin(lp)
        - 412 * sin(2 * F)
        - 212 * sin(2 * l - 2 * D)
        - 206 * sin(l + lp - 2 * D)
        + 192 * sin(l + 2 * D)
        - 165 * sin(lp - 2 * D)
        + 148 * sin(l - lp)
        - 125 * sin(D)
        - 110 * sin(l + lp)
        - 55 * sin(2 * F - 2 * D)
    )
    beta = asec * (
        18520 * sin(F + lam - L0 + asec * (412 * sin(2 * F) + 541 * sin(lp)))
        - 526 * sin(F - 2 * D)
        + 44 * sin(l + F - 2 * D)
        - 31 * sin(-l + F - 2 * D)
        - 25 * sin(-2 * l + F)
        - 23 * sin(lp + F - 2 * D)
        + 21 * sin(-l + F)
        + 11 * sin(-lp + F - 2 * D)
    )
    rm = 1e3 * (
        385000.0
        - 20905 * cos(l)
        - 3699 * cos(2 * D - l)
        - 2956 * cos(2 * D)
        - 570 * cos(2 * l)
        + 246 * cos(2 * l - 2 * D)
        - 205 * cos(lp - 2 * D)
        - 171 * cos(l + 2 * D)
        - 152 * cos(l + lp - 2 * D)
    )
    moon = (rm * cos(lam) * cos(beta), rm * sin(lam) * cos(beta), rm * sin(beta))
    eps = rad(23.43929111 - 0.0130042 * T)
    g = _gmst(t_utc)
    ce, se, cg, sg = cos(eps), sin(eps), cos(g), sin(g)
    out = []
    for x, y, z in (sun, moon):
        y, z = ce * y - se * z, se * y + ce * z  # ecliptic -> equator of date
        out.append((cg * x + sg * y, -sg * x + cg * y, z))
    return out[0], out[1]


def _icd_gravity(r):
    """The GLONASS ICD's central and J2 acceleration (m/s^2) at Earth-fixed r."""
    x, y, z = r
    r2 = x * x + y * y + z * z
    rn = math.sqrt(r2)
    mu, ae = ge.MU["R"], ge.A_E_PZ90
    g = -mu / (r2 * rn)
    j = -1.5 * ge.J2_PZ90 * mu * ae * ae / (r2 * r2 * rn)
    z5 = 5.0 * z * z / r2
    return (
        g * x + j * x * (1 - z5),
        g * y + j * y * (1 - z5),
        g * z + j * z * (3 - z5),
    )


def _perturbation(r, t_utc):
    """The acceleration (m/s^2, Earth-fixed axes) beyond _icd_gravity at Earth-fixed r: C22/S22
    and the Sun's and Moon's tides. As a record's lunisolar term it makes the ICD integrator
    follow predict_states."""
    x, y, z = r
    r2 = x * x + y * y + z * z
    k = 3.0 * ge.MU["R"] * ge.A_E_PZ90 ** 2 / (r2 * r2 * math.sqrt(r2))
    q = C22 * (x * x - y * y) + 2.0 * S22 * x * y
    a = [
        k * (2.0 * (C22 * x + S22 * y) - 5.0 * q * x / r2),
        k * (2.0 * (S22 * x - C22 * y) - 5.0 * q * y / r2),
        k * (-5.0 * q * z / r2),
    ]
    for gm, s in zip((GM_SUN, GM_MOON), sun_moon(t_utc)):
        d = [s[i] - r[i] for i in range(3)]
        d3 = math.sqrt(sum(v * v for v in d)) ** 3
        s3 = math.sqrt(sum(v * v for v in s)) ** 3
        for i in range(3):
            a[i] += gm * (d[i] / d3 - s[i] / s3)
    return a


def _inertial_deriv(t, s, t0):
    """d/dt of the inertial state s at GPST t, the frame coinciding with the Earth-fixed one at
    GPST t0."""
    c, sn = math.cos(W_ERA * (t - t0)), math.sin(W_ERA * (t - t0))
    re = (c * s[0] + sn * s[1], -sn * s[0] + c * s[1], s[2])
    g = _icd_gravity(re)
    p = _perturbation(re, t - ge.gpst_of_utc(0.0))
    ax, ay, az = g[0] + p[0], g[1] + p[1], g[2] + p[2]
    return (s[3], s[4], s[5], c * ax - sn * ay, sn * ax + c * ay, az)


def predict_states(rec, times_gpst, step_s=PREDICT_STEP_S):
    """{t: (pos, vel)}, Earth-fixed (m, m/s), at each GPST t at or after the GLONASS record's
    epoch: its state integrated by RK4 in the inertial frame that coincides with the Earth-fixed
    one at the epoch, under _icd_gravity + _perturbation."""
    t0 = t = rec["toe_gpst"]
    x, y, z = rec["pos"]
    vx, vy, vz = rec["vel"]
    s = (x, y, z, vx - W_ERA * y, vy + W_ERA * x, vz)
    out = {}
    for tt in sorted(times_gpst):
        if tt < t0:
            raise ValueError("predict_states: %.0f is before the epoch" % tt)
        while tt - t > 1e-6:
            h = min(step_s, tt - t)
            k1 = _inertial_deriv(t, s, t0)
            k2 = _inertial_deriv(
                t + h / 2, [s[i] + h / 2 * k1[i] for i in range(6)], t0
            )
            k3 = _inertial_deriv(
                t + h / 2, [s[i] + h / 2 * k2[i] for i in range(6)], t0
            )
            k4 = _inertial_deriv(t + h, [s[i] + h * k3[i] for i in range(6)], t0)
            s = [
                s[i] + h / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) for i in range(6)
            ]
            t += h
        c, sn = math.cos(W_ERA * (tt - t0)), math.sin(W_ERA * (tt - t0))
        pe = (c * s[0] + sn * s[1], -sn * s[0] + c * s[1], s[2])
        ve = (
            c * s[3] + sn * s[4] + W_ERA * pe[1],
            -sn * s[3] + c * s[4] - W_ERA * pe[0],
            s[5],
        )
        out[tt] = (pe, ve)
    return out


def kepler(pos, vel, mu, om_e):
    """Osculating elements of an Earth-fixed state, in the inertial frame aligned with the
    Earth-fixed one at that instant: (a, e, i, node longitude, argument of perigee, mean
    anomaly), the node longitude being Earth-fixed."""
    r = np.asarray(pos, float)
    v = np.asarray(vel, float) + np.cross([0.0, 0.0, om_e], r)
    rn, v2 = np.linalg.norm(r), v @ v
    h = np.cross(r, v)
    a = 1.0 / (2.0 / rn - v2 / mu)
    ev = ((v2 - mu / rn) * r - (r @ v) * v) / mu
    ecc = np.linalg.norm(ev)
    inc = math.acos(h[2] / np.linalg.norm(h))
    node = np.cross([0.0, 0.0, 1.0], h)
    raan = math.atan2(node[1], node[0])
    nn = np.linalg.norm(node)
    argp = math.acos(np.clip(node @ ev / (nn * ecc), -1.0, 1.0))
    if ev[2] < 0:
        argp = 2 * math.pi - argp
    nu = math.acos(np.clip(ev @ r / (ecc * rn), -1.0, 1.0))
    if r @ v < 0:
        nu = 2 * math.pi - nu
    ea = 2.0 * math.atan2(
        math.sqrt(1 - ecc) * math.sin(nu / 2), math.sqrt(1 + ecc) * math.cos(nu / 2)
    )
    m0 = ea - ecc * math.sin(ea)
    return a, ecc, inc, raan, argp, m0


def _num(x):
    return "%19.12E" % x


def _orbit_line(vals):
    return "    " + "".join(_num(v) for v in vals) + "\n"


def _glonass_text(prn, k, tb_utc, pos, vel, acc, af0, af1, health):
    """The RINEX R record (4 lines) at tb (UTC, unix seconds) of an Earth-fixed state (m)."""
    dt = datetime.fromtimestamp(tb_utc, timezone.utc)
    utc_sow = (dt - ge.GPS_EPOCH).total_seconds() % 604800.0
    head = "R%02d %04d %02d %02d %02d %02d %02d" % (
        prn,
        dt.year,
        dt.month,
        dt.day,
        dt.hour,
        dt.minute,
        dt.second,
    )
    lines = [head + _num(af0) + _num(af1) + _num(utc_sow) + "\n"]
    for ax, extra in ((0, health), (1, float(k)), (2, 0.0)):
        lines.append(_orbit_line([pos[ax] / 1e3, vel[ax] / 1e3, acc[ax] / 1e3, extra]))
    return "".join(lines)


def glonass_record(prn, k, sat, tb_utc):
    """The RINEX R record (4 lines) at tb (UTC, unix seconds), from the TLE."""
    pos, vel = ecef_state(sat, tb_utc)
    return _glonass_text(prn, k, tb_utc, pos, vel, (0.0, 0.0, 0.0), 0.0, 0.0, 0.0)


def predicted_records(prn, k, rec, now, step_s):
    """The RINEX R records predicted from the decoded record `rec` (gnss_ephemeris dict), at the
    epochs(now, step_s) more than 15 min and at most PREDICT_MAX_AGE_S after its epoch: the
    state from predict_states with _perturbation as the lunisolar term, the record's clock
    carried on and its health."""
    utc0 = ge.gpst_of_utc(0.0)
    t0 = rec["toe_gpst"]
    want = [
        t + utc0
        for t in epochs(now, step_s)
        if ge.GLONASS_INTENDED_S < t + utc0 - t0 <= PREDICT_MAX_AGE_S
    ]
    out = []
    for t, (pos, vel) in sorted(predict_states(rec, want).items()):
        out.append(
            _glonass_text(
                prn,
                k,
                t - utc0,
                pos,
                vel,
                _perturbation(pos, t - utc0),
                rec["af0"] + rec["af1"] * (t - t0),
                rec["af1"],
                rec["health"],
            )
        )
    return out


def beidou_record(prn, sat, toe_utc, clock=None):
    """The RINEX C record (8 lines) with its toe at toe_utc (unix seconds; BDT = UTC + leap -
    14 s, so the toe sits on BDT's own second count). `clock` (relayed_clocks) gives its clock
    polynomial, carried to the toe; without it the clock is zero."""
    t_gpst = ge.gpst_of_utc(toe_utc)
    pos, vel = ecef_state(sat, toe_utc)
    mu, om_e = ge.MU["C"], ge.OMEGA_E["C"]
    a, ecc, inc, raan, argp, m0 = kepler(pos, vel, mu, om_e)
    bdt = t_gpst + ge.BDT_GPST  # BDT as seconds since the GPS epoch
    week = int(bdt // 604800.0) - 1356
    sow = bdt - (week + 1356) * 604800.0
    n0 = math.sqrt(mu / a ** 3)
    omegadot = -1.5 * n0 * J2 * (RE_M / a) ** 2 * math.cos(inc) / (1 - ecc * ecc) ** 2
    omega0 = (
        raan + om_e * sow
    )  # the broadcast node: OMEGA_k = OMEGA0 + (OMEGADOT - om_e) tk - om_e toe
    omega0 = (omega0 + math.pi) % (2 * math.pi) - math.pi
    epoch = ge.GPS_EPOCH + timedelta(seconds=bdt)
    head = "C%02d %04d %02d %02d %02d %02d %02d" % (
        prn,
        epoch.year,
        epoch.month,
        epoch.day,
        epoch.hour,
        epoch.minute,
        epoch.second,
    )
    af0 = af1 = 0.0
    if clock:
        af1 = clock["af1"]
        af0 = clock["af0"] + af1 * (bdt - clock["toc_bdt"])
    lines = [head + _num(af0) + _num(af1) + _num(0.0) + "\n"]
    lines.append(_orbit_line([0.0, 0.0, 0.0, m0]))  # AODE, Crs, dn, M0
    lines.append(_orbit_line([0.0, ecc, 0.0, math.sqrt(a)]))  # Cuc, e, Cus, sqrtA
    lines.append(_orbit_line([sow, 0.0, omega0, 0.0]))  # toe, Cic, OMEGA0, Cis
    lines.append(_orbit_line([inc, 0.0, argp, omegadot]))  # i0, Crc, omega, OMEGA DOT
    lines.append(
        _orbit_line([0.0, 0.0, float(week), 0.0])
    )  # IDOT, spare, BDT week, spare
    lines.append(_orbit_line([0.0, 0.0, 0.0, 0.0]))  # accuracy, SatH1, TGD1, TGD2
    lines.append(_orbit_line([sow, 0.0, 0.0, 0.0]))  # transmission time, AODC
    return "".join(lines)


def header(stamp, predicted=(), clocks=None):
    """The RINEX header, its comments carrying POINTING_MARK, naming each predicted satellite
    after PREDICTED_MARK and each satellite with a relayed clock, with its sigma, after
    RELAYED_CLOCK_MARK."""
    return (
        "%-60sRINEX VERSION / TYPE\n"
        % "     3.04           N: GNSS NAV DATA    M: MIXED"
        + "%-20s%-20s%-20sPGM / RUN BY / DATE\n" % ("gnss_oddsat_pointing", "", stamp)
        + "%-60sCOMMENT\n" % ("TLE-DERIVED POINTING RECORDS, " + ge.POINTING_MARK)
        + "".join(
            "%-60sCOMMENT\n" % ("%s: %s%02d" % (ge.PREDICTED_MARK, s, p))
            for s, p in predicted
        )
        + "".join(
            "%-60sCOMMENT\n"
            % ("%s: %s%02d %.3E" % (ge.RELAYED_CLOCK_MARK, s, p, c["sigma"]))
            for (s, p), c in sorted((clocks or {}).items())
        )
        + "%-60sEND OF HEADER\n" % ""
    )


def epochs(now, step_s):
    """[hour - 1 h, hour + 7 h) in steps of step_s, the hour being now's."""
    h0 = math.floor(now / 3600.0) * 3600.0
    return [h0 - 3600.0 + i * step_s for i in range(int(8 * 3600 / step_s))]


def decoded_sats(paths, now):
    """{(sys, prn)} with a decoded ephemeris current at now."""
    if not paths:
        return set()
    import decoded_eph

    try:
        g = ge.gpst_of_utc(now)
        return {(e[0], e[1]) for e in decoded_eph.Reader(paths).entries(g)}
    except (
        Exception
    ) as e:  # noqa: BLE001 -- a bad cache file must not stop the pointing
        print("decoded ephemerides unreadable (%s)" % e, flush=True)
        return set()


def history_sources(patterns, sats, now):
    """{(sys, prn): its newest decoded record} for the GLONASS satellites of `sats` in the RINEX
    files the paths or glob patterns name, where that record is at most PREDICT_MAX_AGE_S old.
    Records read back with a clock sigma (pointing or predicted ones) are not decoded."""
    files = [f for pat in patterns for f in sorted(glob.glob(pat))]
    if not files:
        return {}
    try:
        eph = ge.parse_rinex_nav(files)
    except Exception as e:  # noqa: BLE001 -- a bad file must not stop the pointing
        print("decoded history unreadable (%s)" % e, flush=True)
        return {}
    g = ge.gpst_of_utc(now)
    out = {}
    for sysc, prn, _, _ in sats:
        if sysc != "R":
            continue
        recs = [
            e
            for e in eph.get((sysc, prn), [])
            if "clk_sigma_s" not in e and e["toe_gpst"] <= g + ge.GLONASS_INTENDED_S
        ]
        if recs and g - recs[-1]["toe_gpst"] <= PREDICT_MAX_AGE_S:
            out[(sysc, prn)] = recs[-1]
    return out


def _bdt_seconds(iso):
    """A BDT calendar time ("2026-11-29T07:34:00") as seconds since the GPS epoch on BDT's own
    count, as beidou_record's."""
    t = datetime.fromisoformat(iso).replace(tzinfo=timezone.utc)
    return (t - ge.GPS_EPOCH).total_seconds()


def relayed_clocks(path, sats, now):
    """{(sys, prn): {toc_bdt, af0, af1, sigma}} for the BeiDou satellites of `sats` that the
    relay file (gx10_clock.json) holds and still vouches for at now: its "sats" object keyed
    "C58", each with toc_bdt, af0_s (SV time minus BDT at toc, the RINEX sign), af1, sigma_s
    (1-sigma of af0) and valid_until_bdt (BDT calendar times), and optionally af1_sigma. The
    sigma returned is the clock's at the file's last epoch: sigma_s and af1_sigma's growth from
    toc in quadrature."""
    if not path:
        return {}
    try:
        with open(path) as f:
            rel = json.load(f)["sats"]
    except Exception as e:  # noqa: BLE001 -- a bad relay must not stop the pointing
        print("relayed clocks unreadable (%s)" % e, flush=True)
        return {}
    bdt_now = ge.gpst_of_utc(now) + ge.BDT_GPST
    out = {}
    for sysc, prn, _, _ in sats:
        c = rel.get("%s%02d" % (sysc, prn))
        if sysc != "C" or not c:
            continue
        try:
            ent = dict(
                toc_bdt=_bdt_seconds(c["toc_bdt"]),
                af0=float(c["af0_s"]),
                af1=float(c["af1"]),
                sigma=float(c["sigma_s"]),
            )
            until = _bdt_seconds(c["valid_until_bdt"])
            af1_sigma = float(c.get("af1_sigma", 0.0))
        except (KeyError, TypeError, ValueError) as e:
            print(
                "relayed clock of %s%02d unreadable (%s)" % (sysc, prn, e), flush=True
            )
            continue
        t_last = math.floor(bdt_now / 3600.0) * 3600.0 + 7 * 3600.0
        ent["sigma"] = math.hypot(ent["sigma"], af1_sigma * (t_last - ent["toc_bdt"]))
        if bdt_now <= until and ent["sigma"] > 0.0:
            out[(sysc, prn)] = ent
    return out


def build(sats, now, step_s, skip=(), sources=None, clocks=None):
    """The file's text, and the (sys, prn) it holds. A satellite in `sources`
    (history_sources) gets the records predicted from its decoded record, the rest the TLE's,
    with the relayed clock of `clocks` (relayed_clocks) where it has one."""
    sources = sources or {}
    clocks = clocks or {}
    stamp = datetime.fromtimestamp(now, timezone.utc).strftime("%Y%m%d %H%M%S UTC")
    out, held, predicted, clocked = [], [], [], {}
    for sysc, prn, norad, k in sats:
        if (sysc, prn) in skip:
            continue
        held.append((sysc, prn))
        if (sysc, prn) in sources:
            out += predicted_records(prn, k, sources[(sysc, prn)], now, step_s)
            predicted.append((sysc, prn))
            continue
        l1, l2 = tle(norad, now)
        sat = Satrec.twoline2rv(l1, l2)
        clock = clocks.get((sysc, prn))
        if clock:
            clocked[(sysc, prn)] = clock
        for t in epochs(now, step_s):
            out.append(
                glonass_record(prn, k, sat, t)
                if sysc == "R"
                else beidou_record(prn, sat, t, clock)
            )
    return header(stamp, predicted, clocked) + "".join(out), held


def write(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--sats", required=True)
    ap.add_argument(
        "--decoded",
        default="",
        help="decoded-ephemeris files or cache directories, comma-separated",
    )
    ap.add_argument(
        "--history",
        default="",
        help="RINEX nav files or glob patterns, comma-separated, holding decoded GLONASS "
        "records to predict from (history_sources)",
    )
    ap.add_argument(
        "--clock",
        default="",
        help="the clock relay (gx10_clock.json) whose BeiDou clocks the records carry "
        "(relayed_clocks)",
    )
    ap.add_argument("--step-s", type=float, default=600.0)
    ap.add_argument("--every-s", type=float, default=300.0)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args(argv)
    sats = parse_sats(a.sats)
    decoded = [p for p in a.decoded.split(",") if p]
    history = [p for p in a.history.split(",") if p]
    last = None
    while True:
        now = time.time()
        skip = decoded_sats(decoded, now) & {(s, p) for s, p, _, _ in sats}
        sources = history_sources(history, sats, now)
        clocks = relayed_clocks(a.clock, sats, now)
        key = (
            math.floor(now / 3600.0),
            tuple(sorted(skip)),
            tuple(sorted((k, e["toe_gpst"]) for k, e in sources.items())),
            tuple(sorted((k, c["toc_bdt"], c["af0"]) for k, c in clocks.items())),
        )
        if key != last:
            try:
                text, held = build(sats, now, a.step_s, skip, sources, clocks)
                write(a.out, text)
                last = key
                print(
                    "wrote %s: %s%s"
                    % (
                        a.out,
                        " ".join("%s%02d" % h for h in held) or "nothing",
                        (
                            "; decoded, left out: "
                            + " ".join("%s%02d" % s for s in sorted(skip))
                            if skip
                            else ""
                        ),
                    ),
                    flush=True,
                )
                for (sysc, prn), e in sorted(sources.items()):
                    tb = datetime.fromtimestamp(
                        e["toe_gpst"] - ge.gpst_of_utc(0.0), timezone.utc
                    )
                    print(
                        "%s%02d predicted from its decoded record of tb %s"
                        % (sysc, prn, tb.strftime("%Y-%m-%d %H:%M"))
                    )
                for (sysc, prn), c in sorted(clocks.items()):
                    print(
                        "%s%02d clock relayed: af0 %+.6e s, af1 %+.3e, sigma %.1e s"
                        % (sysc, prn, c["af0"], c["af1"], c["sigma"])
                    )
            except Exception as e:  # noqa: BLE001 -- keep the last file and retry
                print("pointing not written: %s" % e, flush=True)
        if a.once:
            return 0
        time.sleep(a.every_s)


if __name__ == "__main__":
    sys.exit(main())
