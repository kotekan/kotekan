"""thfit.py's per-arrival geometry as a function, for the live pipeline (live_theta.py).

geom(name, t_unix_arrival) -> dict(rho, tropo, el, rd, ur, un): range (m, light time and Earth
rotation solved), troposphere 2.4 m / sin(el), elevation (deg), rd: the rate an along-track time
shift moves the range (m/s), u.v_inertial, since the table reader applies dt as an inertial shift
(gnss_ephemeris._gw_state), and u.rhat and u.nhat (rhat radial, nhat the orbit normal r x v_inertial). The site lives in passes.py and
is never returned or printed.
"""
import datetime as dt
import os
import numpy as np
import passes as P
from sgp4.api import jday

C, W = 299792458.0, 7.2921151467e-5
_TLE = None
# The fits' elements: GNSS_CS_ELEMENTS when set (the daily refresh), else the 12-05 set beside this file.
TLE_PATH = os.environ.get("GNSS_CS_ELEMENTS") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "cs05.tle")


def _sat(name):
    global _TLE
    if _TLE is None:
        _TLE = dict(P.load(TLE_PATH))
    return _TLE[name]


def state(sat, unix):
    t = dt.datetime.fromtimestamp(unix, dt.timezone.utc)
    jd, fr = jday(t.year, t.month, t.day, t.hour, t.minute, t.second + t.microsecond * 1e-6)
    e, r, v = sat.sgp4(jd, fr)
    r = np.array(r) * 1e3; v = np.array(v) * 1e3
    re, ve = P.teme_to_ecef(r, v, t)
    vin = ve + np.cross([0, 0, W], re)
    return re, ve, vin


def R3(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


def geom(name, t_rx):
    sat = _sat(name)
    tau = 0.004
    for _ in range(3):
        re, ve, vin = state(sat, t_rx - tau)
        Rm = R3(W * tau); rs = Rm @ re; vs = Rm @ ve; vi = Rm @ vin
        d = rs - P.RX; rho = np.linalg.norm(d); tau = rho / C
    u = d / rho
    el = np.degrees(np.arcsin(np.dot(u, P.UP)))
    tropo = 2.4 / max(np.sin(np.radians(el)), 0.05)
    rhat = rs / np.linalg.norm(rs); nhat = np.cross(rs, vi); nhat /= np.linalg.norm(nhat)
    return dict(rho=rho, tropo=tropo, el=el, rd=float(np.dot(u, vi)), ur=float(np.dot(u, rhat)),
                un=float(np.dot(u, nhat)))
