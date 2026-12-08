"""Passes of the CentiSpace-1 G05 train over the antenna (site from rxsite.rx_ecef; never printed)."""
import sys, math, datetime as dt
import numpy as np
import rxsite as A
from sgp4.api import Satrec, jday

C = 299792458.0
F = 1176.45e6
_, RX, UP = A.rx_ecef()
RX = np.asarray(RX, float); UP = np.asarray(UP, float)

def load(path):
    L = [l.rstrip("\n") for l in open(path) if l.strip()]
    return [(L[i].split()[-1], Satrec.twoline2rv(L[i + 1], L[i + 2])) for i in range(0, len(L), 3)]

def teme_to_ecef(r, v, t):
    jd = t.timestamp() / 86400.0 + 2440587.5
    T = (jd - 2451545.0) / 36525.0
    g = math.radians((280.46061837 + 360.98564736629 * (jd - 2451545.0) + 0.000387933 * T * T) % 360)
    c, s = math.cos(g), math.sin(g)
    R = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    w = np.array([0, 0, 7.292115e-5])
    re = R @ r
    ve = R @ v - np.cross(w, re)
    return re, ve

def look(sat, t):
    jd, fr = jday(t.year, t.month, t.day, t.hour, t.minute, t.second + t.microsecond * 1e-6)
    e, r, v = sat.sgp4(jd, fr)
    if e:
        return None
    re, ve = teme_to_ecef(np.array(r) * 1e3, np.array(v) * 1e3, t)
    d = re - RX
    rng = np.linalg.norm(d)
    el = math.degrees(math.asin(np.dot(d, UP) / rng))
    rr = np.dot(d, ve) / rng
    return el, rng, rr, -rr / C * F

def passes(sat, t0, t1, step=10, min_el=20):
    out, cur = [], None
    t = t0
    while t <= t1:
        lk = look(sat, t)
        if lk and lk[0] >= min_el:
            if cur is None:
                cur = [t, t, lk[0], t, lk[3]]
            cur[1] = t
            if lk[0] > cur[2]:
                cur[2], cur[3], cur[4] = lk[0], t, lk[3]
        elif cur is not None:
            out.append(cur); cur = None
        t += dt.timedelta(seconds=step)
    if cur: out.append(cur)
    return out

if __name__ == "__main__":
    t0 = dt.datetime.fromisoformat(sys.argv[1]).replace(tzinfo=dt.timezone.utc)
    t1 = dt.datetime.fromisoformat(sys.argv[2]).replace(tzinfo=dt.timezone.utc)
    min_el = float(sys.argv[3]) if len(sys.argv) > 3 else 20
    who = sys.argv[4].split(",") if len(sys.argv) > 4 else None
    rows = []
    for name, sat in load("cs05.tle"):
        if who and name not in who: continue
        for a, b, mx, tm, dop in passes(sat, t0, t1, min_el=min_el):
            rows.append((a, b, name, mx, tm, dop))
    for a, b, name, mx, tm, dop in sorted(rows):
        print("%s  %s-%s  %s  max el %4.1f at %s  (Doppler there %+.0f Hz)" % (
            a.strftime("%m-%d"), a.strftime("%H:%M:%S"), b.strftime("%H:%M:%S"), name, mx, tm.strftime("%H:%M:%S"), dop))
