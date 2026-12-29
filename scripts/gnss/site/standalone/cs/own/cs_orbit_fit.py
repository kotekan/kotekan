"""CentiSpace orbits from the receivers' own carrier: a pass's Doppler against SGP4 elements, and
elements fitted to the passes since a satellite's orbit change.

A receiver measures a carrier Doppler modulo its record rate (FOLD_CHORD), so nothing here uses a
measured value as it stands: a set of elements is judged by how well every row of a pass agrees with
it modulo the fold, with one frequency offset per pass (the satellite's oscillator)."""
import numpy as np
from sgp4 import omm
from sgp4.api import WGS72, Satrec

C, WE, FC = 299792458.0, 7.2921151467e-5, 1176.45e6
JD_UNIX = 2440587.5
MIN = 1440.0
TWO = 2 * np.pi
# What a catalogue set is good to (1 sigma) in e cos w, e sin w, inclination and node (rad).
SET_E, SET_ANGLE = 2e-5, np.radians(0.002)
STEP = np.array([1e-5, 1e-6, 1e-6, 1e-5, 1e-5, 1e-5])
OFF_SIG_HZ = 6.0  # a satellite's frequency offset, 1 sigma
ROW_SIG_HZ = 0.6


def from_omm(row):
    s = Satrec()
    omm.initialize(s, row)
    return s


def epoch_unix(s):
    return (s.jdsatepoch - JD_UNIX + s.jdsatepochF) * 86400.0


def at(s, t):
    """[n (rev/day), e cos w, e sin w, i, node, M + w (rad)] of a set at unix time t."""
    dt = (t - epoch_unix(s)) / 60.0
    w = s.argpo + s.argpdot * dt
    return np.array([s.no_kozai * MIN / TWO, s.ecco * np.cos(w), s.ecco * np.sin(w), s.inclo, s.nodeo + s.nodedot * dt, s.mo + s.mdot * dt + w])


def build(s, x, t):
    """The elements x at unix time t as a Satrec, with the number and drag term of s."""
    e, w = float(np.hypot(x[1], x[2])), float(np.arctan2(x[2], x[1]))
    n = Satrec()
    n.sgp4init(WGS72, "i", s.satnum, t / 86400.0 + JD_UNIX - 2433281.5, s.bstar, 0.0, 0.0, e, w % TWO, float(x[3]), float(x[5] - w) % TWO, float(x[0]) * TWO / MIN, float(x[4]) % TWO)
    return n


def shift_s(new, old, t):
    """How far new is ahead of old along the orbit at unix time t, s."""
    a, b = at(new, t), at(old, t)
    return float(((a[5] - b[5] + np.pi) % TWO - np.pi) / (b[0] * TWO / 86400.0))


class Site:
    """The receiving site, Earth fixed (m). Never printed."""

    def __init__(self, rx, up):
        self.rx, self.up = np.asarray(rx, float), np.asarray(up, float)

    def _look(self, s, t):
        tau = np.full(len(t), 0.004)
        for _ in range(3):
            u = t - tau
            jd, fr = np.floor(u / 86400.0) + JD_UNIX, (u % 86400.0) / 86400.0
            r = s.sgp4_array(jd, fr)[1] * 1e3
            c = (jd - 2451545.0 + fr) / 36525.0
            g = 67310.54841 + (876600.0 * 3600 + 8640184.812866) * c + 0.093104 * c * c - 6.2e-6 * c**3
            # the turn of the Earth to the time of reception
            g = np.radians((g % 86400.0) / 240.0) + WE * tau
            cg, sg = np.cos(g), np.sin(g)
            v = np.stack([cg * r[:, 0] + sg * r[:, 1], -sg * r[:, 0] + cg * r[:, 1], r[:, 2]], 1) - self.rx
            rho = np.sqrt((v * v).sum(1))
            tau = rho / C
        return rho, v

    def doppler(self, s, t):
        return -(self._look(s, t + 0.5)[0] - self._look(s, t - 0.5)[0]) * FC / C

    def elevation(self, s, t):
        rho, v = self._look(s, np.atleast_1d(np.asarray(t, float)))
        return np.degrees(np.arcsin(v @ self.up / rho))


def wrap(v, f):
    return (v + f / 2) % f - f / 2


class Pass:
    """One pass of one satellite: unix times, Doppler (Hz) known modulo fold."""

    def __init__(self, t, d, fold, src=""):
        self.t, self.d, self.fold, self.src = t, d, fold, src

    def thin(self, n):
        k = np.unique(np.linspace(0, len(self.t) - 1, min(len(self.t), n)).astype(int))
        return Pass(self.t[k], self.d[k], self.fold, self.src)

    @property
    def mid(self):
        return float(self.t.mean())


def shift_curve(site, s, p, along, coarse=0.5):
    """How well a pass agrees with the set moved along its orbit by each of along (s): 0 to 1."""
    x, w = at(s, p.mid), at(s, p.mid)[0] * TWO / 86400.0
    g = np.arange(along[0], along[-1] + coarse, coarse)
    M = np.array([site.doppler(build(s, x + np.array([0, 0, 0, 0, 0, w * a]), p.mid), p.t) for a in g])
    M = np.stack([np.interp(along, g, M[:, j]) for j in range(len(p.t))], 1)
    return np.abs(np.exp(2j * np.pi * (p.d[None, :] - M) / p.fold).mean(1))


ALONG = np.arange(-30.0, 30.01, 0.05)


DN_STEP, DN_NODE = 5e-5, 1e-3  # rev/day
DN_NEAR, DN_WIDE = 2.5e-3, 2.5e-2  # CentiSpace-2's burns of 2026-12 reached 2e-2


def search(site, s, P, tref, dn_max=DN_NEAR, along=ALONG, nmax=40):
    """The shift at tref (s) and change of mean motion (rev/day) at which the passes agree best, that
    agreement, and the best one of a clearly different orbit. The shape of a pass is taken from the
    set with its mean motion changed to the nearest node, and moved in time from there."""
    x0 = at(s, tref)
    n0 = x0[0]
    m = int(round(DN_NODE / DN_STEP))
    nodes = np.arange(-round(dn_max / DN_NODE), round(dn_max / DN_NODE) + 1) * DN_NODE
    off = (np.arange(m) - m // 2) * DN_STEP
    span = max(abs(p.mid - tref) for p in P) * DN_NODE / n0
    g = np.arange(along[0] - span - 0.1, along[-1] + span + 0.1, 0.05)
    S = np.zeros((len(nodes), m, len(along)))
    j = np.arange(len(along))[None, :]
    W = sum(np.sqrt(len(p.t)) for p in P)
    for i, e in enumerate(nodes):
        sn = build(s, x0 + np.array([e, 0, 0, 0, 0, 0]), tref)
        for p in P:
            y = shift_curve(site, sn, p.thin(nmax), g)
            first = np.round((along[0] + off / n0 * (p.mid - tref) - g[0]) / 0.05).astype(int)
            S[i] += np.sqrt(len(p.t)) / W * y[first[:, None] + j]
    S = S.reshape(-1, len(along))
    dn = (nodes[:, None] + off[None, :]).ravel()
    # all else equal the smaller change
    B = S - 0.002 * np.abs(along)[None, :] - 2.0 * np.abs(dn)[:, None]
    i, k = np.unravel_index(int(np.argmax(B)), B.shape)
    # another orbit: one that is over 1.5 s from this one on any of the passes
    A = along[None, :] - along[k]
    D = np.max([np.abs(A + (dn - dn[i])[:, None] / n0 * (p.mid - tref)) for p in P], axis=0)
    return float(along[k]), float(dn[i]), float(S[i, k]), float(S[D > 1.5].max())


def prior_sigma(n0, dn):
    """How far an orbit change of dn (rev/day) moves each mean element, 1 sigma. A burn along the
    orbit that changes its size by da/a changes the eccentricity by at most that."""
    e = SET_E + 2.0 / 3.0 * abs(dn) / n0
    return np.array([2e-4 + abs(dn), e, e, SET_ANGLE, SET_ANGLE, 0.05])


def refine(site, s, P, tref, x, prior, it=30):
    """Least squares on the folded residuals from x, one frequency offset a pass, the elements held by
    prior: the mean motion and the place along the orbit to those of x, the others to those of s. Rows are clipped by a Tukey weight closing from 9 to 1.5 Hz.
    Returns x, its covariance, the offsets, the share of rows used per pass and their rms (Hz)."""
    xp = at(s, tref)
    xp[0], xp[5] = x[0], x[5]
    t, d, F = (np.concatenate(v) for v in zip(*[(p.t, p.d, np.full(len(p.t), p.fold)) for p in P]))
    ip = np.concatenate([np.full(len(p.t), i) for i, p in enumerate(P)])
    K = len(P)
    # a pass with many rows must not outweigh the others: count each as at most 60
    q = np.array([np.sqrt(min(1.0, 60.0 / len(p.t))) for p in P])[ip]

    def fn(y):
        return site.doppler(build(s, y, tref), t)

    x, c, b0 = x.copy(), 9.0, fn(x)
    off = np.array([np.angle(np.mean(np.exp(2j * np.pi * (d - b0)[ip == k] / F[ip == k]))) * P[k].fold / TWO for k in range(K)])
    for i in range(it):
        r = wrap(d - fn(x) - off[ip], F)
        w = np.where(np.abs(r) < c, (1 - (r / c) ** 2) ** 2, 0.0)
        J = np.stack([(fn(x + STEP * (np.arange(6) == k)) - fn(x - STEP * (np.arange(6) == k))) / (2 * STEP[k]) for k in range(6)] + [(ip == k).astype(float) for k in range(K)], 1)
        sw = np.sqrt(w) * q / ROW_SIG_HZ
        A = np.vstack([J * sw[:, None], np.diag(np.concatenate([1 / prior, np.full(K, 1 / OFF_SIG_HZ)]))])
        b = np.concatenate([r * sw, (xp - x) / prior, -off / OFF_SIG_HZ])
        n = np.linalg.norm(A, axis=0)
        dx = np.linalg.lstsq(A / n, b, rcond=None)[0] / n
        x, off, c = x + dx[:6], off + dx[6:], max(c * 0.8, 1.5)
        if i > 10 and np.all(np.abs(dx[:6]) < STEP * 0.01):
            break
    r = wrap(d - fn(x) - off[ip], F)
    ok = np.abs(r) < c
    cov = np.linalg.inv((A / n).T @ (A / n)) / np.outer(n, n)
    return dict(x=x, cov=cov[:6, :6], off=off, used=np.array([ok[ip == k].mean() for k in range(K)]), rms=float(np.std(r[ok])) if ok.any() else np.inf)


# A pass is on an orbit when this share of its rows is, to this rms (Hz; rows scatter by 0.25)
MIN_USED, MAX_RMS = 0.85, 0.6
WINDOW_S = 60 * 3600.0  # the longest stretch one fit covers
AGREE, MARGIN = 0.6, 0.05  # the best orbit must agree this well, and this much better than any other


def fit(site, s, P, start=None):
    """Elements for the newest passes of P (in time order): from the newest two on, one more pass
    back at a time while they all lie on one orbit. s: the catalogue's set; start: the set to search
    from (s). Returns dict(sat, tref, n_pass, ...) or a string saying why there is none."""
    if len(P) < 2:
        return "one pass"
    start = s if start is None else start
    tref = float(P[-1].t[-1])
    best, why = None, "no orbit fits the newest passes"
    for n, dn_max in ((3, DN_NEAR), (2, DN_NEAR), (3, DN_WIDE), (2, DN_WIDE)):
        if len(P) < n:
            continue
        a, dn, c, other = search(site, start, P[-n:], tref, dn_max)
        if c < AGREE or c - other < MARGIN:
            why = "newest %d passes ambiguous (%.2f, another orbit %.2f)" % (n, c, other)
            continue
        x = at(start, tref)
        x[5] += x[0] * TWO / 86400.0 * a
        x[0] += dn
        # how far the search can be out, and what the burn since the catalogue's set can have changed
        prior = prior_sigma(x[0], x[0] - at(s, tref)[0])
        r = refine(site, s, [p.thin(80) for p in P[-n:]], tref, x, prior)
        if r["used"].min() >= MIN_USED and r["rms"] < MAX_RMS:
            best = (n, r, c, other, prior)
            break
        why = "newest %d passes: %.0f %% of rows, %.1f Hz" % (n, 100 * r["used"].min(), r["rms"])
    if best is None:
        return why
    n, r, c, other, prior = best
    while n < len(P) and tref - P[-n - 1].mid < WINDOW_S:
        r2 = refine(site, s, [p.thin(80) for p in P[-n - 1 :]], tref, r["x"], prior)
        if r2["used"].min() < MIN_USED or r2["rms"] > MAX_RMS:
            break
        n, r = n + 1, r2
    sat = build(s, r["x"], tref)
    return dict(sat=sat, tref=tref, n_pass=n, first=P[-n].mid, rms=r["rms"], agree=c, other=other, dn=float(r["x"][0] - at(s, tref)[0]), along=shift_s(sat, s, tref), along_err=float(np.sqrt(r["cov"][5, 5]) / (r["x"][0] * TWO / 86400.0)))


# The catalogue set is off a satellite's orbit when it misses a pass by OFF_S along the orbit (2.2 km),
# and back on it when it misses none of the newest N_BACK passes by more than ON_S.
OFF_S, ON_S, N_BACK = 0.30, 0.15, 3
MAX_AGE_S = 72 * 3600.0  # a fitted set is dropped this long after the last pass it was checked on


def judge(site, s, p):
    """A set on one pass: ("on", miss s), ("off", miss s or None when no shift of it fits the pass),
    or ("unclear", None): the pass fits the set moved by quite different amounts, none of them small."""
    along, y = ALONG, shift_curve(site, s, p.thin(60), ALONG)
    near = np.abs(along) <= OFF_S
    i, k = int(np.argmax(y)), int(np.argmax(np.where(near, y, -1.0)))
    if y[k] >= AGREE and y[i] - y[k] < MARGIN:
        return "on", float(along[k])
    if y[i] < AGREE:
        return "off", None
    if y[i] - y[np.abs(along - along[i]) > 1.5].max() > MARGIN:
        return "off", float(along[i])
    return "unclear", None


def decide(site, cat, own, P, now):
    """The set to use for a satellite: (own or None, reason). cat: the catalogue's newest set; own:
    the fit() result in use or None; P: the passes so far in time order."""
    P = [p for p in P if now - p.t[-1] < WINDOW_S + 12 * 3600.0]
    if not P:
        if own is None or now - own["checked"] > MAX_AGE_S:
            return None, "no passes"
        return own, "no new pass"
    v = [judge(site, cat, p) for p in P[-N_BACK:]]
    if all(k == "on" and abs(a) <= ON_S for k, a in v) or (own is None and v[-1][0] == "on"):
        return None, "catalogue on the orbit"
    if own is not None and own["checked"] >= P[-1].t[-1]:
        return own, "no new pass"
    if own is None and v[-1][0] == "unclear":
        return None, "the newest pass does not tell"
    off = "off the catalogue's orbit" + ("" if v[-1][1] is None else " by %+.1f s" % v[-1][1])
    r = fit(site, cat, P, own["sat"] if own else None)
    if isinstance(r, str) and own is not None:
        r = fit(site, cat, P)
    if not isinstance(r, str):
        r["checked"] = float(P[-1].t[-1])
        return r, off
    if own is None:
        return None, "%s, no fit: %s" % (off, r)
    # The old fit stands while it is still on the newest pass, and else as long as a pass or two may
    # be needed to find the new orbit after another burn.
    if judge(site, own["sat"], P[-1])[0] == "on":
        return dict(own, checked=float(P[-1].t[-1])), "kept: " + r
    if now - own["checked"] < MAX_AGE_S / 6:
        return own, "kept, off the newest pass: " + r
    return None, "fitted set off the orbit, no new one: " + r
