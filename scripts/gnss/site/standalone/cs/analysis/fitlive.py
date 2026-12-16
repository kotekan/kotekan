#!/usr/bin/env python3
"""fitall.py's joint fit on the LIVE tracker's theta (live_theta.py output): per satellite one linear
clock, shared dR/dN, a dt per pass; then each pass's dt and clock residual with the line held.

    fitlive.py DAY [DAY ...] [--since UNIX] [--out JSON]

Rows below --min-el are dropped (troposphere and multipath; the capture fits had no low cut but
few low frames). Each row is weighted by 1/sigma, sigma^2 = FLOOR^2 + qb^2/3: qb is the row's
float32-Doppler rounding bound (live_theta.py), uniform, so its variance is qb^2/3; FLOOR (0.085 us)
is what is left near TCA where qb is small. rms_us is the unweighted rms of the kept rows; chi is
the weighted one (1 = as predicted).
"""
import argparse, datetime as dt, glob, json, os
import numpy as np

C = 299792458.0
k = 1e6 / C
SATS = ["69582", "69583", "69588", "69584", "69636", "69587"]
HERE = os.path.dirname(os.path.abspath(__file__))
LIVE = os.path.join(os.environ.get("GNSS_CS_DIR", "/home/lwlab/gnss/bladerf/cs"), "analysis", "live")
HOLD = {}
utc = lambda u: dt.datetime.fromtimestamp(u, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


FLOOR = 0.085


class Singular(Exception):
    """The kept rows leave a parameter undetermined (keep: the rows the clip kept)."""

    def __init__(self, keep):
        super().__init__("%d rows kept" % keep.sum())
        self.keep = keep


def fit(A, y, sig=None, clip=4.0):
    """Weighted, clipped least squares: (sol, 1-sigma errors scaled by chi, unweighted rms, keep, chi).
    Raises Singular when the kept rows do not determine every column (12-16: the clip took every row
    of one 69584 pass in the joint fit, leaving its dt column empty)."""
    sig = np.ones(len(y)) if sig is None else sig
    Aw, yw = A / sig[:, None], y / sig
    keep = np.ones(len(y), bool)
    for _ in range(6):
        sol, *_ = np.linalg.lstsq(Aw[keep], yw[keep], rcond=None)
        res = yw - Aw @ sol
        s = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
        keep = np.abs(res) < clip * max(s, 1e-6)
    chi = res[keep].std()
    Ak = Aw[keep]
    norm = np.linalg.norm(Ak, axis=0)
    if keep.sum() <= A.shape[1] or not np.all(norm > 0) or np.linalg.matrix_rank(Ak / norm) < A.shape[1]:
        raise Singular(keep)
    cov = np.linalg.inv(Ak.T @ Ak) * chi ** 2
    rms = (y - A @ sol)[keep].std()
    return sol, np.sqrt(np.diag(cov)), rms, keep, chi


def load(name, days, since, min_el):
    cols = {c: [] for c in ("t", "th", "rd", "ur", "un", "el", "tag", "qb")}
    for d in days:
        f = os.path.join(LIVE, "live_%s_%s.npz" % (name, d))
        if not os.path.exists(f):
            continue
        z = np.load(f)
        m = (z["t"] >= since) & (z["el"] >= min_el)
        for c in cols:
            v = z[c][m]
            cols[c].append(np.char.add(d[4:] + "-", v.astype(str)) if c == "tag" else v)
    return {c: np.concatenate(v) if v else np.array([]) for c, v in cols.items()}


def fit_sat(name, a):
    """One satellite's line and passes, or None without rows; raises when they cannot be fitted."""
    since = max([a.since] + [float(v.split("=")[1]) for v in a.since_sat if v.split("=")[0] == name])
    D = load(name, a.days, since, a.min_el)
    if len(D["t"]) == 0:
        return None
    t, th, tag = D["t"], D["th"], D["tag"]
    G = [g for g in sorted(set(tag), key=lambda g: t[tag == g].min()) if (tag == g).sum() >= a.min_pass_rows]
    # Pass gate: each pass alone (clock offset, rate, dt), weighted; a pass whose rms is over
    # --max-pass-rms (a slipped or false lock; 12-06 before ~10Z: 2-12 us) is left out.
    sig0 = np.sqrt(FLOOR ** 2 + D["qb"] ** 2 / 3)
    bad = {}
    for g in G:
        mm = D["tag"] == g
        x = (D["t"][mm] - D["t"][mm].mean()) * 1e-3
        y0 = D["th"][mm]; y0 = (y0 - np.median(y0) + 500) % 1000 - 500 + np.median(y0)
        try:
            _, _, rr, _, _ = fit(np.stack([np.ones(mm.sum()), x, k * D["rd"][mm], k * D["ur"][mm]], 1), y0, sig0[mm])
        except Singular:
            bad[g] = "singular"
            continue
        if rr > a.max_pass_rms:
            bad[g] = round(float(rr), 2)
    G = [g for g in G if g not in bad]
    if bad:
        print("%s passes left out (rms us): %s" % (name, bad))
    hold = HOLD.get(name)
    if not G:
        raise RuntimeError("no passes left")
    m = np.isin(tag, G)
    t, th, tag, rd, ur, un, el = t[m], th[m], tag[m], D["rd"][m], D["ur"][m], D["un"][m], D["el"][m]
    sig = np.sqrt(FLOOR ** 2 + D["qb"][m] ** 2 / 3)
    th = (th - np.median(th) + 500) % 1000 - 500 + np.median(th)
    tref = float(np.round(t.mean()))
    tt = (t - tref) * 1e-3
    if hold is not None:
        th = th - k * (hold[0] * ur + hold[1] * un)
    # The joint fit. When the clip takes (nearly) every row of a pass its dt column is empty and
    # the fit singular (69584 12-16: a pass ~us off the line): such passes (fewer than half of
    # --min-pass-rows kept) leave the line's fit, and keep their own dt and clock residual below.
    GJ, off_line = list(G), {}
    while True:
        jm = np.isin(tag, GJ)
        cols = [np.ones_like(th), tt] + [(tag == g) * k * rd for g in GJ]
        A = np.stack(cols if hold is not None else cols + [k * ur, k * un], 1)[jm]
        try:
            sol, e, s, keep, chi = fit(A, th[jm], sig[jm])
            break
        except Singular as x:
            n = {g: int((x.keep & (tag[jm] == g)).sum()) for g in GJ}
            weak = {g: c for g, c in n.items() if c < a.min_pass_rows // 2}
            if not weak or len(weak) == len(GJ):
                raise RuntimeError("joint fit singular; rows kept per pass %s" % n)
            print("%s passes off the line (rows kept in the joint fit): %s" % (name, weak))
            off_line.update(weak)
            GJ = [g for g in GJ if g not in weak]
    r = th[jm] - A @ sol
    if hold is not None:
        sol = np.concatenate([sol, hold]); e = np.concatenate([e, [0.0, 0.0]])
    L = dict(theta_us=round(float(sol[0]), 4), t_ref_unix=tref, t_ref_utc=utc(tref),
             rate_ns_s=round(float(sol[1]), 4), rate_err=round(float(e[1]), 4),
             dR_m=round(float(sol[-2])), dN_m=round(float(sol[-1])), dR_err=round(float(e[-2])), dN_err=round(float(e[-1])),
             rms_us=round(float(s), 3), chi=round(float(chi), 2), n=int(keep.sum()), n_all=int(len(keep)),
             drdn_held=hold is not None, passes_left_out=bad,
             pass_rms={g: round(float(np.std(r[keep & (tag[jm] == g)])), 3) for g in GJ})
    if off_line:
        L["passes_off_line"] = off_line
    print("%s %.4f us @ %s, %+.4f +- %.4f ns/s, dR %+d +- %d, dN %+d +- %d%s, rms %.3f chi %.2f (n %d/%d, %d passes)" % (
        name, L["theta_us"], L["t_ref_utc"], L["rate_ns_s"], L["rate_err"], L["dR_m"], L["dR_err"],
        L["dN_m"], L["dN_err"], " (held)" if hold is not None else "", L["rms_us"], L["chi"], L["n"], L["n_all"], len(G)))
    if hold is not None:
        th = th + k * (hold[0] * ur + hold[1] * un)
    passes = []
    y = th - k * (L["dR_m"] * ur + L["dN_m"] * un) - (L["theta_us"] + L["rate_ns_s"] * tt)
    for g in G:
        mm = tag == g
        j = np.flatnonzero(mm)[np.argmax(el[mm])]
        try:
            so, ee, ss, kk, cc = fit(np.stack([np.ones(mm.sum()), k * rd[mm]], 1), y[mm], sig[mm])
        except Singular:
            print("   %s: its dt is undetermined, not listed" % g)
            continue
        passes.append(dict(norad=int(name), tag=g, tca_utc=utc(t[j]), tca_unix=round(float(t[j]), 1),
                           el=round(float(el[j]), 1), n=int(kk.sum()), clk_resid_us=round(float(so[0]), 3),
                           dt_s=round(float(so[1]), 4), dt_err=round(float(ee[1]), 4), rms_us=round(float(ss), 3)))
        p = passes[-1]
        print("   %s TCA %s el %4.1f n %4d  clk resid %+6.3f  dt %+.4f +- %.4f  rms %.3f" % (
            g, p["tca_utc"][11:19], p["el"], p["n"], p["clk_resid_us"], p["dt_s"], p["dt_err"], p["rms_us"]))
    return L, passes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("days", nargs="+")
    ap.add_argument("--since", type=float, default=0.0, help="unix: drop rows before (e.g. a clock jump)")
    ap.add_argument("--since-sat", action="append", default=[], metavar="NORAD=UNIX",
                    help="drop this satellite's rows before UNIX (its clock stepped then)")
    ap.add_argument("--min-el", type=float, default=15.0)
    ap.add_argument("--min-pass-rows", type=int, default=60)
    ap.add_argument("--max-pass-rms", type=float, default=1.0)
    ap.add_argument("--out", default=os.path.join(LIVE, "fitlive.json"))
    ap.add_argument("--hold-drdn", help="JSON with lines{SAT: {dR_m, dN_m}} (e.g. meas1207/fitall.json): hold them")
    a = ap.parse_args()
    global HOLD
    if a.hold_drdn:
        HOLD = {n: np.array([float(L["dR_m"]), float(L["dN_m"])]) for n, L in json.load(open(a.hold_drdn))["lines"].items()}
    res = {"what": "CentiSpace-1 G05 joint fit on live tracker theta", "days": a.days, "min_el": a.min_el,
           "lines": {}, "passes": []}
    res["failed"] = {}
    for name in SATS:
        # One satellite that cannot be fitted is listed under failed, not fatal to the others; when
        # every satellite with rows fails the run fails (a fault of the fit, not of one satellite).
        try:
            r = fit_sat(name, a)
        except Exception as x:
            print("%s FIT FAILED: %s: %s" % (name, type(x).__name__, x))
            res["failed"][name] = "%s: %s" % (type(x).__name__, x)
            continue
        if r is not None:
            res["lines"][name] = r[0]
            res["passes"] += r[1]
    if res["failed"] and not res["lines"]:
        raise SystemExit("every satellite with rows failed: %s" % res["failed"])
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
