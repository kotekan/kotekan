#!/usr/bin/env python3
"""CentiSpace per-pass feed: as soon as a satellite is locked, fit this pass's orbit/clock
correction against the prior and push it (prototype of the on-site clone's feed-forward).

    cs_pass_feed.py [--push] [--every-s 10] [--dest HOST:DIR/ --ssh-config FILE]

Every --every-s: the new cs_1176 rows of the obs log (pilots, prompt-locked) become per-second
code arrivals -> theta (live_theta.py's arithmetic; receiver clock from the GPS L5 rows of the
last minute, as mirror_clock.py does with L2C: L5 is CentiSpace's band, so the front end cancels). Rows group into passes (a gap over 10 min starts a new one).
Each pass is fitted, weighted by each row's float32-Doppler rounding (live_theta.py), against
the prior = outbox/gx10_cs_orbit.json (clock line + held dR/dN):

    theta - line(t) - frame = clk_off + dt * rdot / c        (clk_off tied to 0 with 0.3 us)

A pass is CONFIRMED once it has >= --min-rows rows above 30 deg elevation and dt_err <= --confirm-dt-s
(0.015 s: on 12-07 the dt at confirmation was then within 0.014 s median, 0.066 s worst, of the pass's
final dt, ~2 min after first lock; passes that stay below 30 deg are never confirmed). The state goes
to outbox/gx10_cs_live.json (schema gx10-cs-live/1) and, with --push, to --dest when a pass is
confirmed, when its dt moves by more than max(0.01 s, 2 sigma) from the last pushed value, and
when it ends; never more often than --min-push-s.

From the gx10 this only exercises the path: each satellite passes the site 7-9 min BEFORE it
passes here. On the site the same code runs on the clone's own rows.
"""
import argparse, datetime as dt, glob, json, os, statistics, subprocess, sys, time
from fractions import Fraction
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.join(HERE, "..", "analysis")
sys.path.insert(0, AN)
sys.path.insert(0, os.path.join(HERE, "..", "p2_symbols"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "..", "..", "python", "scripts", "gnss"))
from gnss_broker.trkresid import phys_chips          # noqa: E402
from thgeom import geom                              # noqa: E402  (site inside, never printed)

C = 299792458.0
k = 1e6 / C
FS, HOP = 122880000, 64
HPS = Fraction(FS, HOP)
NS_PER_HOP = 1e9 * HOP / FS
FRAME0_NANO = 1795132800 * 10**9
GPS_EPOCH, GPS_UTC = 315964800, 18
CHIP, CARR, LEN = 2046000.0, 1176450000.0, 2046

# The record axis in GPST ns is near 1.5e18, where float64 steps by 256 ns: its 1 ms phase is taken
# in exact arithmetic before anything becomes a float.
T0_NS = FRAME0_NANO - (GPS_EPOCH - GPS_UTC) * 10**9
HOP_NS = Fraction(10**9 * HOP, FS)


def axis_ms_ns(rec_hop):
    """A record's first sample on the GPST axis, mod 1 ms, in ns (exact before the float)."""
    return float((T0_NS + int(rec_hop) * HOP_NS) % 10**6)
PILOTS = {25: "69582", 53: "69583", 239: "69588", 456: "69584", 462: "69636", 1437: "69587"}
CS_DIR = os.environ.get("GNSS_CS_DIR", "/home/lwlab/gnss/bladerf/cs")  # writable: outbox, work, live
OBS = os.environ.get("GNSS_OBS_DIR", "/home/lwlab/gnss/bladerf/obs")
OUTBOX = os.path.join(CS_DIR, "feed", "outbox")
PRIOR = os.path.join(OUTBOX, "gx10_cs_orbit.json")
STATE = os.path.join(OUTBOX, "gx10_cs_live.json")
SCHEMA = "gx10-cs-live/1"
FLOOR, CLK_PRIOR_US, PASS_GAP_S = 0.085, 0.3, 600.0
# The prior's clock line is good to CLK_PRIOR_US near its data and worse with age: lines a day
# old were up to 2.9 us off on 12-08 (their formal rate errors said 0.05), which with a 0.3 us
# tie went into the early dt (0.10 s on 69582). The tie loosens by this rate with the line's age.
CLK_AGE_NS_S = 0.04
# The running dt is off by about this over the range-rate span of the rows fitted (m / (m/s) = s),
# beyond its formal error: measured on 12-07 and 12-08 (median 40 m, 90 % 100-190 m). It is the
# held frame and the clock tie leaking into dt until the span is wide; dt_err_s includes it.
DT_SYS_M = 60.0
PRIOR_GEN = [None]
iso = lambda u: dt.datetime.fromtimestamp(u, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Tail:
    """New complete lines of today's (UTC) log; follows the day rollover."""

    def __init__(self, chain, start_back_s=0):
        self.chain, self.path, self.pos = chain, None, 0
        self.start_back_s = start_back_s

    def lines(self):
        path = os.path.join(OBS, "%s_%s.jsonl" % (self.chain, time.strftime("%Y%m%d", time.gmtime())))
        out = []
        if path != self.path:
            if self.path and os.path.exists(self.path):          # finish yesterday's file
                out += self._read(self.path)
            self.path, self.pos = path, 0
            if self.start_back_s and os.path.exists(path):        # first open: only the recent tail
                self.pos = max(0, os.path.getsize(path) - self.start_back_s)
                self.start_back_s = 0
                with open(path) as f:
                    f.seek(self.pos); f.readline(); self.pos = f.tell()
        if os.path.exists(path):
            out += self._read(path)
        return out

    def _read(self, path):
        out = []
        with open(path) as f:
            f.seek(self.pos)
            while True:
                line = f.readline()
                if not line.endswith("\n"):
                    break
                self.pos = f.tell()
                out.append(line)
        return out


def chain_clock_ns(lines, period_m):
    per = {}
    for line in lines:
        if not line.startswith('{"t":'):
            continue
        r = json.loads(line)
        if r.get("code_resid_m") is None or r.get("noise_probe") or r.get("fleet_present") is False:
            continue
        if r.get("code_resid_sign") != "meas-model":
            continue
        per.setdefault(r["prn"], []).append(r["code_resid_m"])
    if len(per) < 4:
        return None
    meds = [statistics.median(v) for v in per.values()]
    m0 = statistics.median(meds)
    vals = [m0 + (v - m0 + period_m / 2) % period_m - period_m / 2 for v in meds]
    m1 = statistics.median(vals)
    kept = [v for v in vals if abs(v - m1) <= 60.0]
    return statistics.fmean(kept) / C * 1e9 if len(kept) >= 4 else None


def theta_row(r, clk_ns, name):
    ph = phys_chips(r["cp_rec_chips"], r["dop_rec_hz"], r["rec_hop"], HPS, CHIP, CARR, LEN)
    t_arr_ns = FRAME0_NANO - (GPS_EPOCH - GPS_UTC) * 10**9 + r["rec_hop"] * NS_PER_HOP - clk_ns - ph / CHIP * 1e9
    t = t_arr_ns * 1e-9 + GPS_EPOCH - GPS_UTC
    g = geom(name, t)
    arr_ms = (axis_ms_ns(r["rec_hop"]) - clk_ns - ph / CHIP * 1e9) % 1e6
    th = ((arr_ms - (g["rho"] + g["tropo"]) / C * 1e9) % 1e6) / 1e3
    qb = r["rec_hop"] / float(HPS) * float(np.spacing(np.float32(abs(r["dop_rec_hz"])))) / 2 / CARR * 1e6
    return t, th, g, qb, r.get("cn0_prompt_dbhz")


EL_HI = 30.0  # dt is fitted from rows above this once there are 30: below it the held frame biases dt
              # (12-07: against DRAO's own dt, rows above 30 deg gave 0.014 s rms, all rows 0.040 s)


def fit_pass(P, prior):
    c, fr = prior["clock"], prior["frame"]
    t = np.array(P["t"]); th = np.array(P["th"])
    # the clock tie: to the line as the satellite's newest listed pass left it (its clock
    # residual there), looser the longer since that pass
    pl = max(prior.get("passes") or [{"t_unix": c["t_ref_unix"]}], key=lambda p: p["t_unix"])
    off0 = float(pl.get("clk_resid_us") or 0.0)
    clk_sig = float(np.hypot(CLK_PRIOR_US, CLK_AGE_NS_S * 1e-3 * max(0.0, t[-1] - pl["t_unix"])))
    hi = np.array(P.get("el", [90.0] * len(t))) >= EL_HI
    basis = "el30" if hi.sum() >= 30 else "all"
    use = hi if basis == "el30" else np.ones(len(t), bool)
    line = c["theta_us"] + c["rate_ns_s"] * 1e-3 * (t - c["t_ref_unix"])
    y = th - line - off0 - k * (fr["dR_m"] * np.array(P["ur"]) + fr["dN_m"] * np.array(P["un"]))
    y = (y + 500) % 1000 - 500
    sig = np.sqrt(FLOOR ** 2 + np.array(P["qb"]) ** 2 / 3)
    A = np.stack([np.ones(len(t)), k * np.array(P["rd"])], 1)
    keep = use.copy()
    for _ in range(4):
        Aw = np.vstack([A[keep] / sig[keep, None], [1 / clk_sig, 0]])
        bw = np.append(y[keep] / sig[keep], 0.0)
        sol, *_ = np.linalg.lstsq(Aw, bw, rcond=None)
        res = (y - A @ sol) / sig
        s = 1.4826 * np.median(np.abs(res[keep]))
        keep = use & (np.abs(res) < 4 * max(s, 1e-6))
    Aw = np.vstack([A[keep] / sig[keep, None], [1 / clk_sig, 0]])
    chi = float(np.std(res[keep]))
    cov = np.linalg.inv(Aw.T @ Aw) * max(chi, 1.0) ** 2
    e = np.sqrt(np.diag(cov))
    # split-half check: dt from each half of the pass (12-07: halves disagreed by 0.05-0.15 s on
    # 12 of 31 passes, so the formal error understates it)
    half = None
    if keep.sum() >= 60:
        mid = np.median(t[keep])
        hs = []
        for m in (keep & (t < mid), keep & (t >= mid)):
            Ah = np.vstack([A[m] / sig[m, None], [1 / clk_sig, 0]])
            hs.append(float(np.linalg.lstsq(Ah, np.append(y[m] / sig[m], 0.0), rcond=None)[0][1]))
        half = [round(hs[0], 4), round(hs[1], 4)]
    rd_span = float(np.ptp(np.array(P["rd"])[keep])) if keep.any() else 0.0
    e[1] = float(np.hypot(e[1], DT_SYS_M / max(rd_span, 1.0)))
    return dict(dt_basis=basis, clk_tie_us=round(clk_sig, 2), rd_span_mps=round(rd_span), dt_halves_s=half, fit_window_utc=[iso(t[keep].min()), iso(t[keep].max())],
                clk_off_us=round(float(sol[0]) + off0, 3), clk_err_us=round(float(e[0]), 3), dt_s=round(float(sol[1]), 4),
                dt_err_s=round(float(e[1]), 4), rms_us=round(float(np.std((y - A @ sol)[keep])), 3), chi=round(chi, 2),
                n_rows=int(keep.sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--every-s", type=float, default=10.0)
    ap.add_argument("--min-rows", type=int, default=30)
    ap.add_argument("--confirm-dt-s", type=float, default=0.015)
    ap.add_argument("--min-push-s", type=float, default=20.0)
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--dest", default="chord-gnss:/home/gnss_tunnel/oddsats/gx10_nav/")
    ap.add_argument("--ssh-config", default="/home/lwlab/.ssh/chord_gnss_tunnel.config")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--prior", default=PRIOR, help="the slow product the fits are made against")
    ap.add_argument("--replay", help="DAY (YYYYMMDD): run over that day's log in 10 s steps of data time; "
                                     "no push, state to work/; prints confirmations and final dt per pass")
    a = ap.parse_args()
    if a.replay:
        return replay(a)
    cs, l5, l2c = Tail("cs_1176", start_back_s=20 << 20), Tail("gps_l5", start_back_s=8 << 20), Tail("gps_l2c", start_back_s=8 << 20)
    l5_buf, l2c_buf, clk_ns, clk_t = [], [], None, 0.0
    passes, last_pushed, last_push_t = {}, {}, 0.0
    while True:
        l5_buf = (l5_buf + l5.lines())[-6000:]
        l2c_buf = (l2c_buf + l2c.lines())[-6000:]
        if time.time() - clk_t > 30 or clk_ns is None:
            # L5 (CentiSpace's band) for the clock; L2C's 20 ms code for its whole milliseconds
            v = chain_clock_ns(l5_buf[-3000:], 1e-3 * C)
            w = chain_clock_ns(l2c_buf[-3000:], 20e-3 * C)
            if v is not None:
                clk_ns, clk_t = v + (round((w - v) / 1e6) * 1e6 if w is not None else 0.0), time.time()
        try:
            _pj = json.load(open(a.prior))
            prior, PRIOR_GEN[0] = _pj["satellites"], _pj.get("generated_utc")
        except (OSError, ValueError):
            prior = {}
        for line in cs.lines():
            if not line.startswith('{"t":') or clk_ns is None:
                continue
            r = json.loads(line)
            name = PILOTS.get(r["prn"])
            if name is None or r.get("noise_probe") or not r.get("prompt_lock"):
                continue
            if r.get("rec_hop") is None or r.get("cp_rec_chips") is None or r.get("dop_rec_hz") is None:
                continue
            t, th, g, qb, cn0 = theta_row(r, clk_ns, name)
            if g["el"] < 10:
                continue
            P = passes.get(name)
            if P is None or t - P["t"][-1] > PASS_GAP_S:
                P = passes[name] = {"id": iso(t), "t": [], "th": [], "rd": [], "ur": [], "un": [], "qb": [], "el": [],
                                    "el_max": 0.0, "cn0": None, "fit": None, "confirmed_utc": None}
            P["el"].append(g["el"])
            P["t"].append(t); P["th"].append(th); P["rd"].append(g["rd"]); P["ur"].append(g["ur"])
            P["un"].append(g["un"]); P["qb"].append(qb); P["cn0"] = cn0
        now = time.time()
        sats, reasons = {}, []
        for name, P in passes.items():
            pr = prior.get(name, {})
            if "clock" not in pr or len(P["t"]) < 10:
                continue
            f = fit_pass(P, pr)
            live = now - P["t"][-1] < 60
            if (P["confirmed_utc"] is None and f["dt_basis"] == "el30" and f["n_rows"] >= a.min_rows
                    and f["dt_err_s"] <= a.confirm_dt_s and f["rms_us"] < 1.5):
                P["confirmed_utc"] = iso(now)
                reasons.append("%s confirmed" % name)
            c = pr["clock"]
            el = pr.get("elements") or [None, "", ""]
            th_abs = c["theta_us"] + c["rate_ns_s"] * 1e-3 * (now - c["t_ref_unix"]) + f["clk_off_us"]
            sats[name] = {"norad": int(name), "pass_id": P["id"], "first_lock_utc": iso(P["t"][0]), "last_row_utc": iso(P["t"][-1]),
                          "fit_window_utc": f["fit_window_utc"],
                          "elements": {"tle_epoch": el[1][18:32].strip() if el[1] else None, "line1": el[1] or None},
                          "frame": pr["frame"], "clock_line": {k: c[k] for k in ("theta_us", "t_ref_utc", "t_ref_unix", "rate_ns_s")},
                          "theta_abs_us": round(th_abs, 3), "theta_abs_utc": iso(now),
                          "dt_basis": f["dt_basis"], "dt_halves_s": f["dt_halves_s"],
                          "dt_halves_flag": bool(f["dt_halves_s"] and abs(f["dt_halves_s"][0] - f["dt_halves_s"][1]) > 0.05),
                          "tracking": live, "confirmed_utc": P["confirmed_utc"],
                          "dt_s": f["dt_s"], "dt_err_s": f["dt_err_s"], "clk_off_us": f["clk_off_us"],
                          "clk_err_us": f["clk_err_us"], "rms_us": f["rms_us"], "chi": f["chi"], "n_rows": f["n_rows"],
                          }
            lp = last_pushed.get(name)
            if P["confirmed_utc"] and lp is not None and lp["pass_id"] == P["id"]:
                if abs(f["dt_s"] - lp["dt_s"]) > max(0.01, 2 * f["dt_err_s"]):
                    reasons.append("%s dt %+.3f -> %+.3f" % (name, lp["dt_s"], f["dt_s"]))
                if lp["tracking"] and not live:
                    reasons.append("%s pass ended" % name)
        state = {"schema": SCHEMA, "generated_utc": iso(now), "generated_unix": round(now, 1),
                 "prior": {"file": os.path.basename(PRIOR), "schema": "gx10-cs-orbit/1", "generated_utc": PRIOR_GEN[0]},
                 "model": "theta(t) = prior clock line + clk_off_us; orbit = SGP4(elements, t + dt_s) + prior dR/dN. "
                          "dt_s and clk_off_us are this pass's, fitted as it is tracked.",
                 "receiver_clock_ns": None if clk_ns is None else round(clk_ns, 1),
                 "satellites": sats}
        tmp = os.path.join(OUTBOX, ".gx10_cs_live.json.tmp")
        with open(tmp, "w") as fo:
            json.dump(state, fo, indent=1)
        os.replace(tmp, STATE)
        if reasons and a.push and now - last_push_t >= a.min_push_s:
            try:
                ssh = "ssh -o BatchMode=yes -F " + a.ssh_config
                subprocess.run(["rsync", "-a", "--chmod=F644", "-e", ssh, STATE, a.dest], check=True, timeout=60)
                last_push_t = now
                last_pushed = {n: dict(s, tracking=s["tracking"]) for n, s in sats.items() if s["confirmed_utc"]}
                print(iso(now), "pushed:", "; ".join(reasons), flush=True)
            except Exception as e:                                    # keep running; retry next cycle
                print(iso(now), "push failed:", e, flush=True)
        elif reasons:
            print(iso(now), "; ".join(reasons), "(not pushed)" if not a.push else "(rate-limited)", flush=True)
            if not a.push:
                last_pushed = {n: dict(s) for n, s in sats.items() if s["confirmed_utc"]}
        if a.once:
            break
        time.sleep(a.every_s)


def replay(a):
    import live_theta as LT
    rows = []
    for line in open(os.path.join(OBS, "cs_1176_%s.jsonl" % a.replay)):
        if not line.startswith('{"t":'):
            continue
        r = json.loads(line)
        if PILOTS.get(r["prn"]) and not r.get("noise_probe") and r.get("prompt_lock") and r.get("rec_hop") \
                and r.get("cp_rec_chips") is not None and r.get("dop_rec_hz") is not None:
            rows.append(r)
    rows.sort(key=lambda r: r["t"])
    wins = [(r["t"] - 60, r["t"] + 60) for r in rows[::30]]
    clk = LT.l2c_clock(a.replay, wins)
    prior = json.load(open(a.prior))["satellites"]
    passes, log = {}, []
    i, t_now = 0, rows[0]["t"]
    while i < len(rows):
        t_now += a.every_s
        while i < len(rows) and rows[i]["t"] <= t_now:
            r = rows[i]; i += 1
            b = int(r["t"] // LT.CLK_BIN_S)
            ck = clk.get(b, clk.get(b - 1, clk.get(b + 1)))
            if ck is None:
                continue
            name = PILOTS[r["prn"]]
            t, th, g, qb, cn0 = theta_row(r, ck, name)
            if g["el"] < 10:
                continue
            P = passes.get(name)
            if P is None or t - P["t"][-1] > PASS_GAP_S:
                if P is not None:
                    log.append((name, P))
                P = passes[name] = {"id": iso(t), "t": [], "th": [], "rd": [], "ur": [], "un": [], "qb": [], "el": [],
                                    "confirmed_utc": None, "fit_at_confirm": None}
            for kk, v in (("t", t), ("th", th), ("rd", g["rd"]), ("ur", g["ur"]), ("un", g["un"]), ("qb", qb), ("el", g["el"])):
                P[kk].append(v)
        for name, P in passes.items():
            if P["confirmed_utc"] is None and len(P["t"]) >= a.min_rows and t_now - P["t"][-1] < 60:
                f = fit_pass(P, prior[name])
                if f["dt_basis"] == "el30" and f["dt_err_s"] <= a.confirm_dt_s and f["rms_us"] < 1.5:
                    P["confirmed_utc"] = t_now; P["fit_at_confirm"] = f
    log += list(passes.items())
    print("pass (first lock)            confirmed after   dt at confirm        final dt (whole pass)   diff")
    for name, P in sorted(log, key=lambda x: x[1]["t"][0]):
        if len(P["t"]) < 60:
            continue
        f = fit_pass(P, prior[name])
        c = P["fit_at_confirm"]
        print("%s %s   %s   %s   %+.4f +- %.4f   %s" % (
            name, P["id"][11:19], ("%5.0f s" % (P["confirmed_utc"] - P["t"][0])) if c else "  never",
            ("%+.4f +- %.4f" % (c["dt_s"], c["dt_err_s"])) if c else "        -        ",
            f["dt_s"], f["dt_err_s"], ("%+.4f" % (c["dt_s"] - f["dt_s"])) if c else ""))


if __name__ == "__main__":
    sys.exit(main())
