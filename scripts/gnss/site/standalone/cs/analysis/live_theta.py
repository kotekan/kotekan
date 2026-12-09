#!/usr/bin/env python3
"""CentiSpace theta from the LIVE tracker (no raw captures): per-second code arrivals from the
obs log, in the same convention as thmeas.py/thfit.py.

    live_theta.py DAY [--min-cn0 DBHZ] [--out DIR]       e.g. live_theta.py 20261207

For each cs_1176 row (a pilot, prompt-locked, not a noise probe) the record's replica phase at
its first sample (phys_chips of cp_rec_chips/dop_rec_hz at rec_hop) gives the GPST arrival of
chip 0:  t_arr = gpst0 + rec_hop / 1.92 MHz - phase / 2.046 MHz,  and
    theta = (t_arr - (range + troposphere) / c) mod 1 ms,
with range from the TLE (light time and Earth rotation solved) at the site. gpst0, the GPS time
of the receiver's sample 0, is mirror_clock.py's: frame0 less the median GPS code residual (the
receiver clock), here recomputed per CLK_BIN_S from the day's CLOCK_CHAIN obs log. GPS L5 since
12-07 15Z (was L2C): CentiSpace's band, so the front-end delay cancels, and CHORD's cs_1176 clock
is adopted from gps_l5 too (TRKS v1 with thinking). L5 vs L2C differ by a few ns.

Output DIR/live_SAT_DAY.npz with t (unix UTC of the arrival), th (us), cn0, el, rd, ur, un (the
thfit.py geometry: range rate, u.rhat, u.nhat), dop (Hz), qb and a pass tag per row (HHMM of the
pass start).

PRECISION (12-07): a record keeps its Doppler as float32 while the code-phase argument is
expressed against the double Doppler times the time since frame0 (17 days on 12-07). So each
row's phase carries a uniform error of +-qb = t_abs * ulp(float32 |dop|) / 2 / carrier: 0.08 us
under 1 kHz, 1.2 us above 16 kHz, growing linearly with days since frame0. It is zero-mean;
fitlive.py weights by it.
Prints a per-satellite count; never the site.
"""
import argparse, glob, json, os, statistics, sys
from fractions import Fraction
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "p2_symbols"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "..", "..", "python", "scripts", "gnss"))
import passes as P                                   # noqa: E402  (site: used, never printed)
from gnss_broker.trkresid import phys_chips          # noqa: E402
from thgeom import geom                              # noqa: E402

C = 299792458.0
FS, HOP = 122880000, 64
HPS = Fraction(FS, HOP)
NS_PER_HOP = 1e9 * HOP / FS
FRAME0_NANO = 1795132800 * 10**9                     # config gps_time frame0_nano
GPS_UTC = 18
GPS_EPOCH = 315964800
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
CLK_BIN_S = 30.0
CLOCK_CHAIN, CLOCK_PERIOD_S = "gps_l5", 1e-3
# L5's 1 ms code leaves the clock's whole milliseconds open: L2C's 20 ms code fixes them
MS_CHAIN, MS_PERIOD_S = "gps_l2c", 20e-3
PASS_GAP_S = 600.0


def t_of(line):
    return float(line[5:line.index(",", 5)])


def l2c_clock(day, windows):
    """The receiver clock per bin: L5's (CLOCK_CHAIN), its whole ms from L2C where it has rows."""
    fine = chain_clock(day, windows, CLOCK_CHAIN, CLOCK_PERIOD_S)
    ms = chain_clock(day, windows, MS_CHAIN, MS_PERIOD_S)
    return {b: v + round(((ms[b] - v) if b in ms else 0.0) / 1e6) * 1e6 for b, v in fine.items()}


def chain_clock(day, windows, chain, period_s):
    """{bin: clock_ns} from gps_l2c rows inside the windows [(t0, t1)], per CLK_BIN_S bin: each
    satellite's median residual, unwrapped onto the median satellite's 20 ms period, trimmed at
    60 m, averaged (mirror_clock.chain_clock)."""
    per = {}
    windows = sorted(windows)
    period = period_s * C
    for path in sorted(glob.glob(os.path.join(OBS, "%s_%s.jsonl" % (chain, day)))):
        with open(path) as f:
            for line in f:
                if not line.startswith('{"t":'):
                    continue
                try:
                    t = t_of(line)
                except ValueError:
                    continue
                if not any(a <= t <= b for a, b in windows):
                    continue
                r = json.loads(line)
                if r.get("code_resid_m") is None or r.get("noise_probe") or r.get("fleet_present") is False:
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
            out[b] = statistics.fmean(kept) / C * 1e9
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("day")
    ap.add_argument("--min-cn0", type=float, default=0.0)
    ap.add_argument("--out", default=os.path.join(CS_DIR, "analysis", "live"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = {}
    for line in open(os.path.join(OBS, "cs_1176_%s.jsonl" % a.day)):
        if not line.startswith('{"t":'):
            continue
        r = json.loads(line)
        if r["prn"] not in PILOTS or r.get("noise_probe") or not r.get("prompt_lock"):
            continue
        if r.get("rec_hop") is None or r.get("cp_rec_chips") is None or r.get("dop_rec_hz") is None:
            continue
        rows.setdefault(r["prn"], []).append(r)
    # pass windows from the locked rows, for the clock scan
    wins = []
    for rs in rows.values():
        ts = sorted(r["t"] for r in rs)
        s = ts[0]
        for t0, t1 in zip(ts, ts[1:] + [1e18]):
            if t1 - t0 > PASS_GAP_S:
                wins.append((s - 60, t0 + 60)); s = t1
    clk = l2c_clock(a.day, wins)
    print("clock bins: %d" % len(clk))
    for prn, rs in sorted(rows.items()):
        name = PILOTS[prn]
        out = {k: [] for k in ("t", "th", "cn0", "el", "rd", "ur", "un", "tag", "clk", "dop", "qb")}
        tag, last = None, -1e18
        for r in sorted(rs, key=lambda r: r["rec_hop"]):
            cn0 = r.get("cn0_prompt_dbhz")
            if cn0 is not None and cn0 < a.min_cn0:
                continue
            ph = phys_chips(r["cp_rec_chips"], r["dop_rec_hz"], r["rec_hop"], HPS, CHIP, CARR, LEN)
            t_rx_ns_axis = FRAME0_NANO - (GPS_EPOCH - GPS_UTC) * 10**9 + r["rec_hop"] * NS_PER_HOP
            b = int(r["t"] // CLK_BIN_S)
            ck = clk.get(b)
            if ck is None:
                ck = clk.get(b - 1, clk.get(b + 1))
            if ck is None:
                continue
            t_gps_ns = t_rx_ns_axis - ck                    # GPST of the record's first sample
            t_arr_ns = t_gps_ns - ph / CHIP * 1e9          # chip 0's arrival
            t_unix = t_arr_ns * 1e-9 + GPS_EPOCH - GPS_UTC
            g = geom(name, t_unix)
            arr_ms = (axis_ms_ns(r["rec_hop"]) - ck - ph / CHIP * 1e9) % 1e6
            th = ((arr_ms - (g["rho"] + g["tropo"]) / C * 1e9) % 1e6) / 1e3
            if t_unix - last > PASS_GAP_S:
                tag = "%s" % np.datetime_as_string(np.datetime64(int(t_unix), "s"), unit="m")[11:].replace(":", "")
            last = t_unix
            ulp = float(np.spacing(np.float32(abs(r["dop_rec_hz"]))))
            qb = r["rec_hop"] / float(HPS) * ulp / 2 / CARR * 1e6
            for k, v in (("t", t_unix), ("th", th), ("cn0", cn0 if cn0 is not None else np.nan), ("el", g["el"]),
                         ("rd", g["rd"]), ("ur", g["ur"]), ("un", g["un"]), ("tag", tag), ("clk", ck), ("dop", r["dop_rec_hz"]), ("qb", qb)):
                out[k].append(v)
        np.savez(os.path.join(a.out, "live_%s_%s.npz" % (name, a.day)), **{k: np.array(v) for k, v in out.items()})
        tags = sorted(set(out["tag"]))
        print("%s prn %d: %d rows, passes %s" % (name, prn, len(out["t"]), " ".join(tags)))


if __name__ == "__main__":
    main()
