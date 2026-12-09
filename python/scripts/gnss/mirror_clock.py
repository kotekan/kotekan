#!/usr/bin/env python3
"""The GPS time of the receiver's sample 0, from its clock solution, posted to GnssMirrorBand.

Each obs-log row carries a satellite's code residual: measured range less the model range at the
configured site, at the row's host-labelled time. Their common part is the receiver clock, c
times how late the labels are. With the site fixed, the satellites of one chain average to it,
and the GPS time of sample 0 is frame0 (UTC) less that, in GPS seconds:

    gpst0_ns = frame0_nano - GPS epoch + (GPS - UTC) - clock

The clock comes from --chain (GPS L2C by default: the mirror's own band and front-end delay, and
a 20 ms code, so the host clock need only be within 10 ms). --check-chain's clock (L5, a 1 ms
code) is compared modulo its code period: the two differ by the inter-frequency bias, a few ns.
Every --every-s the last --window-s of rows go in, none from before --unit (the receiver)
last started, whose clock was another: each satellite's median residual, the satellites
trimmed at --trim-m from their median and averaged. With fewer than --min-sats, or a
clock over 5 ms (the code could be wrapped), nothing is posted.

    mirror_clock.py [--rest URL] [--band NAME] [--grid-offset-ns NS] [--once] [--dry-run]
"""

import argparse
import datetime
import glob
import json
import os
import statistics
import subprocess
import time
import urllib.request

C = 299792458.0
GPS_EPOCH_UNIX_S = 315964800
GPS_UTC_S = 18


def get(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return json.load(r)


def post(url, body):
    req = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    urllib.request.urlopen(req, timeout=5).read()


def tail_rows(path, t_min, nbytes=4 * 1024 * 1024):
    """The rows of a JSONL obs log at or after host-labelled time t_min."""
    rows = []
    try:
        size = os.path.getsize(path)
        with open(path) as f:
            f.seek(max(0, size - nbytes))
            f.readline()
            for line in f:
                if not line.startswith('{"t":'):
                    continue
                try:
                    if float(line[5 : line.index(",", 5)]) < t_min:
                        continue
                    rows.append(json.loads(line))
                except ValueError:
                    continue
    except OSError:
        pass
    return rows


def started(unit):
    """When the systemd user unit last started, Unix s, or 0."""
    out = subprocess.run(
        ["systemctl", "--user", "show", unit, "--timestamp=unix"]
        + ["-p", "ActiveEnterTimestamp", "--value"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    return float(out[1:]) if out.startswith("@") else 0.0


def chain_clock(obs_dir, chain, window_s, trim_m, t_start):
    """(clock in m, its 1-sigma in m, satellites, code period in m) for one chain from rows
    after t_start, or None."""
    now = time.time()
    paths = sorted(glob.glob(os.path.join(obs_dir, chain + "_*.jsonl")))[-2:]
    rows = []
    for p in paths:
        if os.path.getmtime(p) > now - 2 * window_s:
            rows += tail_rows(p, max(now - window_s - 5, t_start))
    if not rows:
        return None
    t1 = max(r["t"] for r in rows)
    per_sat, period_m = {}, None
    for r in rows:
        if r["t"] < t1 - window_s or r.get("code_resid_m") is None:
            continue
        if r.get("noise_probe") or r.get("fleet_present") is False:
            continue
        if r.get("code_resid_sign") != "meas-model":
            continue
        per_sat.setdefault(r["prn"], []).append(float(r["code_resid_m"]))
        if r.get("code_len") and r.get("chip_rate_hz"):
            period_m = r["code_len"] / r["chip_rate_hz"] * C
    if not per_sat or period_m is None:
        return None
    meds = {p: statistics.median(v) for p, v in per_sat.items()}
    # Unwrap onto the median satellite's code period, then trim.
    m0 = statistics.median(meds.values())
    vals = [
        m0 + (v - m0 + period_m / 2) % period_m - period_m / 2 for v in meds.values()
    ]
    m1 = statistics.median(vals)
    kept = [v for v in vals if abs(v - m1) <= trim_m]
    if len(kept) < 2:
        return None
    sd = statistics.stdev(kept)
    return statistics.fmean(kept), sd / len(kept) ** 0.5, len(kept), period_m


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rest", default="http://localhost:12048")
    ap.add_argument("--band", default="mirror/band")
    ap.add_argument(
        "--obs-dir",
        default=os.environ.get("GNSS_OBS_DIR", "/home/lwlab/gnss/bladerf/obs"),
    )
    ap.add_argument("--chain", default="gps_l2c")
    ap.add_argument("--check-chain", default="gps_l5")
    ap.add_argument("--window-s", type=float, default=30.0)
    ap.add_argument("--every-s", type=float, default=10.0)
    ap.add_argument("--trim-m", type=float, default=60.0)
    ap.add_argument("--min-sats", type=int, default=4)
    ap.add_argument("--unit", default="gnss-kotekan", help="the receiver's systemd user unit")
    ap.add_argument("--settle-s", type=float, default=20.0, help="rows ignored after a start")
    ap.add_argument(
        "--grid-offset-ns",
        type=int,
        help="also set GnssMirrorBand's grid_offset_ns (CHORD: (frame0 GPS ns + its "
        "receiver clock) mod 5120)",
    )
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print, post nothing")
    a = ap.parse_args()

    last = None
    while True:
        try:
            frame0_nano = int(get(a.rest + "/config")["gps_time"]["frame0_nano"])
        except (OSError, KeyError, ValueError) as e:
            print("config:", e)
            time.sleep(a.every_s)
            continue
        t_start = started(a.unit) + a.settle_s
        clk = chain_clock(a.obs_dir, a.chain, a.window_s, a.trim_m, t_start)
        chk = chain_clock(a.obs_dir, a.check_chain, a.window_s, a.trim_m, t_start)
        stamp = time.strftime("%H:%M:%SZ", time.gmtime())
        if clk is None or clk[2] < a.min_sats or abs(clk[0] / C) > 5e-3:
            print(stamp, a.chain, "no clock:", clk)
        else:
            clock_m, sig_m, n, _ = clk
            clock_ns = round(clock_m / C * 1e9)
            g = frame0_nano - (GPS_EPOCH_UNIX_S - GPS_UTC_S) * 10**9 - clock_ns
            line = "%s %s clock %+.4f us +- %.1f ns (%d sats) gpst0_ns %d" % (
                stamp,
                a.chain,
                clock_m / C * 1e6,
                sig_m / C * 1e9,
                n,
                g,
            )
            if last is not None:
                line += " (%+d ns)" % (g - last)
            if chk is not None:
                p = chk[3]
                d = (clk[0] - chk[0] + p / 2) % p - p / 2
                line += " | %s %+.1f ns (%d sats)" % (
                    a.check_chain,
                    d / C * 1e9,
                    chk[2],
                )
            print(line, flush=True)
            if not a.dry_run:
                body = {"gpst0_ns": g}
                if a.grid_offset_ns is not None:
                    body["grid_offset_ns"] = a.grid_offset_ns
                try:
                    post(a.rest + "/" + a.band + "/set_clock", body)
                    last = g
                except OSError as e:
                    print("set_clock:", e)
        if a.once:
            break
        time.sleep(a.every_s)


if __name__ == "__main__":
    main()
