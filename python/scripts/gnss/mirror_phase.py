#!/usr/bin/env python3
"""Carrier-phase models for GnssMirrorCheck, from a tracker's accumulated carrier phase.

Polls a combiner's get_status (each satellite's adr_cycles at utc, relative to the LO), fits
each satellite's phase over the last --fit-s seconds of its current arc with a quadratic, and
posts the fit at the newest record to the check stage's set_phase. --null-hz adds the models of
the --null-prns strongest satellites again as PRN + 1000, their carrier that many Hz off: a
wrong-Doppler null.

Each result the check stage publishes is summarized per satellite and appended to --out:
rho summed over the GPS L2 P(Y) main lobe (carrier +- 10.23 MHz, the L2C lobe +- 1.023 MHz
left out), and its S/N against rho's noise per channel, 1 / sqrt(samples).

    mirror_phase.py [--combiner URL] [--check URL] [--out FILE]
"""

import argparse
import json
import time
import urllib.request

import numpy as np

CARRIER_HZ = 1227.6e6
CHANNEL_HZ = 195312.5
P_LOBE_HZ = 10.23e6
L2C_LOBE_HZ = 1.023e6


def get(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return json.load(r)


def post(url, body):
    req = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    urllib.request.urlopen(req, timeout=5).read()


def fit(hist):
    """(utc, cycles, hz, hz_per_s) at the newest sample of hist [(utc, adr)]."""
    t = np.array([h[0] for h in hist])
    y = np.array([h[1] for h in hist])
    t0, y0 = t[-1], y[-1]
    c = np.polyfit(t - t0, y - y0, 2)
    return t0, y0 + c[2], c[1], 2 * c[0]


def summarize(status):
    """{prn: (frames, rho sum, S/N)} over the P(Y) main lobe without the L2C lobe."""
    if not status or "prns" not in status:
        return {}
    samples_per_frame = status["samples_per_frame"]
    out = {}
    for row in status["prns"]:
        rho = np.array([complex(*r) for r in row["rho"]])
        f = (status["min_freq_id"] + np.arange(len(rho))) * CHANNEL_HZ - CARRIER_HZ
        lobe = (np.abs(f) < P_LOBE_HZ) & (np.abs(f) > L2C_LOBE_HZ)
        noise = 1 / np.sqrt(row["frames"] * samples_per_frame)
        s = rho[lobe].sum()
        out[row["prn"]] = (row["frames"], s, s.real / (noise * np.sqrt(lobe.sum())))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--combiner", default="http://localhost:12048/l2c_combine/get_status"
    )
    ap.add_argument("--check", default="http://localhost:12048/mirror/check")
    ap.add_argument("--fit-s", type=float, default=2.0)
    ap.add_argument("--min-snr", type=float, default=10.0, help="combiner amp_snr")
    ap.add_argument("--null-hz", type=float, default=50.0)
    ap.add_argument("--null-prns", type=int, default=2)
    ap.add_argument("--poll-s", type=float, default=0.2)
    ap.add_argument("--out", default="mirror_check.jsonl")
    a = ap.parse_args()

    hist, arc, last_utc = {}, {}, None
    while True:
        try:
            rows = get(a.combiner)
        except OSError as e:
            print("combiner:", e)
            time.sleep(1)
            continue
        models = []
        for r in rows:
            p = r.get("prn")
            if r.get("adr_cycles") is None or (r.get("amp_snr") or 0) < a.min_snr:
                hist.pop(p, None)
                arc.pop(p, None)
                continue
            if arc.get(p) != r.get("adr_arc"):
                arc[p], hist[p] = r.get("adr_arc"), []
            h = hist[p]
            if not h or r["utc"] > h[-1][0]:
                h.append((r["utc"], r["adr_cycles"]))
            while h and h[-1][0] - h[0][0] > a.fit_s:
                h.pop(0)
            if len(h) < 5:
                continue
            utc, cycles, hz, rate = fit(h)
            models.append(
                (
                    r["amp_snr"],
                    {
                        "prn": p,
                        "utc": utc,
                        "cycles": cycles,
                        "hz": hz,
                        "hz_per_s": rate,
                    },
                )
            )
        models.sort(key=lambda x: -x[0])
        nulls = [
            dict(m, prn=m["prn"] + 1000, hz=m["hz"] + a.null_hz)
            for _, m in models[: a.null_prns]
        ]
        models = [m for _, m in models] + (nulls if a.null_hz else [])
        if models:
            try:
                post(a.check + "/set_phase", models)
            except OSError as e:
                print("set_phase:", e)
        try:
            status = get(a.check + "/get_status")
        except OSError:
            status = None
        if status and status.get("utc") != last_utc:
            last_utc = status.get("utc")
            summary = summarize(status)
            line = " ".join(
                "%d:%.1f" % (p, sn) for p, (_, _, sn) in sorted(summary.items())
            )
            print(time.strftime("%H:%M:%SZ", time.gmtime(last_utc)), "S/N", line)
            with open(a.out, "a") as fh:
                fh.write(json.dumps(status) + "\n")
        time.sleep(a.poll_s)


if __name__ == "__main__":
    main()
