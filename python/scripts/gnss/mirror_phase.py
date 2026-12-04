#!/usr/bin/env python3
"""Carrier-phase models for GnssMirrorCheck, from a tracker's accumulated carrier phase.

Polls a combiner's get_status (each satellite's adr_cycles at utc, relative to the LO), fits
each satellite's phase over the last --fit-s seconds of its current arc with a quadratic, and
posts the fit at the newest record to the check stage's set_phase. Times go in seconds from
sample 0, each utc put back on the tracker's record grid: as an absolute double, utc resolves
only ~0.24 us, a third of a cycle at the 2.6 MHz baseband carrier. --null-hz adds the models
of the --null-prns strongest satellites again as PRN + 1000, their carrier that many Hz off: a
wrong-Doppler null.

Each result the check stage publishes is appended to --out and summarized per satellite: the
magnitude of rho summed over the GPS L2 P(Y) main lobe (carrier +- 10.23 MHz, the L2C lobe
+- 1.023 MHz left out) and over the L2C lobe, each against rho's noise, 1 / sqrt(samples) per
channel (noise alone reads ~1.25). The sum's phase is arbitrary: the ADR's arc starts at 0.

    mirror_phase.py [--rest URL] [--combiner NAME] [--check NAME] [--out FILE]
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


def record_grid(rest):
    """(UTC of sample 0, record length in s) from kotekan's config."""
    cfg = get(rest + "/config")
    rec = int(cfg["hops_per_record"]) * int(cfg["fft_length"])
    return cfg["gps_time"]["frame0_nano"] * 1e-9, rec / float(cfg["sample_rate"])


def fit(hist):
    """(t, cycles, hz, hz_per_s) at the newest sample of hist [(t, adr)]."""
    t = np.array([h[0] for h in hist])
    y = np.array([h[1] for h in hist])
    t0, y0 = t[-1], y[-1]
    c = np.polyfit(t - t0, y - y0, 2)
    return t0, y0 + c[2], c[1], 2 * c[0]


def summarize(status):
    """{prn: (frames, S/N over the P(Y) lobe, S/N over the L2C lobe)}."""
    if not status or "prns" not in status:
        return {}
    out = {}
    for row in status["prns"]:
        rho = np.array([complex(*r) for r in row["rho"]])
        f = (status["min_freq_id"] + np.arange(len(rho))) * CHANNEL_HZ - CARRIER_HZ
        noise = 1 / np.sqrt(row["frames"] * status["samples_per_frame"])
        l2c = np.abs(f) <= L2C_LOBE_HZ
        lobe = (np.abs(f) < P_LOBE_HZ) & ~l2c
        out[row["prn"]] = tuple(
            [row["frames"]]
            + [abs(rho[m].sum()) / (noise * np.sqrt(m.sum())) for m in (lobe, l2c)]
        )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rest", default="http://localhost:12048")
    ap.add_argument("--combiner", default="l2c_combine")
    ap.add_argument("--check", default="mirror/check")
    ap.add_argument("--fit-s", type=float, default=2.0)
    ap.add_argument("--min-snr", type=float, default=10.0, help="combiner amp_snr")
    ap.add_argument("--null-hz", type=float, default=50.0)
    ap.add_argument("--null-prns", type=int, default=2)
    ap.add_argument("--poll-s", type=float, default=0.2)
    ap.add_argument("--out", default="mirror_check.jsonl")
    a = ap.parse_args()

    frame0, rec_s = record_grid(a.rest)
    combiner = a.rest + "/" + a.combiner + "/get_status"
    check = a.rest + "/" + a.check
    hist, arc, last_t = {}, {}, None
    while True:
        try:
            rows = get(combiner)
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
            t = round((r["utc"] - frame0) / rec_s) * rec_s
            if not h or t > h[-1][0]:
                h.append((t, r["adr_cycles"]))
            while h and h[-1][0] - h[0][0] > a.fit_s:
                h.pop(0)
            if len(h) < 5:
                continue
            t, cycles, hz, rate = fit(h)
            m = {"prn": p, "t": t, "cycles": cycles, "hz": hz, "hz_per_s": rate}
            models.append((r["amp_snr"], m))
        models.sort(key=lambda x: -x[0])
        nulls = [
            dict(m, prn=m["prn"] + 1000, hz=m["hz"] + a.null_hz)
            for _, m in models[: a.null_prns]
        ]
        models = [m for _, m in models] + (nulls if a.null_hz else [])
        if models:
            try:
                post(check + "/set_phase", models)
            except OSError as e:
                print("set_phase:", e)
        try:
            status = get(check + "/get_status")
        except OSError:
            status = None
        if status and status.get("t") != last_t:
            last_t = status.get("t")
            line = " ".join(
                "%d:%.1f/%.1f" % (p, sl, sc)
                for p, (_, sl, sc) in sorted(summarize(status).items())
            )
            print(
                time.strftime("%H:%M:%SZ", time.gmtime()),
                "S/N P(Y) lobe/L2C lobe",
                line,
            )
            with open(a.out, "a") as fh:
                fh.write(json.dumps(status) + "\n")
        time.sleep(a.poll_s)


if __name__ == "__main__":
    main()
