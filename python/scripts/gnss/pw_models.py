#!/usr/bin/env python3
"""GnssPwDespread's models: each GPS L2C satellite's P code phase and L2 carrier, from the L2C
chain's tracker, posted to the stage's set_models every --period seconds.

For each satellite the broker has in prompt lock with deep_snr at least --min-snr, from its
newest record (the broker's chain status):

  code     The record's generator argument, Doppler and hop (cp_rec_chips, dop_rec_hz,
           rec_hop) give the tracker's CM/CL slot phase at the hop's reference sample,
           rec_hop * fft_len + fft_len - 1, as gnss::ChannelizedReplicaBank::phase_from_arg does
           with comb_mult 2. CL repeats with the X1 epoch, so that sample is at P chip
           10 * slots of an X1 epoch, whose number follows from the sample's GPS time less
           --range-s (good to far better than the 0.75 s it needs). The stage searches
           +-search_chips about it.
  carrier  The combiner's adr_cycles less the stage's mix to the L2 carrier (whole cycles at
           sample 0), fit with a quadratic over the last --fit-s seconds of the arc and
           evaluated at the code's sample. The stage keeps its wipe continuous and takes the
           rate: over 4 s the fit's rate wandered by up to ~1 Hz from second to second, which
           turns the dumps' axis; over 20 s it holds to a few hundredths.

    pw_models.py [--rest URL] [--stage NAME] [--broker URL] [--chain NAME] [--period S]
                 [--fit-s S] [--min-snr X] [--range-s S] [--offset-chips C]
"""

import argparse
import json
import math
import time
import urllib.request
from fractions import Fraction

import numpy as np

X1_CHIPS = 15345000
WEEK_CHIPS = 403200 * X1_CHIPS
P_CHIP_RATE_HZ = 10.23e6
L2C_SLOT_RATE_HZ = 1.023e6  # CM and CL chips, interleaved
L2C_SLOTS = 2 * 767250  # one CL period, 1.5 s
L2_HZ = 1227.6e6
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


class Geometry(object):
    """kotekan's sample clock and the stage's mix, from its config."""

    def __init__(self, rest, stage):
        cfg = get(rest + "/config")
        self.frame0_s = cfg["gps_time"]["frame0_nano"] * 1e-9
        self.fs = float(cfg["sample_rate"])
        self.fft_len = int(cfg["fft_length"])
        st = cfg[stage]
        lo_hz = round(float(st["freq"]) * 1e6)
        carrier_hz = round(float(st.get("carrier_hz", L2_HZ)))
        # The stage's mix per sample, (carrier - LO) / fs in lowest terms.
        self.mix = Fraction(carrier_hz - lo_hz) / Fraction(round(self.fs))

    def gps_s(self, s):
        return self.frame0_s + s / self.fs - GPS_EPOCH_UNIX_S + GPS_UTC_S

    def mix_cycles(self, s):
        """The stage's mix at sample s, mod 1."""
        return Fraction(
            s * self.mix.numerator % self.mix.denominator, self.mix.denominator
        )


def code_at(geo, row, range_s, offset_chips):
    """(sample, week, chip_int, chip_frac): the P chip of the week at the record's reference
    sample."""
    s = int(row["rec_hop"]) * geo.fft_len + geo.fft_len - 1
    dop = float(row["dop_rec_hz"])
    # phase_from_arg: the same double for the slot rate per sample, then the lever exactly.
    cps = L2C_SLOT_RATE_HZ / geo.fs * (1.0 + 1.0 * dop / L2_HZ)
    slots = (2 * Fraction(float(row["cp_rec_chips"])) + s * Fraction(cps)) % L2C_SLOTS
    kc = 10 * slots + Fraction(offset_chips)
    n = round((geo.gps_s(s) - range_s - float(kc) / P_CHIP_RATE_HZ) / 1.5)
    total = n * X1_CHIPS + kc
    week = math.floor(total / WEEK_CHIPS)
    chip = total - week * WEEK_CHIPS
    ci = math.floor(chip)
    return s, week, ci, float(chip - ci)


class Carrier(object):
    """One satellite's carrier history over its arc: (sample, adr less the mix)."""

    def __init__(self):
        self.arc = None
        self.s_ref = None
        self.hist = []

    def add(self, geo, arc, s, adr, keep_s):
        if arc != self.arc:
            self.arc, self.s_ref, self.hist = arc, s, []
        if self.hist and s <= self.hist[-1][0]:
            return
        # adr less the mix since the arc's first sample: continuous over the arc.
        turns = (s - self.s_ref) * geo.mix
        self.hist.append(
            (s, adr - math.floor(turns) - float(turns - math.floor(turns)))
        )
        while self.hist and s - self.hist[0][0] > keep_s * geo.fs:
            self.hist.pop(0)

    def model(self, geo, s_at):
        """(cycles mod 1 against the stage's mix, Hz, Hz/s) at sample s_at."""
        s = np.array([h[0] for h in self.hist], dtype=np.int64)
        y = np.array([h[1] for h in self.hist])
        x = (s - s[-1]) / geo.fs
        deg = 2 if len(s) >= 4 and x[0] < -1.0 else 1
        c = np.polyfit(x, y - y[-1], deg)
        xa = (s_at - s[-1]) / geo.fs
        # The arc's phase at s_at, put on the stage's mix: the mix at the arc's first sample.
        cycles = y[-1] + np.polyval(c, xa) - float(geo.mix_cycles(self.s_ref))
        hz = float(np.polyval(np.polyder(c), xa))
        hz_per_s = float(2 * c[0]) if deg == 2 else 0.0
        return float(cycles - math.floor(cycles)), hz, hz_per_s


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--rest", default="http://localhost:12048", help="kotekan's REST server"
    )
    ap.add_argument("--stage", default="pw_despread", help="the GnssPwDespread stage")
    ap.add_argument("--broker", default="http://127.0.0.1:12060", help="the broker")
    ap.add_argument("--chain", default="gps_l2c", help="the broker's L2C chain")
    ap.add_argument("--period", type=float, default=1.0, help="seconds between posts")
    ap.add_argument(
        "--fit-s", type=float, default=20.0, help="seconds of carrier in each fit"
    )
    ap.add_argument("--min-snr", type=float, default=10.0, help="least deep_snr")
    ap.add_argument(
        "--range-s", type=float, default=0.075, help="a GPS satellite's delay, s"
    )
    ap.add_argument(
        "--offset-chips",
        type=float,
        default=0.0,
        help="added to every code phase, P chips",
    )
    args = ap.parse_args()

    geo = None
    carriers = {}
    last_log = 0.0
    while True:
        t0 = time.time()
        try:
            if geo is None:
                geo = Geometry(args.rest, args.stage)
            rows = get("%s/%s/get_status" % (args.broker, args.chain))
            models = []
            for r in rows:
                prn = int(r.get("prn") or 0)
                if not (1 <= prn <= 32) or not r.get("prompt_lock"):
                    continue
                if (r.get("deep_snr") or 0.0) < args.min_snr:
                    continue
                if not r.get("rec_hop") or r.get("adr_cycles") is None:
                    continue
                if r.get("cp_rec_chips") is None or r.get("dop_rec_hz") is None:
                    continue
                c = carriers.setdefault(prn, Carrier())
                s_rec = int(r["rec_hop"]) * geo.fft_len
                c.add(geo, r.get("adr_arc"), s_rec, float(r["adr_cycles"]), args.fit_s)
                if len(c.hist) < 2:
                    continue
                s, week, ci, cf = code_at(geo, r, args.range_s, args.offset_chips)
                cyc, hz, hzps = c.model(geo, s)
                models.append(
                    {
                        "prn": prn,
                        "sample": s,
                        "week": week,
                        "chip_int": ci,
                        "chip_frac": cf,
                        "carrier_cycles": cyc,
                        "doppler_hz": hz,
                        "doppler_hz_per_s": hzps,
                        "arc": int(r.get("adr_arc") or 0),
                    }
                )
            post("%s/%s/set_models" % (args.rest, args.stage), {"models": models})
            if t0 - last_log >= 60.0:
                last_log = t0
                st = get("%s/%s/get_status" % (args.rest, args.stage))
                sats = " ".join(
                    "%d:%s/%.1f/%+.2f"
                    % (x["prn"], x["state"][0], x["cn0_dbhz"], x["offset_chips"])
                    for x in st.get("satellites", [])
                )
                print(
                    "%s posted %d; sent %d records, lag %.3f s; %s"
                    % (
                        time.strftime("%H:%M:%SZ", time.gmtime(t0)),
                        len(models),
                        st.get("records", 0),
                        st.get("lag_s", -1),
                        sats,
                    ),
                    flush=True,
                )
        except (OSError, ValueError, KeyError) as e:
            print("pw_models: %s" % e, flush=True)
            geo = None
        time.sleep(max(0.0, args.period - (time.time() - t0)))


if __name__ == "__main__":
    main()
