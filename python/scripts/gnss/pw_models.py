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
  carrier  The fleet ADR's Doppler phase (fadr_dop_cycles at fadr_hop, its arc fadr_hop0) plus
           the LO synthesizer's correction (gnssLoSynth.hpp), which it leaves out, fit with a
           quadratic over the last --fit-s seconds of the arc and evaluated at the code's
           sample. The stage keeps its wipe continuous and takes the rate: over 4 s the fit's
           rate wandered by up to ~1 Hz from second to second, which turns the dumps' axis;
           over 20 s it holds to a few hundredths. The combiner's adr_cycles walks by cycles a
           second on some satellites (fleetadr.py), which no fit holds.

The carrier is used once the arc has held --lock-s with sigma_phi at most --max-sigma-phi.
Until then, or once either fails, the satellite takes the orbit's carrier below with L2C's
code: on a setting satellite L2C's arc can break every few seconds while P(Y) is still strong.

The --orbit-prns satellites (default "auto": those without L2C, Block IIR, from
prnmap.signal_incapable_prns), and any other above --orbit-mask-deg without a usable L2C
record, get models from the broadcast orbit and clock, at the post's sample:

  code     The P chip the satellite sent: the sample's GPS time (gpst0 as mirror_clock.py
           solves it from --chain's code residuals) less the range and troposphere
           (gnss_ephemeris.predict_all), plus the satellite's clock referred to L2 P(Y).
  carrier  Phase 0: the stage keeps its wipe continuous and its carrier loop takes up the rest.
           The Doppler and its rate are that delay's, from three seconds on one ephemeris (a
           new one steps it), plus the LO synthesizer's correction as above.

    pw_models.py [--rest URL] [--stage NAME] [--broker URL] [--chain NAME] [--period S]
                 [--fit-s S] [--min-snr X] [--range-s S] [--offset-chips C]
                 [--lock-s S] [--max-sigma-phi R] [--orbit-prns LIST|auto]
                 [--orbit-mask-deg D] [--broker-yaml PATH] [--obs-dir DIR] [--unit UNIT]
"""

import argparse
import json
import math
import os
import time
import urllib.request
from fractions import Fraction

import numpy as np

import gnss_brdc_supply
import gnss_ephemeris as ge
import mirror_clock
from gnss_broker import prnmap
from gnss_skytime import site_of

X1_CHIPS = 15345000
WEEK_CHIPS = 403200 * X1_CHIPS
P_CHIP_RATE_HZ = 10.23e6
L2C_SLOT_RATE_HZ = 1.023e6  # CM and CL chips, interleaved
L2C_SLOTS = 2 * 767250  # one CL period, 1.5 s
L2_HZ = 1227.6e6
GPS_EPOCH_UNIX_S = 315964800
GPS_UTC_S = 18
C = 299792458.0
AD9361_FRACN_MODULUS = 8388593


def get(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return json.load(r)


def post(url, body):
    req = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    urllib.request.urlopen(req, timeout=5).read()


def fracn_lo_err_hz(requested_hz, pfd_hz):
    """Actual minus requested LO, Hz, for the AD9361 synthesizer word nearest requested_hz, as
    gnss::fracn_lo_err_hz."""
    m = AD9361_FRACN_MODULUS
    d = 2
    while d <= 128 and requested_hz * d < 6e9:
        d *= 2
    vco = requested_hz * d
    n_int = vco // pfd_hz
    n_frac = (2 * (vco - n_int * pfd_hz) * m + pfd_hz) // (2 * pfd_hz)
    return (pfd_hz * (n_int * m + n_frac) - requested_hz * m * d) / (m * d)


class Geometry(object):
    """kotekan's sample clock and the LO's error, from its config."""

    def __init__(self, rest):
        cfg = get(rest + "/config")
        self.frame0_nano = int(cfg["gps_time"]["frame0_nano"])
        self.frame0_s = self.frame0_nano * 1e-9
        self.fs = float(cfg["sample_rate"])
        self.fft_len = int(cfg["fft_length"])
        # What a carrier not measured against the nominal LO needs added (gnssLoSynth.hpp).
        self.lo_corr_hz = 0.0
        synth = cfg.get("lo_synth")
        if synth:
            src = cfg
            for k in synth["input"].strip("/").split("/"):
                src = src[k]
            self.lo_corr_hz = -fracn_lo_err_hz(
                round(float(src["freq"]) * 1e6), round(float(synth["pfd_hz"]))
            )

    def gps_s(self, s):
        return self.frame0_s + s / self.fs - GPS_EPOCH_UNIX_S + GPS_UTC_S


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
    """One satellite's carrier history over its arc: (sample, Doppler phase with the LO's)."""

    def __init__(self):
        self.arc = None
        self.good = None
        self.s_ref = None
        self.hist = []

    def add(self, geo, arc, s, dop_cycles, keep_s):
        if arc != self.arc:
            self.arc, self.s_ref, self.hist = arc, s, []
        if self.hist and s <= self.hist[-1][0]:
            return
        self.hist.append((s, dop_cycles + geo.lo_corr_hz * (s - self.s_ref) / geo.fs))
        while self.hist and s - self.hist[0][0] > keep_s * geo.fs:
            self.hist.pop(0)

    def model(self, geo, s_at):
        """(cycles mod 1, Hz, Hz/s) at sample s_at."""
        s = np.array([h[0] for h in self.hist], dtype=np.int64)
        y = np.array([h[1] for h in self.hist])
        x = (s - s[-1]) / geo.fs
        deg = 2 if len(s) >= 4 and x[0] < -1.0 else 1
        c = np.polyfit(x, y - y[-1], deg)
        xa = (s_at - s[-1]) / geo.fs
        cycles = y[-1] + np.polyval(c, xa)
        hz = float(np.polyval(np.polyder(c), xa))
        hz_per_s = float(2 * c[0]) if deg == 2 else 0.0
        return float(cycles - math.floor(cycles)), hz, hz_per_s


class Orbits(object):
    """Models from the broadcast orbit and clock, for --orbit-prns."""

    def __init__(self, args):
        self.args = args
        if args.orbit_prns == "auto":
            self.prns = prnmap.signal_incapable_prns("GPS_L2C")
        else:
            self.prns = {int(p) for p in args.orbit_prns.split(",") if p}
        self.site = site_of(args.broker_yaml)
        self.eph, self.eph_t = None, 0.0
        self.gpst0_ns, self.clock_t = None, 0.0

    def refresh(self, geo, now):
        """The BRDC every 15 min (the broker's cache, read only) and gpst0 every 30 s, with
        mirror_clock.py's defaults."""
        if now - self.eph_t > 900.0:
            paths = gnss_brdc_supply.cached_brdc()
            if paths:
                self.eph, self.eph_t = ge.parse_rinex_nav(paths), now
        if now - self.clock_t > 30.0:
            self.clock_t = now
            a = self.args
            t_start = mirror_clock.started(a.unit) + 20.0
            clk = mirror_clock.chain_clock(a.obs_dir, a.chain, 30.0, 60.0, t_start)
            if clk is not None and clk[2] >= 4 and abs(clk[0] / C) <= 5e-3:
                self.gpst0_ns = (
                    geo.frame0_nano
                    - (GPS_EPOCH_UNIX_S - GPS_UTC_S) * 10**9
                    - round(clk[0] / C * 1e9)
                )

    def models(self, geo, s, offset_chips):
        t = Fraction(self.gpst0_ns, 10**9) + Fraction(s) / Fraction(round(geo.fs))
        lat, lon, alt = self.site
        # Each satellite's delay, reception less transmission by its clock, and its
        # ephemeris's toe, at t - 2 .. t + 2.
        delay = []
        for dt in (-2, -1, 0, 1, 2):
            tu = float(t) + dt + GPS_EPOCH_UNIX_S - GPS_UTC_S
            sky = ge.predict_all(
                self.eph,
                lat,
                lon,
                alt,
                tu,
                mask_deg=self.args.orbit_mask_deg,
                signal="gps_l2c",  # -gamma TGD: L2 P(Y)'s term exactly
                tropo=True,
                sysc="G",
            )
            delay.append(
                {
                    k[1]: (
                        (v["range_m"] + v["tropo_m"]) / C - v["sat_clk_s"],
                        round(tu - v["toe_age_s"]),
                    )
                    for k, v in sky.items()
                }
            )
        models = []
        for prn, (d0, toe) in delay[2].items():
            # Doppler and rate from three seconds on one ephemeris: a new one steps the delay.
            for w in ((1, 2, 3), (2, 3, 4), (0, 1, 2)):
                if all(delay[k].get(prn, (0, None))[1] == toe for k in w):
                    break
            else:
                continue
            x = np.array(w, dtype=float) - 2.0
            q = np.polyfit(x, [delay[k][prn][0] - d0 for k in w], 2)
            total = (t - Fraction(d0)) * Fraction(round(P_CHIP_RATE_HZ)) + Fraction(
                offset_chips
            )
            week = math.floor(total / WEEK_CHIPS)
            chip = total - week * WEEK_CHIPS
            ci = math.floor(chip)
            models.append(
                {
                    "prn": prn,
                    "sample": s,
                    "week": week,
                    "chip_int": ci,
                    "chip_frac": float(chip - ci),
                    "carrier_cycles": 0.0,
                    "doppler_hz": -L2_HZ * q[1] + geo.lo_corr_hz,
                    "doppler_hz_per_s": -L2_HZ * 2.0 * q[0],
                    "arc": 0,
                }
            )
        return models


def build_models(geo, args, rows, orb, orbit_prns, carriers):
    """The models to post. L2C's code and carrier where its fleet ADR arc has held --lock-s
    with sigma_phi at most --max-sigma-phi and the fit spans --fit-s; L2C's code and the
    orbit's carrier where it has not; the orbit's code and carrier for orbit_prns and for
    every other satellite in orb without a usable L2C record."""
    models = []
    for r in rows:
        prn = int(r.get("prn") or 0)
        if not (1 <= prn <= 32) or prn in orbit_prns or not r.get("prompt_lock"):
            continue
        if (r.get("deep_snr") or 0.0) < args.min_snr or not r.get("rec_hop"):
            continue
        if r.get("cp_rec_chips") is None or r.get("dop_rec_hz") is None:
            continue
        s, week, ci, cf = code_at(geo, r, args.range_s, args.offset_chips)
        c = carriers.setdefault(prn, Carrier())
        held = 0.0
        if r.get("fadr_hop") and r.get("fadr_dop_cycles") is not None:
            s_adr = int(r["fadr_hop"]) * geo.fft_len
            c.add(geo, r["fadr_hop0"], s_adr, float(r["fadr_dop_cycles"]), args.fit_s)
            # Seconds the arc has been unbroken and its phase noise low.
            if (r.get("sigma_phi") or 9.0) > args.max_sigma_phi:
                c.good = None
            elif c.good is None or c.good < int(r["fadr_hop0"]) * geo.fft_len:
                c.good = s_adr
            if c.good is not None:
                held = (s_adr - c.good) / geo.fs
        m = {"prn": prn, "sample": s, "week": week, "chip_int": ci, "chip_frac": cf}
        # A fit over less than --fit-s wanders by up to ~1 Hz (see above).
        span = (c.hist[-1][0] - c.hist[0][0]) / geo.fs if c.hist else 0.0
        if held >= args.lock_s and span >= 0.9 * args.fit_s:
            cyc, hz, hzps = c.model(geo, s)
            m.update(carrier_cycles=cyc, doppler_hz=hz, doppler_hz_per_s=hzps)
            m["arc"] = int(r["fadr_hop0"])
        elif prn in orb:
            o = orb[prn]
            dt = (s - o["sample"]) / geo.fs
            m.update(carrier_cycles=0.0, arc=0)
            m["doppler_hz"] = o["doppler_hz"] + o["doppler_hz_per_s"] * dt
            m["doppler_hz_per_s"] = o["doppler_hz_per_s"]
        else:
            continue
        models.append(m)
    done = {m["prn"] for m in models}
    return models + [o for prn, o in sorted(orb.items()) if prn not in done]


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
    ap.add_argument(
        "--orbit-prns",
        default="auto",
        help="GPS PRNs to model from the broadcast orbit and clock only (comma list, or "
        "auto: those without L2C)",
    )
    ap.add_argument(
        "--lock-s",
        type=float,
        default=30.0,
        help="seconds a fleet ADR arc must hold before its carrier is used",
    )
    ap.add_argument(
        "--max-sigma-phi",
        type=float,
        default=0.5,
        help="most L2C carrier phase noise, rad, for its carrier to be used",
    )
    ap.add_argument(
        "--orbit-mask-deg", type=float, default=10.0, help="least elevation, deg"
    )
    ap.add_argument(
        "--broker-yaml",
        default=os.environ.get(
            "GNSS_SITE_YAML", "/home/lwlab/gnss/bladerf/broker/chains_l5.yaml"
        ),
        help="the site (lat, lon, alt) for the orbit models",
    )
    ap.add_argument(
        "--obs-dir",
        default=os.environ.get("GNSS_OBS_DIR", "/home/lwlab/gnss/bladerf/obs"),
        help="the obs logs the receiver clock is solved from",
    )
    ap.add_argument(
        "--unit", default="gnss-kotekan", help="the receiver's systemd user unit"
    )
    args = ap.parse_args()

    orbits = Orbits(args)
    geo = None
    carriers = {}
    last_log = 0.0
    while True:
        t0 = time.time()
        try:
            if geo is None:
                geo = Geometry(args.rest)
            rows = get("%s/%s/get_status" % (args.broker, args.chain))
            orbits.refresh(geo, t0)
            orb = {}
            if orbits.gpst0_ns is not None and orbits.eph is not None:
                s = round((t0 - geo.frame0_s) * geo.fs)
                orb = {m["prn"]: m for m in orbits.models(geo, s, args.offset_chips)}
            models = build_models(geo, args, rows, orb, orbits.prns, carriers)
            post("%s/%s/set_models" % (args.rest, args.stage), {"models": models})
            if t0 - last_log >= 60.0:
                last_log = t0
                st = get("%s/%s/get_status" % (args.rest, args.stage))
                sats = " ".join(
                    "%d:%s/%.1f/%+.2f/%+.3f"
                    % (
                        x["prn"],
                        x["state"][0],
                        x["cn0_dbhz"],
                        x["offset_chips"],
                        x["carrier_corr_hz"],
                    )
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
