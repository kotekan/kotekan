#!/usr/bin/env python3
"""The mirror stream's phase models: each satellite's mirror rotation, in GPS time, from the
fleet ADR's carrier phase.

A satellite's rotation is twice its carrier phase relative to the carrier GnssMirrorBand mirrors
about (gnss::MirrorBand::rotation_cycles): rot = 2 (dop - lo_err_hz t), dop the fleet ADR's
Doppler phase (fadr_dop_cycles, relative to the carrier) and t the sample's time; the LO runs
lo_err_hz off (GnssMirrorBand's get_clock), which dop leaves out. A node turns the mirror sample
at GPS time t into the satellite's template with exp(+i 2 pi rot(t)). The combiner's
adr_cycles walks by cycles a second on some satellites (fleetadr.py), which no fit holds.

Polls the broker's chain status (each satellite's fadr_dop_cycles at sample fadr_hop *
fft_length, its arc fadr_hop0), places each value at its GPS time (GnssMirrorBand's
get_clock), fits the rotation over the last --fit-s seconds of the satellite's arc with a
quadratic, and evaluates it at the channel-sample grid point nearest the newest value:

    {prn, gpst_s, sample0, offset_ns, cycles_int, cycles_frac, hz, hz_per_s, arc_id}

the rotation cycles_int + cycles_frac at GPS time gpst_s s (even) + sample0 channel samples +
offset_ns ns, advancing at hz (about twice the Doppler) changing at hz_per_s. The models go to
--server as MPHS records and to the check stage's set_phase, with --null-hz copies of the
--null-prns strongest satellites (PRN + 1000, their rotation that many Hz off) as nulls there.

MPHS v1, little-endian and packed, 92 bytes, each field at its byte offset: 0 u32 length
(88, excluding itself), 4 u32 magic "MPHS", 8 u16 version, 10 u16 flags (0), 12 u32 seq (per
connection), 16 u8 sys ('G'), 17 u8 sig (1, L2C: the carrier tracked), 18 u16 prn, 20 u32
arc_id, 24 i64 gpst_s, 32 i64 sample0, 40 i32 offset_ns, 44 i64 cycles_int, 52 f64
cycles_frac, 60 f64 hz, 68 f64 hz_per_s, 76 f64 t_out (host UTC sent), 84 f32 fit_rms_cycles,
88 f32 fit_span_s. prn 0 is a heartbeat, sent after 1 s without a model.

Each result the check stage publishes is appended to --out and summarized per satellite: the
magnitude of rho summed over the GPS L2 P(Y) main lobe (carrier +- 10.23 MHz, the L2C lobe
+- 1.023 MHz left out) and over the L2C lobe, each against rho's noise, 1 / sqrt(samples) per
channel (noise alone reads ~1.25).

    mirror_phase.py [--rest URL] [--broker URL] [--chain NAME] [--band NAME] [--check NAME]
                    [--server HOST:PORT] [--out FILE]
"""

import argparse
import json
import socket
import struct
import time
import urllib.request
from fractions import Fraction

import numpy as np

P_LOBE_HZ = 10.23e6
L2C_LOBE_HZ = 1.023e6
MPHS_MAGIC = 0x5348504D
MPHS = struct.Struct("<IIHHIBBHIqqiqddddff")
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
    """Sample index <-> GPS time, and the LO's error, from kotekan's config and the band's
    clock."""

    def __init__(self, rest, band):
        cfg = get(rest + "/config")
        clk = get(rest + "/" + band + "/get_clock")
        if clk.get("gpst0_ns") is None:
            raise RuntimeError("the band has no clock yet (mirror_clock.py)")
        self.fs = Fraction(round(float(cfg["sample_rate"])))
        self.fft_len = int(cfg["fft_length"])
        self.lo_err_hz = float(clk["lo_err_hz"])
        self.gpst0_ns = int(clk["gpst0_ns"])
        self.grid_offset_ns = int(clk["grid_offset_ns"])
        self.period_ns = round(1e9 / float(clk["channel_hz"]))

    def gpst_ns(self, s):
        return self.gpst0_ns + int(Fraction(s) * 10**9 / self.fs)

    def rotation(self, dop, s, s_ref):
        """2 (dop less the LO's error since s_ref)."""
        return 2 * (dop - self.lo_err_hz * (s - s_ref) / float(self.fs))


def predict(hist, geo, s_at):
    """hist's quadratic at input sample s_at."""
    s = np.array([h[0] for h in hist], dtype=np.int64)
    y = np.array([h[1] for h in hist])
    c = np.polyfit((s - s[-1]) / float(geo.fs), y - y[-1], 2)
    return float(y[-1] + np.polyval(c, (s_at - s[-1]) / float(geo.fs)))


def fit(hist, geo):
    """The model at the grid point nearest the newest of hist [(input sample, rot)], with the
    fit's rms."""
    s = np.array([h[0] for h in hist], dtype=np.int64)
    y = np.array([h[1] for h in hist])
    x = (s - s[-1]) / float(geo.fs)
    c = np.polyfit(x, y - y[-1], 2)
    rms = float(np.sqrt(np.mean((np.polyval(c, x) - (y - y[-1])) ** 2)))
    t1 = geo.gpst_ns(int(s[-1]))
    p = geo.period_ns
    t_ref = geo.grid_offset_ns + p * round((t1 - geo.grid_offset_ns) / p)
    xr = (t_ref - t1) * 1e-9
    cycles = y[-1] + np.polyval(c, xr)
    gpst_s = t_ref // 2_000_000_000 * 2
    rem = t_ref - gpst_s * 10**9
    ci = int(np.floor(cycles))
    return {
        "gpst_s": gpst_s,
        "sample0": rem // p,
        "offset_ns": rem % p,
        "cycles_int": ci,
        "cycles_frac": float(cycles - ci),
        "hz": float(2 * c[0] * xr + c[1]),
        "hz_per_s": float(2 * c[0]),
    }, rms


def mphs(seq, m):
    """One MPHS record; m None makes a heartbeat."""
    if m is None:
        fields = (0, 0, 0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, time.time(), 0.0, 0.0)
    else:
        fields = (
            ord("G"),
            1,
            m["prn"],
            m["arc_id"] & 0xFFFFFFFF,
            m["gpst_s"],
            m["sample0"],
            m["offset_ns"],
            m["cycles_int"],
            m["cycles_frac"],
            m["hz"],
            m["hz_per_s"],
            time.time(),
            m["fit_rms_cycles"],
            m["fit_span_s"],
        )
    return MPHS.pack(MPHS.size - 4, MPHS_MAGIC, 1, 0, seq, *fields)


class Stream(object):
    """MPHS records to a TCP server; dropped while it is down, retried every reconnect_s."""

    def __init__(self, hostport, reconnect_s=5.0):
        host, port = hostport.rsplit(":", 1)
        self.addr = (host, int(port))
        self.reconnect_s = reconnect_s
        self.sock, self.seq, self.t_retry, self.t_last = None, 0, 0.0, 0.0
        self.sent = self.dropped = 0

    def send(self, models):
        now = time.time()
        if self.sock is None and now >= self.t_retry:
            try:
                self.sock = socket.create_connection(self.addr, timeout=0.25)
                self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self.seq = 0
                print("server: connected to %s:%d" % self.addr)
            except OSError as e:
                print("server:", e)
                self.t_retry = now + self.reconnect_s
        if self.sock is None:
            self.dropped += len(models)
            return
        if not models and now - self.t_last < 1.0:
            return
        try:
            for m in models or [None]:
                self.sock.sendall(mphs(self.seq, m))
                self.seq += 1
            self.sent += len(models)
            self.t_last = now
        except OSError as e:
            print("server: send failed (%s); reconnecting" % e)
            self.sock.close()
            self.sock, self.t_retry = None, now + self.reconnect_s


def summarize(status):
    """{prn: (frames, S/N over the P(Y) lobe, S/N over the L2C lobe)}."""
    if not status or "prns" not in status:
        return {}
    out = {}
    for row in status["prns"]:
        rho = np.array([complex(*r) for r in row["rho"]])
        f = (status["min_freq_id"] + np.arange(len(rho))) * 195312.5 - 1227.6e6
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
    ap.add_argument("--broker", default="http://127.0.0.1:12060")
    ap.add_argument("--chain", default="gps_l2c", help="the broker's L2C chain")
    ap.add_argument("--band", default="mirror/band")
    ap.add_argument("--check", default="mirror/check", help="'' for none")
    ap.add_argument("--server", default="", help="HOST:PORT of the MPHS receiver")
    ap.add_argument("--fit-s", type=float, default=20.0)
    ap.add_argument("--min-snr", type=float, default=10.0, help="least deep_snr")
    ap.add_argument("--null-hz", type=float, default=50.0)
    ap.add_argument("--null-prns", type=int, default=2)
    ap.add_argument("--poll-s", type=float, default=0.2)
    ap.add_argument("--out", default="mirror_check.jsonl")
    a = ap.parse_args()

    geo, t_geo = None, 0.0
    stream = Stream(a.server) if a.server else None
    chain = a.broker + "/" + a.chain + "/get_status"
    hist, arc, last_t = {}, {}, None
    while True:
        if time.time() - t_geo > 10:
            try:
                geo, t_geo = Geometry(a.rest, a.band), time.time()
            except (OSError, RuntimeError, KeyError) as e:
                print("geometry:", e)
                time.sleep(1)
                continue
        try:
            rows = get(chain)
        except OSError as e:
            print("broker:", e)
            time.sleep(1)
            continue
        models = []
        for r in rows:
            p = r.get("prn")
            if (
                r.get("fadr_dop_cycles") is None
                or not r.get("fadr_hop")
                or (r.get("deep_snr") or 0) < a.min_snr
            ):
                hist.pop(p, None)
                arc.pop(p, None)
                continue
            s = int(r["fadr_hop"]) * geo.fft_len
            dop = float(r["fadr_dop_cycles"])
            h = hist.get(p)
            if arc.get(p, (None,))[0] != r["fadr_hop0"]:
                # The fleet ADR restarts its arc at every break; within --fit-s of the last
                # value the rotation carries on from the fit, so the model's arc holds.
                if h and len(h) >= 5 and (s - h[-1][0]) / float(geo.fs) < a.fit_s:
                    s_ref, arc_id = arc[p][1], arc[p][3]
                    off = predict(h, geo, s) - geo.rotation(dop, s, s_ref)
                    arc[p] = [r["fadr_hop0"], s_ref, off, arc_id]
                else:
                    arc[p] = [r["fadr_hop0"], s, 0.0, int(r["fadr_hop0"]) % 2**32]
                    hist[p] = h = []
            if not h or s > h[-1][0]:
                h.append((s, geo.rotation(dop, s, arc[p][1]) + arc[p][2]))
            while h and (h[-1][0] - h[0][0]) / float(geo.fs) > a.fit_s:
                h.pop(0)
            if len(h) < 5:
                continue
            m, rms = fit(h, geo)
            m.update(
                prn=p,
                arc_id=arc[p][3],
                fit_rms_cycles=rms,
                fit_span_s=(h[-1][0] - h[0][0]) / float(geo.fs),
            )
            models.append((r["deep_snr"], m))
        models.sort(key=lambda x: -x[0])
        models = [m for _, m in models]
        if stream:
            stream.send(models)
        if a.check and models:
            nulls = [
                dict(m, prn=m["prn"] + 1000, hz=m["hz"] + a.null_hz)
                for m in models[: a.null_prns]
            ]
            try:
                post(
                    a.rest + "/" + a.check + "/set_phase",
                    models + (nulls if a.null_hz else []),
                )
            except OSError as e:
                print("set_phase:", e)
            try:
                status = get(a.rest + "/" + a.check + "/get_status")
            except OSError:
                status = None
            if status and status.get("gpst_ns") != last_t:
                last_t = status.get("gpst_ns")
                line = " ".join(
                    "%d:%.1f/%.1f" % (p, sl, sc)
                    for p, (_, sl, sc) in sorted(summarize(status).items())
                )
                stamp = time.strftime("%H:%M:%SZ", time.gmtime())
                print(stamp, "S/N P(Y)/L2C lobe", line)
                with open(a.out, "a") as fh:
                    fh.write(json.dumps(status) + "\n")
        time.sleep(a.poll_s)


if __name__ == "__main__":
    main()
