#!/usr/bin/env python3
"""A test receiver for the mirror streams: GnssMirrorSend's MIRR records and mirror_phase.py's
MPHS records, each on its own port, checked and timed.

For MIRR it checks each record's layout, that its first sample follows on from the last
record's, and its scales; for MPHS, the layout and each model's time. Every --every-s it prints
per stream the records, rate, gaps and lag: arrival (host UTC as GPS time) less the GPS time of
the record's last sample (MIRR) or of the model (MPHS). --dump-s writes the first that many
seconds of MIRR records, as received, to --dump.

    mirror_sink.py [--mirr-port 12090] [--mphs-port 12091] [--dump FILE --dump-s S]
"""

import argparse
import socket
import struct
import threading
import time

import numpy as np

GPS_EPOCH_UNIX_S = 315964800
GPS_UTC_S = 18
MIRR_HEAD = struct.Struct("<IHHIqqiHHId")
MIRR_MAGIC = 0x5252494D
MPHS = struct.Struct("<IIHHIBBHIqqiqddddff")
MPHS_MAGIC = 0x5348504D
PERIOD_NS = 5120


def now_gps():
    return time.time() - GPS_EPOCH_UNIX_S + GPS_UTC_S


def read_exact(conn, n):
    buf = bytearray()
    while len(buf) < n:
        b = conn.recv(n - len(buf))
        if not b:
            raise EOFError
        buf += b
    return bytes(buf)


class Stats(object):
    def __init__(self, name):
        self.name, self.lock = name, threading.Lock()
        self.reset()

    def reset(self):
        self.n = self.bytes = self.gaps = self.bad = 0
        self.lag = []
        self.note = ""

    def line(self, dt):
        with self.lock:
            lag = np.array(self.lag) if self.lag else np.array([np.nan])
            fmt = "%s: %d rec %.2f MB/s gaps %d bad %d lag p50 %.3f p99 %.3f max %.3f s %s"
            s = fmt % (
                self.name,
                self.n,
                self.bytes / dt / 1e6,
                self.gaps,
                self.bad,
                np.nanmedian(lag),
                np.nanpercentile(lag, 99),
                np.nanmax(lag),
                self.note,
            )
            self.reset()
        return s


def serve(port, handler, stats):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(1)
    while True:
        conn, _ = srv.accept()
        print("%s: connected" % stats.name, flush=True)
        state = {}
        try:
            while True:
                n = struct.unpack("<I", read_exact(conn, 4))[0]
                rec = read_exact(conn, n)
                t = now_gps()
                handler(rec, t, stats, state)
        except EOFError:
            print("%s: closed" % stats.name, flush=True)
        conn.close()


def mirr(rec, t, stats, state, dump=None):
    magic, ver, flags, seq, gpst_s, sample0, off, f0, n_chan, n_samp, t_out = (
        MIRR_HEAD.unpack_from(rec)
    )
    chan_bytes = (n_samp + 1) // 2
    ok = (
        magic == MIRR_MAGIC
        and ver == 1
        and gpst_s % 2 == 0
        and 0 <= off < PERIOD_NS
        and len(rec) == MIRR_HEAD.size + 4 * n_chan + n_chan * chan_bytes
    )
    first = gpst_s * 10**9 + sample0 * PERIOD_NS + off
    with stats.lock:
        stats.n += 1
        stats.bytes += len(rec) + 4
        stats.bad += not ok
        if "next" in state and first != state["next"]:
            stats.gaps += 1
        if "seq" in state and seq != state["seq"] + 1:
            stats.gaps += 1
        stats.lag.append(t - (first + (n_samp - 1) * PERIOD_NS) * 1e-9)
        scales = np.frombuffer(rec, "<f4", n_chan, MIRR_HEAD.size)
        stats.note = "chan %d-%d x %d, offset %d ns, scale %.2f-%.2f" % (
            f0,
            f0 + n_chan - 1,
            n_samp,
            off,
            scales.min(),
            scales.max(),
        )
    state["next"], state["seq"] = first + n_samp * PERIOD_NS, seq
    if dump is not None:
        if dump["until"] is None:
            dump["until"] = t + dump["s"]
        if t < dump["until"]:
            dump["fh"].write(struct.pack("<I", len(rec)) + rec)
            dump["fh"].flush()


def mphs(rec, t, stats, state):
    f = MPHS.unpack(struct.pack("<I", len(rec)) + rec)
    magic, ver, seq, prn = f[1], f[2], f[4], f[7]
    with stats.lock:
        stats.n += 1
        stats.bytes += len(rec) + 4
        stats.bad += magic != MPHS_MAGIC or ver != 1 or len(rec) != MPHS.size - 4
        if "seq" in state and seq != state["seq"] + 1:
            stats.gaps += 1
        if prn:
            gpst_s, sample0, off = f[9], f[10], f[11]
            stats.lag.append(t - (gpst_s * 10**9 + sample0 * PERIOD_NS + off) * 1e-9)
            state.setdefault("prns", set()).add(prn)
        stats.note = "prns %s" % sorted(state.get("prns", ()))
    state["seq"] = seq


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mirr-port", type=int, default=12090)
    ap.add_argument("--mphs-port", type=int, default=12091)
    ap.add_argument("--every-s", type=float, default=5.0)
    ap.add_argument("--dump", default="")
    ap.add_argument("--dump-s", type=float, default=0.0)
    a = ap.parse_args()

    dump = None
    if a.dump and a.dump_s > 0:
        dump = {"fh": open(a.dump, "wb"), "s": a.dump_s, "until": None}
    sm, sp = Stats("MIRR"), Stats("MPHS")
    threading.Thread(
        target=serve,
        args=(a.mirr_port, lambda r, t, s, st: mirr(r, t, s, st, dump), sm),
        daemon=True,
    ).start()
    threading.Thread(target=serve, args=(a.mphs_port, mphs, sp), daemon=True).start()
    while True:
        time.sleep(a.every_s)
        stamp = time.strftime("%H:%M:%SZ", time.gmtime())
        print(stamp, sm.line(a.every_s), flush=True)
        print(stamp, sp.line(a.every_s), flush=True)


if __name__ == "__main__":
    main()
