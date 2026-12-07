#!/usr/bin/env python3
"""Record the symbol decisions of kotekan symbol stages (GnssNavSymbols rows) to disk, for signals
whose messages are not decoded yet.

    gnss_symbol_log.py --source l2p=http://localhost:12048/l2p_symbols --out-dir DIR
    gnss_symbol_log.py --read FILE.sym

Each stage keeps its newest symbols per PRN (1500 for l2p_symbols, 6 s); polled every --poll-s,
the symbols past the last one written are appended. One file per source, PRN and track (the
row's stream_id), DIR/<source>/<YYYYmmdd>/<source>_<prn>_<HHMMSS>.sym, beside a .json holding
t0 (UTC of symbol 0), dt (symbol length, s), and the stage's row fields. The .sym file is
little-endian chunks: int64 first symbol index, uint32 count, then count int16 soft values (the
stage's units: 10 x the decision against the pilot's amplitude). A gap between chunks is symbols
the poll missed. A file closes after --idle-close-s without new symbols at or over --min-snr-db.
"""
import argparse
import datetime
import json
import os
import struct
import sys
import time
import urllib.request

import numpy as np

CHUNK = struct.Struct("<qI")


def get_json(url, timeout=3.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


class Track:
    """One PRN's open file for one stream."""

    def __init__(self, out_dir, source, url, row):
        o = row["nav_obs"]
        self.stream = row["stream_id"]
        self.dt = float(o["br"]) * float(o["rec_dt"])
        self.t0 = float(row["t0"])
        self.next = None
        self.t_new = time.time()
        stamp = datetime.datetime.fromtimestamp(self.t0, datetime.timezone.utc)
        d = os.path.join(out_dir, source, stamp.strftime("%Y%m%d"))
        os.makedirs(d, exist_ok=True)
        base = os.path.join(d, "%s_%d_%s" % (source, row["prn"], stamp.strftime("%H%M%S")))
        self.path = base + ".sym"
        meta = {k: v for k, v in row.items() if k != "nav_obs"}
        meta.update(
            source=source, url=url, t0=self.t0, dt=self.dt, rec_dt=o["rec_dt"], br=o["br"]
        )
        with open(base + ".json", "w") as f:
            json.dump(meta, f, indent=1)
        self.f = open(self.path, "ab")
        self.n = 0

    def add(self, row):
        """Append the row's symbols past the last written; True if any were new."""
        soft = row["nav_obs"]["soft"]
        first = int(row["n_sym"]) - len(soft)
        start = first if self.next is None else max(self.next, first)
        if start >= first + len(soft):
            return False
        vals = np.asarray(soft[start - first :], dtype=np.int16)
        self.f.write(CHUNK.pack(start, len(vals)))
        self.f.write(vals.tobytes())
        self.f.flush()
        self.next = start + len(vals)
        self.n += len(vals)
        self.t_new = time.time()
        return True

    def close(self):
        self.f.close()


def run(a):
    sources = {}
    for spec in a.source:
        name, _, url = spec.partition("=")
        sources[name] = url.rstrip("/")
    tracks = {}
    while True:
        t_poll = time.time()
        for name, url in sources.items():
            try:
                rows = get_json(url + "/get_status")
            except Exception:
                continue
            for row in rows if isinstance(rows, list) else []:
                if not row.get("nav_obs") or not row["nav_obs"].get("soft"):
                    continue
                if float(row.get("snr_db", 0.0)) < a.min_snr_db:
                    continue
                key = (name, row["prn"])
                t = tracks.get(key)
                if t is not None and t.stream != row["stream_id"]:
                    t.close()
                    print("closed %s: %d symbols (new track)" % (t.path, t.n), flush=True)
                    t = None
                if t is None:
                    t = tracks[key] = Track(a.out_dir, name, url, row)
                    print("recording %s" % t.path, flush=True)
                t.add(row)
        for key, t in list(tracks.items()):
            if time.time() - t.t_new > a.idle_close_s:
                t.close()
                print("closed %s: %d symbols" % (t.path, t.n), flush=True)
                del tracks[key]
        time.sleep(max(0.1, a.poll_s - (time.time() - t_poll)))


def load(path):
    """(t, soft): UTC and soft value per symbol, NaN where the poll missed symbols."""
    meta = json.load(open(path[: -len(".sym")] + ".json"))
    buf = open(path, "rb").read()
    chunks, pos = [], 0
    while pos + CHUNK.size <= len(buf):
        i0, n = CHUNK.unpack_from(buf, pos)
        pos += CHUNK.size
        chunks.append((i0, np.frombuffer(buf, "<i2", n, pos)))
        pos += 2 * n
    if not chunks:
        return np.array([]), np.array([])
    lo, hi = chunks[0][0], chunks[-1][0] + len(chunks[-1][1])
    soft = np.full(hi - lo, np.nan)
    for i0, v in chunks:
        soft[i0 - lo : i0 - lo + len(v)] = v
    t = meta["t0"] + (lo + np.arange(hi - lo)) * meta["dt"]
    return t, soft


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--source", action="append", default=[], help="NAME=URL of a symbol stage")
    ap.add_argument("--out-dir")
    ap.add_argument("--poll-s", type=float, default=2.0)
    ap.add_argument("--min-snr-db", type=float, default=8.0)
    ap.add_argument("--idle-close-s", type=float, default=60.0)
    ap.add_argument("--read", help="summarise one .sym file")
    a = ap.parse_args()
    if a.read:
        t, soft = load(a.read)
        ok = np.isfinite(soft)
        print(
            "%s: %d symbols over %.1f s, %d missed; '-' fraction %.3f; median |soft| %.1f"
            % (a.read, ok.sum(), t[-1] - t[0] if len(t) else 0, (~ok).sum(),
               (soft[ok] < 0).mean() if ok.any() else 0, np.median(np.abs(soft[ok])) if ok.any() else 0)
        )
        return
    if not a.source or not a.out_dir:
        sys.exit("--source and --out-dir are needed")
    run(a)


if __name__ == "__main__":
    main()
