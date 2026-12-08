#!/usr/bin/env python3
"""Read gnssGpuChain frames from a rawFileWrite dump and print each PRN's E/P/L per record.

usage: epl_read.py DUMP N_PRN N_CHAN [--frames A:B] [--prn P]
"""
import argparse
import struct
import sys

import numpy as np

MAX_REC = 16
PRNCTL = np.dtype([("run", "u1"), ("reanchored", "u1"), ("prn", "<u2"), ("job0", "<i4"),
                   ("fcar_report", "<f4"), ("n_owned", "<f4"), ("cp_seed", "<f8"),
                   ("f_nco", "<f8"), ("chan_mask", "<u8"), ("ctrim_hz", "<f8"), ("ang0", "<f8"),
                   ("phi_ddop", "<f8"), ("fcar", "<f8"), ("dcyc", "<f8"), ("rot", "<f4", 8)])
assert PRNCTL.itemsize == 112


def frames(path, n_prn, n_chan):
    off_corr = 48 + 8 * MAX_REC + 112 * MAX_REC * n_prn
    rows = 4 * n_prn * MAX_REC
    size = off_corr + 16 * rows * n_chan + 8 * rows * n_chan
    with open(path, "rb") as f:
        while True:
            h = f.read(4)
            if len(h) < 4:
                return
            f.read(struct.unpack("<I", h)[0])
            b = f.read(size)
            if len(b) < size:
                return
            n_rec, np_, nc, n_jobs, seq0, utc0, rows_spec, lanes, _ = struct.unpack_from(
                "<iiiiqdiiq", b, 0)
            win = np.frombuffer(b, "<i8", MAX_REC, 48)
            ctl = np.frombuffer(b, PRNCTL, MAX_REC * n_prn, 48 + 8 * MAX_REC).reshape(
                MAX_REC, n_prn)
            corr = np.frombuffer(b, "<c16", rows * n_chan, off_corr).reshape(rows, n_chan)
            energy = np.frombuffer(b, "<f8", rows * n_chan, off_corr + 16 * rows * n_chan)
            yield dict(n_rec=n_rec, n_jobs=n_jobs, seq0=seq0, utc0=utc0, win=win, ctl=ctl,
                       corr=corr, energy=energy.reshape(rows, n_chan))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("n_prn", type=int)
    ap.add_argument("n_chan", type=int)
    ap.add_argument("--frames", default="0:1000000")
    ap.add_argument("--prn", type=int)
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.frames.split(":"))
    for i, fr in enumerate(frames(a.dump, a.n_prn, a.n_chan)):
        if not lo <= i < hi:
            continue
        for r in range(fr["n_rec"]):
            for c in fr["ctl"][r]:
                if not c["run"] or (a.prn and c["prn"] != a.prn):
                    continue
                j = c["job0"]
                g = fr["corr"][j:j + 4].sum(axis=1)       # E, P, L, P_HEAD over channels
                e = fr["energy"][j:j + 4].sum(axis=1)
                print(f"f{i:3d} r{r:2d} PRN {c['prn']:3d} re {c['reanchored']} dop {c['fcar_report']:+9.2f}"
                      f" cp {c['cp_seed']:10.3f} |E| {abs(g[0]):9.1f} |P| {abs(g[1]):9.1f}"
                      f" |L| {abs(g[2]):9.1f} argP {np.degrees(np.angle(g[1])):+7.1f}"
                      f" |P|/sqrt(E_P) {abs(g[1]) / np.sqrt(e[1]):7.2f}")
