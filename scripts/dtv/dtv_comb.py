#!/usr/bin/env python3
"""DTV states independent of the F-engine comb: which node and GPU hold which channels can change at any F-engine
start (12-08: every GPU but one moved), so a restore never takes a node's own last save on trust. It indexes the
records of every saved state by freq_id, and for a GPU's LIVE channel list (its /status) assembles a state from the
newest record of each channel, with the sidecar entries ("fid:source") of those records. It refuses, naming the
channels, when a live channel has no record or its lag window or source slots differ from the record's.

    dtv_comb.py index [DIR ...]                          # what each saved state holds (default STATES)
    dtv_comb.py plan --nodes cx19,cx27 [--from DIR ...]  # per live GPU: which save each channel would come from
"""
import argparse
import glob
import json
import os
import struct
import sys
import time

import numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gnss")
)
import dtv_state  # noqa: E402

NI = dtv_state.NI


class CombError(Exception):
    """A live channel has no usable saved record."""


def read_fids(path):
    """{freq_id: (lag_min, n_lag)} and n_src of a state file, from its headers only."""
    with open(path, "rb") as fh:
        hdr = fh.read(dtv_state.ST_HDR.size)
        magic, version, n_chan, n_inputs, n_lag, lag_min, n_src, _ = (
            dtv_state.ST_HDR.unpack(hdr)
        )
        if magic != dtv_state.ST_MAGIC or n_inputs != NI:
            raise ValueError("%s: not a DTV state file" % path)
        lags = version == dtv_state.ST_VERSION_LAGS
        rs = dtv_state.ST_REC_LAGS if lags else dtv_state.ST_REC
        out = {}
        for _ in range(n_chan):
            r = rs.unpack(fh.read(rs.size))
            fid, lo, nl = (r[0], r[3], r[4]) if lags else (r[0], lag_min, n_lag)
            out[int(fid)] = (int(lo), int(nl))
            fh.seek(8 * n_src * NI + 8 * n_src * nl * NI, os.SEEK_CUR)
    return out, int(n_src)


def sidecar(path):
    q = path[:-4] + ".json"
    try:
        return json.load(open(q))
    except (OSError, ValueError):
        return {}


def index(dirs):
    """Every state file under dirs (<dir>/<node>/st_g<g>_<tag>.bin, any depth below <dir>/<node>), newest first:
    [{path, node, g, tag, seq, fids {fid: (lag_min, n_lag)}, n_src}]. Recency is the sidecar's frame seq when present
    (comparable across nodes), else the file time scaled to seq units is not attempted: such files sort by mtime
    after every file with a seq."""
    out = []
    for d in dirs:
        for p in glob.glob(
            os.path.join(d, "*", "**", "st_g[01]_*.bin"), recursive=True
        ):
            try:
                fids, n_src = read_fids(p)
            except (OSError, ValueError, struct.error):
                continue
            base = os.path.basename(p)
            rel = os.path.relpath(p, d).split(os.sep)
            sd = sidecar(p)
            out.append(
                dict(
                    path=p,
                    node=rel[0],
                    g=int(base[4]),
                    tag=base[6:-4],
                    seq=sd.get("seq"),
                    mtime=os.path.getmtime(p),
                    fids=fids,
                    n_src=n_src,
                )
            )
    out.sort(
        key=lambda e: (e["seq"] is not None, e["seq"] or 0, e["mtime"]), reverse=True
    )
    return out


def live_channels(status):
    """{freq_id: (lag_min, n_lag, sources)} of a GPU's DTV stage, from its /status."""
    return {
        int(c["freq_id"]): (int(c["lag_min"]), int(c["n_lag"]), int(c["sources"]))
        for c in status.get("channels", [])
    }


def plan(live, entries):
    """{freq_id: entry} choosing, per live channel, the newest save that holds it with the same lag window and at
    least as many source slots (a load leaves a channel's slots beyond its own off). CombError lists every channel
    without one."""
    chosen, missing = {}, []
    for fid, (lo, nl, ns) in sorted(live.items()):
        e = next(
            (e for e in entries if e["fids"].get(fid) == (lo, nl) and e["n_src"] >= ns),
            None,
        )
        if e is None:
            have = [e for e in entries if fid in e["fids"]]
            missing.append(
                "%d (%s)"
                % (
                    fid,
                    (
                        "no saved record"
                        if not have
                        else "saved windows/slots %s, live %s"
                        % (
                            sorted({(e["fids"][fid], e["n_src"]) for e in have}),
                            ((lo, nl), ns),
                        )
                    ),
                )
            )
            continue
        chosen[fid] = e
    if missing:
        raise CombError(
            "no usable saved state for %d channel(s): %s"
            % (len(missing), ", ".join(missing))
        )
    return chosen


def assemble(live, entries, out):
    """Write a state for the live channel list to out (+ its sidecar) from the newest records; return
    {"node:g tag": [freq_ids]}, the provenance to log."""
    chosen = plan(live, entries)
    cache, recs, side = {}, {}, {"anchor": {}, "epochs": {}, "sources": {}}
    seqs, f0s = [], set()
    for fid, e in chosen.items():
        if e["path"] not in cache:
            cache[e["path"]] = (dtv_state.read_state(e["path"]), sidecar(e["path"]))
        st, sd = cache[e["path"]]
        recs[fid] = dict(st["recs"][fid], n_src_file=st["n_src"])
        for k in range(st["n_src"]):
            kk = "%d:%d" % (fid, k)
            for part in ("anchor", "epochs", "sources"):
                if kk in sd.get(part, {}):
                    side[part][kk] = sd[part][kk]
        if e["seq"] is not None:
            seqs.append(e["seq"])
        f0s.add(sd.get("frame0_int"))
    n_src = max(e["n_src"] for e in chosen.values())
    for (
        r
    ) in (
        recs.values()
    ):  # records from saves with fewer slots: the extra slots empty (off on load)
        m = r.pop("n_src_file")
        if m < n_src:
            r["w"] = np.concatenate([r["w"], np.zeros((n_src - m, NI), r["w"].dtype)])
            r["g"] = np.concatenate(
                [r["g"], np.zeros((n_src - m,) + r["g"].shape[1:], r["g"].dtype)]
            )
    dtv_state.write_state(out, dict(n_src=n_src, recs=recs))
    side["seq"] = min(seqs) if seqs else None
    side["frame0_int"] = f0s.pop() if len(f0s) == 1 else None
    side["assembled"] = {
        fid: "%s:%d:%s" % (e["node"], e["g"], e["tag"]) for fid, e in chosen.items()
    }
    with open(out[:-4] + ".json", "w") as fh:
        json.dump(side, fh, indent=1, sort_keys=True)
    prov = {}
    for fid, e in chosen.items():
        prov.setdefault("%s:%d %s" % (e["node"], e["g"], e["tag"]), []).append(fid)
    return prov


def describe(node, g, prov):
    """One log line: where the GPU's channels came from, flagging every save not from the same node and GPU."""
    parts = []
    for src, fids in sorted(prov.items(), key=lambda kv: -len(kv[1])):
        other = not src.startswith("%s:%d " % (node, g))
        parts.append(
            "%d ch from %s%s"
            % (len(fids), src, " (OTHER node/GPU: comb moved)" if other else "")
        )
    return "; ".join(parts)


def keep_newest(entries):
    """Paths that hold the newest record of at least one freq_id (never pruned, whatever node they sit under)."""
    seen, keep = set(), set()
    for e in entries:
        new = set(e["fids"]) - seen
        if new:
            keep.add(e["path"])
            seen |= new
    return keep


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("index")
    p.add_argument("dirs", nargs="*")
    p = sub.add_parser("plan")
    p.add_argument("--nodes", required=True)
    p.add_argument("--from", dest="dirs", action="append")
    a = ap.parse_args()
    import dtv_roll

    dirs = a.dirs or [dtv_roll.STATES]
    entries = index(dirs)
    if a.cmd == "index":
        for e in entries:
            print(
                "%s %s g%d %-14s seq %s: %d ch, residues %s"
                % (
                    time.strftime("%m-%dT%H:%M", time.gmtime(e["mtime"])),
                    e["node"],
                    e["g"],
                    e["tag"],
                    e["seq"],
                    len(e["fids"]),
                    sorted({f % 16 for f in e["fids"]}),
                )
            )
        return
    for n in a.nodes.split(","):
        for g in (0, 1):
            s = dtv_roll.get(n, g)
            if "error" in s:
                print("%s g%d: %s" % (n, g, s["error"]))
                continue
            try:
                ch = plan(live_channels(s), entries)
            except CombError as e:
                print("%s g%d: REFUSED: %s" % (n, g, e))
                continue
            prov = {}
            for fid, e in ch.items():
                prov.setdefault("%s:%d %s" % (e["node"], e["g"], e["tag"]), []).append(
                    fid
                )
            print("%s g%d: %s" % (n, g, describe(n, g, prov)))


if __name__ == "__main__":
    main()
