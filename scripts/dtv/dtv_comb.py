#!/usr/bin/env python3
"""DTV states independent of the F-engine comb: which node and GPU hold which channels can change at any F-engine
start (12-08: every GPU but one moved), so a restore never takes a node's own last save on trust. It indexes the
records of every saved state by freq_id, and for a GPU's LIVE channel list (its /status) assembles a state from the
newest record of each channel, with the sidecar entries ("fid:source") of those records. It refuses, naming the
channels, when a live channel has no record or its lag window or source slots differ from the record's.

    dtv_comb.py index [DIR ...]                          # what each saved state holds (default STATES)
    dtv_comb.py plan --nodes cx19,cx27 [--from DIR ...]  # per live GPU: which save each channel would come from

A state file loaded by hand goes through covers() first: the stage matches records by freq_id and leaves a live
channel the file lacks off, without an error.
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
    fids, n_src, _ = read_header(path)
    return fids, n_src


def read_header(path):
    """read_fids(), and the set of freq_ids whose record was subtracting when it was saved (a tripped channel
    saves as not subtracting)."""
    with open(path, "rb") as fh:
        hdr = fh.read(dtv_state.ST_HDR.size)
        magic, version, n_chan, n_inputs, n_lag, lag_min, n_src, _ = (
            dtv_state.ST_HDR.unpack(hdr)
        )
        if magic != dtv_state.ST_MAGIC or n_inputs != NI:
            raise ValueError("%s: not a DTV state file" % path)
        lags = version == dtv_state.ST_VERSION_LAGS
        rs = dtv_state.ST_REC_LAGS if lags else dtv_state.ST_REC
        out, sub = {}, set()
        for _ in range(n_chan):
            r = rs.unpack(fh.read(rs.size))
            fid, lo, nl = (r[0], r[3], r[4]) if lags else (r[0], lag_min, n_lag)
            out[int(fid)] = (int(lo), int(nl))
            if r[2]:
                sub.add(int(fid))
            fh.seek(8 * n_src * NI + 8 * n_src * nl * NI, os.SEEK_CUR)
    return out, int(n_src), sub


def sidecar(path):
    q = path[:-4] + ".json"
    try:
        return json.load(open(q))
    except (OSError, ValueError):
        return {}


HOP_S = 5.12e-6  # one frame seq step = one F-engine sample hop (dtv_steer.Clock)


def save_time(path, sd):
    """Unix time a save was made: its F-engine start plus its frame seq (seq counts from each start, so it is not
    comparable across starts), else the file time (rsync keeps the node's). None for derived files (a folded copy
    keeps its source's seq under the new start; an assembled restore mixes records): they hold no record of their
    own and are left out of the index."""
    if "folded_from" in sd or "assembled" in sd:
        return None
    if sd.get("frame0_int") and sd.get("seq") is not None:
        return float(sd["frame0_int"]) + float(sd["seq"]) * HOP_S
    return os.path.getmtime(path)


def index(dirs):
    """Every original state file under dirs (<dir>/<node>/st_g<g>_<tag>.bin, any depth below <dir>/<node>), newest
    first: [{path, node, g, tag, t, seq, fids {fid: (lag_min, n_lag)}, n_src, sub {fid subtracting}}], t from
    save_time().
    """
    out = []
    for d in dirs:
        for p in glob.glob(
            os.path.join(d, "*", "**", "st_g[01]_*.bin"), recursive=True
        ):
            sd = sidecar(p)
            t = save_time(p, sd)
            if t is None:
                continue
            try:
                fids, n_src, sub = read_header(p)
            except (OSError, ValueError, struct.error):
                continue
            base = os.path.basename(p)
            rel = os.path.relpath(p, d).split(os.sep)
            out.append(
                dict(
                    path=p,
                    node=rel[0],
                    g=int(base[4]),
                    tag=base[6:-4],
                    t=t,
                    seq=sd.get("seq"),
                    fids=fids,
                    n_src=n_src,
                    sub=sub,
                )
            )
    out.sort(key=lambda e: e["t"], reverse=True)
    return out


def live_channels(status):
    """{freq_id: (lag_min, n_lag, sources)} of a GPU's DTV stage, from its /status."""
    return {
        int(c["freq_id"]): (int(c["lag_min"]), int(c["n_lag"]), int(c["sources"]))
        for c in status.get("channels", [])
    }


def no_live(live):
    """CombError for an empty live list: a /status without channels (node restarting, stage down, an error reply)
    says nothing about what the GPU holds."""
    if not live:
        raise CombError(
            "no live channels: the GPU's /status listed none (node restarting, stage down or an error reply)"
        )


def plan(live, entries):
    """{freq_id: entry} choosing, per live channel, the newest save that holds it with the same lag window and at
    least as many source slots (a load leaves a channel's slots beyond its own off). CombError lists every channel
    without one, or when the live list is empty."""
    no_live(live)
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


def covers(path, live):
    """Raise CombError naming every live channel the state file lacks, or holds with another lag window or fewer
    source slots: a load leaves a channel it lacks off, and refuses a window mismatch. An empty live list is refused.
    """
    no_live(live)
    fids, n_src = read_fids(path)
    bad = []
    for fid, (lo, nl, ns) in sorted(live.items()):
        if fid not in fids:
            bad.append("%d (not in the file)" % fid)
        elif fids[fid] != (lo, nl) or n_src < ns:
            bad.append(
                "%d (file window %s, %d slots; live %s, %d)"
                % (fid, fids[fid], n_src, (lo, nl), ns)
            )
    if bad:
        raise CombError(
            "%s does not cover %d of %d live channel(s): %s"
            % (os.path.basename(path), len(bad), len(live), ", ".join(bad))
        )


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
        seqs.append(e["t"])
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
    side["seq"] = (
        None  # an assembled state has no frame seq of its own; save_time() leaves it out of the index
    )
    side["oldest_record_unix"] = min(seqs) if seqs else None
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
    """Paths that hold the newest record, or the newest subtracting record, of at least one freq_id (never pruned,
    whatever node they sit under): after a trip the newest record saves the channel as off, and the one before it
    is what brings it back."""
    seen, seen_sub, keep = set(), set(), set()
    for e in entries:
        new, new_sub = set(e["fids"]) - seen, e["sub"] - seen_sub
        if new or new_sub:
            keep.add(e["path"])
            seen |= new
            seen_sub |= new_sub
    return keep


def newest_subtracting(fid, live, entries):
    """The newest entry whose record of fid was subtracting, with the live lag window and enough source slots."""
    lo, nl, ns = live[fid]
    return next(
        (
            e
            for e in entries
            if fid in e["sub"] and e["fids"][fid] == (lo, nl) and e["n_src"] >= ns
        ),
        None,
    )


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
                    time.strftime("%m-%dT%H:%M", time.gmtime(e["t"])),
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
