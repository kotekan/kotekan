#!/usr/bin/env python3
"""Offline checks of dtv_comb (no node is touched).

    test_dtv_comb.py [--keep DIR] [--newcomb DIR] [--configs DIR]

1. the 12-08 comb change replayed: the 16:52Z saves (old comb) assembled for every GPU's channel list in the
   regenerated configs reproduce the hand-relabelled set (states-keep-20261207_1652_newcomb) bit for bit
2. a random permutation of the residues over the 16 GPUs: every channel comes from the save that held it
3. a comb that splits one GPU's channels over two old GPUs: assembled from both, provenance flagged
4. a live channel with no record, and one whose lag window differs: refused, naming the channel
5. keep_newest keeps the newest holder of every channel
7. saves under different F-engine starts rank by absolute time (seq restarts at each start); derived files
   (folded copies, assembled restores) are not indexed
6. dtv_steer's assignment keys: node:gpu:fid:src migrated to fid:src
8. covers: a state file loaded by hand is refused, naming the channels, when it lacks a live channel or holds it with
   another lag window; a save from another comb is refused for all of them; an empty live list is refused (covers and
   plan)
10. a tripped channel (saved as not subtracting): keep_newest keeps the older save that still subtracts it, and
   newest_subtracting takes it from there while the other channels come from the newer save
9. dtv_polstep.pairs: saves either side of an F-engine start pair per freq_id across a comb change (before under one
   node/GPU, after under another); a save too soon after the start is not taken
"""
import argparse
import json
import os
import random
import shutil
import sys
import tempfile

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dtv_comb as C  # noqa: E402
import dtv_state  # noqa: E402  (dtv_comb puts ../gnss on the path)

NODES = ["cx19", "cx27", "cx42", "cx43", "cx44", "cx47", "cx51", "cx52"]
ok_all = True


def check(cond, what):
    global ok_all
    print("%s %s" % ("PASS" if cond else "FAIL", what))
    ok_all &= bool(cond)


def config_live(cfg_dir):
    """{(node, g): {fid: (lag_min, n_lag, sources)}} from the generated configs' cudaDtvSubtract commands."""
    out = {}
    for n in NODES:
        c = yaml.safe_load(open(os.path.join(cfg_dir, "chord_gnss_%s_multi.yaml" % n)))
        for g in (0, 1):
            for cmd in c["run_send_voltage"]["gpu_%d" % g]["commands"]:
                if "dtv_freq_ids" not in cmd:
                    continue
                fids = list(cmd["dtv_freq_ids"])

                def per(v, i):
                    return int(v[i] if isinstance(v, list) else v)

                out[(n, g)] = {
                    int(f): (
                        per(cmd["dtv_lag_min"], i),
                        per(cmd["dtv_n_lag"], i),
                        per(cmd["dtv_sources"], i),
                    )
                    for i, f in enumerate(fids)
                }
    return out


def same_records(a, b):
    sa, sb = dtv_state.read_state(a), dtv_state.read_state(b)
    if set(sa["recs"]) != set(sb["recs"]) or sa["n_src"] != sb["n_src"]:
        return False
    return all(
        np.array_equal(sa["recs"][f][k], sb["recs"][f][k])
        and sa["recs"][f]["subtract"] == sb["recs"][f]["subtract"]
        for f in sa["recs"]
        for k in ("w", "g")
    )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--keep", default="/home/kvand/gnss/builds/dtv-live/states-keep-20261207_1652"
    )
    ap.add_argument(
        "--newcomb",
        default="/home/kvand/gnss/builds/dtv-live/states-keep-20261207_1652_newcomb",
    )
    ap.add_argument("--configs", default="/home/kvand/gnss/kotekan/config/generated")
    a = ap.parse_args()
    entries = C.index([a.keep])
    check(
        len(entries) == 16,
        "index: 16 saves in the old-comb keep set (%d)" % len(entries),
    )
    live = config_live(a.configs)
    check(
        len(live) == 16,
        "16 GPUs with DTV channels in the regenerated configs (%d)" % len(live),
    )
    tmp = tempfile.mkdtemp(prefix="dtv_comb_test_")

    # 1. the real comb change
    n_same = 0
    for (n, g), ch in sorted(live.items()):
        out = os.path.join(tmp, "t1_%s_g%d.bin" % (n, g))
        prov = C.assemble(ch, entries, out)
        ref = os.path.join(a.newcomb, n, "st_g%d_roll165200.bin" % g)
        same = same_records(out, ref)
        sd, sr = json.load(open(out[:-4] + ".json")), json.load(
            open(ref[:-4] + ".json")
        )
        side_same = all(
            sd[p] == {k: v for k, v in sr[p].items() if k in sd[p]}
            and set(sd[p]) == set(sr[p])
            for p in ("anchor", "epochs", "sources")
        )
        n_same += same and side_same and len(prov) == 1
    check(
        n_same == 16,
        "12-08 comb replay: all 16 assembled states equal the hand-relabelled set, records and sidecars (%d/16)"
        % n_same,
    )

    # 2. a random permutation of residues over the GPUs
    rng = random.Random(20261208)
    by_res = {}
    for e in entries:
        by_res[sorted({f % 16 for f in e["fids"]})[0]] = e
    gpus = [(n, g) for n in NODES for g in (0, 1)]
    perm = list(by_res)
    rng.shuffle(perm)
    good = 0
    for (n, g), r in zip(gpus, perm):
        src = by_res[r]
        ch = {f: (lo, nl, 2) for f, (lo, nl) in src["fids"].items()}
        chosen = C.plan(ch, entries)
        good += all(chosen[f]["path"] == src["path"] for f in ch)
    check(
        good == 16,
        "random residue permutation: every channel taken from the save that held it (%d/16 GPUs)"
        % good,
    )
    n0, g0 = gpus[0]
    out = os.path.join(tmp, "t2.bin")
    C.assemble(
        {f: (lo, nl, 2) for f, (lo, nl) in by_res[perm[0]]["fids"].items()},
        entries,
        out,
    )
    check(
        same_records(out, by_res[perm[0]]["path"]),
        "random permutation: the assembled state equals its source save",
    )

    # 3. a split comb: half the channels of residue A and half of residue B on one GPU
    ea, eb = by_res[perm[1]], by_res[perm[2]]
    fa, fb = sorted(ea["fids"])[::2], sorted(eb["fids"])[1::2]
    ch = {f: ea["fids"][f] + (2,) for f in fa}
    ch.update({f: eb["fids"][f] + (2,) for f in fb})
    out = os.path.join(tmp, "t3.bin")
    prov = C.assemble(ch, entries, out)
    st, sa, sb = (
        dtv_state.read_state(out),
        dtv_state.read_state(ea["path"]),
        dtv_state.read_state(eb["path"]),
    )
    rec_ok = all(
        np.array_equal(st["recs"][f]["g"], (sa if f in fa else sb)["recs"][f]["g"])
        for f in ch
    )
    line = C.describe("cx99", 0, prov)
    check(
        len(prov) == 2 and rec_ok and line.count("OTHER") == 2,
        "split comb: %d + %d channels from two saves, records equal, both flagged (%s)"
        % (len(fa), len(fb), line),
    )

    # 4. refusals
    ch_missing = dict(ch)
    ch_missing[9999] = (-16, 64, 2)
    try:
        C.plan(ch_missing, entries)
        check(False, "missing channel refused")
    except C.CombError as e:
        check(
            "9999" in str(e) and "no saved record" in str(e),
            "missing channel refused: %s" % e,
        )
    f1 = fa[0]
    ch_win = {f1: (ch[f1][0] - 2, ch[f1][1], 2)}
    try:
        C.plan(ch_win, entries)
        check(False, "lag window mismatch refused")
    except C.CombError as e:
        check(
            str(f1) in str(e) and "windows" in str(e),
            "lag window mismatch refused: %s" % e,
        )

    # 5. keep_newest: an older save of the same channels is not kept
    newer = os.path.join(tmp, "keepdir", "cx99", "st_g0_roll235959.bin")
    os.makedirs(os.path.dirname(newer))
    src = by_res[perm[0]]["path"]
    import shutil

    shutil.copy(src, newer)
    sd = json.load(open(src[:-4] + ".json"))
    sd["seq"] = (sd.get("seq") or 0) + 10**9
    json.dump(sd, open(newer[:-4] + ".json", "w"))
    ents = C.index([a.keep, os.path.join(tmp, "keepdir")])
    keep = C.keep_newest(ents)
    check(
        newer in keep and src not in keep and len(keep) == 16,
        "keep_newest: the newer copy kept, the older dropped, 16 kept (%d)" % len(keep),
    )

    # 7. ranking across F-engine starts: seq counts from each start, so a later start can have the smaller seq
    d7 = os.path.join(tmp, "starts")
    src = by_res[perm[3]]["path"]
    sd0 = json.load(open(src[:-4] + ".json"))
    made = {}
    for name, f0, seq, extra in (
        ("roll165226", 1796334003, 64129884160, {}),  # 12-07 16:52, old start
        (
            "roll033500",
            1796688125,
            2500000000,
            {},
        ),  # 12-08 03:35, new start, smaller seq
        ("roll165226_f1796688125", 1796688125, 64129884160, {"folded_from": src}),
    ):  # derived
        q = os.path.join(d7, "cx99", "st_g0_%s.bin" % name)
        os.makedirs(os.path.dirname(q), exist_ok=True)
        shutil.copy(src, q)
        json.dump(
            dict(sd0, frame0_int=f0, seq=seq, **extra), open(q[:-4] + ".json", "w")
        )
        made[name] = q
    ents = C.index([d7])
    ch = {f: lw + (2,) for f, lw in by_res[perm[3]]["fids"].items()}
    chosen = C.plan(ch, ents)
    keep = C.keep_newest(ents)
    check(
        len(ents) == 2
        and all(e["path"] == made["roll033500"] for e in chosen.values())
        and keep == {made["roll033500"]},
        "later F-engine start with the smaller seq ranks newest; plan and keep_newest take it; the folded copy is "
        "not indexed (%d indexed, chosen %s)"
        % (len(ents), sorted({os.path.basename(e["path"]) for e in chosen.values()})),
    )

    # 10. a trip: the newer save holds f10 as not subtracting
    d10 = os.path.join(tmp, "trip")
    e10 = by_res[perm[5]]
    sd10 = json.load(open(e10["path"][:-4] + ".json"))
    st10 = dtv_state.read_state(e10["path"])
    f10 = sorted(fid for fid, r in st10["recs"].items() if r["subtract"])[0]
    old10 = os.path.join(d10, "cx99", "st_g0_roll100000.bin")
    new10 = os.path.join(d10, "cx99", "st_g0_roll101000.bin")
    os.makedirs(os.path.dirname(old10))
    dtv_state.write_state(old10, st10)
    st10["recs"][f10]["subtract"] = 0
    dtv_state.write_state(new10, st10)
    for q, seq in ((old10, 10**9), (new10, 2 * 10**9)):
        json.dump(dict(sd10, seq=seq), open(q[:-4] + ".json", "w"))
    ents = C.index([d10])
    ch10 = {f: lw + (2,) for f, lw in e10["fids"].items()}
    by_path = {e["path"]: e for e in ents}
    pick = {f: C.newest_subtracting(f, ch10, ents) for f in ch10}
    check(
        f10 not in by_path[new10]["sub"]
        and f10 in by_path[old10]["sub"]
        and C.keep_newest(ents) == {old10, new10}
        and pick[f10]["path"] == old10
        and all(
            pick[f]["path"] == new10 for f in ch10 if f != f10 and pick[f] is not None
        ),
        "trip: %d read as off in the newer save; keep_newest keeps both; newest_subtracting takes %d from the "
        "older and the rest from the newer" % (f10, f10),
    )

    # 8. covers
    e8 = by_res[perm[4]]
    ch8 = {f: lw + (2,) for f, lw in e8["fids"].items()}
    f8 = sorted(ch8)[0]
    ch_bad = dict(ch8)
    ch_bad[9999] = (-16, 64, 2)
    ch_bad[f8] = (ch8[f8][0] - 2, ch8[f8][1], 2)

    def refusal(path, live):
        try:
            C.covers(path, live)
            return ""
        except C.CombError as e:
            return str(e)

    m_ok, m_bad = refusal(e8["path"], ch8), refusal(e8["path"], ch_bad)
    m_other = refusal(by_res[perm[5]]["path"], ch8)
    m_empty = refusal(e8["path"], {})
    try:
        C.plan({}, entries)
        p_empty = ""
    except C.CombError as e:
        p_empty = str(e)
    check(
        "no live channels" in m_empty and "no live channels" in p_empty,
        "an empty live list (a /status without channels) refused by covers and plan: %s"
        % m_empty,
    )
    check(
        m_ok == ""
        and "9999 (not in the file)" in m_bad
        and "%d (file window" % f8 in m_bad
        and "%d of %d" % (len(ch8), len(ch8)) in m_other,
        "covers: own channels pass; a missing channel and a window mismatch named; another comb's save refused for "
        "all %d (%s)" % (len(ch8), m_bad[:120]),
    )

    # 9. dtv_polstep.pairs across a comb change
    import dtv_polstep

    d9b, d9a = os.path.join(tmp, "p9b"), os.path.join(tmp, "p9a")
    sd8 = json.load(open(e8["path"][:-4] + ".json"))
    f_new = 1796688125
    made = {}
    for name, d, node, g, f0, seq in (
        ("before", d9b, "cx98", 0, 1796334003, 64129884160),  # old start, old comb
        (
            "after",
            d9a,
            "cx99",
            1,
            f_new,
            2500000000,
        ),  # new start, the channels on another GPU
        (
            "early",
            d9a,
            "cx97",
            0,
            f_new,
            10000000,
        ),  # 51 s after the start: not refitted yet
    ):
        q = os.path.join(d, node, "st_g%d_roll%s.bin" % (g, name))
        os.makedirs(os.path.dirname(q), exist_ok=True)
        shutil.copy(e8["path"], q)
        json.dump(dict(sd8, frame0_int=f0, seq=seq), open(q[:-4] + ".json", "w"))
        made[name] = q
    pr = dtv_polstep.pairs(d9b, d9a, f_new, 4e9)
    check(
        pr == [(made["before"], made["after"], sorted(ch8))],
        "dtv_polstep.pairs: one pair across the comb change, cx98 g0 -> cx99 g1, all %d channels; the early save "
        "left out (%s)"
        % (
            len(ch8),
            [(os.path.basename(p), os.path.basename(q), len(f)) for p, q, f in pr],
        ),
    )

    # 6. steering keys
    import dtv_steer

    old = {
        "cx19:0:1844:0": {"anchor_seq": 5, "sat": "MUOS-5"},
        "cx43:1:1844:0": {"anchor_seq": 7, "sat": "MUOS-5"},
        "cx27:1:1848:1": {"anchor_seq": 3, "sat": "MUOS-2"},
        "1849:0": {"anchor_seq": 9, "sat": "MUOS-5"},
    }
    new = dtv_steer.migrate_keys(old)
    check(
        new
        == {
            "1844:0": {"anchor_seq": 7, "sat": "MUOS-5"},
            "1848:1": {"anchor_seq": 3, "sat": "MUOS-2"},
            "1849:0": {"anchor_seq": 9, "sat": "MUOS-5"},
        }
        and dtv_steer.key("cx51", 1, 1844, 0) == "1844:0",
        "steering keys: node:gpu:fid:src -> fid:src, the newest anchor kept on a collision",
    )
    print("ALL PASS" if ok_all else "SOME FAILED")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
