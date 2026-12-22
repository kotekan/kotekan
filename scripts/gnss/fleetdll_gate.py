#!/usr/bin/env python3
"""Gate: do the C++ fleet folds agree with the Python ones?

Builds fixtures of telemetry frames, hands the same bytes to both arms, and compares what they
make of them. First the discriminator, for every PRN:

    Python:  gnss_broker.telem.TelemFrame -> TelemClient._store_frame -> combdll.fleet_dll_comb
    C++:     scripts/gnss/fleetdll  ->  gnss::FleetDll  (lib/stages/gnss/gnssFleetDll.hpp)

and then the coherent estimate (the COH legs, on a fixture of their own):

    Python:  TelemClient.coherent_source -> fleet.fleet_coherent
    C++:     scripts/gnss/fleetdll --coherent  ->  gnss::FleetCoherentRing, gnss::fleet_coherent

Neither arm is a model of the other: both are the shipped code. The Python side goes through
the real client ring (so `windows(lag=1)` and the eviction policy are exercised, not
reimplemented), and the C++ side is the same header GnssFleetTrim runs in production. Further
legs compare the per-PRN and per-channel taps, the per-record series and the integrator's trim
series, and check xcoh, the C++ arm's late-frame drop, taps_win != n_win, the trim store and
the absolute floor.

Bytes, not numbers: a defect in the convention between two components (what a number means,
what it is reduced modulo, which epoch it references) is invisible to a test of either alone.
A fixture of floats handed to two parsers tests the parsers; a fixture of bytes tests the
contract.

    ./fleetdll_gate.py                 # build, run both arms, compare
    ./fleetdll_gate.py --self-test     # also prove the comparison can fail (see below)
    ./fleetdll_gate.py --keep DIR      # leave the fixture and both answers behind
    ./fleetdll_gate.py --legs coherent # only the coherent estimate's legs (or: fold)

The reference is gnss-broker's Python. Run the gate from a gnss-broker checkout with KOTEKAN_SRC
naming the kotekan tree under test; it prints the telem.py it imported and refuses another
tree's.

The gate must be able to fail. For the coherent legs --self-test changes the C++ arm's input
alone, one thing at a time, and requires the leg that covers it to fail. For the others it perturbs one channel's early tap in one record
(x1.01 + 1.0) and requires both arms to still agree with each other while differing from the
clean answer, then moves one sender's REC_PHI0 and requires the lobe power to move.

The coherence unit is the lobe, never the sender. Each sender's rows carry REC_PHI0, the
per-sender phase reference the assembler applied, and the fixture writes a different one per
sender, record and PRN, rotating that sender's comb by exp(-i*phi0) so that only the rotation
by exp(+i*phi0) recovers the common reference. An arm that dropped the rotation, or formed a
power per sender before adding, gives a different lobe power here. Absolute freq_ids are
disjoint per sender (stride 8, offset by the sender index) except one deliberate duplicate, so
the per-channel table's duplicate handling is exercised too.

The fixture is large enough for the shapes a bug hides in (row compaction, instances with
different channel counts, a PRN below min_instances), which do not appear at three PRNs.
"""
import argparse
import cmath
import collections
import contextlib
import inspect
import io
import json
import math
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
import tomllib
from typing import NamedTuple, Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "..", "python", "scripts", "gnss"))

import kotekan_src  # noqa: E402
from gnss_broker import combdll, fleet, telem, transport  # noqa: E402


# ---------------------------------------------------------------------------------------------
# The fixture. Built from the same struct the broker parses with (telem._HDR), so a layout
# drift fails here as a struct error rather than as quietly wrong numbers.
# ---------------------------------------------------------------------------------------------

N_REC = 4  # records per frame, as in production
N_PRN = 16  # rows per record (production chains carry ~31)
HOPS_PER_RECORD = 2048
FFT_LEN = 16384
SPACING = 0.5  # E/L spacing, chips

#: (instance, n_chan). Instances carry different channel counts on purpose: n_chan is a
#: per-sender header field, and a consumer that assumes one value reads the next row's floats.
INSTANCES = [
    ("cx19.0", 7),
    ("cx19.1", 6),
    ("cx27.0", 7),
    ("cx27.1", 8),
    ("cx42.0", 7),
    ("cx42.1", 6),
]

#: The freq_id one sender carries that another also does. A freq_id is absolute and belongs to
#: exactly one sender per window; two senders both carrying it is a routing fault upstream that
#: the per-channel table must drop (and count) rather than average, while the lobe sum keeps it.
DUP_FID = 5960


def chan_ids_for(i, n_chan):
    """A sender's absolute freq_ids: stride 8, offset by the sender index, so disjoint per
    sender, plus DUP_FID on the last sender (already the first sender's first channel)."""
    ids = [5960 + i + 8 * k for k in range(n_chan)]
    if i == len(INSTANCES) - 1:
        ids[-1] = DUP_FID
    return ids


def phi0_for(i, r, prn):
    """The per-sender phase reference: arbitrary per sender, record and PRN, as on the fleet."""
    return 0.9 * i + 0.37 * r + 0.11 * prn


#: prn -> (code offset in chips, amplitude). Offset 0 = on peak.
#: Spread across the pull-in region so `disc` is not a single value: a gate whose fixture
#: produces one number cannot tell a working discriminator from a constant.
TARGETS = {
    4: (0.00, 1.00),  # on peak: disc ~ 0, q high
    9: (0.22, 0.80),  # early shoulder
    27: (-0.31, 0.65),  # late shoulder
    3: (0.55, 0.40),  # far out
    11: (0.10, 0.50),  # one instance only -> must be excluded by min_instances
    20: (0.15, 0.60),  # two instances on odd windows, one on even: complete in half
    # the windows, so the record-level gate must bite per window
    16: (0.00, 0.02),  # essentially noise
    # Near-noise rows (amplitude ~0.02), as on sky, where most of a chain's rows carry little
    # or no signal at any moment. They are never armed (SIGNAL_PRNS).
    5: (0.00, 0.02),
    12: (0.00, 0.015),
    18: (0.00, 0.025),
    21: (0.00, 0.018),
    24: (0.00, 0.022),
    30: (0.00, 0.017),
}

#: PRNs the integrator legs arm: real signal only. 11 is the min_instances exclusion; the
#: near-noise PRNs are not armed, since arming them would ask the loop to step on noise.
SIGNAL_PRNS = [3, 4, 9, 27]


def pack_header(
    chain, inst, n_chan, n_prn, win, seq, present, chan_ids, shift=0, version=None
):
    """A TelemHeader. The sender's own stride, as a real sender builds it: the row carries this
    instance's comb columns and no reserved ones. The senders here have different n_chan, so a
    fold that strides by the format's ceiling reads most of them at the wrong offsets. `shift`
    moves the first record by that many records and leaves the window index."""
    return telem._HDR.pack(
        telem._MAGIC,
        telem._VERSION if version is None else version,
        N_REC,
        n_prn,
        telem._ROW_FLOATS,
        n_chan,
        32,
        HOPS_PER_RECORD,
        FFT_LEN,
        win,
        seq,
        (win * N_REC + shift) * HOPS_PER_RECORD * FFT_LEN,
        0.0,
        present,
        n_chan,
        telem._ROW_FLOATS + n_chan * telem._CHAN_FLOATS,
        chain.encode(),
        inst.encode(),
        *chan_ids,
        *[0] * (telem._MAX_CHAN - n_chan),
    )


def _R(x):
    """Triangular code correlation, chips. The fixture's only physics."""
    return max(0.0, 1.0 - abs(x))


def _chan_block(rng, prn, fid, dead_energy, phi0, ramp=0.7, amp_scale=1.0):
    """One channel's nine floats, prompt then early then late (re, im, replica energy each),
    raw as the assembler writes them, on the sender's reference: the common phase rotated by
    exp(-i*phi0)."""
    d, amp = TARGETS[prn]
    amp *= amp_scale
    if dead_energy:
        # No live comb on this channel this record: the assembler leaves the energy at zero
        # and the consumer must skip it; averaging the zeros in would dilute the power.
        return [0.0] * 9
    e_p = 40.0 + 3.0 * (fid % 5)  # prompt replica energy, varying per channel
    phi = ramp * fid + 0.3 * prn - phi0  # a per-channel phase, so |sum| != sum|.|
    noise = lambda: rng.gauss(0.0, 0.02 * amp + 0.01)

    def tap(off, energy):
        a = amp * _R(d + off) + noise()
        return [a * energy * math.cos(phi), a * energy * math.sin(phi), energy]

    e_e = e_p * 0.98
    e_l = e_p * 1.02
    p = tap(0.0, e_p)
    e = tap(+SPACING, e_e)
    l = tap(-SPACING, e_l)
    return [p[0], p[1], p[2], e[0], e[1], e_e, l[0], l[1], e_l]


def build_frame(
    chain,
    inst,
    inst_idx,
    n_chan,
    win,
    seq,
    prn_rows,
    present,
    rng,
    dead,
    ramp=0.7,
    amp_scale=1.0,
):
    """One wire frame, bytes. `prn_rows` is the row->PRN map (row compaction)."""
    row_total = telem._ROW_FLOATS + n_chan * telem._CHAN_FLOATS
    chan_ids = chan_ids_for(inst_idx, n_chan)
    hdr = pack_header(chain, inst, n_chan, N_PRN, win, seq, present, chan_ids)

    rows = [0.0] * (N_REC * N_PRN * row_total)
    for r in range(N_REC):
        for p, prn in enumerate(prn_rows):
            base = (r * N_PRN + p) * row_total
            # PRN is written on every row of every record, including records that did not
            # run, so the row map is read from the data instead of configured.
            rows[base + telem.REC_PRN] = float(prn)
            if prn == 0 or not (present & (1 << r)):
                continue
            phi0 = phi0_for(inst_idx, r, prn)
            rows[base + telem.REC_PHI0] = phi0
            # Projection cost (REC_PROJ_COST), a per-sender pattern so the (1 - b) weight path
            # is exercised in both arms: no basis (-1) on instance 0, graded on the others.
            rows[base + telem.REC_PROJ_COST] = (
                -1.0
                if inst_idx == 0
                else 0.3
                if prn % 2
                else 0.05 * ((r + inst_idx) % 3)
            )
            for ch in range(n_chan):
                cb = base + telem._ROW_FLOATS + ch * telem._CHAN_FLOATS
                blk = _chan_block(
                    rng,
                    prn,
                    chan_ids[ch],
                    dead_energy=(ch, prn) in dead["energy"],
                    phi0=phi0,
                    ramp=ramp,
                    amp_scale=amp_scale,
                )
                rows[cb : cb + telem._CHAN_FLOATS] = blk
    return hdr + struct.pack("<%df" % len(rows), *rows)


def build_fixture(n_win, seed=20260815, ramp=0.7, amp_scale=1.0):
    """[(bytes, chain)] in delivery order: window-major, as the live path sees them.

    `ramp` is the per-channel phase slope (rad per freq_id); `amp_scale` multiplies every
    PRN's amplitude. Both exist for the XCOH leg, which needs a stream whose senders are
    exactly co-phased (ramp 0) and one that is pure noise (amp_scale 0); the main fixture
    keeps both at their defaults."""
    rng = random.Random(seed)
    dead = {"energy": {(2, 9), (5, 27)}}  # two channels with no live comb
    frames = []
    for win in range(n_win):
        for chain in ("gps_l5", "gal_e5a"):
            for i, (inst, n_chan) in enumerate(INSTANCES):
                # Row compaction: the row->PRN map differs per instance and is not the
                # configured PRN order. An arm that assumed row == PRN index would read another
                # satellite's comb and produce a confident wrong discriminator.
                prns = [4, 9, 27, 3, 16, 5, 12, 18, 21, 24, 30]
                if i == 0:
                    prns = prns + [11, 20]  # PRN 11 on one instance only
                if i == 1 and win % 2:
                    prns = prns + [20]  # PRN 20 reaches two only on odd windows
                order = list(prns)
                rng.shuffle(order)
                prn_rows = order + [0] * (N_PRN - len(order))
                # A record slot that did not run is a hole at a known index. Vary which.
                present = 0xF if (win + i) % 4 else 0xD
                frames.append(
                    (
                        build_frame(
                            chain,
                            inst,
                            i,
                            n_chan,
                            win,
                            win * 100 + i,
                            prn_rows,
                            present,
                            rng,
                            dead,
                            ramp=ramp,
                            amp_scale=amp_scale,
                        ),
                        chain,
                    )
                )
    return frames


# ---------------------------------------------------------------------------------------------
# The two arms
# ---------------------------------------------------------------------------------------------


def write_stream(path, frames):
    """The gather's own wire protocol: [uint32 LE length][length bytes], repeated."""
    with open(path, "wb") as fh:
        for buf, _chain in frames:
            fh.write(struct.pack("<I", len(buf)))
            fh.write(buf)


def python_arm(frames, n_win, min_instances):
    """combdll.fleet_dll_comb, through the real client ring."""
    client = telem.TelemClient(host="127.0.0.1", port=0, depth=64)
    for buf, _chain in frames:
        hdr = telem._HDR.unpack_from(buf, 0)
        client._store_frame(telem.TelemFrame(hdr, buf, 0.0))
    out = {}
    for chain in client.chains():
        # lag=1 and n_win here must match how the C++ arm windowed the same stream: it closes a
        # window when a newer one arrives (so the newest is still open == lag 1) and keeps the
        # last n_win closed ones. Run the C++ side with --no-flush or the two disagree by one
        # window, which is a real difference and not a rounding one.
        out[chain] = combdll.fleet_dll_comb(
            client,
            chain,
            n_win=n_win,
            lag=1,
            min_instances=min_instances,
            k_sigma=3.0,
            q_fallback=2.2,
        )
    return out


def python_taps(frames, n_win, min_instances):
    """combdll.lobe_taps, per PRN and per channel, through the real client ring.

    The object the C++ `taps()` accessor forms on the gather host, compared field by field
    because no other gate covers this path: broker_equiv replays only what goes through
    gnss_broker.transport, and telemetry arrives on a raw socket, so its replays carry none.
    """
    client = telem.TelemClient(host="127.0.0.1", port=0, depth=64)
    for buf, _chain in frames:
        hdr = telem._HDR.unpack_from(buf, 0)
        client._store_frame(telem.TelemFrame(hdr, buf, 0.0))
    out = {}
    for chain in client.chains():
        wins = client.windows(chain, lag=1)[-int(n_win) :]
        out[chain] = combdll.lobe_taps(
            client, chain, wins, per_channel=True, min_instances=min_instances
        )
    return out


#: Per-PRN lobe tap fields, with tolerances. The powers are means over records; `chan` is
#: compared separately because its denominator is one channel's energy, not the lobe's.
TAP_FIELDS = [
    ("e", 1e-9),
    ("p", 1e-9),
    ("l", 1e-9),
    ("n_chan", 1e-9),
    ("n_rec", 0.0),
    ("n_inst", 0.0),
    ("hop", 0.0),
    ("xcoh", 1e-9),
    ("n_xcoh", 0.0),
]


def compare_taps(py, cpp):
    """[(severity, message)] -- empty means the per-PRN/per-channel taps agree."""
    bad = []
    cj = cpp.get("taps", {})
    for chain in sorted(set(py) | set(cj)):
        p_prns = {int(k): v for k, v in (py.get(chain) or {}).items() if v["n_rec"] > 0}
        c_prns = {int(k): v for k, v in (cj.get(chain) or {}).items()}
        for prn in sorted(set(p_prns) - set(c_prns)):
            bad.append(
                (
                    "TAP-MISSING",
                    "%s PRN %d: Python has taps, C++ does not" % (chain, prn),
                )
            )
        for prn in sorted(set(c_prns) - set(p_prns)):
            bad.append(
                ("TAP-EXTRA", "%s PRN %d: C++ has taps, Python does not" % (chain, prn))
            )
        for prn in sorted(set(p_prns) & set(c_prns)):
            a, b = p_prns[prn], c_prns[prn]
            for f, tol in TAP_FIELDS:
                if a.get(f) is None or b.get(f) is None:
                    # xcoh is None/null below two senders -- both arms must say so together
                    if a.get(f) is not None or b.get(f) is not None:
                        bad.append(
                            (
                                "TAP",
                                "%s PRN %d %s: py %r cpp %r"
                                % (chain, prn, f, a.get(f), b.get(f)),
                            )
                        )
                    continue
                x, y = float(a[f]), float(b[f])
                if abs(x - y) > tol * max(1.0, abs(x), abs(y)):
                    bad.append(
                        (
                            "TAP",
                            "%s PRN %d %s: py %.17g cpp %.17g" % (chain, prn, f, x, y),
                        )
                    )
            pc = {int(k): v for k, v in a["chan"].items()}
            cc = {int(k): v for k, v in b["chan"].items()}
            if set(pc) != set(cc):
                bad.append(
                    (
                        "TAP-CHAN",
                        "%s PRN %d: freq_id sets differ py %s cpp %s"
                        % (chain, prn, sorted(pc), sorted(cc)),
                    )
                )
                continue
            if DUP_FID in pc:
                bad.append(
                    (
                        "TAP-DUP",
                        "%s PRN %d: duplicated freq_id %d was AVERAGED into the "
                        "per-channel table" % (chain, prn, DUP_FID),
                    )
                )
            for fid in sorted(pc):
                for k, name in enumerate(("e", "p", "l", "n_rec")):
                    x, y = float(pc[fid][k]), float(cc[fid][k])
                    tol = 0.0 if name == "n_rec" else 1e-9
                    if abs(x - y) > tol * max(1.0, abs(x), abs(y)):
                        bad.append(
                            (
                                "TAP-CHAN",
                                "%s PRN %d fid %d %s: py %.17g cpp %.17g"
                                % (chain, prn, fid, name, x, y),
                            )
                        )
    return bad


def python_recs(frames, n_win):
    """combdll.lobe_records, prompt_cn0's `recs`: {(win, slot): {prn: [e, p, l, n_inst,
    n_chan]}}, through the real client ring.

    The estimator's own input, so the gate compares what it consumes and not a paraphrase.
    The statistics prompt_cn0 applies on top stay in Python and are outside this leg.
    """
    client = telem.TelemClient(host="127.0.0.1", port=0, depth=64)
    for buf, _chain in frames:
        hdr = telem._HDR.unpack_from(buf, 0)
        client._store_frame(telem.TelemFrame(hdr, buf, 0.0))
    out = {}
    for chain in client.chains():
        wins = client.windows(chain, lag=1)[-int(n_win) :]
        out[chain] = combdll.lobe_records(client, chain, wins)
    return out


def compare_recs(py, cpp):
    """[(severity, message)] -- empty means the per-record series agree."""
    bad = []
    cj = cpp.get("rec_series", {})
    for chain in sorted(set(py) | set(cj)):
        p_rows = py.get(chain) or {}
        c_rows = {}
        for win, slot, prn, n_inst, n_chan, e, p, l in cj.get(chain) or []:
            c_rows[(int(win), int(slot), int(prn))] = [
                e,
                p,
                l,
                int(n_inst),
                int(n_chan),
            ]
        p_flat = {
            (int(w), int(r), int(prn)): v
            for (w, r), per in p_rows.items()
            for prn, v in per.items()
        }
        for k in sorted(set(p_flat) - set(c_rows))[:5]:
            bad.append(
                (
                    "REC-MISSING",
                    "%s (win %d, slot %d, PRN %d) only in Python" % ((chain,) + k),
                )
            )
        for k in sorted(set(c_rows) - set(p_flat))[:5]:
            bad.append(
                (
                    "REC-EXTRA",
                    "%s (win %d, slot %d, PRN %d) only in C++" % ((chain,) + k),
                )
            )
        for k in sorted(set(p_flat) & set(c_rows)):
            a, b = p_flat[k], c_rows[k]
            for i, name in enumerate(("e", "p", "l", "n_inst", "n_chan")):
                x, y = float(a[i]), float(b[i])
                tol = 0.0 if name in ("n_inst", "n_chan") else 1e-9
                if abs(x - y) > tol * max(1.0, abs(x), abs(y)):
                    bad.append(
                        (
                            "REC",
                            "%s (win %d, slot %d, PRN %d) %s: py %.17g cpp %.17g"
                            % (chain, k[0], k[1], k[2], name, x, y),
                        )
                    )
    return bad


def cpp_arm(
    exe,
    path,
    n_win,
    min_instances,
    arm=None,
    pol=None,
    taps_win=None,
    trim_in=None,
    flush=False,
):
    cmd = [exe, path, "--n-win", str(n_win), "--min-instances", str(min_instances)]
    if not flush:
        cmd.append("--no-flush")
    if taps_win:
        cmd += ["--taps-win", str(taps_win)]
    if trim_in:
        cmd += ["--trim-in", trim_in]
    if arm:
        cmd += ["--arm", ",".join(str(p) for p in sorted(arm))]
        for k in ("gain", "leak", "clamp", "spacing"):
            cmd += ["--" + k, repr((pol or {}).get(k, DEFAULT_POLICY[k]))]
        # Always passed: an omitted floor (0) means refuse, every armed PRN leak-only with
        # n_steps 0. The baseline is GATE_NOBODY, a floor below every power in the fixture.
        cmd += ["--p-floor-abs", repr((pol or {}).get("p_floor_abs", GATE_NOBODY))]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("fleetdll failed (%d): %s" % (r.returncode, r.stderr.strip()))
    return json.loads(r.stdout)


#: A floor below every power in the fixture: it gates nobody, so it is the neutral baseline the
#: other legs are compared against. Not zero: zero means refuse everything.
GATE_NOBODY = 1e-30

#: The loop recurrence's constants, what dll_integrate takes, kept separate from the gate. They
#: are TrimPolicy's defaults and the broker's slow-DLL per-update values (--dll-gain,
#: cli._FROZEN's dll_leak_present, the +-3 clamp, --dll-spacing); the live fast loop instead
#: converts the broker's per-second values at its measured close rate. Leak 0.05 caps the
#: steady state at gain*0.25/leak = 1.25 chips, so integration alone never reaches the 3.0
#: clamp (see combdll.dll_integrate).
LOOP_POLICY = {"gain": 0.25, "leak": 0.05, "clamp": 3.0, "spacing": 0.5}

DEFAULT_POLICY = dict(LOOP_POLICY, p_floor_abs=GATE_NOBODY)


def python_disc_series(frames, chain, wins_seen, n_win, min_instances):
    """{win: {prn: disc}}: Python's fleet discriminator at every window close, not just the last.

    Comparing the arms at the end of the stream catches a wrong fold but does not certify the
    integrator, which walks the whole series: one window disagreeing mid-stream is invisible at
    the end yet moves every trim after it. Built by replaying prefixes of the same bytes through
    the real client: slow and exact.
    """
    out = {}
    for w in wins_seen:
        client = telem.TelemClient(host="127.0.0.1", port=0, depth=64)
        for buf, _c in frames:
            hdr = telem._HDR.unpack_from(buf, 0)
            if hdr[9] > w:  # header field 9 is `win`
                continue
            client._store_frame(telem.TelemFrame(hdr, buf, 0.0))
        # lag=0: the C++ closed w (a newer frame arrived), so w is inside its ring. Slicing to
        # the last n_win of everything <= w reproduces the ring it aggregated on.
        ws = client.windows(chain, lag=0)[-n_win:]
        if not ws:
            continue
        rows = combdll.lobe_taps(
            client, chain, ws, per_channel=False, min_instances=min_instances
        )
        got = {}
        for prn, t in rows.items():
            if t["n_rec"] > 0 and t["e"] + t["l"] > 0.0:
                got[prn] = (t["e"] - t["l"]) / (t["e"] + t["l"])
        out[w] = got
    return out


# ---------------------------------------------------------------------------------------------
# The comparison
# ---------------------------------------------------------------------------------------------

#: Fields compared, with relative tolerances: 1e-9 for the floats (n_chan is a mean), whose
#: summation order can differ between a Python dict and a std::map at the ~1e-16 level, and
#: exact for n_src, n_rec and hop.
FIELDS = [
    ("disc", 1e-9),
    ("q", 1e-9),
    ("e_pow", 1e-9),
    ("p_pow", 1e-9),
    ("l_pow", 1e-9),
    ("n_src", 0.0),
    ("n_rec", 0.0),
    ("n_chan", 1e-9),
    ("hop", 0.0),
]


def compare(py, cpp):
    """[(severity, message)] -- empty means the two arms agree."""
    bad = []
    for chain in sorted(set(py) | set(cpp.get("chains", {}))):
        p_rows = py.get(chain, {})
        c_rows = (cpp.get("chains", {}).get(chain) or {}).get("prns", {})
        p_prns = set(int(k) for k in p_rows)
        c_prns = set(int(k) for k in c_rows)
        for prn in sorted(p_prns - c_prns):
            bad.append(
                ("MISSING", "%s PRN %d: Python has a row, C++ does not" % (chain, prn))
            )
        for prn in sorted(c_prns - p_prns):
            bad.append(
                ("EXTRA", "%s PRN %d: C++ has a row, Python does not" % (chain, prn))
            )
        for prn in sorted(p_prns & c_prns):
            a, b = p_rows[prn], c_rows[str(prn)]
            for key, tol in FIELDS:
                x, y = float(a[key]), float(b[key])
                d = abs(x - y)
                rel = d / max(abs(x), abs(y), 1e-30)
                if d > 0.0 and rel > tol:
                    bad.append(
                        (
                            "DIFF",
                            "%s PRN %d %s: py %.12g vs cpp %.12g (rel %.3g)"
                            % (chain, prn, key, x, y, rel),
                        )
                    )
    return bad


def describe(py):
    """What the fixture actually exercised, so a vacuous pass is visible as one."""
    lines = []
    for chain in sorted(py):
        rows = py[chain]
        if not rows:
            lines.append("  %-9s NO ROWS" % chain)
            continue
        discs = sorted(v["disc"] for v in rows.values())
        qs = sorted(v["q"] for v in rows.values())
        lines.append(
            "  %-9s %d PRN  disc %+.3f..%+.3f  q %.2f..%.2f  n_src %d..%d"
            % (
                chain,
                len(rows),
                discs[0],
                discs[-1],
                qs[0],
                qs[-1],
                min(v["n_src"] for v in rows.values()),
                max(v["n_src"] for v in rows.values()),
            )
        )
    return lines


# ---------------------------------------------------------------------------------------------
# The coherent estimate
#
#     Python:  TelemClient._parse_and_store -> coherent_source -> fleet.fleet_coherent
#     C++:     fleetdll --coherent  ->  gnss::FleetCoherentRing, gnss::fleet_coherent
#              (lib/stages/gnss/gnssFleetCoherent.hpp)
#
# The estimator decides discretely (which senders, which hops, which periodogram bin, present
# or not) and its null floor is a seeded shuffle that consumes the generator in dict order, so
# most ways of getting it wrong change nothing on a tidy stream. The fixture is therefore a list
# of untidy ones, and coh_fixture_problems proves with the Python arm alone that each is there
# and that each one matters to the answer.
# ---------------------------------------------------------------------------------------------

HOP_RATE_HZ = 195312.5
COH_NOISE = 0.5  # rms of |noise| on one record's A, against the amplitudes in COH_SATS
#: Windows are numbered as the fleet's are, so that a hop does not fit in 32 bits.
COH_FIRST_WIN = 2632500
COH_STEPS = 80  # more than the smallest ring the C++ accepts, so that one evicts
#: One periodogram bin of _fit_record_rate, on a gap-free arc of up to 1024 records.
COH_BIN_HZ = HOP_RATE_HZ / HOPS_PER_RECORD / 4096

#: (sender, comb columns, windows ahead of the fleet).
COH_SENDERS = [
    ("cx19.0", 2, 0),
    ("cx19.1", 1, 0),
    ("cx27.0", 2, 0),
    ("cx27.1", 1, 0),
    ("cx42.0", 2, 0),
    ("cx42.1", 1, -3),
    ("cx43.0", 2, +1),
    ("cx44.0", 1, 0),
]
COH_LAGGARD = "cx42.1"  # three windows late: every frame of it lands in a closed window
COH_LEADER = "cx43.0"  # opens every window, so it alone holds the newest one
COH_OTHER = "cx44.0"  # carries PRNs 30 and 31 only, and alone reaches the newest hop
COH_IDLE = "cx47.0"  # sends frames with no record in them
#: Senders whose replica energies are equal and the largest: the alignment reference is the
#: first of them to have arrived.
COH_TIED = ("cx27.0", "cx42.0")


class CohSat(NamedTuple):
    """One satellite of the coherent fixture."""

    amp: float
    ramp: float = 0.0  # carrier rate, in COH_BIN_HZ
    sky: Optional[float] = None  # rms common phase per record, rad; None = uniform


#: What each satellite is there for. The special cases are _MainStream's.
COH_SATS = {
    3: CohSat(0.8),  # one sender's first records carry no energy (INVERTED)
    4: CohSat(1.0),  # strong, its common phase white in time
    5: CohSat(0.0),  # noise
    7: CohSat(0.9),  # the sender with its newest hop shares no window with the others
    9: CohSat(2.0, ramp=40.2, sky=0.05),  # a carrier rate off the bins' centres
    11: CohSat(1.0),  # two senders, fewer than min_inst
    12: CohSat(0.8, ramp=12.3, sky=0.3),  # records off one lattice: no rate
    16: CohSat(0.0),  # noise
    18: CohSat(0.7),  # one sender's prompt is exactly zero, and one record's is on all
    20: CohSat(0.9),  # two senders whose windows do not meet: one of them is shed
    21: CohSat(0.8),  # one sender with fewer than min_rec hops: dropped
    24: CohSat(1.0),  # noiseless and exact: no residual to form an SNR from
    25: CohSat(1.0),  # the most energetic sender's prompt is exactly zero: no reference
    27: CohSat(0.3, ramp=-25.3, sky=0.3),  # weak, with a negative rate
    30: CohSat(1.0),  # COH_OTHER and three more
    31: CohSat(1.0),  # COH_OTHER alone
}
#: A broker's PRN list that names none of COH_OTHER's.
COH_WANT = frozenset((3, 4, 5, 9, 12, 16, 18, 20, 24, 27))


class CohFrame(NamedTuple):
    """A wire frame, with the header fields the fixture and the self-tests select on."""

    buf: bytes
    chain: str
    inst: str
    win: int


def coh_frame(
    chain, inst, n_chan, n_prn, win, seq, rows, present, shift=0, version=None
):
    """One wire frame whose rows carry a header prompt. `rows` is [(prn, [(P_re, P_im,
    P_energy) per record slot])] in wire order. `shift` moves the frame's first record by that
    many records without moving its window. A slot that `present` leaves out is all zeros, as
    GnssTelemPack sends it."""
    row_total = telem._ROW_FLOATS + n_chan * telem._CHAN_FLOATS
    out = [0.0] * (N_REC * n_prn * row_total)
    for r in range(N_REC):
        if not present & (1 << r):
            continue
        for p, (prn, recs) in enumerate(rows):
            base = (r * n_prn + p) * row_total
            re_, im_, en = recs[r]
            out[base + telem.REC_PRN] = float(prn)
            out[base + telem.REC_P_RE] = re_
            out[base + telem.REC_P_IM] = im_
            out[base + telem.REC_P_ENERGY] = en
            # Not the estimator's: it aligns the senders itself. An arm that applied it would
            # turn every record of a sender by its own angle.
            out[base + telem.REC_PHI0] = 0.4 * r + 0.1 * prn
            if en > 0.0:
                # The comb, for the FleetDll fold this estimate is compared with: the prompt
                # shared equally among the columns, early and late at half of it.
                for ch in range(n_chan):
                    cb = base + telem._ROW_FLOATS + ch * telem._CHAN_FLOATS
                    for tap, scale in (
                        (telem.CHAN_RE, 1.0),
                        (telem.CHAN_E_RE, 0.5),
                        (telem.CHAN_L_RE, 0.5),
                    ):
                        out[cb + tap] = scale * re_ / n_chan
                        out[cb + tap + 1] = scale * im_ / n_chan
                        out[cb + tap + 2] = en / n_chan
    hdr = pack_header(
        chain,
        inst,
        n_chan,
        n_prn,
        win,
        seq,
        present,
        [5960 + 8 * ch for ch in range(n_chan)],
        shift=shift,
        version=version,
    )
    return CohFrame(hdr + struct.pack("<%df" % len(out), *out), chain, inst, win)


class CohStream(object):
    """One chain's senders, and the signal they share."""

    def __init__(self, chain, senders, n_prn=18, sats=COH_SATS):
        self.chain = chain
        self.senders = senders
        self.n_prn = n_prn
        self.sats = sats
        self.rng = random.Random("fleetdll_gate %s" % chain)
        self.seq = collections.Counter()
        self._sky = {}

    def sky(self, prn, k):
        """The phase every sender sees on `prn` in the k-th record since the F-engine started."""
        if (prn, k) not in self._sky:
            s = self.sats[prn]
            rng = random.Random("%s sky %d %d" % (self.chain, prn, k))
            common = (
                rng.uniform(-math.pi, math.pi)
                if s.sky is None
                else rng.gauss(0.0, s.sky)
            )
            k0 = COH_FIRST_WIN * N_REC
            self._sky[(prn, k)] = common + 2.0 * math.pi * s.ramp * (k - k0) / 4096.0
        return self._sky[(prn, k)]

    def energy(self, inst, prn, k):
        i = [s[0] for s in self.senders].index(inst)
        return (96.0 if inst in COH_TIED else 48.0 + 4.0 * i) + k % 4

    def value(self, inst, prn, k):
        """(P_re, P_im, P_energy) of the k-th record: A = P / P_energy is the common phase,
        turned by an angle of the sender's own, plus noise."""
        i = [s[0] for s in self.senders].index(inst)
        phi = self.sky(prn, k) + 1.3 * i + 0.7 * prn
        s = COH_NOISE / math.sqrt(2.0)
        en = self.energy(inst, prn, k)
        a = self.sats[prn].amp
        return (
            en * (a * math.cos(phi) + self.rng.gauss(0.0, s)),
            en * (a * math.sin(phi) + self.rng.gauss(0.0, s)),
            en,
        )

    def carries(self, inst, prn, win):
        return True

    def frame(self, inst, win, present=0xF, shift=0, version=None, prns=None):
        n_chan = {s[0]: s[1] for s in self.senders}.get(inst, 1)
        if prns is None:
            prns = [p for p in self.sats if self.carries(inst, p, win)]
        self.rng.shuffle(prns)
        k0 = win * N_REC + shift
        rows = [(p, [self.value(inst, p, k0 + r) for r in range(N_REC)]) for p in prns]
        self.seq[inst] += 1
        return coh_frame(
            self.chain,
            inst,
            n_chan,
            self.n_prn,
            win,
            self.seq[inst],
            rows,
            present,
            shift=shift,
            version=version,
        )


class _MainStream(CohStream):
    """The untidy chain. Its windows are counted back from the last one the fleet as a whole
    reaches: `ago` 0. A selection at lag 1 is ago 0..31, the leader alone holding the window
    after it, and ago 1..32 once the leader is excluded."""

    INVERTED = (3, "cx27.0")  # slot 0 has no energy, slot 1 has a negative one
    TWO_SENDERS = (11, ("cx19.0", "cx27.1"))
    DARK = (18, "cx19.1")
    BLANK = (18, 7, 1)  # (PRN, ago, slot) of a record that is zero on every sender
    # (PRN, the sender with it in the older half of the windows, the one in the newer half)
    SPLIT = (20, "cx19.0", "cx42.0")
    SHORT = (21, "cx42.0", 5)  # (PRN, sender, windows)
    EXACT = 24
    DARK_REF = (25, "cx19.0")
    LONE = (7, "cx42.0", 3)  # its last windows, which no other sender has the PRN in
    REPEAT = ("cx27.0", 9)  # (sender, ago) of the frame starting two records early
    TWICE = ("cx27.1", 4)  # (sender, ago) of the frame with two rows for PRN 4
    RESENT = (6, 31, 32)  # ago: the first sender of the step sends its frame again

    def __init__(self, chain, senders, n_prn, last):
        super().__init__(chain, senders, n_prn)
        self.last = last

    def ago(self, win):
        return self.last - win

    def carries(self, inst, prn, win):
        ago = self.ago(win)
        if inst == COH_OTHER or prn in (30, 31):
            return prn in (30, 31) and (
                inst == COH_OTHER or (prn == 30 and inst[-1] == "0")
            )
        if prn == self.TWO_SENDERS[0]:
            return inst in self.TWO_SENDERS[1]
        if prn == self.SPLIT[0] and inst in self.SPLIT[1:]:
            return (ago >= 16) == (inst == self.SPLIT[1])
        if (prn, inst) == self.SHORT[:2]:
            return ago < self.SHORT[2]
        if prn == self.LONE[0]:
            return (ago < self.LONE[2]) == (inst == self.LONE[1])
        return True

    def energy(self, inst, prn, k):
        if prn == self.EXACT:
            return 64.0
        if (prn, inst) == self.DARK_REF:
            return 512.0
        return super().energy(inst, prn, k)

    def value(self, inst, prn, k):
        re_, im_, en = super().value(inst, prn, k)
        ago, r = self.ago(k // N_REC), k % N_REC
        if (prn, inst) == self.INVERTED and r < 2:
            return re_, im_, (0.0, -1.0)[r]
        if prn == 12 and r % 2 == (0 if ago < 16 else 1):
            return 0.0, 0.0, 0.0
        if (prn, inst) == self.SPLIT[:2] and ago in (16, 17) and r == 3:
            # As many hops as the newer half has, whose newest two windows lack slot 3.
            return 0.0, 0.0, 0.0
        if (prn, inst) in (self.DARK, self.DARK_REF) or (prn, ago, r) == self.BLANK:
            return 0.0, 0.0, en
        if prn == self.EXACT:
            # Integers over a power of two, and a quarter turn per sender: A and every sum of
            # it are exact, so the senders agree to the last bit once they are aligned.
            phi = self.sky(prn, k)
            z = complex(round(48 * math.cos(phi)), round(48 * math.sin(phi)))
            z *= (1, 1j, -1, -1j)[[s[0] for s in self.senders].index(inst) % 4]
            return z.real, z.imag, en
        return re_, im_, en


def poke_prompt(frame, prn, slots, fn):
    """`frame` with fn(P_re, P_im) for `prn`'s header prompt in the record slots `slots`."""
    f = telem.TelemFrame(telem._HDR.unpack_from(frame.buf, 0), frame.buf, 0.0)
    p = f._index()[prn]
    buf = bytearray(frame.buf)
    for r in slots:
        off = (
            telem._HDR_BYTES + (r * f.n_prn + p) * f.row_total * 4 + telem.REC_P_RE * 4
        )
        struct.pack_into("<2f", buf, off, *fn(*struct.unpack_from("<2f", buf, off)))
    return frame._replace(buf=bytes(buf))


def _twice(stream, inst, win, present):
    """A frame with two rows for PRN 4: the first a decoy, the last the one that counts."""
    prns = [p for p in stream.sats if p != 4 and stream.carries(inst, p, win)]
    f = stream.frame(inst, win, present, prns=[4] + prns)
    hdr = telem._HDR.unpack_from(f.buf, 0)
    row = hdr[15] * 4
    buf = bytearray(f.buf)
    n = 1 + len(prns)
    at = telem.TelemFrame(hdr, f.buf, 0.0)._index()[4]
    for r in range(N_REC):
        slot = telem._HDR_BYTES + r * hdr[3] * row
        real = bytes(buf[slot + at * row : slot + (at + 1) * row])
        # the real row moves to the end, and what was in the first row takes its place
        first = bytes(buf[slot : slot + row])
        buf[slot + n * row : slot + (n + 1) * row] = real
        if at != 0:
            buf[slot + at * row : slot + (at + 1) * row] = first
        decoy = bytearray(real)
        re_, im_ = struct.unpack_from("<2f", decoy, telem.REC_P_RE * 4)
        struct.pack_into("<2f", decoy, telem.REC_P_RE * 4, -4.0 * im_, 4.0 * re_)
        buf[slot : slot + row] = decoy
    return f._replace(buf=bytes(buf))


def coh_main_stream():
    """(frames, extension): the untidy chains, in delivery order, and the frames that follow
    them. The extension opens windows newer than any the main part's selections use and holds
    nothing for those, so win_hi must make it invisible."""
    last = COH_FIRST_WIN + COH_STEPS - 1
    order = random.Random("fleetdll_gate delivery")
    chains = [
        _MainStream("gps_l5", COH_SENDERS, 18, last),
        _MainStream("gal_e5a", [s for s in COH_SENDERS if s[0] != "cx27.1"], 17, last),
    ]
    # Two senders on every PRN, so nothing is solved; and a chain that only idles.
    pair = CohStream("glo_l1of", COH_SENDERS[:2], 16)
    idle = CohStream("bds_b2a", COH_SENDERS[:1], 2)

    def one(st, inst, win):
        ago = st.ago(win)
        i = [s[0] for s in st.senders].index(inst)
        # A record that did not run: slot 0 or 1 of one window in eleven. Not on the anchor
        # (the leader arrives first) nor on the two senders of SPLIT, which overlap it equally.
        present = 0xF
        if (win + i) % 11 == 0 and inst not in (COH_LEADER,) + _MainStream.SPLIT[1:]:
            present = 0xE if ago % 2 else 0xD
        if ago in (0, 1) and inst != COH_OTHER:
            present &= 0x7  # so that COH_OTHER alone has the newest hop
        if st.chain == "gps_l5" and (inst, ago) == _MainStream.TWICE:
            return _twice(st, inst, win, present)
        return st.frame(
            inst, win, present, shift=-2 if (inst, ago) == _MainStream.REPEAT else 0
        )

    frames, extension = [], []
    for t in range(COH_FIRST_WIN, last + 6):
        step = []
        for st in chains:
            fleet = [
                one(st, inst, t + lead)
                for inst, _n, lead in st.senders
                if inst != COH_LEADER and (t <= last or lead == 0)
            ]
            order.shuffle(fleet)
            # The leader's next window comes after this one is complete three times in four,
            # and among its frames the fourth.
            at = len(fleet) if t % 4 else order.randrange(1, len(fleet))
            fleet.insert(at, one(st, COH_LEADER, t + 1))
            if st.ago(t) in _MainStream.RESENT:
                again = next(k for k, f in enumerate(fleet) if f.win == t)
                fleet.append(fleet[again])
                fleet[again] = poke_prompt(
                    fleet[again],
                    30 if fleet[again].inst == COH_OTHER else 4,
                    range(N_REC),
                    lambda re_, im_: (-3.0 * re_, -3.0 * im_),
                )
            if t % 5 == 0:
                fleet.append(st.frame(COH_IDLE, t, 0, prns=[]))
            step += fleet
        step += [pair.frame("cx19.0", t), pair.frame("cx19.1", t + 1)]
        step.append(idle.frame("cx19.0", t, 0, prns=[]))
        (frames if t <= last else extension).extend(step)
        if t == last:
            for st in chains:
                # Newer than every window held: neither may open one. An idle sender's frame,
                # and one on another wire format.
                frames.append(st.frame("cx19.0", t + 2, 0, prns=[]))
                frames.append(st.frame("cx19.0", t + 6, version=telem._VERSION - 1))
    return frames, extension


#: The satellites of the streams that are about the window ring.
COH_RING_SATS = {p: COH_SATS[p] for p in (4, 9, 16, 27)}


def coh_epoch_stream(n_before):
    """An F-engine re-base after `n_before` windows. First a run of five far-behind windows
    that one forward window ends, then the re-base itself with a laggard three windows late.
    The ring clears at the eighth window-opening far-behind frame in a row: windows while the
    ring has room for them, and frames once it is full, as each is then evicted on arrival.
    """
    st = CohStream("gps_l5", COH_SENDERS[:6], 6, COH_RING_SATS)
    frames = []
    for t in range(COH_FIRST_WIN, COH_FIRST_WIN + n_before):
        frames += [st.frame(s[0], t) for s in st.senders]
    frames += [st.frame("cx19.0", 100 + i) for i in range(5)]
    frames += [st.frame(s[0], COH_FIRST_WIN + n_before) for s in st.senders]
    for t in range(5, 26):
        frames += [st.frame(s[0], t + s[2]) for s in st.senders]
    return frames


class _GapStream(CohStream):
    """A chain that stops for `gap` windows and comes back."""

    GONE = 27  # not tracked after the gap
    #: Back after the gap on one sender, and for fewer than min_rec hops. The senders that held
    #: it before the gap are then more than their own span behind.
    STALE_ANCHOR = (4, "cx19.0", 5)

    def __init__(self, gap):
        super().__init__("gps_l5", COH_SENDERS[:5], 6, COH_RING_SATS)
        self.resumes = COH_FIRST_WIN + 20 + gap

    def carries(self, inst, prn, win):
        if win < self.resumes:
            return (prn, inst) != self.STALE_ANCHOR[:2]
        if prn == self.STALE_ANCHOR[0]:
            return (
                inst == self.STALE_ANCHOR[1]
                and win < self.resumes + self.STALE_ANCHOR[2]
            )
        return prn != self.GONE


def coh_gap_stream(gap):
    st = _GapStream(gap)
    wins = list(range(COH_FIRST_WIN, COH_FIRST_WIN + 20))
    wins += range(st.resumes, st.resumes + 20)
    return [st.frame(s[0], t) for t in wins for s in st.senders]


class CohCase(NamedTuple):
    """One request: get_coherent's parameters, at the broker's values unless a case says."""

    n_win: int = 32
    lag: int = 1
    min_inst: int = 3
    min_rec: int = 32
    floor_margin: float = 3.0
    seed: int = 1766371200
    hop_rate: float = HOP_RATE_HZ
    prns: Optional[frozenset] = None
    exclude: tuple = ()
    win_hi: Optional[int] = None
    depth: int = 128


#: A seed of zero, one like the broker's int(time), and one of two 32-bit words.
COH_SEEDS = (0, 1766371200, 4294967301)


def coh_client(frames, depth=None, exclude=()):
    """The broker's client after `frames`. `exclude` is the interface watcher's fence on those
    nodes, which drops their frames on arrival."""
    if depth is None:
        depth = inspect.signature(telem.shared_client).parameters["depth"].default
    client = telem.TelemClient(host="127.0.0.1", port=0, depth=depth)
    transport.set_iface_fence((n + ":0", None) for n in exclude)
    try:
        # Its log lines for the rejected frame and the re-base are the fixture's doing.
        with contextlib.redirect_stderr(io.StringIO()):
            for f in frames:
                client._parse_and_store(f.buf, 0.0)
    finally:
        transport.set_iface_fence(())
    return client


def coh_estimate(got, fleet_now, case):
    return fleet.fleet_coherent(
        [],
        case.min_inst,
        case.min_rec,
        prns=case.prns,
        floor_margin=case.floor_margin,
        seed=case.seed,
        hop_rate_hz=case.hop_rate,
        source=(got, fleet_now),
    )


def coh_source(client, chain, case):
    """(the windows used, got, fleet_now). win_hi replaces the lag: the windows after it are the
    ones skipped."""
    held = client.windows(chain, lag=0)
    lag = case.lag
    if case.win_hi is not None:
        lag = sum(w > case.win_hi for w in held)
    got, now = client.coherent_source(chain, prns=case.prns, n_win=case.n_win, lag=lag)
    return client.windows(chain, lag=lag)[-case.n_win :], got, now


def python_coherent(client, case):
    """{"coherent": {chain: reply}, "coherent_ring": {chain: ...}}: what `fleetdll --coherent`
    prints, from the shipped Python."""
    reply, ring = {}, {}
    for chain in client.chains():
        wins, got, now = coh_source(client, chain, case)
        reply[chain] = {
            "chain": chain,
            "n_win": case.n_win,
            "win_lo": wins[0] if wins else None,
            "win_hi": wins[-1] if wins else None,
            "fleet_now": now,
            "insts": list(got),
            "prns": coh_estimate(got, now, case),
        }
        if case.win_hi is None:
            reply[chain]["lag"] = case.lag
        ring[chain] = {
            "windows": wins,
            "fleet_now": now,
            "insts": list(got),
            "hops": {
                u: {str(p): list(d) for p, d in per.items()} for u, per in got.items()
            },
            "prn_order": {u: list(per) for u, per in got.items()},
        }
    # Through JSON and back, as the C++ answer is: PRN keys as strings, pairs as lists.
    return json.loads(json.dumps({"coherent": reply, "coherent_ring": ring}))


class CppFailed(Exception):
    """The C++ arm gave no answer."""


def coh_command(exe, path, case):
    cmd = [exe, path, "--coherent"]
    for flag, v in (
        ("--coh-n-win", case.n_win),
        ("--lag", case.lag),
        ("--min-inst", case.min_inst),
        ("--min-rec", case.min_rec),
        ("--floor-margin", case.floor_margin),
        ("--seed", case.seed),
        ("--hop-rate", case.hop_rate),
        ("--coh-depth", case.depth),
    ):
        cmd += [flag, repr(v)]
    if case.prns is not None:
        cmd += ["--prns", ",".join(str(p) for p in sorted(case.prns))]
    if case.exclude:
        cmd += ["--exclude", ",".join(case.exclude)]
    if case.win_hi is not None:
        cmd += ["--win-hi", str(case.win_hi)]
    return cmd


def cpp_coherent(exe, path, case):
    r = subprocess.run(coh_command(exe, path, case), capture_output=True, text=True)
    if r.returncode != 0:
        raise CppFailed("exit %d: %s" % (r.returncode, r.stderr.strip()[-500:]))
    try:
        return json.loads(r.stdout)
    except ValueError as e:
        raise CppFailed("not JSON: %s" % e)


#: fleet_coherent's per-PRN fields and how each is compared.
COH_FLOATS = (
    "deep_snr",
    "deep_amplitude",
    "coh_frac",
    "align",
    "best_inst_snr",
    "floor",
)
COH_EXACT = ("n_src", "n_rec", "present", "dropped")
COH_RATES = ("rate_hz", "rate_sigma_hz")  # may be null, and also accept 1e-9 Hz
COH_FIELDS = COH_FLOATS + COH_EXACT + COH_RATES + ("per_inst",)
#: The reply's own fields, all exact. compute_ms is the C++ arm's alone.
COH_REPLY = ("chain", "n_win", "lag", "win_lo", "win_hi", "fleet_now", "insts")


def _same(a, b):
    """Equal and of the same JSON type: 1, 1.0 and true are three answers."""
    return a == b and type(a) is type(b)


def _near(a, b, rel, floor=0.0):
    return (
        type(b) is float
        and math.isfinite(b)
        and abs(a - b) <= max(rel * max(abs(a), abs(b)), floor)
    )


def compare_coherent(py, cpp, rel=1e-9):
    """[(field, message)] -- empty means the two replies agree. `field` is one of COH_REPLY,
    COH_FIELDS, "prns" (a satellite in one arm only) or "keys"."""
    bad = []
    py, cpp = py["coherent"], cpp.get("coherent") or {}
    for chain in sorted(set(py) | set(cpp)):
        a, b = py.get(chain), cpp.get(chain)
        if a is None:
            # The Python client holds no ring for a chain that only idles. An empty answer
            # says the same.
            if b.get("prns") or b.get("insts"):
                bad.append(
                    ("chain", "%s: C++ answers, Python has no such chain" % chain)
                )
            continue
        if b is None:
            bad.append(("chain", "%s: no C++ answer" % chain))
            continue
        for k in COH_REPLY:
            if k in a and not (k in b and _same(a[k], b[k])):
                bad.append((k, "%s %s: py %r cpp %r" % (chain, k, a[k], b.get(k))))
        pa, pb = a["prns"], b.get("prns") or {}
        for prn in sorted(set(pa) ^ set(pb), key=int):
            only = "Python" if prn in pa else "C++"
            bad.append(("prns", "%s PRN %s: only in %s" % (chain, prn, only)))
        for prn in sorted(set(pa) & set(pb), key=int):
            x, y = pa[prn], pb[prn]
            at = "%s PRN %s" % (chain, prn)
            if set(x) != set(y):
                bad.append(
                    ("keys", "%s: keys differ: %s" % (at, sorted(set(x) ^ set(y))))
                )
                continue
            for k in COH_EXACT:
                if not _same(x[k], y[k]):
                    bad.append((k, "%s %s: py %r cpp %r" % (at, k, x[k], y[k])))
            for k in COH_FLOATS:
                if not _near(x[k], y[k], rel):
                    bad.append((k, "%s %s: py %r cpp %r" % (at, k, x[k], y[k])))
            for k in COH_RATES:
                if x[k] is None or y[k] is None:
                    ok = x[k] is y[k]
                else:
                    ok = _near(x[k], y[k], rel, floor=rel)
                if not ok:
                    bad.append((k, "%s %s: py %r cpp %r" % (at, k, x[k], y[k])))
            pi, ci = x["per_inst"], y["per_inst"]
            if set(pi) != set(ci):
                bad.append(
                    (
                        "per_inst",
                        "%s per_inst: only in one arm: %s"
                        % (at, sorted(set(pi) ^ set(ci))),
                    )
                )
                continue
            for u in sorted(pi):
                if not _near(pi[u], ci[u], rel):
                    bad.append(
                        ("per_inst", "%s %s: py %r cpp %r" % (at, u, pi[u], ci[u]))
                    )
    return bad


def compare_coh_ring(py, cpp):
    """[(field, message)] -- empty means both arms selected the same records, in the same order."""
    bad = []
    py, cpp = py["coherent_ring"], cpp.get("coherent_ring") or {}
    for chain in sorted(set(py) | set(cpp)):
        a, b = py.get(chain), cpp.get(chain)
        if a is None or b is None:
            if a is None and not b.get("windows"):
                continue  # a chain that only idles
            bad.append(
                ("chain", "%s: only in %s" % (chain, "C++" if a is None else "Python"))
            )
            continue
        for k in ("windows", "fleet_now", "insts"):
            if a[k] != b.get(k):
                msg = "py %s cpp %s" % (a[k], b.get(k))
                if k == "windows":
                    msg = _list_diff(a[k], b.get(k))
                bad.append((k, "%s %s: %s" % (chain, k, msg)))
        for u, order in a["prn_order"].items():
            got = (b.get("prn_order") or {}).get(u)
            if order != got:
                bad.append(
                    ("prn_order", "%s %s: py %s cpp %s" % (chain, u, order, got))
                )
        ha, hb = a["hops"], b.get("hops") or {}
        for u in sorted(set(ha) | set(hb)):
            pa, pb = ha.get(u), hb.get(u)
            if pa is None or pb is None:
                only = "C++" if pa is None else "Python"
                bad.append(("hops", "%s %s: only in %s" % (chain, u, only)))
                continue
            for prn in sorted(set(pa) | set(pb), key=int):
                x, y = pa.get(prn), pb.get(prn)
                if x != y:
                    bad.append(
                        ("hops", "%s %s PRN %s: %s" % (chain, u, prn, _list_diff(x, y)))
                    )
    return bad


def _list_diff(x, y):
    """Where two lists of windows or hops part."""
    if x is None or y is None:
        return "only in %s" % ("C++" if x is None else "Python")
    lens = "py has %d, cpp %d" % (len(x), len(y))
    if set(x) != set(y):
        return "%s; only py %s, only cpp %s" % (
            lens,
            sorted(set(x) - set(y))[:4],
            sorted(set(y) - set(x))[:4],
        )
    if len(x) != len(y):
        return "%s, some of them twice" % lens
    i = next(i for i in range(len(x)) if x[i] != y[i])
    return "the same ones in another order from entry %d: py %d, cpp %d" % (
        i,
        x[i],
        y[i],
    )


def coh_streams():
    """{name: frames}. "ext" is "main" and the frames that come after it."""
    main, extension = coh_main_stream()
    return {
        "main": main,
        "ext": main + extension,
        "epoch": coh_epoch_stream(30),
        "epoch-full": coh_epoch_stream(70),
        # A record lattice of over 1024 records, so a longer transform than the usual one; and
        # one of 20000, a chain back from three and a half minutes of nothing to track.
        "gap": coh_gap_stream(300),
        "gap-long": coh_gap_stream(5000),
    }


def coh_cases():
    """[(name, stream, CohCase, the Python arm's stream, its CohCase)]. The last two are the
    first two except where the C++ is to answer from a ring that has moved on."""
    base = CohCase()
    last = COH_FIRST_WIN + COH_STEPS - 1
    lead = COH_LEADER.split(".")[0]
    out = []

    def add(name, stream, case, py_stream=None, py_case=None):
        out.append((name, stream, case, py_stream or stream, py_case or case))

    for want in (None, COH_WANT):
        for exclude in ((), (lead,)):
            for seed in COH_SEEDS:
                name = "%s/%s/seed %d" % (
                    "all PRNs" if want is None else "%d PRNs" % len(want),
                    "none fenced" if not exclude else lead + " fenced",
                    seed,
                )
                add(name, "main", CohCase(prns=want, exclude=exclude, seed=seed))
    # Every parameter, one at a time and away from its default.
    add("lag 0", "main", base._replace(lag=0))
    add("lag 3, 9 windows", "main", base._replace(lag=3, n_win=9, min_rec=8))
    add("3 windows, 12 records", "main", base._replace(n_win=3, min_rec=4))
    add("min-inst 2", "main", base._replace(min_inst=2))
    add("min-rec 70", "main", base._replace(min_rec=70))
    add("floor-margin 9", "main", base._replace(floor_margin=9.0))
    add("hop-rate x1.1", "main", base._replace(hop_rate=1.1 * HOP_RATE_HZ))
    # A node's name is matched whole: this one is a prefix of every sender's.
    add("a prefix fenced", "main", base._replace(exclude=("cx4",)))
    add("two nodes fenced", "main", base._replace(exclude=("cx19", lead)))
    # win_hi: older than the lag would take, on a window only the leader holds, on a ring that
    # has moved on since the Python arm read it, past the newest, and before the oldest.
    add("win-hi 11 back", "main", base._replace(win_hi=last - 11))
    add("win-hi, fenced", "main", base._replace(win_hi=last - 4, exclude=(lead,)))
    add("win-hi, later ring", "ext", base._replace(win_hi=last), "main", base)
    add("win-hi past the end", "main", base._replace(win_hi=last + 9))
    add("win-hi before all", "main", base._replace(win_hi=COH_FIRST_WIN - 1))
    # The ring: the whole of it after eviction, gaps, and both ways through a re-base.
    add("evicting ring", "main", base._replace(n_win=64, depth=65))
    add("gap of 300 windows", "gap", base)
    add("gap of 5000 windows", "gap-long", base)
    add("re-base", "epoch", base._replace(n_win=base.depth, lag=0))
    add("re-base, full ring", "epoch-full", base._replace(n_win=65, lag=0, depth=65))
    return out


class CohPython(object):
    """The Python arm over the fixture, each client built once."""

    def __init__(self, streams):
        self.streams = streams
        self._clients = {}

    def client(self, stream, case):
        # The broker's ring is deeper than the gather's. The two are given one depth where a
        # case is about running out of it.
        depth = case.depth if case.depth != CohCase().depth else None
        key = (stream, depth, case.exclude)
        if key not in self._clients:
            self._clients[key] = coh_client(self.streams[stream], depth, case.exclude)
        return self._clients[key]

    def answer(self, stream, case):
        return python_coherent(self.client(stream, case), case)

    def source(self, stream, chain, case):
        return coh_source(self.client(stream, case), chain, case)


def _moved(a, b, key):
    """Does one PRN's number differ by more than the gate forgives?"""
    return abs(a[key] - b[key]) > 1e-6 * max(abs(a[key]), abs(b[key]))


def _reordered(d, *swap):
    """`d` with two of its keys in each other's place."""
    a, b = swap
    keys = [{a: b, b: a}.get(k, k) for k in d]
    return {k: d[k] for k in keys}


def coh_fixture_problems(arm):
    """(problems, facts). Every property the coherent legs rely on, shown with the Python arm
    alone: that the case is in the stream, and that getting it wrong would move the answer.
    """
    problems, facts = [], []
    S = _MainStream

    def need(ok, what):
        if not ok:
            problems.append("coherent: " + what)

    base = CohCase()
    fenced = base._replace(exclude=(COH_LEADER.split(".")[0],))
    main = arm.streams["main"]
    for chain in ("gps_l5", "gal_e5a"):
        wins, got, now = arm.source("main", chain, base)
        ans = coh_estimate(got, now, base)
        need(len(wins) == base.n_win, "%s: %d windows selected" % (chain, len(wins)))
        need(list(got) != sorted(got), "%s: senders arrive in tag order" % chain)

        # The late sender: its frames land three windows behind, and the answer uses them.
        newest, behind = 0, collections.defaultdict(int)
        in_time = []
        for f in (f for f in main if f.chain == chain):
            present = telem._HDR.unpack_from(f.buf, 0)[13]
            if present and telem._HDR.unpack_from(f.buf, 0)[1] == telem._VERSION:
                behind[f.inst] = max(behind[f.inst], newest - f.win)
                newest = max(newest, f.win)
                if f.win >= newest:
                    in_time.append(f)
        need(behind[COH_LAGGARD] >= 3, "%s: %s is not late" % (chain, COH_LAGGARD))
        prompt = coh_client(in_time)
        a2 = coh_estimate(*coh_source(prompt, chain, base)[1:], base)
        need(
            COH_LAGGARD in ans[4]["per_inst"] and COH_LAGGARD not in a2[4]["per_inst"],
            "%s: dropping the late frames does not lose %s" % (chain, COH_LAGGARD),
        )
        n_late = (ans[4]["n_src"], a2[4]["n_src"])

        # The order inversion: PRNs keyed by first record with energy, not by number.
        prn, inst = S.INVERTED
        need(
            next(iter(got[inst])) != prn and min(got[inst]) == prn,
            "%s: PRN %d is not created after a higher one on %s" % (chain, prn, inst),
        )
        a2 = coh_estimate(
            {u: dict(sorted(p.items())) for u, p in got.items()}, now, base
        )
        need(
            _moved(ans[4], a2[4], "floor"),
            "%s: the PRN order is not in the floor" % chain,
        )

        # The repeated hop: overwritten where it first stood.
        u, ago = S.REPEAT
        w = COH_FIRST_WIN + COH_STEPS - 1 - ago
        sets = arm.client("main", base)
        hops = [
            [f.hop(r) for r in range(f.n_rec) if f.has_record(r)]
            for f in (sets.frame_set(chain, x)[u] for x in (w - 1, w))
        ]
        rep = sorted(set(hops[0]) & set(hops[1]))
        need(rep, "%s: no hop of %s repeats" % (chain, u))
        if rep:
            first = sets.frame_set(chain, w - 1)[u].row(hops[0].index(rep[0]), 4)
            e = first[telem.REC_P_ENERGY]
            need(
                got[u][4][rep[0]][0]
                != complex(first[telem.REC_P_RE] / e, first[telem.REC_P_IM] / e),
                "%s: the repeated hop repeats its value" % chain,
            )
            g2 = {i: {p: dict(d) for p, d in per.items()} for i, per in got.items()}
            for d in g2[u].values():
                for h in rep:
                    if h in d:
                        d[h] = d.pop(h)
            a2 = coh_estimate(g2, now, base)
            need(
                _moved(ans[4], a2[4], "floor"),
                "%s: the repeated hop's place is not in the floor" % chain,
            )

        # The frame sent twice: the later one counts, in the earlier one's place. It is in the
        # oldest window selected, whose order of arrival is the senders' order.
        sent = [f for f in main if (f.chain, f.win) == (chain, wins[0])]
        twice = [
            k for k, n in collections.Counter(f.inst for f in sent).items() if n == 2
        ]
        need(len(twice) == 1, "%s: %s send window %d twice" % (chain, twice, wins[0]))
        if twice:
            f = [f for f in sent if f.inst == twice[0]][-1]
            f = telem.TelemFrame(telem._HDR.unpack_from(f.buf, 0), f.buf, 0.0)
            p = next(iter(got[twice[0]]))
            r = next(r for r in range(N_REC) if f.hop(r) in got[twice[0]][p])
            row = f.row(r, p)
            e = row[telem.REC_P_ENERGY]
            need(
                got[twice[0]][p][f.hop(r)][0]
                == complex(row[telem.REC_P_RE] / e, row[telem.REC_P_IM] / e),
                "%s: %s's second frame does not count" % (chain, twice[0]),
            )
            g2 = {u: d for u, d in got.items() if u != twice[0]}
            a2 = coh_estimate(dict(g2, **{twice[0]: got[twice[0]]}), now, base)
            need(
                list(got)[-1] != twice[0] and _moved(ans[4], a2[4], "floor"),
                "%s: the place of a frame sent twice is not in the floor" % chain,
            )

        # Shedding: a sender under min_rec, and one of two that tie, by order of arrival.
        shared = dict(ans[S.SHORT[0]]["dropped"])
        need(
            0 < shared.get(S.SHORT[1], 0) < base.min_rec,
            "%s: PRN %d drops %s" % (chain, S.SHORT[0], shared),
        )
        shed = ans[S.SPLIT[0]]["dropped"]
        need(
            len(shed) == 1 and shed[0][0] in S.SPLIT[1:] and shed[0][1] >= base.min_rec,
            "%s: PRN %d sheds %s" % (chain, S.SPLIT[0], shed),
        )
        a2 = coh_estimate(_reordered(got, *S.SPLIT[1:]), now, base)
        need(
            a2[S.SPLIT[0]]["dropped"]
            == [(u, shed[0][1]) for u in S.SPLIT[1:] if u != shed[0][0]],
            "%s: PRN %d sheds %s in either order of arrival: no tie"
            % (chain, S.SPLIT[0], shed),
        )
        lone = ans[S.LONE[0]]["dropped"]
        need(lone == [(S.LONE[1], 0)], "%s: PRN %d drops %s" % (chain, S.LONE[0], lone))

        # The alignment reference: the first to arrive of two equally energetic senders.
        esum = {u: sum(e for _a, e in got[u][9].values()) for u in got if 9 in got[u]}
        a2 = coh_estimate(_reordered(got, *COH_TIED), now, base)
        need(
            max(esum, key=esum.get) in COH_TIED and _moved(ans[9], a2[9], "align"),
            "%s: the energy tie does not decide PRN 9's reference" % chain,
        )

        # The rate: near PRN 9's, off the bins' centres and off the tie between two; negative
        # with its halves apart; and refused off one lattice.
        off = ans[9]["rate_hz"] / COH_BIN_HZ
        need(
            abs(off - COH_SATS[9].ramp) < 1.0 and 0.15 < abs(off - round(off)) < 0.45,
            "%s: PRN 9's rate is %.3f bins" % (chain, off),
        )
        need(
            ans[27]["rate_hz"] < 0.0 < ans[27]["rate_sigma_hz"],
            "%s: PRN 27's rate is %r +- %r"
            % (chain, ans[27]["rate_hz"], ans[27]["rate_sigma_hz"]),
        )
        need(ans[12]["rate_hz"] is None, "%s: PRN 12 has a rate" % chain)

        # Zeros and exact numbers.
        need(
            S.DARK[1] in got
            and S.DARK[0] in got[S.DARK[1]]
            and S.DARK[1] not in ans[S.DARK[0]]["per_inst"]
            and S.DARK[1] not in dict(ans[S.DARK[0]]["dropped"]),
            "%s: the dark sender is not silently left out" % chain,
        )
        hop = (COH_FIRST_WIN + COH_STEPS - 1 - S.BLANK[1]) * N_REC + S.BLANK[2]
        hop *= HOPS_PER_RECORD
        blank = [
            d[S.BLANK[0]].get(hop, (1,))[0] for d in got.values() if S.BLANK[0] in d
        ]
        need(sum(a == 0 for a in blank) >= 5, "%s: no blank record" % chain)
        need(
            sum(S.DARK_REF[0] in d for d in got.values()) >= 5
            and S.DARK_REF[0] not in ans,
            "%s: PRN %d is solved against a dark reference" % (chain, S.DARK_REF[0]),
        )
        need(
            ans[S.EXACT]["deep_snr"] == 0.0 and ans[S.EXACT]["align"] > 0.999,
            "%s: PRN %d has a residual: %r" % (chain, S.EXACT, ans[S.EXACT]),
        )
        n11 = sum(S.TWO_SENDERS[0] in d for d in got.values())
        need(
            0 < n11 < base.min_inst and S.TWO_SENDERS[0] not in ans,
            "%s: PRN %d is on %d senders" % (chain, S.TWO_SENDERS[0], n11),
        )

        # Frames that are not to count: idle ones, and one on another wire format. Either
        # would open the newest window and move the selection by one.
        top = arm.client("main", base).windows(chain, lag=0)[-1]
        idle = [f.win for f in main if f.chain == chain and f.win > top]
        need(len(idle) == 2, "%s: %d frames newer than the ring" % (chain, len(idle)))
        need(
            arm.client("main", base).bad == 2, "a frame on another wire format was kept"
        )
        need(COH_IDLE not in got, "%s: the idle sender is an instance" % chain)

        # The fenced leader: it holds the newest window alone.
        wf, _g, _n = arm.source("main", chain, fenced)
        need(wf[-1] == wins[-1] - 1, "%s: fencing the leader moves no window" % chain)

        # A sender with no wanted PRN: an instance all the same, and the fleet's newest hop.
        _w, g2, n2 = arm.source("main", chain, base._replace(prns=COH_WANT))
        others = max(
            max(d) for per in got.values() for p, d in per.items() if p not in (30, 31)
        )
        need(
            g2.get(COH_OTHER) == {} and n2 == now > others,
            "%s: %s does not carry the newest hop alone" % (chain, COH_OTHER),
        )
        yes = sorted(p for p, v in ans.items() if v["present"])
        facts.append(
            "  %-8s %d PRNs, present %s, floor %.3g; n_src %d (%d without late frames); PRN 9 "
            "%+.4f Hz = bin %+.2f, PRN 27 %+.4f +- %.2g Hz; shed %s"
            % (
                chain,
                len(ans),
                yes,
                ans[4]["floor"],
                n_late[0],
                n_late[1],
                ans[9]["rate_hz"],
                off,
                ans[27]["rate_hz"],
                ans[27]["rate_sigma_hz"],
                ", ".join("%s with %d" % d for d in shed + ans[S.SHORT[0]]["dropped"]),
            )
        )

    # The frame with two rows for one PRN.
    f = next(
        f
        for f in main
        if f.chain == "gps_l5"
        and f.inst == S.TWICE[0]
        and f.win == COH_FIRST_WIN + COH_STEPS - 1 - S.TWICE[1]
    )
    f = telem.TelemFrame(telem._HDR.unpack_from(f.buf, 0), f.buf, 0.0)
    r0 = next(r for r in range(N_REC) if f.has_record(r))
    at = telem._HDR_BYTES + r0 * f.n_prn * f.row_total * 4
    rows = [
        struct.unpack_from("<f", f._buf, at + p * f.row_total * 4)[0]
        for p in range(f.n_prn)
    ]
    need(
        rows.count(4.0) == 2 and f._index()[4] == len(rows) - 1 - rows[::-1].index(4.0),
        "no frame has two rows for PRN 4",
    )

    # The ring: evicting, cleared by a re-base in both ways, and across a gap.
    ring = arm.client("main", base._replace(depth=65)).windows("gps_l5", lag=0)
    need(len(ring) == 65 and ring[0] > COH_FIRST_WIN, "nothing is evicted at depth 65")
    first = {}
    for name, depth in (("epoch", 128), ("epoch-full", 65)):
        c = arm.client(name, base._replace(depth=depth))
        w = c.windows("gps_l5", lag=0)
        need(c.epoch_resets == 1, "%s: %d epoch resets" % (name, c.epoch_resets))
        need(w[-1] == 25, "%s: the ring ends at window %d" % (name, w[-1]))
        first[name] = w[0]
    # Cleared by window 9's first frame, the eighth to open a window, after which the laggard
    # opens 6; and in a full ring by the eighth frame, window 6's, after which it opens 3.
    need(
        first == {"epoch": 6, "epoch-full": 3}, "the re-based rings start at %s" % first
    )
    G = _GapStream
    for name in ("gap", "gap-long"):
        wins, got, now = arm.source(name, "gps_l5", base)
        ans = coh_estimate(got, now, base)
        n_rec = [len(d[G.GONE]) for d in got.values() if G.GONE in d]
        need(
            G.GONE not in ans
            and len(n_rec) >= base.min_inst
            and min(n_rec) >= base.min_rec,
            "%s: PRN %d is not left out for its age alone" % (name, G.GONE),
        )
        prn, u, _n = G.STALE_ANCHOR
        kept = [len(d[prn]) for i, d in got.items() if prn in d and i != u]
        need(
            prn not in ans
            and len(got[u][prn]) < base.min_rec
            and len(kept) >= base.min_inst
            and min(kept) >= base.min_rec,
            "%s: PRN %d is not declined for its stale anchor" % (name, prn),
        )
        need(
            9 in ans
            and ans[9]["rate_hz"] is not None
            and (wins[-1] - wins[0]) * N_REC > 1024,
            "%s: PRN 9 has no rate across the gap" % name,
        )

    # Every case: the threshold is not close, the answer does not hang on the last bits, and
    # the parameters it sets change it.
    n_yes = n_no = 0
    seen = {}
    for name, _s, _c, stream, case in coh_cases():
        ref = arm.answer(stream, case)
        for chain, rep in ref["coherent"].items():
            for prn, v in rep["prns"].items():
                t = case.floor_margin * v["floor"]
                need(
                    abs(v["deep_snr"] - t) > 1e-6 * t,
                    "%s: %s PRN %s is on the threshold" % (name, chain, prn),
                )
                n_yes += v["present"]
                n_no += not v["present"]
        shaken = _shaken(arm, stream, case)
        bad = compare_coherent(ref, shaken, rel=1e-6)
        need(not bad, "%s: 1e-11 on the prompts moves %s" % (name, bad[:2]))
        key = json.dumps([stream, ref["coherent"]], sort_keys=True)
        # These two are to give the first case's answer.
        if name not in ("a prefix fenced", "win-hi, later ring"):
            need(key not in seen, "%s and %s have one answer" % (name, seen.get(key)))
            seen[key] = name
    need(
        arm.answer("ext", base)["coherent"] != arm.answer("main", base)["coherent"],
        "the later frames change nothing even without win_hi",
    )
    need(n_yes > 50 and n_no > 50, "present is %d true, %d false" % (n_yes, n_no))
    facts.append(
        "  %d cases: %d rows present, %d not, none within 1e-6 of the threshold, and none "
        "moved by 1e-11 on the prompts" % (len(coh_cases()), n_yes, n_no)
    )
    return problems, facts


def _shaken(arm, stream, case):
    """The Python answer with every prompt multiplied by 1 + O(1e-11): what it may move by if
    the C++ is to agree at 1e-9 with its sums in another order."""
    rng = random.Random(7)
    out = arm.answer(stream, case)
    for chain, rep in out["coherent"].items():
        _w, got, now = arm.source(stream, chain, case)
        for per in got.values():
            for prn, d in per.items():
                if prn == _MainStream.EXACT:
                    continue  # exact on purpose: any error is all of its residual
                for h, (a, e) in d.items():
                    z = complex(1.0 + rng.gauss(0.0, 1e-11), rng.gauss(0.0, 1e-11))
                    d[h] = (a * z, e)
        rep["prns"] = json.loads(json.dumps(coh_estimate(got, now, case)))
    return out


def _coh_verdicts(ref, cpp):
    """{leg: [(field, message)]} for one case's two answers."""
    diffs = compare_coherent(ref, cpp)
    return {
        "COH-RING": compare_coh_ring(ref, cpp),
        "COHERENT": [d for d in diffs if d[0] != "floor"],
        "COH-NULL": [d for d in diffs if d[0] == "floor"],
    }


def _headroom(py, cpp):
    """The largest relative difference in any float both arms give."""
    worst = 0.0
    for chain, rep in py["coherent"].items():
        for prn, x in rep["prns"].items():
            y = cpp["coherent"][chain]["prns"][prn]
            pairs = [(x[k], y[k]) for k in COH_FLOATS + COH_RATES]
            pairs += [(v, y["per_inst"][u]) for u, v in x["per_inst"].items()]
            for a, b in pairs:
                if a and b:
                    worst = max(worst, abs(a - b) / max(abs(a), abs(b)))
    return worst


def _drop_lag(ref):
    """win_hi overrides the lag, so what a reply says of the lag is open."""
    for rep in ref["coherent"].values():
        rep.pop("lag", None)


def run_coherent(args, tmp):
    """The coherent legs: 0 on a pass, 1 on a FAIL, 3 on a FIXTURE PROBLEM. A failing case does
    not stop the ones after it: which of them fail says where the arms part."""
    streams = coh_streams()
    arm = CohPython(streams)
    problems, facts = coh_fixture_problems(arm)
    print(
        "\ncoherent fixture: %s"
        % ", ".join("%s %d frames" % (n, len(f)) for n, f in streams.items())
    )
    for line in facts:
        print(line)
    if problems:
        for p in problems:
            print("FIXTURE PROBLEM: %s" % p)
        return 3
    paths = {}
    for name, frames in streams.items():
        paths[name] = os.path.join(tmp, "coh_%s.bin" % name)
        write_stream(paths[name], [(f.buf, f.chain) for f in frames])

    legs = {"COH-RING": [], "COHERENT": [], "COH-NULL": []}  # leg -> failing cases
    n_rows = n_hops = 0
    worst = 0.0
    floors = {}
    cases = coh_cases()
    for name, stream, case, py_stream, py_case in cases:
        ref = arm.answer(py_stream, py_case)
        if case.win_hi is not None:
            _drop_lag(ref)
        try:
            cpp = cpp_coherent(args.exe, paths[stream], case)
        except CppFailed as e:
            cpp, verdict = None, {leg: [("abort", str(e))] for leg in legs}
        else:
            verdict = _coh_verdicts(ref, cpp)
            if stream == "main" and case == CohCase(seed=case.seed):
                floors[case.seed] = {
                    c: next(
                        (v.get("floor") for v in rep.get("prns", {}).values()), None
                    )
                    for c, rep in (cpp.get("coherent") or {}).items()
                }
        if not any(verdict.values()):
            worst = max(worst, _headroom(ref, cpp))
        for leg, bad in verdict.items():
            if bad:
                legs[leg].append(
                    (name, bad, coh_command(args.exe, paths[stream], case))
                )
        if args.keep or any(verdict.values()):
            for who, ans in (("python", ref), ("cpp", cpp)):
                tag = re.sub(r"[^A-Za-z0-9]+", "-", name)
                with open(os.path.join(tmp, "coh_%s.%s.json" % (tag, who)), "w") as fh:
                    json.dump(ans, fh, indent=1)
        n_rows += sum(len(r["prns"]) for r in ref["coherent"].values())
        n_hops += sum(
            len(h)
            for r in ref["coherent_ring"].values()
            for per in r["hops"].values()
            for h in per.values()
        )

    # The null is seeded: another seed gives another floor.
    for chain in ("gps_l5", "gal_e5a"):
        got = [f.get(chain) for f in floors.values()]
        if len(set(got)) != len(COH_SEEDS):
            legs["COH-NULL"].append(
                (
                    "seeds",
                    [
                        (
                            "floor",
                            "%s: the C++ floors at %d seeds are %s"
                            % (chain, len(COH_SEEDS), got),
                        )
                    ],
                    [],
                )
            )
    what = {
        "COH-RING": "windows, sender and PRN order, %d hops in order and fleet_now exact"
        % n_hops,
        "COHERENT": "%d PRN rows: floats to 1e-9 (largest difference %.1g), PRNs, n_src, "
        "n_rec, present, dropped and per_inst keys exact" % (n_rows, worst),
        "COH-NULL": "the null's floor to 1e-9 at every seed, and another at each",
    }
    for leg, failing in legs.items():
        if not failing:
            print("%s PASS -- %d cases; %s." % (leg, len(cases), what[leg]))
            continue
        print("%s FAIL -- %d of %d cases:" % (leg, len(failing), len(cases)))
        for name, bad, cmd in failing:
            print("  %s: %d disagreement(s)" % (name, len(bad)))
            for field, msg in bad[:3]:
                print("    %-14s %s" % (field, msg))
            if cmd:
                print("    " + " ".join(cmd))
    rc = 1 if any(legs.values()) else 0

    # The collation is TelemClient's and not FleetDll's: a sender whose frames come after their
    # window has closed is LATE to the fold and a source of the estimate.
    # Each frame once here, and PRN 9, which has one row in each: the fold adds a frame that is
    # sent again and a second row for a PRN, where the ring keeps the last.
    base = CohCase()
    once = {(f.chain, f.inst, f.win): f for f in streams["main"]}
    path = os.path.join(tmp, "coh_once.bin")
    write_stream(path, [(f.buf, f.chain) for f in once.values()])
    try:
        cpp = cpp_coherent(args.exe, path, base)
    except CppFailed as e:
        cpp = {}
        print("COH-LATE: %s" % e)
    fold = cpp_arm(args.exe, path, base.n_win, base.min_inst, taps_win=base.n_win)
    counts = {}
    for chain in ("gps_l5", "gal_e5a"):
        row = cpp.get("coherent", {}).get(chain, {}).get("prns", {}).get("9", {})
        counts[chain] = (
            row.get("n_src", 0),
            fold["taps"].get(chain, {}).get("9", {}).get("n_inst", 0),
        )
    if all(n_src > n_inst > 0 for n_src, n_inst in counts.values()):
        print(
            "COH-LATE PASS -- PRN 9 (n_src, FleetDll's n_inst): %s; the fold drops the late "
            "sender and the estimate keeps it." % counts
        )
    else:
        print(
            "COH-LATE FAIL -- PRN 9 (n_src, FleetDll's n_inst): %s, want n_src > n_inst > 0 "
            "on both chains: the late sender is not in the estimate." % counts
        )
        rc = 1
    if args.self_test:
        rc = max(rc, coh_self_test(args, tmp, arm, paths))
    return rc


def _present(frame, bits):
    """`frame` with another map of filled record slots."""
    hdr = list(telem._HDR.unpack_from(frame.buf, 0))
    hdr[13] = bits
    return frame._replace(buf=telem._HDR.pack(*hdr) + frame.buf[telem._HDR_BYTES :])


def _with(frames, i, f):
    return frames[:i] + [f] + frames[i + 1 :]


class CohPoke(NamedTuple):
    """One input changed for the C++ arm alone."""

    what: str
    must: dict  # leg -> the fields it must see move
    frames: Optional[list] = None  # the C++ arm's stream, None = the Python arm's
    case: CohCase = CohCase()
    stream: str = "main"  # the Python arm's
    ref: CohCase = CohCase()
    may: Optional[frozenset] = None  # the only other fields that may move, None = any


def coh_pokes(arm):
    S = _MainStream
    base = CohCase()
    last = COH_FIRST_WIN + COH_STEPS - 1
    main = arm.streams["main"]

    def at(inst, win):
        return next(
            i
            for i, f in enumerate(main)
            if (f.chain, f.inst, f.win) == ("gps_l5", inst, win)
        )

    def every(prn, first, fn):
        """The stream with fn(P_re, P_im, win) for `prn`'s prompts on gps_l5, in the windows
        from `first` to the last the fleet reaches."""
        return [
            (
                poke_prompt(f, prn, range(N_REC), lambda re_, im_: fn(re_, im_, f.win))
                if f.chain == "gps_l5"
                and first <= f.win <= last
                and f.inst not in (COH_OTHER, COH_IDLE)
                else f
            )
            for f in main
        ]

    def turn(re_, im_, win):
        z = complex(re_, im_) * cmath.exp(1j * (win - last + 8))
        return z.real, z.imag

    one = at("cx19.0", last - 10)
    late = at(COH_LAGGARD, last - 3)
    idle = at("cx19.0", last + 2)
    # The first arrivals of the oldest window selected, after the leader's, in the other order.
    first = [
        i
        for i, f in enumerate(main)
        if (f.chain, f.win) == ("gps_l5", last - 31) and f.inst != COH_IDLE
    ]
    swapped = list(main)
    swapped[first[1]], swapped[first[2]] = main[first[2]], main[first[1]]
    earlier = base._replace(win_hi=last - 11)
    whole = base._replace(n_win=base.depth, lag=0)
    return [
        CohPoke(
            "x1.01 on one record's P_re",
            {
                "COHERENT": {
                    "deep_snr",
                    "deep_amplitude",
                    "coh_frac",
                    "align",
                    "best_inst_snr",
                    "per_inst",
                    "rate_hz",
                }
            },
            _with(
                main,
                one,
                poke_prompt(main[one], 9, [2], lambda re_, im_: (1.01 * re_, im_)),
            ),
            may=frozenset(("rate_sigma_hz", "floor")),
        ),
        CohPoke(
            "PRN 9 turning over its last 8 windows",
            {"COHERENT": {"rate_hz", "rate_sigma_hz"}},
            every(9, last - 7, turn),
        ),
        CohPoke(
            "PRN 4 made noise",
            {"COHERENT": {"present"}},
            every(4, 0, lambda re_, im_, win: (re_ if win % 2 else -re_, 0.0)),
        ),
        CohPoke(
            "a sender missing",
            {"COH-RING": {"insts", "hops"}, "COHERENT": {"n_src", "per_inst", "insts"}},
            [f for f in main if f.inst != "cx27.0"],
        ),
        CohPoke(
            "the sender PRN 21 drops missing",
            {"COHERENT": {"dropped"}},
            [f for f in main if f.inst != S.SHORT[1]],
        ),
        CohPoke(
            "min_inst 2",
            {"COHERENT": {"prns"}},
            case=base._replace(min_inst=2),
        ),
        CohPoke(
            "a late frame missing",
            {"COH-RING": {"hops"}, "COHERENT": {"n_rec"}},
            main[:late] + main[late + 1 :],
        ),
        CohPoke(
            "two arrivals in the other order",
            {"COH-RING": {"insts"}, "COHERENT": {"insts"}, "COH-NULL": {"floor"}},
            swapped,
        ),
        CohPoke(
            "PRN 3 with energy in every record",
            {"COH-RING": {"prn_order", "hops"}, "COH-NULL": {"floor"}},
            [_energised(f, *S.INVERTED) for f in main],
        ),
        CohPoke(
            "a record in the idle sender's frame",
            {"COH-RING": {"windows"}},
            _with(main, idle, _present(main[idle], 1)),
        ),
        CohPoke(
            "the next seed",
            {"COH-NULL": {"floor"}},
            case=base._replace(seed=base.seed + 1),
            may=frozenset(("present",)),
        ),
        CohPoke(
            "the leader not fenced",
            {"COH-RING": {"windows", "insts"}, "COHERENT": {"win_hi", "insts"}},
            ref=base._replace(exclude=(COH_LEADER.split(".")[0],)),
        ),
        CohPoke(
            "win_hi one lower",
            {"COH-RING": {"windows"}, "COHERENT": {"win_lo", "win_hi", "fleet_now"}},
            case=earlier._replace(win_hi=earlier.win_hi - 1),
            ref=earlier,
        ),
        CohPoke(
            "a far-behind window fewer",
            {"COH-RING": {"windows"}},
            [f for f in arm.streams["epoch"] if f.win != 8],
            case=whole,
            stream="epoch",
            ref=whole,
        ),
    ]


def _energised(frame, prn, inst):
    """`frame` with an energy on every record of `prn`, if it is `inst`'s."""
    if frame.inst != inst or not telem._HDR.unpack_from(frame.buf, 0)[13]:
        return frame
    f = telem.TelemFrame(telem._HDR.unpack_from(frame.buf, 0), frame.buf, 0.0)
    if prn not in f._index():
        return frame
    buf = bytearray(frame.buf)
    for r in range(N_REC):
        off = telem._HDR_BYTES + (r * f.n_prn + f._index()[prn]) * f.row_total * 4
        off += telem.REC_P_ENERGY * 4
        if f.has_record(r) and struct.unpack_from("<f", buf, off)[0] <= 0.0:
            struct.pack_into("<f", buf, off, 96.0)
    return frame._replace(buf=bytes(buf))


def coh_self_test(args, tmp, arm, paths):
    """Each leg can fail: the C++ arm alone is given another input, and every leg that is there
    to notice must, on the fields it should. The arms must agree before the change, or a mismatch
    after it proves nothing."""
    path = os.path.join(tmp, "coh_poked.bin")
    moved_ever = set()
    noticed = collections.Counter()
    bad = []
    pokes = coh_pokes(arm)
    for p in pokes:
        write_stream(
            path, [(f.buf, f.chain) for f in p.frames or arm.streams[p.stream]]
        )
        ref = arm.answer(p.stream, p.ref)
        if p.ref.win_hi is not None:
            _drop_lag(ref)
        try:
            clean = _coh_verdicts(ref, cpp_coherent(args.exe, paths[p.stream], p.ref))
            if any(clean.values()):
                bad.append("%s: the arms part without it" % p.what)
                continue
            verdict = _coh_verdicts(ref, cpp_coherent(args.exe, path, p.case))
        except CppFailed as e:
            bad.append("%s: %s" % (p.what, e))
            continue
        moved = {leg: {field for field, _msg in v} for leg, v in verdict.items()}
        ever = set().union(*moved.values())
        moved_ever |= ever
        noticed.update(leg for leg, v in moved.items() if v)
        for leg, must in p.must.items():
            if not must <= moved[leg]:
                bad.append(
                    "%s: %s did not notice %s"
                    % (p.what, leg, sorted(must - moved[leg]))
                )
        extra = ever - set().union(*p.must.values()) - (p.may or set())
        if p.may is not None and extra:
            bad.append("%s: moved %s as well" % (p.what, sorted(extra)))
    if not set(COH_FIELDS) <= moved_ever:
        bad.append("no input moved %s" % sorted(set(COH_FIELDS) - moved_ever))
    if bad:
        for m in bad:
            print("COHERENT SELF-TEST FAIL: %s" % m)
        return 1
    print(
        "COHERENT SELF-TEST PASS -- %d inputs changed for the C++ arm alone, each noticed on "
        "the fields it should be (%s); every compared field moved at least once."
        % (len(pokes), ", ".join("%s failed %d" % kv for kv in sorted(noticed.items())))
    )
    return 0


def reference_problem():
    """Why the gnss_broker this gate imported is not the reference, or None. kotekan carries a
    copy of the package that is not kept up (its telem.py opens a window on an idle frame), and
    a gate run from there would hold the C++ to it."""
    tree = os.path.dirname(os.path.realpath(telem.__file__))
    for _ in ("gnss", "scripts", "python", "."):
        tree = os.path.dirname(tree)
    try:
        with open(os.path.join(tree, "pyproject.toml"), "rb") as fh:
            name = tomllib.load(fh)["project"]["name"]
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        name = None
    if name == "gnss-broker" and not os.path.isdir(
        os.path.join(tree, "lib", "stages", "gnss")
    ):
        return None
    return (
        "%s is not a gnss-broker checkout. The reference is gnss-broker's Python: run its "
        "scripts/gnss/fleetdll_gate.py, with KOTEKAN_SRC naming the kotekan tree to test."
        % tree
    )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--exe",
        help="the C++ arm (default: scripts/gnss/fleetdll in the kotekan tree, which "
        "kotekan_src finds)",
    )
    ap.add_argument(
        "--n-win",
        type=int,
        default=4,
        help="windows each arm averages (default %(default)s): GnssFleetTrim's n_win "
        "for the C++ arm, the broker's --telem-windows for the Python arm",
    )
    ap.add_argument("--min-instances", type=int, default=2)
    ap.add_argument(
        "--windows",
        type=int,
        default=12,
        help="windows in the fixture (default %(default)s)",
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="also perturb one channel and require both arms to agree with each other "
        "and differ from the clean answer, then move one sender's REC_PHI0 and require "
        "the lobe power to move",
    )
    ap.add_argument(
        "--keep",
        help="directory to write the fixture streams, both arms' answers and the trim "
        "stores to, and leave them in (default: a temp dir, removed after a pass)",
    )
    ap.add_argument(
        "--no-build",
        action="store_true",
        help="skip the default rebuild (site/build_tool.sh fleetdll) and run --exe as "
        "it is, e.g. to bisect a binary you built on purpose. The rebuild is the default "
        "because a binary on an older wire format reads as a disagreement, not as a "
        "stale binary",
    )
    ap.add_argument(
        "--legs",
        choices=("all", "fold", "coherent"),
        default="all",
        help="run FleetDll's legs, the coherent estimate's, or both (default)",
    )
    args = ap.parse_args()

    print("reference: %s" % os.path.realpath(telem.__file__))
    wrong = reference_problem()
    if wrong:
        raise SystemExit(wrong)

    # Build first rather than trust the binary that is there: `fleetdll` is a symlink to a
    # per-host build (build_tool.sh writes $N.$HOST so hosts sharing this NFS tree do not
    # clobber each other), so an existing path only says someone built it, from some source.
    # A binary on an older wire format rejects every frame as BAD_HEADER, which this gate
    # reports as "Python has a row, C++ does not", not as a stale binary.
    # fleetdll.cpp and build_tool.sh are kotekan's, and the build is given the same tree for
    # the headers it compiles against.
    if not args.no_build:
        try:
            tool = kotekan_src.src("scripts", "gnss", "site", "build_tool.sh")
            b = subprocess.run(
                [tool, "fleetdll"],
                capture_output=True,
                text=True,
                cwd=kotekan_src.src("scripts", "gnss"),
                env=dict(os.environ, KOTEKAN_SRC=kotekan_src.SRC),
            )
        except (OSError, kotekan_src.NotFound) as e:
            raise SystemExit("site/build_tool.sh fleetdll FAILED: %s" % e)
        if b.returncode != 0:
            raise SystemExit(
                "%s fleetdll FAILED:\n%s\n%s"
                % (tool, b.stdout[-2000:], b.stderr[-2000:])
            )
    if args.exe is None:
        args.exe = kotekan_src.src("scripts", "gnss", "fleetdll")
    if not os.path.exists(args.exe):
        raise SystemExit(
            "no %s -- build it with kotekan's scripts/gnss/site/build_tool.sh fleetdll"
            % args.exe
        )

    tmp = args.keep or tempfile.mkdtemp(prefix="fleetdll_gate-")
    os.makedirs(tmp, exist_ok=True)
    rc = 1
    try:
        rcs = []
        if args.legs != "coherent":
            rcs.append(run_gate(args, tmp))
        if args.legs != "fold":
            rcs.append(run_coherent(args, tmp))
        # A fixture that does not test what it claims outranks what was found with it.
        rc = max(rcs)
    finally:
        # A run that fails, or that the C++ arm aborts, keeps its fixture and says where.
        if rc == 0 and not args.keep:
            for f in os.listdir(tmp):
                os.remove(os.path.join(tmp, f))
            os.rmdir(tmp)
        else:
            print("kept in %s" % tmp)
    return rc


def run_gate(args, tmp):
    """Every FleetDll leg, on fixtures written to `tmp`: 0 on a pass, 1 on a FAIL, 3 on a FIXTURE
    PROBLEM."""
    path = os.path.join(tmp, "frames.bin")

    frames = build_fixture(args.windows)
    write_stream(path, frames)
    py = python_arm(frames, args.n_win, args.min_instances)
    cpp = cpp_arm(args.exe, path, args.n_win, args.min_instances)

    print(
        "fixture: %d frames, %d windows, %d instances, %d B/frame"
        % (len(frames), args.windows, len(INSTANCES), len(frames[0][0]))
    )
    print(
        "         C++ read %d, closed %s, late %d"
        % (
            cpp["frames"],
            {k: v["windows_closed"] for k, v in cpp["chains"].items()},
            cpp["late_frames"],
        )
    )
    for line in describe(py):
        print(line)

    # Before believing a match, check that the fixture produced something a mismatch could
    # show in: several PRNs, a spread of discriminators, and the min_instances exclusion biting.
    problems = []
    for chain, rows in py.items():
        if len(rows) < 4:
            problems.append("%s produced only %d rows" % (chain, len(rows)))
        if (
            rows
            and max(v["disc"] for v in rows.values())
            - min(v["disc"] for v in rows.values())
            < 0.2
        ):
            problems.append(
                "%s discriminators span < 0.2 -- the fixture is degenerate" % chain
            )
        if 11 in rows:
            problems.append(
                "%s PRN 11 was NOT excluded -- min_instances is not being applied,"
                " so the gate is not testing what it claims" % chain
            )
        # PRN 20 is complete on odd windows only: it must be present, and with fewer records
        # than an always-complete PRN. Present with as many says the gate is per PRN, not per
        # record; absent says it is per PRN the other way round.
        if 20 not in rows or 4 not in rows:
            problems.append(
                "%s PRN 20 or PRN 4 missing -- the half-complete PRN did not reach"
                " the answer" % chain
            )
        elif not 0 < rows[20]["n_rec"] < rows[4]["n_rec"]:
            problems.append(
                "%s PRN 20 n_rec %d vs PRN 4 %d -- the record-level completeness"
                " gate did not bite PER RECORD"
                % (chain, rows[20]["n_rec"], rows[4]["n_rec"])
            )
    if problems:
        for p in problems:
            print("FIXTURE PROBLEM: %s" % p)
        return 3

    bad = compare(py, cpp)
    if args.keep:
        with open(os.path.join(tmp, "python.json"), "w") as fh:
            json.dump(
                {c: {str(k): v for k, v in r.items()} for c, r in py.items()},
                fh,
                indent=2,
                default=str,
            )
        with open(os.path.join(tmp, "cpp.json"), "w") as fh:
            json.dump(cpp, fh, indent=2)

    if bad:
        print("\nFAIL -- %d disagreement(s):" % len(bad))
        for sev, msg in bad[:40]:
            print("  %-8s %s" % (sev, msg))
        if len(bad) > 40:
            print("  ... and %d more" % (len(bad) - 40))
        return 1
    n = sum(len(r) for r in py.values())
    print("\nPASS -- %d PRN rows agree across both arms on identical bytes." % n)

    # The one place the arms are meant to diverge, asserted here. A frame for an already-closed
    # window is folded by the Python store (it keys on `win` and amends a window still inside
    # the ring) and dropped by the C++ (a control loop cannot amend a step it has already
    # taken, and reopening a window would make the aggregate depend on arrival order). How
    # often it happens is a fact about the fleet: GnssFleetTrim's /get_stats serves
    # `late_frames`.
    late = frames + [frames[0]]  # replay the very first frame at the end of the stream
    p3 = os.path.join(tmp, "frames_late.bin")
    write_stream(p3, late)
    c3 = cpp_arm(args.exe, p3, args.n_win, args.min_instances)
    if c3["late_frames"] != 1:
        print(
            "FAIL -- a frame for a long-closed window was not counted as late "
            "(late_frames %d, expected 1)." % c3["late_frames"]
        )
        return 1
    if compare(py, c3):
        print(
            "FAIL -- a late frame changed the C++ answer. It must be dropped, not folded: "
            "folding it makes the aggregate depend on arrival order."
        )
        return 1
    print("LATE-FRAME PASS -- counted (1) and dropped; the answer is unchanged.")

    # ---- The per-PRN / per-channel lobe taps ----------------------------------------------
    # A tighter comparison than the discriminator legs above: disc and q are ratios, so a
    # common factor on E, P and L cancels and a whole class of fold error survives them. These
    # are the unreduced numbers.
    pt = python_taps(frames, args.n_win, args.min_instances)
    bad_t = compare_taps(pt, cpp)
    if bad_t:
        print("FAIL -- %d tap disagreement(s):" % len(bad_t))
        for sev, msg in bad_t[:12]:
            print("  %-11s %s" % (sev, msg))
        return 1
    n_it = sum(len(v) for v in pt.values())
    n_ch = sum(len(d["chan"]) for v in pt.values() for d in v.values())
    n_dup = {c: v.get("dup_chan") for c, v in cpp["chains"].items()}
    closed = {c: v["windows_closed"] for c, v in cpp["chains"].items()}
    if n_dup != closed:
        print(
            "FAIL -- one freq_id is carried by two senders in every window, so dup_chan must "
            "equal windows_closed: dup %s vs closed %s" % (n_dup, closed)
        )
        return 1
    if any(d["chan_dup"] != [DUP_FID] for v in pt.values() for d in v.values()):
        print(
            "FAIL -- Python did not list freq_id %d as duplicated on every PRN: %s"
            % (
                DUP_FID,
                {c: {p: d["chan_dup"] for p, d in v.items()} for c, v in pt.items()},
            )
        )
        return 1
    print(
        "TAPS PASS -- %d PRN lobe taps and %d per-channel rows agree, e/p/l/n_chan to 1e-9 "
        "and n_rec/n_inst/hop exactly; freq_id %d (two senders) dropped from the channel "
        "table and counted (%s)." % (n_it, n_ch, DUP_FID, n_dup)
    )

    # ---- xcoh means what it claims -----------------------------------------------------------
    # TAPS PASS says the arms agree on xcoh, not that xcoh is the statistic it claims to be.
    # Three streams settle that, each through both arms:
    #   co-phased  -- ramp 0: every sender's prompt sits on the common reference after the
    #                 exp(+i*phi0) rotation, so every PRN with signal must read ~1;
    #   noise      -- amp_scale 0: unrelated phasors, so every PRN must read ~0 (the main
    #                 fixture's "noise" PRNs are 2-sigma signals, not noise);
    #   reference loss -- the co-phased stream with one sender's phi0 moved pi on every row
    #                 of one PRN: that PRN's xcoh must fall, and only that PRN's.
    # The main fixture itself is not used: its within-sender ramp gives senders of different
    # channel counts different partial-sum phases, which is real arithmetic but not a
    # reference the statistic is meant to score.
    def _xc(frames):
        pth = os.path.join(tmp, "frames_xcoh.bin")
        write_stream(pth, frames)
        cpp_t = cpp_arm(args.exe, pth, args.n_win, args.min_instances)
        py_t = python_taps(frames, args.n_win, args.min_instances)
        bad = compare_taps(py_t, cpp_t)
        if bad:
            print("FAIL -- arms disagree on an XCOH stream: %s" % bad[:3])
            return None
        return {(c, p): d.get("xcoh") for c, v in py_t.items() for p, d in v.items()}

    co = _xc(build_fixture(args.windows, ramp=0.0))
    nz = _xc(build_fixture(args.windows, amp_scale=0.0))
    if co is None or nz is None:
        return 1
    if any(v is None for v in co.values()):
        print(
            "FAIL -- xcoh is None on a PRN two or more senders reached: %s"
            % sorted(k for k, v in co.items() if v is None)
        )
        return 1
    lo_sig = min(v for (c, p), v in co.items() if TARGETS[p][1] >= 0.4)
    hi_nz = max(abs(v) for v in nz.values() if v is not None)
    if lo_sig < 0.9 or hi_nz > 0.3:
        print(
            "FAIL -- xcoh does not read the reference: min over co-phased signal PRNs %.3f "
            "(want >= 0.9), max |xcoh| over pure-noise PRNs %.3f (want <= 0.3)"
            % (lo_sig, hi_nz)
        )
        return 1
    # the reference loss: sender 0's phi0 moved pi on every row of PRN 4, co-phased stream
    lost = []
    for buf, chain in build_fixture(args.windows, ramp=0.0):
        b = bytearray(buf)
        inst = telem._HDR.unpack_from(b)[17]
        if inst.rstrip(b"\0") == INSTANCES[0][0].encode():
            hdr = telem._HDR.unpack_from(b)
            n_rec, n_prn, row_total = hdr[2], hdr[3], hdr[15]
            for r in range(n_rec):
                for pi in range(n_prn):
                    base = telem._HDR_BYTES + (r * n_prn + pi) * row_total * 4
                    (prn_f,) = struct.unpack_from("<f", b, base + telem.REC_PRN * 4)
                    if int(prn_f) == 4:
                        off = base + telem.REC_PHI0 * 4
                        (v,) = struct.unpack_from("<f", b, off)
                        struct.pack_into("<f", b, off, v + math.pi)
        lost.append((bytes(b), chain))
    lo = _xc(lost)
    if lo is None:
        return 1
    for c in sorted({c for c, _ in co}):
        if not lo[(c, 4)] < co[(c, 4)] - 0.2:
            print(
                "FAIL -- %s PRN 4: one sender lost its reference and xcoh did not fall "
                "(%.3f -> %.3f)" % (c, co[(c, 4)], lo[(c, 4)])
            )
            return 1
        others = [
            abs(lo[(c, p)] - co[(c, p)])
            for (cc, p) in co
            if cc == c
            and p != 4
            and co[(cc, p)] is not None
            and lo.get((cc, p)) is not None
        ]
        if max(others) > 1e-9:
            print(
                "FAIL -- %s: moving PRN 4's phi0 on one sender moved another PRN's xcoh "
                "by %.3g" % (c, max(others))
            )
            return 1
    print(
        "XCOH PASS -- co-phased signal PRNs >= %.3f, pure noise <= %.3f in |xcoh|; one "
        "sender's reference loss on PRN 4 read %.2f -> %.2f and touched no other PRN."
        % (lo_sig, hi_nz, co[("gps_l5", 4)], lo[("gps_l5", 4)])
    )

    # ---- The per-record series (the served C/N0's input) --------------------------------
    pr = python_recs(frames, args.n_win)
    bad_r = compare_recs(pr, cpp)
    if bad_r:
        print("FAIL -- %d per-record disagreement(s):" % len(bad_r))
        for sev, msg in bad_r[:12]:
            print("  %-12s %s" % (sev, msg))
        return 1
    n_rr = sum(len(v) for ch in pr.values() for v in ch.values())
    print(
        "REC-SERIES PASS -- %d (window, slot, PRN) records agree, e/p/l to 1e-9 and "
        "n_inst/n_chan exactly." % n_rr
    )

    # ---- The shipping configuration: taps_win != n_win ---------------------------------
    # Production runs the loop on 2 windows and serves the broker 32. A gate run only at
    # taps_win == n_win would never touch the split, so both halves are asserted here:
    #   (a) the served taps deepen to the requested window count, and
    #   (b) the loop does not move. That is the risk of sharing one ring: if aggregate()
    #       walked the deeper slice, the discriminator would average taps_win windows where
    #       the policy asks for n_win, and every trim step would be formed on stale sky.
    deep = 2 * args.n_win
    c_deep = cpp_arm(args.exe, path, args.n_win, args.min_instances, taps_win=deep)
    if compare(py, c_deep):
        print(
            "FAIL -- deepening taps_win changed the discriminator. aggregate() must keep "
            "walking only the newest n_win of the ring."
        )
        return 1
    bad_d = compare_taps(python_taps(frames, deep, args.min_instances), c_deep)
    if bad_d:
        print("FAIL -- %d disagreement(s) at taps_win=%d:" % (len(bad_d), deep))
        for sev, msg in bad_d[:12]:
            print("  %-11s %s" % (sev, msg))
        return 1
    if c_deep.get("taps_win") != deep:
        print(
            "FAIL -- asked for taps_win %d, tool reports %s"
            % (deep, c_deep.get("taps_win"))
        )
        return 1
    print(
        "SPLIT-RING PASS -- taps deepen to %d windows and the %d-window loop is unmoved."
        % (deep, args.n_win)
    )

    # ---- The integrator -----------------------------------------------------------------
    # Two legs, kept separate because a single end-to-end comparison would let a fold error
    # and a recurrence error cancel:
    #   (a) the C++ disc at every window close matches Python's on the same window set;
    #   (b) Python's dll_integrate, driven by that disc series, reproduces the C++ trim series.
    # (b) alone would be circular without (a); (a) extends the discriminator leg above from
    # the last window to every window. Both run at GATE_NOBODY, where every armed window steps,
    # so every row has a discriminator to compare; the SKIP-RECURRENCE leg below covers the
    # leak-only rows.
    ARM = list(
        SIGNAL_PRNS
    )  # see SIGNAL_PRNS: the near-noise PRNs are never armed, only the real signals
    cpp2 = cpp_arm(args.exe, path, args.n_win, args.min_instances, arm=ARM)
    series = cpp2.get("series", {}).get("gps_l5", {})
    if not series:
        print(
            "FAIL -- the C++ integrator stepped on nothing. It was armed on %s." % ARM
        )
        return 1
    wins_seen = sorted({int(r[0]) for rows in series.values() for r in rows})
    pyd = python_disc_series(
        frames, "gps_l5", wins_seen, args.n_win, args.min_instances
    )

    bad_i = []
    n_disc = n_trim = 0
    for prn_s, rows in sorted(series.items()):
        prn = int(prn_s)
        trim = 0.0
        for win, disc, cpp_trim in rows:
            win = int(win)
            # (a) the discriminator, per window
            ref = pyd.get(win, {}).get(prn)
            if ref is None:
                bad_i.append(
                    "PRN %d win %d: C++ stepped, Python formed no discriminator"
                    % (prn, win)
                )
                continue
            if abs(ref - disc) > 1e-9 * max(1.0, abs(ref)):
                bad_i.append(
                    "PRN %d win %d disc: py %.12g vs cpp %.12g" % (prn, win, ref, disc)
                )
            n_disc += 1
            # (b) the recurrence, driven by the same disc. Loop constants only: p_floor_abs
            # is the C++ integrator's window gate, and dll_integrate takes no such argument.
            trim = combdll.dll_integrate(trim, disc, **LOOP_POLICY)
            if abs(trim - cpp_trim) > 1e-12 * max(1.0, abs(trim)):
                bad_i.append(
                    "PRN %d win %d trim: py %.12g vs cpp %.12g"
                    % (prn, win, trim, cpp_trim)
                )
            n_trim += 1
    if bad_i:
        print("\nFAIL -- integrator: %d disagreement(s):" % len(bad_i))
        for m in bad_i[:20]:
            print("  %s" % m)
        return 1

    # And check that it moved: an integrator that returned 0 every step would pass every
    # comparison above, so some final trim must be non-trivial. The leak ceiling is printed
    # beside the largest trim for reference.
    finals = {int(p): rows[-1][2] for p, rows in series.items() if rows}
    ceiling = DEFAULT_POLICY["gain"] * 0.25 / DEFAULT_POLICY["leak"]
    if max(abs(v) for v in finals.values()) < 1e-3:
        print("FAIL -- every trim is ~0. The integrator ran but did not integrate.")
        return 1
    print(
        "INTEGRATOR PASS -- %d window discriminators and %d integrator steps agree "
        "(%d PRNs, %d steps each)."
        % (n_disc, n_trim, len(series), len(next(iter(series.values()))))
    )
    print(
        "  final trims: %s"
        % ", ".join("PRN %d %+.4f" % (p, v) for p, v in sorted(finals.items()))
    )
    # ---- The trim store: a gather restart must not cost the fleet its pull-in -----------
    # GnssFleetTrim holds its trims in process; without the store a restart leaves every
    # tracker off-peak by its standing trim. This asserts the save/adopt path including its
    # refusals: a store adopted when it should not be is worse than none, because it commands
    # a code step nothing verified.
    snap = cpp2.get("trim_snapshot", {}).get("chains", {})
    if not snap.get("gps_l5"):
        print("FAIL -- the armed run produced no trim snapshot to persist.")
        return 1
    store = os.path.join(tmp, "trims.json")
    with open(store, "w") as fh:
        json.dump({"saved_unix": 0.0, "chains": snap}, fh)

    # (a) Adopted when the broker arms the PRN, and the loop resumes from the stored value.
    c_res = cpp_arm(
        args.exe, path, args.n_win, args.min_instances, arm=ARM, trim_in=store
    )
    n_stored = sum(len(v) for v in snap.values())  # every chain, not just gps_l5
    if c_res.get("trim_adopted", 0) != n_stored:
        print(
            "FAIL -- offered %d stored trim(s) across %d chain(s), adopted %d."
            % (n_stored, len(snap), c_res.get("trim_adopted"))
        )
        return 1
    # The restored run must not reproduce the cold run: it starts from the stored trims.
    cold = cpp2.get("series", {}).get("gps_l5", {})
    warm = c_res.get("series", {}).get("gps_l5", {})
    first_cold = {p: v[0][2] for p, v in cold.items() if v}
    first_warm = {p: v[0][2] for p, v in warm.items() if v}
    if not first_warm or first_cold == first_warm:
        print(
            "FAIL -- the restored run's first trim equals the cold run's. The store was "
            "loaded and had no effect, which is persistence that measures as working."
        )
        return 1

    # (b) Refused when nothing armed that PRN: adoption is gated on arming, not done at load,
    # so policy stays with the broker.
    c_noarm = cpp_arm(args.exe, path, args.n_win, args.min_instances, trim_in=store)
    if c_noarm.get("trim_adopted", 0) != 0:
        print(
            "FAIL -- adopted %d stored trim(s) with nothing armed. A restored trim is a "
            "proposal; arming is the acceptance." % c_noarm.get("trim_adopted")
        )
        return 1

    # (c) Refused when the value exceeds the clamp. A store is a file on disk and can hold
    # anything; the clamp is the contract.
    bad = os.path.join(tmp, "trims_bad.json")
    with open(bad, "w") as fh:
        json.dump(
            {"saved_unix": 0.0, "chains": {"gps_l5": {str(p): 1e9 for p in ARM}}}, fh
        )
    c_bad = cpp_arm(
        args.exe, path, args.n_win, args.min_instances, arm=ARM, trim_in=bad
    )
    if c_bad.get("trim_adopted", 0) != 0:
        print(
            "FAIL -- adopted a trim beyond the clamp (%d of them)."
            % c_bad.get("trim_adopted")
        )
        return 1
    print(
        "TRIM-STORE PASS -- %d trim(s) across %d chain(s) persist and are adopted at arming "
        "(max |trim| %.3f chips), refused unarmed (0 adopted) and refused beyond the clamp "
        "(0 adopted)."
        % (n_stored, len(snap), max(abs(v) for c in snap.values() for v in c.values()))
    )

    print(
        "  leak ceiling gain*0.25/leak = %.3f chips; max |trim| here %.3f"
        % (ceiling, max(abs(v) for v in finals.values()))
    )

    # ---- The absolute window gate (TrimPolicy::p_floor_abs) ----------------------------
    # integrate() steps an armed PRN only in windows whose p_pow reaches the broker's
    # probe-anchored floor; other windows are leak-only. The floor is absolute: one relative
    # to the other PRNs' powers would compare satellites with each other, not with noise. A
    # floor between two armed satellites' powers must turn the weaker one fully leak-only and
    # leave the stronger one's skip count and trim series identical to the GATE_NOBODY
    # baseline: the floor changes who is gated, never the arithmetic.
    rows_a = {
        int(k): v
        for k, v in cpp2.get("chains", {}).get("gps_l5", {}).get("prns", {}).items()
    }
    p_of = {p: rows_a[p]["p_pow"] for p in ARM if p in rows_a}
    if len(p_of) < 2:
        print(
            "FAIL -- the abs-floor case needs two armed PRNs with rows; got %s" % p_of
        )
        return 1
    lo_prn = min(p_of, key=p_of.get)
    hi_prn = max(p_of, key=p_of.get)
    floor_mid = (p_of[lo_prn] + p_of[hi_prn]) / 2.0
    pol_mid = dict(DEFAULT_POLICY, p_floor_abs=floor_mid)
    c_mid = cpp_arm(
        args.exe, path, args.n_win, args.min_instances, arm=ARM, pol=pol_mid
    )
    cen_a = cpp2.get("census", {}).get("gps_l5", {})
    cen_m = c_mid.get("census", {}).get("gps_l5", {})
    lo_a, lo_m = cen_a.get(str(lo_prn), {}), cen_m.get(str(lo_prn), {})
    hi_m = cen_m.get(str(hi_prn), {})
    if not (
        lo_m.get("skipped", 0) > lo_a.get("skipped", 0) and lo_m.get("steps", 1) == 0
    ):
        print(
            "FAIL -- abs floor %.3g should turn PRN %d (p %.3g) fully leak-only; census "
            "went %s -> %s" % (floor_mid, lo_prn, p_of[lo_prn], lo_a, lo_m)
        )
        return 1
    if hi_m.get("skipped", 0) != cen_a.get(str(hi_prn), {}).get("skipped", 0):
        print(
            "FAIL -- abs floor %.3g touched PRN %d (p %.3g), which sits above it."
            % (floor_mid, hi_prn, p_of[hi_prn])
        )
        return 1
    if c_mid.get("series", {}).get("gps_l5", {}).get(str(hi_prn)) != cpp2.get(
        "series", {}
    ).get("gps_l5", {}).get(str(hi_prn)):
        print(
            "FAIL -- the above-floor PRN %d's trim series moved under the abs floor. The "
            "flag must change only who is gated, never the arithmetic." % hi_prn
        )
        return 1
    # No floor means refuse, never "no gate": p_floor_abs <= 0 must leak every armed window.
    # Ungated, an off-peak discriminator flips sign every window and random-walks the trim to
    # the clamp. This leg fails if 0 is ever treated as no gate.
    pol_none = dict(DEFAULT_POLICY, p_floor_abs=0.0)
    c_none = cpp_arm(
        args.exe, path, args.n_win, args.min_instances, arm=ARM, pol=pol_none
    )
    cen_n = c_none.get("census", {}).get("gps_l5", {})
    stepped = {p: cen_n.get(str(p), {}).get("steps", 0) for p in ARM}
    if any(v for v in stepped.values()):
        print(
            "FAIL -- with no absolute floor the loop must refuse (leak-only, steps 0) and "
            "instead it stepped: %s. A missing noise reference is not a licence to gate on "
            "nothing." % stepped
        )
        return 1
    if not all(cen_n.get(str(p), {}).get("skipped", 0) > 0 for p in ARM):
        print(
            "FAIL -- refusal must leak every armed PRN, not silently drop them: %s"
            % cen_n
        )
        return 1
    print(
        "ABS-FLOOR PASS -- floor %.3g: PRN %d (below) fully leak-only, PRN %d (above) "
        "byte-identical; floor 0 refuses every armed PRN (steps 0, all leak-only)."
        % (floor_mid, lo_prn, hi_prn)
    )

    # ---- The recurrence across skipped windows -----------------------------------------
    # A floor at the strongest armed PRN's last power splits that PRN's windows: those below
    # it are leak-only and the rest step. A leak-only row must carry the disc it applied (0),
    # or Python's dll_integrate replays it as a step on the last disc and the trims part.
    # The end-of-file flush is on, so the window it closes must be in the series as well: each
    # PRN's last row is its final trim.
    floor_part = p_of[hi_prn]
    c_part = cpp_arm(
        args.exe,
        path,
        args.n_win,
        args.min_instances,
        arm=ARM,
        pol=dict(DEFAULT_POLICY, p_floor_abs=floor_part),
        flush=True,
    )
    cen_p = c_part.get("census", {}).get("gps_l5", {}).get(str(hi_prn), {})
    rows_p = c_part.get("series", {}).get("gps_l5", {}).get(str(hi_prn), [])
    if not (cen_p.get("steps", 0) > 0 and len(rows_p) > cen_p["steps"]):
        print(
            "FAIL -- floor %.6g should skip some of PRN %d's windows after its first step "
            "and step the rest; census %s, %d series rows"
            % (floor_part, hi_prn, cen_p, len(rows_p))
        )
        return 1
    bad_p = []
    n_part = 0
    for prn_s, rows in sorted(c_part.get("series", {}).get("gps_l5", {}).items()):
        trim = 0.0
        for win, disc, cpp_trim in rows:
            trim = combdll.dll_integrate(trim, disc, **LOOP_POLICY)
            if abs(trim - cpp_trim) > 1e-12 * max(1.0, abs(trim)):
                bad_p.append(
                    "PRN %s win %d trim: py %.12g vs cpp %.12g"
                    % (prn_s, int(win), trim, cpp_trim)
                )
            n_part += 1
        final = c_part["census"]["gps_l5"][prn_s]["trim"]
        if rows and rows[-1][2] != final:
            bad_p.append(
                "PRN %s: the series ends at trim %.12g, the integrator at %.12g (an update, "
                "such as the flush's, was not sampled)" % (prn_s, rows[-1][2], final)
            )
    if bad_p:
        print(
            "FAIL -- integrator across skipped windows: %d disagreement(s):"
            % len(bad_p)
        )
        for m in bad_p[:20]:
            print("  %s" % m)
        return 1
    print(
        "SKIP-RECURRENCE PASS -- floor %.6g: PRN %d stepped %d and skipped %d window(s); "
        "%d integrator updates, leak-only and flushed ones included, agree to 1e-12."
        % (floor_part, hi_prn, cen_p["steps"], cen_p.get("skipped", 0), n_part)
    )

    if args.self_test:
        # The gate must be able to fail. Nudge one channel's early tap in one record
        # (x1.01 + 1.0) and require the comparison to notice; if it does not, the comparison
        # is not comparing.
        #
        # The poked frame must be one the answer depends on: a perturbation outside the
        # averaging ring is invisible by design (with n_win 4 and 12 windows the ring holds
        # windows 7..10). With --no-flush the newest window stays open, so window W-2 is the
        # newest closed one and is in the ring for any n_win >= 1.
        n_per_win = 2 * len(INSTANCES)  # two chains
        poke_at = (args.windows - 2) * n_per_win
        buf = bytearray(frames[poke_at][0])
        # Poke a row whose PRN contributes, found by PRN rather than by a fixed index: the
        # row order is the fixture's shuffle (row compaction), and a fixed row could land on
        # PRN 11, which min_instances excludes, leaving the poke inert. The stride is the poked
        # sender's own, off its header (n_row_total), never a constant: senders here carry
        # different comb widths.
        _row_total = telem._HDR.unpack_from(buf, 0)[15]
        _row = None
        for _r in range(N_PRN):
            _o = telem._HDR_BYTES + _r * _row_total * 4
            if int(struct.unpack_from("<f", buf, _o)[0] + 0.5) in SIGNAL_PRNS:
                _row = _r
                break
        if _row is None:
            raise SystemExit(
                "self-test: no SIGNAL_PRNS row in the poked frame -- the fixture "
                "changed shape and the poke would be inert"
            )
        off = (
            telem._HDR_BYTES
            + _row * _row_total * 4
            + telem._ROW_FLOATS * 4
            + telem.CHAN_E_RE * 4
        )
        (v,) = struct.unpack_from("<f", buf, off)
        struct.pack_into("<f", buf, off, v * 1.01 + 1.0)
        poked = (
            frames[:poke_at]
            + [(bytes(buf), frames[poke_at][1])]
            + frames[poke_at + 1 :]
        )
        p2 = os.path.join(tmp, "frames_poked.bin")
        write_stream(p2, poked)
        bad2 = compare(
            python_arm(poked, args.n_win, args.min_instances),
            cpp_arm(args.exe, p2, args.n_win, args.min_instances),
        )
        # Both arms see the same poked bytes, so they must still agree with each other; the
        # check below shows the comparison is sensitive at all by requiring the poked answer to
        # differ from the clean one.
        if bad2:
            print(
                "SELF-TEST FAIL: the arms disagree on the perturbed fixture: %s"
                % bad2[:3]
            )
            return 1
        moved = compare(py, cpp_arm(args.exe, p2, args.n_win, args.min_instances))
        if not moved:
            print(
                "SELF-TEST FAIL: an x1.01 + 1.0 perturbation of one channel (window %d, the "
                "newest closed one) changed nothing -- the comparison, the fixture, or the fold "
                "is not doing what it claims." % (args.windows - 2)
            )
            return 1
        print(
            "SELF-TEST PASS -- the arms still agree on perturbed bytes, and the comparison "
            "sees the perturbation (%d field(s) moved)." % len(moved)
        )

        # And the rotation must matter. Move one sender's phi0 on that same row by 1 rad
        # without touching its comb: that sender's partial sum now lands off the common
        # reference and the lobe power must change. If it does not, the arms agree on a sum
        # that ignores REC_PHI0: coherent per sender, not per lobe.
        buf = bytearray(frames[poke_at][0])
        off = telem._HDR_BYTES + _row * _row_total * 4 + telem.REC_PHI0 * 4
        (v,) = struct.unpack_from("<f", buf, off)
        struct.pack_into("<f", buf, off, v + 1.0)
        poked = (
            frames[:poke_at]
            + [(bytes(buf), frames[poke_at][1])]
            + frames[poke_at + 1 :]
        )
        p4 = os.path.join(tmp, "frames_phi0.bin")
        write_stream(p4, poked)
        c4 = cpp_arm(args.exe, p4, args.n_win, args.min_instances)
        if compare(python_arm(poked, args.n_win, args.min_instances), c4):
            print(
                "SELF-TEST FAIL: the arms disagree once one sender's phi0 moves -- they do "
                "not rotate the same way."
            )
            return 1
        moved = compare(py, c4)
        if not moved:
            print(
                "SELF-TEST FAIL: moving one sender's REC_PHI0 by 1 rad changed nothing. The "
                "senders are being added as powers, not as rotated complex sums."
            )
            return 1
        print(
            "PHI0 SELF-TEST PASS -- one sender's reference moved 1 rad, both arms agree and "
            "the lobe power moved (%d field(s))." % len(moved)
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
