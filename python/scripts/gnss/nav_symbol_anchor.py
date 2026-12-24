#!/usr/bin/env python3
"""Anchors for the nav-symbol feed (GnssNavSymbolSend): each symbol stream's satellite time and
sign, from the decoded messages.

    python3 nav_symbol_anchor.py [--rest-url http://localhost:12048] [--every-s 2]

GnssNavSymbols decides each symbol up to one sign per stream and counts it in its stream, on a
receive-time grid (symbol k starts at t0 + k * sym_dt). With exact_edges a symbol is a code
period, so over a long stream the grid drifts off t0 with the code Doppler (16 ms in 3 h on
B2b-I): a mark is placed on the grid through the stream's newest symbol (t_last). The decoders'
time marks (nav_decode --timemarks-file) give the receive time of a message's first symbol and
the time count it carries, so a mark falls on one symbol of a stream and gives that symbol's
satellite time. There the stream holds the message's sync pattern (F/NAV), its preamble (B-CNAV2), its
preamble and PRN (B-CNAV3), the time mark that ends the string (GLONASS L2OF's 10 ms symbols, read
against the tracker code's meander) or, for CNAV, which has none, the message re-encoded; the
correlation gives the stream's sign and confirms the alignment. B-CNAV3's marks come from the combiner's
emits rather than the stream's own grid, so its frame start is looked for within SLACK symbols. Every --every-s this posts each stream's anchor {sig, prn, stream_id,
k, sv, sign} to the feed's set_anchors, where it turns the stream's symbols into satellite-time
indices with their true signs; every later mark is checked against it, and one that disagrees
replaces it (logged). A mark that moves the index waits until a mark of another frame agrees:
a pattern can match off its message start (B-CNAV3's preamble and PRN, inverted, 8 symbols on).
A new GLONASS stream (CONFIRM_BIRTH) is posted unresolved until a mark of another string agrees
with its anchor: a stream just started can slip half a cycle before its second string.

GLONASS P's 4 ms symbols (l2p_symbols) carry data no decoder reads, so those streams are
anchored from geometry instead: GnssNavSymbols puts each symbol's start on a symbol edge (its
symbol_chips), so the newest decision's (t_last), its receive time less the range from the
broadcast orbit, falls on the symbol grid in satellite-clock time. The receive time is the host
label less its offset from GPS time, which bladeRFInput fixes at each start from the system
clock and which can be several ms (-5 ms on 12-04, more than half a 4 ms symbol): measured on
the other systems' streams anchored on their own messages (label_of_edges): the newest decision's
edge (t_last) of each, its satellite time known from its anchor, less the light time, against its
host label. So the check that the edge falls on the grid holds P's code against the other systems'
messages. Not from the decoders' time marks (label_offset, kept for reference): a mark's host time
is its stream's start plus whole symbols, which leaves out the range rate's stretch of the symbols
since the start, up to ~2.7e-6 of the stream's age: 18 ms on 4-hour Galileo and BeiDou streams on
12-21, against under 1 ms on GPS L2C's minutes-old ones, so under two in three satellites agreed
and no new P stream was anchored for hours at a time (none on 12-19 and 12-20).
The newest decision rather than symbol 0: a stream can start on seeds that misplace the
millisecond and keep going once the broker corrects it, the edge moving a record. A stream is
not anchored under GEO_MIN_SNR_DB (noise: a slot the tracker holds without a signal), without a
label offset, or with its edge further than GEO_MAX_RESID_S from the grid. Their sign stays
open: posted resolved false, UNLESS the stage has fixed the stream's polarity from its frame
sync (GnssNavSymbols sync_word; get_status sync.polarity != 0): its decisions are then the true
signs, and the anchor is posted with sign +1, resolved true. The sync's satellite-time index is
logged against SYNC_MOD: GLONASS P frames (1000 symbols, 4 s) start on the 4 s boundaries of
UTC, which are index 500 mod 1000 on GPST (12-07 analysis, bladerf/glonass/l2p_analysis).

GuoWang's 4 ms symbols (gw_symbols) carry their own time: the stream's newest CRC-checked
3 s period (guowang1202_nav.decode_subframes on the stage's get_status decisions) starts at the
BDT second of week it holds, and its preamble gives the stream's sign. CHORD places a symbol by
the clock of its table record, and a satellite's message time can be far from that, so the index
is the message's less the whole symbols its time is ahead of the transmit time the site's table
record gives (gw_lead, gw_symbols_ahead); such a satellite is logged. An anchored stream is
decoded again every DECODE_RECHECK_S. CHORD's tracker wipes one sign per 2 ms frame, so each
symbol stands for the two frames it spans. A GuoWang stream that restarts mid-track (a period
miscount) keeps the old stream's symbol grid; when its first symbol sits within CARRY_TOL symbols
of that grid, it is anchored at once from the old stream's anchor and the two streams' symbol times,
with sign +1 and resolved false, so its symbols go out within --gw-every-s instead of after a 3 s
period decodes. That sign stays for the stream's life (CHORD's gw_1202 folds the square, so a whole
stream's sign does not matter there, and a sign change inside one would): the first decode marks
the stream resolved when its sign is +1, and otherwise leaves it unresolved; every carried
stream's true sign, and any later slip of it, goes to --sign-log. A decode that puts the stream's
symbols at another index re-anchors it at once on the decode. The GuoWang stage is read every
--gw-every-s, the others every --every-s. SBAS L5's 2 ms symbols (sbas_symbols) are anchored on
their DFMC messages likewise (sbas_anchor): the newest of at least SBAS_MIN_MESSAGES CRC-checked
messages on one 500-symbol lattice (a pair-phase slip or the CRC's one-bit shift leaves another),
starting on the whole GPS second nearest its transmit time (the broadcast GEO orbit's light time),
its sign the transmitted symbols' (after the G2 inversion the decode undoes).

The index (CHORD's key): floor(t / T_sym), t the satellite clock's transmit time in seconds
since 1980-01-06 on the system's own scale (GPST, GST = GPST, BDT = GPST - 14 s; GLONASS on
GPST, its seconds being UTC's).
"""

import argparse
import datetime
import glob
import json
import math
import os
import re
import statistics
import sys
import time
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import beidou_bcnav2  # noqa: E402
import bds_d1_predictor  # noqa: E402
import beidou_bcnav3  # noqa: E402
import galileo_fnav  # noqa: E402
import galileo_inav  # noqa: E402
import glonass_nav_predictor  # noqa: E402
import gnss_brdc_supply  # noqa: E402
import gnss_ephemeris as ge  # noqa: E402
import gnss_fix  # noqa: E402
import gnss_skytime  # noqa: E402

sys.path.insert(0, os.path.join(HERE, "guowang"))
import guowang1202_nav  # noqa: E402
import sbas_l5_predictor  # noqa: E402
from galileo_inav import viterbi_decode  # noqa: E402

# symbol stage -> (sys, NSYM sig code, symbol period s, timemarks file, the marks' signal),
# as navsym_send's inputs (config/bladerf_gnss.yaml)
SOURCES = {
    "l2cm_symbols": ("G", 1, 0.02, "timemarks_l2c.json", "GPS_L2C_CNAV"),
    "l5i_symbols": ("G", 3, 0.01, "timemarks_misc.json", "GPS_L5_CNAV"),
    "e5ai_symbols": ("E", 4, 0.02, "timemarks_fnav.json", "GAL_E5AI_FNAV"),
    "b2ad_symbols": ("C", 6, 0.005, "timemarks_bcnav2.json", "BDS_B2A_BCNAV2"),
    "b2bi_symbols": ("C", 2, 0.001, "timemarks_bcnav3.json", "BDS_B2B_BCNAV3"),
    "b3id_symbols": ("C", 7, 0.02, "timemarks_d1.json", "BDS_B3I_D1"),
    "glo_symbols": ("R", 8, 0.01, "timemarks_glo.json", "GLO_L2OF"),
}
# symbols either side of a mark searched for its message start, for marks not on the stream's grid
SLACK = {"BDS_B2B_BCNAV3": 3, "BDS_B3I_D1": 1, "GLO_L2OF": 1}
# symbols from one sync pattern to the next: a mark older than the status window is carried
# forward by whole frames (pages) into it, its satellite-time index with it
PERIOD = {
    "GAL_E5AI_FNAV": 500,
    "BDS_B2A_BCNAV2": 600,
    "BDS_B2B_BCNAV3": 1000,
    "BDS_B3I_D1": 300,
    "GLO_L2OF": 200,
}
# symbol stage -> (sys, NSYM sig code, symbol period s) for streams anchored from geometry
GEO_SOURCES = {"l2p_symbols": ("R", 10, 0.004)}
# symbol stage -> (frame length in symbols, the sync's expected satellite-time index mod it)
SYNC_MOD = {"l2p_symbols": (1000, 500)}
# symbol stage -> (sys, NSYM sig code, symbol period s) for streams anchored on their own decoded
# messages (decode_anchor)
DECODE_SOURCES = {"gw_symbols": ("W", 9, 0.004), "sbas_symbols": ("S", 13, 0.002)}
# A decoded period this far from its receive time is not taken: a light time and the host label's
# offset are ms, a misread second of week is seconds.
DECODE_MAX_RESID_S = 0.5
DECODE_MIN_SNR_DB = 4.5  # a stream under this decision SNR is not decoded (noise: ~2-5 dB)
DECODE_RECHECK_S = 10.0  # an anchored stream is decoded again this often: a sign slip goes out <= ~15 s
# Decode sources whose restarted streams are anchored from the previous stream (carried_sv0): the
# previous stream's newest symbol seen at most CARRY_MAX_S before the new stream's first, and the
# new first symbol within CARRY_TOL symbols of its grid (a pairing change moves it half a symbol;
# the grid drifts ~2e-5 of the time between them with the range rate).
CARRY_SOURCES = {"gw_symbols"}
CARRY_MAX_S = 10.0
CARRY_TOL = 0.1
# GuoWang: a stream's lead is its message time less its transmit time by the table record, with
# the host label's offset still in it. The offset is taken out as the median lead of the streams
# within GW_LEAD_MAX_S of the label (the satellites on system time), from GW_BASE_MIN of them;
# with fewer, a stream within GW_LEAD_MAX_S keeps its message's index. A stream with no table
# record is anchored only within GW_LEAD_MAX_S. On 12-24 DIGUI-188's periods left 0.495 s before
# the second they hold, on every pass since 12-12; the other 66 codes' were within 1 ms.
GW_LEAD_MAX_S = 0.05
GW_BASE_MIN = 3
GW_EDGE_LOG_S = 0.5e-3  # a stream whose symbol edges are this far off its record's clock is logged
GW_TABLE_RELOAD_S = 60.0
GW_RECORD_PAST_S = 60.0  # a record gives the light time this far past its ends (a track outlasts it)
# SBAS: messages a stream's window must hold on one 500-symbol lattice, more than on any other, all
# of one polarity (sbas_l5_predictor's lattice rule); and the largest offset of the newest one's
# transmit time from its whole GPS second. The offset is the stream grid's: it labels symbols to
# the 1 ms record (-1.4 ms on 12-12 02:16Z), so it only rules out a wrong second.
SBAS_MIN_MESSAGES = 3
SBAS_MAX_RESID_S = 0.02
# An edge whose transmit time is this far off the symbol grid is not anchored.
GEO_MAX_RESID_S = 1e-3
# Nor is a stream under this decision SNR (the symbol stage's snr_db, ~2-5 dB on noise): nothing
# else shows it is a signal. The stage's min_snr_db holds back its symbols likewise.
GEO_MIN_SNR_DB = 8.5
# The host label's offset from GPS time, taken over satellites, at least LABEL_MIN_SATS, two in
# three of them within LABEL_AGREE_S of it: from the anchored streams' newest edges
# (label_of_edges; an edge is placed to a record, ~1 ms) or, in label_offset, from the decoders'
# marks of LABEL_WINDOW_S (a few whole symbols off, and the range-rate drift of old streams).
LABEL_WINDOW_S = 600.0
LABEL_MIN_SATS = 6
LABEL_AGREE_S = 2e-3
BRDC_RELOAD_S = 900.0
MIN_CORR = 0.8  # correlation per symbol a mark's symbols must reach
REPOST_S = 60.0  # every anchor is posted again this often
# A stream whose marks give it SIGN_FLIPS sign changes within FLIP_WINDOW_S is posted unresolved
# (the relay drops it) until its sign has held for FLIP_HOLD_S: on weak B2b-I streams (~11 dB)
# the sign changed every few seconds (12-08).
SIGN_FLIPS = 2
FLIP_WINDOW_S = 300.0
FLIP_HOLD_S = 600.0
FORGET_S = 600.0  # an anchor whose stream has not been seen this long is forgotten
# Mark signals whose new streams stay unresolved until a second mark agrees (confirms_birth).
CONFIRM_BIRTH = {"GLO_L2OF"}
# Mark signals whose satellite, after any re-anchor of one of its streams, is posted unresolved
# on every stream until its marks have agreed for REANCHOR_HOLD_S with no gap over REANCHOR_GAP_S
# (flip_hold): on weak GLONASS streams (rising or setting) one sign slip was mostly followed by
# more within a minute, some on the re-acquired stream (12-17: 26 of 32 re-anchors).
REANCHOR_HOLD = {"GLO_L2OF"}
REANCHOR_HOLD_S = 30.0
REANCHOR_GAP_S = 6.0


def log(msg):
    print("[navsym-anchor %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def sv_index(mark, sysc, t_sym):
    """The satellite-time symbol index of the first symbol of a mark's message, or None if the
    message does not start on a symbol: its time count (gnss_skytime.tx_sow, GPST seconds of
    week), in the week nearest its receive time, on the system's scale."""
    sow = gnss_skytime.tx_sow(mark)
    t_rx = ge.gpst_of_utc(
        datetime.datetime.fromtimestamp(mark["t_host"], tz=datetime.timezone.utc)
    )
    t = round((t_rx - sow) / 604800.0) * 604800.0 + sow
    if sysc == "C":
        t += ge.BDT_GPST
    q = t / t_sym
    return int(round(q)) if abs(q - round(q)) < 1e-3 else None


def expected(mark, signal):
    """(offset, +-1 symbols): what the stream holds from a mark's message start: the sync
    pattern (F/NAV), the preamble (B-CNAV2, B-CNAV3, D1), the string's time mark after its 85 data bits
    (GLONASS L2OF: each 10 ms chip times the tracker code's meander, +1 then -1 in a bit period), or
    the CNAV message re-encoded from its 7th bit (the encoder's first six outputs hang on the
    message before), on air without the G2 inversion. None for a CNAV mark without its bits."""
    if signal == "GAL_E5AI_FNAV":
        return 0, 1 - 2 * np.array(galileo_fnav.SYNC)
    if signal == "BDS_B2A_BCNAV2":
        return 0, 1 - 2 * np.array(beidou_bcnav2.PREAMBLE)
    if signal == "BDS_B2B_BCNAV3":
        return 0, 1 - 2 * beidou_bcnav3.preamble_for(int(mark["prn"])).astype(int)
    if signal == "BDS_B3I_D1":
        return 0, 1 - 2 * np.array(bds_d1_predictor.PREAMBLE)
    if signal == "GLO_L2OF":
        tm = 1 - 2 * np.array([int(c) for c in glonass_nav_predictor.TIME_MARK])
        return 2 * glonass_nav_predictor.DATA_BITS, tm * np.resize([1, -1], len(tm))
    if "bits" not in mark:
        return None
    v = int(mark["bits"], 16)
    bits = [(v >> (299 - i)) & 1 for i in range(300)]
    sym = galileo_inav.conv_encode(bits, flush=False)[12:].astype(int)
    sym[1::2] ^= 1
    return 12, 1 - 2 * sym


def mark_sign(mark, signal, buf, k_first, t0, sym_dt):
    """(k, sign, shift) of a mark on a stream whose symbols buf start at stream index k_first, or
    None: the stream symbol its message starts at, within SLACK of where the mark falls and, for
    a mark older than buf, carried forward by shift (whole PERIODs) to the first sync in buf; and
    the stream's sign from the correlation there with what the message holds (MIN_CORR).
    """
    k_mark = int(round((mark["t_host"] - t0) / sym_dt))
    exp = expected(mark, signal)
    if exp is None:
        return None
    off, pat = exp
    slack = SLACK.get(signal, 0)
    shift = 0
    if signal in PERIOD and k_mark - slack < k_first:
        p = PERIOD[signal]
        shift = -((k_mark - slack - k_first) // p) * p
    best = None
    for k in range(k_mark + shift - slack, k_mark + shift + slack + 1):
        i = k - k_first + off
        if k < k_first or i + len(pat) > len(buf):
            continue
        c = float(np.dot(buf[i : i + len(pat)], pat)) / len(pat)
        if abs(c) >= MIN_CORR and (best is None or abs(c) > abs(best[1])):
            best = (k, c)
    return (best[0], 1 if best[1] > 0 else -1, shift) if best else None


def anchor_of(row, marks, signal, sysc, t_sym):
    """The anchor (k, sv, sign) the newest usable mark gives a GnssNavSymbols status row's
    stream, or None."""
    obs = row["nav_obs"]
    buf = np.array([s for _, s in obs["bits"]], dtype=np.int8)
    k_first = int(row["n_sym"]) - len(buf)
    t0 = float(row["t0"])
    sym_dt = float(obs["br"]) * float(obs["rec_dt"])
    t_grid = t0
    if "t_last" in row:  # the grid through the newest symbol (see the module doc)
        t_grid = float(row["t_last"]) - (int(row["n_sym"]) - 1) * sym_dt
    for m in sorted(marks, key=lambda m: -m["t_host"]):
        if m["t_host"] < t0:
            break
        got = mark_sign(m, signal, buf, k_first, t_grid, sym_dt)
        if got is None:
            continue
        sv = sv_index(m, sysc, t_sym)
        if sv is not None:
            return got[0], sv + got[2], got[1]
    return None


def held_move(pending, key, got, old):
    """Whether a mark's anchor got = (k, sv, sign) waits before it replaces a stream's anchor old:
    one that moves the index does until a mark of another frame agrees. pending: key -> (sv - k,
    sv) of the mark that first moved it; a mark at the anchored index drops it."""
    if old is None or got[1] - got[0] == old[1] - old[0]:
        pending.pop(key, None)
        return False
    p = pending.get(key)
    if p is not None and p[0] == got[1] - got[0] and p[1] != got[1]:
        del pending[key]
        return False
    if p is None or p[0] != got[1] - got[0]:
        pending[key] = (got[1] - got[0], got[1])
    return True


def confirms_birth(young, key, got, old):
    """Whether a mark's anchor got = (k, sv, sign) confirms a new stream's anchor old: it agrees
    (index and sign) and is another message's than the one that anchored it. young: key -> that
    mark's satellite-time index, the key dropped once confirmed."""
    if key not in young or old is None:
        return False
    if got[1] - got[0] != old[1] - old[0] or got[2] != old[2] or got[1] == young[key]:
        return False
    del young[key]
    return True


def flip_hold(holds, sp, sv, event, gap, need):
    """Whether a mark at satellite-time index sv releases satellite sp's hold. event: "move" (the
    mark re-anchored one of its streams: the hold starts again), "birth" (it anchored a new
    stream: a held satellite's window starts again) or "agree". holds: sp -> [first, newest]
    satellite-time index of the agreeing marks; released once they span need symbols with no gap
    over gap symbols."""
    h = holds.get(sp)
    if event == "move":
        holds[sp] = [sv, sv]
        return False
    if h is None:
        return False
    if event == "birth" or sv - h[1] > gap:
        holds[sp] = [sv, sv]
        return False
    if sv <= h[1]:
        return False
    h[1] = sv
    if sv - h[0] < need:
        return False
    del holds[sp]
    return True


def decode_anchor(row, t_sym):
    """The anchor (k, sv, sign) of a GuoWang status row's stream from its newest CRC-valid 3 s
    period, or None: the period's first symbol, its satellite-time index (its BDT second of week
    in the week nearest its receive time, on GPST) and the stream's sign there."""
    obs = row["nav_obs"]
    buf = np.array([s for _, s in obs["bits"]], dtype=np.int8)
    subs = guowang1202_nav.decode_subframes(buf)
    if not subs:
        return None
    sf = subs[-1]
    k = int(row["n_sym"]) - len(buf) + sf.index
    t_rx = float(row["t0"]) + k * float(obs["br"]) * float(obs["rec_dt"])
    t_bdt = ge.gpst_of_utc(t_rx) + ge.BDT_GPST  # BDT seconds, counted on GPST's epoch
    t_tx = round((t_bdt - sf.sow) / 604800.0) * 604800 + sf.sow
    if abs(t_bdt - t_tx) > DECODE_MAX_RESID_S:
        return None
    return k, int(round((t_tx - ge.BDT_GPST) / t_sym)), sf.sign


def carried_sv0(ref, new_t0, t_sym, tol=CARRY_TOL, max_s=CARRY_MAX_S):
    """The satellite-time index of a new stream's symbol 0 at host time new_t0, carried from the
    previous stream of the satellite: ref = (k, sv, k_last, t_last), its anchor (symbol k at index
    sv) and its newest symbol seen (k_last, starting at t_last). None when that symbol is more than
    max_s older or the new symbol 0 is off its grid by more than tol symbols."""
    k, sv, k_last, t_last = ref
    gap = new_t0 - t_last
    if not 0.0 < gap <= max_s:
        return None
    m = gap / t_sym
    if abs(m - round(m)) > tol:
        return None
    return sv - k + k_last + int(round(m))


def load_gw_table(path):
    """{code: [gridded records]} of the GuoWang table (gw_nav_table.py's output)."""
    with open(path) as fh:
        doc = json.load(fh)
    by = {}
    for rec in doc.get("records_corr") or doc["records"]:
        if len(rec.get("pos", ())) >= 2:
            by.setdefault(rec["prn"], []).append(rec)
    return by


def gw_lead(row, k, sv, t_sym, recs, rx):
    """(lead s, record) of a GuoWang stream anchored at symbol k = message index sv: its message
    time less its transmit time, which is symbol k's receive time (the newest symbol's host
    label, counted back) less the light time from the table record, plus the record's clock. Of
    the code's records within GW_RECORD_PAST_S of the receive time (`recs`), the one with the
    smallest lead. With none, the lead is against the receive time and the record None. The host
    label's offset is left in."""
    t_rx = ge.gpst_of_utc(float(row["t_last"])) - (int(row["n_sym"]) - 1 - k) * t_sym
    best = (sv * t_sym - t_rx, None)
    for rec in recs:
        if not rec["t0_gpst"] - GW_RECORD_PAST_S <= t_rx <= rec["t1_gpst"] + GW_RECORD_PAST_S:
            continue
        x = (t_rx - rec["t0_gpst"]) / rec["dt"]
        i = min(max(int(x), 0), len(rec["pos"]) - 2)
        pos = [p + (x - i) * (q - p) for p, q in zip(rec["pos"][i], rec["pos"][i + 1])]
        clk = rec.get("clk_s", 0.0) + (rec.get("corr") or {}).get("clk_s", 0.0)
        lead = sv * t_sym - (t_rx - math.dist(pos, rx) / ge.C_LIGHT + clk)
        if best[1] is None or abs(lead) < abs(best[0]):
            best = (lead, rec)
    return best


def gw_symbols_ahead(lead, rec, base, t_sym):
    """The whole symbols a GuoWang stream's message index is ahead of its transmit-time index,
    from its lead and record (gw_lead) and the host label's part of a lead, `base` (the median
    lead of the satellites on system time; None with too few up). None for a stream that is not
    to be anchored: no table record, and a lead over GW_LEAD_MAX_S."""
    if rec is None:
        return 0 if abs(lead) <= GW_LEAD_MAX_S else None
    if base is None:
        return 0 if abs(lead) <= GW_LEAD_MAX_S else int(round(lead / t_sym))
    return int(round((lead - base) / t_sym))


def sign_log(path, event, key, sv0, true_sign):
    """One line of --sign-log: a carried stream's event, its symbol 0's index, and its true sign
    (None before a decode). stream_id_u32 is the id the NSYM records carry."""
    if not path:
        return
    sig, prn, sid = key
    line = dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), event=event, sig=sig, prn=prn,
                stream_id=sid, stream_id_u32=sid % 2**32, sv0=sv0, provisional=1, true=true_sign)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a") as fh:
            fh.write(json.dumps(line) + "\n")
    except OSError as e:
        log("sign log: %s" % e)


def sbas_messages(bits):
    """[(first bit, inverted)] of the CRC-valid DFMC messages with a preamble in decoded bits
    (sbas_l5_predictor's test: a message decoded from inverted symbols is the complement)."""
    P = sbas_l5_predictor
    n = len(bits) - P.MSG_BITS - P.TAIL_BITS + 1 - P.WARMUP_BITS
    if n <= 0:
        return []
    w = np.lib.stride_tricks.sliding_window_view(np.array(bits, dtype=np.int64), P.MSG_BITS)
    w = w[P.WARMUP_BITS : P.WARMUP_BITS + n]
    d = ((w[:, : P.CRC_AT] @ P._CRC_M) % 2) ^ w[:, P.CRC_AT :]
    out = []
    for k in np.nonzero(~d.any(axis=1) | (d == P._CRC_INV).all(axis=1))[0]:
        inv = bool(d[k].any())
        if tuple(int(b) for b in (w[k][:4] ^ int(inv))) in P.PREAMBLES:
            out.append((P.WARMUP_BITS + int(k), inv))
    return out


def sbas_anchor(row, t_sym, recs, rx, label_s):
    """(k, sv, sign, resid_s) for an SBAS L5 status row's stream from its DFMC messages, or None:
    the newest message on the window's message lattice (sbas_l5_predictor's rule: at least
    SBAS_MIN_MESSAGES messages, more than on any other lattice, one polarity), the whole GPS
    second it left on, the sign that makes the decisions the transmitted symbols, and its transmit
    time's offset from that second."""
    obs = row["nav_obs"]
    buf = np.array([s for _, s in obs["bits"]], dtype=float)
    per = {}  # (symbol mod 500) -> [(symbol, inverted)] over both pair phases and G2 conventions
    for ph in (0, 1):
        for g2 in (False, True):
            x = buf[ph : ph + 2 * ((len(buf) - ph) // 2)].copy()
            if g2:
                x[1::2] = -x[1::2]
            for b, inv in sbas_messages(viterbi_decode(x, known_start=False)[: len(x) // 2]):
                i = ph + 2 * b
                per.setdefault(i % (2 * sbas_l5_predictor.MSG_BITS), {})[i] = inv
    counts = sorted((len(v), lat) for lat, v in per.items())
    if not counts or counts[-1][0] < SBAS_MIN_MESSAGES or (
        len(counts) > 1 and counts[-2][0] == counts[-1][0]
    ):
        return None
    msgs = per[counts[-1][1]]
    if len(set(msgs.values())) != 1:
        return None  # the polarity changed within the window
    i = max(msgs)
    best = (i, -1 if msgs[i] else 1)
    k = int(row["n_sym"]) - len(buf) + best[0]
    t_rx = ge.gpst_of_utc(float(row["t0"]) + k * t_sym) - label_s
    e = ge.best_eph(recs.get(("S", int(row["prn"])), []), t_rx)
    if e is None:
        return None
    tau, clk = light_time(e, t_rx, rx, "S")
    t_tx = t_rx - tau + clk
    sec = round(t_tx)
    if abs(t_tx - sec) > SBAS_MAX_RESID_S:
        return None
    return k, int(sec * round(1.0 / t_sym)), best[1], t_tx - sec


def light_time(e, t_rx, rx, sysc):
    """(light time s, satellite clock s) from orbit e to the site rx at receive time t_rx (GPST),
    with the Earth's turn during it."""
    tau, clk = 0.075, 0.0
    for _ in range(3):
        pos, _vel, clk = ge.sat_pos_clk(e, t_rx - tau)
        th = ge.OMEGA_E[sysc] * tau
        p = (
            pos[0] * math.cos(th) + pos[1] * math.sin(th),
            -pos[0] * math.sin(th) + pos[1] * math.cos(th),
            pos[2],
        )
        tau = math.dist(p, rx) / ge.C_LIGHT
    return tau, clk


def site_ecef(broker_yaml):
    """The receiver's ECEF position, m, from the broker's site (lat, lon, alt)."""
    with open(broker_yaml) as fh:
        s = fh.read()
    lat, lon, alt = (
        float(re.search(r"\n    %s: ([-0-9.]+)" % k, s).group(1))
        for k in ("lat", "lon", "alt")
    )
    return ge._ecef_of_llh(lat, lon, alt)


def label_vote(errs):
    """(offset s, satellites, agreeing) from {satellite: [host label - GPS time, s]}: the median over
    satellites of each one's median; None under LABEL_MIN_SATS satellites, or with under two in
    three within LABEL_AGREE_S of it."""
    sats = [statistics.median(v) for v in errs.values() if v]
    if len(sats) < LABEL_MIN_SATS:
        return None, len(sats), 0
    label = statistics.median(sats)
    agree = sum(abs(s - label) <= LABEL_AGREE_S for s in sats)
    if 3 * agree < 2 * len(sats):
        return None, len(sats), agree
    return label, len(sats), agree


def label_of_edges(edges, anchors, recs, rx):
    """label_vote over the streams anchored on their own messages and resolved: each stream's
    newest decision, symbol n_sym - 1, starts on a symbol edge at its host label t_last, and its
    anchor (k, sv) gives that symbol's satellite-clock transmit time, (sv + n_sym - 1 - k) * T on
    the system's scale (BDT = GPST - 14 s). Its true receive time is that, less the satellite clock,
    plus the light time; the label's offset (positive = late) is the host label less it.
    edges: {(sig, prn, stream_id): (sys, symbol period s, n_sym, t_last)}."""
    errs = {}
    for key, (sysc, t_sym, n_sym, t_last) in edges.items():
        an = anchors.get(key)
        if an is None or not an[3]:
            continue
        k, sv = an[0], an[1]
        t_host = ge.gpst_of_utc(float(t_last))
        e = ge.best_eph(recs.get((sysc, key[1]), []), t_host)
        if e is None:
            continue
        t_tx = (sv + int(n_sym) - 1 - k) * t_sym - (ge.BDT_GPST if sysc == "C" else 0.0)
        tau, clk = light_time(e, t_host, rx, sysc)
        errs.setdefault((sysc, key[1]), []).append(t_host - (t_tx - clk + tau))
    return label_vote(errs)


def label_offset(marks_dir, orbits, site, now, t_run):
    """(offset s, satellites, agreeing) of the host labels from GPS time (gnss_skytime: positive
    = late): the median over satellites of each one's median over its marks of the last
    LABEL_WINDOW_S since t_run, before which the marks may hold another kotekan run's labels.
    Offset None under LABEL_MIN_SATS satellites, or with under two in three within
    LABEL_AGREE_S of it.
    """
    t_min = max(now - LABEL_WINDOW_S, t_run)
    marks = []
    for path in glob.glob(os.path.join(marks_dir, "timemarks_*.json")):
        try:
            with open(path) as fh:
                marks += [
                    m for m in json.load(fh).get("marks", []) if m["t_host"] > t_min
                ]
        except (OSError, ValueError):
            continue
    errs = {}
    for sig, prn, e in gnss_skytime.measure(marks, orbits, site):
        errs.setdefault((sig, prn), []).append(e)
    return label_vote(errs)


def geo_anchor(row, recs, rx, sysc, t_sym, label_s):
    """(k, sv, resid_s) for a GnssNavSymbols status row's stream whose newest decision, symbol
    k = n_sym - 1, starts on a symbol edge at t_last: that edge's satellite-clock transmit time,
    its receive time (the label less label_s) less the light time from the broadcast orbit, as a
    symbol index and its distance from the grid; or None without an orbit."""
    t_rx = ge.gpst_of_utc(float(row["t_last"])) - label_s
    e = ge.best_eph(recs.get((sysc, int(row["prn"])), []), t_rx)
    if e is None:
        return None
    tau, clk = light_time(e, t_rx, rx, sysc)
    q = (t_rx - tau + clk) / t_sym
    return int(row["n_sym"]) - 1, int(round(q)), (q - round(q)) * t_sym


def get_json(url, body=None):
    req = urllib.request.Request(
        url,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=5.0) as r:
        raw = r.read()
    return json.loads(raw) if raw else None


def run(a):
    anchors = {}  # (sig, prn, stream_id) -> (k, sv, sign, resolved)
    seen = {}  # (sig, prn, stream_id) -> when its stream was last in a status
    err_t = {}  # symbol stage -> when its read last failed and was logged
    flips = {}  # (sig, prn, stream_id) -> times its marks changed its sign
    unstable = set()  # streams posted unresolved for their sign flips
    pending = {}  # (sig, prn, stream_id) -> held_move's mark that moved its index
    young = {}  # (sig, prn, stream_id) -> confirms_birth's anchoring mark, until confirmed
    holds = {}  # (sig, prn) -> flip_hold's agreeing marks since a re-anchor, posted unresolved
    t_post = 0.0
    marks_cache = {}
    sys_of_sig = {
        v[1]: v[0]
        for v in list(SOURCES.values())
        + list(GEO_SOURCES.values())
        + list(DECODE_SOURCES.values())
    }
    held = {(x[0], int(x[1:])) for x in a.hold_sats.split(",") if x}
    if held:
        log("held unresolved on every stream: %s" % ", ".join("%s%02d" % h for h in sorted(held)))
    rx = site_ecef(a.broker_yaml)
    recs, t_brdc, orbits = {}, -BRDC_RELOAD_S, None
    label_logged = []  # the last label logged, once one is
    off_grid = set()  # geometry streams already logged as off the grid
    decoded = {}  # (sig, prn, stream_id) -> when a decode source's stream was last decoded
    label_last = None  # the host label's offset from GPS time, once measured (SBAS anchors)
    sbas_resid = {}  # (sig, prn, stream_id) -> its newest SBAS anchor's offset from the second
    verified = set()  # decode-source streams whose index a decode gave or confirmed
    ref = {}  # (sig, prn) -> (key, (k, sv, k_last, t_last)): the newest verified stream, for carrying
    carried = {}  # carried stream -> its symbol 0's index, until its first decode
    kept = {}  # carried stream -> its true sign (its posted sign stays +1)
    gw_recs, t_gw = {}, -math.inf  # the GuoWang table's records by code, and when it was read
    leads = {}  # GuoWang stream in the status -> (lead s, table record or None) at its last decode
    ahead = {}  # GuoWang stream -> (symbols its message index is ahead, edges off) as last logged
    off_time = {}  # GuoWang stream off system time -> its satellite, for the log
    off_logged = []
    t_full = -math.inf  # when every stage was last read
    # (stage, sys, sig, symbol period, timemarks file or None for a decode source, marks' signal)
    sources = [(ep,) + v for ep, v in SOURCES.items()] + [
        (ep,) + v + (None, None) for ep, v in DECODE_SOURCES.items()
    ]
    while True:
        t = time.time()
        full = t - t_full >= a.every_s  # every stage this pass, else only CARRY_SOURCES
        t_run = math.inf  # the oldest stream's start: this kotekan run is older
        post = []
        if full:
            edges = {}  # this pass's streams: (sig, prn, sid) -> (sys, T, n_sym, t_last)
        gw_keys = set()  # the GuoWang streams in this pass's status
        for ep, sysc, sig, t_sym, fname, signal in sources:
            if not full and ep not in CARRY_SOURCES:
                continue
            path = None if fname is None else os.path.join(a.marks_dir, fname)
            try:
                if path is not None:
                    mt = os.stat(path).st_mtime_ns
                    if marks_cache.get(path, (None,))[0] != mt:
                        with open(path) as fh:
                            marks_cache[path] = (mt, json.load(fh).get("marks", []))
                rows = get_json("%s/%s/get_status" % (a.rest_url, ep))
            except (OSError, ValueError) as e:
                # a stage the running config lacks, or marks not written yet: once a minute
                if t - err_t.get(ep, 0.0) >= 60.0:
                    err_t[ep] = t
                    log("%s: %s" % (ep, e))
                continue
            marks = (
                []
                if path is None
                else [m for m in marks_cache[path][1] if m["signal"] == signal]
            )
            for r in rows:
                if r.get("n_sym", 0) > 0 and "t0" in r:
                    t_run = min(t_run, float(r["t0"]))
                if full and r.get("n_sym", 0) > 0 and "t_last" in r and "stream_id" in r:
                    edges[(sig, int(r["prn"]), int(r["stream_id"]))] = (
                        sysc, t_sym, int(r["n_sym"]), float(r["t_last"]))
                if not r.get("nav_obs") or "stream_id" not in r:
                    continue
                prn, sid = int(r["prn"]), int(r["stream_id"])
                key = (sig, prn, sid)
                seen[key] = t
                if ep in CARRY_SOURCES:
                    gw_keys.add(key)
                    if key in verified and "t_last" in r and int(r.get("n_sym", 0)) > 0:
                        k0, sv0 = anchors[key][0], anchors[key][1]
                        ref[(sig, prn)] = (key, (k0, sv0, int(r["n_sym"]) - 1, float(r["t_last"])))
                    old_ref = ref.get((sig, prn))
                    if (
                        key not in anchors
                        and old_ref is not None
                        and old_ref[0] != key
                        and "t0" in r
                        and float(r.get("snr_db", 0.0)) >= DECODE_MIN_SNR_DB
                    ):
                        sv0 = carried_sv0(old_ref[1], float(r["t0"]), t_sym)
                        if sv0 is not None:
                            anchors[key] = (0, sv0, 1, False)
                            carried[key] = sv0
                            post.append(key)
                            log("%s %s%02d stream %d: CARRIED from stream %d, symbol 0 = satellite-time "
                                "index %d, sign +1 unresolved" % (ep, sysc, prn, sid, old_ref[0][2], sv0))
                            sign_log(a.sign_log, "carried", key, sv0, None)
                if path is None:
                    if float(r.get("snr_db", 0.0)) < DECODE_MIN_SNR_DB or (
                        key in anchors
                        and key not in carried
                        and t - decoded.get(key, 0.0) < DECODE_RECHECK_S
                    ):
                        continue
                    decoded[key] = t
                    if sysc == "S":
                        got = sbas_anchor(r, t_sym, recs, rx, label_last or 0.0)
                        if got is not None:
                            sbas_resid[key] = got[3]
                            got = got[:3]
                    else:
                        got = decode_anchor(r, t_sym)
                        if got is not None and "t_last" in r:
                            if t - t_gw >= GW_TABLE_RELOAD_S:
                                t_gw = t
                                try:
                                    gw_recs = load_gw_table(a.gw_table)
                                except (OSError, ValueError, KeyError) as e:
                                    log("GuoWang table: %s" % e)
                            lead, rec = gw_lead(r, got[0], got[1], t_sym, gw_recs.get(prn, ()), rx)
                            leads[key] = (lead, rec)
                            near = [
                                v for v, c in leads.values()
                                if c is not None and abs(v) <= GW_LEAD_MAX_S
                            ]
                            base = statistics.median(near) if len(near) >= GW_BASE_MIN else None
                            n = gw_symbols_ahead(lead, rec, base, t_sym)
                            edge = 0.0 if None in (n, rec, base) else lead - base - n * t_sym
                            sat = "no table record" if rec is None else "%s, %s" % (
                                rec.get("name"), rec.get("catnum"))
                            note = (n, abs(edge) > GW_EDGE_LOG_S)
                            if note != (0, False) and ahead.get(key) != note:
                                log(
                                    "%s %s%02d stream %d: message time %+.2f ms from its %s time "
                                    "(%s), %s%s"
                                    % (ep, sysc, prn, sid, (lead - (base or 0.0)) * 1e3,
                                       "receive" if rec is None else "transmit", sat,
                                       "NOT anchored" if n is None
                                       else "numbered %+d symbols from its message" % -n,
                                       "" if None in (n, rec, base)
                                       else ", symbol edges %+.2f ms off the record's clock"
                                       % (edge * 1e3))
                                )
                            ahead[key] = note
                            if n != 0:
                                off_time[key] = sat
                            else:
                                off_time.pop(key, None)
                            got = None if n is None else (got[0], got[1] - n, got[2])
                else:
                    got = anchor_of(
                        r, [m for m in marks if m["prn"] == prn], signal, sysc, t_sym
                    )
                if got is None:
                    continue
                if key in carried or key in kept:
                    # A carried stream: its posted sign stays +1; the decode checks the index and
                    # gives the true sign, which sets resolved.
                    first = key in carried
                    sv0 = carried.pop(key) if first else anchors[key][1] - anchors[key][0]
                    verified.add(key)
                    if got[1] - got[0] != sv0:
                        anchors[key] = (got[0], got[1], 1, got[2] == 1)
                        post.append(key)
                        log("%s %s%02d stream %d: carried index WRONG by %+d symbols, re-anchored on "
                            "the decode at symbol %d = %d" % (ep, sysc, prn, sid, got[1] - got[0] - sv0,
                                                             got[0], got[1]))
                        sign_log(a.sign_log, "index_fix", key, got[1] - got[0], got[2])
                    if first or kept.get(key) != got[2]:
                        event = "resolved" if first else "sign_slip"
                        kept[key] = got[2]
                        if anchors[key][3] != (got[2] == 1):
                            anchors[key] = anchors[key][:3] + (got[2] == 1,)
                            post.append(key)
                        log("%s %s%02d stream %d: carried stream's true sign %+d (%s), posted +1 %s"
                            % (ep, sysc, prn, sid, got[2], event,
                               "resolved" if got[2] == 1 else "unresolved"))
                        sign_log(a.sign_log, event, key, anchors[key][1] - anchors[key][0], got[2])
                    continue
                old = anchors.get(key)
                was = pending.get(key)
                if path is not None and held_move(pending, key, got, old):
                    if pending[key] != was:
                        moved = got[1] - got[0] - old[1] + old[0]
                        log(
                            "%s %s%02d stream %d: a mark puts symbol %d at %d, %+d from the "
                            "anchor: held until a mark of another frame agrees"
                            % (ep, sysc, prn, sid, got[0], got[1], moved)
                        )
                    continue
                if path is not None and signal in REANCHOR_HOLD:
                    same = (
                        old is not None and got[1] - got[0] == old[1] - old[0] and got[2] == old[2]
                    )
                    event = "birth" if old is None else "agree" if same else "move"
                    sp = (sig, prn)
                    was_held = sp in holds
                    gap, need = round(REANCHOR_GAP_S / t_sym), round(REANCHOR_HOLD_S / t_sym)
                    if flip_hold(holds, sp, got[1], event, gap, need):
                        post.extend(k for k in anchors if k[:2] == sp)
                        log(
                            "%s %s%02d: marks agreed %.0f s since its re-anchor, hold released"
                            % (ep, sysc, prn, REANCHOR_HOLD_S)
                        )
                    elif event == "move" and not was_held:
                        post.extend(k for k in anchors if k[:2] == sp)
                        log(
                            "%s %s%02d: every stream posted unresolved until its marks agree "
                            "%.0f s with no gap over %.0f s"
                            % (ep, sysc, prn, REANCHOR_HOLD_S, REANCHOR_GAP_S)
                        )
                if confirms_birth(young, key, got, old):
                    anchors[key] = old[:3] + (key not in unstable,)
                    post.append(key)
                    log(
                        "%s %s%02d stream %d: a second mark agrees, sign %+d %s"
                        % (ep, sysc, prn, sid, old[2],
                           "UNSTABLE, still unresolved" if key in unstable
                           else "held, still unresolved" if (sig, prn) in holds else "resolved")
                    )
                    continue
                if (
                    old is not None
                    and got[1] - old[1] == got[0] - old[0]
                    and got[2] == old[2]
                ):
                    continue
                if old is not None:
                    log(
                        "%s %s%02d stream %d: RE-ANCHORED, %s puts symbol %d at %d sign %+d, "
                        "the anchor at %d sign %+d"
                        % (
                            ep,
                            sysc,
                            prn,
                            sid,
                            "a mark" if path is not None else "a decoded period",
                            got[0],
                            got[1],
                            got[2],
                            old[1] + got[0] - old[0],
                            old[2],
                        )
                    )
                else:
                    log(
                        "%s %s%02d stream %d: anchored, symbol %d = satellite-time index %d, "
                        "sign %+d%s"
                        % (
                            ep,
                            sysc,
                            prn,
                            sid,
                            got[0],
                            got[1],
                            got[2],
                            (
                                ""
                                if key not in sbas_resid
                                else ", %+.3f ms from its second" % (sbas_resid[key] * 1e3)
                            ),
                        )
                    )
                if old is not None and got[2] != old[2]:
                    ft = [x for x in flips.get(key, []) if t - x <= FLIP_WINDOW_S] + [t]
                    flips[key] = ft
                    if len(ft) >= SIGN_FLIPS and key not in unstable:
                        unstable.add(key)
                        log(
                            "%s %s%02d stream %d: sign UNSTABLE (%d changes in %.0f s), posted "
                            "unresolved until it holds %.0f s"
                            % (ep, sysc, prn, sid, len(ft), FLIP_WINDOW_S, FLIP_HOLD_S)
                        )
                anchors[key] = got + (key not in unstable,)
                if signal in CONFIRM_BIRTH and (old is None or key in young):
                    young[key] = got[1]
                    anchors[key] = got + (False,)
                if path is None:
                    verified.add(key)
                post.append(key)
        for d in (leads, ahead, off_time):
            for key in [k for k in d if k not in gw_keys]:
                del d[key]
        off = sorted(set(off_time.values()))
        if off != off_logged:
            off_logged = off
            log("GuoWang message time off system time on %d satellite(s)%s"
                % (len(off), ": " + "; ".join(off) if off else ""))
        for key in [
            k for k in unstable if k in anchors and k not in young and t - flips[k][-1] > FLIP_HOLD_S
        ]:
            unstable.discard(key)
            anchors[key] = anchors[key][:3] + (True,)
            post.append(key)
            log("sig %d prn %d stream %d: sign held %.0f s, resolved again" % (key + (FLIP_HOLD_S,)))
        if t - t_brdc >= BRDC_RELOAD_S:
            try:
                recs = ge.parse_rinex_nav(gnss_brdc_supply.fetch_brdc())
                orbits = gnss_fix.Orbits(max_age_s=gnss_skytime.HINT_MAX_AGE_S)
                t_brdc = t
            except Exception as e:  # keep the last orbits; try again next pass
                log("BRDC: %s" % e)
        label = None
        for ep, (sysc, sig, t_sym) in GEO_SOURCES.items() if full else ():
            try:
                rows = get_json("%s/%s/get_status" % (a.rest_url, ep))
            except (OSError, ValueError) as e:
                log("%s: %s" % (ep, e))
                continue
            want = [
                r
                for r in rows
                if "stream_id" in r
                and "t_last" in r
                and float(r.get("snr_db", 0.0)) >= GEO_MIN_SNR_DB
                and (sig, int(r["prn"]), int(r["stream_id"])) not in anchors
            ]
            for r in rows:
                if r.get("n_sym", 0) > 0 and "t0" in r:
                    t_run = min(t_run, float(r["t0"]))
            if want and label is None and orbits is not None:
                label, n_sats, n_agree = label_of_edges(edges, anchors, recs, rx)
                if (
                    not label_logged
                    or (label is None) != (label_logged[0] is None)
                    or (label is not None and abs(label - label_logged[0]) > 5e-4)
                ):
                    log(
                        "host labels %s GPS time (%d of %d satellite(s) agree, on their newest "
                        "anchored edges)"
                        % (
                            (
                                "unknown against"
                                if label is None
                                else "%+.3f ms off" % (label * 1e3)
                            ),
                            n_agree,
                            n_sats,
                        )
                    )
                    label_logged = [label]
                if label is not None:
                    label_last = label
            # Streams the stage has fixed the polarity of (sync_word): their decisions are the
            # true signs. Needs no label, so it runs before the label check below.
            for r in rows:
                if "stream_id" not in r:
                    continue
                prn, sid = int(r["prn"]), int(r["stream_id"])
                key = (sig, prn, sid)
                sy = r.get("sync") or {}
                if key in anchors and not anchors[key][3] and sy.get("polarity"):
                    # the stage fixed this stream's polarity from its frame sync
                    k, sv, _, _ = anchors[key]
                    anchors[key] = (k, sv, 1, True)
                    post.append(key)
                    msg = ""
                    if ep in SYNC_MOD and sy.get("last", -1) >= 0:
                        L, want_mod = SYNC_MOD[ep]
                        d = ((sv + int(sy["last"]) - k - want_mod + L // 2) % L) - L // 2
                        msg = ", sync at satellite-time index %d (%+d symbols from %d mod %d)" % (
                            sv + int(sy["last"]) - k, d, want_mod, L)
                    log(
                        "%s %s%02d stream %d: sign RESOLVED by the frame sync (polarity %+d, %d "
                        "sync(s), last with %d error(s))%s"
                        % (ep, sysc, prn, sid, int(sy["polarity"]), int(sy.get("n_sync", 0)),
                           int(sy.get("last_err", -1)), msg)
                    )
            if label is None:
                continue
            for r in rows:
                if "stream_id" not in r:
                    continue
                prn, sid = int(r["prn"]), int(r["stream_id"])
                key = (sig, prn, sid)
                seen[key] = t
                if (
                    key in anchors
                    or "t_last" not in r
                    or float(r.get("snr_db", 0.0)) < GEO_MIN_SNR_DB
                ):
                    continue
                got = geo_anchor(r, recs, rx, sysc, t_sym, label)
                if got is None:
                    continue
                k, sv, resid = got
                if abs(resid) > GEO_MAX_RESID_S:
                    if key not in off_grid:
                        off_grid.add(key)
                        log(
                            "%s %s%02d stream %d: NOT anchored (yet), its newest edge is %+.3f ms off "
                            "the %g ms grid"
                            % (ep, sysc, prn, sid, resid * 1e3, t_sym * 1e3)
                        )
                    continue
                anchors[key] = (k, sv, 1, False)
                post.append(key)
                log(
                    "%s %s%02d stream %d: anchored from geometry, symbol %d = satellite-time "
                    "index %d (edge %+.3f ms off the grid), sign open"
                    % (ep, sysc, prn, sid, k, sv, resid * 1e3)
                )
        for key in [k for k in anchors if t - seen.get(k, t) > FORGET_S]:
            del anchors[key]
            flips.pop(key, None)
            unstable.discard(key)
            pending.pop(key, None)
            young.pop(key, None)
            verified.discard(key)
            carried.pop(key, None)
            kept.pop(key, None)
        for sp in [sp for sp, (key, _) in ref.items() if key not in anchors]:
            del ref[sp]
        for sp in [sp for sp in holds if not any(k[:2] == sp for k in anchors)]:
            del holds[sp]
        if time.time() - t_post >= REPOST_S:
            t_post = time.time()
            post = list(anchors)
        if post:
            body = [
                {
                    "sig": s,
                    "prn": p,
                    "stream_id": i,
                    "k": k,
                    "sv": sv,
                    "sign": sg,
                    "resolved": rs and (sys_of_sig.get(s), p) not in held and (s, p) not in holds,
                }
                for (s, p, i) in post
                if (s, p, i) in anchors
                for (k, sv, sg, rs) in [anchors[(s, p, i)]]
            ]
            # One post per signal: the sender refuses a whole post that names a signal it has no
            # input for (a config without it), and the other signals' anchors with it.
            for s in sorted({b["sig"] for b in body}):
                try:
                    get_json(
                        "%s/%s/set_anchors" % (a.rest_url, a.sender),
                        [b for b in body if b["sig"] == s],
                    )
                except (OSError, ValueError) as e:
                    log("set_anchors failed for sig %d (%s)" % (s, e))
        if full:
            t_full = t
        time.sleep(max(0.0, min(a.every_s, a.gw_every_s) - (time.time() - t)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rest-url", default="http://localhost:12048")
    ap.add_argument(
        "--sender", default="navsym_send", help="the GnssNavSymbolSend stage"
    )
    ap.add_argument(
        "--marks-dir",
        default=os.path.join(
            os.environ.get("GNSS_BLADERF_DIR", "/home/lwlab/gnss/bladerf"), "navdec"
        ),
        help="where nav_decode writes its --timemarks-file",
    )
    ap.add_argument("--every-s", type=float, default=2.0)
    ap.add_argument(
        "--gw-every-s",
        type=float,
        default=0.5,
        help="how often the CARRY_SOURCES stages are read: a restarted stream is carried this soon",
    )
    ap.add_argument(
        "--sign-log",
        default=os.path.join(
            os.environ.get("GNSS_BLADERF_DIR", "/home/lwlab/gnss/bladerf"), "navsym", "gw_stream_sign.jsonl"
        ),
        help="JSONL of every carried stream's events: carried, resolved (its true sign), sign_slip, index_fix",
    )
    ap.add_argument(
        "--gw-table",
        default=os.path.join(
            os.environ.get("GNSS_BLADERF_DIR", "/home/lwlab/gnss/bladerf"), "gw", "gw_ephem.json"
        ),
        help="the site's GuoWang table (gw_nav_table.py --out): its records give a stream's light time",
    )
    ap.add_argument(
        "--hold-sats",
        default="",
        help="satellites, as C58,R25, whose anchors are always posted unresolved (the relay "
        "drops them): a sign the marks cannot hold across the satellite's re-births",
    )
    ap.add_argument(
        "--broker-yaml",
        default=os.environ.get(
            "GNSS_SITE_YAML", "/home/lwlab/gnss/bladerf/broker/chains_l5.yaml"
        ),
        help="the site (lat, lon, alt) for the geometry anchors",
    )
    run(ap.parse_args())


if __name__ == "__main__":
    main()
