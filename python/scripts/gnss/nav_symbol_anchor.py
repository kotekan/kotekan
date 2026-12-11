#!/usr/bin/env python3
"""Anchors for the nav-symbol feed (GnssNavSymbolSend): each symbol stream's satellite time and
sign, from the decoded messages.

    python3 nav_symbol_anchor.py [--rest-url http://localhost:12048] [--every-s 2]

GnssNavSymbols decides each symbol up to one sign per stream and counts it in its stream, on a
receive-time grid (symbol k starts at t0 + k * sym_dt). The decoders' time marks
(nav_decode --timemarks-file) give the receive time of a message's first symbol and the time
count it carries, so a mark falls on one symbol of a stream and gives that symbol's satellite
time. There the stream holds the message's sync pattern (F/NAV), its preamble (B-CNAV2), its
preamble and PRN (B-CNAV3), the time mark that ends the string (GLONASS L2OF's 10 ms symbols, read
against the tracker code's meander) or, for CNAV, which has none, the message re-encoded; the
correlation gives the stream's sign and confirms the alignment. B-CNAV3's marks come from the combiner's
emits rather than the stream's own grid, so its frame start is looked for within SLACK symbols. Every --every-s this posts each stream's anchor {sig, prn, stream_id,
k, sv, sign} to the feed's set_anchors, where it turns the stream's symbols into satellite-time
indices with their true signs; every later mark is checked against it, and one that disagrees
replaces it (logged).

GLONASS P's 4 ms symbols (l2p_symbols) carry data no decoder reads, so those streams are
anchored from geometry instead: GnssNavSymbols puts each symbol's start on a symbol edge (its
symbol_chips), so the newest decision's (t_last), its receive time less the range from the
broadcast orbit, falls on the symbol grid in satellite-clock time. The receive time is the host
label less its offset from GPS time, which bladeRFInput fixes at each start from the system
clock and which can be several ms (-5 ms on 12-04, more than half a 4 ms symbol): measured by
gnss_skytime on the decoded messages of this kotekan run's last LABEL_WINDOW_S (label_offset), so
the check that the edge falls on the grid holds P's code against the other systems' messages.
The newest decision rather than symbol 0: a stream can start on seeds that misplace the
millisecond and keep going once the broker corrects it, the edge moving a record. A stream is
not anchored under GEO_MIN_SNR_DB (noise: a slot the tracker holds without a signal), without a
label offset, or with its edge further than GEO_MAX_RESID_S from the grid. Their sign stays
open: posted resolved false, UNLESS the stage has fixed the stream's polarity from its frame
sync (GnssNavSymbols sync_word; get_status sync.polarity != 0): its decisions are then the true
signs, and the anchor is posted with sign +1, resolved true. The sync's satellite-time index is
logged against SYNC_MOD: GLONASS P frames (1000 symbols, 4 s) start on the 4 s boundaries of
UTC, which are index 500 mod 1000 on GPST (12-07 analysis, bladerf/glonass/l2p_analysis).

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
# An edge whose transmit time is this far off the symbol grid is not anchored.
GEO_MAX_RESID_S = 1e-3
# Nor is a stream under this decision SNR (the symbol stage's snr_db, ~2-5 dB on noise): nothing
# else shows it is a signal. The stage's min_snr_db holds back its symbols likewise.
GEO_MIN_SNR_DB = 10.0
# The host label's offset from GPS time, from the decoders' marks of this long. A mark is good to
# ~1 ms (its edge is placed to a record, the same for a satellite's marks for minutes) and a few
# are whole symbols off, so it is taken over satellites, at least LABEL_MIN_SATS, two in three of
# them within LABEL_AGREE_S of it.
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
    for m in sorted(marks, key=lambda m: -m["t_host"]):
        if m["t_host"] < t0:
            break
        got = mark_sign(m, signal, buf, k_first, t0, sym_dt)
        if got is None:
            continue
        sv = sv_index(m, sysc, t_sym)
        if sv is not None:
            return got[0], sv + got[2], got[1]
    return None


def site_ecef(broker_yaml):
    """The receiver's ECEF position, m, from the broker's site (lat, lon, alt)."""
    with open(broker_yaml) as fh:
        s = fh.read()
    lat, lon, alt = (
        float(re.search(r"\n    %s: ([-0-9.]+)" % k, s).group(1))
        for k in ("lat", "lon", "alt")
    )
    return ge._ecef_of_llh(lat, lon, alt)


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
    sats = [statistics.median(v) for v in errs.values()]
    if len(sats) < LABEL_MIN_SATS:
        return None, len(sats), 0
    label = statistics.median(sats)
    agree = sum(abs(s - label) <= LABEL_AGREE_S for s in sats)
    if 3 * agree < 2 * len(sats):
        return None, len(sats), agree
    return label, len(sats), agree


def geo_anchor(row, recs, rx, sysc, t_sym, label_s):
    """(k, sv, resid_s) for a GnssNavSymbols status row's stream whose newest decision, symbol
    k = n_sym - 1, starts on a symbol edge at t_last: that edge's satellite-clock transmit time,
    its receive time (the label less label_s) less the light time from the broadcast orbit, as a
    symbol index and its distance from the grid; or None without an orbit."""
    t_rx = ge.gpst_of_utc(float(row["t_last"])) - label_s
    e = ge.best_eph(recs.get((sysc, int(row["prn"])), []), t_rx)
    if e is None:
        return None
    tau, clk = 0.075, 0.0
    for _ in range(3):  # light time, and the Earth's turn during it
        pos, _vel, clk = ge.sat_pos_clk(e, t_rx - tau)
        th = ge.OMEGA_E[sysc] * tau
        p = (
            pos[0] * math.cos(th) + pos[1] * math.sin(th),
            -pos[0] * math.sin(th) + pos[1] * math.cos(th),
            pos[2],
        )
        tau = math.dist(p, rx) / ge.C_LIGHT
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
    t_post = 0.0
    marks_cache = {}
    sys_of_sig = {v[1]: v[0] for v in list(SOURCES.values()) + list(GEO_SOURCES.values())}
    held = {(x[0], int(x[1:])) for x in a.hold_sats.split(",") if x}
    if held:
        log("held unresolved on every stream: %s" % ", ".join("%s%02d" % h for h in sorted(held)))
    rx = site_ecef(a.broker_yaml)
    recs, t_brdc, orbits = {}, -BRDC_RELOAD_S, None
    label_logged = []  # the last label logged, once one is
    off_grid = set()  # geometry streams already logged as off the grid
    while True:
        t = time.time()
        t_run = math.inf  # the oldest stream's start: this kotekan run is older
        post = []
        for ep, (sysc, sig, t_sym, fname, signal) in SOURCES.items():
            path = os.path.join(a.marks_dir, fname)
            try:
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
            marks = [m for m in marks_cache[path][1] if m["signal"] == signal]
            for r in rows:
                if r.get("n_sym", 0) > 0 and "t0" in r:
                    t_run = min(t_run, float(r["t0"]))
                if not r.get("nav_obs") or "stream_id" not in r:
                    continue
                prn, sid = int(r["prn"]), int(r["stream_id"])
                seen[(sig, prn, sid)] = t
                got = anchor_of(
                    r, [m for m in marks if m["prn"] == prn], signal, sysc, t_sym
                )
                if got is None:
                    continue
                key = (sig, prn, sid)
                old = anchors.get(key)
                if (
                    old is not None
                    and got[1] - old[1] == got[0] - old[0]
                    and got[2] == old[2]
                ):
                    continue
                if old is not None:
                    log(
                        "%s %s%02d stream %d: RE-ANCHORED, a mark puts symbol %d at %d sign %+d, "
                        "the anchor at %d sign %+d"
                        % (
                            ep,
                            sysc,
                            prn,
                            sid,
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
                        "sign %+d" % (ep, sysc, prn, sid, got[0], got[1], got[2])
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
                post.append(key)
        for key in [k for k in unstable if k in anchors and t - flips[k][-1] > FLIP_HOLD_S]:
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
        for ep, (sysc, sig, t_sym) in GEO_SOURCES.items():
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
                label, n_sats, n_agree = label_offset(
                    a.marks_dir, orbits, np.array(rx), t, t_run
                )
                if (
                    not label_logged
                    or (label is None) != (label_logged[0] is None)
                    or (label is not None and abs(label - label_logged[0]) > 5e-4)
                ):
                    log(
                        "host labels %s GPS time (%d of %d satellite(s) agree, %.0f s of marks)"
                        % (
                            (
                                "unknown against"
                                if label is None
                                else "%+.3f ms off" % (label * 1e3)
                            ),
                            n_agree,
                            n_sats,
                            LABEL_WINDOW_S,
                        )
                    )
                    label_logged = [label]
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
                    "resolved": rs and (sys_of_sig.get(s), p) not in held,
                }
                for (s, p, i) in post
                for (k, sv, sg, rs) in [anchors[(s, p, i)]]
            ]
            try:
                get_json("%s/%s/set_anchors" % (a.rest_url, a.sender), body)
            except (OSError, ValueError) as e:
                log("set_anchors failed (%s)" % e)
        time.sleep(max(0.0, a.every_s - (time.time() - t)))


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
