"""Live PRN membership: keep each node's slot->PRN map in step with the sky.

The nodes boot on the PRN lists in config/gnss_fleet_chord.yaml, while the broker sees the
constellation through live BRDC every cycle. This stage reconciles the two: the slots hold
the satellites that are up, plus --noise-probes probes in probe_order (the dark satellites under
--probe-dark, then the deepest below -15 deg), the rule the probe selector picks noise probes by
(a probe the nodes hold no slot for is seeded but never reports).

The slot count is fixed; only membership moves. n_prn sizes every buffer, GPU allocation and
wire frame in the pipeline, so changing it is a fleet-wide re-plumb and a node restart.
Swapping which satellite sits in a slot, at constant count, changes no size anywhere.

A swap costs a full re-acquisition: the node resets the slot cold (code table, Phi cache,
carrier NCO, seed, trim, power averages, element cal), since none of it describes the new
satellite. Changes are therefore damped: elevation hysteresis (desired_map), a held satellite
keeps its slot, and at most one whole-map post per --prn-reconfig-interval-s.

--prn-rank boresight ranks by the least predicted separation from the dish boresight over the
next --prn-rank-lookahead-s instead of by elevation (sep_ahead), with the same hysteresis in
separation: for a chain whose satellites are seen only while they cross the beam (GuoWang's
LEO satellites), so a slot is held before a satellite arrives and kept until it has passed.

--prn-reconfig defaults to off (the stage does nothing; the replay fixtures' argv predates the
flag); every live chain runs `apply` except glo_l2of, whose PRN list is fixed (the node refuses
a live swap on an FDMA bank) and which runs `read`: the map is read back and published for the
probe selector, and never posted. The SBAS chains hold only the PRNs of --prn-reconfig-prns,
their GEOs and probes, since the BRDC also carries GEOs that cannot be tracked here; their
EGNOS GEOs, which never rise here, stay probes through a BRDC gap with --probe-dark-prns.

The broker does not read the node's config; it GETs the live map, so it diffs against what
each node actually holds. The map is a runtime overlay, not persisted: a node restart reverts
that node to its config list. A node back on its boot list while the rest of the fleet holds
the broker's map is put back on that map (_resync_split); until it is, the fleet is split and
nothing else changes.

A node whose get_prns names a slots_config block (kotekan's updatable config) is posted the map
there, {"prns", "at_hop"}, and any other node at its set_prns as before, with the same map and
deadline (_map_request), so a fleet of both kinds crosses together. --prn-pairs-db names a code
database (the site's CentiSpace cs_db.json) whose satellites each have a pilot and a data code:
the map then holds pilots only, and a block post carries "pairs", [pilot, data] for each pilot
in the map, for the stage that despreads the data codes beside their pilots (GnssHalfSymbols).
The database is read again every second, so a new satellite in it is a candidate without a broker
restart.

@author Keith Vanderlinde
"""

import json
import math
import os
import re
import threading
import time
import urllib.parse

from gnss_broker import filewatch, node_api, sky
from gnss_broker.transport import _get, _post, _log, _log_rl, axis_now_utc, log_tag


class PrnMapState(object):
    """One chain's view of node membership, and the timers that pace changes."""

    __slots__ = (
        "maps",
        "poll_t",
        "cursor",
        "last_swap_t",
        "err",
        "swaps",
        "beat_t",
        "consensus",
        "tried",
        "pending",
        "applied",
        "resync_t",
        "blocks",
        "pairs_db",
    )

    def __init__(self):
        self.maps = {}  # endpoint -> [prn per slot]
        # endpoint -> the path of the slots_config block its get_prns named; absent: set_prns.
        # Read and dropped with the map, so a node restarted on another binary is asked anew.
        self.blocks = {}
        self.pairs_db = {}  # "read": --prn-pairs-db's (pilots, pairs) (_pairs_db)
        self.pending = {}  # endpoint -> a staged swap had not crossed when it was read
        self.applied = None  # the last map this broker posted and a node accepted
        self.resync_t = {}  # endpoint -> t of the last resync posted to it
        self.poll_t = 0.0  # when _poll last ran
        self.cursor = 0  # round-robin index of the next endpoint to GET (see _poll)
        self.last_swap_t = 0.0  # last whole-map post (--prn-reconfig-interval-s)
        self.err = ""
        self.swaps = 0
        self.beat_t = 0.0  # last heartbeat line (prn_reconfig_heartbeat_s)
        # The unanimous live slot->PRN list of the endpoints that answer, or None while the
        # sweep is incomplete, too few answer (_answered), or they disagree. Read by the probe
        # selector (--probe-require-slot).
        self.consensus = None
        # ep -> time of the last GET attempt, answered or not: a sweep is complete when every
        # configured endpoint has been tried, which a node that is down still satisfies.
        self.tried = {}


def _endpoints(ctx):
    """The tracker endpoints: the producer owns membership, so it is the one asked."""
    return list(ctx.trackers or [])


def _followers(ctx):
    """Stages that hold their own copy of the map and must be driven in step: the search.

    The record assembler learns the map from the frame itself (gnss_gpu::PrnCtl::prn), so it
    needs no endpoint and cannot drift. The search has no such channel: it hunts the
    satellites its list names, so a stale list there is a satellite it can never detect. It is
    posted the same map, without the deadline (see _apply_map).

    Followers are not polled for consensus. The producer is the authority; a follower that
    refuses a swap is logged and left behind rather than holding the producer back, because a
    search one satellite behind is a degradation, while a producer behind misstates what the
    records contain.
    """
    return list(ctx.detectors or [])


def _poll(ctx, st, eps):
    """GET one endpoint's live map per call, round-robin.

    The stage runs inside the cycle loop, so GETting every endpoint in one call would cost
    n_dead x timeout on a single cycle whenever nodes are down. One GET per call bounds that
    to one prn_reconfig_timeout_s; stage_prn_membership spaces the calls at least
    poll_s / n_endpoints apart, so a full sweep takes at least prn_reconfig_poll_s.

    An endpoint that fails is dropped from the map rather than left stale: a node that stopped
    answering has not agreed to anything, and its last answer would hide a split map.
    """
    if not eps:
        return
    st.cursor %= len(eps)
    ep = eps[st.cursor]
    st.cursor = (st.cursor + 1) % len(eps)
    st.tried[ep] = ctx.t0
    try:
        r = _get(node_api.url(ep, "get_prns"), timeout=ctx.args.prn_reconfig_timeout_s)
        m = r.get("prns")
        if isinstance(m, list) and m:
            st.maps[ep] = [int(x) for x in m]
            st.pending[ep] = bool(r.get("pending"))
        else:
            st.maps.pop(ep, None)
            st.pending.pop(ep, None)
        # A binary without slots_config names none ("" or no key): that node takes set_prns.
        _sc = r.get("slots_config")
        if isinstance(_sc, str) and _sc.strip():
            st.blocks[ep] = _sc.strip()
        else:
            st.blocks.pop(ep, None)
        # A node that answers this GET is running, so last_hop < 0 (or no last_hop at all)
        # means nothing feeds its deadline clock (note_frame_hop), and every scheduled swap
        # there applies at once with no error on either side. Nothing else would show it.
        _lh = r.get("last_hop")
        if _lh is None or int(_lh) < 0:
            _log_rl(
                "prnmap-noclock",
                "PRN MAP %s: %s reports last_hop=%s -- its deadline clock is DEAD, so "
                "scheduled swaps there apply IMMEDIATELY and the fleet does not cross "
                "together. Armed-but-inert: check that the stage owning the frame loop "
                "calls note_frame_hop()." % (log_tag() or ctx.args.signal, ep, _lh),
                every_s=600.0,
            )
    except Exception as e:
        st.err = "%s: %s" % (ep, e)
        st.maps.pop(ep, None)
        st.pending.pop(ep, None)
        st.blocks.pop(ep, None)
    # Endpoints that have left the configured list must not linger in the consensus.
    for gone in [k for k in st.maps if k not in eps]:
        st.maps.pop(gone, None)
        st.pending.pop(gone, None)
    for gone in [k for k in st.blocks if k not in eps]:
        st.blocks.pop(gone, None)
    for gone in [k for k in st.tried if k not in eps]:
        st.tried.pop(gone, None)


def _answered(st, eps):
    """The endpoints whose maps stand for the fleet, or None.

    The fleet is whoever answers: a node that is down, pulled for stock use or serving another
    build (404) is not despreading this chain, so it has no say in which slots exist, and one
    such node must not veto every decision (10-24: cx42 on stock kotekan kept glo_l2oc's
    consensus None, its probes went unfiltered onto unslotted PRNs and presence never
    anchored). Two guards stay: every configured endpoint must have been TRIED since the last
    reset, so a partial sweep cannot pass for unanimity among the first few to answer, and a
    strict majority of the configured endpoints must have answered, so a broker cut off from
    most of the fleet does not act on what one node says."""
    if not eps or any(ep not in st.tried for ep in eps):
        return None
    ans = [ep for ep in eps if ep in st.maps]
    if 2 * len(ans) <= len(eps):
        return None
    return ans


def _consensus(maps):
    """The map every reporting node agrees on, or None.

    Disagreement is not averaged. Nothing in the pipeline is per-node, so a split map never
    drives a decision: it is either a node that lost the fleet's map, which _resync_split puts
    back, or ambiguous, and then nothing changes.
    """
    if not maps:
        return None
    first = None
    for m in maps.values():
        if first is None:
            first = m
        elif m != first:
            return None
    return first


def read_pairs_db(path):
    """(pilots, pairs) from the code database at `path` (--prn-pairs-db; the site's cs_db.json,
    {"satellites": {"CS05 69585 P1": {"g2_phase": 1457, "norad": 69585}, ...}}): the set of
    every satellite's pilot, its "P1" row's PRN (g2_phase + 1), and {pilot: data PRN}, the data
    PRN its "P2" row's, for each satellite (norad) with both rows. Read whole on every call, so
    a row added to the file counts at once. Raises when the file cannot be read."""
    with open(path) as fh:
        sats = json.load(fh)["satellites"]
    codes = {}
    for name, s in sats.items():
        role = name.split()[-1]
        if role in ("P1", "P2"):
            codes.setdefault(int(s["norad"]), {})[role] = int(s["g2_phase"]) + 1
    pilots = {c["P1"] for c in codes.values() if "P1" in c}
    pairs = {c["P1"]: c["P2"] for c in codes.values() if "P1" in c and "P2" in c}
    return pilots, pairs


def _pairs_db(st, path):
    """read_pairs_db(path), as last read (filewatch.poll). Raises until a read has succeeded."""

    def read(store):
        store["read"] = read_pairs_db(path)

    filewatch.poll("prn-pairs-db", st.pairs_db, read, path)
    return st.pairs_db["read"]


def _pairs(ctx, st):
    """The pairs a block post carries: --prn-pairs-db's {pilot: data PRN}; None without the
    option; False when the database has not been read, which is logged and is the stage's last
    error, and then nothing is posted."""
    path = getattr(ctx.args, "prn_pairs_db", None)
    if not path:
        return None
    try:
        return _pairs_db(st, path)[1]
    except Exception as e:
        st.err = "--prn-pairs-db %s: %s" % (path, e)
        _log(
            "PRN MAP %s: --prn-pairs-db %s unreadable (%s) -- nothing posted"
            % (log_tag() or ctx.args.signal, path, e)
        )
        return False


def block_url(ep, path):
    """The URL of the updatable block at `path` on the node that serves the tracker at `ep`: the
    same scheme, host and port, the block's own path (configUpdater serves it at its config
    path, not under the tracker's)."""
    u = urllib.parse.urlsplit(ep)
    return "%s://%s/%s" % (u.scheme, u.netloc, path.lstrip("/"))


def _map_request(st, ep, prns, at_hop, pairs=None):
    """(url, body, where) of the POST of the map `prns` to the tracker at `ep`, to cross at frame
    hop `at_hop` (None: the next frame), and where it went for the log. A node whose get_prns
    named a slots_config block is posted {"prns", "at_hop"} there: configUpdater takes only every
    key of the block at its type, so None goes as -1, which the node takes as the next frame, as
    set_prns takes an absent at_hop. With `pairs` ({pilot: data PRN}, --prn-pairs-db) the block
    also gets "pairs", [pilot, data] for each pilot in `prns`, in pilot order. Any other node is
    posted at its set_prns exactly as before, the deadline omitted when there is none: a binary
    without slots_config answers a POST to a block with 200 and applies nothing, so only a node
    that names a block gets one."""
    block = st.blocks.get(ep)
    if block:
        url = block_url(ep, block)
        body = {"prns": prns, "at_hop": -1 if at_hop is None else int(at_hop)}
        if pairs is not None:
            body["pairs"] = [[p, pairs[p]] for p in sorted(pairs) if p in prns]
        return url, body, url
    body = {"prns": prns}
    if at_hop is not None:
        body["at_hop"] = at_hop
    return node_api.post_request(ep, "set_prns", body) + (ep,)


def _map_posts(st, eps, prns, at_hop, pairs=None):
    """[(url, body, where, [endpoints])]: the map posts for `eps`, one per distinct request. The
    chain's instances on one node share its block (one per chain, both GPUs), so the block is
    posted once for all of them."""
    out = {}
    for ep in eps:
        url, body, where = _map_request(st, ep, prns, at_hop, pairs)
        key = (url, json.dumps(body, sort_keys=True))
        if key not in out:
            out[key] = (url, body, where, [])
        out[key][3].append(ep)
    return list(out.values())


def refusal(e):
    """An exception from a POST, with the node's reason when it sent one: kotekan answers a
    refused request (a 400 from set_prns or a block's validators) with {"message": ...}. Reads
    the error's body, so call it once per error."""
    read = getattr(e, "read", None)
    try:
        body = read() if callable(read) else b""
        msg = json.loads(body.decode()).get("message") if body else None
    except Exception:
        msg = None
    return "%s (%s)" % (e, msg) if msg else str(e)


def _resync_split(ctx, st, eps, now):
    """Put endpoints that left the fleet's map back on it. False if the split is ambiguous.

    A complete sweep splits for two ordinary reasons: a node restart reverts that node to its
    config's list, and a post that failed leaves a node on the previous map. In both cases the
    rest of the fleet still holds a map the broker chose, so the reference is the last map this
    broker posted, if any node holds it, else the map a strict majority holds (the case after a
    broker restart). With neither, nothing moves. Nor does it while any node has a swap
    pending: the fleet is mid-crossing and the read-back is not final.

    The resync is unscheduled. Only the odd node changes, and its moved slots acquire cold
    whenever they cross, so there is no fleet-wide frame to agree on.
    """
    a = ctx.args
    if any(st.pending.get(ep) for ep in eps):
        return True
    ref = None
    if st.applied is not None and any(st.maps.get(ep) == st.applied for ep in eps):
        ref = st.applied
    else:
        counts = {}
        for ep in eps:
            if ep in st.maps:
                k = tuple(st.maps[ep])
                counts[k] = counts.get(k, 0) + 1
        if counts:
            best, n = max(counts.items(), key=lambda kv: kv[1])
            if 2 * n > len(eps):
                ref = list(best)
    if ref is None:
        return False
    tag = log_tag() or a.signal
    odd = [ep for ep in eps if st.maps.get(ep) != ref]
    due = []
    for ep in odd:
        # A node that keeps refusing is retried once per interval, not every cycle.
        if now - st.resync_t.get(ep, -1e18) < a.prn_reconfig_interval_s:
            continue
        st.resync_t[ep] = now
        due.append(ep)
    pairs = _pairs(ctx, st) if due else None
    if pairs is False:
        return True
    for url, body, where, posted in _map_posts(st, due, ref, None, pairs):
        try:
            _post(url, body, timeout=a.prn_reconfig_timeout_s)
            for ep in posted:
                n_moved = sum(1 for x, y in zip(st.maps[ep], ref) if x != y)
                _log(
                    "PRN MAP %s: %s held a different map in %d slot(s) (a restart reverts a "
                    "node to its config list) -- put back on the fleet's map%s. Those slots "
                    "acquire COLD."
                    % (tag, ep, n_moved, "" if where == ep else " (%s)" % where)
                )
        except Exception as e:
            why = refusal(e)
            st.err = "%s: %s" % (where, why)
            _log("PRN MAP %s: resync of %s REFUSED (%s)" % (tag, where, why))
        # Read it back before believing it.
        for ep in posted:
            st.maps.pop(ep, None)
            st.pending.pop(ep, None)
    return True


# ---------------------------------------------------------------------------------------
# Signal capability: which satellites can carry this chain's signal at all
# ---------------------------------------------------------------------------------------
# GNSS_IGS_SNX pins the registry to one file, read as it is and never re-fetched. A chain
# with a capability gate seeds only the satellites the registry calls capable, so
# broker_equiv points a replay at its transcript's snapshot. Live brokers never set it.
_IGS_PINNED = bool(os.environ.get("GNSS_IGS_SNX"))
_IGS_SNX = os.environ.get("GNSS_IGS_SNX") or os.path.join(
    os.path.expanduser("~"), ".cache", "kotekan_gps", "igs_satellite_metadata.snx"
)
_IGS_SNX_URL = "https://files.igs.org/pub/station/general/igs_satellite_metadata.snx"
# Re-fetch the registry past this age. GLONASS re-slots satellites a few times a year and the
# capability of a slot follows the satellite flying it, so a month-old copy can seed a slot
# that no longer carries the signal, or never seed one that now does. Every reader that
# starts a process (the broker, the viewer, gen_fleet --check-prns) calls ensure_registry()
# first; the broker then re-reads the file on CAPABLE_REFRESH_S without fetching, so a
# download never sits inside the cycle.
REGISTRY_MAX_AGE_S = 7 * 86400.0
CAPABLE_REFRESH_S = 6 * 3600.0
CAPABLE_RETRY_S = 60.0  # after a read that gave nothing


def ensure_registry(max_age_s=REGISTRY_MAX_AGE_S, timeout_s=20.0):
    """Fetch the IGS metadata SINEX when the cached copy is missing or older than max_age_s.

    Written beside the cache and renamed into place, so a reader never sees a partial file;
    a failed fetch keeps the old copy (fail open, as every registry reader does). A pinned
    registry (GNSS_IGS_SNX) is left as it is, whatever its age. Returns the file's age in
    seconds, or None when there is no copy."""
    try:
        age = time.time() - os.path.getmtime(_IGS_SNX)
    except OSError:
        age = None
    if _IGS_PINNED or (age is not None and age < max_age_s):
        return age
    try:
        import urllib.request

        os.makedirs(os.path.dirname(_IGS_SNX), exist_ok=True)
        # One per thread: chains that start together each fetch, and a shared one would let a
        # chain truncate the file another has just renamed into place.
        tmp = _IGS_SNX + ".tmp.%d.%d" % (os.getpid(), threading.get_ident())
        with urllib.request.urlopen(_IGS_SNX_URL, timeout=timeout_s) as r, open(
            tmp, "wb"
        ) as f:
            f.write(r.read())
        os.replace(tmp, _IGS_SNX)
        return 0.0
    except Exception as e:
        try:
            os.unlink(tmp)
        except Exception:
            pass
        _log(
            "IGS satellite registry refresh FAILED (%s); %s"
            % (
                e,
                "keeping the %.0f-day-old copy" % (age / 86400.0) if age else "no copy",
            )
        )
        return age


def registry_age_s():
    """Seconds since the cached registry was fetched; None without a copy."""
    try:
        return time.time() - os.path.getmtime(_IGS_SNX)
    except OSError:
        return None


def registry_capable(signal):
    """PRNs the registry allows for `signal`, or None when it proves nothing (unreadable, or a
    signal every satellite carries): the capability set the broker filters seeds and hints on,
    recomputed on CAPABLE_REFRESH_S from the cached file."""
    incap = signal_incapable_prns(signal)
    return set(range(1, 64)) - incap if incap else None


# Which IGS metadata block strings carry each civil signal. Block names come from the SINEX
# SATELLITE/IDENTIFIER column ("GPS-IIA", "GPS-IIR-A", "GPS-IIR-M", "GPS-IIF", "GPS-IIIA").
# L1 C/A -> every satellite; L2C -> IIR-M and newer; L5 -> IIF and newer; L1C -> III only.
# gps_beamtrack._signal_block_filter holds the same table for the short block names in
# Celestrak TLE titles; gps_distributed_broker falls back to it when the registry excludes
# nothing.
def _block_carries(signal, block):
    s, b = (signal or "").upper(), (block or "").upper()
    if "L1CA" in s:
        return True
    if "L5" in s:
        return b.startswith("GPS-IIF") or b.startswith("GPS-III")
    if "L2C" in s or "L2_CM" in s:
        return (
            b.startswith("GPS-IIR-M")
            or b.startswith("GPS-IIF")
            or b.startswith("GPS-III")
        )
    if "L1C" in s:
        return b.startswith("GPS-III")
    if s.startswith("BDS"):
        # B1C, B2a and B2b are BDS-3 signals; B1I and B3I are on BDS-2 and BDS-3 alike. The
        # block type says which a satellite is, not its PRN: re-used BDS-2 PRNs below 19,
        # C11-C14 among them, fly BDS-3 satellites.
        if "B1C" in s or "B2A" in s or "B2B" in s:
            return b.startswith("BDS-3")
        return True
    if s.startswith("GLO"):
        # L3OC is on GLONASS-K (GLO-K1, GLO-K1B, GLO-K1+, GLO-K2) and on the modernised
        # GLO-M+; the other CDMA signals (L2OC, L1OC) on the K generations alone; the plain
        # GLO-M satellites broadcast only the FDMA L1OF/L2OF, which every satellite carries.
        # The generations are interspersed across the slots (10-17: 14 of the 28 assigned
        # slots carry L3OC), so no PRN floor can express it.
        if "L3OC" in s:
            return b.startswith("GLO-K") or b == "GLO-M+"
        if "OC" in s:
            return b.startswith("GLO-K")
        return True
    return True  # a signal we do not model: exclude nothing


# Per-satellite exceptions to _block_carries, keyed by SVN (the bird, not the slot it flies
# in): one block name can cover generations that differ in what they broadcast. Each entry
# names the signal families (substrings of the descriptor name) the satellite does NOT carry,
# and the evidence. Only what has been seen to be missing goes here: a wrong entry hides a
# real satellite for good, with nothing saying why.
SVN_LACKS = {
    # GLO-K1B, launched 2014 (COSMOS 2501), slot R09: no L3OC on sky here (cn0_kcoh -3..-6
    # dB-Hz at 62 deg el on 10-24 while R19/R20 read 42-51), and IGS WILL00CAN (PolaRx5) logs
    # R09's FDMA signals with no L3 fields while it logs C3Q on R08/R16/R23/R24; no L2OC seen.
    "R802": ("L3OC", "L2OC"),
    # GLO-K1B, launched 2020 (COSMOS 2547), slot R11: L3OC tracked all day 10-24, L2OC noise
    # (fleet amplitudes 0.1-3.8) overhead at 84 deg el.
    "R805": ("L2OC",),
    # GLO-K1B, launched 2022 (COSMOS 2557), slot R22: L3OC tracked, L2OC noise at 72 deg el
    # while R23 (R813, a 2026 K1B) locked at align 0.993 in the same minute. The newer K1B
    # (R808 2025, R813 2026), the K1+ (R807) and the K2 (R803, R804) carry L2OC.
    "R806": ("L2OC",),
}


# Per-slot exceptions the other way: whatever broadcasts in a slot carries a signal that the
# block the registry assigns to that slot does not. Keyed by (system, slot), not SVN, because
# the registry's slot -> SVN mapping is what is in doubt. Only what has been seen on sky goes
# here, and an entry should go once the registry agrees.
SLOT_CARRIES = {
    # GLONASS slot 13: the registry has R721 (GLO-M, FDMA only), but the satellite in slot 13
    # flies 3.3-3.5 deg off 721's TLE all day (gx10's decode of its L2OF nav, 12-11), and on
    # 12-11 04:10-05:30Z all five projected nodes saw a 10.23 Mcps BPSK lobe centred
    # 1202.025 MHz along its broadcast orbit, gone when it set: L3OC. The site's search of its
    # 12-11 23:26-23:29Z rise found L3OC data and pilot and L2OC-p, each on code 13.
    ("R", 13): ("L3OC", "L2OC"),
}


def slot_carries(signal, sysc, prn):
    """True if SLOT_CARRIES says the satellite in slot `prn` of system `sysc` broadcasts
    `signal` whatever its registry block."""
    s = (signal or "").upper()
    return any(fam in s for fam in SLOT_CARRIES.get((sysc, prn), ()))


def svn_lacks(signal, svn):
    """True if SVN_LACKS says satellite `svn` does not broadcast `signal`."""
    s = (signal or "").upper()
    return any(fam in s for fam in SVN_LACKS.get(svn or "", ()))


def signal_incapable_prns(signal, fresh=False):
    """PRNs that cannot broadcast `signal`, or an empty set if that cannot be established.

    A satellite that predates the signal (Block IIR / IIR-M on L5, for example) would
    otherwise hold a tracker slot and add a noise row to the presence population.

    The source is the IGS metadata SINEX (prn_blocks), not Celestrak TLE titles, which carry
    identity errors, BeiDou worst of all.

    Only what can be proven is excluded. A missing file, an unparseable line, a PRN absent
    from the registry, or a constellation or signal not modelled all yield "not incapable": a
    real satellite wrongly excluded can never be tracked and nothing says why, which is worse
    than a dead slot. Same polarity as gnss_brdc_supply._rec_is_fresh.

    GPS, BeiDou and GLONASS are modelled (for BeiDou, the BDS-3-only B1C/B2a/B2b against the
    BDS-2 blocks; for GLONASS, the CDMA L3OC/L2OC against the plain GLO-M blocks); every other
    constellation returns an empty set. Galileo needs no model: every Galileo satellite carries
    the signals the chains track.

    `fresh` reads the registry now (_registry), for a chain's startup.
    """
    s = (signal or "").upper()
    sysc = (
        "G"
        if s.startswith("GPS")
        else "C"
        if s.startswith("BDS")
        else "R"
        if s.startswith("GLO")
        else None
    )
    if sysc is None:
        return set()
    return {
        p
        for p, (svn, b) in _prn_svn_blocks(sysc, fresh).items()
        if (not _block_carries(signal, b) or svn_lacks(signal, svn))
        and not slot_carries(signal, sysc, p)
    }


def block_carries(signal, block):
    """Public face of _block_carries for consumers outside the broker (the viewer's
    capability marking, viscap_metadata.py), so one place owns which block carries each civil
    signal."""
    return _block_carries(signal, block)


def gps_prn_blocks():
    """{prn -> block} for every currently-assigned GPS PRN (the viewer's and viscap's view)."""
    return prn_blocks("G")


# The last parse of the registry, "read": (key, svn_block, svn_prn). stage_prn_membership asks on
# every cycle of every armed chain and the answer moves at most daily, so the file is re-read
# only when its identity (path, inode, size, mtime) or today's date changes: a fetch's rename
# or any rewrite is seen on the next check, and so is an assignment starting or ending.
_parsed = {"read": None}
_REGISTRY_CHECK_S = 60.0  # between the live broker's checks of the file (filewatch.poll)


def _registry(fresh=False):
    """(svn -> block, svn -> PRN in force today) from the registry, as prn_blocks describes.
    Raises on a failed read, except in the live broker, where the last good one stands; with
    `fresh` the read is made here and now, and raises there too."""
    if fresh:
        _read_registry(_parsed)
    else:
        filewatch.poll(
            "igs-registry", _parsed, _read_registry, _IGS_SNX, _REGISTRY_CHECK_S
        )
    if _parsed["read"] is None:
        raise OSError("%s has not been read" % _IGS_SNX)
    return _parsed["read"][1:]


def _read_registry(store):
    """Parse the registry into `store` when it or the date has changed."""
    now = time.strftime("%Y:%j:00000", time.gmtime())
    st = os.stat(_IGS_SNX)
    key = (_IGS_SNX, st.st_ino, st.st_size, st.st_mtime_ns, now)
    if store["read"] is not None and store["read"][0] == key:
        return
    svn_block, svn_prn = {}, {}
    section = None
    for line in open(_IGS_SNX, errors="replace"):
        if line.startswith("+SATELLITE/"):
            section = line.strip().lstrip("+")
            continue
        if line.startswith("-SATELLITE/"):
            section = None
            continue
        if line.startswith("*") or not line.strip():
            continue
        f = line.split()
        if section == "SATELLITE/IDENTIFIER" and len(f) >= 4:
            svn_block[f[0]] = f[3]
        elif section == "SATELLITE/PRN" and len(f) >= 4:
            svn, t_from, t_to, prn = f[0], f[1], f[2], f[3]
            if (
                t_from <= now
                and (t_to == "0000:000:00000" or t_to > now)
                and re.fullmatch(r"[A-Z]\d{2}", prn)
            ):
                svn_prn[svn] = prn
    store["read"] = (key, svn_block, svn_prn)


def prn_blocks(sysc):
    """{prn -> block} for every currently assigned PRN of constellation `sysc` ("G", "C", "R"),
    from the IGS metadata SINEX. For R the PRN is the orbital slot, the number BRDC and the
    L3OC code index both use.

    The registry half of signal_incapable_prns, exposed so the viewer marks not-transmitted
    cells from the same source the broker filters on. SVN -> block comes from
    SATELLITE/IDENTIFIER and SVN -> PRN from SATELLITE/PRN, keeping an assignment only when
    today 00:00 UT lies in [Valid_From, Valid_To), Valid_To possibly open. A re-used PRN thus
    resolves to the one satellite flying it at that instant: an assignment announced for a
    later date does not displace it, and at a hand-over, where the registry ends one window
    as the next begins, only one of the two counts. {} on any failure (fail open)."""
    return {p: b for p, (_svn, b) in _prn_svn_blocks(sysc).items()}


def _prn_svn_blocks(sysc, fresh=False):
    """{prn -> (svn, block)} for the PRNs prn_blocks lists, so a per-satellite exception
    (SVN_LACKS) can follow the satellite across slots. {} on any failure (fail open)."""
    try:
        svn_block, svn_prn = _registry(fresh)
    except Exception:
        return {}
    out = {}
    for svn, prn in svn_prn.items():
        if prn[0] != sysc:
            continue
        b = svn_block.get(svn)
        if b:
            out[int(prn[1:])] = (svn, b)
    return out


def stage_prn_membership(ctx):
    """Reconcile the nodes' slot->PRN map against live BRDC. Does nothing under
    --prn-reconfig off; under read it only polls and publishes st.consensus.

    Each cycle computes the wanted map (desired_map); when it differs from the nodes' map it
    is posted whole, on one deadline, at most once per --prn-reconfig-interval-s. The module
    docstring says why changes are damped.
    """
    a = ctx.args
    if a.prn_reconfig == "off":
        return
    st = ctx.prnmap
    now = ctx.t0
    eps = _endpoints(ctx)

    # ---- 1. What the nodes hold ---------------------------------------------------------
    # One endpoint is read every poll_s / n_endpoints (at most one per cycle), so each is
    # re-read about once per poll_s rather than all of them in one burst.
    if eps and now - st.poll_t >= a.prn_reconfig_poll_s / float(len(eps)):
        st.poll_t = now
        _poll(ctx, st, eps)
    # A full sweep must have completed before the map means anything: a partial one looks like
    # unanimity among however few nodes have answered so far.
    ans = _answered(st, eps)
    cur = _consensus({ep: st.maps[ep] for ep in ans}) if ans is not None else None
    if ans is not None and len(ans) < len(eps):
        _log_rl(
            "prnmap-silent",
            "PRN MAP %s: deciding on the %d of %d endpoint(s) that answer; silent: %s"
            % (
                log_tag() or a.signal,
                len(ans),
                len(eps),
                ", ".join(ep for ep in eps if ep not in st.maps),
            ),
            every_s=600.0,
        )
    # Published for read-only consumers (the probe selector). None while the sweep is
    # incomplete or the nodes disagree, and consumers then fall back to their unfiltered
    # behaviour rather than act on a partial map.
    st.consensus = cur
    # read: the consensus is all this chain wants. Its PRN list is fixed (its nodes may not even
    # accept another PRN), so it neither resyncs a split nor proposes a map.
    if a.prn_reconfig != "apply":
        return
    if cur is None:
        if ans is not None:
            if not _resync_split(ctx, st, ans, now):
                _log_rl(
                    "prnmap-split",
                    "PRN MAP: nodes DISAGREE about slot membership (%d reporting), and no "
                    "map is held by a majority or was last posted by this broker -- "
                    "changing nothing. Nothing in this pipeline is per-node, so a split "
                    "map is a fault to fix." % len(st.maps),
                    every_s=300.0,
                )
        return

    # ---- 2. What the sky says -----------------------------------------------------------
    # ctx.pred holds this chain's constellation, below-horizon satellites included. On the
    # BRDC path it is already filtered by ctx.capable (--signal-capability) or, on a BeiDou
    # chain without one, by the PRN floor alm_min_prn. Absence from pred therefore means no
    # ephemeris or not trackable on this signal, not merely "not up".
    el = {p: v[2] for p, v in (ctx.pred or {}).items()}
    # A satellite that cannot broadcast this signal is not a candidate for a slot. Dropping
    # it here rather than in desired_map makes it read as absent throughout: never wanted,
    # and its slot reusable.
    _incap = signal_incapable_prns(getattr(a, "signal", ""))
    if _incap:
        _drop = sorted(p for p in el if p in _incap)
        if _drop:
            el = {p: e for p, e in el.items() if p not in _incap}
            _log_rl(
                "prnmap-incap",
                "PRN MAP %s: %d satellite(s) excluded -- they do not broadcast this "
                "signal at all (%s). They were holding tracker slots and folding noise "
                "rows into the presence population."
                % (
                    log_tag() or a.signal,
                    len(_drop),
                    ", ".join("PRN %d" % p for p in _drop[:10]),
                ),
                every_s=600.0,
            )
    # --prn-reconfig-prns: the only PRNs the map may hold, dropped here as the incapable are.
    _only = set(getattr(a, "prn_reconfig_prns", None) or ())
    if _only:
        el = {p: e for p, e in el.items() if p in _only}
    # --prn-pairs-db: the map holds the database's pilots only. A data code has no slot (it is
    # despread beside its pilot), so it is dropped here as the PRNs off --prn-reconfig-prns are.
    _pilots = None
    if getattr(a, "prn_pairs_db", None):
        try:
            _pilots = _pairs_db(st, a.prn_pairs_db)[0]
        except Exception as e:
            _log_rl(
                "prnmap-pairsdb",
                "PRN MAP %s: --prn-pairs-db %s unreadable (%s) -- the map is left alone."
                % (log_tag() or a.signal, a.prn_pairs_db, e),
                every_s=600.0,
            )
            return
        el = {p: e for p, e in el.items() if p in _pilots}
    # Under --prn-rank boresight an empty sky now is the normal gap between passes, and the
    # look-ahead may still see a satellite coming; sep_ahead guards the outage case instead.
    bore = a.prn_rank == "boresight"
    if not el and not bore:
        return  # no prediction this cycle: say nothing rather than evict the whole map
    # --probe-dark: the signal-free PRNs of ctx.pred_dark, kept as noise probes (probe_order).
    # Those not in `el` would otherwise read as dead slots.
    dark = (
        sorted(
            p for p in getattr(ctx, "pred_dark", None) or {} if not _only or p in _only
        )
        if getattr(a, "probe_dark", False)
        else []
    )

    held = set(cur)
    tag = log_tag() or a.signal

    # ---- 3. Who wants a slot, and who can give one up -----------------------------------
    # The rank decides who is up: elevation, or under --prn-rank boresight the separation
    # from the boresight, negated so that desired_map's rule (higher is better, admitted at
    # or above `admit`, kept until below `evict`) serves both.
    rank, admit, evict = el, a.prn_reconfig_admit_deg, a.prn_reconfig_evict_deg
    if bore:
        sep = sep_ahead(ctx, _incap)
        if sep is None:
            return
        rank = {
            p: -s
            for p, s in sep.items()
            if (not _only or p in _only) and (_pilots is None or p in _pilots)
        }
        admit, evict = -a.prn_rank_admit_sep_deg, -a.prn_rank_evict_sep_deg
    # Unslotted satellites above the admit mask, for the heartbeat's "waiting for a slot"
    # count only; desired_map() decides. There a slot holding a real satellite is given up
    # only for one above the admit mask or a noise probe (a swap costs a re-acquisition),
    # while a dead slot costs nothing to fill and goes to any satellite.
    want = [p for p in rank if p not in held and rank[p] >= admit]

    # Heartbeat: every other branch speaks only when it has something to propose, and
    # nothing to do is the normal state, so without it an armed, idle stage looks the same as
    # one that is not running.
    if now - st.beat_t >= a.prn_reconfig_heartbeat_s:
        st.beat_t = now
        n_dead = sum(1 for p in held if p not in rank and p not in dark)
        n_down = sum(1 for p in held if p in rank and rank[p] < evict)
        _log(
            "PRN MAP %s: %s, %d slots, %d nodes agree | %d dead, %d %s, "
            "%d satellite(s) waiting for a slot | %d swap(s) so far%s"
            % (
                tag,
                a.prn_reconfig.upper(),
                len(cur),
                len(st.maps),
                n_dead,
                n_down,
                (
                    "farther than %.1f deg from boresight within %.0f s"
                    % (a.prn_rank_evict_sep_deg, a.prn_rank_lookahead_s)
                    if bore
                    else "below %.0f deg" % a.prn_reconfig_evict_deg
                ),
                len(want),
                st.swaps,
                (" | last error: %s" % st.err) if st.err else "",
            )
        )
    # ---- 3a. The whole map, every cycle ------------------------------------------------
    # One statement of intent (all satellites up plus the noise probes), re-evaluated each
    # cycle, with no hold timers: a PRN with no ephemeris is dead now, and the hysteresis is
    # in the rank (desired_map), so a broker restart loses no state the decision needs.
    n_probe = max(0, int(getattr(a, "noise_probes", 0) or 0))
    # The hysteresis band must be a band. With admit <= evict a satellite at the threshold
    # is admitted and evicted on alternate cycles, each flap a cold acquisition that looks
    # like a satellite that cannot be tracked low. Checked here, where the numbers are used.
    if admit <= evict:
        _log_rl(
            "prnmap-hyst",
            "PRN MAP %s: %s, so there is no hysteresis band and a satellite at the "
            "threshold will flap in and out of its slot, paying a cold acquisition each "
            "time. Fix the pair; the map is left alone this cycle."
            % (
                tag,
                (
                    "--prn-rank-admit-sep-deg %.1f is not BELOW --prn-rank-evict-sep-deg "
                    "%.1f" % (a.prn_rank_admit_sep_deg, a.prn_rank_evict_sep_deg)
                    if bore
                    else "--prn-reconfig-admit-deg %.1f is not ABOVE "
                    "--prn-reconfig-evict-deg %.1f"
                    % (a.prn_reconfig_admit_deg, a.prn_reconfig_evict_deg)
                ),
            ),
            every_s=300.0,
        )
        return
    want_map, unplaced = desired_map(
        cur, el, n_probe, admit, evict, dark=dark, rank=rank
    )
    moved = [i for i in range(len(cur)) if want_map[i] != cur[i]]
    if unplaced:
        # A capacity decision: logged, not absorbed silently.
        _log_rl(
            "prnmap-full",
            "PRN MAP %s: %d satellite(s) want a slot and cannot have one (%s) -- every "
            "slot holds something we also want. Raise the slot count (node restart) or "
            "accept the loss."
            % (
                tag,
                len(unplaced),
                ", ".join(_rank_txt(p, el, rank, bore) for p in unplaced[:6]),
            ),
            every_s=600.0,
        )
    if not moved:
        return
    _why = "%d slot(s): %s" % (
        len(moved),
        ", ".join("s%d %d->%d" % (i, cur[i], want_map[i]) for i in moved[:6]),
    )
    # One post, the whole map, one deadline: the nodes cross once however many slots move,
    # and the map is never half-applied.
    if now - st.last_swap_t < a.prn_reconfig_interval_s:
        return
    _new = ", ".join(_rank_txt(want_map[i], el, rank, bore) for i in moved[:6])
    _apply_map(ctx, st, cur, want_map, moved, _why, _new, now)
    return


def _rank_txt(p, el, rank, bore):
    """A PRN and what ranked it, for the log: its elevation, or its least separation."""
    if bore:
        return "PRN %d sep %.1f" % (p, -rank.get(p, -99.0))
    return "PRN %d el %+.0f" % (p, el.get(p, -99.0))


# Spacing of the look-ahead's predictions. Near boresight a LEO satellite moves 0.3-0.7 deg/s,
# so the sampled minimum misses the closest approach by at most a few degrees.
RANK_STEP_S = 10.0


def sep_ahead(ctx, incap):
    """{prn: least separation from the boresight, deg, over [now, now + --prn-rank-lookahead-s]}
    for every satellite of this chain predicted in that window, or None (logged) when it cannot
    be predicted: the boresight unknown, or no ephemeris.

    A satellite predicted only later in the window is a candidate too, so its slot is held
    before it arrives. The predictions are predict_all's, as brdc_predict makes them for
    ctx.pred, on this chain's records (constellation, PRN floor, capability) only."""
    a = ctx.args
    tag = log_tag() or a.signal
    el0, az0 = sky.BORESIGHT_EL_DEG, sky.BORESIGHT_AZ_DEG
    if not sky.BORESIGHT_KNOWN or el0 is None or az0 is None:
        _log_rl(
            "prnmap-nobore",
            "PRN MAP %s: --prn-rank boresight, but the boresight is unknown -- the map is "
            "left alone." % tag,
            every_s=600.0,
        )
        return None
    alm = ctx.brdc_alm
    eph = alm.get("eph") if alm else None
    if not eph:
        _log_rl(
            "prnmap-noeph",
            "PRN MAP %s: --prn-rank boresight, but there is no ephemeris to predict from "
            "-- the map is left alone." % tag,
            every_s=600.0,
        )
        return None
    capable = ctx.capable
    recs = {
        k: v
        for k, v in eph.items()
        if k[0] == ctx.alm_sys
        and k[1] >= ctx.alm_min_prn
        and (capable is None or k[1] in capable)
        and k[1] not in incap
    }
    # The almanac stage's epoch for ctx.pred.
    t_now = (axis_now_utc(ctx) or ctx.alm_now()).timestamp()
    n = max(0, int(math.ceil(a.prn_rank_lookahead_s / RANK_STEP_S)))
    sep = {}
    for k in range(n + 1):
        t = t_now + min(k * RANK_STEP_S, a.prn_rank_lookahead_s)
        pa = alm["mod"].predict_all(
            recs, a.lat, a.lon, a.alt, t, mask_deg=-90.0, health_gate=False
        )
        for (_s, p), v in pa.items():
            d = sky.boresight_sep_deg(v["el"], v["az"], el0, az0)
            if d < sep.get(p, 181.0):
                sep[p] = d
    return sep


def probe_order(el, dark=(), held=()):
    """Noise-probe candidates, best first: the `dark` PRNs (those in `held` first, each group
    in PRN order), then every PRN of `el` ({prn: elevation deg}) below -15 deg, deepest first.

    Dark PRNs (--probe-dark) are signal-free here at any time: satellites unable to broadcast
    this signal, or --probe-dark-prns (codes no satellite transmits, satellites that never
    rise here). Every such satellite qualifies (on glo_l2oc the plain GLO-M slots as well as
    the M+ ones), so the ones the nodes already hold come first:
    the map then has nothing to swap. PRN order keeps the choice stable from cycle to cycle.
    The broker's selector (held = the nodes' map) and desired_map (held = the current map)
    both order probes by this, so the map holds the probes the selector picks. Callers take
    the first --noise-probes.
    """
    held = set(held or ())
    deep = sorted((p for p, e in el.items() if e < -15.0), key=lambda p: el[p])
    dark = sorted(dark, key=lambda p: (p not in held, p))
    return list(dict.fromkeys(dark + deep))


def desired_map(cur, el, n_probe, admit_deg, evict_deg, dark=(), rank=None):
    """The map the chain should hold: every satellite worth tracking, plus the noise probes.

    Wanted: every satellite up (admitted at >= `admit_deg`, a held one kept until it falls
    below `evict_deg`), then `n_probe` noise probes in probe_order: the `dark` PRNs
    (--probe-dark), then the deepest below -15 deg.

    `rank` ({prn: value}, higher is better; default `el`) is what "up" and the thresholds are
    judged on and what orders the slots to reuse; a PRN not in it is dead. The probes are
    always chosen on elevation, as the broker's probe selector chooses them.

    Returns (want_map, unplaced). `want_map` is `cur` with as much of the wanted set placed as
    there are slots; `unplaced` is whoever did not fit, best first, which the caller must
    report rather than hide.

    Stability over minimality: every changed slot costs a re-acquisition, so a satellite
    already held keeps its slot and only unwanted slots are reused. Recomputing an optimal
    assignment each cycle would churn the map for no gain.

    Hysteresis: without it a satellite at the horizon flaps in and out every cycle, each flap
    a re-acquisition. The caller refuses admit_deg <= evict_deg.
    """
    rank = el if rank is None else rank
    held = set(cur)
    # Wanted: everything up (with hysteresis), then the deepest below -15 deg as probes.
    up = sorted(
        (
            p
            for p, e in rank.items()
            if e >= admit_deg or (p in held and e >= evict_deg)
        ),
        key=lambda p: -rank[p],
    )
    probes = probe_order(el, dark, held)[:n_probe]
    want = list(dict.fromkeys(up + probes))  # ordered, de-duplicated: up wins ties
    place = [p for p in want if p not in held]
    # Reusable slots, worst first: PRNs with no prediction at all (no ephemeris, or dropped
    # as incapable), which produce nothing, then the ones furthest below the horizon. Never a
    # slot we still want.
    free = sorted(
        (i for i, p in enumerate(cur) if p not in want),
        key=lambda i: (cur[i] in rank, rank.get(cur[i], -91.0)),
    )
    want_map = list(cur)
    for i, prn in zip(free, place):
        want_map[i] = prn
    unplaced = place[len(free) :]
    # A dead slot left over goes to the best remaining satellite. A slot whose PRN has no
    # prediction produces nothing, so filling it costs no re-acquisition; the admit mask
    # justifies evictions, and this is not one. Without it a satellite between -15 deg and the
    # admit mask (too high to be a probe, too low to admit) is refused a slot that stands
    # empty.
    # Only a dead slot: a slot holding a real satellite we merely do not want keeps it.
    # Trading it for another unwanted satellite gains nothing and costs a cold acquisition,
    # and with one satellite left unslotted the two would trade places every interval.
    if len(place) < len(free):
        spare = [i for i in free[len(place) :] if cur[i] not in rank]
        rest = sorted(
            (p for p in rank if p not in want and p not in want_map),
            key=lambda p: -rank[p],
        )
        for i, prn in zip(spare, rest):
            want_map[i] = prn
    return want_map, unplaced


def _at_hop(ctx, a, now):
    """The absolute F-engine hop every node should swap on, or None if one cannot be picked.

    The point is that every node crosses the discontinuity on the same frame. A map posted for
    "now" lands on whatever frame each node is building, so the combiner folds a window whose
    instances disagree about which satellite slot p holds: an accumulator-identity error that
    no row shows, since each is well-formed on its own. Naming an absolute hop makes the swap
    simultaneous by construction.

    The F-engine counter, not wall time: it is the axis the records are indexed by and it is
    identical on every node, while the nodes run at different lags behind the sky (the AXIS
    INST line), so a wall-clock deadline would land on a different frame on each.

    Hops, not samples: `fe_hop_now` is the combiner's pow_hop (sample_seq / fft_len), and the
    node tests the deadline against its frame's first hop. The wire key `at_hop` names the
    unit.

    None when the axis is unknown, too old, or the deadline cannot be computed; the caller
    then posts without a deadline and each node applies at its next frame boundary. That
    fails open, because a slot stuck on a set satellite produces nothing, but every None path
    logs.
    """
    fh = getattr(ctx, "fe_hop_now", None)
    ft = getattr(ctx, "fe_hop_t", None)
    if fh is None or ft is None:
        _log_rl(
            "prnmap-noaxis",
            "PRN MAP %s: no F-engine axis this cycle -- a swap will post UNSCHEDULED, so "
            "the nodes will cross on different frames. Degraded, deliberately: an "
            "unsynchronised swap beats a slot stuck on a satellite that has set."
            % (log_tag() or a.signal),
            every_s=300.0,
        )
        return None
    try:
        hps = float(a.hops_per_sec)
        # Advance the sample to the cycle clock by its age, then add the lead. The status
        # poll stamps fe_hop_t on the frozen cycle clock, so this cycle's sample has age 0
        # and prn_reconfig_lead_s must cover the in-cycle delay to the POST; a positive age
        # means the sample is left from an earlier poll, because this cycle's poll failed or
        # its newest hop fell below the axis's (the poll then publishes the kept sample).
        # A deadline already past is applied at each node's next frame, indistinguishable
        # from a met one.
        age = float(now) - float(ft)
        if not (0.0 <= age <= float(a.prn_reconfig_axis_max_age_s)):
            _log_rl(
                "prnmap-axisage",
                "PRN MAP %s: the F-engine axis sample is %.1f s old (limit %.0f) -- "
                "extrapolating it that far would be a FABRICATED deadline, so this swap "
                "posts UNSCHEDULED. Check the status poll and pow_hop."
                % (log_tag() or a.signal, age, a.prn_reconfig_axis_max_age_s),
                every_s=300.0,
            )
            return None
        lead = float(a.prn_reconfig_lead_s)
        return int(round(float(fh) + (age + lead) * hps))
    except Exception as e:
        # Log it: a silent None would degrade every swap to unscheduled and look like a
        # healthy fleet with a quiet sky. A missing or unparseable setting is a configuration
        # fault, even though the swap still goes out.
        _log_rl(
            "prnmap-sched",
            "PRN MAP %s: cannot compute a swap deadline (%s) -- posting UNSCHEDULED. "
            "This is a configuration fault, not a sky condition."
            % (log_tag() or a.signal, e),
            every_s=300.0,
        )
        return None


def _apply_map(ctx, st, cur, want_map, moved, why, new, now):
    """POST the whole map to every producer with one deadline, then to the followers without
    it. One post moves any number of slots, so the nodes cross once and the map is never
    half-applied. `new` names the satellites moved in, for the log."""
    a = ctx.args
    tag = log_tag() or a.signal
    st.last_swap_t = now
    pairs = _pairs(ctx, st)
    if pairs is False:
        return
    # One deadline for every node, whichever way it is posted (_map_request), so a fleet of
    # block and set_prns nodes crosses on one frame.
    at_hop = _at_hop(ctx, a, now)
    ok, bad = 0, ""
    for url, body, where, posted in _map_posts(
        st, _endpoints(ctx), want_map, at_hop, pairs
    ):
        try:
            _post(url, body, timeout=a.prn_reconfig_timeout_s)
            ok += len(posted)
        except Exception as e:
            bad = "%s: %s" % (where, refusal(e))
    n_follow = 0
    for ep in _followers(ctx):
        try:
            # The search gets the map but not the deadline: it applies a staged map between
            # passes, with no frame boundary to test a deadline against. It is not in the
            # record path, so an early swap there costs a re-scan, not a corrupted
            # accumulator. Always at its set_prns, even where its config gives it a
            # slots_config block: a search serves no get_prns to name one, and a binary
            # without slots_config would answer a POST to a block with 200 and change nothing.
            _post(
                "%s/set_prns" % ep, {"prns": want_map}, timeout=a.prn_reconfig_timeout_s
            )
            n_follow += 1
        except Exception as e:
            # A search whose list did not move hunts a satellite that has no slot and misses
            # one that has: worth logging, but no reason to leave the producer half-swapped.
            _log(
                "PRN MAP: follower %s refused the map (%s) -- it now searches a DIFFERENT "
                "set from the one the tracker holds." % (ep, refusal(e))
            )
    if ok == 0:
        st.err = bad
        _log("PRN MAP %s: %s REFUSED by every node (%s)" % (tag, why, bad))
        return
    st.swaps += 1
    st.applied = list(want_map)
    # The local map is not updated here: the next sweep reads it back, so the stage always
    # diffs against what the nodes hold, and a POST that is accepted but does not take stays
    # visible.
    st.maps.clear()  # a full re-sweep before the next decision
    st.blocks.clear()
    st.tried.clear()
    st.poll_t = 0.0
    _log(
        "PRN MAP %s: %s -- posted to %d/%d node(s)%s%s, %s. Every moved slot acquires COLD: "
        "expect them dark for a minute or two. New satellites: %s."
        % (
            tag,
            why,
            ok,
            len(_endpoints(ctx)),
            (" (%d failed: %s)" % (len(_endpoints(ctx)) - ok, bad)) if bad else "",
            (" + %d searcher(s)" % n_follow) if n_follow else "",
            ("all crossing together at hop %d" % at_hop)
            if at_hop is not None
            else "UNSCHEDULED (no axis) -- the nodes will cross on different frames",
            new,
        )
    )
