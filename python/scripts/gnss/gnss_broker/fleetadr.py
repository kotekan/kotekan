"""Fleet ADR: the accumulated carrier phase at exact hops, from the telemetry records.

The observable. The tracker removes a commanded carrier phase Phi_cmd from the data and the
prompt carries what is left, so the received carrier phase is Phi_rx = Phi_cmd - arg(A)/2pi
(gnssRecord.hpp). Both halves are ambiguous on their own and both ambiguities die in the
per-record increment: the commanded advance over a record is known from the Doppler the
replica ran at, and the measured half is arg(A_k conj A_{k-1}), ~1e-3 cycles per record
while the carrier loop holds, against an unambiguous range of +-0.25.

Why not slot 15. The record's own commanded increment (REC_CPHASE) is float32, and on CHORD
the commanded phase is anchored at RF, so the increment is ~1.2e7 cycles per record and the
slot rounds it to whole cycles. An ADR folded from it (the C++ combiner's adr_cycles) is a
+-0.5 cycle per record random walk, not a carrier phase. The replica runs at a constant
f_c + dop within a record (propagate_seed per record, the re-pin step folded so the prompt
stays continuous), so the commanded advance over [k-1, k] is exactly
    (f_c + dop_{k-1}) * dt
with dop from slot 1 (float32, ~20 cycles of Doppler per record: ulp 2e-6) and dt from the
integer hops. The nominal f_c*dt is exact in rationals and kept out of the accumulator, which
therefore holds only the Doppler-integrated phase and never loses a double's precision.

The carrier trim is not in the export. The despread runs its replica at dop + ctrim, and the
assembler then rotates the exported prompt by the NCO phase it accumulates from f_nco = ctrim,
which takes the trim back out: what ships is the prompt relative to the model Doppler alone.
So the commanded advance the export is measured against is dop*dt, and slot 19 (the applied
trim's phase increment over the record) is carried here only as a record of what the carrier
loop commanded (`trim_cycles`). Adding it to the advance would put the trim into the ADR: a
geometry-free drift of lambda * d(trim)/dt between a trimmed band and an untrimmed one,
which no ionosphere makes.

Why it lives here. Every record in the telemetry carries its absolute hop and every chain
shares the one F-engine hop axis, so an ADR folded here is exact where it matters (pairing two
bands into the geometry-free combination needs equal epochs to ~1e-12 s, i.e. the same integer
hop) and common across all bands at once. Stamped with the arc's first hop too.

The increments are cross-products, not phasors. Every instance despreads the same seed with
the same fleet trim, so their prompts are one phasor seen through each instance's channel
subset, but each carries a different constant (the assembler's NCO origin is set per
instance), and that NCO is where the tracker folds the re-pin phase steps (Delta_dop*t_abs)
to keep the exported prompt continuous. REC_PHI0 is that accumulator, and it jumps by radians
every record. The comb's cross-instance rule (multiply by exp(+i*phi0)) puts instances on one
reference within a record; applied across records it re-injects the folded steps, and an ADR
built that way walks by hundreds of cycles. So the exported prompt is used as exported, and
each instance's per-record increment is
    arg( S_i(k) * conj(S_i(k-1)) ) / 4pi,    S_i = H_i^2 + T_i^2,
where H is the head amplitude and T = A - H: the instance's constant cancels in the product
and the fold stays folded. Squaring makes S sign-free (overlay pilots flip sign record to
record) and straddle-immune (both segments of a record that spans a secondary-chip transition
add in power). A record with no head (PH zero: a tracker that does not segment) is taken as
head == A, tail 0, and S reduces to A^2.

The fleet combine is a median of per-instance phases, not of increments. Consecutive
increments of one instance telescope: sum_k arg(S_i(k) conj S_i(k-1)) is the phase of S_i(k)
minus that of S_i(0), and the per-record noise does not accumulate. A fleet increment formed
first (the phase of sum_i S_i(k) conj S_i(k-1), or a median of the instances' increments)
does not telescope: its weights (|S_i|^2, which swing with where the secondary chip flips
inside each record) and its membership change every record, so each fleet increment carries
fresh noise and their sum is a random walk. So each vouching instance keeps its own
continuous residual phase, an instance that (re)joins is placed at the fleet's value, an
instance that slips by a half cycle (the squared phasor's period) is repaired by whole
half-cycles before the median is taken (see the note in fold_record), and the fleet residual
is the median of the instances' phases.

The broker does not re-fold the producer's phase. The assembler folds the replica's
per-record re-pin step into its NCO from a history shared across the pipeline's command
instances, so the exported prompt is continuous across frame boundaries as well as inside a
frame. A repair here keyed on REC_PHI0's per-record step cannot tell a wrong boundary fold
from a seed re-pin: at a re-pin the step is thousands of cycles modulo one, i.e. a random
angle, and a "repair" of a boundary that happens to be a re-pin record injects a random
half-cycle into the arc, a per-satellite rate error the loop's own estimators never see. A
wrong producer fold is a producer bug, fixed at the producer.

The commanded increment must cover our step. The advance over (prev -> hop) needs the Doppler
the replica ran at from prev, so only instances that were present at prev can vouch for it;
if fewer than min_inst can, the arc ends: an increment we cannot account for is a break, not
a guess.

One instance (min_inst 1, a one-receiver instrument). There is no median to repair a slip and no
fleet to vote on silence, and one record can be far too short to measure on: GuoWang's ranging
half fills one of every two 1 ms records, so alternate records carry ~1% of the replica energy and
a step between consecutive records is mostly noise. So each record's phasor is the instance's
squared prompts summed over its last SOLO_WIN_REC records, weighted by replica energy, and the
lock is judged on that (see _solo_smooth and fold_record).

The one-instance fold exists twice: here, and in C++ (native/fadr_solo.cpp, NativeFleetAdr), which
gives the same bits and is what --fadr-native 2 runs. A change to records_of_frame, _wipe,
_solo_smooth, SignLoop or fold_record is a change to both; test_fadr_native.py compares them, and
--fadr-native 1 does on the live stream.

The whole-cycle fold (FleetAdr full_cycle). Squaring is needed only where the prompt can change
sign between records. On a pilot whose replica carries its overlay the exported prompt keeps its
sign, so the plain prompt A is folded instead: S_i = A, the increment arg(S_i(k) conj S_i(k-1)) /
2pi is unambiguous to +-0.5 cycles, and a slip is a whole cycle. A step past a quarter cycle is
the prompt changing sign (a deep null, or a replica-side flip), its +-0.5 set by noise, so the arc
ends there instead. The verdicts keep their operating points: power in dB, and the agreement of
the squared steps.

Sign wiping (FleetAdr wipe_signs, one instance only). A data signal's head and tail each carry a
sign the receiver does not know. A carrier loop (SignLoop, the one GnssCoherentCombiner runs under
adr_wipe_signs) turns each along its phase, and the wiped prompt is folded as a pilot's is, a step
past a quarter cycle again ending the arc. The loop starts on either of two phases half a cycle
apart, so an arc is ambiguous by half cycles. Noise wiped this way looks coherent, its signs being
chosen to agree, so the lock is judged on S = H^2 + T^2, which the phase never reads.
"""

import cmath
import collections
import ctypes
import math
import struct
import time
from fractions import Fraction

from gnss_broker import native

from gnss_broker.telem import (
    _HDR_BYTES,
    REC_DOPPLER,
    REC_P_RE,
    REC_P_IM,
    REC_P_ENERGY,
    REC_PH_RE,
    REC_PH_IM,
    REC_TRIM_INC,
    REC_PROJ_COST,
    REC_PROJ_K,
    REC_PROJ_SRC,
)

HPS = Fraction(390625, 2)  # F-engine hops per second (3.2e9 / 16384), exact
GRID_HOPS = 96 * 2048  # ~1.0066 s: a record hop common to every chain (see SatAdr.grid)
GRID_KEEP = 4  # grid snapshots retained per satellite (see SatAdr.grid)
EPOCH_MARGIN_WIN = 64  # windows: TelemClient's epoch_margin (see FleetAdr.fold_windows)
TWO_PI = 2.0 * math.pi
FOUR_PI = 4.0 * math.pi
# The record slots the fold reads and a struct that unpacks just those from a row, skipping the
# slots between them as pad bytes. records_of_frame names them in this order, the slot order.
_ROW_SLOTS = (
    REC_DOPPLER,
    REC_P_RE,
    REC_P_IM,
    REC_P_ENERGY,
    REC_PH_RE,
    REC_PH_IM,
    REC_TRIM_INC,
    REC_PROJ_COST,
    REC_PROJ_K,
    REC_PROJ_SRC,
)
assert list(_ROW_SLOTS) == sorted(_ROW_SLOTS)
_ROW = struct.Struct(
    "<"
    + "".join(
        "%dxf" % (4 * (s - p - 1)) for p, s in zip((-1,) + _ROW_SLOTS, _ROW_SLOTS)
    )
)


class SatAdr(object):
    """One satellite's running arc."""

    __slots__ = (
        "hop",
        "hop0",
        "adr",
        "trim",
        "res",
        "arc",
        "n",
        "n_inst",
        "inst_prev",
        "inst_x",
        "t",
        "grid",
        "dark",
        "dark_silent",
        "noenergy",
        "lvl",
        "n_silent",
        "silent",
        "run",
        "win",
        "blk",
        "loop",
        "zb",
        "nb",
        "nb_seen",
        "proj",
        "last_break",
    )

    def __init__(self):
        self.hop = None  # hop of the last record folded
        self.hop0 = None  # first hop of the current arc
        self.adr = (
            0.0  # Doppler-only cycles since hop0 (commanded minus residual, minus
        )
        # the nominal f_c*dt, which is added back exactly at publish)
        self.trim = 0.0  # commanded carrier-trim cycles over the same arc
        self.res = 0.0  # residual cycles over the same arc: model minus received
        self.arc = 0  # increments at every break
        self.n = 0  # records folded into this arc
        self.n_inst = 0  # instances behind the last record
        self.inst_prev = (
            {}
        )  # inst -> (hop, dop_hz, S_i) of that instance's last record seen
        self.inst_x = (
            {}
        )  # inst -> that instance's own continuous residual phase, cycles
        self.t = 0.0  # wall time of the last fold
        # The grid snapshots [(hop, adr, arc, n), ...], oldest first, at most GRID_KEEP of
        # them: the state at each recent record whose hop is a multiple of GRID_HOPS. Every
        # chain's records sit on hops that are multiples of the record length, so grid hops
        # are the same hops on every chain: the epochs at which two bands pair exactly. The
        # live value above is whatever hop this cycle ended on.
        #
        # A history, not the newest only. The fold and the publish run once per broker cycle
        # (--interval, 2 s in production) against this ~1.0066 s grid, so a single slot would
        # publish every other grid hop, each chain its own alternate, and bands would pair on
        # few of them. Four snapshots span ~4 s, so consecutive 2 s cycles overlap by two and
        # no hop is lost unless a cycle is more than GRID_KEEP grid hops late.
        self.grid = []
        self.dark = 0  # consecutive records with too few usable instances since the last good fold
        self.dark_silent = 0  # of those, records that silence (not absence) made dark
        # records since the last good fold whose telemetry arrived with no prompt energy on any
        # instance (counted in FleetAdr.fold_windows: they never reach the fold)
        self.noenergy = 0
        self.lvl = {}  # inst -> [level dB, records learned] of its prompt power |S_i|
        self.n_silent = 0  # instances in the last record when it was silent
        self.silent = (
            False  # the satellite's prompts have lost the signal (see fold_record)
        )
        self.run = 0  # records in a row towards entering or leaving silence
        # min_inst 1 (see _solo_smooth): inst -> its last SOLO_WIN_REC (weighted S, weight);
        # inst -> [block sum, records, previous block sum]; the unit phase steps between the
        # last SOLO_POOL_BLK blocks; blocks closed, and closed blocks already judged
        self.win = {}
        self.blk = {}
        self.loop = {}  # wipe_signs: inst -> its SignLoop
        self.zb = []
        self.nb = 0
        self.nb_seen = 0
        # this cycle's projection basis over the instances' records: [sum of b over records
        # with a basis in force, their count, the largest rank, the OR of the sources]
        self.proj = [0.0, 0, 0, 0]
        self.last_break = None  # why the last arc ended (see fold_record)


DARK_DB = 10.0  # the instances' prompt power this far below their level is down
R_MIN = 0.5  # agreement of the instances' phase steps below this is noise (signal ~1, noise ~0.25)
R_MIN_INST = 6  # instances needed for an agreement or level verdict
SILENT_MIN_REC = 5  # records in a row to enter (or, still down, leave) silence (~50 ms)
# A one-instance receiver (min_inst 1) has no instances to agree. Its record is the smoothed phasor
# of _solo_smooth (10 ms on the bladeRF: five GuoWang frames, ~10 dB above one 1 ms record), and
# two verdicts judge it. Fast: the window's mean record power down dark_db against its level makes
# the record dark at once; it sees a strong satellite lost (blockage) within the window, and a weak
# one barely moves it. Slow: the mean resultant R of the unit phase steps between disjoint
# SOLO_WIN_REC-record blocks, pooled over SOLO_POOL_BLK blocks (~0.3 s). The lock holds while R >=
# SOLO_R_MIN and is (re)gained only at R >= SOLO_R_LOCK, each verdict taking SOLO_RUN_BLK blocks in
# a row, and a satellite folds nothing until half the pool has judged it. Measured on gx10
# (GuoWang, Galileo E5b): noise and absent satellites have R ~0.15, never 0.3; tracked ones
# 0.95-1.00; weaker ones that hold a phase 0.65-0.92; marginal ones near 20 dB-Hz 0.3-0.45, which
# the hysteresis keeps silent instead of folding arcs of noise. Noise reaches 0.5 over 30 blocks
# with probability ~exp(-7.5).
SOLO_WIN_REC = 10
SOLO_POOL_BLK = 30
SOLO_R_MIN = 0.5
SOLO_R_LOCK = 0.7
SOLO_RUN_BLK = 3
LVL_DECAY_DB_H = 20.0  # the level follows a fade slower than this (dB per hour)
LVL_EMA_REC = 10000  # records (~100 s) the level averages over, once warm
LVL_WARM_REC = 100  # records (~1 s) an instance must have been seen before it counts
BREAK_LOG_MIN_REC = 100  # an arc shorter than this (~1 s) ends without a log line


# SignLoop: the constants of gnssSignLoop.hpp, where each is explained.
LOOP_ZETA = 0.707
LOOP_WN = 10.0 / 0.53
LOOP_W_AMP = 0.01
LOOP_W_POW = 0.005
LOOP_LOCK_MIN = 0.2
LOOP_RATE_RECORDS = 128
LOOP_RATE_SIG2 = 25.0
LOOP_RATE_MIN_HZ = 3.0
LOOP_MAX_GAP_S = 0.050


class SignLoop(object):
    """A second-order carrier loop on one satellite's sign-wiped prompt: gnss::SignLoop of
    lib/stages/gnss/gnssSignLoop.hpp at rate_lag 2, in the same steps."""

    __slots__ = ("th", "om", "amp", "pow_i", "pow_q", "rsum", "rpow", "p1", "p2", "n")

    def __init__(self):
        self.th = self.om = self.amp = self.pow_i = self.pow_q = self.rpow = 0.0
        self.rsum = self.p1 = self.p2 = 0j
        self.n = 0

    def lock(self):
        p = self.pow_i + self.pow_q
        return (self.pow_i - self.pow_q) / p if p > 0.0 else 0.0

    def wipe(self, h, t, dt):
        """The record of head h and tail t (each weighing by its replica energy), dt seconds after
        the last one, with both turned by the signs that put them along the loop's phase.
        """
        self.th += self.om * dt
        a = h + t
        if a == 0:
            return 0j  # a record of zeros has no phase: the loop coasts
        if self.n == 0:
            self.th = cmath.phase(a)
        self.n = n = self.n + 1
        rot = cmath.rect(1.0, -self.th)
        h *= rot
        t *= rot
        z = (-h if h.real < 0.0 else h) + (-t if t.real < 0.0 else t)
        v = z * rot.conjugate()
        zi, zq = z.real, z.imag
        self.amp += max(LOOP_W_AMP, 1.0 / n) * (zi - self.amp)
        w = max(LOOP_W_POW, 1.0 / n)
        self.pow_i += w * (zi * zi - self.pow_i)
        self.pow_q += w * (zq * zq - self.pow_q)
        if self.amp > 0.0:
            e = min(max(zq / self.amp, -1.0), 1.0)
            self.th += 2.0 * LOOP_ZETA * LOOP_WN * dt * e
            self.om += LOOP_WN * LOOP_WN * dt * e
        if n > 2:
            d = v * self.p2.conjugate()
            d *= d
            self.rsum += d
            self.rpow += d.real * d.real + d.imag * d.imag
        self.p2, self.p1 = self.p1, v
        if dt > 0.0 and n % LOOP_RATE_RECORDS == 0:
            rate = cmath.phase(self.rsum) / (4.0 * dt)
            unlocked = self.lock() < LOOP_LOCK_MIN
            move = (
                unlocked
                and abs(self.rsum) ** 2 > LOOP_RATE_SIG2 * self.rpow
                and abs(rate - self.om) > TWO_PI * LOOP_RATE_MIN_HZ
            )
            if move:
                self.om = rate
                self.pow_i = self.pow_q = 0.0
            if move or not unlocked or n % (8 * LOOP_RATE_RECORDS) == 0:
                self.rsum, self.rpow = 0j, 0.0
        return v


def _wipe(st, i, v, hop, hps):
    """A record of records_of_frame's wipe_signs form with S its sign-wiped prompt, and the squared
    S behind it for the lock verdict (_solo_smooth)."""
    pv = st.inst_prev.get(i)
    dt = (hop - pv[0]) / float(hps) if pv is not None else 0.0
    loop = st.loop.get(i)
    if loop is None or not 0.0 < dt < LOOP_MAX_GAP_S:
        loop = st.loop[i] = SignLoop()
        dt = 0.0
    e = v[6]
    return v[:2] + (loop.wipe(v[7], v[8], dt) / e,) + v[3:7] + (v[2],)


def _solo_smooth(st, i, v, hop, hpr, full_cycle=False):
    """A one-instance record (min_inst 1): (dop_hz, trim_inc, S, power) with S the instance's
    squared prompts over its last SOLO_WIN_REC records, weighted by replica energy (v[6], 1 when
    absent) and normalised by the weights, and power the same weighted mean of |S_k|. The power
    verdict reads that incoherent mean: noise can cancel the coherent sum by 10 dB for a record
    at ~30 dB-Hz, but not the mean of ten powers. A record's prompt is normalised by its replica
    energy e, so
    its noise power goes as 1/e: weight e keeps a record that holds 1% of the replica (the empty
    half of a GuoWang frame) from steering the phase. The phase is that of the window, ~half of it
    behind `hop`: residual Hz x (SOLO_WIN_REC - 1) / 2 records of lag (~1e-3 cycles at 0.3 Hz).
    The window restarts after a missing record. Also closes the instance's disjoint
    SOLO_WIN_REC-record blocks and keeps the unit phase steps between them for the lock verdict.
    With full_cycle S is the plain prompt's, and the power and the kept steps are its squares. A
    sign-wiped record (_wipe) brings the squared prompt the kept steps are formed from.
    """
    w = v[6] if len(v) > 6 else 1.0
    ws = w * v[2]
    sq = v[7] if len(v) > 7 else None
    pv = st.inst_prev.get(i)
    q = st.win.get(i)
    b = st.blk.get(i)
    if q is None or pv is None or pv[0] != hop - hpr:
        q = st.win[i] = collections.deque(maxlen=SOLO_WIN_REC)
        b = st.blk[i] = [0j, 0, None]
    q.append((ws, w, w * abs(v[2]) ** (2 if full_cycle else 1)))
    z = sum(x[0] for x in q)
    wt = sum(x[1] for x in q)
    pw = sum(x[2] for x in q)
    b[0] += ws if sq is None else w * sq
    b[1] += 1
    if b[1] == SOLO_WIN_REC:
        if b[2] is not None:
            d = b[0] * b[2].conjugate()
            if full_cycle and sq is None:
                d *= d
            st.zb.append(d / abs(d) if d else 0j)
            del st.zb[:-SOLO_POOL_BLK]
            st.nb += 1
        b[2] = b[0]
        b[0], b[1] = 0j, 0
    if wt <= 0.0:
        return (v[0], v[1], 0j, 0.0)
    return (v[0], v[1], z / wt, pw / wt)


def fold_record(
    st,
    hop,
    per_inst,
    hpr,
    hps=HPS,
    max_gap_rec=3,
    min_inst=2,
    grid_hops=GRID_HOPS,
    dark_db=DARK_DB,
    lvl_decay_db_h=LVL_DECAY_DB_H,
    full_cycle=False,
    wipe_signs=False,
):
    """Fold one record hop into `st`.

    per_inst: {inst: (dop_hz, trim_inc, S_i, ...)} for the instances that despread this PRN at
    `hop`, S_i the instance's squared prompt as exported (its plain prompt with full_cycle, see the
    module note); any further slots are not read here. wipe_signs (min_inst 1 only) takes the
    records of records_of_frame's wipe_signs form and folds their wiped prompts as full_cycle does.
    Returns True if the record extended the arc, False if it started a new one (or was dropped
    for having too few instances).
    """
    # The prompt must still carry the signal. A record whose prompts have lost the signal is
    # silent, not measuring: their phases are noise, and an increment folded from them walks
    # the arc by up to a quarter cycle per record while the arc key holds (a bright satellite
    # crossing the beam blinds every arc it captures this way). A silent record is treated
    # like an energy-less one, so the arc ends and a new one starts when the signal returns.
    # Silence needs both of: the instances' prompt power down dark_db against their own level
    # (median over instances), and their phase steps disagreeing (R, the mean resultant of the
    # unit steps S_i(k) conj S_i(k-1), below R_MIN; ~1 while the phase is measured, ~0.25 for
    # twelve noise prompts), for SILENT_MIN_REC records in a row, each verdict needing
    # R_MIN_INST instances. Power alone is not enough: a strong satellite's power can swing by
    # more than dark_db with its phase still measured, and a seed re-pin dips every instance
    # for one record. Silence ends when the power is back, or when the steps agree again for
    # SILENT_MIN_REC records. The level is a dB mean over ~LVL_EMA_REC records, learning from
    # every record whose phase is measured or whose power is within the margin, and decaying
    # lvl_decay_db_h under a dip it does not learn from. |S_i| is the prompt normalised by
    # its replica energy (records_of_frame).
    decay_db = lvl_decay_db_h * (hpr / float(hps)) / 3600.0
    # radians of prompt phase per cycle, and the period (cycles) a step is ambiguous by
    full_cycle = full_cycle or wipe_signs
    turn, per = (TWO_PI, 1.0) if full_cycle else (FOUR_PI, 0.5)
    if wipe_signs:
        per_inst = {i: _wipe(st, i, v, hop, hps) for i, v in per_inst.items()}
    if min_inst == 1:
        per_inst = {
            i: _solo_smooth(st, i, v, hop, hpr, full_cycle) for i, v in per_inst.items()
        }
    inst_prev = st.inst_prev
    inst_x = st.inst_x
    lvl = st.lvl
    hop_before = hop - hpr
    prev = st.hop
    contiguous = prev is not None and 0 < hop - prev <= max_gap_rec * hpr
    dt = (hop - prev) / float(hps) if contiguous else 0.0
    x0 = st.res
    z = 0j
    n_r = 0
    drops = []
    # (level entry, power dB) of the warm instances below the margin, judged once `coherent` is
    # known
    dips = []
    live = []  # the instances with a prompt
    # Instances present at prev vouch for the step: their Doppler ran the replica from prev,
    # and their cross-product carries the received increment with the constant cancelled. Each
    # voucher advances its own phase. Gathered here, used only if the record is not silent.
    vouch = []
    v_dcmd = []
    v_trim = []
    xs = []
    for i, v in per_inst.items():
        s = v[2]
        if not s:
            continue
        live.append(i)
        pv = inst_prev.get(i)
        if pv is not None and pv[2]:
            d = s * pv[2].conjugate()
            if pv[0] == hop_before and d:
                u = d / abs(d)
                z += u * u if full_cycle else u
                n_r += 1
            if contiguous and pv[0] == prev:
                vouch.append(i)
                v_dcmd.append(pv[1] * dt)
                v_trim.append(v[1])
                xs.append(inst_x.get(i, x0) + cmath.phase(d) / turn)
        if min_inst == 1:
            p_db = 10.0 * math.log10(v[3])
        else:
            p_db = (20.0 if full_cycle else 10.0) * math.log10(abs(s))
        h = lvl.get(i)  # [level dB, records learned]
        if h is None:
            lvl[i] = [p_db, 1]
        elif h[1] < LVL_WARM_REC:
            h[0] += (p_db - h[0]) / min(h[1] + 1, LVL_EMA_REC)
            h[1] += 1
        else:
            drops.append(p_db - h[0])
            if p_db >= h[0] - dark_db:
                h[0] += (p_db - h[0]) / min(h[1] + 1, LVL_EMA_REC)
                h[1] += 1
            else:
                dips.append((h, p_db))
    if min_inst == 1:
        # One instance (see SOLO_WIN_REC): silence from the block steps, judged once per closed
        # block, and the record dark at once when its window's mean power is down dark_db. A
        # noise-only arc learns its level from noise and never drops, so silence is what ends it.
        if st.nb != st.nb_seen:
            st.nb_seen = st.nb
            n_b = len(st.zb)
            if n_b >= SOLO_POOL_BLK // 2:
                r = abs(sum(st.zb)) / n_b
                gained = st.silent and r >= SOLO_R_LOCK
                dropped = not st.silent and r < SOLO_R_MIN
                st.run = st.run + 1 if (gained or dropped) else 0
                if st.run >= SOLO_RUN_BLK:
                    st.silent, st.run = not st.silent, 0
        down = bool(drops) and min(drops) < -dark_db
        lost = st.silent or down or len(st.zb) < SOLO_POOL_BLK // 2
        coherent = not lost
    else:
        coherent = n_r >= R_MIN_INST and abs(z) >= R_MIN * n_r
        incoherent = n_r >= R_MIN_INST and not coherent
        down = len(drops) >= R_MIN_INST and sorted(drops)[len(drops) // 2] < -dark_db
        if not st.silent:
            st.run = st.run + 1 if (down and incoherent) else 0
            if st.run >= SILENT_MIN_REC:
                st.silent, st.run = True, 0
        elif not down:
            st.silent, st.run = False, 0
        else:
            st.run = st.run + 1 if coherent else 0
            if st.run >= SILENT_MIN_REC:
                st.silent, st.run = False, 0
    for h, p_db in dips:
        if coherent:
            h[0] += (p_db - h[0]) / min(h[1] + 1, LVL_EMA_REC)
            h[1] += 1
        else:
            h[0] -= decay_db
    if min_inst != 1:
        lost = st.silent
    st.n_silent = len(live) if lost else 0
    if lost:
        live = vouch = v_dcmd = v_trim = xs = ()
    n_usable = len(live)
    if n_usable < min_inst:
        # too few usable instances (no prompt, or silent): remember them; the gap is judged
        # when enough return
        st.dark += 1
        if lost:
            st.dark_silent += 1
        for i, v in per_inst.items():
            inst_prev[i] = (hop, v[0], v[2])
        return False
    n_vouch = len(vouch)
    flip = False
    if n_vouch >= min_inst:
        dcmd = sorted(v_dcmd)[n_vouch // 2]
        trim = sorted(v_trim)[n_vouch // 2]
        # the fleet value is the median of the vouchers' phases
        res = sorted(xs)[n_vouch // 2]
        # A slip is repaired before the final median is taken, not re-seated after. The
        # squared phasor's increment is ambiguous by half a cycle, so a weak instance whose
        # prompt phase moves more than a quarter cycle in one record steps its own sum by
        # exactly +-0.5 (a plain one's by +-1). Re-seating it to a median taken with the slipped values inside the
        # sorted list moves that median (one rank per slipper, several when a weak satellite's
        # instances slip together), and the re-seated copies then hold those ranks, so the
        # step stays. Undoing each slip by whole periods puts the instance back at its own
        # rank first, so the median never sees it move; re-seating remains only for an
        # excursion that is not a multiple of the period.
        slipped = [k for k, x in enumerate(xs) if abs(x - res) > 0.3]
        if slipped:
            for k in slipped:
                xs[k] -= round((xs[k] - res) / per) * per
            res = sorted(xs)[n_vouch // 2]
            for k, x in enumerate(xs):
                if abs(x - res) > 0.3:  # not a slip: an excursion, re-seat it
                    xs[k] = res
        flip = full_cycle and abs(res - st.res) > 0.25  # a sign change (module note)
    if n_vouch >= min_inst and not flip:
        inst_x.update(zip(vouch, xs))
        if n_vouch != n_usable:
            for i in live:
                if i not in inst_x:  # (re)joining: adopt the fleet's phase
                    inst_x[i] = res
        st.dark = 0
        st.dark_silent = 0
        st.noenergy = 0
        dres = res - st.res
        st.adr += dcmd - dres
        st.res += dres
        st.trim += trim
        st.n += 1
        ok = True
    else:
        if st.hop is not None:
            # Say why. Every arc break costs the carrier level of this satellite, and a break
            # on every satellite of every chain in the same second is a broker or node event,
            # not sky. The break records the gap, the records folded with too few usable
            # instances (dark, silent ones counted apart) and the instances' last-seen hops,
            # which say whether the telemetry stopped or the trackers did. A record with no
            # prompt energy on any instance never reaches the fold (records_of_frame leaves it
            # out): it is in the gap, and counted apart as noenergy when its telemetry arrived.
            _gap = (hop - prev) / float(hpr) if prev is not None else float("nan")
            _seen = sorted(inst_prev.get(i, (None,))[0] or 0 for i in per_inst)
            st.last_break = {
                "hop": hop,
                "n_rec": st.n,
                "gap_rec": _gap,
                "dark_rec": st.dark,
                "silent_rec": st.dark_silent,
                "noenergy_rec": st.noenergy,
                "n_usable": n_usable,
                "n_vouch": n_vouch,
                "inst_lag_rec": [(hop - h) / float(hpr) for h in _seen[-3:]],
            }
            if flip:
                st.last_break["flip"] = True
        st.dark = 0
        st.dark_silent = 0
        st.noenergy = 0
        st.arc += 1
        st.hop0 = hop
        st.adr = st.trim = st.res = 0.0
        st.inst_x = {i: 0.0 for i in live}
        st.n = 1
        ok = False
    st.hop = hop
    st.n_inst = n_usable
    for i, v in per_inst.items():
        inst_prev[i] = (hop, v[0], v[2])
    # every usable instance has a phase by now, so only a larger inst_x holds one that left
    if len(st.inst_x) != n_usable:
        here = set(live)
        for i in [i for i in st.inst_x if i not in here]:
            del st.inst_x[i]  # gone: it rejoins at the fleet's phase
    if hop % grid_hops == 0:
        st.grid.append((hop, st.adr, st.arc, st.n))
        del st.grid[:-GRID_KEEP]
    return ok


def records_of_frame(f, want, full_cycle=False, wipe_signs=False):
    """{prn: {r: (dop_hz, trim_inc, S_i, proj_cost, proj_k, proj_src, e)}} for one sender's
    frame, decoded in one pass. proj_* are the projection slots (gnssRecord.hpp), carried for the
    published row only; the fold reads the first three, and a one-instance fold also the replica
    energy e (_solo_smooth).

    S_i = H^2 + T^2 with H the head amplitude and T = A - H, as exported (no phi0 rotation; see
    the module note), or A with full_cycle. wipe_signs appends the head and the tail before the
    division by e, for _wipe. A record with no prompt energy (P_energy <= 0) or with
    a non-finite fold input is left out; non-finite projection slots are published as zeros.
    """
    idx = f._index()
    row_bytes = f.row_total * 4
    rows = [(prn, p * row_bytes) for prn, p in idx.items() if prn in want]
    if not rows:
        return {}
    buf = f._buf
    unpack = _ROW.unpack_from
    out = {}
    for r in range(f.n_rec):
        if not f.has_record(r):
            continue
        base_r = _HDR_BYTES + r * f.n_prn * row_bytes
        for prn, off in rows:
            dop, p_re, p_im, e, h_re, h_im, trim, cost, k, src = unpack(
                buf, base_r + off
            )
            if e <= 0.0:
                continue
            # A non-finite input would make the arc's phase NaN, and one NaN arc fails the
            # publish of every satellite on the chain; this sender has no record here instead.
            # x - x is 0.0 only for a finite x.
            x = dop + p_re + p_im + e + h_re + h_im + trim
            if x - x != 0.0:
                continue
            # The projection slots only ride along to the published row.
            x = cost + k + src
            if x - x != 0.0:
                cost, k, src = 0.0, 0.0, 0.0
            A = complex(p_re / e, p_im / e)
            H = complex(h_re / e, h_im / e)
            if H == 0:
                H = A  # an unsegmented tracker: head == A, tail 0
            T = A - H
            v = (
                dop,
                trim,
                A if full_cycle else H * H + T * T,
                cost,
                int(k),
                int(src),
                e,
            )
            out.setdefault(prn, {})[r] = v + (H * e, T * e) if wipe_signs else v
    return out


class FleetAdr(object):
    """Per-chain state: {prn: SatAdr} plus the newest window already folded."""

    def __init__(
        self,
        hpr=2048,
        max_gap_rec=3,
        min_inst=2,
        log=None,
        hps=HPS,
        grid_s=None,
        full_cycle=False,
        wipe_signs=False,
    ):
        """hps: the hop rate (exact). grid_s: None keeps GRID_HOPS, CHORD's; else the grid is the
        whole number of records nearest grid_s seconds, recomputed when the frames' record
        length (which overrides hpr) changes. full_cycle: fold the plain prompt, only for a chain
        whose replica carries every sign change of the signal (module note). wipe_signs: fold a
        data signal's sign-wiped prompt, for one instance (min_inst 1) and not with full_cycle.
        """
        self.full_cycle = bool(full_cycle)
        self.wipe_signs = bool(wipe_signs)
        if self.wipe_signs and (self.full_cycle or int(min_inst) != 1):
            raise ValueError(
                "fadr wipe_signs is for one instance, and not with full_cycle"
            )
        self.log = log
        self.sats = {}
        self.last_win = None
        self.hpr = int(hpr)
        self.max_gap_rec = int(max_gap_rec)
        self.min_inst = int(min_inst)
        self.hps = Fraction(hps)
        self.grid_s = grid_s
        self.grid_hops = GRID_HOPS
        self._set_hpr(self.hpr)

    def _set_hpr(self, hpr):
        self.hpr = int(hpr)
        if self.grid_s is not None:
            self.grid_hops = self.hpr * max(1, round(self.grid_s * self.hps / self.hpr))

    def fold_windows(self, client, chain, prns, now, lag=1):
        """Fold every window newer than the last one folded. Returns the number of windows."""
        want = set(int(p) for p in prns)
        ws = client.windows(chain, lag=lag)
        # An F-engine re-base restarts the window counter and the client re-anchors its ring on
        # the new epoch, so the newest window held drops far below the last one folded and no
        # window would pass the filter below until the counter climbed back. Every arc ends
        # there and the fold starts over, as after a broker restart.
        if (
            self.last_win is not None
            and ws
            and ws[-1] < self.last_win - EPOCH_MARGIN_WIN
        ):
            if self.log is not None:
                self.log(
                    "FADR EPOCH RESET %s: newest window %d is far below the last folded %d "
                    "(an F-engine re-base) -- %d arc(s) ended, folding restarts"
                    % (chain, ws[-1], self.last_win, len(self.sats))
                )
            self.last_win = None
            self._clear_sats()
        wins = [w for w in ws if self.last_win is None or w > self.last_win]
        todo = [client.frame_set(chain, w) for w in wins]
        if (
            wins
        ):  # before the fold: an error in it loses these windows, never folds one twice
            self.last_win = wins[-1]
        self._fold(todo, want, now)
        self._log_breaks(chain)
        return len(wins)

    def _clear_sats(self):
        self.sats.clear()

    def _fold(self, todo, want, now):
        """Fold the windows `todo`, [{sender: frame}, ...], in order, and forget the satellites that
        stopped arriving."""
        for st in self.sats.values():
            st.proj = [0.0, 0, 0, 0]
        # windows the ring already dropped leave a hop gap: the arcs break honestly on it
        for frames in todo:
            by_hop = {}  # hop -> prn -> inst -> the records_of_frame tuple
            for inst, f in frames.items():
                if f.hops_per_record != self.hpr:
                    self._set_hpr(f.hops_per_record)
                hops = {}  # record slot -> hop, for the slots this frame filled
                for r in range(f.n_rec):
                    if f.has_record(r):
                        hops[r] = f.hop(r)
                        by_hop.setdefault(hops[r], {})
                for prn, recs in records_of_frame(
                    f, want, self.full_cycle, self.wipe_signs
                ).items():
                    for r, v in recs.items():
                        by_hop[hops[r]].setdefault(prn, {})[inst] = v
            for hop in sorted(by_hop):
                # Telemetry for this hop arrived without a record of the satellite carrying
                # prompt energy: its rows had none, or GnssTelemPack shipped no row for it (a
                # PRN not despread at the window's first record). The break line counts these
                # apart from the gap, which also covers records that never arrived.
                for prn, st in self.sats.items():
                    if prn in want and prn not in by_hop[hop] and st.hop is not None:
                        st.noenergy += 1
                for prn, per_inst in by_hop[hop].items():
                    st = self.sats.get(prn)
                    if st is None:
                        st = self.sats[prn] = SatAdr()
                    proj = st.proj
                    for v in per_inst.values():
                        if v[3] >= 0.0:
                            proj[0] += v[3]
                            proj[1] += 1
                        if v[4] > proj[2]:
                            proj[2] = v[4]
                        proj[3] |= v[5]
                    fold_record(
                        st,
                        hop,
                        per_inst,
                        self.hpr,
                        hps=self.hps,
                        max_gap_rec=self.max_gap_rec,
                        min_inst=self.min_inst,
                        grid_hops=self.grid_hops,
                        full_cycle=self.full_cycle,
                        wipe_signs=self.wipe_signs,
                    )
                    st.t = now
        # satellites that stopped arriving: forget them after 30 s so a return is a new arc
        for prn in [p for p, s in self.sats.items() if now - s.t > 30.0]:
            del self.sats[prn]

    def _log_breaks(self, chain):
        # One FADR BREAK line per cycle naming every arc that broke and why: a fleet-wide break
        # reads as one line with every PRN and the same gap, which is the signature to look
        # for. A seeded satellite nobody tracks folds noise in short arcs, so only an arc that
        # lived BREAK_LOG_MIN_REC records gets a line.
        broke = [
            (p, s.last_break)
            for p, s in self.sats.items()
            if s.last_break is not None
            and s.last_break.get("logged") is None
            and s.last_break.get("n_rec", BREAK_LOG_MIN_REC) >= BREAK_LOG_MIN_REC
        ]
        if broke and self.log is not None:
            parts = []
            for p, b in sorted(broke):
                b["logged"] = True
                parts.append(
                    "%d:%sgap%.0f/dark%d/silent%d/noenergy%d/usable%d/vouch%d/lag%s"
                    % (
                        p,
                        "flip/" if b.get("flip") else "",
                        b["gap_rec"],
                        b["dark_rec"],
                        b.get("silent_rec", 0),
                        b.get("noenergy_rec", 0),
                        b["n_usable"],
                        b["n_vouch"],
                        ",".join("%.0f" % x for x in b["inst_lag_rec"]),
                    )
                )
            self.log(
                "FADR BREAK %s: %d arc(s) ended -- prn:[flip(a sign change)/]gap(records)/dark(records with too few "
                "usable instances)/silent(of those, the prompts had lost the signal)/noenergy("
                "records that arrived with no prompt energy)/usable/vouchers/"
                "instance-lag(records) %s" % (chain, len(broke), " ".join(parts))
            )

    def publish(self, carrier_hz, now):
        """{prn: fields} for the publisher: the Doppler-only ADR (what the fold accumulates),
        the full ADR with the exact nominal f_c*(hop - hop0)/hps added back, and the hops.
        """
        out = {}
        fc = Fraction(carrier_hz).limit_denominator(1)
        for prn, s in self.sats.items():
            if s.hop is None or s.n < 2:
                continue
            nominal = Fraction(s.hop - s.hop0) / self.hps * fc
            out[prn] = {
                "dop_cycles": s.adr,
                "hop": s.hop,
                "hop0": s.hop0,
                "arc": s.arc,
                "n_rec": s.n,
                "n_inst": s.n_inst,
                "n_silent": s.n_silent,
                # the bright-satellite projection over this cycle's records: b the mean cost
                # on this satellite where a basis was in force (-1 none), k the largest rank,
                # src the OR of the sources (1 own row, 2 sibling chain, 4 probe stack)
                "proj_b": s.proj[0] / s.proj[1] if s.proj[1] else -1.0,
                "proj_k": s.proj[2],
                "proj_src": s.proj[3],
                "trim_cycles": s.trim,
                "res_cycles": s.res,
                # the full received phase, the exact nominal added back to the
                # Doppler-only accumulator (a double holds ~3e13 cycles to 4e-3)
                "cycles": float(Fraction(s.adr) + nominal),
                "age_s": round(now - s.t, 2),
                # the period dop_cycles and cycles are ambiguous by, per arc
                "abs_mod": 1.0 if self.full_cycle else 0.5,
            }
            # Only this arc's snapshots: a break resets the accumulator, so an older arc's
            # phase is not continuous with the current one and must never pair against it.
            g = [t for t in s.grid if t[2] == s.arc]
            if g:
                gh, ga, _garc, gn = g[-1]
                out[prn].update(
                    {
                        "g_hop": gh,
                        "g_dop_cycles": ga,
                        "g_n_rec": gn,
                        "g_cycles": float(
                            Fraction(ga) + Fraction(gh - s.hop0) / self.hps * fc
                        ),
                    }
                )
                # g_hist: [hop, dop_cycles, cycles, n_rec] for each retained grid hop of this
                # arc, newest last; the g_* scalars above are its last entry.
                out[prn]["g_hist"] = [
                    [h, a, float(Fraction(a) + Fraction(h - s.hop0) / self.hps * fc), n]
                    for h, a, _arc, n in g
                ]
        return out


def _struct(name, fields):
    """A ctypes structure from "type name[ name...]" lines; a trailing *N is an array."""
    kinds = {
        "i": ctypes.c_int32,
        "q": ctypes.c_int64,
        "Q": ctypes.c_uint64,
        "d": ctypes.c_double,
    }
    out = []
    for line in fields.strip().splitlines():
        kind, *names = line.split()
        for n in names:
            n, _, m = n.partition("*")
            out.append((n, kinds[kind] * int(m) if m else kinds[kind]))
    return type(name, (ctypes.Structure,), {"_fields_": out})


# The structures of native/fadr_solo.cpp, field by field.
_Conf = _struct(
    "SoloConf",
    """
    i slots*10 hdr_bytes full_cycle wipe_signs max_gap_rec
    i win_rec pool_blk run_blk lvl_ema_rec lvl_warm_rec grid_keep
    d hps dark_db r_min r_lock lvl_decay_db_h
    """,
)
_Frame = _struct(
    "SoloFrame",
    """
    q wstart0
    Q present
    q len hpr grid_hops
    i n_rec n_prn row_total fft_len
    """,
)
_Sat = _struct(
    "SoloSat",
    """
    q hop hop0 arc n
    d adr trim res t proj_sum
    q proj_n proj_k proj_src
    i prn n_inst n_silent silent n_grid has_break
    q grid_hop*4 grid_arc*4 grid_n*4
    d grid_adr*4
    q brk_hop brk_n_rec brk_dark brk_silent brk_noenergy brk_usable brk_vouch
    d brk_gap brk_lag
    i brk_flip pad
    """,
)
assert GRID_KEEP <= _Sat.grid_hop.size // ctypes.sizeof(ctypes.c_int64)


class NativeFleetAdr(FleetAdr):
    """FleetAdr for one instance (min_inst 1) with the fold in C++ (native/fadr_solo.cpp): the same
    windows, bits, rows and log lines. self.sats holds what publish() and the log read of each
    satellite. Windows from more than one sender are refused; a new sender starts every arc again.
    """

    _lib = None

    @classmethod
    def lib(cls):
        """The library, or None without one that fits this source and these structures."""
        if NativeFleetAdr._lib is None:
            lib = native.load()
            if lib is None:
                return None
            sizes = (ctypes.c_int32 * 3)()
            lib.solo_sizes(sizes)
            if list(sizes) != [ctypes.sizeof(t) for t in (_Conf, _Frame, _Sat)]:
                return None
            ptr, i32 = ctypes.c_void_p, ctypes.c_int32
            lib.solo_new.restype = ptr
            lib.solo_new.argtypes = [ctypes.POINTER(_Conf)]
            lib.solo_free.restype = None
            lib.solo_free.argtypes = [ptr]
            lib.solo_fold.argtypes = [
                ptr,
                ctypes.c_double,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_char_p),
                ctypes.POINTER(_Frame),
                ctypes.c_int,
                ctypes.POINTER(i32),
                ctypes.c_int,
            ]
            lib.solo_state.restype = None
            lib.solo_state.argtypes = [ptr, ctypes.POINTER(_Sat)]
            lib.solo_probe.argtypes = [
                ptr,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_double),
            ]
            NativeFleetAdr._lib = lib
        return NativeFleetAdr._lib

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        lib = self.lib()
        if lib is None or self.min_inst != 1:
            raise ValueError("no native fold library, or min_inst is not 1")
        c = _Conf()
        c.slots[:] = _ROW_SLOTS
        c.hdr_bytes = _HDR_BYTES
        c.full_cycle, c.wipe_signs = self.full_cycle, self.wipe_signs
        c.max_gap_rec, c.win_rec, c.pool_blk = (
            self.max_gap_rec,
            SOLO_WIN_REC,
            SOLO_POOL_BLK,
        )
        c.run_blk, c.lvl_ema_rec, c.lvl_warm_rec = (
            SOLO_RUN_BLK,
            LVL_EMA_REC,
            LVL_WARM_REC,
        )
        c.grid_keep, c.hps, c.dark_db = GRID_KEEP, float(self.hps), DARK_DB
        c.r_min, c.r_lock, c.lvl_decay_db_h = SOLO_R_MIN, SOLO_R_LOCK, LVL_DECAY_DB_H
        self._h = ctypes.c_void_p(lib.solo_new(ctypes.byref(c)))
        self._clear = 0
        self._sender = None

    def __del__(self):
        if getattr(self, "_h", None):
            self._lib.solo_free(self._h)

    def _clear_sats(self):
        self.sats.clear()
        self._clear = 1

    def _fold(self, todo, want, now):
        todo = [w for w in todo if w]
        names = {i for w in todo for i in w}
        if len(names) > 1:
            raise ValueError("the one-instance fold got senders %s" % sorted(names))
        sender = min(names, default=self._sender)
        if self._sender not in (None, sender):
            if self.log is not None:
                self.log(
                    "FADR: sender %s after %s, every arc starts again"
                    % (sender, self._sender)
                )
            self._clear_sats()
        self._sender = sender
        frames = [f for w in todo for f in w.values()]
        n = len(frames)
        bufs = (ctypes.c_char_p * max(1, n))(*(f._buf for f in frames))
        recs = (_Frame * max(1, n))()
        for q, f in zip(recs, frames):
            if f.hops_per_record != self.hpr:
                self._set_hpr(f.hops_per_record)
            q.wstart0, q.present, q.len = f.wstart0, f.present, len(f._buf)
            q.hpr, q.grid_hops = self.hpr, self.grid_hops
            q.n_rec, q.n_prn, q.row_total = f.n_rec, f.n_prn, f.row_total
            q.fft_len = f.fft_len
        ids = (ctypes.c_int32 * max(1, len(want)))(*want)
        n = self._lib.solo_fold(
            self._h, now, self._clear, bufs, recs, n, ids, len(want)
        )
        self._clear = 0
        if n < 0:
            raise ValueError("a telemetry frame does not fit its header")
        out = (_Sat * max(1, n))()
        self._lib.solo_state(self._h, out)
        self.sats = {o.prn: self._sat(o) for o in out[:n]}

    def probe(self, prn):
        """What the fold keeps of one satellite and does not publish (Solo::probe), for the tests."""
        x = (ctypes.c_double * 20)()
        return tuple(x) if self._lib.solo_probe(self._h, prn, x) else None

    def _sat(self, o):
        s = self.sats.get(o.prn) or SatAdr()
        s.hop = o.hop if o.arc else None
        s.hop0, s.arc, s.n = o.hop0 if o.arc else None, o.arc, o.n
        s.adr, s.trim, s.res, s.t = o.adr, o.trim, o.res, o.t
        s.n_inst, s.n_silent, s.silent = o.n_inst, o.n_silent, bool(o.silent)
        s.proj = [o.proj_sum, o.proj_n, o.proj_k, o.proj_src]
        s.grid = list(zip(o.grid_hop, o.grid_adr, o.grid_arc, o.grid_n))[: o.n_grid]
        if o.has_break:
            s.last_break = {
                "hop": o.brk_hop,
                "n_rec": o.brk_n_rec,
                "gap_rec": o.brk_gap,
                "dark_rec": o.brk_dark,
                "silent_rec": o.brk_silent,
                "noenergy_rec": o.brk_noenergy,
                "n_usable": o.brk_usable,
                "n_vouch": o.brk_vouch,
                "inst_lag_rec": [o.brk_lag],
            }
            if o.brk_flip:
                s.last_break["flip"] = True
        return s


class ShadowFleetAdr(FleetAdr):
    """The Python fold, with the C++ one run beside it on the same frames; every difference between
    what the two would publish or log is counted (FADR NATIVE lines, once a minute). An error of the
    C++ one ends the comparison and never the fold."""

    def __init__(self, *a, log=None, **k):
        super().__init__(*a, log=log, **k)
        self.other = NativeFleetAdr(*a, **k)
        # since, passes, rows, rows that differ, the first of them
        self._cmp = [None, 0, 0, 0, ""]
        self._cpu = [0.0, 0.0]

    def _clear_sats(self):
        super()._clear_sats()
        if self.other:
            self.other._clear_sats()

    def _fold(self, todo, want, now):
        t0 = time.thread_time()
        super()._fold(todo, want, now)
        t1 = time.thread_time()
        self._cpu[0] += t1 - t0
        if self.other:
            try:
                self.other._fold(todo, want, now)
            except Exception as e:
                self.other = None
                if self.log is not None:
                    self.log("FADR NATIVE: the comparison ended: %r" % (e,))
            self._cpu[1] += time.thread_time() - t1

    def _log_breaks(self, chain):
        self._chain = chain
        super()._log_breaks(chain)

    def publish(self, carrier_hz, now):
        out = super().publish(carrier_hz, now)
        if not self.other:
            return out
        got = self.other.publish(carrier_hz, now)
        c = self._cmp
        c[0] = now if c[0] is None else c[0]
        c[1] += 1
        c[2] += len(out)
        if list(out) != list(got) and not c[4]:
            c[4] = "; order %s/%s" % (list(out), list(got))
        for p in sorted(set(self.sats) | set(self.other.sats)):
            a, b = dict(out.get(p) or {}), dict(got.get(p) or {})
            for d, sats in ((a, self.sats), (b, self.other.sats)):
                brk = dict(getattr(sats.get(p), "last_break", None) or {})
                brk.pop("logged", None)
                d["last_break"] = brk
            if repr(a) != repr(b):
                c[3] += 1
                if not c[4]:
                    c[4] = "; first: prn %d hop %s %s" % (
                        p,
                        a.get("hop"),
                        " ".join(
                            "%s %r/%r" % (k, a.get(k), b.get(k))
                            for k in dict(a, **b)
                            if repr(a.get(k)) != repr(b.get(k))
                        )[:300],
                    )
        if now - c[0] >= 60.0:
            if self.log is not None:
                self.log(
                    "FADR NATIVE %s: %d passes, %d rows, %d differ%s; cpu %.2f s Python, %.3f s C++"
                    % (self._chain, c[1], c[2], c[3], c[4], self._cpu[0], self._cpu[1])
                )
            self._cmp, self._cpu = [now, 0, 0, 0, ""], [0.0, 0.0]
        return out


_STATE = {}


def _fold_class(ctx, log):
    """The fold --fadr-native asks for: 0 the Python one, 2 the C++ one, 1 the Python one with the
    C++ one compared beside it. The Python one also where the C++ one cannot run."""
    mode = int(getattr(ctx.args, "fadr_native", 0))
    if not mode:
        return FleetAdr
    if int(ctx.args.dll_min_instances) != 1:
        why = "it is for --dll-min-instances 1"
    elif NativeFleetAdr.lib() is None:
        why = "no library %s; build it with python3 -m gnss_broker.native" % (
            native.path()
        )
    else:
        log(
            "FADR NATIVE %s: the carrier fold runs in %s"
            % (
                ctx.chain_id,
                ("C++" if mode == 2 else "Python, with the C++ one compared beside it"),
            )
        )
        return NativeFleetAdr if mode == 2 else ShadowFleetAdr
    log("FADR NATIVE %s: the carrier fold runs in Python: %s" % (ctx.chain_id, why))
    return FleetAdr


def stage_fleet_adr(ctx):
    """Fold this cycle's telemetry into the chain's fleet ADRs; {} when telemetry is absent."""
    if ctx.telem_client is None or not ctx.telem_chain:
        return {}
    fa = _STATE.get(ctx.chain_id)
    if fa is None:
        from gnss_broker.transport import _log

        # CHORD's F-engine geometry by default; another receiver's hop rate (--hops-per-sec)
        # with a 1 s grid, and its instance count (--dll-min-instances, 1 for a one-receiver
        # instrument).
        hps = Fraction(ctx.args.hops_per_sec).limit_denominator(1000)
        fa = _STATE[ctx.chain_id] = _fold_class(ctx, _log)(
            log=_log,
            hps=hps,
            grid_s=None if hps == HPS else 1.0,
            min_inst=min(2, int(ctx.args.dll_min_instances)),
            full_cycle=bool(ctx.args.fadr_full_cycle),
            wipe_signs=bool(ctx.args.fadr_wipe_signs),
        )
    now = ctx.drp.now_w or 0.0
    fa.fold_windows(
        ctx.telem_client,
        ctx.telem_chain,
        set(ctx.seeds) | set(ctx.dllp.fleet or {}),
        now,
    )
    return fa.publish(ctx.args.carrier_hz, now)
