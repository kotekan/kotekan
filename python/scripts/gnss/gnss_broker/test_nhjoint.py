"""--nh-joint: the joint overlay fit -- the verdict traps, not the plumbing.

Unlike test_nhdebounce this imports the real helpers from seeding.py (they are standalone
functions). The inline apply and referee glue in the seed loop is not covered here; on sky it
shows in the NH-JOINT lines and the nhjapp/nhjref log keys.

    python3 -m gnss_broker.test_nhjoint

@author Keith Vanderlinde
"""

import sys
import types

from gnss_broker import seeding
from gnss_broker.clockhealth import nh_dop_gate_hz
from gnss_broker.loopstate import CpTracking
from gnss_broker.receiver import Receiver
from gnss_broker.seeding import (
    _nh_joint_consensus,
    _nh_joint_pred_chips,
    _nh_joint_snap,
    _nh_joint_vote,
    _nh_model_offset,
)

_fails = []


def check(ok, what):
    print("  [%s] %s" % ("PASS" if ok else "FAIL", what))
    if not ok:
        _fails.append(what)


CODE_LEN = 10230.0
LC_SEG = 20
LLC = CODE_LEN * LC_SEG
CHIP_RATE = 10.23e6
T0 = 1788200000.0


def mk_ctx(delta_true_chips=0.0):
    a = types.SimpleNamespace(
        chip_rate_hz=CHIP_RATE,
        hops_per_sec=195312.5,
        almanac=True,
        nh_joint="apply",
        nh_joint_min_prns=3,
        nh_joint_min_snr=30.0,
        nh_joint_window_s=600.0,
        nh_joint_tol_chips=1500.0,
        period_check_snr=60.0,
    )
    ctx = types.SimpleNamespace(
        args=a,
        lc_seg=LC_SEG,
        lc_epoch=0.02,
        code_len=CODE_LEN,
        utc0_sample0=T0,
        cpt=CpTracking(),
        pred={},
        drp=types.SimpleNamespace(now_w=T0 + 100.0),
    )
    # 8 satellites with distinct delays and sat clocks
    for i, prn in enumerate((1, 3, 4, 6, 9, 23, 27, 32)):
        ctx.pred[prn] = (
            0.0,
            0.0,
            45.0,
            (0.067 + 0.0025 * i) * 3.0e8,
            (-3e-4 + 8e-5 * i),
        )
    ctx._delta = delta_true_chips
    return ctx


def true_ph(ctx, prn, ref_hop, err_chips=0.0):
    """A measured phase consistent with the common offset (plus per-sat noise)."""
    t_ref = ctx.utc0_sample0 + ref_hop / ctx.args.hops_per_sec
    return (_nh_joint_pred_chips(ctx, prn, t_ref) + ctx._delta + err_chips) % LLC


def dev(a, b):
    return ((a - b + LLC / 2) % LLC) - LLC / 2


def test_consensus_resolves():
    ctx = mk_ctx(delta_true_chips=74679.0)  # receiver clock +7.3 ms
    for j, prn in enumerate((1, 3, 4, 6, 9)):
        _nh_joint_vote(
            ctx,
            prn,
            true_ph(ctx, prn, 1000 + j, (-2, 1, 0, 2, -1)[j]),
            1000 + j,
            120.0,
            ctx.drp.now_w,
        )
    c = _nh_joint_consensus(ctx, ctx.drp.now_w)
    check(c is not None, "five agreeing sats resolve")
    check(
        c and abs(dev(c[0], 74679.0)) < 5.0,
        "resolved offset within 5 chips of truth (got %s)" % (c and dev(c[0], 74679.0)),
    )


def test_min_prns_falsifier():
    ctx = mk_ctx(delta_true_chips=50000.0)
    for prn in (1, 3):
        _nh_joint_vote(ctx, prn, true_ph(ctx, prn, 1000), 1000, 120.0, ctx.drp.now_w)
    check(
        _nh_joint_consensus(ctx, ctx.drp.now_w) is None,
        "two sats cannot resolve (min_prns)",
    )


def test_split_votes_do_not_resolve():
    ctx = mk_ctx(delta_true_chips=30000.0)
    for prn in (1, 3, 4):
        _nh_joint_vote(ctx, prn, true_ph(ctx, prn, 1000), 1000, 100.0, ctx.drp.now_w)
    for prn in (6, 9, 23):  # a second population half an epoch away
        _nh_joint_vote(
            ctx,
            prn,
            (true_ph(ctx, prn, 1000) + LLC / 2) % LLC,
            1000,
            100.0,
            ctx.drp.now_w,
        )
    check(
        _nh_joint_consensus(ctx, ctx.drp.now_w) is None,
        "a 50/50 split does not resolve (weight fraction)",
    )


def test_boundary_is_not_special():
    # receiver clock exactly on a segment boundary: an integer vote would split 50/50
    # between adjacent labels; the continuous consensus must still resolve one value.
    ctx = mk_ctx(delta_true_chips=0.5 * CODE_LEN)
    errs = (-30.0, 25.0, -20.0, 30.0, -25.0, 20.0)
    for j, prn in enumerate((1, 3, 4, 6, 9, 23)):
        _nh_joint_vote(
            ctx,
            prn,
            true_ph(ctx, prn, 1000 + j, errs[j]),
            1000 + j,
            100.0,
            ctx.drp.now_w,
        )
    c = _nh_joint_consensus(ctx, ctx.drp.now_w)
    check(c is not None, "boundary-straddling clock still resolves")
    check(
        c and abs(dev(c[0], 0.5 * CODE_LEN)) < 35.0, "...to the true continuous offset"
    )


def test_noisy_sat_is_carried():
    ctx = mk_ctx(delta_true_chips=74679.0)
    for j, prn in enumerate((1, 3, 4, 6, 9)):
        _nh_joint_vote(
            ctx, prn, true_ph(ctx, prn, 1000 + j), 1000 + j, 120.0, ctx.drp.now_w
        )
    # fine phase right, segment pure noise (7 periods off)
    prn, wrong = 27, 7
    ph_meas = (true_ph(ctx, prn, 2000) + wrong * CODE_LEN) % LLC
    _nh_joint_vote(
        ctx, prn, ph_meas, 2000, 40.0, ctx.drp.now_w
    )  # its vote is an outlier
    c = _nh_joint_consensus(ctx, ctx.drp.now_w)
    check(c is not None, "consensus survives one noise vote")
    snapped, k = _nh_joint_snap(ctx, prn, ph_meas, 2000, c[0])
    check(
        k == -wrong,
        "the noisy sat's segment is corrected by %+d (got %+d)" % (-wrong, k),
    )
    check(
        abs(dev(snapped, true_ph(ctx, prn, 2000))) < 1.0,
        "...keeping its measured fine phase",
    )


def test_consensus_kept_when_votes_expire():
    ctx = mk_ctx(delta_true_chips=12345.0)
    for j, prn in enumerate((1, 3, 4, 6)):
        _nh_joint_vote(ctx, prn, true_ph(ctx, prn, 1000), 1000, 100.0, ctx.drp.now_w)
    c1 = _nh_joint_consensus(ctx, ctx.drp.now_w)
    check(c1 is not None, "resolves")
    later = ctx.drp.now_w + 2 * ctx.args.nh_joint_window_s
    c2 = _nh_joint_consensus(ctx, later)
    check(
        c2 is not None and c2[0] == c1[0],
        "a resolved consensus is KEPT when the votes age out (run constant)",
    )
    check(not ctx.cpt.nh_votes, "...while the stale votes themselves are pruned")


def test_no_cycle_time_does_not_kill_the_chain():
    """#200 (10-18 02:39:24Z): the anchor latched late, a detection reached the joint fit
    before the dead-reckon pass first stamped drp.now_w, and `now - t` on None killed gps_l5,
    the clock source, so no clock ever bootstrapped."""
    ctx = mk_ctx(delta_true_chips=74679.0)
    for j, prn in enumerate((1, 3, 4, 6, 9)):
        _nh_joint_vote(
            ctx, prn, true_ph(ctx, prn, 1000 + j), 1000 + j, 120.0, ctx.drp.now_w
        )
    ok = True
    try:
        c = _nh_joint_consensus(ctx, None)
    except TypeError:
        ok, c = False, None
    check(ok, "a consensus with no cycle time (now_w None) does not raise")
    check(
        c is ctx.cpt.nh_common,
        "... and changes nothing: the standing consensus comes back",
    )
    ctx.cpt.nh_votes[11] = (None, 0.0, 100.0)  # a vote stamped before now_w existed
    try:
        _nh_joint_consensus(ctx, ctx.drp.now_w)
        ok = True
    except TypeError:
        ok = False
    check(
        ok and 11 not in ctx.cpt.nh_votes,
        "a vote stamped None is pruned, not subtracted",
    )


def test_model_mode_takes_the_clock_record():
    """--nh-joint model (SBAS L5's 2 ms Manchester pair, searched in 1 ms windows): the offset is
    the receiver clock from a sibling's clock-mod-epoch record, so a detection reporting the
    wrong half is snapped to prediction plus clock, and nothing resolves without the record."""
    lc_epoch, code_len = 0.002, 10230.0
    ctx = types.SimpleNamespace(
        args=types.SimpleNamespace(chip_rate_hz=CHIP_RATE, hops_per_sec=195312.5),
        lc_seg=2,
        lc_epoch=lc_epoch,
        code_len=code_len,
        utc0_sample0=T0,
        pred={133: (0.0, 0.0, 30.0, 0.1265 * 3.0e8, 2e-8)},
        chain_id="sbas_l5",
        t0=T0 + 100.0,
        rx=None,
    )
    check(_nh_model_offset(ctx) is None, "no receiver, no offset")
    ctx.rx = Receiver()
    check(_nh_model_offset(ctx) is None, "no clock-mod-epoch record, no offset")
    clk_s = 228.15e-6  # gps_l5's receiver clock mod 20 ms
    ctx.rx.contribute_clock_mod_epoch("gps_l5", clk_s, 0.02, 7, T0 + 90.0)
    off = _nh_model_offset(ctx)
    check(
        off is not None and abs(off[0] - clk_s * CHIP_RATE) < 1e-6,
        "the offset is the record's clock in chips mod 2 ms (got %s)" % (off and off[0]),
    )
    ref_hop = 2000
    t_ref = T0 + ref_hop / ctx.args.hops_per_sec
    truth = (_nh_joint_pred_chips(ctx, 133, t_ref) + off[0] + 0.3) % (2 * code_len)
    wrong = (truth + code_len) % (2 * code_len)  # the other half of the pair
    ph, k = _nh_joint_snap(ctx, 133, wrong, ref_hop, off[0])
    check(
        k != 0 and abs(((ph - truth + code_len) % (2 * code_len)) - code_len) < 1e-6,
        "the wrong half is moved one period onto the truth, fine phase kept",
    )
    ph, k = _nh_joint_snap(ctx, 133, truth, ref_hop, off[0])
    check(k == 0, "the right half stays")


# An on-sky bootstrap: the receiver clock mod 20 ms is 18.961 ms (seg 19), and every
# detection is an overlay sideband ~+1510 Hz off the model's Doppler and 10 periods (and 7
# chips) off, so an ungated fit resolves 8.960 ms (seg 9) from 3/3 satellites, weight 191.
TRUE_CLK = 193972.4
SIDEBAND = ((1, 89.4, 1507.0), (3, 18.8, 1505.0), (4, 82.7, 1518.0))


def _sideband_ph(ctx, prn, ref_hop):
    return (true_ph(ctx, prn, ref_hop) - 10 * CODE_LEN - 7.1) % LLC


def test_sideband_votes_resolve_seg9_ungated():
    ctx = mk_ctx(delta_true_chips=TRUE_CLK)
    for prn, snr, _dres in SIDEBAND:
        _nh_joint_vote(ctx, prn, _sideband_ph(ctx, prn, 1000), 1000, snr, ctx.drp.now_w)
    c = _nh_joint_consensus(ctx, ctx.drp.now_w)
    check(
        c is not None and int(round(c[0] / CODE_LEN)) % LC_SEG == 9,
        "ungated, the sideband votes resolve seg 9 (got %s)" % (c and c[0]),
    )
    check(
        c is not None and abs(dev(c[0], TRUE_CLK - 10 * CODE_LEN)) < 10.0,
        "...10 periods off the truth, as on sky (8.960 ms)",
    )


def test_sideband_votes_refused():
    ctx = mk_ctx(delta_true_chips=TRUE_CLK)
    t = ctx.drp.now_w
    for prn, snr, dres in SIDEBAND:
        got = _nh_joint_vote(
            ctx, prn, _sideband_ph(ctx, prn, 1000), 1000, snr, t, dop_resid_hz=dres
        )
        check(got is None, "PRN %d %+.0f Hz off the model: no vote" % (prn, dres))
    check(not ctx.cpt.nh_votes and len(ctx.cpt.nh_refused) == 3, "three refusals kept")
    check(_nh_joint_consensus(ctx, t) is None, "nothing resolves on refused votes")
    # the window comes right: the same satellites at their true Doppler
    for j, (prn, snr, _dres) in enumerate(SIDEBAND):
        _nh_joint_vote(
            ctx,
            prn,
            true_ph(ctx, prn, 2000 + j),
            2000 + j,
            snr * 25.0,
            t + 300.0,
            dop_resid_hz=(2.0, -1.0, 3.0)[j],
        )
    c = _nh_joint_consensus(ctx, t + 300.0)
    check(
        c is not None and int(round(c[0] / CODE_LEN)) % LC_SEG == 19,
        "the true detections resolve seg 19 (got %s)" % (c and c[0]),
    )
    check(c is not None and abs(dev(c[0], TRUE_CLK)) < 5.0, "...at 18.961 ms")
    # a sideband after the resolution moves nothing
    got = _nh_joint_vote(
        ctx, 6, _sideband_ph(ctx, 6, 2100), 2100, 80.0, t + 301.0, dop_resid_hz=1490.0
    )
    c2 = _nh_joint_consensus(ctx, t + 301.0)
    check(
        got is None and c2 is not None and c2[0] == c[0],
        "a later sideband moves nothing",
    )


def test_dop_gate_bounds():
    ctx = mk_ctx(delta_true_chips=TRUE_CLK)
    check(
        nh_dop_gate_hz(ctx) == 250.0, "default gate: a quarter of the code rate, 250 Hz"
    )
    t = ctx.drp.now_w
    check(
        _nh_joint_vote(
            ctx, 1, true_ph(ctx, 1, 1000), 1000, 100.0, t, dop_resid_hz=-240.0
        )
        is not None,
        "240 Hz off votes",
    )
    check(
        _nh_joint_vote(
            ctx, 3, true_ph(ctx, 3, 1000), 1000, 100.0, t, dop_resid_hz=260.0
        )
        is None,
        "260 Hz off does not",
    )
    ctx.args.nh_joint_max_dop_resid_hz = 0.0
    check(nh_dop_gate_hz(ctx) == 0.0, "0: no gate")
    check(
        _nh_joint_vote(
            ctx, 4, true_ph(ctx, 4, 1000), 1000, 100.0, t, dop_resid_hz=1500.0
        )
        is not None,
        "...so a sideband votes",
    )
    ctx.args.nh_joint_max_dop_resid_hz = 100.0
    check(nh_dop_gate_hz(ctx) == 100.0, "an explicit gate is taken as is")


def _consensus_logged(ctx, now):
    lines = []
    saved = seeding._log_rl, seeding._log
    seeding._log_rl = lambda key, msg, every_s=10.0: lines.append(msg)
    seeding._log = lines.append
    try:
        return _nh_joint_consensus(ctx, now), lines
    finally:
        seeding._log_rl, seeding._log = saved


def test_runner_up_margin():
    ctx = mk_ctx(delta_true_chips=TRUE_CLK)
    t = ctx.drp.now_w
    for prn in (1, 3, 4):
        _nh_joint_vote(ctx, prn, true_ph(ctx, prn, 1000), 1000, 120.0, t)
    for prn in (6, 9):  # the 10 ms alias
        _nh_joint_vote(ctx, prn, _sideband_ph(ctx, prn, 1000), 1000, 100.0, t)
    c, lines = _consensus_logged(ctx, t)
    check(c is None, "3:2 against the 10 ms alias: inside the margin, not resolved")
    check(
        any("runner-up -10 seg(s) weight 200, the 10-seg alias 200" in m for m in lines)
        and any("not resolved" in m for m in lines),
        "the log names the runner-up and why (%s)" % lines,
    )
    ctx.args.nh_joint_margin = 0.0
    c, _l = _consensus_logged(ctx, t)
    check(c is not None and abs(dev(c[0], TRUE_CLK)) < 5.0, "margin 0: it resolves")
    ctx = mk_ctx(delta_true_chips=TRUE_CLK)
    for prn in (1, 3, 4, 6):
        _nh_joint_vote(ctx, prn, true_ph(ctx, prn, 1000), 1000, 100.0, t)
    _nh_joint_vote(ctx, 9, _sideband_ph(ctx, 9, 1000), 1000, 100.0, t)
    c, lines = _consensus_logged(ctx, t)
    check(c is not None and abs(dev(c[0], TRUE_CLK)) < 5.0, "4:1 clears the margin")
    check(
        any("runner-up -10 seg(s) weight 100" in m for m in lines),
        "...and the runner-up is logged",
    )

def main():
    for fn in (
        test_consensus_resolves,
        test_min_prns_falsifier,
        test_split_votes_do_not_resolve,
        test_boundary_is_not_special,
        test_noisy_sat_is_carried,
        test_consensus_kept_when_votes_expire,
        test_no_cycle_time_does_not_kill_the_chain,
        test_model_mode_takes_the_clock_record,
        test_sideband_votes_resolve_seg9_ungated,
        test_sideband_votes_refused,
        test_dop_gate_bounds,
        test_runner_up_margin,
    ):
        print(fn.__name__)
        fn()
    print("\n%s (%d failure(s))" % ("FAIL" if _fails else "ALL PASS", len(_fails)))
    return 1 if _fails else 0


if __name__ == "__main__":
    sys.exit(main())
