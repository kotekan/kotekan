"""The dead-reckon stage (stage_dead_reckon): the receiver clock and the seeds it drives.

The receiver code clock is what lets a chain seed a satellite it has never detected. Each
cycle dr_joint_shadow feeds this chain's per-satellite code offsets to the receiver-wide joint
state, the clock pipeline runs in this order, and dr_seed seeds from the result:

  SOLVE   dr_clock_solve: the circular median of the per-satellite code offsets, refused
          when they scatter.
  JUDGE   dr_clock_quality: whether that solve may move the clock (time base advancing, no
          boresight transit, the step bound); then snap or EMA it in, update the drift within
          its bound, and contribute the clock to the shared Receiver.
  ADOPT   dr_clock_adopt_rx: a chain with no offsets of its own takes a co-hosted chain's
          clock, from the same band first, else across bands.

The median is a cross-check, not the level. Pool membership steps it by 1-2 chips as
satellites come and go, and in the value alone that looks the same as receiver motion. So on
a chain with `joint-consume: clk` the seeds fly the joint state's clock
(state_filter.JointReceiverState under its prior gauge, which membership does not step),
applied by dr_joint_clk as a wrapped delta so the median still selects which period of a
longer code the clock is in. The median is the fallback when the joint clock is refused and
is printed as `legacy` on the JOINT-CLK line; a chain that does not consume the joint clock
flies the median.

A prime (--dr-clock-chips) is a placeholder, not a measurement: the first accepted solve
replaces it outright and no adoption bound defends it.

Adoption is bounded by the step the donor's clock would make (--dr-clock-adopt-max-chips),
not by the donor's age alone; see dr_clock_adopt_rx.

@author Keith Vanderlinde
"""

import calendar
import json
import math
import threading
import os
import statistics
import time
from datetime import datetime, timezone
from fractions import Fraction

from gnss_broker.transport import _now, _log, _log_rl, axis_now
from gnss_broker.clockhealth import dr_solve_healthy
from gnss_broker.seed import Seed
from gnss_broker.signals import TLE_SYS
from gnss_broker.fits import (
    held_phase,
    dr_cp0,
    cp_rate_from_code_bias,
    seed_phase_at_ref,
    split_erratic_offsets,
    append_windowed,
)
from gnss_broker.receiver import JOINT_REF_RATE_HZ, JOINT_STATE, TRK_STATE, joint_which
from gnss_broker import filewatch
from gnss_broker import sky as _sky
from gnss_broker import signals as _signals
from gnss_broker import trkresid as _trkresid
from gnss_broker.signals import prn_carrier_hz
from gnss_broker.sky import nearest_boresight, transit_sky
from gnss_broker.gdvmap import GdvMap
from gnss_broker.trkresid import wrap



def _publish_dr_clock(ctx, *a, **kw):
    """Contribute this chain's clock to the shared Receiver, unless --dr-clock-publish is off: a
    chain whose solve carries a model bias of its own (the SBAS GEOs sit ~16 chips off their
    BRDC model in common) must not become another band's bootstrap donor."""
    if getattr(ctx.args, "dr_clock_publish", True):
        ctx.rx.contribute_dr_clock(*a, **kw)

def t_mod_code(t_s, lc_seg, code_len, chip_rate_hz):
    """t_s reduced modulo the code period lc_seg * code_len / chip_rate_hz, exactly.

    The period is rational, not a double: 0.1 as a double is 0.1 + 5.6e-18, and `t % 0.1` on a
    GPST of 1.48e9 s returns the exact remainder of that wrong period, 82 ns short, where the
    20-ms chains' `% 0.02` is 31 ns short. The 51-ns difference put every 100-ms chain (E5a,
    E5b, E6, B2a) half a 10.23-Mcps chip from the 20-ms ones for six weeks (buglist #191). The
    chip rates are whole hertz, so the exact period is a Fraction and the remainder of the
    double t_s is exact; the result's own double rounding is 1e-17 of a period."""
    from fractions import Fraction

    period = Fraction(int(lc_seg) * int(code_len), int(round(chip_rate_hz)))
    return float(Fraction(t_s) % period)


def _transit_pd(ctx):
    """The geometry-only sky (sky.transit_sky) the transit freeze reads: the last one the
    dead-reckon predict built, else the cycle context's, else the strict sky ctx.drp.pd."""
    return (
        getattr(ctx.drp, "transit_pd", None)
        or getattr(ctx, "transit_pd", None)
        or getattr(ctx.drp, "pd", None)
    )


def dr_clock_solve(ctx):
    """SOLVE: the circular median of this cycle's per-satellite offsets (ctx.drp.offs), left in
    ctx.drp.raw_clk for dr_clock_quality. Needs dr_min_sats offsets. raw_clk is None when the
    solve is refused (a forced re-bootstrap aside) or the clock is frozen for a transit.

    Pool membership steps the median by 1-2 chips, so it is the level only on a chain that
    does not consume the joint clock; elsewhere it is the cross-check and the fallback, and
    it keeps the long-code period (dr_joint_clk).

    Inside a boresight transit (dr_clock_transit) no median is taken and the MAD re-bootstrap
    timer is stopped: a re-roll inside a transit would draw from the transit's noise."""
    _tr = dr_clock_transit(ctx)
    if _tr is None and ctx.dr_state.get("clk_transit") is not None:
        _log(
            "dead-reckon: boresight transit CLEAR (nearest %s%d at %.1f deg) after %.0f s -- "
            "the clock solve RESUMES from the held %.2f chips"
            % (
                ctx.dr_state["clk_transit"][1][0],
                ctx.dr_state["clk_transit"][1][1],
                (nearest_boresight(_transit_pd(ctx)) or (float("nan"),))[0],
                ctx.drp.now_w - ctx.dr_state.get("clk_transit_since", ctx.drp.now_w),
                ctx.dr_state["clk"]
                if ctx.dr_state.get("clk") is not None
                else float("nan"),
            )
        )
    elif _tr is not None and ctx.dr_state.get("clk_transit") is None:
        ctx.dr_state["clk_transit_since"] = ctx.drp.now_w
        _log(
            "dead-reckon: receiver clock FROZEN for a boresight transit (%s%d at %.1f deg < "
            "dr_clock_transit_freeze_deg %.1f) -- holding %.2f chips at zero rate and "
            "contributing it every cycle; no solve is applied, no drift is differenced and "
            "the MAD re-bootstrap clock is stopped until it clears"
            % (
                _tr[1][0],
                _tr[1][1],
                _tr[0],
                ctx.args.dr_clock_transit_freeze_deg,
                ctx.dr_state["clk"],
            )
        )
    ctx.dr_state["clk_transit"] = _tr
    if _tr is not None:
        ctx.dr_state["mad_refused_since"] = None
        ctx.drp.raw_clk = None
        return
    if len(ctx.drp.offs) >= ctx.args.dr_min_sats:
        ref = ctx.drp.offs[0][1]
        cen = sorted(
            ((d - ref + ctx.code_len / 2) % ctx.code_len) - ctx.code_len / 2
            for _, d in ctx.drp.offs
        )
        ctx.drp.raw_clk = (cen[len(cen) // 2] + ref) % ctx.code_len
        # The median is a measurement only if its inputs cluster. Real per-satellite offsets
        # sit within ~+-10 chips (the joint state measures the biases at +-5); offsets of
        # noise detections scatter uniformly over the code (MAD ~2557 chips on a 10230-chip
        # code), and their median is an arbitrary number that would be shipped as every
        # seed's clock. Any bound from 50 to 500 chips separates the two, so
        # dr_max_solve_mad_chips (100) is not a tuning knob.
        _mad = sorted(abs(c - cen[len(cen) // 2]) for c in cen)[len(cen) // 2]
        if _mad > ctx.args.dr_max_solve_mad_chips and _dr_clock_guarded(ctx):
            # A confirmed clock is not re-rolled. The offsets do not depend on this clock
            # (d_i = cp_loc - cp_predicted, and the search's hints never use it), so a
            # scattered sky under a confirmed clock is the sky's fault (a transit the pooled
            # veto misses, an outage) and a re-roll would draw from that noise.
            # dr_clock_quality holds the clock; a wrong one is corrected by a re-pin, which
            # needs solves that agree with each other.
            _log_rl(
                "clkmad",
                "clock solve REFUSED: %d sats scatter MAD %.0f chips (bound %.0f) -- "
                "this is a median over NOISE, not a measurement; holding the CONFIRMED "
                "clk %.2f at zero rate (no re-bootstrap: a confirmed clock re-pins on "
                "agreeing solves instead)"
                % (
                    len(ctx.drp.offs),
                    _mad,
                    ctx.args.dr_max_solve_mad_chips,
                    ctx.dr_state["clk"],
                ),
                every_s=30.0,
            )
            ctx.dr_state["mad_refused_since"] = None
            ctx.drp.raw_clk = None
        elif _mad > ctx.args.dr_max_solve_mad_chips:
            # An unconfirmed clock is not defended forever: only an accepted solve can move
            # it, so a refusal that persists would be a latch. After
            # dr_solve_refused_rebootstrap_s of continuous refusal it is re-rolled.
            _since = ctx.dr_state.get("mad_refused_since")
            if _since is None:
                _since = ctx.dr_state["mad_refused_since"] = ctx.drp.now_w
            _held_s = ctx.drp.now_w - _since
            if _held_s >= ctx.args.dr_solve_refused_rebootstrap_s:
                # Forced re-bootstrap: clear the clock and leave raw_clk standing, so
                # dr_clock_quality snaps to this refused median in the same cycle. A re-roll,
                # not a measurement. It draws from the satellites a tracker holds locked
                # when there are any: their offsets are measurements, while a detection the
                # search pulls out of noise lands anywhere on the code (qzss_l5 12-13: J201
                # locked, PRN 196's noise drew the clock 4534 chips off, and every handover
                # then slewed J201 off its code).
                _locked = [(p, d) for p, d in ctx.drp.offs if _dr_locked(ctx, p)]
                if _locked:
                    _ref = _locked[0][1]
                    _cl = sorted(
                        ((d - _ref + ctx.code_len / 2) % ctx.code_len) - ctx.code_len / 2
                        for _, d in _locked
                    )
                    ctx.drp.raw_clk = (_cl[len(_cl) // 2] + _ref) % ctx.code_len
                _log(
                    "clock solve REFUSED for %.0f s (MAD %.0f, bound %.0f) -- "
                    "FORCING A RE-BOOTSTRAP off %d %ssats. This is a RE-ROLL, not "
                    "a measurement: holding a clock the sky disagrees with is "
                    "self-sustaining, so a fresh draw is strictly better than a "
                    "latch. Was %s"
                    % (
                        _held_s,
                        _mad,
                        ctx.args.dr_max_solve_mad_chips,
                        len(_locked or ctx.drp.offs),
                        "locked " if _locked else "",
                        ("%.2f chips" % ctx.dr_state["clk"])
                        if ctx.dr_state.get("clk") is not None
                        else "UNSET",
                    )
                )
                ctx.dr_state["clk"] = None
                ctx.dr_state.pop("raw_prev", None)
                ctx.dr_state["off_hist"] = {}
                ctx.dr_state["mad_refused_since"] = None
            else:
                _log_rl(
                    "clkmad",
                    "clock solve REFUSED: %d sats scatter MAD %.0f chips "
                    "(bound %.0f) -- this is a median over NOISE, not a "
                    "measurement; holding clk %s (%.0f s, re-bootstrap at "
                    "%.0f s)"
                    % (
                        len(ctx.drp.offs),
                        _mad,
                        ctx.args.dr_max_solve_mad_chips,
                        ("%.2f" % ctx.dr_state["clk"])
                        if ctx.dr_state.get("clk") is not None
                        else "UNSET",
                        _held_s,
                        ctx.args.dr_solve_refused_rebootstrap_s,
                    ),
                    every_s=30.0,
                )
                ctx.drp.raw_clk = None
        else:
            ctx.dr_state["mad_refused_since"] = None


def dr_clock_quality(ctx):
    """JUDGE: decide whether this cycle's solve (ctx.drp.raw_clk) moves the receiver clock,
    apply it, and contribute the clock to the Receiver.

    Nothing moves while the time base is frozen, and a transit freeze holds the clock. The
    first solve (no clock yet, or a prime: a placeholder, never a measurement) snaps; a later
    one goes through _dr_clock_step_gate, which holds the clock, re-pins it, or lets the EMA
    take it at dr_clock_alpha. The drift is a 0.05 EMA of the rate between consecutive
    applied solves 0.5-30 s apart, bounded by dr_max_drift_chips_s."""
    # A frozen time base must freeze the clock state. When the newest telemetry hop stops
    # advancing, the orbit model keeps moving against frozen detections and the solve reads
    # that as clock drift; a wrong drift walks every seed off-peak, so no later solve would
    # re-measure it. While the hop has not advanced for dr_clock_freeze_s, no solve is
    # applied, no drift is differenced, and raw_prev is dropped so no pair straddles the gap.
    # fe_axis[0][1] is the wall time the hop last advanced, the same clock as now_w.
    _fe = ctx.fe_axis[0] if getattr(ctx, "fe_axis", None) else None
    _freeze_s = ctx.args.dr_clock_freeze_s
    if (
        _fe is not None
        and ctx.drp.now_w is not None
        and ctx.drp.now_w - _fe[1] > _freeze_s
    ):
        if ctx.dr_state.pop("raw_prev", None) is not None or not ctx.dr_state.get(
            "clk_frozen"
        ):
            _log(
                "dead-reckon: time base frozen %.0f s (hop %.0f) -- receiver clock solve "
                "and drift EMA HELD; raw_prev dropped so nothing is differenced across the "
                "gap (dr_clock_freeze_s %.1f)"
                % (ctx.drp.now_w - _fe[1], _fe[0], _freeze_s)
            )
        ctx.dr_state["clk_frozen"] = True
        return
    if ctx.dr_state.pop("clk_frozen", False):
        _log(
            "dead-reckon: time base advancing again -- clock solve RESUMES from the held "
            "state (drift %s)"
            % (
                "%+.4f chips/s" % ctx.dr_state["drift"]
                if ctx.dr_state.get("drift") is not None
                else "unmeasured"
            )
        )
    # A transit freeze (decided in dr_clock_solve) holds the clock every cycle, whatever the
    # detections say.
    if ctx.dr_state.get("clk_transit") is not None:
        dr_clock_hold(ctx)
        return
    if len(ctx.drp.offs) >= ctx.args.dr_min_sats and ctx.drp.raw_clk is not None:
        # An established clock moves only on a solve of enough satellites whose step is
        # inside the bound, or on a confirmed re-pin (_dr_clock_step_gate). The bootstrap
        # below (no clock yet, or a prime) is exempt: there is nothing to defend, and waiting
        # for more satellites could leave a cold chain unseeded.
        if (
            ctx.dr_state["clk"] is not None
            and not ctx.dr_state.get("clk_primed")
            and _dr_clock_step_gate(ctx) != "update"
        ):
            return
        # Inside the transit cone an UNCONFIRMED clock stays free (a re-pin of agreeing solves
        # must still be able to correct a bad bootstrap), but the transit's noise neither
        # differences a drift nor confirms the clock: a confirmed clock would freeze at the
        # transit's noise value, and a noise drift would walk it (10-26 15:06Z: a restart
        # inside the E34 transit bootstrapped 1.5 chips low, one in-bound noise solve
        # confirmed it, the freeze held it there for ~6 min with drift +0.171 chips/s).
        _free = (
            ctx.dr_state["clk"] is not None
            and not ctx.dr_state.get("clk_primed")
            and not ctx.dr_state.get("clk_confirmed")
        )
        _cone = _in_transit_cone(ctx) if _free else None
        _unread = _free and _cone is None and _boresight_unread(ctx)
        if _cone is not None or _unread:
            ctx.dr_state.pop("raw_prev", None)
        prev_raw = ctx.dr_state.get("raw_prev")
        if (
            getattr(ctx.args, "dr_drift_source", "solve") == "solve"
            and prev_raw is not None
            and 0.5 < ctx.drp.now_w - prev_raw[1] < 30.0
        ):
            d_est = (
                ((ctx.drp.raw_clk - prev_raw[0] + ctx.code_len / 2) % ctx.code_len)
                - ctx.code_len / 2
            ) / (ctx.drp.now_w - prev_raw[1])
            # d_est is a difference of two clock solves, so anything that displaces the solve
            # (a node or F-engine restart, detections straddling one) arrives as clock motion
            # that never happened, and the 0.05 EMA would carry it for minutes. The true drift
            # of this GPS-disciplined clock is ~4e-4 chips/s and the noisiest legitimate
            # estimate scatters +-0.07 chips/s, so dr_max_drift_chips_s (1.0) rejects nothing
            # real.
            if abs(d_est) > ctx.args.dr_max_drift_chips_s:
                _log_rl(
                    "driftrej",
                    "clock drift estimate %+.1f chips/s REJECTED (bound "
                    "%.2f): the solve jumped, the clock did not -- holding "
                    "drift %+.4f"
                    % (
                        d_est,
                        ctx.args.dr_max_drift_chips_s,
                        ctx.dr_state.get("drift") or 0.0,
                    ),
                    every_s=30.0,
                )
            else:
                ctx.dr_state["drift"] = (
                    d_est
                    if ctx.dr_state.get("drift") is None
                    else ctx.dr_state["drift"] + 0.05 * (d_est - ctx.dr_state["drift"])
                )
                ctx.dr_state["drift_t"] = ctx.drp.now_w
        if _cone is None and not _unread:
            ctx.dr_state["raw_prev"] = (ctx.drp.raw_clk, ctx.drp.now_w)
        # Snap on the first solve, prime or not: a median over >= dr_min_sats satellites
        # measures what the prime guessed, and EMA-ing in from a guess only adds a walk-in.
        if ctx.dr_state["clk"] is None or ctx.dr_state.pop("clk_primed", False):
            was = ctx.dr_state["clk"]
            ctx.dr_state["clk"] = ctx.drp.raw_clk
            # Nothing has agreed with a snap yet: it is unconfirmed (no transit freeze holds
            # it), and the new clk_epoch tells adopting chains it is a deliberate new clock.
            ctx.dr_state["clk_confirmed"] = False
            ctx.dr_state.pop("repin", None)
            ctx.dr_state["clk_epoch"] = ctx.dr_state.get("clk_epoch", 0) + 1
            _log(
                "dead-reckon: receiver clock BOOTSTRAP %.2f chips = %.3f us "
                "(mod %.0f ms; %d sats%s)"
                % (
                    ctx.drp.raw_clk,
                    ctx.drp.raw_clk / ctx.args.chip_rate_hz * 1e6,
                    ctx.drp.t_code * 1e3,
                    len(ctx.drp.offs),
                    ""
                    if was is None
                    else "; REPLACES the %.2f-chip prime -- a prime is a seed, not a "
                    "measurement" % was,
                )
            )
        else:
            clk = (
                ctx.dr_state["clk"]
                + ctx.drp.drift * (ctx.drp.now_w - ctx.dr_state["clk_t"])
            ) % ctx.code_len
            step = (
                (ctx.drp.raw_clk - clk + ctx.code_len / 2) % ctx.code_len
            ) - ctx.code_len / 2
            ctx.dr_state["clk"] = (clk + ctx.args.dr_clock_alpha * step) % ctx.code_len
            if _unread:
                _log_rl(
                    "clk-bore-unread",
                    "dead-reckon: clock update %.2f chips does NOT confirm it: no boresight "
                    "read yet (--boresight telescope), so a transit cannot be ruled out. "
                    "Confirmation waits for the pointing (at most %.0f s), or a re-pin"
                    % (ctx.dr_state["clk"], ctx.args.dr_boresight_wait_s),
                    every_s=60.0,
                )
            elif _cone is None:
                ctx.dr_state["clk_confirmed"] = True
            else:
                _log_rl(
                    "clk-cone-unconfirmed",
                    "dead-reckon: clock update %.2f chips inside a boresight transit (%s%d at "
                    "%.1f deg) does NOT confirm it: the transit's solves are noise-led, and a "
                    "confirmed clock would freeze at their value. Confirmation waits for a "
                    "solve after it clears, or a re-pin"
                    % (ctx.dr_state["clk"], _cone[1][0], _cone[1][1], _cone[0]),
                    every_s=60.0,
                )
        ctx.dr_state["clk_t"] = ctx.drp.now_w
        ctx.dr_state["clk_meas_t"] = ctx.drp.now_w
        # Contribute to the shared Receiver: clk and drift are the receiver's, the rest of
        # dr_state this chain's, and a co-hosted chain without offsets adopts from there.
        # Carried with its code length and chip rate, because chips are modular and a unit: a
        # value mod 10230 says nothing about a 1023000-chip code, and a consumer at another
        # chip rate must convert it as a time.
        _publish_dr_clock(
            ctx,
            ctx.chain_id,
            ctx.band_id,
            ctx.dr_state["clk"],
            ctx.dr_state.get("drift"),
            ctx.drp.now_w,
            ctx.code_len,
            chip_rate_hz=ctx.args.chip_rate_hz,
            healthy=dr_solve_healthy(ctx.dr_state, ctx.drp.now_w),
            epoch=ctx.dr_state.get("clk_epoch"),
        )
    elif _dr_clock_guarded(ctx):
        # No usable solve this cycle (MAD-refused, or too few offsets). A confirmed clock is
        # held and contributed, as through a transit; a refused solve breaks a re-pin
        # candidate's run, a thin cycle leaves it standing.
        if len(ctx.drp.offs) >= ctx.args.dr_min_sats:
            ctx.dr_state.pop("repin", None)
        dr_clock_hold(ctx)


def _dr_clock_guarded(ctx):
    """True when this chain's receiver clock is solved and confirmed: a bootstrap followed by
    an in-bound update of dr_update_min_sats satellites, or a re-pin. A confirmed clock is
    never re-rolled, and while the time base advances it is held (contributed at zero rate)
    on every cycle without a usable solve. A prime, a bootstrap nothing has agreed with yet,
    and a chain that never solves are not guarded."""
    return (
        ctx.dr_state.get("clk") is not None
        and not ctx.dr_state.get("clk_primed")
        and bool(ctx.dr_state.get("clk_confirmed"))
    )


def _boresight_unread(ctx):
    """True while --boresight telescope has installed no pointing, for at most
    dr_boresight_wait_s from the first call; then False, logged once."""
    if ctx.args.boresight != "telescope" or _sky.BORESIGHT_KNOWN:
        ctx.dr_state.pop("bore_wait_t0", None)
        ctx.dr_state.pop("bore_wait_over", None)
        return False
    _t0 = ctx.dr_state.setdefault("bore_wait_t0", ctx.drp.now_w)
    if ctx.drp.now_w - _t0 < ctx.args.dr_boresight_wait_s:
        return True
    if not ctx.dr_state.get("bore_wait_over"):
        ctx.dr_state["bore_wait_over"] = True
        _log(
            "dead-reckon: CLOCK CONFIRMS WITHOUT A BORESIGHT: no pointing read in %.0f s "
            "of solves; every transit guard stays off until one is"
            % ctx.args.dr_boresight_wait_s
        )
    return False


def dr_gdv(ctx, pd, pd2, pd0):
    """Fill each model row's gdv_m (gdvmap: the array's code delay toward the satellite, m,
    + = late) from --gdv-map, or 0.0 while the installed boresight is not the map's pointing.
    pd2 and pd0 (+-2 s) take pd's value: the satellite moves < 0.1 deg in 2 s, and one value
    keeps the term out of the range-rate difference. Logs each on/off change."""
    if not getattr(ctx.args, "gdv_map", ""):
        return
    m = ctx.dr_state.get("gdv")
    if m is None:
        try:
            m = GdvMap.load(ctx.args.gdv_map, ctx.args.gdv_band)
        except (OSError, ValueError, KeyError) as e:
            m = False
            _log(
                "dead-reckon: GDV map %s NOT loaded (%s); no array delay term"
                % (ctx.args.gdv_map, e)
            )
        ctx.dr_state["gdv"] = m
    on = (
        bool(m)
        and _sky.BORESIGHT_KNOWN
        and m.applies(_sky.BORESIGHT_AZ_DEG, _sky.BORESIGHT_EL_DEG)
    )
    if m and on != ctx.dr_state.get("gdv_on"):
        ctx.dr_state["gdv_on"] = on
        _log(
            "dead-reckon: GDV map %s band %s %s (map boresight az %.1f el %.1f; installed %s)"
            % (
                m.pointing,
                m.band,
                "ON" if on else "OFF",
                m.bore_az,
                m.bore_el,
                "az %.1f el %.1f" % (_sky.BORESIGHT_AZ_DEG, _sky.BORESIGHT_EL_DEG)
                if _sky.BORESIGHT_KNOWN
                else "none",
            )
        )
    for k, v in pd.items():
        g = m.delay_m(v["az"], v["el"]) if on else 0.0
        v["gdv_m"] = g
        for rows in (pd2, pd0):
            if k in rows:
                rows[k]["gdv_m"] = g


def _in_transit_cone(ctx):
    """(separation_deg, (sys, prn)) while any satellite is inside dr_clock_transit_freeze_deg of
    boresight, whatever this chain's clock state; else None."""
    _deg = ctx.args.dr_clock_transit_freeze_deg
    if not _deg or _deg <= 0.0:
        return None
    _near = nearest_boresight(_transit_pd(ctx))
    return _near if (_near is not None and _near[0] < _deg) else None


def dr_clock_transit(ctx):
    """(separation_deg, (sys, prn)) while this chain's confirmed receiver clock must freeze for
    a boresight transit (separation below dr_clock_transit_freeze_deg), else None.

    A satellite near boresight rails the quantiser every chain shares; the search then reports
    other satellites at noise code phases with SNR just over its bar, and two of them agreeing
    inside the MAD bound make a median hundreds of chips off. The receiver clock is
    GPS-disciplined and drifts ~4e-4 chips/s, a fraction of a chip over a transit, so inside
    a transit the best estimate is the one held at its entry, and no solve is consulted.

    Pooled over every constellation in the transit sky (sky.nearest_boresight), because the
    bright satellite need not be one this chain tracks. Only a confirmed clock freezes
    (_dr_clock_guarded): a prime or an unconfirmed bootstrap may be the transit's own noise and
    must stay free to re-pin, and a chain that never solves never confirms, so it keeps
    adopting."""
    _deg = ctx.args.dr_clock_transit_freeze_deg
    if (
        ctx.dr_state.get("clk") is None
        or ctx.dr_state.get("clk_primed")
        or not ctx.dr_state.get("clk_confirmed")
    ):
        return None
    _near = nearest_boresight(_transit_pd(ctx))
    return _near if (_near is not None and _near[0] < _deg) else None


def dr_clock_hold(ctx):
    """Hold this chain's clock at zero rate for this cycle and contribute it, marked held.

    Zero rate, not propagation at `drift`: the held value is the best estimate of a constant,
    and the drift EMA's noise (~0.01 chips/s) would integrate into a walk over a long hold
    (18 chips in 30 minutes). clk_t moves to now, so dr_seed's clk + drift*(now - clk_t) is
    the held value exactly.

    drift_t follows the hold, so the drift does not expire (dr_drift_max_age_s) during it:
    nothing consumes it meanwhile, and the value measured before the hold is a better rate
    afterwards than the f_chip*(l-a) fallback, which is fed by the code-rate fits of the very
    transit that caused the hold.

    The contribution carries this cycle's stamp and held=True, so a consumer takes the value
    as valid at its own now rather than extrapolating it at its own rate (a cross-band
    consumer carries no drift and would use f_chip*(l-a)). raw_prev is dropped so no drift
    pair straddles a held cycle.

    Under --dr-drift-source bias the drift is the measured oscillator offset, not solve noise,
    and a free-running clock walks chips per second, so the hold propagates at it."""
    if getattr(ctx.args, "dr_drift_source", "solve") == "bias":
        ctx.dr_state["clk"] = (
            ctx.dr_state["clk"]
            + ctx.drp.drift * (ctx.drp.now_w - ctx.dr_state["clk_t"])
        ) % ctx.code_len
    ctx.dr_state["clk_t"] = ctx.drp.now_w
    if ctx.dr_state.get("drift") is not None:
        ctx.dr_state["drift_t"] = ctx.drp.now_w
    ctx.dr_state.pop("raw_prev", None)
    _publish_dr_clock(
        ctx,
        ctx.chain_id,
        ctx.band_id,
        ctx.dr_state["clk"],
        ctx.dr_state.get("drift"),
        ctx.drp.now_w,
        ctx.code_len,
        chip_rate_hz=ctx.args.chip_rate_hz,
        epoch=ctx.dr_state.get("clk_epoch"),
        held=True,
        # a hold suspends the solve on purpose, so it makes no health claim
        healthy=None,
    )


def _dr_clock_newest_hop(ctx):
    """The newest detection ref_hop among this cycle's solve inputs, or None when unknown. The
    search's table latches: a stalled search hands the broker the same detections cycle after
    cycle, and their median is then the same measurement repeated, not agreement."""
    _best = getattr(ctx, "best", None) or {}
    _h = [_best[p][3] for p, _ in ctx.drp.offs if p in _best and len(_best[p]) > 3]
    return max(_h) if _h else None


def _dr_clock_step_gate(ctx):
    """Judge one MAD-accepted solve against an established clock.

    Returns "update" when the EMA may apply it; otherwise holds or re-pins the clock itself and
    returns "held" or "repinned".

      Few satellites (dr_update_min_sats): a median of 2-3 follows its members' biases (+-5
        chips) as much as the clock, and it is where two corrupted detections that agree
        become a clock, so such a solve never updates the clock; it is held.
      The step (dr_clock_step_max_chips) is the solve against the propagated clock, the
        quantity the EMA would take dr_clock_alpha of. Inside it the update is the plain EMA.
      A re-pin (dr_clock_repin_solves): a step beyond the bound is taken only when that many
        consecutive solves agree with each other within the bound, and then whole, as a snap.
        This is how a wrong clock is corrected, so it must stay reachable: a disagreeing solve
        restarts the count, a MAD-refused one breaks it on a confirmed clock, a thin cycle
        leaves it standing. A confirmed clock counts only solves of dr_update_min_sats; an
        unconfirmed one (a bootstrap or re-roll nothing has agreed with) counts any solve of
        dr_min_sats, so a thin but consistent sky can replace it. A solve whose newest
        detection is not newer than the last counted one's does not count
        (_dr_clock_newest_hop): agreement must come from independent measurements."""
    _nmin = ctx.args.dr_update_min_sats
    _smax = ctx.args.dr_clock_step_max_chips
    _n = len(ctx.drp.offs)
    _enough = _n >= _nmin
    L = ctx.code_len

    def _thin():
        _log_rl(
            "clkthin",
            "dead-reckon: receiver clock HELD at %.2f chips -- %d sat(s) in the solve "
            "(< dr_update_min_sats %d): a thin median follows its members' biases, not "
            "the clock" % (ctx.dr_state["clk"], _n, _nmin),
            every_s=60.0,
        )
        dr_clock_hold(ctx)
        return "held"

    _prop = (
        ctx.dr_state["clk"] + ctx.drp.drift * (ctx.drp.now_w - ctx.dr_state["clk_t"])
    ) % L
    _step = ((ctx.drp.raw_clk - _prop + L / 2) % L) - L / 2
    if abs(_step) <= _smax:
        if not _enough:
            return _thin()
        ctx.dr_state.pop("repin", None)
        return "update"
    if not _enough and ctx.dr_state.get("clk_confirmed"):
        return _thin()
    _k = ctx.args.dr_clock_repin_solves
    _cand = ctx.dr_state.get("repin")
    _hop = _dr_clock_newest_hop(ctx)
    # Solves agree after the candidate is carried to now at the drift.
    if (
        _cand is not None
        and abs(
            (
                (
                    ctx.drp.raw_clk
                    - _cand["v"]
                    - ctx.drp.drift * (ctx.drp.now_w - _cand["t"])
                    + L / 2
                )
                % L
            )
            - L / 2
        )
        <= _smax
    ):
        if _hop is None or _cand.get("hop") is None or _hop > _cand["hop"]:
            _cand["n"] += 1
            _cand["hop"] = _hop
    else:
        _cand = ctx.dr_state["repin"] = {
            "v": ctx.drp.raw_clk,
            "n": 1,
            "t": ctx.drp.now_w,
            "hop": _hop,
        }
    if _cand["n"] >= _k:
        _was = ctx.dr_state["clk"]
        _conf = bool(ctx.dr_state.get("clk_confirmed"))
        ctx.dr_state["clk"] = ctx.drp.raw_clk
        ctx.dr_state["clk_t"] = ctx.drp.now_w
        ctx.dr_state["clk_meas_t"] = ctx.drp.now_w
        ctx.dr_state["clk_confirmed"] = True
        ctx.dr_state.pop("raw_prev", None)
        ctx.dr_state.pop("repin", None)
        ctx.dr_state["clk_epoch"] = ctx.dr_state.get("clk_epoch", 0) + 1
        _log(
            "dead-reckon: receiver clock RE-PIN %.2f chips (%+.2f from the held %s%.2f): %d "
            "consecutive solves (this one %d sats) agree within %.1f chips over %.0f s -- a "
            "confirmed step, taken whole"
            % (
                ctx.drp.raw_clk,
                _step,
                "" if _conf else "UNCONFIRMED ",
                _was,
                _cand["n"],
                _n,
                _smax,
                ctx.drp.now_w - _cand["t"],
            )
        )
        _publish_dr_clock(
            ctx,
            ctx.chain_id,
            ctx.band_id,
            ctx.dr_state["clk"],
            ctx.dr_state.get("drift"),
            ctx.drp.now_w,
            L,
            chip_rate_hz=ctx.args.chip_rate_hz,
            epoch=ctx.dr_state.get("clk_epoch"),
            healthy=dr_solve_healthy(ctx.dr_state, ctx.drp.now_w),
        )
        return "repinned"
    _log_rl(
        "clkstep",
        "dead-reckon: clock solve step %+.1f chips REFUSED (%d sats, bound %.1f) -- holding "
        "%.2f chips; a step is taken only after %d consecutive agreeing solves (this one "
        "is %d)" % (_step, _n, _smax, ctx.dr_state["clk"], _k, _cand["n"]),
        every_s=30.0,
    )
    dr_clock_hold(ctx)
    return "held"


def _dr_clock_local_fresh(ctx):
    """Is this clock-consuming chain's local clock fresh? A fresh clock refuses a donor's
    undeclared step beyond the adoption bound; once it is 300 s stale the step is adopted
    anyway (a questionable clock beats a dead one).

    The age runs from the newer of two stamps:
      clk_src_t  the donor's stamp on the clock last taken from it (same-band adoption or
                 cross-band bootstrap); before the first, clk_meas_t, when this chain's own
                 solve last wrote the clock. A refusal holds the clock at zero rate (clk_t
                 moves to now) but touches neither, so refusing cannot keep a chain fresh
                 forever, whether or not it has adopted before.
      jclk_t     when JOINT-CLK last adopted the joint clock on top of it. A chain the joint
                 is vouching for (healthy by its own gates, and within their bound of this
                 very clock) is not stale and must not escape onto a stepped donor; when the
                 joint goes deaf, unhealthy or disagrees, adoptions stop and the escape
                 returns 300 s later.

    A step the donor declared (a new clock_epoch: a bootstrap, re-roll or re-pin of its own
    solve) is not refused at all: the callers adopt it at any size (_dr_clock_declared)."""
    _src = ctx.dr_state.get("clk_src_t", ctx.dr_state.get("clk_meas_t"))
    _ts = [_t for _t in (_src, ctx.dr_state.get("jclk_t")) if _t is not None]
    return bool(_ts) and ctx.t0 - max(_ts) < 300.0


def _dr_clock_declared(ctx):
    """True when the donor this chain last adopted from now carries a clock_epoch we have not
    adopted yet: it snapped its clock on purpose (bootstrap, re-roll, re-pin) since our last
    adoption. Epochs are per-chain counters, so a different donor's epoch says nothing about
    our clock: a donor change, or a first adoption, is bounded like any step. False when the
    donor publishes no epoch, so every step is bounded."""
    _sib = ctx.drp.rx_sib
    _e = _sib.extra.get("epoch") if _sib is not None else None
    return (
        _e is not None
        and _sib.src == ctx.dr_state.get("clk_src")
        and _e != ctx.dr_state.get("clk_src_epoch")
    )


def dr_clock_adopt_rx(ctx):
    """ADOPT: take a co-hosted chain's receiver clock when this chain has no offsets to solve
    its own: the same band first, else across bands as a bootstrap, both bounded by
    --dr-clock-adopt-max-chips and neither from a donor whose search solve is not established
    (extra["healthy"] False). Leaves ctx.drp.rx_sib as the donor it looked at (None if
    none). Runs after dr_clock_quality."""
    # Only a chain with no offsets this cycle adopts, so --dr-clock-adopt on a chain with
    # detections never overrides its own solve. The donor's clock comes from the shared
    # Receiver: its latest contribution, at most 120 s old.
    ctx.drp.rx_sib = (
        ctx.rx.dr_clock(ctx.band_id, exclude=ctx.chain_id, t_now=ctx.t0)
        if (ctx.args.dr_clock_adopt and not ctx.drp.offs)
        else None
    )
    # Cross-band bootstrap: with no same-band donor, take any band's clock. The adopted phase
    # carries the band delay difference tau_band, on purpose: it replaces an error of the
    # whole clock (~150 chips against a +-1 chip peak) with a tau_band-sized one inside the
    # DLL's pull-in, and the loop's steady-state residual then measures tau_band. It is
    # logged as BOOTSTRAP, never as a same-band ADOPTED, so the log tells a borrowed phase
    # from a measured one.
    #
    # The donor publishes chips at its own chip rate, and the clock is a time: the value is
    # converted through the two chip rates (Receiver.clock_chips_convert). A clock can be
    # reduced to a shorter period but never extended to a longer one, so a donor whose code
    # window is shorter in time than our code period is refused unless the epoch extension
    # below resolves which of our periods it is in.
    _rx_xband = False
    _rx_xext = None
    if ctx.drp.rx_sib is None and ctx.args.dr_clock_adopt and not ctx.drp.offs:
        _cand = ctx.rx.dr_clock_any_band(exclude=ctx.chain_id, t_now=ctx.t0)
        if _cand is not None and _cand.extra.get("healthy") is False:
            # a donor whose own search solve is not established may have solved on noise
            _log_rl(
                "clkxboot-unhealthy",
                "dead-reckon: cross-band donor '%s' WITHHELD -- its search solve is not "
                "established; the clock stays as it is" % _cand.src,
                every_s=60.0,
            )
            _cand = None
        if _cand is not None:
            _don_rate = _cand.extra["chip_rate_hz"]
            _don_window_s = (_cand.extra.get("code_length") or 0) / _don_rate
            _our_window_s = ctx.code_len / ctx.args.chip_rate_hz
            if _don_window_s >= _our_window_s:
                ctx.drp.rx_sib, _rx_xband = _cand, True
            else:
                # Epoch extension: the donor's clock is known only mod its shorter window,
                # and the clock-mod-epoch record (gps_l5's NH joint fit, clock mod 20 ms)
                # resolves which of our periods it is in while the donor supplies the
                # precision. Candidates are a full donor window apart, so the record need
                # only be right to half a window.
                _ext = ctx.rx.clock_mod_epoch(
                    min_epoch_s=_our_window_s, exclude=ctx.chain_id, t_now=ctx.t0
                )
                if _ext is not None:
                    ctx.drp.rx_sib, _rx_xband, _rx_xext = _cand, True, _ext
                else:
                    _log_rl(
                        "clkxmod-none",
                        "dead-reckon: cross-band donor '%s' REFUSED on "
                        "modulus (its %.4f s window < our %.4f s period) and "
                        "no clock-mod-epoch record covers us -- the clock "
                        "stays primed. The NH joint fit (--nh-joint) on a "
                        "sibling chain is what contributes that record."
                        % (_cand.src, _don_window_s, _our_window_s),
                        every_s=300.0,
                    )
    if ctx.drp.rx_sib is not None and _rx_xband:
        _don_rate = ctx.drp.rx_sib.extra["chip_rate_hz"]
        if _rx_xext is None:
            _v = ctx.rx.clock_chips_convert(
                ctx.drp.rx_sib.value, _don_rate, ctx.args.chip_rate_hz, ctx.code_len
            )
        else:
            _don_window_s = (
                ctx.drp.rx_sib.extra.get("code_length") or ctx.code_len
            ) / _don_rate
            _our_window_s = ctx.code_len / ctx.args.chip_rate_hz
            _t_sec, _resid_s = ctx.rx.clock_extend_mod(
                float(ctx.drp.rx_sib.value) / _don_rate,
                _don_window_s,
                float(_rx_xext.value),
                _rx_xext.extra["epoch_s"],
                _our_window_s,
            )
            if abs(_resid_s) > 0.25 * _don_window_s:
                # The two sources disagree by a large fraction of a donor window, so the
                # choice of period itself is in doubt: refuse, and log it.
                _log_rl(
                    "clkxmod-resid",
                    "dead-reckon: epoch extension REFUSED -- donor '%s' and "
                    "clock-mod '%s' disagree by %+.1f us (%.0f%% of the donor "
                    "window). One of them is wrong; the clock stays primed."
                    % (
                        ctx.drp.rx_sib.src,
                        _rx_xext.src,
                        _resid_s * 1e6,
                        100.0 * abs(_resid_s) / _don_window_s,
                    ),
                    every_s=300.0,
                )
                ctx.drp.rx_sib = None
                _rx_xband = False
                _v = None
            else:
                _v = (_t_sec * ctx.args.chip_rate_hz) % ctx.code_len
    if ctx.drp.rx_sib is not None and _rx_xband:
        # Bounded like a same-band adoption, as a time: --dr-clock-adopt-max-chips of the
        # donor's chips (5 = 489 ns at 10.23 Mcps), converted into ours through the two chip
        # rates, since a chip count means a different time on each chain. Same freshness rule
        # (_dr_clock_local_fresh), prime exemption and declared-step exemption; a refusal
        # holds the clock at zero rate rather than extrapolating it at this chain's (l-a) rate.
        _xb_rate = ctx.drp.rx_sib.extra.get("chip_rate_hz") or ctx.args.chip_rate_hz
        _xb_bound = float(getattr(ctx.args, "dr_clock_adopt_max_chips", 0.0) or 0.0)
        _xb_ours = _xb_bound * ctx.args.chip_rate_hz / _xb_rate
        _xb_step = None
        if ctx.dr_state.get("clk") is not None:
            _xb_step = (
                (_v - ctx.dr_state["clk"] + ctx.code_len / 2) % ctx.code_len
            ) - ctx.code_len / 2
        _xb_decl = _dr_clock_declared(ctx)
        # A step of more than half the donor's window moves this clock by a whole donor
        # period, which only the epoch extension can justify, so the clock-mod record behind
        # it must be recent (120 s) and from an established solve.
        _xb_whole_refuse = False
        if (
            _xb_step is not None
            and _rx_xext is not None
            and not ctx.dr_state.get("clk_primed")
            and abs(_xb_step) > 0.5 * _don_window_s * ctx.args.chip_rate_hz
        ):
            _xb_whole_refuse = (ctx.t0 - _rx_xext.t > 120.0) or (
                _rx_xext.extra.get("healthy") is False
            )
        if (
            _xb_bound > 0.0
            and _xb_step is not None
            and not ctx.dr_state.get("clk_primed")
            and not _xb_decl
            and _dr_clock_local_fresh(ctx)
            and abs(_xb_step) > _xb_ours
        ):
            _log_rl(
                "clkxboot-refuse",
                "dead-reckon: cross-band clock from '%s' is %+.3f chips (%+.0f ns) "
                "from the local clock -- bootstrap REFUSED (bound %.3f chips = "
                "%.0f ns: --dr-clock-adopt-max-chips %.1f of the donor's %.3f-Mcps "
                "chips); holding %.3f chips at zero rate, adopts again once the "
                "local clock is 300 s stale with no JOINT-CLK adoption"
                % (
                    ctx.drp.rx_sib.src,
                    _xb_step,
                    _xb_step / ctx.args.chip_rate_hz * 1e9,
                    _xb_ours,
                    _xb_bound / _xb_rate * 1e9,
                    _xb_bound,
                    _xb_rate / 1e6,
                    ctx.dr_state["clk"],
                ),
                every_s=30.0,
            )
            ctx.dr_state["clk_t"] = ctx.t0
        elif _xb_whole_refuse:
            _log_rl(
                "clkxboot-whole",
                "dead-reckon: cross-band clock from '%s' would step %+.3f chips = %+.2f ms, "
                "a whole period of the donor's code, on a clock-mod record from '%s' that is "
                "%.0f s old%s -- bootstrap REFUSED, holding %.3f chips"
                % (
                    ctx.drp.rx_sib.src,
                    _xb_step,
                    _xb_step / ctx.args.chip_rate_hz * 1e3,
                    _rx_xext.src,
                    ctx.t0 - _rx_xext.t,
                    ""
                    if _rx_xext.extra.get("healthy") is not False
                    else " and from an unestablished solve",
                    ctx.dr_state["clk"],
                ),
                every_s=30.0,
            )
            ctx.dr_state["clk_t"] = ctx.t0
        else:
            if (
                ctx.dr_state.get("clk") is None
                or abs(
                    ((_v - ctx.dr_state["clk"] + ctx.code_len / 2) % ctx.code_len)
                    - ctx.code_len / 2
                )
                > 0.5
            ):
                _log(
                    "dead-reckon: clock BOOTSTRAP %.2f chips (donor %.2f @ %.3f Mcps, "
                    "ours %.3f) from in-process chain '%s' (cross-band -- carries "
                    "tau_band; the DLL residual is that measurement)%s"
                    % (
                        _v,
                        float(ctx.drp.rx_sib.value),
                        _don_rate / 1e6,
                        ctx.args.chip_rate_hz / 1e6,
                        ctx.drp.rx_sib.src,
                        ""
                        if _rx_xext is None
                        else " [EPOCH-EXTENDED by '%s' clock-mod-%.0f-ms, resid %+.1f us]"
                        % (
                            _rx_xext.src,
                            _rx_xext.extra["epoch_s"] * 1e3,
                            _resid_s * 1e6,
                        ),
                    )
                )
            if (
                _xb_decl
                and _xb_step is not None
                and _xb_bound > 0.0
                and not ctx.dr_state.get("clk_primed")
                and abs(_xb_step) > _xb_ours
            ):
                _log(
                    "dead-reckon: cross-band clock from '%s' stepped %+.3f chips -- "
                    "ADOPTED: a DECLARED snap of its own solve (clock epoch %s)"
                    % (ctx.drp.rx_sib.src, _xb_step, ctx.drp.rx_sib.extra.get("epoch"))
                )
            ctx.dr_state["clk"] = _v
            # a held donor value is its clock at zero rate, valid now: never extrapolate it
            # from its stamp at this chain's own f_chip*(l-a)
            ctx.dr_state["clk_t"] = (
                ctx.t0 if ctx.drp.rx_sib.extra.get("held") else ctx.drp.rx_sib.t
            )
            ctx.dr_state["clk_src_t"] = ctx.drp.rx_sib.t
            ctx.dr_state["clk_src"] = ctx.drp.rx_sib.src
            ctx.dr_state["clk_src_epoch"] = ctx.drp.rx_sib.extra.get("epoch")
            ctx.dr_state.pop("clk_primed", None)
    elif (
        ctx.drp.rx_sib is not None
        and ctx.drp.rx_sib.extra.get("code_length") == ctx.code_len
    ):
        # Same band: refuse a donor whose solve is not established (healthy False; None, no
        # claim, adopts) at any staleness, as the cross-band bootstrap does. Refuse a donor
        # step beyond --dr-clock-adopt-max-chips (0 = unbounded) while the local clock is
        # fresh (_dr_clock_local_fresh). Once the local clock is 300 s stale the step is
        # adopted anyway: a questionable clock beats a dead one, and 300 s of refusals turns
        # a donor's bad solve into a slow, logged leak instead of an instant copy onto every
        # chain.
        _sib_v = float(ctx.drp.rx_sib.value) % ctx.code_len
        _adopt_step = None
        if ctx.dr_state.get("clk") is not None:
            _adopt_step = (
                (_sib_v - ctx.dr_state["clk"] + ctx.code_len / 2) % ctx.code_len
            ) - ctx.code_len / 2
        _adopt_bound = getattr(ctx.args, "dr_clock_adopt_max_chips", 0.0)
        _local_fresh = _dr_clock_local_fresh(ctx)
        # A primed clock is a placeholder, not a measurement to defend: refusing a donor's
        # real clock against it would leave this chain seedless.
        _adopt_decl = _dr_clock_declared(ctx)
        if ctx.drp.rx_sib.extra.get("healthy") is False:
            # a donor whose own search solve is not established may have solved on noise; the
            # same code makes its clock no less wrong
            _log_rl(
                "clkadopt-unhealthy",
                "dead-reckon: sibling clock from '%s' WITHHELD -- its search solve is not "
                "established; the clock stays as it is" % ctx.drp.rx_sib.src,
                every_s=60.0,
            )
        elif (
            _adopt_bound > 0.0
            and _adopt_step is not None
            and _local_fresh
            and not ctx.dr_state.get("clk_primed")
            and not _adopt_decl
            and abs(_adopt_step) > _adopt_bound
        ):
            _log_rl(
                "clkadopt-refuse",
                "dead-reckon: sibling clock from '%s' is %+.2f chips from the "
                "local solve -- adoption REFUSED (--dr-clock-adopt-max-chips "
                "%.1f; a poisoned sibling must not overwrite a healthy "
                "chain; holding %.2f chips at zero rate, adopts again once the "
                "local clock is 300 s stale with no JOINT-CLK adoption)"
                % (ctx.drp.rx_sib.src, _adopt_step, _adopt_bound, ctx.dr_state["clk"]),
                every_s=30.0,
            )
            # Hold at zero rate rather than extrapolate at the drift the refused donor handed
            # over at its last adoption.
            ctx.dr_state["clk_t"] = ctx.t0
        else:
            if (
                ctx.dr_state.get("clk") is None
                or abs(
                    ((_sib_v - ctx.dr_state["clk"] + ctx.code_len / 2) % ctx.code_len)
                    - ctx.code_len / 2
                )
                > 0.5
            ):
                _log(
                    "dead-reckon: clock ADOPTED %.2f chips from in-process chain "
                    "'%s' (same band %s)" % (_sib_v, ctx.drp.rx_sib.src, ctx.band_id)
                )
            if (
                _adopt_decl
                and _adopt_step is not None
                and _adopt_bound > 0.0
                and not ctx.dr_state.get("clk_primed")
                and abs(_adopt_step) > _adopt_bound
            ):
                _log(
                    "dead-reckon: sibling clock from '%s' stepped %+.2f chips -- "
                    "ADOPTED: a DECLARED snap of its own solve (clock epoch %s)"
                    % (
                        ctx.drp.rx_sib.src,
                        _adopt_step,
                        ctx.drp.rx_sib.extra.get("epoch"),
                    )
                )
            ctx.dr_state["clk"] = _sib_v
            ctx.dr_state["clk_t"] = (
                ctx.t0 if ctx.drp.rx_sib.extra.get("held") else ctx.drp.rx_sib.t
            )  # a held donor value is valid now
            ctx.dr_state["clk_src_t"] = ctx.drp.rx_sib.t
            ctx.dr_state["clk_src"] = ctx.drp.rx_sib.src
            ctx.dr_state["clk_src_epoch"] = ctx.drp.rx_sib.extra.get("epoch")
            # An adopted clock is a measurement (the donor's), so the prime is spent: if this
            # chain gains detections it refines from here rather than snapping.
            ctx.dr_state.pop("clk_primed", None)
            # The drift travels with the clock, unknown included: keeping our own value when
            # the donor has none would let a stale drift outlive the donor's.
            _sd = ctx.drp.rx_sib.extra.get("drift")
            ctx.dr_state["drift"] = float(_sd) if _sd is not None else None
            ctx.dr_state["drift_t"] = ctx.drp.rx_sib.t
    elif ctx.drp.rx_sib is not None:
        # Same band, different code length: the value is modular in a different period,
        # numerically plausible and physically meaningless, so refuse it and log.
        _log_rl(
            "clkadopt-len",
            "dead-reckon: chain '%s' publishes a clock mod %.0f chips but "
            "this chain's code is %.0f -- not adoptable across code lengths"
            % (
                ctx.drp.rx_sib.src,
                ctx.drp.rx_sib.extra.get("code_length") or -1,
                ctx.code_len,
            ),
            every_s=60.0,
        )


def new_detections(ctx, seen):
    """The PRNs in ctx.best whose detection the consumer keeping `seen` ({prn: ref_hop}) has
    not taken yet; `seen` is brought up to this cycle's ref_hops.

    The search's REST table serves a detection until its next scan of that PRN, so a ref_hop
    already taken is the same measurement again. A consumer that counts or weights its inputs
    takes each detection once, on the first pass that sees its ref_hop (the same test as
    det_fresh and the seed loop's new_det). Each consumer keeps its own `seen`, so one taking
    a detection hides it from no other."""
    new = set()
    for p, det in ctx.best.items():
        if seen.get(p) != det[3]:
            seen[p] = det[3]
            new.add(p)
    return new


def dr_joint_shadow(ctx):
    """Feed this chain's per-satellite offsets to the receiver-wide joint state.

    It touches no seed and not dr_state's clock: the joint state reaches the seeds only
    through the joint consumers (dr_joint_clk in dr_seed, and the rate and slew consumers).
    It also records each established satellite's MINNOV for the model-primacy gate. Runs
    when any joint consumer is configured (args.joint_shadow) and this chain has offsets.
    Each detection feeds the state and MINNOV once (new_detections).

    The state is in reference chips (receiver.JOINT_REF_RATE_HZ, 10.23 Mcps) whatever this
    chain's chip rate: the offsets and their sigma go in multiplied by _k = reference rate /
    ours, and the residuals read back against the state (MINNOV, P2C) come out divided by it,
    so the histories and log lines stay in this chain's chips. At 10.23 Mcps _k is exactly
    1.0 and nothing changes bit for bit."""
    if ctx.args.joint_shadow and ctx.drp.offs:
        try:
            _k = JOINT_REF_RATE_HZ / ctx.args.chip_rate_hz
            # One state for the whole receiver, created by whichever caller runs first (the
            # notes drain in stage_dead_reckon, before this) and born at clk 0: its cold prior
            # (sigma_clk0, 200 chips) takes the ~151-chip clock in its first updates.
            _js = ctx.rx.joint_receiver(
                ctx.band_id, ctx.code_len, ctx.args.chip_rate_hz, gauge_mode="prior",
            )
            # Only detections at or above joint_min_snr feed the state: below it a detection's
            # code phase is noise (~2000-chip residuals), which a median shrugs off and the
            # filter cannot.
            _snr = {p: v[0] for p, v in ctx.best.items()}
            # The P2C coast (--joint-p2c-rotate) withholds one established satellite at a time
            # (p2c_hold) and logs its residual against the state's prediction (clk + b_i):
            # what the shared state gets wrong about a satellite it is no longer told about.
            # No measurement feeds the state for joint_feed_warmup_s of cycle-clock time after
            # the chain's first cycle (ctx.uptime_s): establishment-phase offsets can be wrong
            # yet self-consistent, and a birth has no innovation to gate on. The cycle clock,
            # never the wall clock, so a replay counts the recorded run (every recorded
            # fixture is shorter than the warmup; the jwarm0 variant golden sets it to 0).
            if ctx.uptime_s < ctx.args.joint_feed_warmup_s:
                _log_rl(
                    "jwarm",
                    "JFEED WARMUP: withholding the joint feed "
                    "(%.0f s of %.0f remain) -- establishment-phase "
                    "measurements must not become birth geometry"
                    % (
                        ctx.args.joint_feed_warmup_s - ctx.uptime_s,
                        ctx.args.joint_feed_warmup_s,
                    ),
                    every_s=60.0,
                )
            else:
                # Only a detection this pass is the first to see goes in, so the state's
                # accepted counts (_n), the escape's rejection runs and the MINNOV population
                # count independent detections, not passes over one the search re-serves.
                _new = new_detections(ctx, ctx.dr_state.setdefault("joint_fed", {}))
                # MINNOV, the model innovation: for each established satellite (at least
                # joint_mask_after accepted updates), wrap(d - predicted) against the state
                # before this cycle's update, i.e. whether the joint state could have placed
                # the satellite without this detection. A birth row's prediction is its own
                # first measurement, hence established rows only. INNOV judges the commanded
                # seed, MINNOV the model; fleetdll publishes its p95, which the model-primacy
                # flip gate (instruments.instr_model_primacy) reads. Wrapped in the state's
                # reference chips, stored in ours.
                for _p3, _d3 in ctx.drp.offs:
                    _k3 = (ctx.drp.tag, _p3)
                    if (
                        _p3 in _new
                        and _snr.get(_p3, 0.0) >= ctx.args.joint_min_snr
                        and _k3 in _js._idx
                        and _js._n.get(_k3, 0) >= ctx.args.joint_mask_after
                    ):
                        _mi = _js.wrap(_d3 * _k - _js.predicted(_k3)) / _k
                        append_windowed(
                            ctx.minnov_hist.setdefault(_p3, []), ctx.t0, _mi
                        )
                _js.cycle(
                    [
                        ((ctx.drp.tag, p), d * _k, ctx.args.joint_sigma * _k)
                        for p, d in ctx.drp.offs
                        if p in _new
                        and _snr.get(p, 0.0) >= ctx.args.joint_min_snr
                        and ctx.track_ok(p)
                        and not ctx.p2c_hold(_js, (ctx.drp.tag, p))
                    ],
                    ctx.drp.t_now_abs,
                )
            # The filter has no logger: drain its notes (escapes, incoherent runs) into the log.
            for _n in _js.drain_notes():
                _log_rl("joint-note", "JOINT %s: %s" % (ctx.band_id, _n), every_s=10.0)
            ctx.p2c_tick(_js, ctx.drp.t_now_abs)
            for _p, _d in ctx.drp.offs:
                if ctx.p2c_hold(_js, (ctx.drp.tag, _p)):
                    # The residual, bias and sigma are read back in this chain's chips (the
                    # samples the P2C END summary averages are stated in them).
                    _r = _js.wrap(_d * _k - _js.predicted((ctx.drp.tag, _p))) / _k
                    if ctx.p2c["key"] == (ctx.drp.tag, _p):
                        ctx.p2c["samples"].append(
                            (ctx.drp.t_now_abs - ctx.p2c["t0"], _r)
                        )
                    _log_rl(
                        "p2c-%d" % _p,
                        "P2C %s PRN %d MASKED %.0fs: coast residual %+.3f chips "
                        "(b %+.3f, sigma %.3f; %.4f-Mcps chips) -- flat = the state "
                        "carries it"
                        % (
                            ctx.band_id,
                            _p,
                            _js.age((ctx.drp.tag, _p), ctx.drp.t_now_abs) or 0.0,
                            _r,
                            _js.bias((ctx.drp.tag, _p)) / _k,
                            _js.sigma((ctx.drp.tag, _p)) / _k,
                            ctx.args.chip_rate_hz / 1e6,
                        ),
                        every_s=30.0,
                    )
            if ctx.drp.now_w >= ctx.dr_state.get("joint_log_next", 0.0):
                ctx.dr_state["joint_log_next"] = ctx.drp.now_w + 30.0
                _amb = "  AMBIGUOUS(clk near wrap)" if ctx.rx.joint_ambiguous() else ""
                _log("JOINT[shadow] " + _js.summary(ctx.drp.t_now_abs) + _amb)
        except Exception as e:  # shadow must never take the broker down
            _log_rl(
                "jointerr", "JOINT[shadow] disabled this cycle: %s" % e, every_s=300.0
            )


def _joint_coast(ctx, ds, jrate, jlen):
    """The coast (dr_joint_clk's docstring): (delta in our chips, extrapolation, age, rate)
    from the stamps of the last adoption, or None when there is nothing to coast on: no
    adoption behind us, the window (--joint-clk-coast-max-s) closed or 0, or an
    extrapolation past joint_clk_max_chips, the bound an adoption itself may not exceed.

    The rate is the one stamped at adoption (jclk_last_rate), never the state's current one:
    the refusal that calls for a coast is the moment the state's rate is least trusted (a
    thin set walks it), and an unbounded live rate over 300 s could move the seeds by 6x
    the adoption bound. The level is built in joint chips, then converted and wrapped
    exactly as an adoption is (Receiver.joint_clk_delta). None as well when the coasted
    level is further from this chain's clock than joint_clk_max_chips."""
    max_s = ctx.args.joint_clk_coast_max_s
    if ds.get("jclk_stored"):  # joint_clk_restore's
        max_s = ctx.args.joint_clk_store_max_s
    if not (max_s > 0.0):
        return None
    last, t_last, rate = (
        ds.get("jclk_last"),
        ds.get("jclk_last_t"),
        ds.get("jclk_last_rate"),
    )
    if last is None or t_last is None or rate is None or not math.isfinite(rate):
        return None
    age = ctx.t0 - t_last
    if not (0.0 <= age <= max_s):
        return None
    ext = rate * age
    # --joint-clk-primary: the clock is the tracker-fed one, so a coast is bounded by what the
    # stamped rate can be (joint_max_rate_ppm), not by the adoption bound against a legacy
    # clock it no longer answers to. A long coast (a transit) then follows the receiver's
    # real drift rather than being declined part way.
    primary = _jclk_primary(ctx)
    if primary:
        if not (abs(rate) <= _jclk_rate_cap(ctx, jrate)):
            return None
    elif not (abs(ext) <= ctx.args.joint_clk_max_chips):
        return None
    delta, delta_j = ctx.rx.joint_clk_delta(
        (last + ext) % jlen,
        jrate,
        jlen,
        ctx.drp.clk_now,
        ctx.args.chip_rate_hz,
        ctx.code_len,
    )
    # --joint-clk-coast-bound: nor may the coast move the clock further than an adoption may.
    # Past that the legacy clock has stepped under it (a declared re-pin after the capture
    # re-based), and the coast would hold every seed on the clock from before the step. Under
    # --joint-clk-primary an adoption has no such bound either.
    if (
        not primary
        and getattr(ctx.args, "joint_clk_coast_bound", False)
        and abs(delta_j) > ctx.args.joint_clk_max_chips
    ):
        return None
    if not math.isfinite(delta):
        return None
    return delta, ext, age, rate


# A stored joint clock is used only this close to the chain's own first clock, reference chips.
# The first search solves after a restart are within ~3; a new receiver run's clock is anywhere
# in the 10230, so a stale one passes 1 time in 500.
STORE_AGREE_CHIPS = 10.0


def joint_clk_restore(ctx):
    """--joint-clk-store: after a broker restart, take the joint clock the previous process last
    adopted as this chain's last adoption, so _joint_coast holds it (at rate 0: the receiver's
    clock keeps its level far better than clk_rate predicts it) until the tracker-fed state is
    fit again, instead of the seeds riding a cold search solve for those minutes.

    Read once per process and chain, on the first cycle with a clock (dr_joint_clk's caller) and
    sample 0. Refused when it was measured on another sample 0, is older than
    joint_clk_store_max_s, or is more than STORE_AGREE_CHIPS from this chain's clock: a
    receiver restart moves the clock, and one that numbers its samples from a fixed epoch
    (frame0_utc) keeps its sample 0."""
    ds = ctx.dr_state
    path = getattr(ctx.args, "joint_clk_store", None)
    if not path or ds.get("jclk_store_read") or not ctx.utc0_sample0:
        return
    ds["jclk_store_read"] = True
    if not _jclk_primary(ctx) or ds.get("jclk_last") is not None:
        return
    try:
        with open(path) as fh:
            rec = json.load(fh)
        clk, t = float(rec["clk_chips"]), float(rec["t"])
        unit = (float(rec["chip_rate_hz"]), float(rec["code_len"]))
        utc0 = float(rec["utc0_sample0"])
    except (OSError, ValueError, KeyError, TypeError) as e:
        _log("JOINT-CLK store: nothing to start on (%s: %s)" % (path, e))
        return
    age = ctx.t0 - t
    if abs(utc0 - ctx.utc0_sample0) > 1e-3:
        why = "measured on another sample 0 (%.3f, now %.3f)" % (utc0, ctx.utc0_sample0)
    elif not (0.0 <= age <= ctx.args.joint_clk_store_max_s):
        why = "%.0f s old (at most %.0f)" % (age, ctx.args.joint_clk_store_max_s)
    elif not (math.isfinite(clk) and unit[0] > 0.0 and unit[1] > 0.0):
        why = "not a clock (%r in %r)" % (clk, unit)
    elif not (abs(_joint_miss(ctx, clk, unit)) <= STORE_AGREE_CHIPS):
        why = "%+.1f joint chips from this chain's clock (at most %.0f)" % (
            _joint_miss(ctx, clk, unit),
            STORE_AGREE_CHIPS,
        )
    else:
        ds.update(
            jclk_last=clk % unit[1], jclk_last_t=t, jclk_last_rate=0.0, jclk_stored=unit
        )
        _log(
            "JOINT-CLK store: starting on %.3f joint chips, adopted %.0f s ago by the "
            "previous process" % (clk, age)
        )
        return
    _log("JOINT-CLK store: not used, %s" % why)


def _joint_miss(ctx, clk, unit):
    """clk, in the joint's (chip rate, code length) unit, minus this cycle's clock, in the joint's
    chips."""
    return ctx.rx.joint_clk_delta(
        clk, unit[0], unit[1], ctx.drp.clk_now, ctx.args.chip_rate_hz, ctx.code_len
    )[1]


def on_stored_clock(ctx):
    """Is this chain still on the clock joint_clk_restore gave it: no adoption of its own since,
    and within joint_clk_store_max_s?"""
    ds = ctx.dr_state
    return bool(ds.get("jclk_stored")) and (
        ctx.t0 - ds["jclk_last_t"] <= ctx.args.joint_clk_store_max_s
    )


def _jclk_primary(ctx):
    """--joint-clk-primary on a --joint-source trk chain: the tracker-fed joint clock is the
    level, adopted without the bound against the legacy (search or sibling) clock."""
    return bool(getattr(ctx.args, "joint_clk_primary", False)) and (
        joint_which(ctx.args) == TRK_STATE
    )


def _jclk_rate_cap(ctx, jrate):
    """The largest clock rate a primary coast runs on, joint chips per second:
    joint_max_rate_ppm of the joint's chip rate, the bound the rate consumer uses."""
    return float(getattr(ctx.args, "joint_max_rate_ppm", 0.01)) * 1e-6 * jrate


def dr_joint_rate(ctx):
    """The `joint-consume: rate` consumer for dead-reckon seeds on a chain with no (l-a) pool
    of its own: the joint state's clk_rate as a fractional rate (l-a), or None when the state
    is absent, under joint_min_sats or beyond joint_max_rate_ppm (the gates of main's consumer
    for search seeds). Without it such a chain borrows another chain's (l-a), which expires
    once that chain's pool stops updating (Receiver.code_bias)."""
    jr, which, tag = joint_read(ctx)
    unit = ctx.rx.joint_unit(which) if jr is not None else None
    if unit is None or len(jr._idx) < ctx.args.joint_min_sats:
        return None
    la = jr.clk_rate / unit[0]
    # Written so that NaN fails it ("abs(nan) > cap" is False): a NaN rate here reached every
    # consumer of the joint clock on gx10 12-16 (#269).
    if not (abs(la) * 1e6 <= ctx.args.joint_max_rate_ppm):
        return None
    _log_rl(
        "jointrate-dr",
        "dead-reckon: (l-a) %+.5f ppm from the JOINT%s state (l-a EMA says %+.5f)"
        % (la * 1e6, tag, (ctx.cb.code_ema or 0.0) * 1e6),
        every_s=60.0,
    )
    return la


def dr_drift(ctx):
    """The rate this chain runs its clock at, chips/s: the measured drift (dr_state), else
    the f_chip*(l-a) model, except that --dr-drift-source bias takes the carrier bias (a
    free-running oscillator's frequency error), and under --dr-drift-joint a chain that takes
    both the joint clock and its rate (joint-consume clk,rate) takes the joint rate."""
    drift = ctx.dr_state.get("drift")
    bias = getattr(ctx.args, "dr_drift_source", "solve") == "bias"
    if bias and ctx.cb.ema is not None:
        drift = ctx.cb.ema * ctx.args.chip_rate_hz / ctx.args.carrier_hz
    if (
        getattr(ctx.args, "dr_drift_joint", False)
        and "clk" in ctx.joint_consume
        and "rate" in ctx.joint_consume
    ):
        jla = dr_joint_rate(ctx)
        if jla is not None:
            drift = ctx.args.chip_rate_hz * jla
    if drift is None:
        drift = ctx.args.chip_rate_hz * ctx.drp.la
    return drift


def dr_can_seed(ctx, prn):
    """Can this chain dead-reckon prn: its clock is fresh (_dr_clock_local_fresh) and the
    model's last prediction for prn carries a clock known to half a chip and is not marked
    untrusted, as dr_seed tests before a birth. Elevation and detection are not
    tested."""
    if not ctx.dr_state or ctx.dr_state.get("clk") is None:
        return False
    if not _dr_clock_local_fresh(ctx) or ctx.drp.pd is None:
        return False
    v = ctx.drp.pd.get((ctx.drp.tag, prn))
    return (
        v is not None
        and prn >= ctx.dr_min_prn
        and prn not in ctx.dr_untrusted
        and v.get("clk_sigma_s", 0.0) * ctx.args.chip_rate_hz <= 0.5
    )


def _dr_locked(ctx, prn):
    """dr_seed's lock test: fleet q >= lock_q or prompt power >= lock_prompt_hold x the noise
    probes'. False where this cycle has no reading of prn."""
    hold = getattr(ctx, "hold", None)
    if hold is None:
        return False
    q, p = hold.q.get(prn), hold.prev.get(prn)
    lock_q = getattr(ctx.args, "lock_q", 0.0)
    return (lock_q > 0.0 and (q or 0.0) >= lock_q) or (p or 0.0) >= getattr(
        ctx.args, "lock_prompt_hold", float("inf")
    )


def dr_owns_unhinted(ctx, prn):
    """--hint-skip-dr: the search no longer hints prn and the model owns its seed, because it
    is locked and the model can seed it (dr_can_seed). Locked is dr_seed's test: fleet q >=
    lock_q or prompt power >= lock_prompt_hold x the noise probes'. A cycle with no fleet
    reading keeps a satellite the model already owns: a gap in the data is not a lost lock,
    and re-hinting it hands it back to the search. An unlocked satellite stays hinted, so the
    search can find it and its detections keep the clock solves fresh. A chain on the
    tracker-fed clock (joint-consume clk, --joint-source trk) hands nothing over while it reads
    another state (joint_read's mode): until then its detections are its clock, unless it is on
    the clock kept across the restart (on_stored_clock). Nor while its
    NH joint fit (--nh-joint apply) has not resolved: its detections are the votes, and the
    fit refuses those from a search window that missed the satellites (overlay sidebands), so
    it needs the satellites searched again once the window is right. Nor is a satellite
    handed over whose last integrity residual (its search code phase against the model)
    is over dr_max_integrity_chips: the model would slew its seed off the lock it has."""
    if not getattr(ctx.args, "hint_skip_dr", False) or not dr_can_seed(ctx, prn):
        return False
    _integ = (ctx.dr_state.get("integ") or {}).get(prn)
    if _integ is not None and abs(_integ[0]) > ctx.args.dr_max_integrity_chips:
        return False
    if getattr(ctx.args, "nh_joint", "off") == "apply" and ctx.cpt.nh_common is None:
        return False
    if "clk" in ctx.joint_consume and joint_which(ctx.args) == TRK_STATE:
        _trk = (ctx.dr_state.get("jsrc") or {}).get("mode") == "trk"
        if not _trk and not on_stored_clock(ctx):
            return False
    if ctx.hold.q.get(prn) is None and ctx.hold.prev.get(prn) is None:
        return prn in ctx.dr_state["seeded"]
    return _dr_locked(ctx, prn)


def dr_joint_clk(ctx):
    """The `joint-consume: clk` consumer: move this cycle's clk_now onto the joint clock, or
    leave it.

    The joint state is in reference chips (receiver.JOINT_REF_RATE_HZ, read back through
    Receiver.joint_unit), this chain's clock in its own; the two are one receiver time, so
    the joint is converted into our chips and the delta wrapped in the window both are
    defined in (Receiver.joint_clk_delta). Applied as that wrapped delta, so our clock keeps
    saying which period of a longer code we are in.

    Both bounds are in the joint's chips: joint_clk_max_chips and joint_clk_max_sigma mean the
    same time on every chain (5 chips = 489 ns at 10.23 Mcps), because what they guard (a
    wrap alias, a diverged filter, the legacy median's churn) is a clock error, not a count of
    any one chain's chips. The same 14.7 us is 150 joint chips, 75 E6 chips and 7.5 L2C-CM
    chips, so unconverted chips would refuse a correct joint clock on every chain whose chip
    rate differs from the feeders'.

    No tau(band) is added. The clock this replaces carries none (a same-band donor, or the
    cross-band bootstrap's converted donor), and the per-sat biases and DLL trims this chain
    runs on were built without it, so the band's delay already lives in the trims; adding
    tau would move every seed by it while the trims still hold it. tau is only defined where
    a satellite is fed in both bands, and a band that feeds nothing has no row (tau 0).

    Stateless for the clock: clk_now moves for this cycle only and dr_state["clk"] is
    untouched. It records when it adopted (dr_state["jclk_t"], the freshness
    _dr_clock_local_fresh reads) and, for the step guard and the coast, the joint clock it
    last adopted with the time it adopted it (dr_state["jclk_last"], joint chips, and
    dr_state["jclk_last_t"]) and the pending new level with the time it was first seen
    (dr_state["jclk_cand"]).

    A refused joint coasts on clk + clk_rate dt, never on the median (docs 6.2): when this
    chain adopted before and the adoption is younger than joint_clk_coast_max_s, clk_now
    goes onto jclk_last + jclk_last_rate (t0 - jclk_last_t), the rate stamped at that
    adoption (not the state's current one, which a thin set walks), bounded so the
    extrapolation never exceeds joint_clk_max_chips (_joint_coast); the rate in joint
    chips per second, applied as the same wrapped delta an adoption is. The legacy median
    churns by +-1-2 chips with its membership, and a refusal (a transit thinning the
    feeders, a sigma excursion, a level the step guard has not yet seen hold) is the moment
    the seeds would otherwise step back onto that churn. A coast never refreshes jclk_t,
    jclk_last or jclk_last_t, so it ages: past the window the refusal is a plain REFUSED on
    the legacy clock, the local clock goes stale and the cross-band bootstrap re-arms. A
    refusal with no adoption behind it is a REFUSED as well, and joint_clk_coast_max_s 0
    disables the coast.

    The step guard: a transit that blinds the feeder band thins the joint's satellite set and
    walks its clock for under a minute, inside the bounds. A joint clock more than
    joint_clk_max_step_chips from the one last adopted here is refused until it has held the
    new level, to the same tolerance, for joint_clk_step_hold_s; a bounds refusal in between
    restarts the hold. It tests the joint clock, not the delta: the legacy median's
    membership churn steps the delta while the joint stands still, and a hold on each of
    those would put the chain back on the churned clock the joint replaces. The receiver
    clock moves under 0.003 chips/s, so a walk never meets the guard and a real level change
    is a discontinuity, followed one hold late.

    --joint-clk-primary (a --joint-source trk chain only, docs 6.3 step 4): the tracker-fed
    clock is the level. It is adopted without the joint_clk_max_chips bound against the
    legacy clock, which is the search median or a sibling's, the very clock the joint
    replaces; the sigma bound, the step guard and the period check stand. While TRK_STATE is
    stale or unfit, the chain coasts on its last adoption of it rather than reading the
    search-fed state (#242: a transit withholds the feed for 13-23 min, where the search is
    worst), and only once the coast window has closed does the search-fed state bootstrap it,
    under the ordinary bounds."""
    joint_clk_restore(ctx)
    # --joint-source: the state joint_read hands out (search-fed, tracker-fed, or the
    # search-fed one a trk chain falls back to), whose unit every conversion below must use;
    # the tag says which.
    _jrC, _which, _tag = joint_read(ctx)
    _prim = _jclk_primary(ctx)
    if _prim and _which != TRK_STATE:
        # The tracker-fed state is stale or unfit: coast on its last adoption here.
        _unitT = ctx.rx.joint_unit(TRK_STATE) or ctx.dr_state.get("jclk_stored")
        _cT = _joint_coast(ctx, ctx.dr_state, _unitT[0], _unitT[1]) if _unitT else None
        if _cT is not None:
            _log_rl(
                "jclk",
                "JOINT-CLK%s: legacy %.3f chips -> COAST (primary: the tracker-fed state is "
                "stale or unfit; %+.3f joint chips over %.0f s at clk_rate %+.4f joint "
                "chips/s)" % (_tag, ctx.drp.clk_now, _cT[1], _cT[2], _cT[3]),
                every_s=30.0,
            )
            ctx.drp.clk_now = (ctx.drp.clk_now + _cT[0]) % ctx.code_len
            return
        # No coast left: the search-fed state bootstraps the chain, under the ordinary bounds.
        _prim = False
    if _jrC is None or len(_jrC._idx) < ctx.args.joint_min_sats:
        # Not fit to consume: thin, deaf, or absent. A transit that thins the feeders below
        # joint_min_sats is the case the coast exists for, so coast here too, on the stamps
        # of the last adoption, inside the same window and bound.
        _unit0 = ctx.rx.joint_unit(_which)
        _c0 = _joint_coast(ctx, ctx.dr_state, _unit0[0], _unit0[1]) if _unit0 else None
        if _c0 is not None:
            _log_rl(
                "jclk",
                "JOINT-CLK%s: legacy %.3f chips, joint state not fit to consume (%s) -> COAST "
                "(%+.3f joint chips over %.0f s at clk_rate %+.4f joint chips/s)"
                % (
                    _tag,
                    ctx.drp.clk_now,
                    "absent, deaf or under joint_min_sats"
                    if _jrC is None
                    else "%d sats < %d" % (len(_jrC._idx), ctx.args.joint_min_sats),
                    _c0[1],
                    _c0[2],
                    _c0[3],
                ),
                every_s=30.0,
            )
            ctx.drp.clk_now = (ctx.drp.clk_now + _c0[0]) % ctx.code_len
        return
    # sigma <= 0 is degenerate (a state claiming perfect knowledge), not excellent: refuse it
    # explicitly. The state_filter P floor keeps sigma above 0, but this gate does not rely
    # on it.
    _jsigC = _jrC.sigma()
    if _jsigC is None or _jsigC <= 0.0:
        _jsigC = float("inf")
    _unit = ctx.rx.joint_unit(_which)
    if _unit is None:
        return  # the receiver holds no joint state (ctx.joint_state handed us a stray one)
    _jrate, _jlen = _unit
    _r = ctx.args.chip_rate_hz / _jrate
    _jdC, _jdJ = ctx.rx.joint_clk_delta(
        _jrC.clk, _jrate, _jlen, ctx.drp.clk_now, ctx.args.chip_rate_hz, ctx.code_len
    )
    # A non-finite delta is never adopted (#269): under _prim no bound would test it.
    _jokC = (
        math.isfinite(_jdC)
        and _jsigC <= ctx.args.joint_clk_max_sigma
        and (_prim or abs(_jdJ) <= ctx.args.joint_clk_max_chips)
    )
    # The delta is wrapped in the joint's window, so a clock off by whole periods of it reads
    # as a tiny delta and would be adopted every cycle, keeping this clock fresh and the
    # bootstrap that could fix it disarmed. When our code outlasts the joint's window, resolve
    # the joint across our period with the clock-mod-epoch record (the NH joint fit, published
    # only from an established search solve, at most 600 s old) and refuse while the two
    # disagree by more than half a joint window; the refusal lets the local clock go stale
    # and the cross-band bootstrap re-arm.
    _jwin_s = _jlen / _jrate
    _our_s = ctx.code_len / ctx.args.chip_rate_hz
    _jperiod_ms = None
    if _jokC and _our_s > 1.5 * _jwin_s:
        _jext = ctx.rx.clock_mod_epoch(
            min_epoch_s=_our_s,
            exclude=getattr(ctx, "chain_id", None),
            max_age_s=600.0,
            t_now=getattr(ctx, "t0", None),
        )
        if _jext is not None:
            _jt_sec, _jresid_s = ctx.rx.clock_extend_mod(
                (_jrC.clk / _jrate) % _jwin_s,
                _jwin_s,
                float(_jext.value),
                _jext.extra["epoch_s"],
                _our_s,
            )
            if abs(_jresid_s) <= 0.25 * _jwin_s:
                _jerr_s = (
                    (_jt_sec - ctx.drp.clk_now / ctx.args.chip_rate_hz + _our_s / 2.0)
                    % _our_s
                ) - _our_s / 2.0
                if abs(_jerr_s) > 0.5 * _jwin_s:
                    _jperiod_ms = (
                        _jerr_s * 1e3,
                        _jext.src,
                        _jext.extra["epoch_s"] * 1e3,
                    )
                    _jokC = False
    # The step guard, in joint chips within the joint's window (see the docstring).
    _ds = ctx.dr_state
    _jlvl = _jrC.clk % _jlen
    _jstep = None
    if _jokC and _ds.get("jclk_last") is not None:
        _jd = wrap(_jlvl - _ds["jclk_last"], _jlen)
        if abs(_jd) > ctx.args.joint_clk_max_step_chips:
            _jcand = _ds.get("jclk_cand")
            if (
                _jcand is None
                or abs(wrap(_jlvl - _jcand[0], _jlen))
                > ctx.args.joint_clk_max_step_chips
            ):
                _jcand = (_jlvl, ctx.t0)
            _ds["jclk_cand"] = _jcand
            if ctx.t0 - _jcand[1] < ctx.args.joint_clk_step_hold_s:
                _jstep = (_jd, ctx.t0 - _jcand[1])
                _jokC = False
    if _jstep is None:
        _ds.pop("jclk_cand", None)
    # The coast (see the docstring): a refusal with an adoption behind it, inside the
    # window, moves clk_now onto the last adopted joint clock carried forward at the joint's
    # rate. Built in joint chips, then converted and wrapped exactly as an adoption is.
    _jcoast = _joint_coast(ctx, _ds, _jrate, _jlen) if not _jokC else None
    # A coast the bound declined is named in the refusal: the stamps were there and the
    # window open, and the extrapolation alone put the seeds past what an adoption may.
    _jdecl = ""
    if not _jokC and _jcoast is None and _ds.get("jclk_last_rate") is not None:
        _jage0 = ctx.t0 - (_ds.get("jclk_last_t") or ctx.t0)
        if 0.0 <= _jage0 <= ctx.args.joint_clk_coast_max_s:
            _jext0 = _ds["jclk_last_rate"] * _jage0
            if abs(_jext0) > ctx.args.joint_clk_max_chips:
                _jdecl = (
                    "; coast declined: %+.1f joint chips of extrapolation over %.0f s is "
                    "past the %.1f-chip bound"
                    % (_jext0, _jage0, ctx.args.joint_clk_max_chips)
                )
    if _jokC:
        _why = None
    elif _jperiod_ms is not None:
        _why = (
            "the clock-mod-%.0f-ms record from '%s' puts the joint %+.3f ms from the "
            "legacy clock: a whole-period error the %.0f-ms delta cannot see"
            % (_jperiod_ms[2], _jperiod_ms[1], _jperiod_ms[0], _jwin_s * 1e3)
        )
    elif _jstep is not None:
        _why = (
            "step %+.3f chips from the last adopted joint clock; the new level has held "
            "%.0f of %.0f s" % (_jstep[0], _jstep[1], ctx.args.joint_clk_step_hold_s)
        )
    else:
        _why = "bounds %.1f chips / %.2f sigma" % (
            ctx.args.joint_clk_max_chips,
            ctx.args.joint_clk_max_sigma,
        )
    # An adoption the legacy bound would have refused says so, under --joint-clk-primary.
    _adopted = "ADOPTED"
    if _prim and abs(_jdJ) > ctx.args.joint_clk_max_chips:
        _adopted += (
            " (primary: past the %.1f-chip legacy bound)" % ctx.args.joint_clk_max_chips
        )
    # Fields before the bracket are in our chips; the bracket (other chip rates only) gives
    # the joint-chip numbers the bounds are tested in. A COAST's extrapolation and rate are
    # in joint chips too.
    _log_rl(
        "jclk",
        "JOINT-CLK%s: legacy %.3f joint %.3f chips (delta %+.3f,"
        " sigma %.3f, n %d)%s -> %s"
        % (
            _tag,
            ctx.drp.clk_now,
            (_jrC.clk * _r) % ctx.code_len,
            _jdC,
            _jsigC * _r,
            len(_jrC._idx),
            ""
            if _r == 1.0
            else " [x%.4f: joint %.3f delta %+.3f sigma %.3f in %.3f-Mcps chips, the"
            " bounds' unit]" % (_r, _jrC.clk, _jdJ, _jsigC, _jrate / 1e6),
            _adopted
            if _jokC
            else "COAST (refused: %s; %+.3f joint chips over %.0f s at clk_rate %+.4f "
            "joint chips/s)" % (_why, _jcoast[1], _jcoast[2], _jcoast[3])
            if _jcoast is not None
            else "REFUSED (%s%s)" % (_why, _jdecl),
        ),
        every_s=30.0,
    )
    if _jokC:
        ctx.drp.clk_now = (ctx.drp.clk_now + _jdC) % ctx.code_len
        _ds["jclk_t"] = ctx.t0
        _ds["jclk_last"] = _jlvl
        _ds["jclk_last_t"] = ctx.t0
        # the rate a coast runs on (_joint_coast); a non-finite one leaves nothing to coast on
        _ds["jclk_last_rate"] = _jrC.clk_rate if math.isfinite(_jrC.clk_rate) else None
        _ds["jclk_stored"] = None
        if _prim and getattr(ctx.args, "joint_clk_store", None):
            ctx.rx.joint_clk_save(
                ctx.args.joint_clk_store, _jlvl, _unit, ctx.utc0_sample0, ctx.t0
            )
    elif _jcoast is not None:
        # No stamp moves on a coast: it must age out, so the bootstrap can re-arm.
        ctx.drp.clk_now = (ctx.drp.clk_now + _jcoast[0]) % ctx.code_len


def trk_unsettled(js, key, t_now, args):
    """Why the tracker-fed state's b for `key` is not settled enough for a seed to ride
    clk + b (--joint-source trk with the slew consumer), or None when it is.

    In TRK_STATE a lone satellite's tracker step (a lobe or a fade) lands in its own b, not in
    the clock (state_filter escape_clock_min_sats), so b can sit chips off for a while, and a
    seed on it would follow its own tracker. Settled means all three: sigma(key), the 1-sigma
    of clk + b in reference chips, under joint_trk_bsat_sigma_max (a row born an update ago,
    or unfed for tens of seconds, reads above it); not in a rejection run (b is then stale
    while its sigma stays small); no escape within joint_trk_escape_holdoff_s (an escape's
    P inflation collapses within an update or two); and b within joint_trk_bsat_dev_max of
    the median b of at least 3 other satellites of its constellation. Never raises: an error
    is unsettled."""
    try:
        s = js.sigma(key)
        if s is None or not (s < args.joint_trk_bsat_sigma_max):
            return "sigma %s >= %.3f" % (
                "none" if s is None else "%.3f" % s,
                args.joint_trk_bsat_sigma_max,
            )
        if js.rejecting(key):
            return "rejecting"
        if t_now is None:
            return "no epoch"
        e = js.since_escape(key, t_now)
        if e is not None and e <= args.joint_trk_escape_holdoff_s:
            return "escaped %.0f s ago, holdoff %.0f s" % (
                e,
                args.joint_trk_escape_holdoff_s,
            )
        # A step the holdoff outlasts (a lobe the tracker stays on) is still in b. A
        # satellite's group delay does not step by chips, and its constellation's b sit within
        # a few tenths of each other, so b far from the median of its peers is the tracker's.
        peers = [js.bias(k) for k in list(js._idx) if k[0] == key[0] and k != key]
        if len(peers) < 3:
            return "%d peer(s) in %s, need 3" % (len(peers), key[0])
        dev = js.bias(key) - statistics.median(peers)
        if not abs(dev) < args.joint_trk_bsat_dev_max:
            return "b %+.3f off the %s median, bound %.3f" % (
                dev,
                key[0],
                args.joint_trk_bsat_dev_max,
            )
        return None
    except Exception as e:
        return "error: %s" % e


def trk_unfit(js, rx, t_now, args):
    """Why the tracker-fed state may not be read by a --joint-source trk chain's consumers,
    or None when it may. `js` is what ctx.joint_state handed out for it (None: refused by
    Receiver.joint_consumable as absent, deaf or under joint_min_sats). Stale is no accepted
    measurement within joint_trk_stale_s of t_now: jtrk holds the feed through a boresight
    transit, and the state's clock then stands still (predict() may still advance its epoch,
    so this reads the measurements, JointReceiverState.last_accepted). Never raises."""
    try:
        if js is None:
            st = rx._joint.get(TRK_STATE)
            if st is None:
                return "unfit: absent"
            if getattr(st, "deaf", False):
                return "unfit: deaf"
            if len(st._idx) < args.joint_min_sats:
                return "unfit: n %d < %d" % (len(st._idx), args.joint_min_sats)
            return "unfit"
        if t_now is None:
            return "no epoch"
        t_acc = js.last_accepted()
        if t_acc is None:
            return "stale: nothing accepted"
        if t_now - t_acc > args.joint_trk_stale_s:
            return "stale %.0f s" % (t_now - t_acc)
        return trk_runaway(js, rx, args)
    except Exception as e:
        return "error: %s" % e


def trk_runaway(js, rx, args):
    """Why the tracker-fed state is running away, or None (#269). Its feeders consume its
    clock, rate and slew, so a drift common to their trackers is read as clock rate and fed
    back, and nothing inside the loop can see it: the rate (reference chips/s) beyond
    joint_trk_runaway_rate, or the clock beyond joint_trk_runaway_chips from the search-fed
    state, which no tracker feeds. Either is written so that NaN trips it."""
    lim = getattr(args, "joint_trk_runaway_rate", 0.0)
    rate = float(js.clk_rate)
    if lim > 0.0 and not (abs(rate) <= lim):
        return "runaway: rate %+.4f chips/s beyond %.3f" % (rate, lim)
    lim = getattr(args, "joint_trk_runaway_chips", 0.0)
    ref = rx._joint.get(JOINT_STATE)
    if lim > 0.0 and ref is not None and float(ref.L) == float(js.L) and len(ref._idx) > 0:
        L = float(js.L)
        d = ((float(js.clk) - float(ref.clk) + L / 2.0) % L) - L / 2.0
        if not (abs(d) <= lim):
            return "runaway: %+.1f chips from the search-fed state, beyond %.0f" % (d, lim)
    return None


def jsrc_step(rx, to_search):
    """The clock step a JOINT-SOURCE switch puts on the chain's seeds, for its log line: the
    clock of the state switched to minus the one switched from, in reference chips, wrapped
    to the shared modulus, or "n/a" when either state is absent or the moduli differ.
    Never raises."""
    try:
        a = rx._joint.get(TRK_STATE)
        b = rx._joint.get(JOINT_STATE)
        if a is None or b is None or float(a.L) != float(b.L):
            return "n/a"
        L = float(a.L)
        d = (
            (float(b.clk) - float(a.clk))
            if to_search
            else (float(a.clk) - float(b.clk))
        )
        return "%+.3f" % (((d + L / 2.0) % L) - L / 2.0)
    except Exception:
        return "n/a"


def joint_read(ctx):
    """The joint state this chain's consumers read: (the state or None, which state it is,
    the log tag). The unit to convert through is ctx.rx.joint_unit(which), and the slew drives
    a satellite from clk + b_i only when which is TRK_STATE.

    --joint-source search: ctx.joint_state as it stands, JOINT_STATE, no tag. trk: TRK_STATE
    while trk_unfit passes it, tagged [trk]; otherwise the search-fed JOINT_STATE through the
    same gates, tagged [trk->search: why], which the consumers then treat exactly as on
    search. A chain goes back to TRK_STATE only once it has passed for joint_trk_return_s.
    The mode is per chain, in dr_state["jsrc"], and every switch logs one JOINT-SOURCE line
    (a chain without dead-reckon has no dr_state and no epoch, so it reads JOINT_STATE and
    logs no switch). With neither state fit the consumers get None and refuse or coast as
    before. Never raises: an error reads as no state."""
    a = ctx.args
    if joint_which(a) != TRK_STATE:
        return ctx.joint_state(ctx.rx, ctx.band_id, a), JOINT_STATE, ""
    try:
        t_now = getattr(ctx.drp, "t_now_abs", None)
        jt = ctx.joint_state(ctx.rx, ctx.band_id, a)
        why = trk_unfit(jt, ctx.rx, t_now, a)
        persist = isinstance(ctx.dr_state, dict)
        st = (ctx.dr_state if persist else {}).setdefault(
            "jsrc", {"mode": "trk", "fresh_t": None}
        )
        name = getattr(a, "signal", None) or ctx.band_id
        if why is not None:
            st["fresh_t"] = None
            if st["mode"] == "trk":
                st["mode"] = "search"
                if persist:
                    _log(
                        "JOINT-SOURCE %s: trk -> search (%s): the consumers read the "
                        "search-fed joint state until the tracker-fed one has passed for "
                        "%.0f s (clock step %s reference chips)"
                        % (name, why, a.joint_trk_return_s, jsrc_step(ctx.rx, True))
                    )
        elif st["mode"] == "search":
            if st["fresh_t"] is None:
                st["fresh_t"] = t_now
            if t_now - st["fresh_t"] >= a.joint_trk_return_s:
                st["mode"] = "trk"
                _log(
                    "JOINT-SOURCE %s: search -> trk (fit and fresh for %.0f s; clock step "
                    "%s reference chips)"
                    % (name, t_now - st["fresh_t"], jsrc_step(ctx.rx, False))
                )
            else:
                why = "trk fresh %.0f of %.0f s" % (
                    t_now - st["fresh_t"],
                    a.joint_trk_return_s,
                )
        if st["mode"] == "trk":
            return jt, TRK_STATE, "[trk]"
        js = ctx.joint_state(ctx.rx, ctx.band_id, a, which=JOINT_STATE)
        return js, JOINT_STATE, "[trk->search: %s]" % why
    except Exception as e:
        _log_rl("jsrc-err", "JOINT-SOURCE: no joint state read (%s)" % e, every_s=60.0)
        return None, TRK_STATE, "[trk]"


def seeds_are_model_owned(ctx, prn):
    """Does the model own this PRN's seed, so a locked seed is slewed toward the model rather
    than left to the DLL? True without detectors, under --detectors-monitor (the search is
    read, never seeded from: #209), for a PRN outside --detectors-prns, for a PRN the map has
    flipped to this chain, and for one the search no longer hints (dr_owns_unhinted). A chain
    whose search seeds leaves locked seeds to the DLL."""
    only = getattr(ctx.args, "detectors_prns", None)
    return (
        not ctx.detectors
        or bool(getattr(ctx.args, "detectors_monitor", False))
        or (bool(only) and prn not in only)
        or prn in ctx.mp_flipped
        or dr_owns_unhinted(ctx, prn)
    )


GW_NAV_FRAME_S = 0.002  # one GuoWang 1202 frame
GW_NAV_FRAME_CHIPS = 4092
GW_NAV_BDT_MINUS_GPST_S = -14
GW_NAV_WEEK_S = 604800


def gw_nav_frame(
    gpst_sample0,
    t_ref_s,
    range_m,
    sat_clk_s,
    off_chips,
    chip_rate_hz,
    shipped_phase_chips=None,
    frame_s=GW_NAV_FRAME_S,
    frame_chips=GW_NAV_FRAME_CHIPS,
    scale_s=GW_NAV_BDT_MINUS_GPST_S,
    modulus_s=GW_NAV_WEEK_S,
):
    """(frame, phase_chips): the GuoWang satellite's absolute 2 ms frame index, counted from the
    BDT week start, of the transmit time the model puts at receiver time t_ref_s, and the code
    phase within that frame in chips (0..4092). Exact arithmetic on the large GPST, as
    t_mod_code; the remainder is what cp_predicted reduces mod the frame, so the frame and the
    shipped phase describe one instant. With `shipped_phase_chips` (the at-ref phase actually
    sent, a few chips from the model under a slew) the frame follows that phase across a
    wrap. The frame length, its chips, the time scale's offset from GPST and the wrap (None:
    counted from the GPS epoch) default to GuoWang's; nav_symbol_fields passes a chain's own."""
    from fractions import Fraction

    t_tx = (
        Fraction(gpst_sample0)
        + Fraction(t_ref_s)
        - Fraction(range_m) / Fraction(299792458)
        + Fraction(sat_clk_s)
        + Fraction(off_chips) / Fraction(int(round(chip_rate_hz)))
        + scale_s
    )
    if modulus_s is not None:
        t_tx %= modulus_s
    f = t_tx / Fraction(frame_s)
    frame = int(f // 1)
    phase = float((f - frame) * frame_chips)
    if shipped_phase_chips is not None:
        L = frame_chips
        delta = ((shipped_phase_chips - phase + L / 2) % L) - L / 2
        frame += int(math.floor((phase + delta) / L))
        phase = (phase + delta) % L
    return frame, phase


# The track-beam loop (cf05) decodes every tracked GuoWang satellite's four newest message pages
# into nav_pages_live.json ({name: {nav_pages, sow{1..4}, utc}}): on the NFS home for the table
# writer, and a copy beside the table on this host for the broker, which polls the copy's mtime
# every cycle (an os.stat on the NFS home can lag a write by the attribute cache's 60 s). The
# table's own nav_pages (gw_ephem_table, every 2 min) are the fallback. A page's age is its
# transmit time (its BDT second of week), not its decode stamp: the wipe's prediction decays with
# the template's age (12 s old: 85% of symbols right, +4 dB over no wipe; 5 min: 68%, -2 dB),
# so a stale template is worse than none.
BDT_EPOCH_UNIX = (
    1136073600  # 2006-01-01T00:00:00Z; BDT = UTC + 4 s, no leap seconds since
)
BDT_MINUS_UTC_S = 4
GW_LIVE_PAGES_MAX_AGE_S = 180.0


def gw_page_tx_unix(sow, now):
    """Unix time of the BDT second of week `sow` in the week of `now`; a sow more than 5 min
    ahead of now is last week's (a page decoded across the week rollover)."""
    week = math.floor((now + BDT_MINUS_UTC_S - BDT_EPOCH_UNIX) / 604800.0)
    t = BDT_EPOCH_UNIX + week * 604800 + sow - BDT_MINUS_UTC_S
    if t > now + 300.0:
        t -= 604800
    return t


def gw_live_pages_path(args):
    """--gw-live-pages, else nav_pages_live.json beside --gw-table."""
    p = getattr(args, "gw_live_pages", None)
    if not p:
        p = os.path.join(
            os.path.dirname(getattr(args, "gw_table", None) or ""),
            "nav_pages_live.json",
        )
    return p


def gw_live_pages(ctx):
    """{name: (pages, tx_unix)} from the live file, as last read (filewatch.poll)."""
    st = ctx.dr_state.setdefault("gw_pages", {"mtime": None, "by_name": {}})
    st["path"] = gw_live_pages_path(ctx.args)
    filewatch.poll("gw-pages", st, _read_live_pages, st["path"])
    return st["by_name"]


def _read_live_pages(st):
    """Load the live pages when the file's mtime changes. The last good read stands through a
    missing or malformed file. tx_unix is the newest of the entry's four page transmit times
    (its sow), else its decode stamp (utc)."""
    path, now = st["path"], _now()  # off the passes, the time of the read
    try:
        mtime = os.stat(path).st_mtime_ns
    except OSError:
        return
    if mtime == st["mtime"]:
        return
    st["mtime"] = mtime
    try:
        with open(path) as fh:
            doc = json.load(fh)
        out = {}
        for name, e in doc.items():
            pages = e.get("nav_pages") or []
            if len(pages) != 4:
                continue
            sows = [float(s) for s in (e.get("sow") or {}).values()]
            if sows:
                tx = max(gw_page_tx_unix(s, now) for s in sows)
            else:
                tx = calendar.timegm(time.strptime(e["utc"], "%Y-%m-%dT%H:%M:%SZ"))
            out[name] = (list(pages), tx)
    except Exception as e:
        _log(
            "GW-PAGES: %s failed to load (%s); keeping %d satellite(s)"
            % (path, e, len(st["by_name"]))
        )
        return
    st["by_name"] = out
    ages = sorted(now - tx for _, tx in out.values())
    _log_rl(
        "gw-pages",
        "GW-PAGES: %d satellite(s) in %s; page age newest %.0f s, median %.0f s"
        % (len(out), path, ages[0], ages[len(ages) // 2])
        if ages
        else "GW-PAGES: no satellite with four pages in %s" % path,
        every_s=60.0,
    )


def gw_pages_for(ctx, prn, g, now):
    """(pages, age_s) the wipe may use for PRN at GPST g, or None: the live store's for the
    satellite the table record covering g names, no older than --gw-live-pages-max-age-s
    (age_s), else that record's own nav_pages (the table's, age-capped when written; age_s
    None). Never another record's: on a code two satellites share, the other record's pages
    are the code-mate's. Where no record covers g, one within 60 s of it stands in."""
    recs = (ctx.dr_state.get("eph") or {}).get(("W", int(prn))) or []
    near = [
        r for r in recs if r.get("t0_gpst", g) - 60 <= g <= r.get("t1_gpst", g) + 60
    ]
    covering = [r for r in near if r.get("t0_gpst", g) <= g <= r.get("t1_gpst", g)]
    rec = (covering or near or [None])[0]
    if rec is None:
        return None
    live = gw_live_pages(ctx).get(rec.get("name"))
    if live is not None:
        age = now - live[1]
        cap = getattr(ctx.args, "gw_live_pages_max_age_s", GW_LIVE_PAGES_MAX_AGE_S)
        if age <= float(cap):
            return list(live[0]), age
    if rec.get("nav_pages"):
        return list(rec["nav_pages"]), None
    return None


def dr_nav_pages(ctx):
    """Every cycle, after dr_seed: the pages of every seed that carries a wipe frame index
    follow the live store (gw_pages_for at the seed's ref_hop). Pages that arrived since the
    seed's birth or slew attach, newer pages replace, pages past the age cap drop; the frame
    index stays, it is the seed's phase bookkeeping, not the pages'. A slewed seed (every cycle)
    or a re-pinned one (every --dr-repin-s) already takes the newest pages through
    gw_nav_fields; this covers a seed held between re-births, and drops pages that aged out."""
    if getattr(ctx.args, "dr_constellation", None) != "W" or not getattr(
        ctx, "utc0_sample0", None
    ):
        return
    g0 = ctx.dr_eph_mod.gpst_of_utc(ctx.utc0_sample0)
    now = _now()
    for prn, s in list(ctx.seeds.items()):
        if "nav_frame_at_ref" not in s or "ref_hop" not in s:
            continue
        got = gw_pages_for(ctx, prn, g0 + s["ref_hop"] / ctx.args.hops_per_sec, now)
        cur = s.get("nav_pages")
        if got is None:
            if cur is not None:
                s.pop("nav_pages", None)
                _log("GW-PAGES PRN %d: pages dropped (none within the age cap)" % prn)
        elif cur is None or list(cur) != got[0]:
            s.put("gw_nav", epoch=s["ref_hop"], nav_pages=got[0])
            _log_rl(
                "gwpages-%d" % prn,
                "GW-PAGES PRN %d: pages %s (%s)"
                % (
                    prn,
                    "attached" if cur is None else "refreshed",
                    "table" if got[1] is None else "live, %.0f s old" % got[1],
                ),
                every_s=60.0,
            )


def gw_nav_fields(ctx, v, prn, ref_hop, off_chips, shipped_phase_chips=None):
    """The GuoWang data-sign wipe fields for a seed at ref_hop, or None off a GuoWang chain:
    the frame index of the phase at ref_hop (gw_nav_frame), always, and the satellite's message
    pages (gw_pages_for) when there are any. A tracker wipes only with both; dr_nav_pages
    attaches pages that arrive later. nav_phase_at_ref is for stage_push_seeds, which moves the
    frame with the trim; it is not posted."""
    if getattr(ctx.args, "dr_constellation", None) != "W" or not getattr(
        ctx, "utc0_sample0", None
    ):
        return None
    t_ref = ref_hop / ctx.args.hops_per_sec
    g0 = ctx.dr_eph_mod.gpst_of_utc(ctx.utc0_sample0)
    pages = gw_pages_for(ctx, prn, g0 + t_ref, _now())
    dt = t_ref - ctx.drp.t_eph_age
    range_m = (
        v["range_m"]
        + v.get("tropo_m", 0.0)
        + v.get("iono_m", 0.0)
        + v.get("gdv_m", 0.0)
        + v["range_rate_mps"] * dt
        + 0.5 * v.get("range_acc_mps2", 0.0) * dt * dt
    )
    frame, phase = gw_nav_frame(
        g0,
        t_ref,
        range_m,
        v["sat_clk_s"],
        off_chips,
        ctx.args.chip_rate_hz,
        shipped_phase_chips,
    )
    out = dict(nav_frame_at_ref=frame)
    if pages is not None:
        out["nav_pages"] = pages[0]
    out["nav_phase_at_ref"] = phase
    return out


def nav_symbol_fields(ctx, v, ref_hop, off_chips, shipped_phase_chips=None):
    """--dr-nav-symbols: the seed's absolute symbol index for the code period at ref_hop, the
    key under which the node holds data symbols streamed from another receiver
    (gnssNavSymbolRing.hpp): the satellite-clock transmit time over the code period, counted
    from the GPS epoch in GPST, or in BDT (GPST - 14 s) for BeiDou. One symbol per code period
    (GPS L2C CM, BeiDou B2b-I). None without the flag or before the sample clock is labelled.
    nav_phase_at_ref and nav_frame_chips are for stage_push_seeds, which moves the index with
    the trim; they are not posted."""
    from fractions import Fraction

    if not getattr(ctx.args, "dr_nav_symbols", False) or not getattr(
        ctx, "utc0_sample0", None
    ):
        return None
    t_ref = ref_hop / ctx.args.hops_per_sec
    g0 = ctx.dr_eph_mod.gpst_of_utc(ctx.utc0_sample0)
    dt = t_ref - ctx.drp.t_eph_age
    range_m = (
        v["range_m"]
        + v.get("tropo_m", 0.0)
        + v.get("iono_m", 0.0)
        + v.get("gdv_m", 0.0)
        + v["range_rate_mps"] * dt
        + 0.5 * v.get("range_acc_mps2", 0.0) * dt * dt
    )
    chips = int(ctx.code_len)
    frame, phase = gw_nav_frame(
        g0,
        t_ref,
        range_m,
        v["sat_clk_s"],
        off_chips,
        ctx.args.chip_rate_hz,
        shipped_phase_chips,
        frame_s=Fraction(chips, int(round(ctx.args.chip_rate_hz))),
        frame_chips=chips,
        scale_s=GW_NAV_BDT_MINUS_GPST_S if ctx.args.dr_constellation == "C" else 0,
        modulus_s=None,
    )
    return dict(nav_frame_at_ref=frame, nav_phase_at_ref=phase, nav_frame_chips=chips)


def dr_clock_long_chips(ctx):
    """--dr-clock-long: the whole code periods of the receiver clock beyond clk_now, for a
    chain whose long code (lc_seg periods) is longer than the period its clock is solved over.

    The clock is solved mod one code period, and the long code's segment otherwise rides the
    capture-time anchor alone. That is right where sample 0 is PPS-timed (CHORD), but an
    NTP-timed capture puts every segment off by the host clock's error: on the bladeRF, 27 ms
    put E5a's CS100 28 chips off. The clock-mod-epoch record (the NH joint fit, mod 20 ms)
    measures the clock within its epoch, and the anchor, trusted to half the epoch, picks
    which epoch. 0 with the flag off, without a record, or on a code with no long
    period."""
    if not getattr(ctx.args, "dr_clock_long", False) or ctx.lc_seg <= 1:
        return 0.0
    # No age bound: the record is a run constant, and losing it would move every seed by whole
    # code periods. A chain whose satellites are all locked and unhinted (--hint-skip-dr)
    # detects nothing, so the record can go unrefreshed for hours.
    rec = ctx.rx.clock_mod_epoch(min_epoch_s=0.0, max_age_s=None, t_now=ctx.t0)
    if rec is None or ctx.drp.clk_now is None:
        return 0.0
    ep = float(rec.extra["epoch_s"])
    t_s = ((float(rec.value) + ep / 2.0) % ep) - ep / 2.0
    k = int(round((t_s * ctx.args.chip_rate_hz - ctx.drp.clk_now) / ctx.code_len))
    _log_rl(
        "clklong",
        "dead-reckon: receiver clock %+.3f ms from '%s' (mod %.0f ms, nearest the anchor) -> "
        "seeds carry %+d whole code period(s) beyond clk_now"
        % (t_s * 1e3, rec.src, ep * 1e3, k),
        every_s=300.0,
    )
    return k * ctx.code_len


def xband_source(ctx, prn):
    """--seed-from-chain: PRN's code phase and Doppler on another chain of this process, from that
    chain's tracker records, while its fleet holds the PRN present; else None.

    For a satellite this chain cannot dead-reckon (no orbit and clock to half a chip, as
    BeiDou-3S M2-S, C58, with only a TLE) but another band tracks: same satellite, same transmit
    time and chip rate, so the physical code phase carries across mod each chain's long code,
    and the Doppler scales with the carrier. Each record's phase (trkresid.phys_chips) is
    carried to the newest record's hop at its own Doppler and the phases averaged: one record
    holds ~0.2 chips of float32 noise. Returns {"phys" (source chips at "t"), "t", "dop" (source
    Hz), "src" (its SignalDef)}."""
    src = ctx.args.seed_from_chain
    present = ctx.rx.trk(src, t_now=ctx.t0)
    if not present or prn not in present or ctx.telem_client is None:
        return None
    recs = _trkresid.telem_records(ctx.telem_client, src, [prn]).get(prn)
    if not recs:
        return None
    sd = _signals.get(src)
    L = sd.code_length * sd.long_code_segments
    hps = Fraction(ctx.args.hops_per_sec).limit_denominator(10 ** 6)
    sgn = ctx.args.code_doppler_sign
    h_ref = max(r[0] for r in recs)
    t_ref = h_ref / float(hps)
    phases = []
    for hop, cp, dop in recs:
        ph = _trkresid.phys_chips(
            cp, dop, hop, hps, sd.chip_rate_hz, sd.carrier_hz, L, sgn
        )
        dt = t_ref - hop / float(hps)
        phases.append(ph + dt * sd.chip_rate_hz * (1.0 + sgn * dop / sd.carrier_hz))
    ref = phases[0]
    phys = (ref + statistics.fmean(_trkresid.wrap(p - ref, L) for p in phases)) % L
    dop = statistics.fmean(r[2] for r in recs if r[0] == h_ref)
    return {"phys": phys, "t": t_ref, "dop": dop, "src": sd}


def xband_phys(ctx, xs, t, drate):
    """xband_source's phase carried to capture time t (this chain's Doppler rate drate) and taken
    mod this chain's long code."""
    sd, sgn = xs["src"], ctx.args.code_doppler_sign
    dt = t - xs["t"]
    adv = dt * sd.chip_rate_hz * (1.0 + sgn * xs["dop"] / sd.carrier_hz)
    acc = 0.5 * sgn * sd.chip_rate_hz * drate / ctx.args.carrier_hz * dt * dt
    return (xs["phys"] + adv + acc) % ctx.drp.mod


def dr_seed(ctx):
    """Birth, re-pin or slew the seed of every visible satellite this chain dead-reckons, and drop
    model-owned seeds that have set or whose satellite lacks the signal. Computes ctx.drp.clk_now.
    Does nothing until the receiver clock exists (a prime counts), and seeds nothing while
    stage_dead_reckon withholds seeding on the prime (drp.hold).

    Every term must name its epoch. The phase and its ref_hop label are built at the forecast epoch
    t_fc_abs, the ephemeris at the hop-axis now of the cycle (t_eph_age, dr_eph_epoch), and
    cp_predicted propagates range from that epoch; mixing the F-engine axis with wall time puts a
    per-satellite error of range rate x lag into the seed.

    A re-birth re-bases the seed while the C++ fleet trim still carries chips accumulated against
    the old seed, so the tap moves and the trim rebuilds; birth_steps lets D3 attribute the
    resulting trim wipe."""
    if ctx.dr_state["clk"] is not None:
        ctx.drp.clk_now = (
            ctx.dr_state["clk"]
            + ctx.drp.drift * (ctx.drp.now_w - ctx.dr_state["clk_t"])
        ) % ctx.code_len
        # On a chain with `joint-consume: clk`, dr_joint_clk moves clk_now (dr_state's clock
        # propagated at the drift) onto the joint clock for this pass only, unless its gates
        # refuse the joint clock.
        if "clk" in ctx.joint_consume:
            dr_joint_clk(ctx)
        # DRCLK is the clock the seeds consume, on every chain: the 'dead-reckon clock' line
        # (stage_dead_reckon) logs only on a chain with offsets of its own. Logged after the
        # joint-clock adoption, while JOINT-CLK keeps the legacy median visible. It is the clk_now
        # term of commanded = cp_predicted + clk_now + b_sat + trim (the BSAT and DLL lines carry
        # the other two; on a chain whose slew drives a satellite from the tracker-fed joint
        # state, --joint-source trk, its b_i replaces b_sat).
        _log_rl(
            "drclk",
            "DRCLK clk_now %.3f chips drift %+.4f chips/s (la %+.4f ppm)"
            % (ctx.drp.clk_now, ctx.drp.drift, ctx.drp.la * 1e6),
            every_s=30.0,
        )
        # SEED-OFFSET summary: the joint offset against the legacy one (clk_now + b_sat) for every
        # satellite of this constellation in the joint state, every 30 s, outside the seeding loop.
        # The loop skips detected satellites (model-primary ones aside) and the joint state holds
        # only detected ones, so a comparison inside the loop would see almost none.
        _jr3, _w3, _tag3 = joint_read(ctx)
        # The joint is in reference chips (Receiver.joint_unit): the comparison is made in ours,
        # through the clock consumer's conversion and window, the only one both offsets are
        # defined in; at drp.mod a clock on the other side of a code wrap reads a whole period.
        # The unit is that of the state _jr3 is (joint_read).
        _u3 = ctx.rx.joint_unit(_w3) if _jr3 is not None else None
        if _u3 is not None and ctx.drp.now_w >= ctx.dr_state.get("jslew_log_next", 0.0):
            ctx.dr_state["jslew_log_next"] = ctx.drp.now_w + 30.0
            _r3 = ctx.args.chip_rate_hz / _u3[0]
            _cmp = []
            for (_ct, _p) in list(_jr3._idx):
                if _ct != ctx.drp.tag:
                    continue
                _lo = ctx.drp.clk_now + ctx.bsat.get(_p, ctx.drp.now_w)
                _jo = _jr3.predicted((_ct, _p))
                _dd = ctx.rx.joint_clk_delta(
                    _jo, _u3[0], _u3[1], _lo, ctx.args.chip_rate_hz, ctx.code_len
                )[0]
                _cmp.append((_p, _dd, (_jr3.sigma((_ct, _p)) or 0.0) * _r3))
            if _cmp:
                _cmp.sort(key=lambda x: -abs(x[1]))
                _log(
                    "SEED-OFFSET%s %s: joint-vs-legacy over %d sat(s), "
                    "median %+.3f chips | %s"
                    % (
                        _tag3,
                        ctx.band_id,
                        len(_cmp),
                        sorted(abs(c[1]) for c in _cmp)[len(_cmp) // 2],
                        " ".join("PRN%d %+.2f(s%.2f)" % c for c in _cmp[:6]),
                    )
                )
        xb_prns = getattr(ctx.args, "seed_from_prns", None) or ()
        for (ctag, prn), v in sorted(ctx.drp.pd.items()):
            # Signal capability first (--dr-min-prn, --signal-capability): the model predicts a code
            # phase for a signal the satellite does not broadcast, and seeding it would despread
            # noise.
            if prn < ctx.dr_min_prn:
                continue
            if ctx.capable is not None and prn not in ctx.capable:
                continue  # its block does not broadcast this signal
            # --hint-skip-dr hands a locked search seed to the model once the search stops hinting
            # it and its last detection has expired: the hold is released, and from here the seed
            # is slewed, as on a chain with no search. A detection hands it back (the loop at the
            # end of stage_dead_reckon).
            if (
                ctag == ctx.drp.tag
                and v["el"] >= ctx.args.mask_deg + 0.5
                and prn in ctx.seeds
                and prn not in ctx.dr_state["seeded"]
                and prn not in ctx.best
                and prn not in ctx.probe_set
                and dr_owns_unhinted(ctx, prn)
            ):
                ctx.dr_state["seeded"].add(prn)
                ctx.cp_held.discard(prn)
                _log(
                    "dead-reckon HANDOVER PRN %d: locked and no longer hinted -- the model "
                    "owns its seed (slewed)" % prn
                )
            # Seed above the mask + 0.5 deg, drop below the mask (the drop loop below): without the
            # hysteresis a satellite riding the mask flickers drop/reseed. A model-primary PRN stays
            # dead-reckon-owned while the search detects it, and is not skipped as untrusted:
            # dr_untrusted judges the legacy model (solved clock, no b_sat), while a flipped seed is
            # the joint model's and MINNOV referees it, so honouring the flag would leave it
            # seedless (its detections never re-anchor it). A flipped PRN is never in cp_held: the
            # flip's ENTER discards the hold.
            if (
                ctag != ctx.drp.tag
                or v["el"] < ctx.args.mask_deg + 0.5
                or (prn in ctx.best and prn not in ctx.mp_flipped)
                or prn in ctx.probe_set
                or prn in ctx.cp_held
                or (
                    prn in ctx.dr_untrusted
                    and prn not in ctx.mp_flipped
                    and prn not in xb_prns
                )
                # a clock known only to more than half a chip (a GuoWang TLE record's library
                # theta, clk_sigma_s): the search seeds it, or nothing does, unless another
                # chain's track does (--seed-from-chain)
                or (
                    v.get("clk_sigma_s", 0.0) * ctx.args.chip_rate_hz > 0.5
                    and prn not in xb_prns
                )
            ):  # not this chain's to dead-reckon
                continue
            if prn in ctx.seeds and prn not in ctx.dr_state["seeded"]:
                continue  # search-anchored seed: not ours to touch
            # --seed-from-chain: the phase and Doppler come from the other chain's track instead
            # of the model; while that chain does not hold the PRN, its seed coasts untouched.
            _xs = None
            if prn in xb_prns:
                _xs = xband_source(ctx, prn)
                if _xs is None:
                    continue
            # A locked dead-reckoned satellite on a chain with no search, or a model-primary PRN,
            # gets a slewed refresh rather than a hold or a re-pin. Held, its prompt drifts out of
            # the +-1-chip window in minutes, since the model's residual code rate is not in the
            # seed; re-pinned from clk_now, every refresh injects the clock's ~1-chip jitter as a
            # code-phase step. The slew keeps continuity and still follows the model (the slew block
            # below). Search-fed chains keep the plain hold: their DLL owns the code and their
            # search the Doppler.
            #
            # Locked means sig_of >= lock_snr, or _held, which does not depend on the deep fold:
            # fleet q >= lock_q (the metric lock is judged on elsewhere; 0 disables it) or prompt
            # power >= lock_prompt_hold x the noise probes' median. sig_of follows the fold's
            # certification, which flickers on a satellite the despread holds; judged unlocked, that
            # satellite is re-pinned, and the re-birth can step its seed outside the +-1-chip
            # correlation triangle, losing the lock the gate exists to protect.
            _q_locked = (
                ctx.args.lock_q > 0.0 and ctx.hold.q.get(prn, 0.0) >= ctx.args.lock_q
            )
            _held = (
                _q_locked or ctx.hold.prev.get(prn, 0.0) >= ctx.args.lock_prompt_hold
            )
            if _held and ctx.sig_of(ctx.status.get(prn, {})) < ctx.args.lock_snr:
                _log_rl(
                    "hold-prompt",
                    "HOLD-BY-PROMPT: PRN %d held through a deep-fold dropout "
                    "(prompt %.1fx noise, sig %.1f < %.1f) -- no re-pin"
                    % (
                        prn,
                        ctx.hold.prev.get(prn, 0.0),
                        ctx.sig_of(ctx.status.get(prn, {})),
                        ctx.args.lock_snr,
                    ),
                    every_s=60.0,
                )
            _slew = (
                prn in ctx.seeds
                and seeds_are_model_owned(ctx, prn)
                and prn in ctx.dr_state["seeded"]
                and (ctx.sig_of(ctx.status.get(prn, {})) >= ctx.args.lock_snr or _held)
            )
            if (
                not _slew
                and prn in ctx.seeds
                and (ctx.sig_of(ctx.status.get(prn, {})) >= ctx.args.lock_snr or _held)
            ):
                continue  # locked and not slewed: the DLL owns the residual
            if (
                not _slew
                and prn in ctx.dr_state["seeded"]
                and ctx.drp.now_w - ctx.dr_state["pin"].get(prn, 0.0)
                < ctx.args.dr_repin_s
            ):
                continue
            # Doppler and its rate come from the model's range rate (BRDC, or the decoded fallback),
            # never the TLE almanac, whose BeiDou PRN mapping is wrong for some satellites. The
            # clock-frequency bias is a receiver constant, common to every model.
            v2 = ctx.drp.pd2.get((ctag, prn))
            f_sat = prn_carrier_hz(ctx.args, prn)  # FDMA: the satellite's own carrier
            dop_geo = -v["range_rate_mps"] / ctx.dr_eph_mod.C_LIGHT * f_sat
            dop_seed = (
                ctx.args.doppler_sign * dop_geo + ctx.cb.seed
            )  # the seed-side bias, not the hint EMA
            # One epoch, the Doppler included: dop_geo is the model at the cycle's hop-axis epoch
            # (dr_eph_epoch), but the seed is labelled at the forecast hop (--dr-forecast-lead-s
            # ahead), and the tracker propagates the Doppler from ref_hop at doppler_rate, so an
            # unforecast Doppler runs the replica lead x drate off the sky for the whole seed. It
            # is forecast to the label once drate is known (below).
            #
            # drate is the centred difference of range rate between pd0 and pd2, 2 s either side of
            # that epoch (a 4 s span); when pd0 lacks the satellite, the forward difference over
            # the 2 s from it to pd2. Each divisor must match its span: a halved drate leaks into
            # the seed as a ramp, and drate has one sign on every satellite (Doppler falls through
            # a pass), so the ramps add up to what looks like a constellation-common drift.
            drate = 0.0
            v0 = (ctx.dr_state.get("pd0") or {}).get((ctag, prn))
            if v2 is not None and v0 is not None:
                drate = (
                    ctx.args.doppler_sign
                    * (-(v2["range_rate_mps"] - v0["range_rate_mps"]) / 4.0)
                    / ctx.dr_eph_mod.C_LIGHT
                    * f_sat
                )
            elif v2 is not None:
                drate = (
                    ctx.args.doppler_sign
                    * (-(v2["range_rate_mps"] - v["range_rate_mps"]) / 2.0)
                    / ctx.dr_eph_mod.C_LIGHT
                    * f_sat
                )
            dop_seed += drate * (ctx.drp.t_fc_abs - ctx.drp.t_now_abs)
            if _xs is not None:
                f_ratio = ctx.args.carrier_hz / _xs["src"].carrier_hz
                dop_seed = _xs["dop"] * f_ratio + drate * (ctx.drp.t_fc_abs - _xs["t"])
            # cp0, the seed currency: the model's physical code phase plus _off at the forecast
            # epoch, back-referenced to sample 0 (removing the nominal advance and the code-Doppler
            # drift: the inverse of cp_loc in stage_dead_reckon).
            #
            # _off = clk_now + b_sat. b_sat (SatBiasFilter, from the fleet tau fit) is the
            # per-satellite slow path bias: iono, tropo, broadcast orbit and clock. tau is sky minus
            # replica, so the replica moves by +b to meet the sky; b_sat is 0 until measured, and
            # once stale. _off is the one definition of what to add to the pure model for this
            # satellite, shared by cp0 (birth, re-pin) and the slew target _model so the two cannot
            # disagree. The joint `slew` consumer corrects it here, so the correction reaches births
            # and re-pins as well: only detector-less chains and model-primary PRNs slew, while the
            # joint state holds only satellites some chain detects.
            if ctx.drp.hold:
                continue  # withheld: the clock is still the prime (stage_dead_reckon)
            _long = dr_clock_long_chips(ctx)
            _leg_off = ctx.drp.clk_now + _long + ctx.bsat.get(prn, ctx.drp.now_w)
            _off = _leg_off
            _jr3, _w3, _tag3 = joint_read(ctx)
            # The joint is in reference chips (Receiver.joint_unit), converted into ours below as
            # in dr_joint_clk; the unit is that of the state _jr3 is (joint_read).
            _trk3 = _w3 == TRK_STATE
            _u3 = ctx.rx.joint_unit(_w3) if _jr3 is not None else None
            _joff = (
                _jr3.predicted((ctx.drp.tag, prn))
                if (_u3 is not None and (ctx.drp.tag, prn) in _jr3._idx)
                else None
            )
            # What the joint correction is applied to. On the search-fed state, the legacy
            # offset. On the tracker-fed one, when this chain's slew consumes it, the clock
            # alone (docs 6.3 step 3: the SatBiasFilter stops feeding seeds): the joint row
            # carries this satellite's b_i, so an adopted offset is clk_now plus the wrapped
            # (clk + b_i - clk_now), with no b_sat in it, and b_sat cannot move the seed through
            # the bound either. A satellite the state does not hold, or one refused, keeps the
            # legacy offset (b_sat included), as on the search-fed state. Both keep the clock's
            # whole long-code periods (--dr-clock-long): the joint offset is defined only within
            # one code period.
            _drv3 = _trk3 and "slew" in ctx.joint_consume
            _base3 = ctx.drp.clk_now + _long if _drv3 else _leg_off
            # A seed rides clk + b_i only while b_i is settled (trk_unsettled); otherwise the
            # satellite keeps the legacy offset, as if the state did not hold it.
            _uns3 = (
                trk_unsettled(_jr3, (ctx.drp.tag, prn), ctx.drp.t_now_abs, ctx.args)
                if (_drv3 and _joff is not None)
                else None
            )
            if _uns3 is not None:
                _log_rl(
                    "jslew-%d" % prn,
                    "SEED-OFFSET[trk] PRN %d (%s): b not settled (%s) -> legacy %+.3f chips "
                    "(clock + SatBiasFilter)"
                    % (prn, "slew" if _slew else "cp0", _uns3, _leg_off),
                    every_s=60.0,
                )
                _joff = None
            if _joff is not None:
                # Apply the joint offset as a wrapped delta on the legacy offset, never in its
                # place. The two agree only modulo the window Receiver.joint_clk_delta wraps in (the
                # shorter code), while the seed lives mod drp.mod (lc_seg code periods):
                # substituting _joff could move the seed by whole code periods, and a difference
                # wrapped at drp.mod would read a whole code period of disagreement on every
                # satellite whenever clk_now wraps, refusing the joint offset there. So the joint
                # contributes only the small correction it measures, and the legacy offset keeps
                # which long-code period the seed is in.
                #
                # At another chip rate the joint is converted into our chips; the bound is tested in
                # the joint's chips, the same time on every chain, as in dr_joint_clk. At the
                # joint's rate this is the same-rate arithmetic bit for bit, and the line carries no
                # bracket.
                _r3 = ctx.args.chip_rate_hz / _u3[0]
                _d3, _d3j = ctx.rx.joint_clk_delta(
                    _joff, _u3[0], _u3[1], _base3, ctx.args.chip_rate_hz, ctx.code_len
                )
                _ok3 = abs(_d3j) <= ctx.args.joint_slew_max_chips
                _s3 = _jr3.sigma((ctx.drp.tag, prn)) or 0.0
                _log_rl(
                    "jslew-%d" % prn,
                    "SEED-OFFSET%s PRN %d (%s): joint %+.3f vs legacy %+.3f "
                    "chips (diff%s %+.3f mod %g, sigma %.3f)%s%s"
                    % (
                        _tag3,
                        prn,
                        "slew" if _slew else "cp0",
                        _joff * _r3,
                        _leg_off,
                        " vs clk" if _drv3 else "",
                        _d3,
                        min(_u3[1] * _r3, ctx.code_len),
                        _s3 * _r3,
                        ""
                        if _r3 == 1.0
                        else " [x%.4f: diff %+.3f sigma %.3f in %.3f-Mcps chips, the"
                        " bound's unit]" % (_r3, _d3j, _s3, _u3[0] / 1e6),
                        ""
                        if _ok3
                        else "  REFUSED (> %.1f chips)" % ctx.args.joint_slew_max_chips,
                    ),
                    every_s=60.0,
                )
                if "slew" in ctx.joint_consume and _ok3:
                    _off = _base3 + _d3
            if _xs is not None:
                _phys_fc = xband_phys(ctx, _xs, ctx.drp.t_fc_abs, drate)
            else:
                _phys_fc = ctx.cp_predicted(v, ctx.drp.t_fc_abs) + _off
            cp0 = (
                _phys_fc
                - ctx.drp.t_fc_abs
                * ctx.args.chip_rate_hz
                * (1.0 + ctx.args.code_doppler_sign * dop_seed / ctx.args.carrier_hz)
            ) % ctx.drp.mod
            if _slew:
                # _held: where the tracker's propagation puts this seed at hop h1 (held_phase: its
                # code_phase_at_ref_chips when it carries one, as propagate_seed prefers, else
                # dr_seed_phys, the exact inverse of the seed currency plus the tracker's
                # extrapolation; the selftest checks the round trip). _model is the sum cp0 uses,
                # before back-referencing.
                #
                # Both at t_h = h1/hps, the rounded hop's time, never the unrounded t_fc_abs: the
                # code advances ~52.4 chips per hop at 10.23 Mcps, so the sub-hop rounding alone
                # would put up to +-26 chips between them, common to every satellite. A birth may
                # build its phase at an unrounded t under the rounded ref_hop because the same t
                # builds the back-reference, so the skew cancels in the tracker to first order; a
                # difference of two epochs has no such cancellation.
                h1 = int(round(ctx.drp.t_fc_abs * ctx.args.hops_per_sec))
                t_h = h1 / ctx.args.hops_per_sec
                _held = held_phase(
                    ctx.seeds[prn],
                    h1,
                    ctx.args.hops_per_sec,
                    ctx.args.chip_rate_hz,
                    ctx.args.carrier_hz,
                    ctx.args.code_doppler_sign,
                    ctx.drp.mod,
                )
                # _off as computed above, so this target and the birth phase cannot disagree.
                if _xs is not None:
                    _model = xband_phys(ctx, _xs, t_h, drate)
                else:
                    _model = (ctx.cp_predicted(v, t_h) + _off) % ctx.drp.mod
                _dcp = (
                    (_model - _held + ctx.drp.mod / 2.0) % ctx.drp.mod
                ) - ctx.drp.mod / 2.0
                # The cap makes the slew a rate-limited integrator: a seed several chips from its
                # model closes at slew_cap per pass, and while the step sits on the cap it does not
                # depend on the target, so moving the target (the joint `slew` consumer) does not
                # show in the seed. The SLEW line prints model-held beside the step.
                _cap = ctx.drp.slew_cap
                _step = max(-_cap, min(_cap, ctx.drp.slew_k * _dcp))
                # Re-anchor at h1 with the fresh model Doppler and rate (removing the dt^2
                # linearization error a held seed accumulates) but at the held phase plus the
                # bounded step, never at the model's phase, which carries the clock's jitter. The
                # DLL trim stays: same trajectory, later epoch, so its residual still holds.
                ctx.seeds[prn] = Seed.born(
                    "dr_slew",
                    epoch=h1,
                    doppler_hz=dop_seed,
                    code_phase_chips=dr_cp0(
                        _held + _step,
                        t_h,
                        dop_seed,
                        ctx.args.chip_rate_hz,
                        ctx.args.carrier_hz,
                        ctx.args.code_doppler_sign,
                        ctx.drp.mod,
                    ),
                    code_phase_rate=cp_rate_from_code_bias(
                        ctx.drp.la, ctx.args.hops_per_sec, ctx.args.chip_rate_hz,
                    ),
                    ref_hop=h1,
                    doppler_rate_hz_s=drate,
                )
                # --seed-phase-transport: also ship the phase at ref_hop. propagate_seed prefers it,
                # and it has no sample-0 lever, so a later Doppler edit cannot desynchronise the
                # pair. code_phase_chips is still sent, for a tracker that ignores the field.
                if ctx.args.seed_phase_transport:
                    ctx.seeds[prn].put(
                        "phase_xport",
                        epoch=h1,
                        code_phase_at_ref_chips=seed_phase_at_ref(
                            _held + _step,
                            dop_seed,
                            ctx.args.chip_rate_hz,
                            ctx.args.hops_per_sec,
                            ctx.args.carrier_hz,
                            ctx.args.code_doppler_sign,
                            ctx.drp.mod,
                        ),
                    )
                _nav = gw_nav_fields(
                    ctx, v, prn, h1, _off, (_held + _step) % ctx.drp.mod
                ) or nav_symbol_fields(ctx, v, h1, _off, (_held + _step) % ctx.drp.mod)
                if _nav:
                    ctx.seeds[prn].put("gw_nav", epoch=h1, **_nav)
                ctx.dr_state["pin"][prn] = ctx.drp.now_w
                # The gap left to close, on the cycle clock, for the trim loops' slew hold
                # (trimarm.slewing counts only a recent entry: a PRN that leaves dead reckoning
                # stops refreshing it).
                ctx.dr_state.setdefault("slew_gap", {})[prn] = (ctx.t0, _dcp - _step)
                _log_rl(
                    "drslew-%d" % prn,
                    "dead-reckon SLEW PRN %d: model-held %+.3f chips, "
                    "step %+.3f (cap %.2f), dop %+.0f rate %+.2f"
                    % (prn, _dcp, _step, _cap, dop_seed, drate),
                    every_s=120.0,
                )
                continue
            if prn not in ctx.seeds:
                _log(
                    "dead-reckon SEED PRN %d (elev %.0f, cp0 %.1f, dop %+.0f,"
                    " rate %+.2f)%s"
                    % (
                        prn,
                        v["el"],
                        cp0,
                        dop_seed,
                        drate,
                        " from %s's track" % ctx.args.seed_from_chain if _xs else "",
                    )
                )
            ctx.dls.trim.pop(prn, None)  # that trim was built against the old anchor
            ctx.dls.last.pop(prn, None)
            ctx.dr_state.get("slew_gap", {}).pop(prn, None)  # born on the model: no gap
            _rh_birth = int(round(ctx.drp.t_fc_abs * ctx.args.hops_per_sec))
            _pv = ctx.seeds.get(prn)
            if _pv is not None and "ref_hop" in _pv:
                # A re-birth: D3 calls a trim wipe within its rebase window of this stamp a
                # REBASE-WIPE, otherwise a BARE-WIPE (slew transfer or other).
                ctx.birth_steps[prn] = ctx.t0
            ctx.seeds[prn] = Seed.born(
                "dr_birth",
                epoch=_rh_birth,
                doppler_hz=dop_seed,
                code_phase_chips=cp0,
                code_phase_rate=cp_rate_from_code_bias(
                    ctx.drp.la, ctx.args.hops_per_sec, ctx.args.chip_rate_hz,
                ),
                ref_hop=_rh_birth,
                doppler_rate_hz_s=drate,
            )
            _nav = gw_nav_fields(ctx, v, prn, _rh_birth, _off) or nav_symbol_fields(
                ctx, v, _rh_birth, _off
            )
            if _nav:
                ctx.seeds[prn].put("gw_nav", epoch=_rh_birth, **_nav)
            # Birth and re-pin arm: the shipped phase is the model's at the labelled hop
            # _rh_birth, not at t_fc_abs. Without --dr-forecast-lead-s, t_fc_abs is not a whole
            # hop, and the phase at t_fc_abs is up to half a hop (~26 chips at 10.23 Mcps) from
            # the phase at its label (the same hazard as t_h in the slew arm). cp0 does not need
            # this: it is back-referenced through the t it was built at.
            if ctx.args.seed_phase_transport:
                _t_birth = _rh_birth / ctx.args.hops_per_sec
                if _xs is not None:
                    _phys_birth = xband_phys(ctx, _xs, _t_birth, drate)
                else:
                    _phys_birth = (ctx.cp_predicted(v, _t_birth) + _off) % ctx.drp.mod
                ctx.seeds[prn].put(
                    "phase_xport",
                    epoch=_rh_birth,
                    code_phase_at_ref_chips=seed_phase_at_ref(
                        _phys_birth,
                        dop_seed,
                        ctx.args.chip_rate_hz,
                        ctx.args.hops_per_sec,
                        ctx.args.carrier_hz,
                        ctx.args.code_doppler_sign,
                        ctx.drp.mod,
                    ),
                )
            ctx.dr_state["seeded"].add(prn)
            ctx.dr_state["pin"][prn] = ctx.drp.now_w
        # Model-owned seeds drop here, on the model's elevation (stage_coast_drop exempts them from
        # the TLE up-set) or on signal capability.
        for prn in list(ctx.dr_state["seeded"]):
            v = ctx.drp.pd.get((ctx.drp.tag, prn))
            if prn < ctx.dr_min_prn or (
                ctx.capable is not None and prn not in ctx.capable
            ):
                _log("dead-reckon drop PRN %d (does not broadcast this signal)" % prn)
                ctx.seeds.pop(prn, None)
                ctx.hold.low_hits.pop(prn, None)
            elif v is None or v["el"] < ctx.args.mask_deg:
                _log("dead-reckon drop PRN %d (set below BRDC horizon)" % prn)
                ctx.seeds.pop(prn, None)
                ctx.hold.low_hits.pop(prn, None)


# The seeding ephemeris reloads every 15 min, on the sky's cadence: a broadcast record is valid for
# 4 h from its toe, and the hourly station merge adds records late (BeiDou's more than an hour after
# toe), so on a slow reload an in-view satellite's newest record can expire first and its seed and
# transit-sky row vanish until the next reload, a whole constellation at once. fetch_brdc returns
# the cached merge and refreshes it in the background, so a reload is a parse. The DCB table reloads
# every 2 h: it is a daily product, and fetch_dcb's walk back to the newest day costs an HTTPS 404
# for every day younger than the product's latency.
_DR_EPH_REFRESH_S = 900.0
_DR_DCB_REFRESH_S = 7200.0

# Every chain's reload parses the same cached files; parsing them once per process for all of them
# keeps thirteen parallel parses (~30 CPU-s within a few seconds) from starving the telemetry fold.
_DR_NAV_LOCK = threading.Lock()
_DR_NAV = {"key": None, "eph": None}


def _dr_parse_nav(mod, paths):
    """mod.parse_rinex_nav(paths), shared by every chain while the files are unchanged. The result
    is read-only to its users."""
    key = [id(mod)]
    for p in paths if isinstance(paths, (list, tuple)) else [paths]:
        try:
            st = os.stat(p)
            key.append((p, st.st_mtime_ns, st.st_size))
        except OSError:
            key.append((p, None, None))
    key = tuple(key)
    with _DR_NAV_LOCK:
        if _DR_NAV["key"] != key:
            _DR_NAV["eph"] = mod.parse_rinex_nav(paths)
            _DR_NAV["key"] = key
        return _DR_NAV["eph"]


def _dr_reload(ctx, first, with_dcb=True):
    """Fetch and parse the dead-reckon ephemeris (and, when `with_dcb`, the DCB table): the slow
    half of a reload. It touches no ctx state, so it can run on the dr-reload thread (every reload
    but the first). Returns the result dict _dr_apply_reload takes; `first` (no ephemeris yet) makes
    fetch_brdc block on the network."""
    res = {
        "eph": None,
        "dcb": None,
        "has_dcb": False,
        "iono": None,
        "error": None,
        "t0": time.time(),
    }
    try:
        if ctx.args.dr_constellation in TLE_SYS:
            # GuoWang, CentiSpace: the almanac's table store (sky.gw_refresh); no BRDC, DCB or
            # Klobuchar.
            res["eph"] = ctx.brdc_alm["eph"]
            return res
        _paths = ctx.dr_eph_mod.fetch_brdc(block=first)
        res["eph"] = _dr_parse_nav(ctx.dr_eph_mod, _paths)
        # Klobuchar coefficients from the nav headers (GPSA/GPSB), when a cached file carries
        # them; the merged daily product often does not. None means --iono klobuchar runs
        # with no model, logged by _dr_apply_reload.
        if getattr(ctx.args, "iono", "none") == "klobuchar":
            import gnss_atmos as _atm

            # {"alpha","beta","src","age_days"}; a pinned replay (GNSS_BRDC_DIR) must not read
            # or refresh the live cache, so its only source is the pinned files.
            res["iono"] = _atm.iono_params(
                _paths, cache_dir="" if os.environ.get("GNSS_BRDC_DIR") else None
            )
        # Measured code biases (DCB), on their own slower cadence (_DR_DCB_REFRESH_S): a daily
        # product with ~5 days of latency, biases stable over weeks. Optional: with no token or no
        # network dcb is None and group_delay_s uses the broadcast term.
        if ctx.args.dcb_bias and with_dcb:
            try:
                import gnss_dcb as _dcbm

                _st = {}
                _p = _dcbm.fetch_dcb(status=_st)
                _t = _dcbm.parse_dcb(_p)
                res["dcb"], res["has_dcb"] = (_t or None), True
                # Warn on the product's age, not only its absence: once the credential stops
                # working, fetch_dcb serves the newest cached file for up to 14 days, so absence is
                # the late symptom (dcb_max_age_days).
                _age = _st.get("age_days")
                _texp = _st.get("token_expiry_days")
                _why = None
                if not _t:
                    _why = {
                        "no-token": "no Earthdata token configured "
                        "(~/.cache/kotekan_gps/.earthdata_token)",
                        "auth-rejected": "the Earthdata token was REJECTED "
                        "(HTTP %s) -- it has expired or been "
                        "revoked" % _st.get("http"),
                        "unreachable": "no product reachable and none cached "
                        "in the walk-back window",
                    }.get(_st.get("reason"), "no product (%s)" % _st.get("reason"))
                elif (
                    ctx.args.dcb_max_age_days > 0.0
                    and _age is not None
                    and _age > ctx.args.dcb_max_age_days
                ):
                    _why = (
                        "the product in use is %.1f days old (bar %.1f) -- the "
                        "fetch has stopped working and the cache is carrying "
                        "it" % (_age, ctx.args.dcb_max_age_days)
                    )
                if _why:
                    # An old product is warn-only (dcb_max_age_days): its table is installed.
                    _log(
                        "DCB: %s. %s %s"
                        % (
                            _why,
                            "The cached measured biases stay in use (warn-only) until "
                            "fetch_dcb stops serving them; then the broadcast term takes "
                            "over."
                            if _t
                            else "Falling back to the broadcast group delay per satellite "
                            "-- the per-sat bias spread is gone, and for BeiDou B2a there "
                            "is no broadcast term at all.",
                            "Token expires in %.1f days." % _texp
                            if _texp is not None
                            else "Token expiry unknown (not a JWT).",
                        )
                    )
                else:
                    _n = sum(1 for k in _t if k[0] == ctx.args.dr_constellation)
                    _log(
                        "dead-reckon: DCB loaded (%s, product %s; %d sats this "
                        "constellation) -- measured code biases override the "
                        "broadcast TGD/BGD per satellite%s"
                        % (
                            os.path.basename(_p or "?"),
                            "%.1f d old" % _age if _age is not None else "age ?",
                            _n,
                            ""
                            if _texp is None or _texp > 14.0
                            else "; token expires in %.1f days" % _texp,
                        )
                    )
            except Exception as _de:
                res["dcb"], res["has_dcb"] = None, True
                _log("dead-reckon: DCB load failed (%s); broadcast term only" % _de)
    except Exception as e:
        res["error"] = str(e)
    return res


def _dr_apply_reload(ctx, res):
    """Swap a finished reload into dr_state, from stage_dead_reckon before the predict. A failed
    reload keeps the current ephemeris and schedules the next attempt 10 min out (the first load,
    with no ephemeris yet, is retried every pass instead).

    The reload runs off the pass because the parse and the DCB walk-back take seconds, and a pass
    stalled that long holds up the telemetry fold: windows older than the telemetry ring's depth are
    evicted unfolded, which breaks the fleet-ADR arcs. Nothing here re-seeds: dr_seed reads the new
    model the same way it read the old one."""
    # Exact, never `% ctx.drp.t_code`: the double period's error times 1.5e10 periods is tens of
    # nanoseconds, and differs between code periods (t_mod_code). Set whether or not the reload
    # succeeded: the decoded-orbit fallback models from it too.
    ctx.dr_state["t0m"] = t_mod_code(
        ctx.dr_eph_mod.gpst_of_utc(ctx.utc0_sample0),
        ctx.lc_seg,
        ctx.code_len,
        ctx.args.chip_rate_hz,
    )
    if res["error"]:
        _log(
            "dead-reckon: BRDC unavailable (%s); %s"
            % (
                res["error"],
                "no ephemeris yet, retrying every pass"
                if ctx.dr_state.get("eph") is None
                else "retry in 10 min",
            )
        )
        ctx.dr_state["eph_t"] = ctx.drp.now_w - _DR_EPH_REFRESH_S + 600.0
        return
    ctx.dr_state["eph"] = res["eph"]
    ctx.dr_state["eph_t"] = ctx.drp.now_w
    if res["has_dcb"]:
        ctx.dr_state["dcb"] = res["dcb"]
        ctx.dr_state["dcb_t"] = ctx.drp.now_w
    if getattr(ctx.args, "iono", "none") == "klobuchar":
        ctx.dr_state["iono"] = res.get("iono")
        _io = res.get("iono")
        if not _io:
            _log_rl(
                "iono-none",
                "dead-reckon: --iono klobuchar but no GPSA/GPSB in the cached nav headers "
                "and no cached set; no ionosphere in the model until a file carries them",
                every_s=3600.0,
            )
        elif _io["age_days"] > 14.0:
            _log_rl(
                "iono-stale",
                "dead-reckon: Klobuchar coefficients from %s, %.0f days old (no cached nav "
                "header carries a newer set)" % (_io["src"], _io["age_days"]),
                every_s=3600.0,
            )
    if ctx.args.dr_constellation in TLE_SYS:
        _log(
            "dead-reckon: %s table loaded (%d prns)"
            % (ctx.args.dr_constellation, len(res["eph"]))
        )
        return
    _log(
        "dead-reckon: BRDC loaded (%d sats) -- %.1f s of fetch+parse, off the pass"
        % (len(res["eph"]), time.time() - res["t0"])
    )


def dr_eph_epoch(ctx):
    """The epoch the ephemeris is evaluated at, as (t_eph_age, UTC seconds): the hop-axis "now"
    (drp.t_now_abs, which under --dr-fengine-axis is the F-engine hop counter interpolated by
    wall ELAPSED seconds only) placed on UTC through utc0_sample0, the F-engine's own time of
    sample 0. No wall-clock reading enters a radiometric number (#208). cp_predicted carries the
    range from this epoch to a measurement's own hop with range_rate, and the label and the
    evaluation share one t, so the gather/serve lag the hop axis trails the sky by cancels; the
    wall-based form this replaced evaluated at now_w and labelled now_w - utc0_sample0, which
    under --dr-fengine-axis is a different clock from every label by exactly that lag. Without
    --dr-fengine-axis t_now_abs is now_w - utc0_sample0 and the two forms agree."""
    t_age = ctx.drp.t_now_abs
    return t_age, ctx.utc0_sample0 + t_age


def gw_handover(ctx):
    """Clear a GuoWang code's per-satellite state when the table hands the code to another
    satellite. A code is shared by satellites of one plane that are never in view together, so
    what is keyed by PRN (b_sat, the joint states' rows, the KCOH rate, the model-untrusted
    flag, the search's escape count) describes the satellite that flew the code last. The
    satellite is the name of the table record covering now."""
    g = ctx.dr_eph_mod.gpst_of_utc(dr_eph_epoch(ctx)[1])
    names = ctx.dr_state.setdefault("gw_name", {})
    for (c, prn), recs in (ctx.dr_state.get("eph") or {}).items():
        if c not in TLE_SYS:
            continue
        name = None
        for r in recs:
            if r.get("t0_gpst", g) <= g <= r.get("t1_gpst", g):
                name = r.get("name")
                break
        if name is None:
            continue
        old, names[prn] = names.get(prn), name
        if old is None or old == name:
            continue
        ctx.bsat.forget(prn)
        ctx.rx.forget((c, prn))
        ctx.kcoh_rates.pop(prn, None)
        ctx.dr_untrusted.pop(prn, None)
        ctx.dr_bad.pop(prn, None)
        ctx.cpt.escape.pop(prn, None)
        ctx.cpt.escape_sign.pop(prn, None)
        _log(
            "GW-HANDOVER PRN %d: %s -> %s, its per-satellite state cleared"
            % (prn, old, name)
        )


def _det_offset(ctx, prn, det):
    """One detection -> (d_i, cp_loc, t_i): the receiver-clock offset the solve takes the
    circular median of, the physical code phase it was built from, and the detection's time.

    The search's sample-0 back-reference subtracts both the nominal code advance and the
    code-Doppler drift; add both back. Without the nominal term, detections from different
    scans scatter by their ref_hop's place in the code period. The solve uses this
    reconstruction, not the detection's cp_at_ref: that is referenced at the hop's LAST
    sample, so using it would import the search's fft_len. The (cp0, dop) pair is published
    together and its Doppler embed cancels exactly here -- provided the search removes its
    replica anchor's advance from cp0 (gnss::detection_phase); an advance left in cp0 puts
    range_rate x 16 ms into every offset. The offset is normalized to t_now_abs at the
    drift."""
    _snr, dop, cp, ref_hop, _nh, _cpl, _car = det
    v = ctx.drp.pd[(ctx.drp.tag, prn)]
    t_i = ref_hop / ctx.args.hops_per_sec
    cp_loc = (
        cp
        + t_i
        * ctx.args.chip_rate_hz
        * (1.0 + ctx.args.code_doppler_sign * dop / ctx.args.carrier_hz)
    ) % ctx.code_len
    d_i = (
        cp_loc - ctx.cp_predicted(v, t_i) + ctx.drp.drift * (ctx.drp.t_now_abs - t_i)
    ) % ctx.code_len
    return d_i, cp_loc, t_i


def circular_median(offs, code_len):
    """(median, MAD) of per-satellite offsets on a circle of code_len chips: rotate to the
    first, take the median, rotate back. dr_clock_solve's own arithmetic, for a caller that
    wants the number without the solve's state."""
    ref = offs[0][1]
    cen = sorted(
        ((d - ref + code_len / 2.0) % code_len) - code_len / 2.0 for _, d in offs
    )
    med = cen[len(cen) // 2]
    mad = sorted(abs(c - med) for c in cen)[len(cen) // 2]
    return (med + ref) % code_len, mad


def search_monitor(ctx, offs):
    """--detectors-monitor: the withheld detections' clock against the joint clock, in this
    chain's chips. Logs SEARCH-MONITOR every 10 s and a 5-minute median every 60 s.

    The question (#191 step 1): a chain whose tracker holds a standing trim against the model
    + the receiver clock (gal_e5a +0.4 chip) either tracks a signal that really sits there,
    or places its replica wrongly. A search on the same primary sees the signal and not the
    tracker: search - joint ~ the trim says the signal is where the tracker found it (the
    code table or the sky owns the offset); ~0 says the tracker path owns it."""
    if not offs:
        return
    med, mad = circular_median(offs, ctx.code_len)
    name = getattr(ctx, "chain_id", None) or ctx.band_id
    m_per_chip = 299792458.0 / ctx.args.chip_rate_hz
    _jr, _jw, _jtag = joint_read(ctx)
    _u = ctx.rx.joint_unit(_jw) if _jr is not None else None
    if _u is None:
        _log_rl(
            "smon",
            "SEARCH-MONITOR %s: search clock %.3f chips (n %d, MAD %.2f); no joint clock "
            "to compare with" % (name, med, len(offs), mad),
            every_s=10.0,
        )
        return
    # joint_clk_delta is the correction that moves OUR clock onto the joint's (joint - ours),
    # in our chips, wrapped in the window both are defined in; the search's clock minus the
    # joint's is its negative, and the joint placed in our window is med + that correction.
    _dj = ctx.rx.joint_clk_delta(
        _jr.clk, _u[0], _u[1], med, ctx.args.chip_rate_hz, ctx.code_len
    )[0]
    delta = -_dj
    _jo = (med + _dj) % ctx.code_len
    per = " ".join(
        "%d:%+.2f"
        % (p, ((d - _jo + ctx.code_len / 2.0) % ctx.code_len) - ctx.code_len / 2.0)
        for p, d in offs
    )
    hist = ctx.dr_state.setdefault("smon_hist", [])
    hist.append((ctx.drp.now_w, delta))
    while hist and ctx.drp.now_w - hist[0][0] > 300.0:
        hist.pop(0)
    _log_rl(
        "smon",
        "SEARCH-MONITOR %s: search clock %.3f chips (n %d, MAD %.2f) vs joint%s %.3f -> "
        "search - joint %+.3f chips = %+.1f m | per PRN vs joint: %s"
        % (name, med, len(offs), mad, _jtag, _jo, delta, delta * m_per_chip, per),
        every_s=10.0,
    )
    if len(hist) >= 3 and ctx.drp.now_w >= ctx.dr_state.get("smon_sum_next", 0.0):
        ctx.dr_state["smon_sum_next"] = ctx.drp.now_w + 60.0
        vals = sorted(v for _, v in hist)
        mv = vals[len(vals) // 2]
        _log(
            "SEARCH-MONITOR %s 5-min: search - joint median %+.3f chips (%+.1f m) over %d "
            "cycles, p10/p90 %+.3f/%+.3f"
            % (
                name,
                mv,
                mv * m_per_chip,
                len(vals),
                vals[len(vals) // 10],
                vals[(9 * len(vals)) // 10],
            )
        )


def untrusted_doppler_label(args, prn, why, pred):
    """The seed Doppler source for a satellite demoted to dr_untrusted for `why`, as the
    MODEL-UNTRUSTED line names it. Mirrors seeding.stage_detections_to_seeds: the search's
    under --seed-doppler det; the BRDC model's, kept, for a demotion other than a stale
    ephemeris under --dr-doppler-ignores-integrity; else the almanac predictor's when it holds
    the PRN; else the detection's grid Doppler."""
    if args.seed_doppler == "det":
        return "falls back dr -> det (--seed-doppler det)"
    if args.dr_doppler_ignores_integrity and not str(why).startswith("ephemeris"):
        return "stays dr (BRDC kept, --dr-doppler-ignores-integrity)"
    if args.almanac and prn in pred:
        return "falls back dr -> pred (almanac)"
    return "falls back dr -> DET(grid)"


def stage_dead_reckon(ctx):
    """Dead-reckoned seeding: refresh the ephemeris, predict every satellite, build this chain's
    per-satellite code offsets, then run dr_joint_shadow, dr_clock_solve, dr_clock_quality,
    dr_clock_adopt_rx, the model-health gates and dr_seed, in that order. The working set lives on
    ctx.drp, so each step's inputs are named fields.

    On a chain with no search this is the acquisition path: it seeds satellites that have never been
    detected, from the broadcast ephemeris and the receiver clock alone.

    ctx.drp.t_now_abs is None, never 0.0, until a model is first available: a missing axis time is
    unknown, and every consumer must check for None."""
    if ctx.dr_state is not None and ctx.args.dr_constellation in TLE_SYS and not ctx.pred:
        # GuoWang: between passes no table segment covers now, so ctx.pred is empty and the
        # stage below, whose dr_seed drops a set satellite, does not run.
        for prn in list(ctx.dr_state["seeded"]):
            _log("dead-reckon drop PRN %d (its GuoWang table segment ended)" % prn)
            ctx.seeds.pop(prn, None)
            ctx.hold.low_hits.pop(prn, None)
            ctx.dr_state["seeded"].discard(prn)
            ctx.dr_state["pin"].pop(prn, None)
    if (
        ctx.dr_state is not None
        and ctx.args.almanac
        and ctx.pred
        and ctx.utc0_sample0
        and _now() >= ctx.dr_state["next"]
    ):
        ctx.drp.now_w = _now()
        ctx.dr_state["next"] = ctx.drp.now_w + ctx.args.dr_refresh_s
        # Withhold seeding while the clock is still the --dr-clock-chips prime: a seed born without
        # a clock steps by the whole clock at its first re-birth after the bootstrap, and every
        # satellite steps at once. The wait is short where a solve or an adoption is coming, but a
        # detector-less chain with no donor never gets one (the prime exists for it), so after
        # dr_clock_wait_s seeding proceeds on the prime and logs that once.
        ctx.drp.hold = False
        if ctx.dr_state.get("clk_primed"):
            _waited = ctx.drp.now_w - ctx.dr_state.get("clk_t", ctx.drp.now_w)
            if _waited < ctx.args.dr_clock_wait_s:
                _log_rl(
                    "clkwait",
                    "dead-reckon: WITHHOLDING seeds -- the clock is still "
                    "the %.2f-chip PRIME, not a measurement (%.0f of %.0f s"
                    " waited). Seeding now would anchor every cp0 without "
                    "a clock and step the whole fleet by ~%.0f chips at the"
                    " first re-birth after BOOTSTRAP."
                    % (
                        ctx.dr_state.get("clk") or 0.0,
                        _waited,
                        ctx.args.dr_clock_wait_s,
                        abs(ctx.dr_state.get("clk") or 0.0) or 150.0,
                    ),
                    every_s=10.0,
                )
                ctx.dr_state["next"] = ctx.drp.now_w + min(2.0, ctx.args.dr_refresh_s)
                ctx.drp.hold = True
            # elif: the warning must fire only once the wait has expired, never in the same pass as
            # a withhold.
            elif not ctx.dr_state.get("clk_wait_warned"):
                ctx.dr_state["clk_wait_warned"] = True
                _log(
                    "dead-reckon: seeding on the %.2f-chip PRIME after waiting %.0f s "
                    "-- no clock measurement arrived. Expected on a detector-less chain "
                    "with no sibling to adopt from; on a chain that has detectors it "
                    "means the solve is not running, and every seed below is anchored on "
                    "a guess."
                    % (
                        ctx.dr_state.get("clk") or 0.0,
                        ctx.drp.now_w - ctx.dr_state.get("clk_t", ctx.drp.now_w),
                    )
                )
        # The model works modulo the full code the tracker despreads, lc_seg primary periods, not
        # one: a chain with no blind search gets the secondary-code segment only from this seed, and
        # a one-period reduction would put every seed in segment 0. The reduction keeps the numbers
        # small for double precision; placing the segment needs absolute time to half a primary
        # period, which the GPS-disciplined F-engine anchor and the BRDC range and clock give with
        # orders of magnitude to spare.
        ctx.drp.t_code = (ctx.lc_seg * ctx.code_len) / ctx.args.chip_rate_hz
        # The seed is reduced at the same length as the prediction.
        ctx.drp.mod = ctx.lc_seg * ctx.code_len
        # Slew constants for dr_seed: each pass moves a slewed seed slew_k of the way to the model,
        # at most dr_slew_cap chips. At 0.05 chips per 2 s pass that is 0.025 chips/s of authority,
        # above the 0.003-0.02 chips/s code drift seen on sky and an order below the 0.25-chip DLL
        # trims the deep fold tolerates; slew_k low-passes the clock jitter the target carries.
        ctx.drp.slew_cap = ctx.args.dr_slew_cap
        ctx.drp.slew_k = 0.25
        _rl = ctx.dr_state.setdefault("reload", {"thread": None, "done": None})
        if ctx.dr_state["eph"] is None:
            # The first load is synchronous: with no ephemeris there is nothing to seed from. Every
            # later reload runs on the dr-reload thread.
            _dr_apply_reload(ctx, _dr_reload(ctx, first=True))
        elif ctx.args.dr_constellation in TLE_SYS:
            # GuoWang, CentiSpace: a new table is taken as soon as the almanac's store holds it,
            # and there is nothing to fetch.
            if ctx.dr_state["eph"] is not ctx.brdc_alm["eph"]:
                _dr_apply_reload(ctx, _dr_reload(ctx, first=False))
        elif (
            ctx.drp.now_w - ctx.dr_state["eph_t"] > _DR_EPH_REFRESH_S
            and _rl["thread"] is None
        ):
            _with_dcb = (
                ctx.drp.now_w - ctx.dr_state.get("dcb_t", float("-inf"))
                > _DR_DCB_REFRESH_S
            )

            def _run(_rl=_rl, _with_dcb=_with_dcb):
                try:
                    _rl["done"] = _dr_reload(ctx, first=False, with_dcb=_with_dcb)
                except Exception as _e:  # _dr_reload catches its own; this catches the rest
                    _rl["done"] = {
                        "eph": None,
                        "dcb": None,
                        "has_dcb": False,
                        "error": str(_e),
                        "t0": time.time(),
                    }

            _rl["thread"] = threading.Thread(
                target=_run, name="dr-reload-%s" % ctx.chain_id, daemon=True
            )
            _rl["thread"].start()
        if _rl["done"] is not None:
            _res, _rl["done"], _rl["thread"] = _rl["done"], None, None
            _dr_apply_reload(ctx, _res)
        # Decoded-ephemeris fallback: predict from the decoded ephemerides while no BRDC ephemeris
        # is loaded, or (below) while the loaded one predicts none of this constellation.
        _use_decoded = (
            ctx.decfb is not None
            and ctx.args.decoded_eph_fallback
            and not ctx.dr_state["eph"]
        )
        if ctx.dr_state["eph"] or _use_decoded:
            ctx.drp.tag = ctx.args.dr_constellation
            # "Now" on the hop axis (transport.axis_now): every label stamped here (h1, the birth
            # ref_hop), every model epoch (dr_eph_epoch) and every age lives on the axis the
            # tracker runs. The static difference from the wall axis is common-mode and lands in
            # the solved receiver clock; the filtered offset keeps the pipeline lag's jitter out
            # of every re-birth (lag x range rate).
            ctx.drp.t_now_abs = axis_now(ctx)
            # The forecast epoch (--dr-forecast-lead-s). A seed is a forecast with a label (ref_hop,
            # phase, Doppler, rate), defined entirely on the hop axis, so it is built for the whole
            # hop H nearest t_now_abs + lead rather than for "now". The pipeline lag then never
            # enters the arithmetic; it only sets how large the lead must be (more than transport
            # plus install, or the seed lands after the epoch it describes). The phase and its label
            # must be built from the same t (see h1 in dr_seed). Ages, update_rrate and the joint
            # cycle stay on t_now_abs: they are measurements at now, and moving them forward would
            # inflate every age by the lead.
            ctx.drp.t_fc_abs = ctx.drp.t_now_abs
            if ctx.args.dr_forecast_lead_s > 0.0 and ctx.fe_axis[0] is not None:
                # From the filtered now (t_now_abs), not the raw newest hop. H is a whole hop, so
                # the label carries no rounding of its own.
                _fch = int(
                    round(
                        (ctx.drp.t_now_abs + ctx.args.dr_forecast_lead_s)
                        * ctx.args.hops_per_sec
                    )
                )
                ctx.drp.t_fc_abs = _fch / ctx.args.hops_per_sec
            # The orbit is evaluated on the same axis (dr_eph_epoch: predict_all at utc0_sample0 +
            # t_now_abs, labelled t_eph_age = t_now_abs). The hop axis is GPS-true through
            # utc0_sample0 and trails the sky only by the gather/serve lag, which is a label and
            # cancels because cp_predicted propagates from the label. Below, the two axes are
            # compared as a tripwire (log only): a wall-clock step changes nothing radiometric now,
            # but it is still the first sign of a host clock problem.
            if ctx.fe_axis[0] is not None and ctx.utc0_sample0:
                # Unpacked here: the axis block above runs only under --dr-fengine-axis, and this
                # tripwire runs either way.
                _axh, _axw = ctx.fe_axis[0]
                _dax = (ctx.utc0_sample0 + _axh / ctx.args.hops_per_sec) - _axw
                _dprev = ctx.dr_state.get("ax_off")
                if (
                    _dprev is not None
                    and abs(_dax - _dprev) > ctx.args.clock_step_guard_s
                ):
                    _log(
                        "*** WALL-vs-F-ENGINE OFFSET JUMPED %+.3f s (%.3f -> %.3f, "
                        "bar %.3f s). Two causes, and this line cannot tell them "
                        "apart: (a) this host's wall clock stepped -- the models and "
                        "their labels live on the F-engine axis, so no seed moves, but "
                        "the almanac epoch, detection ages and search-hint labels still "
                        "read the wall clock; (b) the telemetry lag jumped -- the "
                        "observable F-engine 'now' is the newest pow_hop and trails the "
                        "sky by the gather/serve latency (~100 ms, tens of ms of jitter), "
                        "so anything near that scale is lag, not the clock. "
                        "Discriminate with chronyc tracking. Nothing here corrects "
                        "either -- this exists so the next hour is attributable."
                        % (_dax - _dprev, _dprev, _dax, ctx.args.clock_step_guard_s,)
                    )
                ctx.dr_state["ax_off"] = _dax
            ctx.drp.la = ctx.cb.code_ema
            # A chain with no detections cannot measure (l-a): code_ema fills only from its own
            # cp-fit pool. (l-a) is a property of the receiver clock, so take the joint state's
            # (joint-consume rate), else another in-process chain's from the Receiver, same band
            # first. Without it every dead-reckon seed ships code_phase_rate 0 and the prompt
            # walks out of the +-1-chip correlation window in minutes. A rate cannot step the
            # seed.
            if ctx.drp.la is None and "rate" in ctx.joint_consume:
                ctx.drp.la = dr_joint_rate(ctx)
            if ctx.drp.la is None:
                _sh_cb = ctx.rx.code_bias(
                    ctx.band_id, exclude=ctx.chain_id, t_now=ctx.drp.now_w
                )
                _sh_band = ctx.band_id
                # Fall back across bands: otherwise a band with no chain that measures its own (l-a)
                # never gets one. A rate needs no band: (l-a) is a fractional frequency, and the
                # per-band group delay tau_band is a constant that contributes nothing to it
                # (Receiver.code_bias_any_band). A phase is different: the cross-band clock
                # bootstrap (dr_clock_adopt_rx) carries tau_band. The log says CROSS-BAND when the
                # rate is borrowed from another band.
                if _sh_cb is None:
                    _sh_cb = ctx.rx.code_bias_any_band(
                        exclude=ctx.chain_id, t_now=ctx.drp.now_w
                    )
                    _sh_band = "cross-band"
                if _sh_cb is not None:
                    ctx.drp.la = float(_sh_cb.value)
                    _log_rl(
                        "la-adopt",
                        "dead-reckon: (l-a) %+.4f ppm ADOPTED from in-process chain "
                        "'%s' (%s %s) -> seeds carry the code-clock rate"
                        % (
                            ctx.drp.la * 1e6,
                            _sh_cb.src,
                            "same band"
                            if _sh_band == ctx.band_id
                            else "CROSS-BAND, rate only;",
                            _sh_band
                            if _sh_band == ctx.band_id
                            else "no phase adopted here",
                        ),
                        every_s=300.0,
                    )
                else:
                    ctx.drp.la = 0.0
            # Clock drift (chips/s): the measured drift (dr_clock_quality's, from consecutive raw
            # solves, or a donor's, adopted with its clock in dr_clock_adopt_rx), else the
            # f_chip*(l-a) model. A measured drift expires after dr_drift_max_age_s: raw solves
            # refresh it, and a wrong drift prevents them (it walks the seeds off peak), so a value
            # that has stood long is more likely unmeasurable than steady.
            _dmax = ctx.args.dr_drift_max_age_s
            _dt = ctx.dr_state.get("drift_t")
            if (
                ctx.dr_state.get("drift") is not None
                and _dt is not None
                and ctx.drp.now_w - _dt > _dmax
            ):
                _log(
                    "dead-reckon: clock drift %+.4f chips/s last MEASURED %.0f s ago -- "
                    "EXPIRED (dr_drift_max_age_s %.0f); back to the (l-a) model %+.4f "
                    "until a fresh pair of solves"
                    % (
                        ctx.dr_state["drift"],
                        ctx.drp.now_w - _dt,
                        _dmax,
                        ctx.args.chip_rate_hz * ctx.drp.la,
                    )
                )
                ctx.dr_state["drift"] = None
                ctx.dr_state.pop("drift_t", None)
            elif ctx.dr_state.get("drift") is not None and _dt is None:
                # an unstamped drift gets one full lifetime from now, not forever
                ctx.dr_state["drift_t"] = ctx.drp.now_w
            ctx.drp.drift = dr_drift(ctx)
            # The hop-axis epoch (#208): every model below is evaluated at _ep_w and labelled
            # _ep_age; nothing here reads the wall clock.
            _ep_age, _ep_w = dr_eph_epoch(ctx)
            # The atmosphere (0b): Saastamoinen from the site by default; Klobuchar at this
            # chain's carrier only with --iono klobuchar and coefficients in the nav headers.
            # The decoded fallback below has neither (cp_predicted reads 0.0).
            _tropo = getattr(ctx.args, "tropo", "saastamoinen") == "saastamoinen"
            _iono = (
                (
                    ctx.dr_state["iono"]["alpha"],
                    ctx.dr_state["iono"]["beta"],
                    ctx.args.carrier_hz,
                )
                if getattr(ctx.args, "iono", "none") == "klobuchar"
                and ctx.dr_state.get("iono")
                else None
            )
            # The transit sky below is at the seeds' epoch, so the two share one propagation of
            # each record (predict_all's memo).
            _memo = {}
            try:
                # Three epochs, _ep_w and _ep_w +- 2 s: the centred range-rate difference is the
                # Doppler rate dr_seed ships (the TLE almanac's rate is not used here).
                if not _use_decoded:
                    # signal= refers sat_clk_s to this chain's code instead of the constellation's
                    # broadcast clock reference (GPS L1/L2, Galileo E1/E5a or E1/E5b, BeiDou B3I),
                    # using the DCB table's biases when loaded (gnss_ephemeris.group_delay_s).
                    # cp_predicted consumes that clock, so it moves the seed directly.
                    ctx.drp.pd = ctx.dr_eph_mod.predict_all(
                        ctx.dr_state["eph"],
                        ctx.args.lat,
                        ctx.args.lon,
                        ctx.args.alt,
                        datetime.fromtimestamp(_ep_w, tz=timezone.utc),
                        mask_deg=-90.0,
                        signal=ctx.args.signal,
                        dcb=ctx.dr_state.get("dcb"),
                        tropo=_tropo,
                        iono=_iono,
                        memo=_memo,
                        health_gate=False,
                    )
                    # Centred pair, +-2 s about the epoch: a forward difference over [t, t+4] would
                    # estimate the rate at now+2 and hand it to the seed as the rate at now, and the
                    # centred form has the smaller truncation error. The pair is read for this
                    # chain's constellation only (dr_seed, dr_gdv, seeding), so only that is
                    # predicted.
                    ctx.drp.pd2 = ctx.dr_eph_mod.predict_all(
                        ctx.dr_state["eph"],
                        ctx.args.lat,
                        ctx.args.lon,
                        ctx.args.alt,
                        datetime.fromtimestamp(_ep_w + 2.0, tz=timezone.utc),
                        mask_deg=-90.0,
                        signal=ctx.args.signal,
                        dcb=ctx.dr_state.get("dcb"),
                        tropo=_tropo,
                        iono=_iono,
                        sysc=ctx.drp.tag,
                        health_gate=False,
                    )
                    pd0 = ctx.dr_eph_mod.predict_all(
                        ctx.dr_state["eph"],
                        ctx.args.lat,
                        ctx.args.lon,
                        ctx.args.alt,
                        datetime.fromtimestamp(_ep_w - 2.0, tz=timezone.utc),
                        mask_deg=-90.0,
                        signal=ctx.args.signal,
                        dcb=ctx.dr_state.get("dcb"),
                        tropo=_tropo,
                        iono=_iono,
                        sysc=ctx.drp.tag,
                        health_gate=False,
                    )
                    # Every record of this constellation is past best_eph's window (BRDC offline
                    # for hours): predict from the decoded ephemerides instead, which the nav
                    # decoders keep fresh while the satellites are tracked.
                    _use_decoded = (
                        ctx.decfb is not None
                        and ctx.args.decoded_eph_fallback
                        and ctx.drp.tag in ("G", "E", "C", "R")
                        and not any(k[0] == ctx.drp.tag for k in ctx.drp.pd)
                    )
                if _use_decoded:
                    _ents = ctx.decoded_entries(_ep_w)
                    ctx.drp.pd = ctx.decfb.predict_from_decoders(
                        _ents,
                        ctx.args.lat,
                        ctx.args.lon,
                        ctx.args.alt,
                        datetime.fromtimestamp(_ep_w, tz=timezone.utc),
                        mask_deg=-90.0,
                    )
                    # Centred pair, +-2 s about the epoch, as in the BRDC branch.
                    ctx.drp.pd2 = ctx.decfb.predict_from_decoders(
                        _ents,
                        ctx.args.lat,
                        ctx.args.lon,
                        ctx.args.alt,
                        datetime.fromtimestamp(_ep_w + 2.0, tz=timezone.utc),
                        mask_deg=-90.0,
                    )
                    pd0 = ctx.decfb.predict_from_decoders(
                        _ents,
                        ctx.args.lat,
                        ctx.args.lon,
                        ctx.args.alt,
                        datetime.fromtimestamp(_ep_w - 2.0, tz=timezone.utc),
                        mask_deg=-90.0,
                    )
                    # The decoded path has no atmosphere of its own: fill tropo_m and iono_m
                    # from each row's geometry so the fallback and the BRDC model agree.
                    if _tropo or _iono:
                        import gnss_atmos as _atm

                        _tow = ctx.dr_eph_mod.gpst_of_utc(
                            datetime.fromtimestamp(_ep_w, tz=timezone.utc)
                        )
                        for _rows, _dt in (
                            (ctx.drp.pd, 0.0),
                            (ctx.drp.pd2, 2.0),
                            (pd0, -2.0),
                        ):
                            for _v in _rows.values():
                                if _tropo:
                                    _v["tropo_m"] = _atm.tropo_delay_m(
                                        _v["el"], ctx.args.lat, ctx.args.alt
                                    )
                                if _iono:
                                    _v["iono_m"] = _atm.klobuchar_delay_m(
                                        _iono[0],
                                        _iono[1],
                                        ctx.args.lat,
                                        ctx.args.lon,
                                        _v["el"],
                                        _v["az"],
                                        (_tow + _dt) % 604800.0,
                                        _iono[2],
                                    )
                    # GPS CNAV and BeiDou B-CNAV2 decode no clock. The broadcast clock
                    # polynomial extrapolates far better than the orbit (11-23: ~2 m at 3 days,
                    # ~20 m at 10), so a stale BRDC record supplies it.
                    _n_clk = 0
                    if ctx.dr_state["eph"]:
                        _clk = ctx.dr_eph_mod.predict_all(
                            ctx.dr_state["eph"],
                            ctx.args.lat,
                            ctx.args.lon,
                            ctx.args.alt,
                            datetime.fromtimestamp(_ep_w, tz=timezone.utc),
                            mask_deg=-90.0,
                            max_age=_sky.HINT_MAX_AGE_S,
                            signal=ctx.args.signal,
                            dcb=ctx.dr_state.get("dcb"),
                            sysc=ctx.drp.tag,
                        )
                        for _rows in (ctx.drp.pd, ctx.drp.pd2, pd0):
                            for _k, _v in _rows.items():
                                if _v["sat_clk_s"] is None and _k in _clk:
                                    _v["sat_clk_s"] = _clk[_k]["sat_clk_s"]
                                    if _rows is ctx.drp.pd:
                                        _n_clk += 1
                    # A row with no clock has no code phase to model.
                    for _rows in (ctx.drp.pd, ctx.drp.pd2, pd0):
                        _none = [k for k, v in _rows.items() if v["sat_clk_s"] is None]
                        for _k in _none:
                            del _rows[_k]
                    if _now() - ctx.decfb_log_t[0] > 60.0:
                        ctx.decfb_log_t[0] = _now()
                        _log(
                            "dead-reckon: predicting from DECODED eph (BRDC %s -> fallback; "
                            "%d entries -> %d sats, %d clocks from BRDC)"
                            % (
                                "stale" if ctx.dr_state["eph"] else "down",
                                len(_ents),
                                len(ctx.drp.pd),
                                _n_clk,
                            )
                        )
            except Exception as e:
                ctx.drp.pd, ctx.drp.pd2, pd0 = {}, {}, {}
                _log("dead-reckon: predict failed: %s" % e)
            # This sky reads the health word of the chain's own signal (QZSS health is per
            # signal), which the almanac sky's marks do not.
            ctx.unhealthy |= {
                p
                for (s, p), v in ctx.drp.pd.items()
                if s == ctx.drp.tag and v.get("unhealthy")
            }
            dr_gdv(ctx, ctx.drp.pd, ctx.drp.pd2, pd0)
            # The geometry-only sky (sky.transit_sky) for the transit freezes and the D3 transit
            # veto: health gate off, a day of toe validity, every constellation, and with
            # --gw-transits every GuoWang satellite near the boresight. Built from the same
            # ephemeris as the seeds' sky and kept separate from it on purpose.
            try:
                if ctx.dr_state.get("eph"):
                    ctx.drp.transit_pd = transit_sky(
                        ctx.dr_eph_mod,
                        ctx.dr_state["eph"],
                        ctx.args.lat,
                        ctx.args.lon,
                        ctx.args.alt,
                        datetime.fromtimestamp(_ep_w, tz=timezone.utc),
                        gw=ctx.gw_transits,
                        memo=_memo,
                    )
                    ctx.dr_state["transit_pd"] = ctx.drp.transit_pd
            except Exception as e:
                _log(
                    "dead-reckon: transit sky failed (%s); the freezes keep the last one"
                    % e
                )
            if ctx.drp.pd:
                # Cached for the next cycle's seed loop (seeding.py), which takes the BRDC Doppler
                # and rate for search-anchored satellites from it, so both seed paths use one model;
                # dr_seed reads pd0 from here this cycle.
                ctx.dr_state["pd"], ctx.dr_state["pd2"] = ctx.drp.pd, ctx.drp.pd2
                ctx.dr_state["pd0"] = pd0

            # The ephemeris's own epoch, in capture age: the hop-axis now the models above were
            # evaluated at (dr_eph_epoch). cp_predicted propagates range from here, so the label
            # and the evaluation must be one t: a wall label on a hop-axis evaluation (or the
            # reverse, as before #208) misplaces each satellite by range_rate x the axes' offset.
            ctx.drp.t_eph_age = _ep_age

            # Receiver-clock offsets and integrity residuals: the physical code phase at each
            # detection's hop (the sample-0 back-reference undone), minus the model, normalized to
            # t_now_abs at the drift. dr_clock_solve takes their circular median.
            ctx.drp.offs = []
            # Detection age per satellite, logged beside each integrity residual. A detection
            # latches until the search next scans that PRN, and the normalization ages it by drift
            # x age, so drift error grows with age: residuals that grow with age measure the
            # normalization, not the sky.
            det_age = {}
            off_inputs = {}
            for prn, det in sorted(ctx.best.items()):
                _pv = ctx.drp.pd.get((ctx.drp.tag, prn))
                if _pv is None:
                    continue
                # A satellite whose clock the model knows only to more than half a chip (a
                # GuoWang TLE record's library theta, clk_sigma_s) would pull the solve off; its
                # detection still seeds it.
                if _pv.get("clk_sigma_s", 0.0) * ctx.args.chip_rate_hz > 0.5:
                    continue
                # Nor does an unhealthy satellite's clock enter the solve.
                if prn in ctx.unhealthy:
                    continue
                d_i, cp_loc, t_i = _det_offset(ctx, prn, det)
                det_age[prn] = ctx.drp.t_now_abs - t_i
                ctx.drp.offs.append((prn, d_i))
                # WHAT MOVED records cp_loc, not raw cp: the search's cp0 embeds
                # -t_abs*chip_rate*sign*dop/carrier, so raw cp swings by thousands of chips with the
                # detection Doppler's pass-to-pass jitter, while the embed cancels exactly in
                # cp_loc.
                off_inputs[prn] = (cp_loc, t_i, det[1])
            # --detectors-monitor: the withheld detections, measured the same way and compared
            # with the joint clock (search_monitor). They reach no solve and no seed.
            _mon = getattr(ctx, "monitor_best", None) or {}
            if _mon:
                search_monitor(
                    ctx,
                    [
                        (p, _det_offset(ctx, p, d)[0])
                        for p, d in sorted(_mon.items())
                        if ctx.drp.pd.get((ctx.drp.tag, p)) is not None
                    ],
                )
            # Erratic-track guard (split_erratic_offsets): d_i = clk + b_i, both stable, so a real
            # satellite's offset moves far less than dr_max_off_jump_chips between cycles, while a
            # noise or cross-correlation track jumps by thousands of chips and drags the median.
            # Dropping that one satellite keeps the solve, and leaves the MAD refusal in
            # dr_clock_solve as the last resort.
            if ctx.drp.offs:
                _keep, _drop = split_erratic_offsets(
                    ctx.drp.offs,
                    ctx.dr_state.setdefault("off_hist", {}),
                    ctx.drp.now_w,
                    ctx.args.dr_max_off_jump_chips,
                    ctx.args.dr_off_jump_max_age_s,
                    ctx.code_len,
                )
                if _drop:
                    _prevI = ctx.dr_state.setdefault("off_inputs_prev", {})
                    _det = []
                    for _p, _j in _drop:
                        # Not `_now`: that is the imported clock function, and assigning the name
                        # anywhere in this function would make every _now() call in it an unbound
                        # local.
                        _cur = off_inputs.get(_p)
                        _was = _prevI.get(_p)
                        if _cur and _was:
                            _dcl = (
                                _cur[0] - _was[0] + ctx.code_len / 2.0
                            ) % ctx.code_len - ctx.code_len / 2.0
                            _det.append(
                                "PRN %d: dcp_loc %+.1f  dt_i %+.3fs  "
                                "ddop %+.3fHz"
                                % (_p, _dcl, _cur[1] - _was[1], _cur[2] - _was[2])
                            )
                    if _det:
                        _log_rl(
                            "offjumpwhy",
                            "clock solve: WHAT MOVED -- " + " | ".join(_det),
                            every_s=60.0,
                        )
                ctx.dr_state["off_inputs_prev"] = dict(off_inputs)
                if _drop and len(_keep) >= ctx.args.dr_min_sats:
                    ctx.drp.offs = _keep
                    _log_rl(
                        "offjump",
                        "clock solve: EXCLUDED %s -- offset jumped %s chips since "
                        "the last cycle (bound %.0f). d_i = clk + b_i, both "
                        "stable; the detection-Doppler embed cancels exactly in "
                        "cp_loc, so a jump is a real discontinuity "
                        "in what the search reported, the model, or the drift "
                        "normalization -- see WHAT MOVED"
                        % (
                            ", ".join("PRN %d" % p for p, _ in _drop),
                            ", ".join("%.0f" % j for _, j in _drop),
                            ctx.args.dr_max_off_jump_chips,
                        ),
                        every_s=60.0,
                    )
                elif _drop:
                    # Dropping them would leave fewer than dr_min_sats: keep all and say so. If
                    # every satellite jumped, the clock or the model moved, not one track, and the
                    # MAD refusal in dr_clock_solve is the net for that.
                    _log_rl(
                        "offjumpkeep",
                        "clock solve: %d PRN(s) jumped but excluding them leaves "
                        "%d < dr_min_sats %d -- keeping all; if this persists the "
                        "CLOCK moved, not one track"
                        % (len(_drop), len(_keep), ctx.args.dr_min_sats),
                        every_s=60.0,
                    )
            ctx.dr_state[
                "offs_t"
            ] = ctx.drp.now_w  # freshness stamp of the offsets built this cycle
            # offs is the measurement: d_i = clk + b_i, the search's physical code phase minus the
            # pure model, with no clock removed. dr_clock_solve takes its circular median as the
            # clock; the joint state (dr_joint_shadow) estimates clk and every b_i together.

            # Drain the joint state's notes (escapes, the DEAF latch) on every chain, before
            # dr_joint_shadow, which drains them only when this chain has offsets of its own.
            if ctx.args.rrate_state or ctx.args.joint_shadow:
                try:
                    _jsn = ctx.rx.joint_receiver(
                        ctx.band_id,
                        ctx.code_len,
                        ctx.args.chip_rate_hz,
                        gauge_mode="prior",
                    )
                    for _n in _jsn.drain_notes():
                        _log_rl(
                            "joint-note",
                            "JOINT %s: %s" % (ctx.band_id, _n),
                            every_s=10.0,
                        )
                except Exception:
                    pass
            dr_joint_shadow(ctx)
            dr_clock_solve(ctx)
            dr_clock_quality(ctx)
            dr_clock_adopt_rx(ctx)
            # Model-health gates. A fence on Doppler motion cannot see a model that is simply wrong
            # (stale ephemeris, manoeuvre, bad orbit); these can: toe age over dr_max_eph_age_s, and
            # the integrity residual (search code phase against the model, solved clock removed,
            # normally +-0.2 chips) over dr_max_integrity_chips. A satellite is demoted to
            # dr_untrusted after 3 consecutive failures and restored once its residual is back
            # inside half the bar; nothing is judged until the clock and a measured drift exist,
            # since residuals sit near the bar while the clock converges. An untrusted satellite is
            # not dead-reckoned (model-primary PRNs aside) and its seed Doppler leaves the BRDC
            # model (seeding.py; --dr-doppler-ignores-integrity keeps it for an integrity demotion).
            if (
                ctx.dr_state["clk"] is not None
                and ctx.dr_state.get("drift") is not None
            ):
                ctx.dr_state.setdefault("integ", {})
                for prn_i, d_i in ctx.drp.offs:
                    r_i = (
                        (d_i - ctx.dr_state["clk"] + ctx.code_len / 2.0) % ctx.code_len
                    ) - ctx.code_len / 2.0
                    # Read by the escape referee's integrity veto, dr_solve_healthy and the
                    # publisher (dr_integ_chips): chips of this chain's code, search against the
                    # model, solved clock removed.
                    ctx.dr_state["integ"][prn_i] = (r_i, ctx.drp.now_w)
                    v_i = ctx.drp.pd.get((ctx.drp.tag, prn_i))
                    age_i = abs(v_i["toe_age_s"]) if v_i else 1e9
                    why = None
                    if age_i > ctx.args.dr_max_eph_age_s:
                        why = "ephemeris %.1f h old" % (age_i / 3600.0)
                    elif abs(r_i) > ctx.args.dr_max_integrity_chips:
                        why = "integrity residual %+.2f chips" % r_i
                    if why:
                        ctx.dr_bad[prn_i] = ctx.dr_bad.get(prn_i, 0) + 1
                    elif abs(r_i) < 0.5 * ctx.args.dr_max_integrity_chips:
                        ctx.dr_bad[prn_i] = 0  # hysteresis: reset well inside the bar
                    if (
                        ctx.dr_bad.get(prn_i, 0) >= 3
                    ) and prn_i not in ctx.dr_untrusted:
                        ctx.dr_untrusted[prn_i] = why
                        _log(
                            "MODEL-UNTRUSTED PRN %d (%s, 3 consecutive) -> Doppler source "
                            "%s for this sat"
                            % (
                                prn_i,
                                why,
                                untrusted_doppler_label(ctx.args, prn_i, why, ctx.pred),
                            )
                        )
                    elif ctx.dr_bad.get(prn_i, 0) == 0 and prn_i in ctx.dr_untrusted:
                        del ctx.dr_untrusted[prn_i]
                        _log(
                            "MODEL-TRUSTED again PRN %d (integrity %+.2f chips)"
                            % (prn_i, r_i)
                        )
            if (
                ctx.dr_state["clk"] is not None
                and ctx.drp.offs
                and ctx.drp.now_w >= ctx.dr_state["log_next"]
            ):
                ctx.dr_state["log_next"] = ctx.drp.now_w + 30.0
                resid = [
                    "PRN %d %+.2f a%.0f%s"
                    % (p, r, det_age.get(p, -1), " BAD" if abs(r) > 1.0 else "")
                    for p, d in ctx.drp.offs
                    for r in [
                        ((d - ctx.dr_state["clk"] + ctx.code_len / 2) % ctx.code_len)
                        - ctx.code_len / 2
                    ]
                ]
                # The median is the level only where the joint clock is not consumed; the
                # parenthesis says which, so a reader does not take it for the seeds' clock.
                _log(
                    "dead-reckon clock %.2f chips (median: %s; %.3f us mod %.0f ms, drift "
                    "%+.3f chips/s); integrity: %s"
                    % (
                        ctx.dr_state["clk"],
                        "a cross-check, the adopted joint clock is the level"
                        if "clk" in ctx.joint_consume
                        else "the level on this chain",
                        ctx.dr_state["clk"] / ctx.args.chip_rate_hz * 1e6,
                        ctx.drp.t_code * 1e3,
                        ctx.dr_state.get("drift") or 0.0,
                        "; ".join(resid),
                    )
                )
            # Birth, re-pin or slew every visible dead-reckoned satellite's seed.
            gw_handover(ctx)
            dr_seed(ctx)
        # Hand a satellite back to the search once it is detected (the seed loop re-anchors it) or
        # its seed is gone. A model-primary PRN stays model-owned while detected: its detections
        # feed the joint state and MINNOV, never the seed.
        for prn in list(ctx.dr_state["seeded"]):
            if (prn in ctx.best and prn not in ctx.mp_flipped) or prn not in ctx.seeds:
                ctx.dr_state["seeded"].discard(prn)
                ctx.dr_state["pin"].pop(prn, None)
        dr_nav_pages(ctx)
