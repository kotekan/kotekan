"""Orbit prediction and visibility: what the sky should look like right now.

Evaluates the broadcast ephemeris (or the TLE fallback) at the wall clock to produce
`ctx.pred` -- per-satellite Doppler, Doppler rate and elevation -- and `ctx.up`, the set above
the mask. Every other stage plans against those two: which satellites to seed, which to coast,
where to centre a search window.

This stage also maintains the clock-frequency bias, solved from the residuals between the
search's detections and these predictions. See `clockbias.py` for the invariant that follows:
a stale bias must widen the search rather than narrow it.

@author Keith Vanderlinde
"""

import statistics

from gnss_broker import node_api
from gnss_broker.transport import _now, _post, _log, _log_rl, axis_now_utc, now_utc_s
from gnss_broker.sky import brdc_predict, lists_constellation, nearest_boresight
from gnss_broker import deadreckon
from gnss_broker import timebase
from gnss_broker import prnmap
from gnss_broker import signals
from gnss_broker.clockbias import bias_agreement

# The geometry post's cadence (--post-sat-geometry). A GNSS satellite takes many minutes to
# cross the assemblers' 4-8 deg transit cones (elem_proj_deg, elem_sum_shared_freeze_deg, the
# formation cone), a GuoWang (LEO) satellite under a minute. While one is within
# _LEO_NEAR_DEG of boresight (the GuoWang table's transit radius) the post goes every
# _LEO_POST_S, every cycle at the 2 s interval, so its "_bore" arms the freezes on time.
_POST_S = 30.0
_LEO_POST_S = 1.5
_LEO_NEAR_DEG = 10.0
# How often an FDMA chain's missing carrier offsets are looked for (_refresh_fdma), s
FDMA_REFRESH_S = 60.0
# The PRNs a GPS, Galileo, BeiDou or GLONASS chain may warm-search (searchhint._warm_hints): each
# constellation's range, BeiDou's GEO slots (1-5, 59-63) aside.
_PRN_RANGE = {
    "G": range(1, 33),
    "E": range(1, 37),
    "C": range(6, 59),
    "R": range(1, 25),
}


def _unpredicted(ctx, t_pred):
    """The PRNs of this chain no orbit source predicts (--warm-search-prns): none while the
    BRDC, the decoders' almanacs or the TLEs list the constellation, since a PRN missing from
    those is not in orbit; otherwise the range less the capability set's exclusions, the
    predicted PRNs and the probes."""
    if not getattr(ctx.args, "warm_search_prns", 0) or ctx.alm_sys not in _PRN_RANGE:
        return set()
    if ctx.brdc_alm is None:
        if ctx.almanac_sats:
            return set()
    elif lists_constellation(ctx.brdc_alm, ctx.alm_sys, t_pred):
        return set()
    prns = {p for p in _PRN_RANGE[ctx.alm_sys] if p >= ctx.alm_min_prn}
    if ctx.capable is not None:
        prns &= ctx.capable
    return prns - set(ctx.pred) - set(ctx.pred_dark or ()) - set(ctx.probe_set or ())


def _refresh_capable(ctx):
    """Re-read the signal-capability set from the cached IGS registry every
    prnmap.CAPABLE_REFRESH_S, or CAPABLE_RETRY_S after a read that gave nothing. The set is
    otherwise fixed at startup, and a slot that changes hands (GLONASS re-slots a few times a
    year) would stay seeded, or unseeded, until a restart. No fetch here: ensure_registry()
    runs at process start, outside the cycle."""
    if ctx.capable_t is None or _now() - ctx.capable_t < prnmap.CAPABLE_REFRESH_S:
        return
    ctx.capable_t = _now()
    try:
        new = prnmap.registry_capable(ctx.args.signal_capability)
    except Exception as e:
        _log(
            "signal-capability %s: registry re-read FAILED (%s); keeping the set"
            % (ctx.args.signal_capability, e)
        )
        return
    if new is None:
        ctx.capable_t += prnmap.CAPABLE_RETRY_S - prnmap.CAPABLE_REFRESH_S
        return
    if ctx.alm_sys == "C":
        ctx.alm_min_prn = ctx.dr_min_prn = 1  # the registry decides, as at startup
    if new == ctx.capable:
        return
    old = ctx.capable or set()
    _log(
        "signal-capability %s: registry re-read, now %d capable PRN(s): +%s -%s"
        % (
            ctx.args.signal_capability,
            len(new),
            sorted(new - old) or "none",
            sorted(old - new) or "none",
        )
    )
    ctx.capable = new


def _refresh_fdma(ctx):
    """Every FDMA_REFRESH_S, fill an FDMA chain's missing carrier offsets (args.fdma_df) from the
    store's BRDC records and the decoded almanacs, each GLONASS entry of which carries its
    slot's k. At startup they come only from the BRDC files on disk, which a receiver with no
    network may not have. A slot already there keeps its offset."""
    df = getattr(ctx.args, "fdma_df", None)
    if df is None or ctx.brdc_alm is None or _now() - ctx.fdma_t < FDMA_REFRESH_S:
        return
    ctx.fdma_t = _now()
    ks = {}
    rdr = ctx.brdc_alm.get("almanac")
    if rdr is not None:
        import decoded_eph

        g = decoded_eph.gpst_of_utc(ctx.alm_now())
        for e in sorted(rdr.entries(g, sys="R"), key=lambda e: e[5]):
            if e[3].get("k") is not None:
                ks[e[1]] = e[3]["k"]
    for (sysc, prn), recs in ctx.brdc_alm["eph"].items():
        for r in recs if sysc == "R" else ():
            if r.get("k") is not None:
                ks[prn] = r["k"]
    new = {p: k * signals.FDMA_SPACING_HZ for p, k in ks.items() if p not in df}
    if new:
        df.update(new)
        _log(
            "signal %s: FDMA carrier offsets for %s from BRDC and the decoded almanacs"
            % (ctx.args.signal, " ".join("R%02d" % p for p in sorted(new)))
        )


def adopt_freq_bias(ctx, adopt_fb, resid=()):
    """The clock-frequency bias of a chain that did not solve its own this cycle. Returns
    True when it came from the joint state.

    --freq-bias-joint: the joint state's clock rate (deadreckon.dr_joint_rate, under its
    gates), scaled to this chain's carrier, as dr_drift scales it. It measures the same
    oscillator from the trackers. Once every visible satellite is locked and dead-reckoned
    the search detects nothing, no chain solves the bias, it goes stale (bias_stale_s) and
    each unlocked satellite is searched over the wide margin. Otherwise, a free-running
    oscillator (--dr-drift-source bias) or --freq-bias-adopt takes another chain's solved
    bias, scaled to its own carrier.

    The joint state's rate is confirmed. Another chain's solve is confirmed by
    bias_confirm_sats agreeing satellites, its own (the Receiver's weight) plus those of this
    chain's residuals `resid` within bias_agree_hz of it, or by lying within bias_agree_hz of
    a value any chain confirmed within bias_stale_s (Receiver.freq_bias_confirmed); otherwise
    the hints keep the wide margin (clockbias.bias_narrow_ok)."""
    a = ctx.args
    jla = None
    if getattr(a, "freq_bias_joint", False):
        jla = deadreckon.dr_joint_rate(ctx)
    if jla is not None:
        ctx.cb.ema = ctx.cb.value = jla * a.carrier_hz
        ctx.cb.meas_t = ctx.t0
        ctx.cb.update_seed(a.seed_bias_source)
        ctx.cb.unconfirmed = None
        ctx.rx.confirm_freq_bias(jla, ctx.t0)
        _log_rl(
            "clkbias-joint",
            "clock-freq bias %+.2f Hz from the joint state's clock rate (%+.5f ppm)"
            % (ctx.cb.ema, jla * 1e6),
            every_s=60.0,
        )
        return True
    if not adopt_fb and getattr(a, "dr_drift_source", "solve") != "bias":
        return False
    fb = ctx.rx.freq_bias(exclude=ctx.chain_id, t_now=ctx.t0)
    if fb is not None:
        ctx.cb.ema = ctx.cb.value = fb.value * a.carrier_hz
        ctx.cb.meas_t = ctx.t0
        ctx.cb.update_seed(a.seed_bias_source)
        tol = getattr(a, "bias_agree_hz", 100.0)
        need = getattr(a, "bias_confirm_sats", 3)
        own = sum(1 for r in resid if abs(r - ctx.cb.value) <= tol) if tol > 0 else 0
        if fb.weight + own >= need:
            ctx.cb.unconfirmed = None
            ctx.rx.confirm_freq_bias(fb.value, ctx.t0)
        elif ctx.rx.freq_bias_confirmed(
            fb.value,
            tol / a.carrier_hz,
            getattr(a, "bias_stale_s", 300.0) or 300.0,
            ctx.t0,
        ):
            ctx.cb.unconfirmed = None
        else:
            ctx.cb.unconfirmed = "adopted from '%s', %d+%d of %d sats" % (
                fb.src,
                fb.weight,
                own,
                need,
            )
            _log_rl(
                "clkbias-unconf",
                "clock-freq bias %+.1f Hz from '%s' UNCONFIRMED: %d sat(s) agree there and "
                "%d here, %d needed -- the hints keep the wide margin"
                % (ctx.cb.value, fb.src, fb.weight, own, need),
            )
        _log_rl(
            "clkbias-adopt",
            "clock-freq bias %+.1f Hz ADOPTED from '%s' (%d sats, %+.4f ppm)%s"
            % (
                ctx.cb.ema,
                fb.src,
                fb.weight,
                fb.value * 1e6,
                "; UNCONFIRMED, wide" if ctx.cb.unconfirmed else "",
            ),
            every_s=60.0,
        )
    return False


def stage_almanac_predict(ctx):
    """2: orbit-predicted Doppler and visibility, and the receiver clock-bias EMA (--almanac).
        
    Evaluates BRDC (or the TLEs) at this instant to produce `ctx.pred` (the per-satellite
    Doppler and elevation the whole cycle plans against) and `ctx.up`, and maintains the bias
    in `ctx.cb` that the hints and seeds ride on. Also posts satellite geometry to the record
    assemblers (--post-sat-geometry) and serves the sky to the publisher.
        
    The broker sets `ctx.cb.stale` before this stage; a multi-satellite re-solve here clears
    it. searchhint narrows the hint margins only for a solved bias that is not stale, because
    a confidently wrong narrow window is worse than no hint at all."""
    if ctx.args.almanac:
        try:
            _refresh_capable(ctx)
            _refresh_fdma(ctx)
            raw_dark = {}
            # The epoch: the hop-axis now (#208). It is also what the time-base detector below
            # needs: a stale sample-0 epoch from the nodes moves this prediction, never the
            # measured Doppler, and that spread is its tell. The wall clock serves only before
            # the F-engine anchor is known, when there is no other time.
            t_pred = axis_now_utc(ctx) or ctx.alm_now()
            if ctx.brdc_alm is not None:
                raw = brdc_predict(
                    ctx.brdc_alm,
                    ctx.args.lat,
                    ctx.args.lon,
                    ctx.args.alt,
                    ctx.alm_sys,
                    ctx.alm_min_prn,
                    t_pred,
                    ctx.args.carrier_hz,
                    getattr(ctx.args, "fdma_df", None),
                )
                if ctx.capable is not None:
                    # Capability by block type; the alm_min_prn floor above is the fallback.
                    # Under --probe-dark the excluded satellites are kept aside as probe
                    # candidates: signal-free on this signal at any elevation.
                    if getattr(ctx.args, "probe_dark", False):
                        raw_dark = {
                            p: v for p, v in raw.items() if p not in ctx.capable
                        }
                    raw = {p: v for p, v in raw.items() if p in ctx.capable}
            else:
                from gps_beamtrack import predict_dopplers

                raw = predict_dopplers(
                    ctx.args.lat,
                    ctx.args.lon,
                    ctx.args.alt,
                    t_utc=t_pred,
                    _sats=ctx.almanac_sats,
                    f_carrier_hz=ctx.args.carrier_hz,
                )
            # doppler_sign maps to the receiver's observed convention; it applies to both the
            # Doppler and its rate so the second-order feed-forward ramps the right way. Range
            # is geometry (no sign) and gives the propagation delay of the overlay-epoch
            # predictions (searchhint's NH hint, seeding's NH-joint votes). Elements 4 on
            # (satellite clock, az, rates, epoch) are BRDC-only: the TLE path gets 0.0 for the
            # clock and az, and no rates.
            def _row(v):
                return (
                    ctx.args.doppler_sign * v[0],
                    ctx.args.doppler_sign * v[1],
                    v[2],
                    v[3],
                    (v[4] if len(v) > 4 else 0.0),
                    (v[5] if len(v) > 5 else 0.0),
                ) + tuple(v[6:9])

            ctx.pred = {p: _row(v) for p, v in raw.items()}
            ctx.pred_dark = {p: _row(v) for p, v in raw_dark.items()}
            # BRDC rows end with predict_all's health mark (element 9).
            ctx.unhealthy = {p for p, v in raw.items() if len(v) > 9 and v[9]}
            # --probe-dark-prns: PRNs signal-free here at any time. Codes no satellite of this
            # chain transmits (GuoWang: G2' phases no satellite in the library carries) have no
            # orbit, so their rows are zero Doppler at el -90; a probe's Doppler is arbitrary.
            # A satellite that never rises here (an SBAS GEO on the far side of the Earth)
            # keeps its predicted row while it is below -15 deg, the depth of a noise probe.
            for p in getattr(ctx.args, "probe_dark_prns", ()):
                row = ctx.pred.get(p, (0.0, 0.0, -90.0, 0.0, 0.0, 0.0))
                if row[2] < -15.0:
                    ctx.pred_dark[p] = row
            # Whether the rows carry an azimuth: the raw row's length, since _row pads element
            # 5 with 0.0 and every pred tuple is long enough to look as if it did.
            _has_az = len(next(iter(raw.values()), ())) > 5
            # Geometry feed (--post-sat-geometry): every _POST_S, or _LEO_POST_S near a GuoWang
            # transit, post each satellite's az/el to the record assemblers' /set_sat_geometry
            # for the element steering
            # (elem_positions_enu in the node config). With the rates and epoch (pred elements
            # 6-8, BRDC path) the post is [az, el, az_rate, el_rate, t_utc] and the assemblers
            # follow the track between posts; without them it is a bare [az, el] snapshot,
            # which they hold. The endpoints are --dll-combiners with n2combine -> n2assemble.
            # An assembler without steering acknowledges the post and drops it. TLE rows carry
            # no azimuth, so nothing is posted rather than every satellite at due north.
            _leo = nearest_boresight(getattr(ctx, "transit_pd", None), sys="W")
            _every = _LEO_POST_S if _leo and _leo[0] < _LEO_NEAR_DEG else _POST_S
            if (
                _has_az
                and getattr(ctx.args, "post_sat_geometry", 0)
                and ctx.dll_combiners
                and ctx.t0 - ctx.geom_post_t[0] >= _every
            ):
                ctx.geom_post_t[0] = ctx.t0
                _body = {}
                for _p2, _v2 in ctx.pred.items():
                    if _v2[2] > 0.0:  # above horizon; az is element 5
                        _body[str(_p2)] = (
                            [
                                float(_v2[5]),
                                float(_v2[2]),
                                float(_v2[6]),
                                float(_v2[7]),
                                float(_v2[8]),
                            ]
                            if len(_v2) > 8
                            else [float(_v2[5]), float(_v2[2])]
                        )
                # The transit gate for the assemblers' shared element model ("_bore"): the
                # nearest-to-boresight separation pooled over every constellation.
                # ctx.transit_pd is the geometry-only sky with the health gate off, the same sky
                # the railing veto reads; it is set later in the cycle, so this reads the
                # previous cycle's. A bright satellite of another system captures this band's
                # per-PRN learners just the same, so a per-chain answer would miss the transits
                # that matter.
                _near = nearest_boresight(getattr(ctx, "transit_pd", None))
                if _body and _near is not None:
                    _body["_bore"] = [float(_near[0]), float(t_pred.timestamp())]
                if _body:
                    _okc = 0
                    for _u2 in ctx.dll_combiners:
                        _asm = _u2.replace("n2combine", "n2assemble")
                        try:
                            _post(
                                *node_api.post_request(_asm, "set_sat_geometry", _body),
                                timeout=2.0,
                            )
                            _okc += 1
                        except Exception as _e2:
                            _log_rl(
                                "geom-post",
                                "sat-geometry post failed (%s): %s" % (_u2, _e2),
                                every_s=300.0,
                            )
                    _log_rl(
                        "geom-post-ok",
                        "SAT-GEOMETRY posted: %d sat(s) to %d/%d assembler(s)"
                        % (len(_body), _okc, len(ctx.dll_combiners)),
                        every_s=300.0,
                    )
            # Serve the sky (el, az) so the viewer draws the broker's rather than deriving its
            # own. Receiver-wide: each chain contributes its own constellation and the
            # publisher unions them. TLE rows carry no azimuth (element 5 defaults to 0.0), so
            # they are withheld rather than drawn due north.
            if ctx.publisher is not None and _has_az:
                ctx.publisher.set_sky(
                    ctx.alm_sys, {p: (v[2], v[5]) for p, v in ctx.pred.items()}, _now()
                )
        except Exception as e:
            _log("almanac predict failed: %s" % e)
        ctx.up = {p for p, v in ctx.pred.items() if v[2] >= ctx.args.mask_deg}
        ctx.unpredicted = _unpredicted(ctx, axis_now_utc(ctx) or ctx.alm_now())
        # Common clock-frequency bias = median(measured - predicted) over detected
        # satellites. A tight residual spread confirms the sign convention; a spread with
        # resid ~ -2x predicted means doppler_sign (cli._FROZEN) is inverted.
        # Only fresh detections (det_fresh, bias_det_fresh_s) enter: the search's REST table
        # keeps serving a detection after it was made while the prediction advances at the
        # satellite's Doppler rate, so a stale detection's residual grows with its age and
        # reads as a clock bias the seeds then chase. --bias-min-snr gates too: the median is
        # a common-mode estimate with uncertainty (per-satellite Doppler error)/sqrt(N), so
        # one satellite whose Doppler is noise does real damage when N is small.
        _bias_prns = [
            p
            for p in ctx.best
            if p in ctx.pred
            and p not in ctx.unhealthy
            and now_utc_s(ctx) - ctx.det_fresh.get(p, (None, 0.0))[1]
            < ctx.args.bias_det_fresh_s
            and ctx.best[p][0] >= ctx.args.bias_min_snr
        ]
        resid = [ctx.best[p][1] - ctx.pred[p][0] for p in _bias_prns]
        # Time base: the same residuals, read for their spread rather than their median. A
        # spread that one epoch shift explains is a stale sample-0 epoch on the nodes
        # (gnss_broker/timebase.py).
        timebase.observe(ctx, _log_rl)
        # --freq-bias-adopt: the bias is the receiver's, taken from the chain that solves it.
        _adopt_fb = getattr(ctx.args, "freq_bias_adopt", False)
        _local_ok = len(resid) >= ctx.args.bias_min_sats and not _adopt_fb
        # A solve whose satellites disagree (clockbias.bias_agreement) is refused: it neither
        # moves this chain's bias nor is offered to the others, and the cycle goes on as one
        # with too few satellites.
        _refused = False
        if _local_ok:
            _tol = getattr(ctx.args, "bias_agree_hz", 100.0)
            _, _n_agree, _spread, _local_ok = bias_agreement(
                resid, _tol, ctx.args.bias_min_sats
            )
            _refused = not _local_ok
            if _refused:
                _log_rl(
                    "clkbias-refused",
                    "clock-freq bias solve REFUSED: %d of %d sats within %.0f Hz of the "
                    "median %+.0f (spread %.0f Hz; %s) -- the satellites disagree, so it "
                    "is not a bias: not used, not offered to the other chains"
                    % (
                        _n_agree,
                        len(resid),
                        _tol,
                        statistics.median(resid),
                        _spread,
                        " ".join(
                            "%d:%+.0f" % (p, r) for p, r in zip(_bias_prns, resid)
                        ),
                    ),
                )
        if _local_ok:
            # The per-cycle median is quantized to the search's Doppler grid and jumps as the
            # detected set changes, while the true bias is a slow oscillator drift. The EMA
            # (bias_alpha) averages the quantization out, so the hints (and the seeds under
            # --seed-bias-source ema) see a stable bias.
            # Gated on bias_min_sats (cli._FROZEN): one satellite's residual is unfalsifiable
            # and a bad one narrows the search into a deadlock. Below the gate the EMA holds
            # its last multi-satellite value, or stays unsolved with the margins wide, which
            # is what lets more satellites in.
            raw_bias = statistics.median(resid)
            # An unconfirmed adoption is replaced outright, as a stale bias is: crawling from it
            # would keep the hints about it after this chain's own satellites placed the bias.
            _unconf = getattr(ctx.cb, "unconfirmed", None)
            _cb_snap = (
                ctx.cb.ema is None or ctx.cb.stale or _unconf is not None
            )  # captured before the branch clears it
            if _unconf is not None and not ctx.cb.stale:
                _log(
                    "clock-freq bias: own solve %+.1f Hz (%d sats) replaces the unconfirmed "
                    "%+.1f Hz (%s)" % (raw_bias, len(resid), ctx.cb.ema, _unconf)
                )
            if _cb_snap:
                # First solve, or a stale-rescue re-solve: snap to the fresh median. An EMA
                # crawl (bias_alpha) from a value latched far from truth would spend minutes
                # converging through the hint region it just vacated.
                if ctx.cb.stale:
                    _log(
                        "CLOCK BIAS RE-SOLVED %+.1f Hz after %.0f s stale (held %+.1f, "
                        "%d sats)"
                        % (raw_bias, ctx.t0 - ctx.cb.meas_t, ctx.cb.ema, len(resid))
                    )
                    # A starved re-solve must not become the calibration, which every later
                    # drift-alarm comparison is measured against: a median of a few satellites
                    # is noise, and a stale reference beats a noise-derived one. Below
                    # clock_bias_cal_min_sats the old calibration is held, or none is set yet;
                    # with cal None the alarm is silent and the bias EMA is unaffected.
                    _n_cal = len(resid)
                    if _n_cal < ctx.args.clock_bias_cal_min_sats:
                        _log(
                            "CLOCK BIAS: re-solve %+.1f Hz on only %d sat(s) (need %d) -- "
                            "%s. A starved re-solve is noise, and "
                            "a wrong reference poisons every later comparison."
                            % (
                                raw_bias,
                                _n_cal,
                                ctx.args.clock_bias_cal_min_sats,
                                ("held the calibration at %+.1f" % ctx.cb.cal)
                                if ctx.cb.cal is not None
                                else "no calibration set yet -- the drift alarm stays silent "
                                "until there is a reference worth comparing against",
                            )
                        )
                    else:
                        if (
                            ctx.cb.cal is not None
                            and abs(raw_bias - ctx.cb.cal)
                            > ctx.args.clock_bias_alarm_hz
                        ):
                            _log(
                                "CLOCK BIAS RECALIBRATED %+.1f -> %+.1f Hz on %d sats -- "
                                "hardware news (GPSDO re-settled?); new drift-alarm reference"
                                % (ctx.cb.cal, raw_bias, _n_cal)
                            )
                        ctx.cb.cal = raw_bias
                    ctx.cb.stale = False
                ctx.cb.ema = raw_bias
            else:
                ctx.cb.ema += ctx.args.bias_alpha * (raw_bias - ctx.cb.ema)
            ctx.cb.meas_t = ctx.t0
            ctx.cb.value = ctx.cb.ema
            # The seed consumers' bias; ClockBias.update_seed has the invariant.
            ctx.cb.update_seed(ctx.args.seed_bias_source)
            # Its own agreeing satellites narrow this chain's hints; bias_confirm_sats of them
            # also confirm the value for the chains that adopt it.
            ctx.cb.unconfirmed = None
            if _n_agree >= getattr(ctx.args, "bias_confirm_sats", 3):
                ctx.rx.confirm_freq_bias(ctx.cb.ema / ctx.args.carrier_hz, ctx.t0)
            ctx.rx.contribute_freq_bias(
                ctx.chain_id,
                ctx.cb.ema / ctx.args.carrier_hz,
                len(resid),
                ctx.t0,
                n_agree=_n_agree,
            )
            # Drift alarm on a satellite-scaled bar: the median's noise goes as 1/sqrt(n), so
            # the bar widens by sqrt(5/n) below 5 satellites. A real event (GPSDO unlock,
            # thermal) is large, sustained and hits every chain, so it still trips; a weak
            # chain's solo alarm is almost always noise.
            if ctx.cb.cal is not None:
                _abar = ctx.args.clock_bias_alarm_hz * max(
                    1.0, (5.0 / max(len(resid), 1)) ** 0.5
                )
                if abs(ctx.cb.ema - ctx.cb.cal) > _abar:
                    _log_rl(
                        "clkalarm",
                        "CLOCK DRIFT ALARM: carrier bias %+.1f Hz vs calibration %+.1f "
                        "(|d| > %.0f Hz, %d sats) -- GPSDO unlock / thermal event? Investigate"
                        % (ctx.cb.ema, ctx.cb.cal, _abar, len(resid)),
                        every_s=ctx.args.clock_bias_alarm_every_s,
                    )
        for p in sorted(ctx.best):
            if p in ctx.pred:
                _log_rl(
                    "meas-%d" % p,
                    "PRN %d: meas %+.0f  pred %+.0f  resid %+.0f Hz (elev %.0f)"
                    % (
                        p,
                        ctx.best[p][1],
                        ctx.pred[p][0],
                        ctx.best[p][1] - ctx.pred[p][0],
                        ctx.pred[p][2],
                    ),
                )
        if _local_ok:
            _log_rl(
                "clkbias",
                "clock-freq bias %+.0f Hz (raw %+.0f, %d sats, EMA a=%.2f) "
                "-> hints; seeds ride %+.1f Hz (%s)"
                % (
                    ctx.cb.value,
                    raw_bias,
                    len(resid),
                    ctx.args.bias_alpha,
                    ctx.cb.seed,
                    "zero: fixed, the solve is hints-only"
                    if ctx.args.seed_bias_source == "zero"
                    else "= hint EMA",
                ),
            )
        else:
            _joint = adopt_freq_bias(ctx, _adopt_fb, resid)
            # Log both counts, so a held or unsolved bias reads as too few satellites rather
            # than a clock or front-end fault. An adopted bias has its own line.
            if not _adopt_fb and not _joint:
                _log_rl(
                    "clkbias",
                    "clock-freq bias %s (%s)"
                    % (
                        "held %+.0f Hz" % ctx.cb.value
                        if ctx.cb.ema is not None
                        else "UNSOLVED (wide margins)",
                        (
                            "solve of %d sats refused: they disagree" % len(resid)
                            if _refused
                            else "%d sats < bias_min_sats %d: residual not trusted"
                            % (len(resid), ctx.args.bias_min_sats)
                        ),
                    ),
                )
