"""Is a chain's search-anchored clock solve established?

The dead-reckon clock stage keeps, per detected satellite, the integrity residual of the
search's code phase against the model with the solved clock removed
(`dr_state["integ"][prn] = (chips, t)`). A solve is established when at least two fresh
residuals sit inside a chip and none sits far off: one satellite is unfalsifiable, two is the
minimum that can disagree. Once a chain has a clock and drift, one with nothing fresh to solve
(no detections, or a collapsed sky with no predictions) is not established, and neither is one
locked on noise, whose residuals scatter over the code. A chain that has never solved makes no
claim.

While a chain's solve is not established, no other chain takes its clock (deadreckon's
cross-band bootstrap and same-band adoption), its NH search hint learns no overlay offset
(searchhint), and its clock mod the overlay epoch is not published (seeding). A chain locked
on noise would otherwise hand another chain a clock whole code periods off, and the hint would
learn the same wrong epoch.

A detection votes on the receiver clock mod the overlay epoch (the NH joint fit) or teaches the
nh hint only within nh_dop_gate_hz of the model's Doppler: further off it is an overlay
sideband, whose period is wrong the same way on every satellite.
"""


def dr_solve_healthy(
    dr_state, now, max_age_s=60.0, max_chips=1.0, min_sats=2, max_any_chips=5.0
):
    """True = established, False = not (stale, thin, or a residual far off), None = never
    judged: a chain that has not solved at all yet makes no claim, so a fresh broker's first
    bootstrap is not held up by it. Consumers refuse on False only.

    Established = at least `min_sats` residuals younger than `max_age_s` inside `max_chips`,
    and none beyond `max_any_chips` (default 5 chips, the clock-adoption bound the chains yaml
    sets with --dr-clock-adopt-max-chips). The wide outer bound lets an established solve carry
    a satellite or two at 1-2 chips; on noise the residuals scatter over the whole code."""
    if not dr_state or "integ" not in dr_state:
        return None
    integ = dr_state.get("integ") or {}
    resid = [abs(v[0]) for v in integ.values() if now - v[1] <= max_age_s]
    inside = sum(1 for r in resid if r <= max_chips)
    return inside >= min_sats and max(resid, default=0.0) <= max_any_chips


def nh_dop_gate_hz(ctx):
    """How far a detection's Doppler may sit from the model's before it may teach the receiver
    clock mod the overlay epoch (the NH joint vote, the nh hint): --nh-joint-max-dop-resid-hz,
    or with that unset a quarter of the code rate (250 Hz on a 1 ms code). 0 = no gate.

    A search window that excludes a satellite's true Doppler still reports a peak: an overlay
    sideband, the satellite correlated against its own overlay shifted by whole code periods.
    Off by half the code rate (500 Hz at L5), NH20 shifted by half its length correlates at 0.8
    of full, so every satellite reports a segment 10 ms off and the votes agree with each
    other. A detection a quarter of the code rate or more off the model is nearer that sideband
    than the satellite; on a disciplined oscillator a real detection sits within the search's
    Doppler quantum of the model."""
    v = getattr(ctx.args, "nh_joint_max_dop_resid_hz", None)
    if v is None or v < 0:
        return 0.25 * ctx.args.chip_rate_hz / ctx.code_len
    return float(v)


def nh_dop_resid_hz(ctx, prn, dop):
    """A detection's Doppler less the model's: the orbit prediction (ctx.pred) plus the
    clock-frequency bias the seeds ride (ClockBias.seed, 0 under --seed-bias-source zero, where
    the oscillator is declared disciplined). Not the hints' bias: a sideband captures that one,
    since the bias is solved from the same detections."""
    return float(dop) - (ctx.pred[prn][0] + ctx.cb.seed)
