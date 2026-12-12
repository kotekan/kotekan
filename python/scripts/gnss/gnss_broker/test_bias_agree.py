"""A clock-frequency bias solve whose satellites disagree is refused, and an adopted bias keeps the
wide search margin until it is confirmed (clockbias.bias_agreement, almanac.adopt_freq_bias).

    python3 -m gnss_broker.test_bias_agree

The 12-12 20:25Z site case: qzss_l5 solved +1166 Hz from PRN 196 (+2321 Hz) and 201 (+12 Hz),
every chain adopted it, and the narrow hints about it excluded the true Doppler. These drive
stage_almanac_predict on two chains sharing one Receiver, and stage_narrow_search for the
margin.

@author Keith Vanderlinde
"""

import sys
import types

from gnss_broker import almanac, searchhint
from gnss_broker.clockbias import ClockBias, bias_agreement, bias_narrow_ok
from gnss_broker.loopstate import NhOverlay
from gnss_broker.receiver import Receiver

_fails = []

L5_HZ = 1176.45e6
NARROW, WIDE = 500.0, 3000.0
SKY = (3, 6, 9)  # PRNs predicted on every cycle, detected or not


def check(ok, what):
    print("  [%s] %s" % ("PASS" if ok else "FAIL", what))
    if not ok:
        _fails.append(what)


def make_ctx(rx, chain, adopt=False, agree_hz=100.0):
    args = types.SimpleNamespace(
        almanac=True,
        doppler_sign=1,
        lat=49.3,
        lon=-119.6,
        alt=545.0,
        carrier_hz=L5_HZ,
        mask_deg=0.0,
        post_sat_geometry=0,
        bias_det_fresh_s=30.0,
        bias_min_snr=0.0,
        bias_min_sats=2,
        bias_alpha=0.05,
        bias_agree_hz=agree_hz,
        bias_confirm_sats=3,
        bias_stale_s=300.0,
        seed_bias_source="zero",
        clock_bias_alarm_hz=10.0,
        clock_bias_alarm_every_s=600.0,
        clock_bias_cal_min_sats=5,
        freq_bias_adopt=adopt,
        freq_bias_joint=False,
        dr_drift_source="bias",
        narrow_search=True,
        search_margin_hz=NARROW,
        search_margin_wide_hz=WIDE,
        nh_hint=False,
        interval=1.0,
    )
    return types.SimpleNamespace(
        args=args,
        rx=rx,
        chain_id=chain,
        capable_t=None,
        capable=None,
        brdc_alm={},
        almanac_sats=[],
        alm_sys="G",
        alm_min_prn=1,
        alm_now=lambda: None,
        dll_combiners=[],
        geom_post_t=[0.0],
        transit_pd=None,
        publisher=None,
        cb=ClockBias(),
        best={},
        det_fresh={},
        t0=1000.0,
        utc0_sample0=0.0,
        up=None,
        unpredicted=set(),
        warm={"i": 0, "t": float("-inf"), "cur": []},
        nho=NhOverlay(),
        detectors=[],
    )


def cycle(ctx, t, resid, pred=None):
    """One almanac stage at t with detections whose residuals are `resid` ({prn: Hz}) against
    `pred` ({prn: Hz}, 0 Hz for every PRN by default); returns the lines logged."""
    sky = {p: 0.0 for p in SKY}
    sky.update(pred or {p: 0.0 for p in resid})
    pred = sky
    raw = {p: (d, 0.0, 30.0, 2.2e7, 0.0, 180.0) for p, d in pred.items()}
    ctx.t0 = t
    ctx.best = {p: (30.0, pred[p] + r, 0.0, int(t)) for p, r in resid.items()}
    ctx.det_fresh = {p: (int(t), t) for p in resid}
    ctx.cb.stale = ctx.cb.ema is not None and t - ctx.cb.meas_t > ctx.args.bias_stale_s
    lines = []
    saved = (
        almanac.brdc_predict,
        almanac._log,
        almanac._log_rl,
        almanac.timebase,
        almanac.now_utc_s,
        almanac.axis_now_utc,
    )
    almanac.brdc_predict = lambda *a: raw
    almanac._log = lambda msg: lines.append(msg)
    almanac._log_rl = lambda key, msg, every_s=10.0: lines.append(msg)
    almanac.timebase = types.SimpleNamespace(observe=lambda c, log_rl: None)
    almanac.now_utc_s = lambda c: c.t0
    almanac.axis_now_utc = lambda c: None
    try:
        almanac.stage_almanac_predict(ctx)
    finally:
        (
            almanac.brdc_predict,
            almanac._log,
            almanac._log_rl,
            almanac.timebase,
            almanac.now_utc_s,
            almanac.axis_now_utc,
        ) = saved
    return lines


def margin(ctx):
    """The Doppler hint margin stage_narrow_search posts, from its log line."""
    lines = []
    saved = (searchhint._log, searchhint._log_rl)
    searchhint._log = lambda msg: lines.append(msg)
    searchhint._log_rl = lambda key, msg, every_s=10.0: lines.append(msg)
    try:
        searchhint.stage_narrow_search(ctx)
    finally:
        searchhint._log, searchhint._log_rl = saved
    line = [m for m in lines if m.startswith("narrowed search")][-1]
    return float(line.split("+-")[1].split(" Hz")[0]), line


def test_agreement():
    print("test_agreement")
    _, n, spread, ok = bias_agreement([2321.0, 12.0], 100.0, 2)
    check(
        not ok and n == 0 and spread > 1000.0,
        "20:25: +2321/+12 disagree (spread %.0f Hz)" % spread,
    )
    check(bias_agreement([4.0, 12.0], 100.0, 2)[3], "+4/+12 agree")
    med, n, _, ok = bias_agreement([2.0, 6.0, 1500.0], 100.0, 2)
    check(
        ok and n == 2 and med == 6.0, "an outlier among three: the two agree, median 6"
    )
    check(
        not bias_agreement([0.0, 2.0, 500.0, 502.0], 100.0, 2)[3],
        "a 2-2 split is refused",
    )
    check(
        not bias_agreement([0.0, 150.0, 300.0], 100.0, 2)[3],
        "three spread 150 Hz apart",
    )
    check(bias_agreement([2321.0, 12.0], 0.0, 2)[3], "bias_agree_hz 0: no check")


def test_2025_refused():
    """qzss_l5's +2321/+12 solve is refused: nothing solved, nothing offered; gps_l5, with no
    detections, adopts nothing and keeps the wide margin."""
    print("test_2025_refused")
    rx = Receiver(log=lambda m: None)
    qz = make_ctx(rx, "qzss_l5")
    lines = cycle(qz, 1000.0, {196: 2321.0, 201: 12.0}, pred={196: 63.0, 201: 96.0})
    check(qz.cb.ema is None, "qzss_l5: no bias solved")
    check(
        any("REFUSED" in m and "196:+2321 201:+12" in m for m in lines),
        "logged REFUSED with each residual",
    )
    check(
        any(m.startswith("clock-freq bias UNSOLVED") and "refused" in m for m in lines),
        "held line says refused, not too few satellites",
    )
    check(
        rx.freq_bias(exclude="gps_l5", t_now=1000.0) is None,
        "not offered to the other chains",
    )
    l5 = make_ctx(rx, "gps_l5")
    cycle(l5, 1000.5, {})
    check(l5.cb.ema is None, "gps_l5: nothing adopted")
    m, line = margin(l5)
    check(m == WIDE and "pre-solve wide" in line, "gps_l5 searches +-%d Hz" % m)
    m, _ = margin(qz)
    check(m == WIDE, "qzss_l5 searches +-%d Hz" % m)


def test_2025_unchecked_adoption_wide():
    """With the agreement check off the same solve is offered, but an adopter holds it
    unconfirmed (2 satellites < 3) and keeps the wide margin about it."""
    print("test_2025_unchecked_adoption_wide")
    rx = Receiver(log=lambda m: None)
    qz = make_ctx(rx, "qzss_l5", agree_hz=0.0)
    cycle(qz, 1000.0, {196: 2321.0, 201: 12.0})
    check(abs(qz.cb.ema - 1166.5) < 1e-6, "qzss_l5 solved +1166.5 Hz unchecked")
    l5 = make_ctx(rx, "gps_l5")
    lines = cycle(l5, 1000.5, {})
    check(abs(l5.cb.ema - 1166.5) < 1e-6, "gps_l5 adopted it")
    check(l5.cb.unconfirmed is not None, "unconfirmed: %s" % l5.cb.unconfirmed)
    check(any("UNCONFIRMED" in m for m in lines), "logged UNCONFIRMED")
    m, line = margin(l5)
    check(m == WIDE and "UNCONFIRMED" in line, "gps_l5 searches +-%d Hz about it" % m)
    # gps_l5's own detections then find the true +4 Hz: they replace it outright, not by the EMA.
    lines = cycle(l5, 1001.5, {14: 3.0, 20: 5.0})
    check(abs(l5.cb.ema - 4.0) < 1e-6, "own solve replaces it: %+.1f Hz" % l5.cb.ema)
    check(any("replaces the unconfirmed" in m for m in lines), "logged the replacement")
    check(margin(l5)[0] == NARROW, "own agreeing solve narrows")


def test_good_solve():
    """A 3-satellite solve confirms: the adopter narrows at once."""
    print("test_good_solve")
    rx = Receiver(log=lambda m: None)
    l5 = make_ctx(rx, "gps_l5")
    cycle(l5, 1000.0, {14: 4.0, 20: 6.0, 30: 9.0})
    check(
        abs(l5.cb.ema - 6.0) < 1e-6
        and rx.freq_bias_confirmed(6.0 / L5_HZ, 1e-12, 1.0, 1000.0),
        "gps_l5 solved and confirmed",
    )
    check(margin(l5)[0] == NARROW, "gps_l5 narrows")
    fb = rx.freq_bias(exclude="gal_e5a", t_now=1000.0)
    check(fb is not None and fb.weight == 3, "offered with 3 agreeing")
    e5a = make_ctx(rx, "gal_e5a", adopt=True)
    cycle(e5a, 1000.5, {})
    check(
        e5a.cb.unconfirmed is None and abs(e5a.cb.ema - 6.0) < 1e-6,
        "adopted, confirmed",
    )
    check(margin(e5a)[0] == NARROW, "the adopter narrows")
    # An outlier among four: three agree, the solve stands at their median, and it confirms.
    cycle(l5, 1002.0, {14: 4.0, 20: 6.0, 30: 9.0, 1: 1505.0})
    check(
        l5.rx.freq_bias(exclude="x", t_now=1002.0).weight == 3, "outlier: 3 of 4 agree"
    )


def test_two_sat_solve():
    """A 2-satellite solve narrows its own chain; an adopter waits for a third agreeing
    satellite (the donor's or its own), or a value confirmed within bias_stale_s."""
    print("test_two_sat_solve")
    rx = Receiver(log=lambda m: None)
    l5 = make_ctx(rx, "gps_l5")
    cycle(l5, 1000.0, {14: 4.0, 20: 12.0})
    check(margin(l5)[0] == NARROW, "the solving chain narrows on 2 agreeing")
    e5a = make_ctx(rx, "gal_e5a", adopt=True)
    cycle(e5a, 1000.5, {})
    check(margin(e5a)[0] == WIDE, "the adopter keeps the wide margin")
    b2a = make_ctx(rx, "bds_b2a", adopt=True)
    cycle(b2a, 1000.5, {19: 900.0})
    check(margin(b2a)[0] == WIDE, "its own detection 900 Hz off does not confirm")
    cycle(e5a, 1001.5, {11: 7.0})
    check(
        e5a.cb.unconfirmed is None and margin(e5a)[0] == NARROW,
        "its own detection agrees: narrow",
    )
    cycle(b2a, 1001.5, {})
    check(margin(b2a)[0] == NARROW, "...which confirms the value for every chain")

    rx = Receiver(log=lambda m: None)
    l5 = make_ctx(rx, "gps_l5")
    b2a = make_ctx(rx, "bds_b2a", adopt=True)
    cycle(l5, 1010.0, {14: 4.0, 20: 12.0, 30: 9.0})
    cycle(b2a, 1010.5, {})
    check(margin(b2a)[0] == NARROW, "3 agreeing: confirmed")
    cycle(l5, 1020.0, {14: 6.0, 20: 14.0})
    cycle(b2a, 1020.5, {})
    check(margin(b2a)[0] == NARROW, "back to 2 at the same value: still confirmed")
    cycle(l5, 1400.0, {14: 6.0, 20: 14.0})
    cycle(b2a, 1400.5, {})
    check(margin(b2a)[0] == WIDE, "confirmed 390 s ago, past bias_stale_s: wide")
    cycle(l5, 1410.0, {14: 4.0, 20: 12.0, 30: 9.0})
    # The donor jumps 1500 Hz on two agreeing satellites (two sidebands): wide again.
    l5.cb = ClockBias()  # gps_l5 restarted
    cycle(l5, 1430.0, {14: 1505.0, 20: 1510.0})
    cycle(b2a, 1430.5, {})
    check(margin(b2a)[0] == WIDE, "a 2-satellite jump is unconfirmed: wide")


def main():
    for t in (
        test_agreement,
        test_2025_refused,
        test_2025_unchecked_adoption_wide,
        test_good_solve,
        test_two_sat_solve,
    ):
        t()
    if _fails:
        print("FAILED: %d" % len(_fails))
        sys.exit(1)
    print("all passed")


if __name__ == "__main__":
    main()
