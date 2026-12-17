#!/usr/bin/env python3
"""deadreckon.trk_runaway: the tracker-fed state is unfit while its rate or its distance from the
search-fed state is beyond the runaway bounds (#269), and NaN trips both.

    python3 -m gnss_broker.test_trk_runaway
"""
import sys
import types

from gnss_broker.deadreckon import trk_runaway
from gnss_broker.receiver import JOINT_STATE

_fails = []


def check(ok, what):
    print("  [%s] %s" % ("PASS" if ok else "FAIL", what))
    if not ok:
        _fails.append(what)


def _state(clk, rate, n=6, L=10230.0):
    return types.SimpleNamespace(clk=clk, clk_rate=rate, L=L, _idx={i: i for i in range(n)})


def _run(trk, ref, rate_lim=0.1, chips_lim=100.0):
    rx = types.SimpleNamespace(_joint={JOINT_STATE: ref} if ref is not None else {})
    args = types.SimpleNamespace(joint_trk_runaway_rate=rate_lim, joint_trk_runaway_chips=chips_lim)
    return trk_runaway(trk, rx, args)


def main():
    ref = _state(-1102.6, 0.0002)
    check(_run(_state(-1102.9, 0.0011), ref) is None, "healthy: fit")
    check(_run(_state(-1102.9, 0.31), ref) is not None, "rate 0.31 chips/s: runaway")
    check(_run(_state(-1102.9, float("nan")), ref) is not None, "NaN rate: runaway")
    check(_run(_state(4050.2, 0.0), ref) is not None, "5153 chips from the search-fed state: runaway")
    check(_run(_state(float("nan"), 0.0), ref) is not None, "NaN clock: runaway")
    check(_run(_state(-1102.6 + 10229.0, 0.0), ref) is None, "a wrapped 1-chip gap: fit")
    check(_run(_state(4050.2, 0.0), None) is None, "no search-fed state: the clock test is skipped")
    check(_run(_state(4050.2, 0.5), ref, 0.0, 0.0) is None, "both disabled: fit")
    if _fails:
        print("FAILED: %d" % len(_fails))
        return 1
    print("all passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
