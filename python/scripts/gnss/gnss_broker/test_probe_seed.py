"""Noise-probe seeds, the refusal of an impossible Doppler, and pointing-only satellites.

    python3 -m gnss_broker.test_probe_seed     (from python/scripts/gnss)

The case is 2026-12-23 04:54:55Z: C58, a probe, went from its pointing record to a stray
broadcast record between the two epochs of the almanac rate, and the seed's hop 0 turned
845.25 Hz/s into +173,204,891 Hz on every node.

@author Keith Vanderlinde
"""

import ast
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gnss_ephemeris as ge  # noqa: E402
from gnss_broker import seeding  # noqa: E402

HPS = 3.2e9 / 16384
T = 204914.4  # s since sample 0
UTC0 = 1797796781.0

_fails = []


def check(ok, what):
    print("  [%s] %s" % ("PASS" if ok else "FAIL", what))
    if not ok:
        _fails.append(what)


def _applied(d, t):
    """The Doppler the tracker runs at t (gnss::propagate_seed)."""
    dt = t - d["ref_hop"] / HPS
    return d["doppler_hz"] + d["doppler_rate_hz_s"] * dt


def test_probe_fields():
    print("probe_fields: the hop is the row's epoch")
    row = (-325.0, 0.211, -83.6, 2.6e7, 0.0, 10.0, 0.0, 0.0, UTC0 + T)
    d = seeding.probe_fields(row, 1.5, T + 0.8, UTC0, HPS)
    check(isinstance(d["ref_hop"], int), "ref_hop is an integer")
    check(abs(d["ref_hop"] / HPS - T) < 1e-5, "ref_hop is the row's epoch")
    check(
        abs(_applied(d, T) + 323.5) < 1e-6, "Doppler now is the model's plus the bias"
    )
    check(abs(_applied(d, T + 60) + 323.5 - 12.66) < 1e-3, "and follows its rate")
    old = dict(d, ref_hop=0)
    check(_applied(old, T) > 42e3, "hop 0 gave %.0f Hz" % _applied(old, T))
    bad = seeding.probe_fields((row[0], 845.2549) + row[2:], 0.0, T, UTC0, HPS)
    check(abs(_applied(bad, T + 10)) < 10e3, "a wrong rate costs kHz, not MHz")
    short = seeding.probe_fields((0.0, 0.0, -90.0, 0.0, 0.0, 0.0), 0.0, T, UTC0, HPS)
    check(short["ref_hop"] == int(round(T * HPS)), "a row without an epoch: the axis")
    none = seeding.probe_fields(row, 0.0, None, 0.0, HPS)
    check(
        none["ref_hop"] == 0 and none["doppler_rate_hz_s"] == 0.0,
        "no axis: the rate is dropped with the hop",
    )


def test_refuse():
    print("refuse_impossible: what would abort a tracker is not posted")
    h = int(round(T * HPS))
    ok = [
        dict(prn=7, doppler_hz=-965.0, doppler_rate_hz_s=-0.19, ref_hop=h - 400000),
        dict(prn=1696, doppler_hz=41e3, doppler_rate_hz_s=-120.0, ref_hop=h - 200000),
        dict(prn=9, doppler_hz=-418.0, doppler_rate_hz_s=0.127, ref_hop=0),
        dict(prn=3, doppler_hz=100.0),
    ]
    bad = [
        dict(prn=58, doppler_hz=-325.0, doppler_rate_hz_s=845.2549, ref_hop=0),
        dict(prn=11, doppler_hz=float("nan"), doppler_rate_hz_s=0.0, ref_hop=h),
        dict(
            prn=12,
            doppler_hz=0.0,
            doppler_rate_hz_s=0.0,
            doppler_rate2_hz_s2=0.01,
            ref_hop=0,
        ),
        dict(prn=13, doppler_hz=-2e5, ref_hop=h),
    ]
    got = seeding.refuse_impossible([ok[0], bad[0], *ok[1:], *bad[1:]], T, HPS)
    check(got == ok, "kept %s" % [d["prn"] for d in got])
    check(all(a is b for a, b in zip(got, ok)), "the kept seeds are untouched")
    got = seeding.refuse_impossible(ok + bad, None, HPS)
    check(
        [d["prn"] for d in got] == [7, 1696, 9, 3, 58, 12],
        "no axis: the Doppler at the seed's own hop decides",
    )


def test_main_uses_them():
    print("main(): the probe seeds and the payload go through both")
    p = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "gps_distributed_broker.py",
    )
    tree = ast.parse(open(p).read())
    calls = [
        n.func.attr
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
    ]
    check(calls.count("probe_fields") == 1, "one probe_fields call")
    check(calls.count("refuse_impossible") == 1, "one refuse_impossible call")
    zero = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.keyword)
        and n.arg == "ref_hop"
        and isinstance(n.value, ast.Constant)
    ]
    check(not zero, "no seed is born with a constant ref_hop")


def _nav(path, comments, recs):
    """A RINEX 3 nav file of C58 records [(BDT hour, i0)]."""
    with open(path, "w") as f:
        f.write(
            "%-20s%-20s%-20sRINEX VERSION / TYPE\n"
            % ("     3.04", "N: GNSS NAV DATA", "M: MIXED")
        )
        for c in comments:
            f.write("%-60sCOMMENT\n" % c)
        f.write("%60sEND OF HEADER\n" % "")
        for h, i0 in recs:
            orb = [
                1.0,
                0.0,
                0.0,
                1.0,
                0.0,
                6.8e-4,
                0.0,
                5282.6,
                270000.0 - 10800.0 + h * 3600.0,
                0.0,
                1.0,
                0.0,
                i0,
                0.0,
                0.9,
                -6.6e-9,
                0.0,
                0.0,
                1094.0,
                0.0,
                2.0,
                1.0,
                0.0,
                0.0,
                270000.0,
                1.0,
            ]
            f.write(
                "C58 2026 12 23 %02d 00 00" % h
                + "%19.12E%19.12E%19.12E\n" % (0.0, 0.0, 0.0)
            )
            for k in range(0, len(orb), 4):
                f.write("    " + "".join("%19.12E" % x for x in orb[k : k + 4]) + "\n")


def test_pointing_only():
    print("parse_rinex_nav: a BeiDou pointing satellite takes no broadcast record")
    with tempfile.TemporaryDirectory() as d:
        brdc, point = (os.path.join(d, n) for n in ("b.rnx", "p.rnx"))
        _nav(brdc, [], [(5, 0.9749)])
        mark = "TLE-DERIVED POINTING RECORDS, " + ge.POINTING_MARK
        _nav(point, [mark], [(4, 0.9550), (6, 0.9551)])
        i0 = lambda paths: [
            round(e["i0"], 4) for e in ge.parse_rinex_nav(paths)[("C", 58)]
        ]
        check(i0([brdc]) == [0.9749], "no pointing file: the broadcast record stands")
        check(
            i0([brdc, point]) == [0.9550, 0.9551],
            "with one: the pointing records alone",
        )
        check(i0([point, brdc]) == [0.9550, 0.9551], "in either order")
        _nav(point, ["another file"], [(4, 0.9550), (6, 0.9551)])
        check(len(i0([brdc, point])) == 3, "an unmarked file is merged as before")
    with_clock = [dict(pointing=True, clk_sigma_s=5e-9), dict()]
    check(
        ge._pointing_only(with_clock) == with_clock[:1],
        "a relayed clock changes nothing",
    )


if __name__ == "__main__":
    test_probe_fields()
    test_refuse()
    test_main_uses_them()
    test_pointing_only()
    print("all passed" if not _fails else "%d FAILED: %s" % (len(_fails), _fails))
    sys.exit(1 if _fails else 0)
