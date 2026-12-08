#!/usr/bin/env python3
"""Write $GNSS_CS_DIR/transits_YYYYMMDD.txt for restart_ok.py: the CentiSpace transit groups of
one UTC day, every pass above --min-el at this site, merged when less than --gap-min apart.

    cs_transits.py [DAY] [--tle $GNSS_CS_DIR/cs05.tle] [--min-el 10] [--gap-min 10]

DAY is YYYY-MM-DD (default tomorrow, UTC). Times only; the site stays inside rxsite.py.
"""
import argparse
import datetime as dt
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "p2_symbols"))
import passes as P  # noqa: E402

CS_DIR = os.environ.get("GNSS_CS_DIR", "/home/lwlab/gnss/bladerf/cs")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("day", nargs="?")
    ap.add_argument("--tle", default=os.path.join(CS_DIR, "cs05.tle"))
    ap.add_argument("--min-el", type=float, default=10.0)
    ap.add_argument("--gap-min", type=float, default=10.0)
    a = ap.parse_args()
    if a.day:
        d0 = dt.datetime.strptime(a.day, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc)
    else:
        d0 = dt.datetime.combine(dt.datetime.now(dt.timezone.utc).date() + dt.timedelta(days=1), dt.time(),
                                 tzinfo=dt.timezone.utc)
    d1 = d0 + dt.timedelta(days=1)
    # Aware UTC times: passes.py takes t.timestamp(), which reads a naive time as local.
    wins = []
    for _, sat in P.load(a.tle):
        wins += [(p[0], p[1]) for p in P.passes(sat, d0 - dt.timedelta(hours=1), d1, step=30, min_el=a.min_el)]
    groups = []
    for lo, hi in sorted(wins):
        if groups and lo - groups[-1][1] < dt.timedelta(minutes=a.gap_min):
            groups[-1][1] = max(groups[-1][1], hi)
        else:
            groups.append([lo, hi])
    groups = [g for g in groups if g[1] >= d0 and g[0] < d1]
    out = os.path.join(CS_DIR, "transits_%s.txt" % d0.strftime("%Y%m%d"))
    with open(out, "w") as f:
        f.write("# CentiSpace transit groups %s (UTC), every pass above %g deg (%s).\n"
                % (d0.date(), a.min_el, os.path.basename(a.tle)))
        f.write("# No kotekan or broker restart inside these, within 10 min before, or 5 min after.\n")
        for lo, hi in groups:
            f.write("%s %s\n" % (lo.strftime("%Y-%m-%dT%H:%M:%S"), hi.strftime("%Y-%m-%dT%H:%M:%S")))
    print("%s: %d groups" % (out, len(groups)))


if __name__ == "__main__":
    main()
