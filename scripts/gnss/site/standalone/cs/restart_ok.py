#!/usr/bin/env python3
"""Exit 0 if a kotekan/broker restart now keeps clear of every CentiSpace transit in the
$GNSS_CS_DIR/transits_*.txt files (cs_transits.py writes them) (10 min before a window to 5 min after it); else print the
window and the next clear time, and exit 1."""
import datetime as dt
import glob
import os
import sys

BEFORE, AFTER = dt.timedelta(minutes=10), dt.timedelta(minutes=5)
now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
wins = []
for p in glob.glob(os.path.join(os.environ.get("GNSS_CS_DIR", "/home/lwlab/gnss/bladerf/cs"), "transits_*.txt")):
    for ln in open(p):
        if ln.strip() and not ln.startswith("#"):
            a, b = (dt.datetime.fromisoformat(x) for x in ln.split()[:2])
            wins.append((a - BEFORE, b + AFTER, a, b))
for lo, hi, a, b in sorted(wins):
    if lo <= now <= hi:
        print("NO: CentiSpace transit %s-%sZ; clear after %sZ" % (a.time(), b.time(), hi.time()))
        sys.exit(1)
nxt = [a for lo, hi, a, b in sorted(wins) if a > now]
print("OK%s" % ("" if not nxt else "; next transit %sZ, restarts allowed until %sZ" % (nxt[0].time(), (nxt[0] - BEFORE).time())))
