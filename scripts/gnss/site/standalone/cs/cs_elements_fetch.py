#!/usr/bin/env python3
"""CentiSpace elements for the site's tables, from CelesTrak.

    cs_elements_fetch.py --db CS_DB.json --out CS05.tle [--cache-dir DIR] [--min-age-s 7200]

CelesTrak's OMM of every CENTISPACE object (the GP catalogue) is fetched at most once per
--min-age-s into --cache-dir (gp_centispace_YYYYmmddTHHMMSSZ.csv); a failed fetch keeps the newest
cache. From it the TLE file gw_ephem_table.py reads (--elements) is written for every satellite of
the CentiSpace database, in the database's own names: "<group> <norad> P1" under its catalogue
number and "<group> <norad> P2", the data code's entry, under the number plus 10000 with the same
elements. The file is replaced (atomically) only when every database satellite is in the
catalogue; otherwise the old file stays and the missing ones are named. The whole catalogue stays
in the cache, for the code search's targets.

own_elements.csv in the cache (own/cs_own_elements.py: satellites that have left their catalogue
orbit) has rows in the catalogue's columns. A row goes in place of the catalogue's while its EPOCH is
the later one, so a newer catalogue set takes over by itself.
"""
import argparse
import csv
import glob
import io
import json
import os
import re
import sys
import time
import urllib.request

from sgp4 import exporter, omm
from sgp4.alpha5 import to_alpha5
from sgp4.api import Satrec

OMM_URL = "https://celestrak.org/NORAD/elements/gp.php?NAME=CENTISPACE&FORMAT=CSV"
DATA_CATNUM_OFFSET = 10000
OWN_CSV = "own_elements.csv"
NAME = re.compile(r"^(\S+) (\d+) (P[12])$")


def log(msg):
    print("%s cs_elements_fetch: %s" % (time.strftime("%FT%TZ", time.gmtime()), msg), flush=True)


def newest_cache(cache_dir):
    paths = sorted(glob.glob(os.path.join(cache_dir, "gp_centispace_*.csv")))
    return paths[-1] if paths else None


def fetch(cache_dir, min_age_s):
    """The newest catalogue CSV: the cache when younger than min_age_s, else a fresh download (the
    cache again when it fails)."""
    os.makedirs(cache_dir, exist_ok=True)
    last = newest_cache(cache_dir)
    if last is not None and time.time() - os.path.getmtime(last) < min_age_s:
        return last
    try:
        req = urllib.request.Request(OMM_URL, headers={"User-Agent": "gnss-site-tables/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            txt = r.read().decode("utf-8", "replace")
        if not txt.startswith("OBJECT_NAME,") or txt.count("\n") < 2:
            raise RuntimeError("CelesTrak returned no OMM CSV: %r" % txt[:200])
    except Exception as e:
        if last is None:
            raise
        log("fetch failed (%s); keeping %s" % (e, os.path.basename(last)))
        return last
    path = os.path.join(cache_dir, time.strftime("gp_centispace_%Y%m%dT%H%M%SZ.csv", time.gmtime()))
    with open(path + ".tmp", "w") as f:
        f.write(txt)
    os.replace(path + ".tmp", path)
    log("fetched %s (%d objects)" % (os.path.basename(path), txt.count("\n") - 1))
    return path


def merge_own(rows, path):
    """The catalogue rows {norad: row} with those of path, a CSV with the same columns, in place of
    them where theirs is the later EPOCH. An unreadable file changes nothing."""
    try:
        with open(path) as f:
            own = {int(r["NORAD_CAT_ID"]): r for r in csv.DictReader(f)}
        for r in own.values():
            tle_lines(r)
    except FileNotFoundError:
        return rows
    except Exception as e:
        log("%s not used (%s: %s)" % (path, type(e).__name__, e))
        return rows
    return {n: own[n] if n in own and own[n]["EPOCH"] > r["EPOCH"] else r for n, r in rows.items()}


def checksum(line):
    return str(sum(int(c) if c.isdigit() else 1 if c == "-" else 0 for c in line[:68]) % 10)


def with_catnum(line, catnum):
    """A TLE line under another catalogue number (Alpha-5 above 99999), its checksum redone."""
    line = line[:2] + to_alpha5(catnum) + line[7:68]
    return line + checksum(line)


def tle_lines(row):
    sat = Satrec()
    omm.initialize(sat, row)
    return exporter.export_tle(sat)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", required=True, help="the CentiSpace database (cs_db.json)")
    ap.add_argument("--out", required=True, help="the TLE file to write")
    ap.add_argument("--cache-dir", default=os.path.expanduser("~/.cache/centispace"))
    ap.add_argument("--min-age-s", type=float, default=7200.0,
                    help="fetch at most this often (CelesTrak updates a few times a day)")
    a = ap.parse_args()

    rows = {int(r["NORAD_CAT_ID"]): r for r in csv.DictReader(open(fetch(a.cache_dir, a.min_age_s)))}
    catalogue = rows
    rows = merge_own(catalogue, os.path.join(a.cache_dir, OWN_CSV))
    db = json.load(open(a.db))["satellites"]
    entries = []
    for name, e in sorted(db.items(), key=lambda kv: kv[0]):
        m = NAME.match(name)
        if not m or not isinstance(e, dict):
            continue
        entries.append((name, int(e.get("norad") or m.group(2)), m.group(3)))
    missing = sorted({n for _, n, _ in entries if n not in rows})
    if missing:
        log("not in the catalogue: %s; %s left as it was" % (missing, a.out))
        return 1
    out = []
    for name, norad, code in entries:
        l1, l2 = tle_lines(rows[norad])
        cat = norad + (DATA_CATNUM_OFFSET if code == "P2" else 0)
        out += [name, with_catnum(l1, cat), with_catnum(l2, cat)]
    text = "\n".join(out) + "\n"
    if os.path.exists(a.out) and open(a.out).read() == text:
        return 0
    with open(a.out + ".tmp", "w") as f:
        f.write(text)
    os.replace(a.out + ".tmp", a.out)
    epochs = sorted(rows[n]["EPOCH"][:16] for n in {n for _, n, _ in entries})
    own = sorted({n for _, n, _ in entries if rows[n] is not catalogue[n]})
    log("wrote %s: %d entries, %d satellites, epochs %s .. %s, on own elements: %s"
        % (a.out, len(entries), len({n for _, n, _ in entries}), epochs[0], epochs[-1], own or "none"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
