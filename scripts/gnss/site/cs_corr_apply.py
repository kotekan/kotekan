#!/usr/bin/env python3
"""CentiSpace table corrections: the measured per-pass terms, put on an uncorrected table.

    cs_corr_apply.py --staging PATH --out PATH --prior gx10_cs_orbit.json
                     [--live gx10_cs_live.json] [--db cs_db.json] [--watch SECONDS]
                     [--write-elements PATH]

CentiSpace broadcasts no usable orbit or clock, and its elements are off by ~0.1-0.2 s along
track, differently on every pass. A receiver that tracks the satellites (the gx10, later the
on-site clone) measures per pass an along-track shift dt, and per satellite a clock line and a
radial/normal frame (products gx10-cs-orbit/1 and gx10-cs-live/1). This tool puts them on the
table the broker reads:

  --staging  a table from gw_ephem_table.py (schema chord-gnss-gw-ephem/0): the grid is the
             elements alone. Nothing measured may be baked into it; a constant theta from the
             builder's database is removed when --db names that database.
  --out      the table the broker reads (schema chord-gnss-gw-ephem/1). Its records sit under
             "records_corr", each corrected record with a "corr" block that
             gnss_ephemeris._gw_state / _gw_clk apply at evaluation:
                 position(t) = orbit(t + along_dt_s) + dR_m * rhat + dN_m * nhat
                 clock(t)    = clk_s + corr.clk_s + corr.clk_rate * (t - corr.clk_ref_gpst)
             "records" holds one entry a reader without "corr" fails on (ValueError), so such a
             reader keeps its last table. This tool is the only writer of --out; the write is
             atomic and happens only when the content changes (the broker reloads on mtime).

Which term a record gets, per satellite (catalogue number; a satellite's second code is tabled
under catnum + 10000) and per pass:
  live    the live product's entry for that satellite when its fit window overlaps the record,
          it is confirmed (fitted from rows above 30 deg elevation at the tracking receiver),
          its halves agree and its dt error is within --max-dt-err.
  prior   else the slow product: the satellite's frame and clock line, with the dt of the same
          pass on an earlier day (the ground track repeats every dt_repeat_s; a pass within
          --match-min minutes of k repeats, the smallest k first; k = 0 is the same orbit seen
          at the other site), plus k times the satellite's own dt drift per repeat where two
          pairs of passes a repeat apart give one. The product lists only passes it could measure well, so a pass
          may be missing: then the dt the rest of the train had on that orbit (the satellites
          follow one ground track minutes apart and share most of dt) plus this satellite's
          usual offset from the train, else the median dt of its passes.
Prior terms are retired (KV 12-10: a day-ahead orbit never predicts well enough for CHORD to lock;
the site locks each satellite and its live fit is dead-reckoned): they are applied only with
--prior-terms. Every record carries a record-level clk_sigma_s, the one the broker's seed gate
reads (half a chip, 0.244 us at 2.046 Mcps): a live term's from its fit, NO_CLOCK_SIGMA_S on a
record without one, so the broker seeds it from its own search, never from the model.
A term is only applied to a record built from the SAME elements it was fitted against (TLE
epoch within 1 s): dt means nothing against other elements. --write-elements writes the
product's elements as a TLE file for the table builder, which keeps the two the same.
Records of satellites with no usable product are passed through untouched.
"""

import argparse
import calendar
import json
import math
import os
import statistics
import sys
import time

SCHEMA_OUT = "chord-gnss-gw-ephem/1"
GPS_EPOCH_UNIX = 315964800
GPS_UTC_LEAP = 18.0  # GPST - UTC, s; gnss_ephemeris.GPS_UTC_LEAP
SENTINEL = {
    "prn": "this table needs a reader with records_corr (gnss_ephemeris._gw_clk)",
    "corr_table": 1,
}
# A sweep step's clk_s is a few tens of us; a builder's baked theta is up to 1 ms.
BAKED_CLK_S = 50e-6
# The train's six satellites pass within ~54 min on one orbit; the next orbit is ~108 min on.
TRAIN_S = 3000.0
# A record without a live term: no usable clock, so the broker's seed gate (clk_sigma_s at most
# half a chip) leaves it to the search.
NO_CLOCK_SIGMA_S = 1e-3
# A live term's clock error over the pass: the fit's clock error and row scatter, and its dt error
# times a typical range rate where CHORD crosses (above ~30 deg elevation at ~1000 km).
LIVE_RDOT_MPS = 3000.0


def gpst_of_unix(u):
    return u - GPS_EPOCH_UNIX + GPS_UTC_LEAP


def unix_of_iso(s):
    return calendar.timegm(time.strptime(s, "%Y-%m-%dT%H:%M:%SZ"))


def iso(u):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(u))


def tle_epoch_unix(line1):
    """Unix time of a TLE's epoch (line 1, columns 19-32: YYDDD.DDDDDDDD)."""
    f = line1[18:32].strip()
    yy, doy = int(f[:2]), float(f[2:])
    year = 2000 + yy if yy < 57 else 1900 + yy
    return calendar.timegm((year, 1, 1, 0, 0, 0)) + (doy - 1.0) * 86400.0


def load_json(path):
    if not path:
        return None
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def norad_of(rec, sats):
    c = int(rec.get("catnum", -1))
    if str(c) in sats:
        return str(c)
    if str(c - 10000) in sats:
        return str(c - 10000)
    return None


def same_elements(rec, line1):
    if not line1 or "tle_epoch_gpst" not in rec:
        return False
    return abs(float(rec["tle_epoch_gpst"]) - gpst_of_unix(tle_epoch_unix(line1))) < 1.0


def clock_terms(line, off_us=0.0):
    """corr clock terms from a product clock line (theta_us at t_ref_unix, rate_ns_s): a record's
    clock is -theta, theta being the code's start after each GPST millisecond."""
    return {
        "clk_s": -(float(line["theta_us"]) + off_us) * 1e-6,
        "clk_rate": -float(line["rate_ns_s"]) * 1e-9,
        "clk_ref_gpst": gpst_of_unix(float(line["t_ref_unix"])),
    }


def train_dt(sats, norad, tca, repeat_s, match_s, max_k=4):
    """(dt, note) for a pass the product has no dt for: the median dt of the train's other
    satellites on that orbit (their passes within match_s of tca less k repeats, smallest k
    with two or more), plus this satellite's median offset from the train on the orbits where
    both were measured. None when no orbit has two others."""

    def others(t, skip):
        out = []
        for n, s in sats.items():
            if n == skip or s.get("status") != "ok":
                continue
            c = [p for p in s.get("passes") or [] if abs(p["t_unix"] - t) <= match_s]
            if c:
                out.append(min(c, key=lambda p: abs(p["t_unix"] - t))["dt_s"])
        return out

    off = []
    for p in sats[norad].get("passes") or []:
        o = others(p["t_unix"], norad)
        if len(o) >= 2:
            off.append(p["dt_s"] - statistics.median(o))
    bias = statistics.median(off) if off else 0.0
    for k in range(max_k + 1):
        o = others(tca - k * repeat_s, norad)
        if len(o) >= 2:
            return statistics.median(o) + bias, "train of %d + %d repeats, offset %+.3f s" % (len(o), k, bias)
    return None


def repeat_drift(passes, repeat_s, match_s):
    """dt's change over one ground-track repeat (s), the median over this satellite's pairs of
    the same pass one repeat apart; 0 with fewer than two pairs. Against fixed elements dt
    drifts with their mean-motion error: -0.015 to -0.067 s a day on 12-08."""
    d = []
    for q in passes:
        c = [p for p in passes if abs(q["t_unix"] - (p["t_unix"] + repeat_s)) <= match_s]
        if c:
            p = min(c, key=lambda p: abs(q["t_unix"] - (p["t_unix"] + repeat_s)))
            d.append(q["dt_s"] - p["dt_s"])
    return statistics.median(d) if len(d) >= 2 else 0.0


# A "poor" line (its fit's chi over the product's limit, e.g. ~1 us clock jumps at daily uploads)
# still predicts a pass to ~1.6 us, far closer than the table's base clock; a suspected clock step
# or no live passes is not used.
USABLE_STATUS = ("ok", "poor")
# A line is used up to this long after the satellite's newest pass in the product (the product's
# own window); its age at the pass goes into the corr as prior_age_h.
MAX_PRIOR_AGE_H = 72.0


def prior_term(rec, sat, repeat_s, match_s, max_k=4, sats=None, norad=None):
    """(corr, None) from the slow product's entry `sat` for this record, or (None, reason)."""
    if sat.get("status") not in USABLE_STATUS or "clock" not in sat or "frame" not in sat:
        return None, "product status %s" % sat.get("status")
    el = sat.get("elements") or [None, None, None]
    if not same_elements(rec, el[1]):
        return None, "elements differ"
    passes = sat.get("passes") or []
    if not passes:
        return None, "no passes"
    tca = float(rec.get("tca_unix", 0.5 * (rec["t0_gpst"] + rec["t1_gpst"]) - gpst_of_unix(0.0)))
    age_h = (tca - max(p["t_unix"] for p in passes)) / 3600.0
    if age_h > MAX_PRIOR_AGE_H:
        return None, "prior %.0f h old" % age_h
    best = None
    for k in range(max_k + 1):
        cand = [p for p in passes if abs(tca - (p["t_unix"] + k * repeat_s)) <= match_s]
        if cand:
            p = min(cand, key=lambda p: abs(tca - (p["t_unix"] + k * repeat_s)))
            drift = repeat_drift(passes, repeat_s, match_s) if k else 0.0
            best = (
                p["dt_s"] + k * drift,
                "pass %s + %d repeats" % (p["t_utc"], k) + (" %+.3f s drift" % (k * drift) if drift else ""),
                p.get("dt_err_s"),
            )
            break
    if best is None and sats is not None:
        tr = train_dt(sats, norad, tca, repeat_s, max(match_s, TRAIN_S), max_k)
        if tr is not None:
            best = (tr[0], tr[1], None)
    if best is None:
        best = (statistics.median(p["dt_s"] for p in passes), "median of %d passes" % len(passes), None)
    c = {"along_dt_s": round(float(best[0]), 4), "dR_m": sat["frame"]["dR_m"], "dN_m": sat["frame"]["dN_m"]}
    c.update(clock_terms(sat["clock"]))
    c.update(src="prior", dt_from=best[1], dt_err_s=best[2], prior_age_h=round(age_h, 1))
    if sat.get("status") != "ok":
        c["prior_status"] = sat["status"]
    return c, None


def live_term(rec, e, max_dt_err, min_rows, pad_s=120.0):
    """(corr, None) from the live product's entry `e` when it is this record's pass and good
    enough, else (None, reason)."""
    if not e.get("confirmed_utc"):
        return None, "not confirmed"
    if e.get("dt_halves_flag"):
        return None, "halves disagree"
    if e.get("dt_basis", "el30") != "el30":
        return None, "no high-elevation rows yet"
    if e.get("dt_err_s") is None or e["dt_err_s"] > max_dt_err or e.get("n_rows", 0) < min_rows:
        return None, "dt error %s over %d rows" % (e.get("dt_err_s"), e.get("n_rows", 0))
    if abs(e["dt_s"]) > 1.0:
        return None, "dt %+.2f s implausible" % e["dt_s"]
    if not same_elements(rec, (e.get("elements") or {}).get("line1")):
        return None, "elements differ"
    w0, w1 = (gpst_of_unix(unix_of_iso(x)) for x in e["fit_window_utc"])
    if w1 < rec["t0_gpst"] - pad_s or w0 > rec["t1_gpst"] + pad_s:
        return None, "another pass"
    c = {"along_dt_s": e["dt_s"], "dR_m": e["frame"]["dR_m"], "dN_m": e["frame"]["dN_m"]}
    c.update(clock_terms(e["clock_line"], e.get("clk_off_us", 0.0)))
    c.update(src="live", dt_from="fit %s..%s" % tuple(e["fit_window_utc"]), dt_err_s=e["dt_err_s"],
             clk_off_us=e.get("clk_off_us"), n_rows=e.get("n_rows"))
    return c, None


def live_sigma_s(c, e):
    """A live term's clock sigma (s): its fit's clock error, row scatter and dt error."""
    clk = float(e.get("clk_err_us") or 0.0) * 1e-6
    rms = float(e.get("rms_us") or 0.0) * 1e-6
    dt = float(c["dt_err_s"]) * LIVE_RDOT_MPS / 299792458.0
    return math.sqrt(clk * clk + rms * rms + dt * dt)


def db_theta(db):
    """{record name: theta_s} the staging table's builder baked into clk_s (its --db)."""
    out = {}
    for name, s in ((db or {}).get("satellites") or {}).items():
        if "theta_us" in s:
            out[name] = s["theta_us"] * 1e-6
    return out


def apply(staging, prior, live, db=None, max_dt_err=0.015, min_rows=30, match_s=1800.0, prior_terms=False):
    """(doc, counts): the corrected table from the staging doc and the products; prior terms only
    with prior_terms."""
    sats = (prior or {}).get("satellites") or {}
    lsats = (live or {}).get("satellites") or {}
    repeat_s = float((prior or {}).get("dt_repeat_s", 86400 + 21.3 * 60))
    baked = db_theta(db)
    counts, recs = {}, []

    def note(k):
        counts[k] = counts.get(k, 0) + 1

    for r in staging.get("records", []):
        r = dict(r)
        r["clk_sigma_s"] = NO_CLOCK_SIGMA_S
        n = norad_of(r, sats)
        if n is None:
            note("no product")
            recs.append(r)
            continue
        c, why = (None, "no live entry")
        if n in lsats:
            c, why = live_term(r, lsats[n], max_dt_err, min_rows)
        if c is None and not prior_terms:
            note("no live term: " + why)
            recs.append(r)
            continue
        if c is None:
            c, why_p = prior_term(r, sats[n], repeat_s, match_s, sats=sats, norad=n)
            if c is None:
                note("uncorrected: " + why_p)
                recs.append(r)
                continue
            c["live_not_used"] = why
        base = -baked[r["name"]] if r.get("name") in baked else 0.0
        clk0 = float(r.get("clk_s", 0.0)) - base
        if abs(clk0) > BAKED_CLK_S:
            note("uncorrected: clk_s holds a baked theta (give --db)")
            recs.append(r)
            continue
        r["clk_s"] = clk0
        r["corr"] = c
        if c["src"] == "live":
            r["clk_sigma_s"] = round(live_sigma_s(c, lsats[n]), 10)
        note(c["src"] + {"med": " (median dt)", "tra": " (train dt)"}.get(c["dt_from"][:3], ""))
        recs.append(r)
    doc = {k: v for k, v in staging.items() if k != "records"}
    doc.update(
        schema=SCHEMA_OUT,
        records=[SENTINEL],
        records_corr=recs,
        corr_sources={
            "staging_created_unix": staging.get("created_unix"),
            "prior_generated_utc": (prior or {}).get("generated_utc"),
            "live_generated_utc": (live or {}).get("generated_utc"),
        },
    )
    return doc, counts


def content_key(doc):
    """What must differ for a rewrite: everything but the live product's time stamp, which moves
    every few seconds while a pass is tracked."""
    d = dict(doc)
    d["corr_sources"] = {k: v for k, v in (doc.get("corr_sources") or {}).items() if k != "live_generated_utc"}
    return json.dumps(d, sort_keys=True)


def write_atomic(path, text):
    tmp = os.path.join(os.path.dirname(os.path.abspath(path)), "." + os.path.basename(path) + ".tmp")
    with open(tmp, "w") as fh:
        fh.write(text)
    os.replace(tmp, path)


def write_elements(path, prior):
    lines = []
    for s in ((prior or {}).get("satellites") or {}).values():
        el = s.get("elements")
        if el and len(el) == 3:
            lines += el
    if not lines:
        return False
    text = "\n".join(lines) + "\n"
    try:
        with open(path) as fh:
            if fh.read() == text:
                return False
    except OSError:
        pass
    write_atomic(path, text)
    return True


def run_once(a, log=print):
    staging = load_json(a.staging)
    if staging is None or "records" not in staging:
        log("staging table %s unreadable; --out left as it is" % a.staging)
        return False
    if "records_corr" in staging:
        log("staging table %s is already a corrected table; --out left as it is" % a.staging)
        return False
    prior = load_json(a.prior)
    if prior is None:
        log("prior %s unreadable; --out left as it is" % a.prior)
        return False
    live = load_json(a.live)
    if a.write_elements and write_elements(a.write_elements, prior):
        log("elements written to %s" % a.write_elements)
    doc, counts = apply(staging, prior, live, load_json(a.db), a.max_dt_err, a.min_rows, a.match_min * 60.0,
                        a.prior_terms)
    old = load_json(a.out)
    if old is not None and content_key(old) == content_key(doc):
        return False
    write_atomic(a.out, json.dumps(doc, separators=(",", ":")))
    terms = sorted(
        {(r["catnum"], r["corr"]["src"], r["corr"]["along_dt_s"]) for r in doc["records_corr"] if "corr" in r}
    )
    log(
        "%s written: %d records (%s); %s"
        % (
            a.out,
            len(doc["records_corr"]),
            ", ".join("%d %s" % (v, k) for k, v in sorted(counts.items())),
            " ".join("%d:%s%+.3f" % (c, s[0], d) for c, s, d in terms),
        )
    )
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--staging", required=True, help="uncorrected table (gw_ephem_table.py)")
    ap.add_argument("--out", required=True, help="the table the broker reads")
    ap.add_argument("--prior", required=True, help="gx10-cs-orbit/1 product")
    ap.add_argument("--live", help="gx10-cs-live/1 product")
    ap.add_argument("--db", help="the staging builder's satellite database, to take its theta back out of clk_s")
    ap.add_argument("--max-dt-err", type=float, default=0.015, help="largest live dt error used (s)")
    ap.add_argument("--min-rows", type=int, default=30, help="fewest fit rows of a live entry used")
    ap.add_argument("--match-min", type=float, default=30.0, help="pass matching window for the prior's dt (min)")
    ap.add_argument("--prior-terms", action="store_true", help="apply the retired prior terms too (rollback only)")
    ap.add_argument("--write-elements", help="write the product's elements to this TLE file for the builder")
    ap.add_argument("--watch", type=float, default=0.0, help="poll the inputs every SECONDS and rewrite on change")
    a = ap.parse_args(argv)

    def log(msg):
        print("[cs-corr %s] %s" % (time.strftime("%H:%M:%S", time.gmtime()), msg), flush=True)

    if not a.watch:
        run_once(a, log)
        return 0
    seen = None
    while True:
        m = []
        for p in (a.staging, a.prior, a.live, a.db):
            try:
                m.append(os.stat(p).st_mtime_ns if p else 0)
            except OSError:
                m.append(-1)
        if m != seen:
            seen = m
            try:
                run_once(a, log)
            except Exception as e:  # a bad input must not stop the watch; --out keeps its last content
                log("not applied (%s: %s); --out left as it is" % (type(e).__name__, e))
        time.sleep(a.watch)


if __name__ == "__main__":
    sys.exit(main())
