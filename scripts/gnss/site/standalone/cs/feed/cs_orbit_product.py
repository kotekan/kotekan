#!/usr/bin/env python3
"""CentiSpace-1 G05 orbit/clock product from the gx10's LIVE tracker, for the site (prototype of
the on-site standalone's feed).

    cs_orbit_product.py [--days 3] [--push] [--dest HOST:DIR/ --ssh-config FILE]

1. live_theta.py on each of the last --days UTC days that has a cs_1176 obs log (redone for
   today and whenever the log is newer than its output): per-second code arrivals -> theta.
2. fitlive.py over those days with dR/dN held at frame.json: per satellite one linear clock,
   a dt per pass; passes with rms over 1 us are left out (slipped/false locks).
3. Writes outbox/gx10_cs_orbit.json (schema gx10-cs-orbit/1, below) and a dated copy, updates
   outbox/gx10_products.json (the manifest of every gx10 product), and with --push rsyncs the
   changed files to --dest through temporary names.

The product holds satellite parameters only: elements, frame, clock lines, dt per pass with
its time. Nothing about the gx10's position (no elevations, no site).
"""
import argparse, datetime as dt, glob, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.join(HERE, "..", "analysis")
CS_DIR = os.environ.get("GNSS_CS_DIR", "/home/lwlab/gnss/bladerf/cs")  # writable: outbox, work, live
OBS = os.environ.get("GNSS_OBS_DIR", "/home/lwlab/gnss/bladerf/obs")
OUTBOX = os.path.join(CS_DIR, "feed", "outbox")
WORK = os.path.join(CS_DIR, "feed", "work")
SCHEMA = "gx10-cs-orbit/1"
# NORAD -> (pilot P1 G2 shift, data P2 G2 shift); replica PRN = shift + 1 (kotekan CS_1176).
CODES = {"69582": (24, 1364), "69583": (52, 1367), "69588": (238, 1695),
         "69584": (455, 1964), "69636": (461, 1523), "69587": (1436, 225)}
REPEAT_S = 86400 + 21.3 * 60
iso = lambda u: dt.datetime.fromtimestamp(u, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

CONVENTIONS = {
    "theta_us": "the satellite's code chip-0 transmit time minus GPST, modulo 1 ms, in us. P1 (pilot) "
                "and P2 (data) share it; both are 2046-chip B1I-family Gold codes at 2.046 Mcps, P2 in "
                "quadrature (P2 = P1 * exp(-i pi/2) on non-inverted baseband), 0.5 ms BPSK symbols.",
    "clock": "theta(t) = theta_us + rate_ns_s * 1e-3 * (t - t_ref_unix)  [us; t in Unix s, UTC]",
    "orbit": "position(t) = SGP4(elements, t + dt_s) + dR_m * rhat + dN_m * nhat; rhat radial, nhat the "
             "orbit normal (r x v_inertial, normalised). theta depends on the frame (dR, dN): use them "
             "together; a 100 m change in dR moves theta by up to ~0.3 us.",
    "dt_s": "along-track time shift of the elements; > 0 = satellite ahead. Measured per pass at the "
            "gx10 against the clock line, from rows above min_el_deg at the receiver only; a pass "
            "without enough such rows is not listed (its dt is not trustworthy: one was 0.11 s off). The same pass recurs ~21.3 min later each day (dt_repeat_s) and "
            "its dt changed 0.01-0.05 s day to day (12-06 -> 12-07, one day pair). A pass's dt is the "
            "satellite's: DRAO's own fits of the same orbits agree to 0.020 s rms (9 pairs, 12-07), so "
            "it transfers between sites; theta and dR/dN do not transfer without their frame.",
    "range_model": "light time and Earth rotation solved; troposphere 2.4 m / sin(el); no ionosphere.",
    "code_phase": "predicted arrival of chip 0 at a receiver = theta(t_tx) + transmit time, modulo 1 ms, "
                  "with t_tx from the orbit above.",
}


def sh(cmd):
    r = subprocess.run(cmd, cwd=AN, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError("%s failed: %s" % (cmd[1], r.stderr[-800:]))
    return r.stdout


def days_wanted(n):
    today = dt.datetime.now(dt.timezone.utc).date()
    out = []
    for i in range(n - 1, -1, -1):
        d = (today - dt.timedelta(days=i)).strftime("%Y%m%d")
        if os.path.exists(os.path.join(OBS, "cs_1176_%s.jsonl" % d)):
            out.append(d)
    return out


def refresh_theta(day):
    obs = os.path.join(OBS, "cs_1176_%s.jsonl" % day)
    outs = glob.glob(os.path.join(CS_DIR, "analysis", "live", "live_*_%s.npz" % day))
    if outs and min(os.path.getmtime(o) for o in outs) > os.path.getmtime(obs):
        return "cached"
    return sh([sys.executable, "live_theta.py", day]).strip().splitlines()[0]


def elements():
    lines = [l.rstrip("\n") for l in open(os.environ.get("GNSS_CS_ELEMENTS") or os.path.join(AN, "cs05.tle")) if l.strip()]
    out, epoch = {}, None
    for i in range(0, len(lines) - 2, 3):
        norad = lines[i + 1][2:7].strip()
        out[norad] = [lines[i], lines[i + 1], lines[i + 2]]
    return out


def build(fitj, frame, days):
    F = json.load(open(fitj))
    tle = elements()
    sats = {}
    for name, (g1, g2) in CODES.items():
        L = F["lines"].get(name)
        fr = frame["lines"][name]
        s = {"norad": int(name), "pilot_prn": g1 + 1, "data_prn": g2 + 1, "g2_shift": [g1, g2],
             "elements": tle.get(name)}
        if L is None:
            # fit_failed: fitlive could not fit this satellite (its error is kept); not usable.
            s["status"] = "fit_failed" if name in F.get("failed", {}) else "no live passes"
            if name in F.get("failed", {}):
                s["error"] = F["failed"][name]
            sats[name] = s
            continue
        P = sorted([p for p in F["passes"] if str(p["norad"]) == name], key=lambda p: p["tca_unix"])
        s["frame"] = {"dR_m": fr["dR_m"], "dN_m": fr["dN_m"], "held": True}
        s["clock"] = {"theta_us": L["theta_us"], "t_ref_unix": L["t_ref_unix"], "t_ref_utc": L["t_ref_utc"],
                      "rate_ns_s": L["rate_ns_s"], "rate_err_ns_s": L["rate_err"], "rms_us": L["rms_us"],
                      "chi": L["chi"], "n_rows": L["n"], "n_pass": len(P),
                      "span_utc": [P[0]["tca_utc"], P[-1]["tca_utc"]] if P else None}
        s["passes"] = [{"t_utc": p["tca_utc"], "t_unix": p["tca_unix"], "dt_s": p["dt_s"], "dt_err_s": p["dt_err"],
                        "clk_resid_us": p["clk_resid_us"], "rms_us": p["rms_us"], "n_rows": p["n"]} for p in P]
        if L.get("passes_left_out"):
            s["passes_left_out"] = sorted(L["passes_left_out"])
        ok = len(P) >= 2 and L["rms_us"] < 1.0 and L["chi"] < 3.0
        s["status"] = "ok" if ok else "poor"
        sats[name] = s
    now = time.time()
    return {
        "schema": SCHEMA,
        "min_el_deg": frame.get("min_el_deg", 15.0),
        "producer": "gx10 live CentiSpace tracker (cs_1176 pilots), bladerf/cs/feed/cs_orbit_product.py",
        "generated_utc": iso(now), "generated_unix": round(now, 1),
        "days_used": days,
        "constellation": "CentiSpace-1 Group 05 (6 satellites, one train)",
        "carrier_hz": 1176450000.0, "chip_rate_hz": 2046000.0, "code_length": 2046,
        "conventions": CONVENTIONS,
        "frame_source": frame["source"],
        "measurement": "per-second tracker code phase (obs log) against GPST via the receiver clock from "
                       "GPS L5 (whole ms from L2C); ~600 rows per pass. Each row carries a uniform error up to 0.08 us (low "
                       "Doppler) .. 1.2 us (>16 kHz) from the record's float32 Doppler (zero mean, weighted); "
                       "per-pass dt formal error ~0.002-0.005 s, but halves of a pass disagree by 0.05-0.15 s on "
                       "a third of passes: take ~0.03-0.05 s. Clock line to ~0.1 us against the raw-capture fits (12-07). "
                       "Consumer: scripts/gnss/site/cs_corr_apply.py puts these terms on the broker's table.",
        "dt_repeat_s": REPEAT_S,
        "satellites": sats,
    }


def write_atomic(path, obj):
    tmp = os.path.join(os.path.dirname(path), "." + os.path.basename(path) + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")
    os.replace(tmp, path)


def manifest(prod_name, prod):
    path = os.path.join(OUTBOX, "gx10_products.json")
    try:
        m = json.load(open(path))
    except (OSError, ValueError):
        m = {"what": "Products the gx10 sends the site (gnss_tunnel/oddsats/gx10_nav/). One entry per "
                     "file family; 'latest' is overwritten, dated copies are kept.", "products": {}}
    m["products"]["centispace_orbit"] = {
        "latest": prod_name, "schema": prod["schema"], "generated_utc": prod["generated_utc"],
        "satellites": {k: v["status"] for k, v in prod["satellites"].items()},
        "about": "CentiSpace-1 G05: elements + held dR/dN frame + linear clock (theta, rate) + dt per pass"}
    m["products"].setdefault("r25_rinex", {
        "latest": "gx10_decoded_YYYYDDD.rnx", "schema": "RINEX 3.04 nav, GLONASS R25 (COSMOS 2433, k=8)",
        "about": "decoded L2OF ephemerides; gnss-oddsat-nav.service pushes them when R25 is decoded"})
    m["products"].setdefault("c58_clock", {
        "latest": "gx10_clock.json", "schema": "one-off 11-29",
        "about": "BeiDou-3S M2-S (C58) clock af0/af1 from the B3I code phase"})
    m["updated_utc"] = prod["generated_utc"]
    write_atomic(path, m)
    return path


def push(files, dest, ssh_config):
    ssh = "ssh -o BatchMode=yes" + (" -F " + ssh_config if ssh_config else "")
    cmd = ["rsync", "-a", "--chmod=F644", "-e", ssh] + files + [dest]
    subprocess.run(cmd, check=True, timeout=120)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--days", type=int, default=3)
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--dest", default="chord-gnss:/home/gnss_tunnel/oddsats/gx10_nav/")
    ap.add_argument("--ssh-config", default="/home/lwlab/.ssh/chord_gnss_tunnel.config")
    a = ap.parse_args()
    os.makedirs(WORK, exist_ok=True)
    days = days_wanted(a.days)
    if not days:
        print("no cs_1176 obs logs"); return 1
    for d in days:
        print(d, refresh_theta(d))
    frame = json.load(open(os.path.join(HERE, "frame.json")))
    fitj = os.path.join(WORK, "fitlive.json")
    args = [sys.executable, "fitlive.py"] + days + ["--hold-drdn", os.path.join(HERE, "frame.json"), "--out", fitj]
    if frame.get("min_el_deg"):
        args += ["--min-el", str(frame["min_el_deg"])]
    if frame.get("since_utc", {}).get("all"):
        args += ["--since", str(dt.datetime.fromisoformat(frame["since_utc"]["all"].replace("Z", "+00:00")).timestamp())]
    # A satellite whose clock stepped (at an upload) has its line fitted from then on only.
    for sat, t in frame.get("since_utc", {}).items():
        if sat != "all":
            args += ["--since-sat", "%s=%s" % (sat, dt.datetime.fromisoformat(t.replace("Z", "+00:00")).timestamp())]
    print(sh(args).strip())
    prod = build(fitj, frame, days)
    latest = os.path.join(OUTBOX, "gx10_cs_orbit.json")
    try:
        old = json.load(open(latest))
    except (OSError, ValueError):
        old = None
    # A clock step shows as the new line missing the previous product's at its newest pass. A
    # satellite without a line this run carries the last one forward (last_clock), so a step
    # across the gap is still caught when its line returns.
    for name, s in prod["satellites"].items():
        os_ = (old or {}).get("satellites", {}).get(name, {})
        o = os_.get("clock") or os_.get("last_clock")
        c = s.get("clock")
        if o and not c:
            s["last_clock"] = o
        if o and c:
            t = c["t_ref_unix"]
            d = (c["theta_us"] - (o["theta_us"] + o["rate_ns_s"] * 1e-3 * (t - o["t_ref_unix"])) + 500) % 1000 - 500
            s["clock"]["vs_previous_us"] = round(d, 3)
            if abs(d) > 2.0:
                s["status"] = "clock_step_suspect"
    write_atomic(latest, prod)
    dated = os.path.join(OUTBOX, "gx10_cs_orbit_%s.json" % prod["generated_utc"][:10].replace("-", ""))
    write_atomic(dated, prod)
    man = manifest(os.path.basename(latest), prod)
    for name, s in prod["satellites"].items():
        c = s.get("clock", {})
        print("%s %-18s theta %s @ %s rate %s (%s passes)%s" % (
            name, s["status"], c.get("theta_us"), c.get("t_ref_utc"), c.get("rate_ns_s"), c.get("n_pass"),
            ("  vs prev %+.3f us" % c["vs_previous_us"]) if "vs_previous_us" in c else ""))
    if a.push:
        push([latest, dated, man], a.dest, a.ssh_config)
        print("pushed to", a.dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
