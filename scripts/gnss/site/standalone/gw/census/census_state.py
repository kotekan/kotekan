"""Per-satellite state for the site GuoWang census (SPEC.md section 3): unknown, candidate,
transmitting, silent, gone, moved by evidence in time order.

Evidence (dict t, sat, kind, src, ...): 'track' (a confirmed track from any source), 'miss' (a
covered pass or crossing without the satellite), 'support' (supporting only) and 'power_no_lane'
(CHORD saw power but no lane). A track beats every older miss. 'silent' needs the gate-on misses
since the last track to satisfy prod(p_miss(source)) <= 1/R, spanning at least one orbital
period. A miss within CONFLICT_S after a track is logged as a conflict and not counted.
"""
import math

from census_inputs import iso, parse_iso

CONFLICT_S = 2 * 3600.0
GONE_S = 3 * 86400.0
P_MISS_PRIOR = 0.2  # until a source has P_MISS_MIN_N covered passes of tracked satellites
P_MISS_MIN_N = 100
R_PRIOR = 9000.0  # ~300 covered passes a day for 30 days, until R is measured
KEEP_MISSES = 16
KEEP_EVID = 8


def bootstrap(name, cat, lib_entry):
    """A satellite's first state, from the library: transmitting -> transmitting,
    no_transmission -> silent, absent -> unknown."""
    st = {"transmitting": "transmitting", "no_transmission": "silent"}.get((lib_entry or {}).get("status"), "unknown")
    return dict(cat=cat, state=st, since=None, est_change=None, last_track=None, misses=[], probe=[],
                code_unheard=False, n=dict(A=0, C=0, W=0, G=0, U=0, N=0), last={}, south=False,
                track_lat_min=[], south_miss_lat=[], switch_lat=[], a=[], theta=[], theta_proposed=None,
                unexpected=[], gate=None, seen=None, lib=dict(status=(lib_entry or {}).get("status"),
                                                             g2=(lib_entry or {}).get("g2_phase"), pending=None))


def miss_product(misses, p_miss):
    return math.prod(p_miss.get(m["src"], P_MISS_PRIOR) for m in misses)


def stop_rule(misses, p_miss, R, period_s):
    """(holds, product, span s): prod p_miss <= 1/R over misses spanning >= one orbital period."""
    if not misses:
        return False, 1.0, 0.0
    p = miss_product(misses, p_miss)
    span = max(m["t"] for m in misses) - min(m["t"] for m in misses)
    return (p <= 1.0 / R and span >= period_s), p, span


def event(kind, t, sat, **kw):
    e = dict(t=iso(t), kind=kind, sat=sat)
    e.update({k: v for k, v in kw.items() if v is not None})
    return e


def apply(s, name, ev, p_miss, R, period_s, gate_lat, now):
    """Apply one evidence item to state s; returns the events it raises."""
    out = []
    t = ev["t"]
    old = s["state"]
    if ev["kind"] == "track":
        before = [m["t"] for m in s["misses"] + s["probe"] if m["t"] <= t]
        recent = [m for m in s["misses"] if t - CONFLICT_S <= m["t"] <= t]
        if recent:
            out.append(event("conflict", now, name, track=ev["text"], miss=recent[-1]["text"]))
            if ev.get("lat") and recent[-1].get("lat") and ev["lat"][0] >= gate_lat > recent[-1]["lat"][1]:
                out.append(event("gate_candidate", now, name, track_lat=ev["lat"], miss_lat=recent[-1]["lat"]))
        s["misses"] = [m for m in s["misses"] if m["t"] > t]
        s["probe"] = [m for m in s["probe"] if m["t"] > t]
        s["code_unheard"] = False
        s["last_track"] = max(s["last_track"] or 0.0, ev.get("t1", t))
        s["last"]["A"] = ev["text"]
        holds = stop_rule(s["misses"], p_miss, R, period_s)[0]
        if old != "transmitting" and not holds:
            est = [iso(max(before)) if before else None, iso(t)]
            out.append(event("start", now, name, **{"from": old, "to": "transmitting", "at": iso(t), "est_change_utc": est,
                                                    "evidence": [ev["text"]]}))
            s.update(state="transmitting", since=iso(t), est_change=est)
            s.pop("stop_from", None)
        return out
    if ev["kind"] == "miss":
        if s["last_track"] is not None and 0 <= t - s["last_track"] <= CONFLICT_S:
            out.append(event("conflict", now, name, track=s["last"].get("A"), miss=ev["text"]))
            return out
        if s["last_track"] is not None and t < s["last_track"]:
            return out  # older than the newest track: beaten
        m = dict(t=t, src=ev["src"], text=ev["text"], lat=ev.get("lat"))
        key = "probe" if ev.get("code_only") else "misses"
        s[key] = (s[key] + [m])[-KEEP_MISSES:]
        holds, p, span = stop_rule(s[key], p_miss, R, period_s)
        if key == "probe":
            if holds and not s["code_unheard"]:
                s["code_unheard"] = True
                out.append(event("implied_unheard", now, name, code=ev.get("code"), p=float("%.2g" % p),
                                 evidence=[x["text"] for x in s["probe"]][-KEEP_EVID:]))
            return out
        # CHORD sees a satellite only near its boresight, and many switch on and off by region (12-10
        # sweep: tracked satellites read no_power there too), so a stop needs a site miss: the site
        # judges the satellite's own code over its whole pass. The change is dated from the site's misses.
        site_t = [x["t"] for x in s[key] if x["src"] == "site"]
        if holds and old != "silent" and site_t:
            first = min(site_t)
            est = [iso(s["last_track"]) if s["last_track"] else None, iso(first)]
            out.append(event("stop", now, name, **{"from": old, "to": "silent", "at": iso(t), "est_change_utc": est,
                                                   "evidence": [x["text"] for x in s[key]][-KEEP_EVID:],
                                                   "p": float("%.2g" % p)}))
            s.update(state="silent", since=iso(t), est_change=est, stop_from=old)
        return out
    if ev["kind"] == "power_no_lane":
        s["last"]["chord"] = ev["text"]
        if old == "transmitting":
            out.append(event("flag_power_no_code", now, name, evidence=[ev["text"]]))
        elif old in ("silent", "unknown"):
            out.append(event("candidate", now, name, **{"from": old, "to": "candidate", "evidence": [ev["text"]]}))
            s.update(state="candidate", since=iso(t))
        return out
    if ev["kind"] == "support":
        s["last"]["support"] = ev["text"]
        if old == "unknown":
            out.append(event("candidate", now, name, **{"from": old, "to": "candidate", "evidence": [ev["text"]]}))
            s.update(state="candidate", since=iso(t))
    return out


def withdraw(s, name, t_from, text, now):
    """Drop the misses after t_from: the elements they were judged on were wrong (text says how).
    A stop from transmitting that rested on them goes back to transmitting. Returns the events."""
    kept = [m for m in s["misses"] if m["t"] <= t_from]
    if len(kept) == len(s["misses"]):
        return []
    s["misses"] = kept
    if s["state"] != "silent" or s.get("stop_from") != "transmitting" or parse_iso(s["since"]) <= t_from:
        return []
    s.update(state="transmitting", since=None, est_change=None)
    s.pop("stop_from", None)
    return [event("stop_withdrawn", now, name, **{"from": "silent", "to": "transmitting", "at": iso(now), "evidence": [text]})]


# --------------------------------------------------------------------------- the census's measured parameters


class Model:
    """The thresholds the census measures (spec 2.4, 3.3): per-satellite levels a[sat], their
    population median a_GW, sigma_model, the search's eta, the miss rates per source, R, R_chord,
    sigma_pop for theta, and the drift guard."""

    A_MIN_SATS = 5  # satellites with a level before a_GW is used
    SIGMA_MIN_N = 200  # C/N0 residual samples before sigma_model is used
    ETA_MIN_N = 20
    THETA_SIG0_US = 0.072  # gw_pass_feed.py: 48 full passes against the broadcast arcs
    THETA_MIN_N = 30

    def __init__(self, d=None):
        d = d or {}
        self.resid = d.get("resid", [])  # cn0 - shape per 10 s sample of tracked passes
        self.day = d.get("day", {})  # {YYYYMMDD: [cn0 - shape - a_GW_ref samples]} for the drift guard
        self.log_eta = d.get("log_eta", [])
        self.acq_e = d.get("acq_e", [])
        self.site_opp = d.get("site_opp", [])  # [t, sat, hit]
        self.chord_opp = d.get("chord_opp", [])  # [t, sat, outcome, sep]
        self.theta_d = d.get("theta_d", [])  # pass-to-pass theta differences of one satellite
        self.ref = d.get("ref")  # {beam_map, a_gw}: a_GW when the model was established on that map
        self.drift = d.get("drift", False)

    def state(self):
        return dict(resid=self.resid, day=self.day, log_eta=self.log_eta, acq_e=self.acq_e, site_opp=self.site_opp,
                    chord_opp=self.chord_opp, theta_d=self.theta_d, ref=self.ref, drift=self.drift)

    @staticmethod
    def median(v):
        v = sorted(v)
        n = len(v)
        return None if not n else (v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2]))

    def a_gw(self, sats):
        levels = [self.median(s["a"]) for s in sats.values() if s["a"]]
        return self.median(levels) if len(levels) >= self.A_MIN_SATS else None

    def sigma(self, a_gw):
        if a_gw is None or len(self.resid) < self.SIGMA_MIN_N:
            return None
        return 1.4826 * self.median([abs(x - a_gw) for x in self.resid])

    def eta(self):
        return 10.0 ** self.median(self.log_eta) if len(self.log_eta) >= self.ETA_MIN_N else 1.0

    def theta_sigma(self):
        if len(self.theta_d) < self.THETA_MIN_N:
            return self.THETA_SIG0_US
        return 1.4826 * self.median([abs(x) for x in self.theta_d]) / math.sqrt(2.0)

    @staticmethod
    def tracked_near(tracks, t, win):
        return any(abs(u - t) <= win for u in tracks)

    def p_miss(self, track_times, wilson):
        """{site, chord}: the Wilson upper bound of the miss rate over covered passes of
        satellites tracked within +-24 h; P_MISS_PRIOR until P_MISS_MIN_N such passes."""
        out, n_used = {}, {}
        for src, opp in (("site", self.site_opp), ("chord", self.chord_opp)):
            use = [o for o in opp if self.tracked_near(track_times.get(o[1], ()), o[0], 86400.0)]
            k = sum(1 for o in use if not self.hit(src, o))
            n_used[src] = len(use)
            out[src] = wilson(k, len(use))[1] if len(use) >= P_MISS_MIN_N else P_MISS_PRIOR
        return out, n_used

    @staticmethod
    def hit(src, o):
        return bool(o[2]) if src == "site" else o[2] in ("tracked", "power_no_lane")

    def R(self, now):
        """Covered opportunities per 30 days, all sources, from the last 2 days kept (R_PRIOR until
        6 h of them)."""
        ts = [o[0] for o in self.site_opp] + [o[0] for o in self.chord_opp if o[3] is not None]
        if not ts or now - min(ts) < 6 * 3600.0:
            return R_PRIOR
        return max(len(ts) / ((now - min(ts)) / 86400.0) * 30.0, 1.0)

    def r_chord(self, track_times, wilson, r_max=5.0):
        """min(r_max, the lower edge of the first 1 deg bin whose hit rate's Wilson upper bound is
        below 0.95), over crossings of satellites the site tracked within +-12 h. A bin with no
        such crossings is not rejected."""
        for b in range(int(r_max)):
            use = [o for o in self.chord_opp if o[3] is not None and b <= o[3] < b + 1
                   and self.tracked_near(track_times.get(o[1], ()), o[0], 43200.0)]
            if use and wilson(sum(1 for o in use if self.hit("chord", o)), len(use))[1] < 0.95:
                return float(b)
        return r_max

    def trim(self, now):
        self.resid = self.resid[-3000:]
        self.log_eta = self.log_eta[-500:]
        self.acq_e = self.acq_e[-500:]
        self.theta_d = self.theta_d[-500:]
        self.site_opp = [o for o in self.site_opp if o[0] >= now - 2 * 86400.0]
        self.chord_opp = [o for o in self.chord_opp if o[0] >= now - 30 * 86400.0][-3000:]
        keep = sorted(self.day)[-2:]
        self.day = {k: self.day[k][-2000:] for k in keep}
