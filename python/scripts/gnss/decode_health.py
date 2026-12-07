"""Broker nav-decode health export: the data behind the viewer's decode-health panel.

Every broker that decodes a nav message (--decode-health-file) publishes, per (signal, PRN),
what it already computes on the 60 s health cadence -- whether the satellite is synced, whether
a full ephemeris was extracted, the BRDC-agreement residual (`dpos_m`), and how fresh the
decode is. One JSON object per broker chain, atomically replaced. The broker only writes; the
viewer server (livebeam_server.py, /decode_health) reads the directory and merges it with
read_all.

Why a file: the viewer runs on the same host, a tmp+rename file means a reader never sees a
half-written object, and no reader can reach into the broker's control loop.

Current state only -- history is the logger's job. Absent is `null`, never 0.
"""

import json
import os

SCHEMA = 1

# The constellation and frequency band each decoded signal sits on, so the viewer groups them
# without re-deriving it. Keyed by the `signal` string the broker observes under; a signal not
# listed is exported with the writer's sys and band "?". The band is the viewer's frequency
# group named by its GPS signal: L1 at or above 1.40 GHz, L2 from 1.22 GHz, L5 below that,
# which takes the whole E5/B2 complex (E5a, E5b, B2a, B2b).
SIGNAL_BAND = {
    "GPS_L1_LNAV": ("G", "L1"),
    "GPS_L1CD_CNAV2": ("G", "L1"),
    "GPS_L2C_CNAV": ("G", "L2"),
    "GPS_L5_CNAV": ("G", "L5"),
    "GAL_E1B_INAV": ("E", "L1"),
    "GAL_E5AI_FNAV": ("E", "L5"),
    "GAL_E5BI_INAV": ("E", "L5"),
    "BDS_B1C_BCNAV1": ("C", "L1"),
    "BDS_B2A_BCNAV2": ("C", "L5"),
    "BDS_B2B_BCNAV3": ("C", "L5"),
    "BDS_B3I_D1": ("C", "L2"),
    "SBAS_L5_DFMC": ("S", "L5"),
    "GLO_L2OF": ("R", "L2"),
    "GLO_L3OC_NAV": ("R", "L5"),
    "GAL_E6B_CNAV": ("E", "L2"),
    "GW_1202": ("W", "L5"),
    "GW_CSK": ("W", "L5"),
}


class DecodeHealthWriter:
    """Accumulates per-(signal, PRN) decode health during a broker cycle, publishes one JSON.

    Failure-tolerant by construction (this rides the live seed loop): a broken writer that
    silently publishes nothing is acceptable; one that raises into the broker is an outage.
    """

    def __init__(
        self,
        path,
        chain,
        sys=None,
        log=None,
        flush_s=5.0,
        stale_sat_s=300.0,
        dead_decode_s=1800.0,
    ):
        self.path = path
        self.chain = chain
        self.sys = sys
        self._log = log or (lambda m: None)
        self.flush_s = float(flush_s)
        self.stale_sat_s = float(stale_sat_s)
        self.dead_decode_s = float(dead_decode_s)
        self._last = 0.0
        # _sats persists across flushes, failed ones included: observe() runs on the 60 s
        # health cadence but flush() every broker cycle. A sat not re-observed for stale_sat_s
        # is dropped (set, or its decoder gone).
        self._sats = {}  # (signal, prn) -> field dict (current state)
        self._seen_t = (
            {}
        )  # (signal, prn) -> wall-clock t of last observe (for aging out)
        self._count = {}  # (signal, prn) -> last seen monotonic decode count
        self._decode_t = {}  # (signal, prn) -> wall-clock t when count last increased
        self._fails = 0

    def observe(self, signal, prn, t_now, count=None, **fields):
        """Record one satellite's decode state for `signal`.

        `count` is any monotonic per-satellite decode counter (decoded subframes / pages /
        messages). The writer times when it last increased and reports the age as `last_s` --
        the "last decode" metric (a synced-but-stalled sat reads old, not fresh).
        """
        try:
            key = (str(signal), int(prn))
            rec = self._sats.setdefault(key, {})
            rec.update(fields)
            self._seen_t[key] = float(t_now)
            if count is not None:
                prev = self._count.get(key)
                if prev is None or count > prev:
                    self._decode_t[key] = float(t_now)
                self._count[key] = count
        except Exception:
            pass

    def flush(self, t_now, force=False):
        """Atomically replace the file. Rate-limited; never raises."""
        if not self.path:
            return False
        try:
            if not force and t_now - self._last < self.flush_s:
                return False
            self._last = t_now
            # Age out a satellite when the decoder drops it (not re-observed within stale_sat_s)
            # or when its decode count has been frozen for dead_decode_s: a set or false-lock
            # sat stays in the decoder's PRN dict and keeps being observed with a static count,
            # so observe-based aging alone would keep it at last_s ~= uptime. dead_decode_s is
            # generous so a slow-but-alive weak sat survives between its infrequent decodes.
            for key in list(self._seen_t):
                seen = self._seen_t.get(key, 0.0)
                dec = self._decode_t.get(key, seen)
                if (t_now - seen > self.stale_sat_s) or (
                    t_now - dec > self.dead_decode_s
                ):
                    for d in (self._sats, self._seen_t, self._count, self._decode_t):
                        d.pop(key, None)
            sats = []
            for (sig, prn), f in sorted(self._sats.items()):
                band = SIGNAL_BAND.get(sig, (self.sys, "?"))
                row = {"signal": sig, "sys": band[0], "band": band[1], "prn": prn}
                dt = self._decode_t.get((sig, prn))
                row["last_s"] = round(t_now - dt, 1) if dt is not None else None
                row.update(f)
                sats.append(row)
            rec = {
                "schema": SCHEMA,
                "t": round(float(t_now), 3),
                "chain": self.chain,
                "sys": self.sys,
                "sats": sats,
            }
            d = os.path.dirname(self.path)
            if d:
                try:
                    os.makedirs(d, exist_ok=True)
                except Exception:
                    pass
            tmp = "%s.tmp.%d" % (self.path, os.getpid())
            with open(tmp, "w") as fp:
                json.dump(rec, fp, separators=(",", ":"))
                fp.write("\n")
            os.replace(tmp, self.path)
            return True
        except Exception as e:
            self._fails += 1
            if self._fails & (self._fails - 1) == 0:  # powers of two only
                self._log("decode-health export failed (%d): %s" % (self._fails, e))
            return False


def _read_one(path, max_age_s, t_now):
    try:
        with open(path) as f:
            rec = json.load(f)
        if not isinstance(rec, dict) or rec.get("schema") != SCHEMA:
            return None
        if max_age_s is not None and t_now is not None:
            if t_now - float(rec.get("t", 0.0)) > max_age_s:
                return None
        return rec
    except Exception:
        return None


def read_all(dirpath, max_age_s=120.0, t_now=None):
    """Merge every fresh broker file under `dirpath` into a per-signal view for the viewer:

        {"signals": {sig: {"sys","band","n_sats","n_sync","n_eph","worst_dpos_m",
                           "median_dpos_m","newest_decode_s","oldest_decode_s","n_stale",
                           "sats":[row,...]}},
         "chains": [{"chain","t_age_s"}...],    (chains is empty unless t_now is given)
         "n_files": int}

    With t_now given, a file older than max_age_s (broker died / no fresh publish) is dropped,
    not served -- the viewer then shows the signal going dark on a decode outage. n_files
    counts the broker files present, fresh or not, so the viewer can tell "no broker writes
    decode health" (0) from "every writer has gone stale".
    """
    import statistics

    out_sig, chains = {}, []
    try:
        names = sorted(n for n in os.listdir(dirpath) if n.endswith(".json"))
    except Exception:
        return {"signals": {}, "chains": [], "n_files": 0}
    for n in names:
        rec = _read_one(os.path.join(dirpath, n), max_age_s, t_now)
        if rec is None:
            continue
        if t_now is not None:
            chains.append(
                {
                    "chain": rec.get("chain"),
                    "t_age_s": round(t_now - float(rec.get("t", 0.0)), 1),
                }
            )
        for s in rec.get("sats", []):
            sig = s.get("signal")
            if sig is None:
                continue
            g = out_sig.setdefault(
                sig, {"sys": s.get("sys"), "band": s.get("band"), "sats": []}
            )
            g["sats"].append(s)
    for sig, g in out_sig.items():
        rows = g["sats"]
        rows.sort(key=lambda r: r.get("prn") or 0)
        dpos = [r["dpos_m"] for r in rows if r.get("dpos_m") is not None]
        last = [r["last_s"] for r in rows if r.get("last_s") is not None]
        g["n_sats"] = len(rows)
        g["n_sync"] = sum(1 for r in rows if r.get("synced"))
        g["n_eph"] = sum(1 for r in rows if r.get("eph"))
        g["worst_dpos_m"] = max(dpos) if dpos else None
        g["median_dpos_m"] = statistics.median(dpos) if dpos else None
        # newest_decode_s is the liveness number (a set/false-lock straggler must not make an
        # active chain look dead); n_stale counts the stragglers (last decode > 300 s).
        g["newest_decode_s"] = min(last) if last else None
        g["oldest_decode_s"] = max(last) if last else None
        g["n_stale"] = sum(1 for x in last if x > 300)
    return {"signals": out_sig, "chains": chains, "n_files": len(names)}
