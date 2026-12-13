"""Readers for the site GuoWang census (SPEC.md section 2.2). Everything here only reads.

Logs are read incrementally: each source keeps (path, dev, inode, offset) and takes only complete
lines; a shrink or a new inode starts again at 0, and one run reads at most max_bytes of a source.
Each reader reports a horizon: the time up to which its source has been read (the run's time at
the end of the file, else the newest time read), so no pass is judged on data not yet read.
"""
import calendar
import glob
import json
import os
import re
import time

import numpy as np

CHUNK = 16 << 20
FS, HOP = 122880000, 64


def iso(u):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(u))


def parse_iso(s):
    return float(calendar.timegm(time.strptime(s[:19], "%Y-%m-%dT%H:%M:%S")))


class Tail:
    """The new complete lines of a file, in chunks of at most CHUNK bytes ending at a newline.
    A file is the same one while its device, inode and first HEAD bytes are (an inode number can
    come back for a new file) and it has not shrunk. at_eof: what is left unread after the last
    chunk is less than CAUGHT_UP bytes (a line being written)."""

    CAUGHT_UP = 1 << 20
    HEAD = 64

    @classmethod
    def head(cls, path):
        with open(path, "rb") as fh:
            return fh.read(cls.HEAD).hex()

    def __init__(self, st=None):
        self.st = dict(st or {})
        self.at_eof = True

    def chunks(self, path, max_bytes, start_off=None):
        try:
            s = os.stat(path)
        except OSError:
            self.at_eof = True
            return
        st = self.st
        head = self.head(path)
        same = st.get("path") == path and st.get("dev") == s.st_dev and st.get("ino") == s.st_ino
        if not same or s.st_size < st.get("off", 0) or not head.startswith(st.get("head", "")[: 2 * min(st.get("off", 0), self.HEAD)]):
            off = 0
            if start_off is not None:
                off = start_off(path, s.st_size)
            self.st = st = dict(path=path, dev=s.st_dev, ino=s.st_ino, off=off, head=head)
        elif len(st.get("head", "")) < len(head):
            st["head"] = head
        budget = max_bytes
        with open(path, "rb") as fh:
            fh.seek(st["off"])
            while budget > 0:
                data = fh.read(min(CHUNK, budget))
                if not data:
                    break
                k = data.rfind(b"\n")
                if k < 0:
                    break
                st["off"] += k + 1
                budget -= k + 1
                yield data[: k + 1]
                if k + 1 < len(data):
                    fh.seek(st["off"])
            self.at_eof = os.fstat(fh.fileno()).st_size - st["off"] < self.CAUGHT_UP

    def mtime(self):
        try:
            return os.stat(self.st["path"]).st_mtime
        except (OSError, KeyError):
            return None


# --------------------------------------------------------------------------- obs rows

OBS_KEYS = ("t", "prn", "rec_hop", "dop_rec_hz", "cn0_prompt_dbhz")
_NUM = rb"(-?[0-9][0-9.eE+-]*|null)"
OBS_RE = {k: re.compile(rb'"%s":%s' % (k.encode(), _NUM)) for k in OBS_KEYS}
PROBE_PRNS = (1, 2, 3)


def empty_rows():
    return dict(t=np.zeros(0), prn=np.zeros(0, np.int32), rec_hop=np.zeros(0, np.int64), dop_rec_hz=np.zeros(0),
                cn0_prompt_dbhz=np.zeros(0, np.float32))


def parse_obs(chunk, hb=None):
    """Locked gw_1202 rows (prompt_lock, not a noise probe; gw_pass_feed.py's byte prefilters) of a
    chunk, as a dict of arrays. hb (a list): the whole seconds of the noise-probe rows (PRNs 1-3,
    any lock state) are appended to it: the observables' heartbeat."""
    out = {k: [] for k in OBS_KEYS}
    for line in chunk.split(b"\n"):
        if b'"noise_probe":true' in line:
            if hb is not None:
                t = first_t(line)
                if t is not None:
                    hb.append(float(int(t)))
            continue
        if b'"prompt_lock":true' not in line or b'"noise_probe":false' not in line:
            continue
        vals = []
        for k in OBS_KEYS:
            m = OBS_RE[k].search(line)
            vals.append(None if m is None or m.group(1) == b"null" else m.group(1))
        if vals[0] is None or vals[1] is None or vals[2] is None or vals[3] is None:
            continue
        for k, v in zip(OBS_KEYS, vals):
            out[k].append(np.nan if v is None else (int(v) if k in ("prn", "rec_hop") else float(v)))
    rows = empty_rows()
    if out["t"]:
        for k in OBS_KEYS:
            rows[k] = np.asarray(out[k], dtype=rows[k].dtype)
    return rows


def concat_rows(a, b):
    return {k: np.concatenate([a[k], b[k]]) for k in a}


def select_rows(rows, m):
    return {k: v[m] for k, v in rows.items()}


def first_t(line):
    m = OBS_RE["t"].search(line)
    return float(m.group(1)) if m and m.group(1) != b"null" else None


def offset_for_time(path, size, t0):
    """Byte offset of the first line with t >= t0 in a time-ordered jsonl file (bisection)."""
    lo, hi = 0, size
    with open(path, "rb") as fh:
        while hi - lo > 1 << 16:
            mid = (lo + hi) // 2
            fh.seek(mid)
            fh.readline()
            pos = fh.tell()
            line = fh.readline()
            t = first_t(line) if line else None
            if t is None or t >= t0:
                hi = mid
            else:
                lo = pos
        if lo:
            fh.seek(lo)
            fh.readline()
            lo = fh.tell()
    return lo


class ObsReader:
    """gw_1202 rows from OBS_DIR/gw_1202_YYYYMMDD.jsonl, one day file after the other. After a
    read, .hb holds the new noise-probe seconds (the heartbeat, parse_obs)."""

    def __init__(self, obs_dir, st=None, start_t=None):
        self.dir, self.tail = obs_dir, Tail((st or {}).get("tail"))
        self.start_t = start_t
        self.last_t = (st or {}).get("last_t")
        self.hb = np.zeros(0)

    def state(self):
        return dict(tail=self.tail.st, last_t=self.last_t)

    def files(self):
        return sorted(glob.glob(os.path.join(self.dir, "gw_1202_[0-9]*.jsonl")))

    def read(self, now, max_bytes):
        """(new rows, horizon)."""
        files = self.files()
        rows = empty_rows()
        if not files:
            return rows, now
        cur = self.tail.st.get("path")
        if cur not in files:
            day = time.strftime("%Y%m%d", time.gmtime(self.start_t if self.start_t else now))
            later = [f for f in files if f >= os.path.join(self.dir, "gw_1202_%s.jsonl" % day)]
            cur = later[0] if later else files[-1]
        budget = max_bytes
        hb = []
        while True:
            start = None
            if self.start_t is not None and self.tail.st.get("path") is None:
                t0 = self.start_t
                start = lambda p, size: offset_for_time(p, size, t0)
            got = 0
            for ch in self.tail.chunks(cur, budget, start):
                got += len(ch)
                rows = concat_rows(rows, parse_obs(ch, hb))
            budget -= got
            if len(rows["t"]):
                self.last_t = float(np.max(rows["t"]))
            nxt = [f for f in files if f > cur]
            if not self.tail.at_eof or not nxt or budget <= 0:
                break
            cur = nxt[0]
            self.tail.st = {}
            self.start_t = None
        self.hb = np.unique(np.asarray(hb, float))
        live = self.tail.at_eof and cur == files[-1]
        return rows, (now if live else (self.last_t or 0.0))


# --------------------------------------------------------------------------- broker log

NARROW_RE = re.compile(rb"\[broker gw_1202 (\d\d):(\d\d):(\d\d(?:\.\d+)?)\] narrowed search: (\d+) hints[^\n\[]*?-> (\d+)/(\d+) detectors")


def date_tods(tods, anchor_unix):
    """Unix times for a sequence of times of day (s), the last one anchored at or before
    anchor_unix (the file's mtime), counting a midnight backwards wherever the time of day drops by
    more than 12 h going forward."""
    out = np.zeros(len(tods))
    if not len(tods):
        return out
    day = np.floor(anchor_unix / 86400.0) * 86400.0
    if day + tods[-1] > anchor_unix + 60.0:
        day -= 86400.0
    for i in range(len(tods) - 1, -1, -1):
        if i < len(tods) - 1 and tods[i] - tods[i + 1] > 43200.0:
            day -= 86400.0
        out[i] = day + tods[i]
    return out


def newest(max_bytes):
    """A fresh start's offset: the newest max_bytes of the file."""
    return lambda p, size: max(0, size - max_bytes)


class BrokerReader:
    """The gw_1202 search's 'narrowed search' lines in sa-broker.log: the times the search was
    alive (hints pushed to at least one detector). The lines carry no date (date_tods)."""

    def __init__(self, path, st=None, from_start=False):
        self.path, self.tail = path, Tail((st or {}).get("tail"))
        self.last_t = (st or {}).get("last_t")
        self.from_start = from_start

    def state(self):
        return dict(tail=self.tail.st, last_t=self.last_t)

    def read(self, now, max_bytes):
        """(alive times, horizon)."""
        start = None if self.from_start else newest(max_bytes)
        tods, ok = [], []
        for ch in self.tail.chunks(self.path, max_bytes, start):
            for m in NARROW_RE.finditer(ch):
                tods.append(int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)))
                ok.append(int(m.group(5)) >= 1)
        anchor = self.tail.mtime() or now
        t = date_tods(np.asarray(tods), anchor)
        alive = t[np.asarray(ok, bool)] if len(t) else t
        if len(t):
            self.last_t = float(t[-1])
        return alive, (now if self.tail.at_eof else (self.last_t or 0.0))


# --------------------------------------------------------------------------- kotekan search detections

DET_RE = re.compile(rb"/gw_search: GnssChannelizedSearch\[/gw_search\]: PRN (\d+) snr ([0-9.]+) dop ([+-]?[0-9.]+) \| hop (\d+)")
# One pass over the stream: gw_search detections (with a hop: a time), its per-pass summary lines (no
# time) and the tracker's record epoch (frame0, logged at each kotekan start).
KOT_RE = re.compile(rb"/gw_search: GnssChannelizedSearch\[/gw_search\]: (?:PRN (\d+) snr ([0-9.]+) dop ([+-]?[0-9.]+) \| hop (\d+)"
                    rb"|(pass best snr))|record epoch from the TELESCOPE, frame0_utc ([0-9.]+)")
FRAME0_RE = re.compile(r"F-engine sample 0 at ([0-9.]+)")
PASS_RATE_MIN = 0.5  # a search interval is alive with at least half the pass lines pass_interval_s gives


def read_frame0(path):
    """The newest 'F-engine sample 0 at X' of the observables log (unix s), or None."""
    try:
        with open(path) as fh:
            found = FRAME0_RE.findall(fh.read())
    except OSError:
        return None
    return float(found[-1]) if found else None


def merge_segments(seg, gap=0.0):
    """Sorted, merged [t0, t1] segments (n, 2); segments closer than gap are joined."""
    seg = np.asarray(seg, float).reshape(-1, 2)
    if not len(seg):
        return seg
    seg = seg[np.argsort(seg[:, 0], kind="stable")]
    out = [list(seg[0])]
    for a, b in seg[1:]:
        if a <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return np.asarray(out, float)


class KotekanReader:
    """The gw_search's detections (every 'PRN .. snr .. | hop' line; the census applies its own SNR
    cut): (t, prn, snr, doppler), t = frame0 + hop * 64 / 122.88e6, and the times the search thread
    was passing (.srch, [t0, t1] segments): between two dated lines the search logged at least
    PASS_RATE_MIN of the 'pass best snr' lines its pass_interval_s gives (a dated line is itself a
    pass). frame0 is the stream's own record epoch (kept in the state), else the observables log's;
    with neither, nothing is consumed (the offset stays, the horizon holds)."""

    def __init__(self, path, frame0_log, st=None, from_start=False, pass_interval_s=2.0):
        st = st or {}
        self.path, self.frame0_log = path, frame0_log
        self.tail = Tail(st.get("tail"))
        self.last_t = st.get("last_t")
        self.frame0 = st.get("frame0")
        self.last_hop_t = st.get("last_hop_t")
        self.n_pass = int(st.get("n_pass", 0))
        self.from_start = from_start
        self.pass_interval_s = pass_interval_s
        self.srch = np.zeros((0, 2))
        self.undated = False

    def state(self):
        return dict(tail=self.tail.st, last_t=self.last_t, frame0=self.frame0, last_hop_t=self.last_hop_t, n_pass=self.n_pass)

    def _alive(self, t0, t1, n):
        return n >= PASS_RATE_MIN * (t1 - t0) / self.pass_interval_s - 1.0

    def read(self, now, max_bytes):
        saved = (dict(self.tail.st), self.last_t, self.frame0, self.last_hop_t, self.n_pass)
        start = None if self.from_start else newest(max_bytes)
        det, seg = [], []
        undated = False
        for ch in self.tail.chunks(self.path, max_bytes, start):
            for m in KOT_RE.finditer(ch):
                if m.group(6) is not None:
                    self.frame0 = float(m.group(6))
                    continue
                if m.group(5) is not None:
                    self.n_pass += 1
                    continue
                f0 = self.frame0 if self.frame0 is not None else read_frame0(self.frame0_log)
                if f0 is None:
                    undated = True
                    break
                self.frame0 = f0
                t = f0 + int(m.group(4)) * HOP / FS
                det.append((t, int(m.group(1)), float(m.group(2)), float(m.group(3))))
                if self.last_hop_t is not None and t >= self.last_hop_t and self._alive(self.last_hop_t, t, self.n_pass):
                    seg.append((self.last_hop_t, t))
                seg.append((t, t))
                self.last_hop_t, self.n_pass = t, 0
            if undated:
                break
        self.undated = undated
        if undated:
            (self.tail.st, self.last_t, self.frame0, self.last_hop_t, self.n_pass) = saved
            self.srch = np.zeros((0, 2))
            return np.zeros((0, 4)), (self.last_t or 0.0)
        if self.tail.at_eof and self.last_hop_t is not None:
            t_end = min(now, self.tail.mtime() or now)
            if t_end > self.last_hop_t and self._alive(self.last_hop_t, t_end, self.n_pass):
                seg.append((self.last_hop_t, t_end))  # provisional: the next dated line closes it
        self.srch = merge_segments(seg)
        out = np.asarray(det, float).reshape(-1, 4)
        if len(out):
            self.last_t = float(out[-1, 0])
        return out, (now if self.tail.at_eof else (self.last_t or 0.0))


# --------------------------------------------------------------------------- snapshots

GPS_EPOCH, GPS_UTC = 315964800, 18


def gpst_to_unix(g):
    return g + GPS_EPOCH - GPS_UTC


def read_json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def ephem_snapshot(path):
    """(created_unix, records) of the site's GuoWang table: per record prn, name, catnum, t0, t1
    (unix), implied, nav (a broadcast-orbit record), theta_us (-clk_s), toe (unix). None if
    unreadable."""
    d = read_json(path)
    if not d or "records" not in d:
        return None
    recs = []
    # A table with terms (gw_nav_table --site-stream) keeps its records under records_corr.
    for r in d.get("records_corr", d["records"]):
        recs.append(dict(prn=int(r["prn"]), name=r["name"], catnum=int(r["catnum"]),
                         t0=gpst_to_unix(r["t0_gpst"]), t1=gpst_to_unix(r["t1_gpst"]),
                         implied=bool(r.get("implied")), nav=r.get("source") == "nav",
                         theta_us=-float(r["clk_s"]) * 1e6, toe=gpst_to_unix(r.get("toe_gpst", r["t0_gpst"]))))
    return float(d["created_unix"]), recs


def live_state(path):
    """gw_pass_feed.py's state: (issues [(catnum, toe_unix, prn)], priors {catnum: prior},
    rx_const_us)."""
    d = read_json(path, {}) or {}
    issues = [(int(c), gpst_to_unix(toe), int(prn)) for c, toe, _t, _m, _n, prn in d.get("issues", [])]
    priors = {int(k): v for k, v in (d.get("prior") or {}).items()}
    return issues, priors, d.get("rx_const_us")


def gw_search_config(path):
    """(gw_prns, acquire_snr, acquire_windows, hint_ttl_s, pass_interval_s) from the site kotekan
    yaml's gw_search block (read as text: the anchors and the block are plain)."""
    with open(path) as fh:
        text = fh.read()
    blk = text[re.search(r"(?m)^gw_search:", text).start() :]
    end = re.search(r"\n\S", blk)
    blk = blk[: end.start() + 1] if end else blk
    prns = [int(x) for x in re.search(r"prns:\s*&gw_prns\s*\[([^\]]*)\]", blk).group(1).replace("\n", " ").split(",")]
    num = lambda k: float(re.search(r"\n\s+%s:\s*([0-9.eE+-]+)" % k, blk).group(1))
    return dict(prns=set(prns), acquire_snr=num("acquire_snr"), acquire_windows=int(num("acquire_windows")),
                hint_ttl_s=num("hint_ttl_s"), pass_interval_s=num("pass_interval_s"))


def library(path):
    """The library: {name: entry}, renamed {old: new}, theta_unknown_us."""
    d = read_json(path)
    return d["satellites"], d.get("renamed", {}), d.get("theta_unknown_us")


def implied_list(path):
    d = read_json(path, {"satellites": {}}) or {"satellites": {}}
    return d


def slots(path):
    """{name: dict(catnum, unit, slot, placed, on_station, g2, status)} from gw_slot_rule.py's
    slots.json; empty if absent. status: measured / predicted / forced / bounded / unknown."""
    d = read_json(path)
    if not d:
        return {}
    out = {}
    for n, s in (d.get("satellites") or d.get("objects") or {}).items():
        code = s.get("code") or {}
        out[n] = dict(catnum=s.get("catnum"), unit=s.get("unit"), slot=s.get("slot"),
                      placed=bool(s.get("placed", s.get("slot") is not None)), on_station=s.get("on_station"),
                      g2=code.get("g2", s.get("g2_phase")), status=code.get("status", s.get("code_status", "unknown")))
    return out


# --------------------------------------------------------------------------- peers' inbox files


class Inbox:
    """New JSON lines of a directory's files (by name, size, offset), oldest name first. Bad
    lines are counted and skipped."""

    def __init__(self, path, pattern, st=None):
        self.path, self.pattern = path, pattern
        self.off = dict((st or {}).get("off", {}))
        self.bad = int((st or {}).get("bad", 0))

    def state(self):
        return dict(off=self.off, bad=self.bad)

    def read(self):
        out = []
        for p in sorted(glob.glob(os.path.join(self.path, self.pattern))):
            name = os.path.basename(p)
            size = os.path.getsize(p)
            off = self.off.get(name, 0)
            if size < off:
                off = 0
            if size == off:
                continue
            with open(p, "rb") as fh:
                fh.seek(off)
                data = fh.read(size - off)
            k = data.rfind(b"\n")
            if k < 0:
                continue
            self.off[name] = off + k + 1
            for line in data[: k + 1].split(b"\n"):
                if not line.strip():
                    continue
                try:
                    out.append(json.loads(line))
                except ValueError:
                    self.bad += 1
        return out


CHORD_SCHEMA = "gw-census-chord-crossing/1"
CHORD_OUTCOMES = ("tracked", "power_no_lane", "no_power")


def chord_crossing(d):
    """A crossing line checked against its schema (None if it is not one): catnum, name (no
    HULIANWANG prefix), t (unix), sep, outcome, prn, ambiguous, baseline."""
    try:
        if d.get("schema") != CHORD_SCHEMA or d["outcome"] not in CHORD_OUTCOMES:
            return None
        return dict(catnum=int(d["catnum"]), name=str(d["name"]).replace("HULIANWANG", "").strip(),
                    t=parse_iso(d["t_ca_utc"]), sep=float(d["sep_deg"]), outcome=d["outcome"],
                    prn=None if d.get("prn") is None else int(d["prn"]),
                    ambiguous=list(d.get("ambiguous_with") or []), baseline=d.get("floors_baseline") is not None)
    except (KeyError, TypeError, ValueError):
        return None


GX10_SCHEMA = "gw-census-gx10-code-day/1"


def gx10_code_day(d):
    """A gx10 (code, day) line (None if it is not one): g2, prn, day, runs [(t0, t1)], attributed
    [(catnum, name)]."""
    try:
        if d.get("schema") != GX10_SCHEMA:
            return None
        day0 = parse_iso(d["day"] + "T00:00:00")
        hms = lambda s: day0 + int(s[:2]) * 3600 + int(s[3:5]) * 60 + int(s[6:8])
        runs = [(hms(r[0]), hms(r[1])) for r in (d.get("runs") or [])[:24]]
        if not runs and d.get("first_utc"):
            runs = [(parse_iso(d["first_utc"]), parse_iso(d["last_utc"]))]
        att = [(int(a["catnum"]), str(a.get("name", ""))) for a in d.get("attributed") or []]
        return dict(g2=int(d["g2_phase"]), prn=int(d["prn"]), day=d["day"], runs=runs, attributed=att)
    except (KeyError, TypeError, ValueError, IndexError):
        return None


SITE_DISCOVER_SCHEMA = "gw-census-site-discover/1"


def site_discover(d):
    """A site code discovery (discover/code_discover.py: a GuoWang code confirmed on an object's TLE
    Doppler; None if it is not one) as a gx10 code day: g2, prn, day, runs [(first, last)],
    attributed [(catnum, name)], and its chance_p and re-checks."""
    try:
        if d.get("schema") != SITE_DISCOVER_SCHEMA:
            return None
        t0, t1 = parse_iso(d["first_utc"]), parse_iso(d["last_utc"])
        return dict(g2=int(d["g2_phase"]), prn=int(d["prn"]), day=d["first_utc"][:10], runs=[(t0, max(t0, t1))],
                    attributed=[(int(d["catnum"]), str(d.get("name", "")))], chance_p=float(d["chance_p"]),
                    rechecks=str(d.get("rechecks", "")))
    except (KeyError, TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- elements


def omm_fetch_t(path):
    """The fetch time (unix) in an OMM CSV's name (gp_hulianwang_YYYYMMDDTHHMMSSZ.csv), or None."""
    s = os.path.basename(path)[len("gp_hulianwang_") : -4]
    try:
        return float(calendar.timegm(time.strptime(s, "%Y%m%dT%H%M%SZ")))
    except ValueError:
        return None


def omm_sets(*dirs):
    """[(fetch unix, path)] of the OMM CSVs in all the directories, oldest first (the site's copy
    of a fetch first when both caches hold it)."""
    out = {}
    for d in reversed(dirs):
        for p in glob.glob(os.path.join(d, "gp_hulianwang_*.csv")):
            u = omm_fetch_t(p)
            if u is not None:
                out[(u, os.path.basename(p))] = p
    return [(u, out[(u, b)]) for u, b in sorted(out)]


def elements_path(t_unix, site_dir, vm_dir):
    """The newest OMM CSV fetched at or before t_unix in either cache (the site's or the VM's)."""
    cand = [p for u, p in omm_sets(site_dir, vm_dir) if u <= t_unix]
    return cand[-1] if cand else None


def decoded_window(path, t0, t1):
    """{code: [(t_unix, page, sow, payload bits)]} of the decoded-subframe log (gw_nav_table --log,
    appended in time order) with t_unix in [t0, t1]: a binary search on byte offsets, then a read
    from there. {} when the log is missing."""
    out = {}
    try:
        fh = open(path, "rb")
    except OSError:
        return out
    with fh:
        fh.seek(0, 2)
        lo, hi = 0, fh.tell()
        while hi - lo > 65536:
            mid = (lo + hi) // 2
            fh.seek(mid)
            fh.readline()
            try:
                t = json.loads(fh.readline())["t_unix"]
            except (ValueError, KeyError):
                t = None
            if t is not None and t >= t0:
                hi = mid
            else:
                lo = mid
        fh.seek(lo)
        if lo:
            fh.readline()
        for line in fh:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            t = d.get("t_unix", 0.0)
            if t > t1:
                break
            if t >= t0:
                bits = np.frombuffer(d["payload"].encode(), dtype=np.uint8) - 48
                out.setdefault(int(d["prn"]), []).append((t, int(d["page"]), int(d["sow"]), bits))
    return out
