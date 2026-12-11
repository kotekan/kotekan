#!/usr/bin/env python3
"""Fold the site transmission census's proposals into the GuoWang 1202 library
(guowang_1202_db.json), one change per commit on kv/gw1202, and copy the library to the site.
The design is builds/gwcensus/SPEC.md section 4.

Input: the census's proposals (proposals/proposals_YYYYMMDD.jsonl, gw-census-proposal/1: status,
new_entry, code, theta, gate, pass). The CHORD crossing inbox (inbox/chord) and gx10's code days
(inbox/gx10) are read for flags only: CHORD and gx10 evidence reaches the library through the
census, so one component decides.

What it writes, with guowang_db.update() deriving every per-entry field (status, status_basis,
last_*, passes_found/silent):
- verdicts[sat]: a census transition, [utc, transmitting, "site census ..."]; the newest 8 census
  verdicts per satellite are kept, the others never dropped.
- passes: a CHORD crossing within 5 deg of the boresight that agrees with the library status,
  [utc, sep, found]; at most 12 per satellite (the newest, the newest found and the code
  reference's pass kept), the trimmed ones counted in pass_totals[sat] = [found, silent,
  oldest_kept_utc]. A crossing that would change the status by itself is held.
- g2_phase and the code fields of a new or changed code, with the site theta_us when the entry had
  none (a site theta replacing a library one is held unless --apply-theta); theta_us of a confirmed
  theta jump (held unless --apply-theta) or a first theta (applied); a new entry (never under a
  catalogue placeholder name); lat_gates[sat] (top level): declared gates, and learned ones that
  stood 7 days in the census; a learned gate the census withdraws is removed (gate_withdrawn), a
  declared one only by hand; once, a census paragraph in about.
Held: the code of a latitude-gated satellite (--allow-gated-codes lifts it: CHORD's one_per_prn
would give it the PRN in its off-region); a stop of a gated satellite with no site miss; a silent
CHORD pass of a gated satellite (CHORD looks at ~45 N, south of every gate line) is never written.
Never written: predicted or implied codes, no_sky, rejected, renamed, tag_early_us,
theta_unknown_us, schema; nothing is deleted but a withdrawn learned gate.

One run: take the lock (/var/tmp/gnss-guowang-db/lock, as guowang_db_sync.sh; busy for 60 s: exit
0), check the branch, that the library has no uncommitted edit and is a fixed point of update()
(--migrate turns a hand-set code reference with no verdict, DIGUI-47 on 12-09, into a verdict),
then per change: apply, update(), validate, re-check the fixed point, re-read the file (abort if
another writer changed it since: the lock binds only the VM's writers), save, git commit --only,
check HEAD holds the candidate, copy to the site (tmp + rename), record the proposal ids in
fold_state.json. A failed commit restores the committed bytes only if the file is still the fold's
candidate. Never pushes.

    guowang_census_fold.py [--migrate] [--dry-run [--out-dir DIR]] [--chord-prns FILE]

--dry-run works on a copy (no lock, no git, no site copy) and writes the would-be library, the
commit messages, the diff and the flags under builds/gwcensus/dryrun/fold.
"""
import argparse
import collections
import copy
import datetime as dt
import difflib
import fcntl
import glob
import json
import os
import re
import subprocess
import sys
import textwrap
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import guowang_db as gdb  # noqa: E402

BASE = "/home/kvand/gnss/builds/gwcensus"
DRYRUN = os.path.join(BASE, "dryrun")
SITE_COPY = "/home/kvand/gnss/standalone/run/gw/guowang_1202_db.json"
LOCK = "/var/tmp/gnss-guowang-db/lock"
BRANCH = "kv/gw1202"
PROPOSAL_SCHEMA = "gw-census-proposal/1"
CHORD_SCHEMA = "gw-census-chord-crossing/1"
GX10_SCHEMA = "gw-census-gx10-code-day/1"
STATE_SCHEMA = "gw-census-fold-state/1"
PASS_CAP = 12
CENSUS_VERDICTS_KEPT = 8
CENSUS_TAG = "site census"
VERDICT_BASIS_MAX = (
    200  # the verdict and status_basis carry this much; the commit message has it all
)
R_CHORD_DEG = 5.0  # agreed with CHORD (coord + thinking, 12-09): a covered crossing
REF_INPUT = 116
HOLD_PASS_S = 7 * 86400.0
HOLD_MAX_S = 30 * 86400.0
APPLIED_KEEP_S = 60 * 86400.0
FLAG_KEEP_S = 30 * 86400.0
LOCK_WAIT_S = 60.0
NEVER_WRITTEN = (
    "schema",
    "no_sky",
    "rejected",
    "renamed",
    "tag_early_us",
    "theta_unknown_us",
)
THETA_DROP = (
    "range_rate_m_s",
    "replica",
    "replica_corr_ns",
    "carrier_minus_tle_ppb",
    "drift_ns_s",
    "orbit",
)
TRAILERS = (
    "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n"
    "Claude-Session: https://claude.ai/code/session_017D6dcfWYBV4FqGeNfnBBve"
)
ABOUT_CENSUS = (
    " Site census (2026-12-09): the site's transmission census (standalone gw_census.py) reaches"
    " this file only through guowang_census_fold.py, one change per commit. Its verdicts carry a"
    " basis starting 'site census'; the newest 8 per satellite are kept, other verdicts are never"
    " dropped. passes keeps at most 12 per satellite (the newest, the newest with the code found and"
    " the code reference's pass); pass_totals[sat] = [found, silent, oldest_kept_utc] counts the"
    " passes trimmed from the list, so passes_found plus pass_totals[sat][0] is the satellite's total."
    " A CHORD crossing becomes a pass only within 5 deg of the boresight and when it agrees with the"
    " census. lat_gates[sat] = {lat_deg, kind, ...}: the satellite transmits only north of lat_deg"
    " (declared: seen switching; learned: the census saw it switch there, at the highest switch"
    " latitude, and the gate stood 7 days; a learned gate the census withdraws is removed), so a miss"
    " south of the line says nothing."
)
KINDS = ("status", "new_entry", "code", "theta", "gate", "gate_withdrawn", "pass")
# A learned gate must have stood this long in the census before the library takes it (the census
# proposes it only then: gw_census.py GATE_STABLE_S); a younger one is rejected.
LEARNED_GATE_MIN_AGE_S = 7 * 86400.0
PROVISIONAL_RE = re.compile(r"\bOBJECT\b")


def now_utc():
    return gdb.utc(dt.datetime.now(dt.timezone.utc))


def unix(s):
    return gdb.parse_utc(s).timestamp()


def norm_utc(s):
    return gdb.utc(gdb.parse_utc(s))


def wrap(text):
    return "\n".join(
        textwrap.wrap(text, 100, break_long_words=False, break_on_hyphens=False)
    )


def write_atomic(path, text):
    d = os.path.dirname(os.path.abspath(path))
    tmp = os.path.join(d, "." + os.path.basename(path) + ".tmp")
    with open(tmp, "w") as fh:
        fh.write(text)
    os.replace(tmp, path)


def take_lock(path, wait_s=LOCK_WAIT_S):
    """The open lock file once flock() holds it, or None after wait_s."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fh = open(path, "a")
    t0 = time.monotonic()
    while True:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fh
        except BlockingIOError:
            if time.monotonic() - t0 >= wait_s:
                fh.close()
                return None
            time.sleep(1.0)


def git(root, *args, stdin=None):
    return subprocess.run(
        ["git", "-C", root] + list(args), input=stdin, capture_output=True, text=True
    )


def fixed_point(db, floor=None):
    """Whether guowang_db.update() leaves the library as it is."""
    c = copy.deepcopy(db)
    gdb.update(
        c, {}, {}, {}, c.get("silent_max_sep_deg", gdb.SILENT_MAX_SEP_DEG), floor
    )
    return gdb.dumps(c) == gdb.dumps(db)


def update(db, floor=None):
    gdb.update(
        db, {}, {}, {}, db.get("silent_max_sep_deg", gdb.SILENT_MAX_SEP_DEG), floor
    )


def gated_names(db, proposals=()):
    """Satellites with a latitude gate: the library's lat_gates and the gate proposals, less those
    whose newest gate proposal is a withdrawal of a learned gate (a declared library gate stays).
    """
    out = set(db.get("lat_gates", {}))
    last = {}
    for p in sorted(proposals, key=lambda q: q.get("made_utc", "")):
        if p.get("kind") in ("gate", "gate_withdrawn"):
            last[p["sat"]] = p["kind"]
    for n, k in last.items():
        if k == "gate":
            out.add(n)
        elif db.get("lat_gates", {}).get(n, {}).get("kind") != "declared":
            out.discard(n)
    return out


def verdict_basis(p):
    """A proposal's basis as a census verdict's: tagged, cut at a '; ' to VERDICT_BASIS_MAX."""
    b = p.get("basis") or CENSUS_TAG
    if not b.startswith(CENSUS_TAG):
        b = "%s: %s" % (CENSUS_TAG, b)
    if len(b) > VERDICT_BASIS_MAX:
        cut = b.rfind("; ", 0, VERDICT_BASIS_MAX)
        b = b[:cut] if cut > len(CENSUS_TAG) else b[:VERDICT_BASIS_MAX]
    return b


def entry_is_census_verdict(v):
    return isinstance(v[2], str) and v[2].startswith(CENSUS_TAG)


def code_ref_utc(e):
    return e.get("measured_utc") if e.get("g2_phase") is not None else None


def trim_passes(db, name, cap=PASS_CAP):
    """Cap one satellite's pass list; returns (found, silent) newly counted in pass_totals."""
    e = db["satellites"][name]
    plist = sorted(e.get("passes", []), key=lambda p: p[0])
    if len(plist) <= cap:
        return None
    special = set()
    found = [p for p in plist if p[2]]
    if found:
        special.add(found[-1][0])
    ref = code_ref_utc(e)
    if ref:
        near_ref = [p for p in plist if abs(unix(p[0]) - unix(ref)) < 300]
        if near_ref:
            special.add(near_ref[0][0])
    keep = set(special)
    for p in reversed(plist):
        if len(keep) >= cap:
            break
        keep.add(p[0])
    by_recency = sorted(k for k in keep if k not in special) or sorted(keep)
    oldest_kept = by_recency[0]
    tot = db.setdefault("pass_totals", {})
    old = tot.get(name, [0, 0, None])
    nf = ns = 0
    for p in plist:
        if p[0] in keep:
            continue
        if old[2] is not None and p[0] < old[2]:
            continue  # trimmed before (a pass put back by guowang_db.py update)
        if p[2]:
            nf += 1
        else:
            ns += 1
    tot[name] = [old[0] + nf, old[1] + ns, oldest_kept]
    db["pass_totals"] = {k: tot[k] for k in sorted(tot, key=gdb.sat_key)}
    e["passes"] = [p for p in plist if p[0] in keep]
    return nf, ns


def validate(db, before, cap=True):
    """Raise ValueError when the library breaks the schema guowang_db.py and its readers expect,
    or a field the fold never writes changed, or anything was deleted."""
    errs = []
    if db.get("schema") != gdb.SCHEMA:
        errs.append("schema %r" % db.get("schema"))
    for k in NEVER_WRITTEN:
        if json.dumps(db.get(k), sort_keys=True) != json.dumps(
            before.get(k), sort_keys=True
        ):
            errs.append("%s changed" % k)
    if not isinstance(db.get("theta_unknown_us"), (int, float)):
        errs.append("theta_unknown_us")
    gone = set(before["satellites"]) - set(db["satellites"])
    if gone:
        errs.append("satellites removed: %s" % sorted(gone))
    for n, e in db["satellites"].items():
        if e.get("status") not in ("transmitting", "no_transmission"):
            errs.append("%s status %r" % (n, e.get("status")))
        g2 = e.get("g2_phase")
        if g2 is not None and (
            not isinstance(g2, int) or isinstance(g2, bool) or not 0 <= g2 <= 2046
        ):
            errs.append("%s g2_phase %r" % (n, g2))
        if "theta_us" in e and (
            not isinstance(e["theta_us"], (int, float))
            or isinstance(e["theta_us"], bool)
        ):
            errs.append("%s theta_us %r" % (n, e["theta_us"]))
        if not isinstance(e.get("catnum"), int):
            errs.append("%s catnum %r" % (n, e.get("catnum")))
        ps = e.get("passes")
        if not isinstance(ps, list):
            errs.append("%s passes" % n)
            continue
        for p in ps:
            if not (
                isinstance(p, list)
                and len(p) == 3
                and isinstance(p[0], str)
                and (p[1] is None or isinstance(p[1], (int, float)))
                and isinstance(p[2], bool)
            ):
                errs.append("%s pass %r" % (n, p))
                break
            gdb.parse_utc(p[0])
        if [p[0] for p in ps] != sorted(p[0] for p in ps):
            errs.append("%s passes not sorted" % n)
        if cap and len(ps) > PASS_CAP:
            errs.append("%s %d passes" % (n, len(ps)))
        if e.get("passes_found") != sum(1 for p in ps if p[2]) or e.get(
            "passes_silent"
        ) != sum(1 for p in ps if not p[2]):
            errs.append("%s pass counts" % n)
    for n, vs in db.get("verdicts", {}).items():
        if vs != sorted(vs) or any(
            not (
                len(v) == 3
                and isinstance(v[0], str)
                and isinstance(v[1], bool)
                and isinstance(v[2], str)
            )
            for v in vs
        ):
            errs.append("%s verdicts" % n)
        kept = [
            v
            for v in before.get("verdicts", {}).get(n, [])
            if not entry_is_census_verdict(v)
        ]
        if any(v not in vs for v in kept):
            errs.append("%s verdict dropped" % n)
    for n, vs in before.get("verdicts", {}).items():
        if n not in db.get("verdicts", {}):
            errs.append("%s verdicts removed" % n)
    for n, g in db.get("lat_gates", {}).items():
        if not isinstance(g.get("lat_deg"), (int, float)) or g.get("kind") not in (
            "declared",
            "learned",
        ):
            errs.append("%s lat_gate %r" % (n, g))
    for n, t in db.get("pass_totals", {}).items():
        if not (
            isinstance(t, list)
            and len(t) == 3
            and isinstance(t[0], int)
            and isinstance(t[1], int)
            and isinstance(t[2], str)
        ):
            errs.append("%s pass_totals %r" % (n, t))
    text = gdb.dumps(db)
    if json.loads(text) != db:
        errs.append("JSON round trip")
    if errs:
        raise ValueError("; ".join(errs[:10]))


# --------------------------------------------------------------------------- inputs


def read_new_lines(path, off):
    """(complete new lines, new offset); a file shorter than off is read from the start."""
    try:
        size = os.path.getsize(path)
    except OSError:
        return [], off
    if size < off:
        off = 0
    with open(path, "rb") as fh:
        fh.seek(off)
        data = fh.read(size - off)
    end = data.rfind(b"\n") + 1
    return data[:end].decode("utf-8", "replace").splitlines(), off + end


def check_proposal(p):
    """The reason a proposal line is unusable, or None."""
    if not isinstance(p, dict) or p.get("schema") != PROPOSAL_SCHEMA:
        return "schema"
    if not re.match(r"^p-[0-9a-f]{12}$", str(p.get("id", ""))):
        return "id"
    if p.get("kind") not in KINDS or not isinstance(p.get("sat"), str):
        return "kind/sat"
    try:
        gdb.parse_utc(p["made_utc"])
        k = p["kind"]
        if k in ("status", "new_entry", "pass"):
            gdb.parse_utc(p["utc"])
        if k in ("status", "new_entry") and not isinstance(p.get("transmitting"), bool):
            return "transmitting"
        if (
            k in ("code", "new_entry")
            and p.get("g2_phase") is not None
            and not (isinstance(p["g2_phase"], int) and 0 <= p["g2_phase"] <= 2046)
        ):
            return "g2_phase"
        if k == "code" and (p.get("g2_phase") is None or not p.get("measured_utc")):
            return "code fields"
        if k == "code":
            gdb.parse_utc(p["measured_utc"])
        if k == "theta" and not (
            isinstance(p.get("theta_us"), (int, float)) and p.get("measured_utc")
        ):
            return "theta fields"
        if k in ("gate", "gate_withdrawn") and not (
            isinstance(p.get("lat_gate"), dict)
            and isinstance(p["lat_gate"].get("lat_deg"), (int, float))
            and p["lat_gate"].get("kind") in ("declared", "learned")
        ):
            return "lat_gate"
        if k == "pass" and not (
            isinstance(p.get("found"), bool)
            and (p.get("sep_deg") is None or isinstance(p["sep_deg"], (int, float)))
        ):
            return "pass fields"
    except (KeyError, ValueError, TypeError):
        return "fields"
    return None


def read_jsonl_dir(directory, pattern, offsets):
    """New JSON lines of the files in directory matching pattern (by name, offset), oldest name
    first: ([(file, obj or None)], new offsets)."""
    out = []
    new = {}
    for path in sorted(glob.glob(os.path.join(directory, pattern))):
        name = os.path.basename(path)
        lines, off = read_new_lines(path, offsets.get(name, 0))
        new[name] = off
        for line in lines:
            if not line.strip():
                continue
            try:
                out.append((name, json.loads(line)))
            except ValueError:
                out.append((name, None))
    return out, new


def chord_prns(path):
    """The PRNs of CHORD's GW chain list: a JSON list, {"prns": [...]}, or any text of integers."""
    if not path:
        return None
    with open(path) as fh:
        text = fh.read()
    try:
        d = json.loads(text)
        if isinstance(d, dict):
            d = d.get("prns", [])
        return {int(x) for x in d}
    except ValueError:
        return {int(x) for x in re.findall(r"\b\d+\b", text)}


# --------------------------------------------------------------------------- the fold


class Abort(Exception):
    pass


class Fold:
    def __init__(self, a):
        self.a = a
        self.log_lines = []
        self.commits = []
        self.dry = a.dry_run
        self.floor = None
        floor_path = os.path.join(
            os.path.dirname(os.path.abspath(a.db)), "guowang_1202_floor_replica.json"
        )
        if os.path.exists(floor_path):
            self.floor = gdb.load_floor(floor_path)
        self.root = None
        self.rel = None

    def log(self, msg):
        line = "%s %s" % (now_utc(), msg)
        self.log_lines.append(line)
        print(line, flush=True)

    # ------------------------------------------------------------------ state
    def load_state(self):
        st = None
        if self.a.state and os.path.exists(self.a.state):
            with open(self.a.state) as fh:
                st = json.load(fh)
        if not st or st.get("schema") != STATE_SCHEMA:
            st = dict(schema=STATE_SCHEMA)
        for k in ("offsets", "chord_offsets", "gx10_offsets", "applied", "flags"):
            st.setdefault(k, {})
        st.setdefault("pending", [])
        st.setdefault("bad_lines", 0)
        self.st = st

    def save_state(self):
        path = self.state_out
        if not path:
            return
        t = time.time()
        self.st["applied"] = {
            k: v
            for k, v in self.st["applied"].items()
            if t - unix(v[1]) <= APPLIED_KEEP_S
        }
        self.st["flags"] = {
            k: v
            for k, v in self.st["flags"].items()
            if t - unix(v["last_utc"]) <= FLAG_KEEP_S
        }
        self.st["last_run_utc"] = now_utc()
        write_atomic(path, json.dumps(self.st, indent=1, sort_keys=True) + "\n")

    def flag(self, kind, sat=None, **kw):
        key = "%s:%s:%s" % (kind, sat, json.dumps(kw, sort_keys=True))
        f = self.st["flags"].get(key)
        t = now_utc()
        if f is None:
            self.st["flags"][key] = dict(
                kind=kind, sat=sat, first_utc=t, last_utc=t, n=1, **kw
            )
            self.log(
                "flag %s %s %s" % (kind, sat or "", json.dumps(kw, sort_keys=True))
            )
        else:
            f.update(last_utc=t, n=f["n"] + 1)

    # ------------------------------------------------------------------ checks
    def checks(self):
        if "/gnss-broker/" in os.path.realpath(self.a.db) + "/":
            raise Abort(
                "refusing a library inside gnss-broker (a stale copy, never written)"
            )
        with open(self.a.db) as fh:
            self.text = fh.read()
        self.db = json.loads(self.text)
        self.before = copy.deepcopy(self.db)
        if gdb.dumps(self.db) != self.text:
            self.flag("not_canonical")
            raise Abort(
                "the library is not in guowang_db.dumps() form (a hand edit?): nothing done"
            )
        if self.dry:
            return
        r = git(
            os.path.dirname(os.path.abspath(self.a.db)), "rev-parse", "--show-toplevel"
        )
        if r.returncode:
            raise Abort("not in a git worktree: %s" % r.stderr.strip())
        self.root = r.stdout.strip()
        self.rel = os.path.relpath(
            os.path.realpath(self.a.db), os.path.realpath(self.root)
        )
        r = git(self.root, "symbolic-ref", "--short", "HEAD")
        if r.stdout.strip() != self.a.branch:
            self.flag("wrong_branch", branch=r.stdout.strip())
            raise Abort(
                "%s is on %r, not %s" % (self.root, r.stdout.strip(), self.a.branch)
            )
        r = git(self.root, "diff", "--quiet", "HEAD", "--", self.rel)
        if r.returncode:
            self.flag("uncommitted_edit")
            raise Abort("%s has an uncommitted edit: nothing done" % self.rel)

    def refresh_site_copy(self):
        """The site copy equals the committed library (repairs a run that stopped between the
        commit and the copy)."""
        if self.dry or not self.a.site_copy:
            return
        try:
            with open(self.a.site_copy) as fh:
                same = fh.read() == self.text
        except OSError:
            same = False
        if not same:
            self.site_copy(self.text, "refreshed")

    def site_copy(self, text, why="copied"):
        d = os.path.dirname(os.path.abspath(self.a.site_copy))
        if not os.path.isdir(d):
            self.flag("site_copy_dir_missing", path=d)
            return
        tmp = os.path.join(d, "." + os.path.basename(self.a.site_copy) + ".tmp")
        with open(tmp, "w") as fh:
            fh.write(text)
        os.replace(tmp, self.a.site_copy)
        self.log("site copy %s" % why)

    def disk_text(self):
        try:
            with open(self.a.db) as fh:
                return fh.read()
        except OSError:
            return None

    # ------------------------------------------------------------------ one commit
    def commit(self, cand, title, body, ids, cap=False):
        """Validate cand, commit it alone and copy it to the site; returns the sha (or the dry-run
        tag) or None when cand changes nothing."""
        update(cand, self.floor)
        text = gdb.dumps(cand)
        if text == self.text:
            return None
        try:
            validate(cand, self.before, cap)
        except ValueError as exc:
            raise Abort("validation failed for %r: %s" % (title, exc))
        if not fixed_point(cand, self.floor):
            raise Abort("not a fixed point after %r" % title)
        msg = "gnss: GuoWang 1202 library: %s\n\n%s\n\n%s\n" % (
            title,
            body.strip(),
            TRAILERS,
        )
        if self.dry:
            sha = "dry-%03d" % (len(self.commits) + 1)
            diff = difflib.unified_diff(
                self.text.splitlines(),
                text.splitlines(),
                "a/" + os.path.basename(self.a.db),
                "b/" + os.path.basename(self.a.db),
                lineterm="",
                n=1,
            )
            slug = re.sub(r"[^A-Za-z0-9]+", "_", title)[:60].strip("_")
            write_atomic(
                os.path.join(
                    self.a.out_dir,
                    "commits",
                    "%03d_%s.txt" % (len(self.commits) + 1, slug),
                ),
                msg + "\n" + "\n".join(diff) + "\n",
            )
        else:
            # The lock is the VM's only; a writer that does not take it (guowang_db.py's CLI, another
            # host over NFS) may have changed the file since checks() read it: never write over that.
            if self.disk_text() != self.text:
                self.flag("concurrent_edit")
                raise Abort(
                    "the library changed on disk since the fold read it (another writer): nothing written"
                )
            gdb.save(cand, self.a.db)
            r = git(
                self.root,
                "commit",
                "-q",
                "--only",
                "-F",
                "-",
                "--",
                self.rel,
                stdin=msg,
            )
            if r.returncode:
                err = r.stderr.strip() or r.stdout.strip()
                if self.disk_text() == text:
                    # our candidate, uncommitted: back to the committed bytes, no uncommitted edit left
                    write_atomic(self.a.db, self.text)
                    raise Abort("git commit failed: %s" % err)
                self.flag("concurrent_edit")
                raise Abort(
                    "git commit failed (%s) and the file changed again after the save: left as it is"
                    % err
                )
            head = git(self.root, "show", "HEAD:" + self.rel)
            if head.returncode or head.stdout != text:
                self.flag("commit_content_mismatch")
                raise Abort(
                    "the commit does not hold the fold's candidate (a write between save and commit?): stopped"
                )
            sha = git(self.root, "rev-parse", "--short", "HEAD").stdout.strip()
            if self.a.site_copy:
                self.site_copy(text)
        self.db, self.text = cand, text
        self.commits.append(dict(sha=sha, title=title, ids=list(ids)))
        t = now_utc()
        for i in ids:
            self.st["applied"][i] = [sha, t]
        self.save_state()
        self.log(
            "commit %s: %s%s" % (sha, title, (" (%s)" % ", ".join(ids)) if ids else "")
        )
        return sha

    # ------------------------------------------------------------------ fixed point and migration
    def migrate(self):
        """Turn a hand-set code reference that update() would undo (status transmitting from a
        detection with no verdict and no pass: DIGUI-47, 12-09) into a verdict."""
        c = copy.deepcopy(self.db)
        update(c, self.floor)
        names = [
            n
            for n in self.db["satellites"]
            if self.db["satellites"][n] != c["satellites"].get(n)
        ]
        cand = copy.deepcopy(self.db)
        done = []
        for n in names:
            e = self.db["satellites"][n]
            t = e.get("last_observed_utc")
            if not (
                e.get("status") == "transmitting"
                and t
                and e.get("measured_utc") == t
                and not any(
                    p[2] and abs(unix(p[0]) - unix(t)) < 300
                    for p in e.get("passes", [])
                )
            ):
                continue
            basis = re.sub(
                r"^\d{4}-\d{2}-\d{2} ",
                "",
                str(e.get("source", "hand-entered detection")),
            ).split(";")[0][:300]
            vs = cand.setdefault("verdicts", {}).setdefault(n, [])
            vs.append([t, True, basis])
            vs.sort()
            done.append((n, t, basis))
        if not done:
            raise Abort(
                "the library is not a fixed point of guowang_db.update() and --migrate does not cover it"
            )
        c = self._updated(cand)
        moved = [
            n
            for n in c["satellites"]
            if n not in {x[0] for x in done}
            and c["satellites"][n] != self.db["satellites"].get(n)
        ]
        moved += [
            x[0]
            for x in done
            if c["satellites"][x[0]]["status"] != self.db["satellites"][x[0]]["status"]
        ]
        if moved:
            raise Abort(
                "--migrate does not make the library a fixed point (%s)"
                % ", ".join(moved)
            )
        n, t, basis = done[0]
        body = wrap(
            "%s was set transmitting by hand from a detection that is neither a verdict nor a pass, so "
            "guowang_db.update() would set it back to no_transmission. The detection is now a verdict, so update() "
            "keeps the status; last_observed_utc returns to the beam-dump value. The library is a fixed point of "
            "update() again, which every census commit checks."
            % ", ".join(x[0] for x in done)
        )
        body += "\n\n" + "\n".join(wrap("- %s %s: %s" % x) for x in done)
        self.commit(
            cand,
            "%s's site decode as a verdict" % ", ".join(x[0] for x in done),
            body,
            [],
        )
        return True

    def _updated(self, db):
        c = copy.deepcopy(db)
        update(c, self.floor)
        return c

    # ------------------------------------------------------------------ proposals
    def gather(self):
        """The held proposals and the new ones, in the order the census made them. The offsets and
        the held list are stored only at the end of the run, so a run that stops reads them again
        (the applied ids, saved with each commit, skip what was done)."""
        lines, self.new_offsets = read_jsonl_dir(
            self.a.proposals_dir, "proposals_*.jsonl", self.st["offsets"]
        )
        pending = [p for p in self.st["pending"] if p["id"] not in self.st["applied"]]
        known = {p["id"] for p in pending}
        new = []
        for name, p in lines:
            why = check_proposal(p)
            if why is not None:
                self.st["bad_lines"] += 1
                self.flag("bad_proposal", file=name, why=why)
                continue
            if p["id"] in self.st["applied"] or p["id"] in known:
                continue
            known.add(p["id"])
            new.append(p)
        ren = self.db.get("renamed", {})
        for p in new:
            p["sat"] = ren.get(p["sat"], p["sat"])
        return sorted(pending + new, key=lambda p: p["made_utc"])

    def hold(self, p, why, flag=None, **kw):
        t = time.time()
        limit = HOLD_PASS_S if p["kind"] == "pass" else HOLD_MAX_S
        start = unix(p["utc"]) if p["kind"] == "pass" else unix(p["made_utc"])
        if t - start > limit:
            self.st["applied"][p["id"]] = ["expired: " + why, now_utc()]
            self.log("expired %s %s %s: %s" % (p["id"], p["kind"], p["sat"], why))
            return
        self.held.append(dict(p, held=why))
        if flag:
            self.flag(flag, p["sat"], **kw)

    def done(self, p, why):
        self.st["applied"][p["id"]] = [why, now_utc()]
        self.log("%s %s %s: %s" % ("skip", p["id"], p["sat"], why))

    def run_proposals(self, props):
        gated = gated_names(self.db, props)
        passes = []
        for p in props:
            k = p["kind"]
            if k == "pass":
                passes.append(p)
                continue
            getattr(self, "do_" + k)(p, gated)
        self.do_passes(passes, gated)

    def do_status(self, p, gated):
        n, tx, t = p["sat"], p["transmitting"], norm_utc(p["utc"])
        e = self.db["satellites"].get(n)
        if e is None:
            return self.done(p, "reject: not in the library")
        vs = self.db.get("verdicts", {}).get(n, [])
        if any(v[0] == t and v[1] == tx for v in vs):
            return self.done(p, "already: verdict present")
        if (e["status"] == "transmitting") == tx:
            return self.done(p, "already: library status %s" % e["status"])
        if (
            not tx
            and n in gated
            and not any(str(x).startswith("site ") for x in p.get("evidence", []))
        ):
            return self.hold(
                p, "stop of a gated satellite without a site miss", "held_gated_stop"
            )
        cand = copy.deepcopy(self.db)
        vs = cand.setdefault("verdicts", {}).setdefault(n, [])
        vs.append([t, tx, verdict_basis(p)])
        vs.sort()
        cen = [v for v in vs if entry_is_census_verdict(v)]
        for v in cen[:-CENSUS_VERDICTS_KEPT]:
            vs.remove(v)
        c2 = self._updated(cand)
        if (c2["satellites"][n]["status"] == "transmitting") != tx:
            self.flag("status_superseded", n, proposal=p["id"])
            return self.done(
                p, "reject: newer evidence in the library keeps %s" % e["status"]
            )
        new = "transmitting" if tx else "no_transmission"
        ec = p.get("est_change_utc") or [None, None]
        when = ""
        if ec[0] and ec[1]:
            when = " (the change between %s and %s)" % tuple(ec)
        elif ec[1]:
            when = " (the change before %s)" % ec[1]
        body = wrap(
            "Site census %s at %s%s%s."
            % (
                "start" if tx else "stop",
                t,
                when,
                ", p %.2g" % p["p"] if p.get("p") is not None else "",
            )
        )
        ev = "\n".join("- " + str(x) for x in p.get("evidence", []))
        body += ("\n\n" + ev if ev else "") + "\n\nProposal %s." % p["id"]
        self.commit(
            cand, "%s %s -> %s (site census)" % (n, e["status"], new), body, [p["id"]]
        )

    def code_fields(self, p, utc_key, first_theta):
        """@p first_theta: the entry had no theta, so the site's is applied without --apply-theta
        (it replaces theta_unknown_us, not a library value)."""
        f = dict(g2_phase=int(p["g2_phase"]), measured_utc=norm_utc(p[utc_key]))
        if isinstance(p.get("theta_us"), (int, float)) and (
            self.a.apply_theta or first_theta
        ):
            f["theta_us"] = round(float(p["theta_us"]), 4)
        if p.get("orbit"):
            f["orbit"] = p["orbit"]
        f["source"] = p.get("source") or p.get("basis") or "site census"
        if isinstance(p.get("sep_deg"), (int, float)):
            f["sep_deg"] = round(float(p["sep_deg"]), 2)
        f["ref_input"] = REF_INPUT
        if p.get("note"):
            f["note"] = p["note"]
        return f

    def sep_note(self, p, e):
        """The commit text for the code reference's sep_deg and the pass update() makes of it."""
        sep = p.get("sep_deg")
        txt = (
            "sep_deg %.2f is CHORD's boresight separation at the site detection (not a CHORD pass)."
            % sep
            if isinstance(sep, (int, float))
            else "No sep_deg (the detection is not CHORD's)."
        )
        if not e.get("passes"):
            txt += (
                " With no pass in the entry, guowang_db.update() lists the code reference as a found pass "
                "at that separation; a CHORD beam pass replaces it as the reference."
            )
        return wrap(txt)

    def chord_slot(self, n, g2):
        prn = g2 + 1
        if self.prns is not None:
            if prn not in self.prns:
                self.flag("flag_chord_slot", n, prn=prn)
            return
        held = {e.get("g2_phase") for m, e in self.db["satellites"].items() if m != n}
        if g2 not in held:
            self.flag("flag_chord_slot", n, prn=prn)

    def do_code(self, p, gated):
        n, g2 = p["sat"], int(p["g2_phase"])
        e = self.db["satellites"].get(n)
        if e is None:
            return self.done(
                p, "reject: not in the library (a new_entry carries its code)"
            )
        lib = e.get("g2_phase")
        if lib == g2:
            return self.done(p, "already: code %d" % g2)
        if lib is not None and p.get("old_g2") != lib:
            self.flag(
                "code_conflict", n, library=lib, proposed=g2, old_g2=p.get("old_g2")
            )
            return self.done(
                p,
                "reject: library code %d, proposal made against %s"
                % (lib, p.get("old_g2")),
            )
        if n in gated and not self.a.allow_gated_codes:
            return self.hold(
                p, "code of a latitude-gated satellite", "held_gated", g2=g2
            )
        cand = copy.deepcopy(self.db)
        ce = cand["satellites"][n]
        first = not isinstance(ce.get("theta_us"), (int, float))
        for k in gdb.CODE_FIELDS:
            ce.pop(k, None)
        ce.update(self.code_fields(p, "measured_utc", first))
        self.chord_slot(n, g2)
        what = (
            "code G2' %d (PRN %d" % (g2, g2 + 1)
            if lib is None
            else "code G2' %d -> %d (PRN %d" % (lib, g2, g2 + 1)
        )
        body = wrap("%s." % (p.get("source") or "site census"))
        body += "\n\n" + self.sep_note(p, ce)
        if "theta_us" not in ce:
            body += "\n\n" + wrap(
                "No theta: the table uses theta_unknown_us%s."
                % (
                    " (the site theta is held until --apply-theta)"
                    if isinstance(p.get("theta_us"), (int, float))
                    else ""
                )
            )
        body += "\n\nProposal %s." % p["id"]
        self.commit(cand, "%s %s, site census)" % (n, what), body, [p["id"]])

    def do_new_entry(self, p, gated):
        n = p["sat"]
        if n in self.db["satellites"]:
            e = self.db["satellites"][n]
            if p.get("g2_phase") is not None and e.get("g2_phase") is None:
                q = dict(p, kind="code", old_g2=None, measured_utc=p["utc"])
                return self.do_code(q, gated)
            return self.done(p, "already: in the library")
        if not isinstance(p.get("catnum"), int):
            return self.done(p, "reject: no catnum")
        if PROVISIONAL_RE.search(n):
            return self.done(p, "reject: a catalogue placeholder name")
        g2 = p.get("g2_phase")
        if g2 is not None and n in gated and not self.a.allow_gated_codes:
            return self.hold(
                p, "code of a latitude-gated satellite", "held_gated", g2=g2
            )
        tx, t = p["transmitting"], norm_utc(p["utc"])
        basis = verdict_basis(p)
        cand = copy.deepcopy(self.db)
        cand.setdefault("verdicts", {}).setdefault(n, []).append([t, tx, basis])
        cand["verdicts"][n].sort()
        e = dict(catnum=int(p["catnum"]), passes=[])
        if g2 is not None:
            e.update(self.code_fields(p, "utc", True))
            self.chord_slot(n, int(g2))
        else:
            e["g2_phase"] = None
        cand["satellites"][n] = e
        c2 = self._updated(cand)
        if "status" not in c2["satellites"][n]:
            # update() leaves an entry with neither passes nor a code as it is (hand entries): its
            # derived fields, as update() would set them from the verdict
            cand["satellites"][n] = dict(
                status="transmitting" if tx else "no_transmission",
                status_basis="%s (%s)" % (basis, t),
                catnum=int(p["catnum"]),
                g2_phase=None,
                last_observed_utc=None,
                last_checked_utc=None,
                last_checked_sep_deg=None,
                passes_found=0,
                passes_silent=0,
                passes=[],
            )
        status = "transmitting" if tx else "no_transmission"
        body = wrap(
            "%s is not in the library; the site census has it %s from %s%s."
            % (n, status, t, ", code G2' %d" % g2 if g2 is not None else "")
        )
        if g2 is not None:
            body += "\n\n" + self.sep_note(p, {})
        ev = "\n".join("- " + str(x) for x in p.get("evidence", []))
        body += ("\n\n" + ev if ev else "") + "\n\nProposal %s." % p["id"]
        self.commit(
            cand,
            "%s new, %s%s (site census)"
            % (n, status, ", G2' %d" % g2 if g2 is not None else ""),
            body,
            [p["id"]],
        )

    def do_theta(self, p, gated):
        n = p["sat"]
        e = self.db["satellites"].get(n)
        if e is None or e.get("g2_phase") is None:
            return self.done(p, "reject: no library code")
        th = round(float(p["theta_us"]), 4)
        if (
            isinstance(e.get("theta_us"), (int, float))
            and abs(e["theta_us"] - th) < 1e-3
        ):
            return self.done(p, "already: theta %.4f" % th)
        # A first theta replaces theta_unknown_us, not a library value: applied whenever it was
        # measured, keeping the code reference's (newer) measured_utc.
        first = not isinstance(e.get("theta_us"), (int, float))
        if (
            not first
            and e.get("measured_utc")
            and e["measured_utc"] > norm_utc(p["measured_utc"])
        ):
            return self.done(
                p, "reject: the library's reference (%s) is newer" % e["measured_utc"]
            )
        if not self.a.apply_theta and not first:
            return self.hold(
                p,
                "theta waits for --apply-theta (site theta convention to be confirmed)",
                "held_theta",
            )
        cand = copy.deepcopy(self.db)
        ce = cand["satellites"][n]
        old = ce.get("theta_us")
        for k in THETA_DROP:
            ce.pop(k, None)
        ce.update(
            theta_us=th,
            measured_utc=max(norm_utc(p["measured_utc"]), e.get("measured_utc") or ""),
            source=p.get("source") or "site census",
        )
        if p.get("orbit"):
            ce["orbit"] = p["orbit"]
        if p.get("note"):
            ce["note"] = p["note"]
        else:
            ce.pop("note", None)
        body = wrap("%s. %s" % (p.get("source") or "site census", p.get("note") or ""))
        body += "\n\nProposal %s." % p["id"]
        self.commit(
            cand,
            "%s theta %+.3f us (was %s, site census)"
            % (n, th, "%+.3f" % old if old is not None else "none"),
            body,
            [p["id"]],
        )

    def do_gate(self, p, gated):
        n, g = p["sat"], p["lat_gate"]
        cur = self.db.get("lat_gates", {}).get(n)
        lat = round(float(g["lat_deg"]), 2)
        if cur and cur.get("lat_deg") == lat and cur.get("kind") == g["kind"]:
            return self.done(p, "already: gate %.1f %s" % (lat, g["kind"]))
        if cur and cur.get("kind") == "declared" and g["kind"] == "learned":
            return self.done(p, "reject: the declared gate is kept")
        if g["kind"] == "learned":
            try:
                age = unix(p["made_utc"]) - unix(g["utc"])
            except (KeyError, TypeError, ValueError):
                age = -1.0
            if age < LEARNED_GATE_MIN_AGE_S:
                return self.done(
                    p,
                    "reject: a learned gate younger than %d days (census-only until it stands)"
                    % (LEARNED_GATE_MIN_AGE_S // 86400),
                )
        entry = dict(lat_deg=lat, kind=g["kind"])
        for k in ("on_north_deg", "off_south_deg", "evidence", "utc"):
            if g.get(k) is not None:
                entry[k] = g[k]
        cat = p.get("catnum") or (self.db["satellites"].get(n) or {}).get("catnum")
        if cat:
            entry["catnum"] = cat
        cand = copy.deepcopy(self.db)
        lg = cand.setdefault("lat_gates", {})
        lg[n] = entry
        cand["lat_gates"] = {k: lg[k] for k in sorted(lg, key=gdb.sat_key)}
        body = wrap(
            "%s transmits only north of %.1f N (%s): %s. A miss south of the line says nothing; the site "
            "census judges it there only."
            % (n, lat, g["kind"], g.get("evidence") or p.get("basis") or "")
        )
        body += "\n\nProposal %s." % p["id"]
        self.commit(
            cand,
            "%s latitude gate %.1f N (%s, site census)" % (n, lat, g["kind"]),
            body,
            [p["id"]],
        )

    def do_gate_withdrawn(self, p, gated):
        n = p["sat"]
        cur = self.db.get("lat_gates", {}).get(n)
        if cur is None:
            return self.done(p, "already: no gate")
        if cur.get("kind") == "declared":
            self.flag("withdraw_declared_gate", n, proposal=p["id"])
            return self.done(p, "reject: a declared gate is withdrawn by hand only")
        cand = copy.deepcopy(self.db)
        del cand["lat_gates"][n]
        if not cand["lat_gates"]:
            del cand["lat_gates"]
        body = wrap(
            "The site census withdrew %s's learned gate at %.1f N: %s. A miss south of %.1f N counts again."
            % (n, cur.get("lat_deg"), p.get("basis") or "", cur.get("lat_deg"))
        )
        ev = "\n".join("- " + str(x) for x in p.get("evidence", []))
        body += ("\n\n" + ev if ev else "") + "\n\nProposal %s." % p["id"]
        self.commit(
            cand,
            "%s latitude gate %.1f N withdrawn (learned, site census)"
            % (n, cur.get("lat_deg")),
            body,
            [p["id"]],
        )

    def do_passes(self, passes, gated):
        """The CHORD passes that agree with the library status, and the trim of every pass list (also
        of one guowang_db.py update has grown again), in one commit."""
        cand = copy.deepcopy(self.db)
        ids, lines = [], []
        for p in passes:
            n, t = p["sat"], norm_utc(p["utc"])
            e = cand["satellites"].get(n)
            sep = p.get("sep_deg")
            if e is None:
                self.done(p, "reject: not in the library")
                continue
            if sep is None or sep > R_CHORD_DEG:
                self.done(
                    p,
                    "reject: %s deg is beyond the %.0f deg covered radius"
                    % (sep, R_CHORD_DEG),
                )
                continue
            if not p["found"] and n in gated:
                self.done(
                    p,
                    "reject: a silent CHORD pass of a gated satellite (CHORD looks south of the line)",
                )
                continue
            if gdb.near(t, [gdb.parse_utc(x[0]) for x in e.get("passes", [])]):
                self.done(p, "already: pass present")
                continue
            tot = cand.get("pass_totals", {}).get(n)
            if tot and t < tot[2]:
                self.done(p, "already: older than the kept passes")
                continue
            trial = copy.deepcopy(cand)
            trial["satellites"][n]["passes"] = sorted(
                e.get("passes", []) + [[t, round(float(sep), 2), bool(p["found"])]],
                key=lambda x: x[0],
            )
            c2 = self._updated(trial)
            if c2["satellites"][n]["status"] != cand["satellites"][n]["status"]:
                self.hold(p, "would change the status by itself", "held_pass", utc=t)
                continue
            cand = c2
            ids.append(p["id"])
            lines.append(
                "- %s %s %.2f deg %s" % (n, t, sep, "found" if p["found"] else "silent")
            )
        trimmed = []
        for n in sorted(cand["satellites"], key=gdb.sat_key):
            r = trim_passes(cand, n)
            if r:
                trimmed.append("- %s: %d found, %d silent trimmed" % ((n,) + r))
        if not ids and not trimmed:
            return
        parts = []
        if ids:
            parts.append("%d CHORD pass%s" % (len(ids), "es" if len(ids) > 1 else ""))
        if trimmed:
            parts.append("pass lists trimmed to %d" % PASS_CAP)
        body = ""
        if lines:
            body += wrap(
                "CHORD crossings within %.0f deg of the boresight that agree with the site census:"
                % R_CHORD_DEG
            )
            body += "\n" + "\n".join(lines)
        if trimmed:
            body += ("\n\n" if body else "") + wrap(
                "Trimmed to the newest %d passes (the newest found and the code "
                "reference's kept), counted in pass_totals:" % PASS_CAP
            )
            body += "\n" + "\n".join(trimmed)
        self.commit(cand, "%s (site census)" % ", ".join(parts), body, ids, cap=True)

    def about(self):
        if ABOUT_CENSUS.strip() in self.db.get("about", ""):
            return
        cand = copy.deepcopy(self.db)
        cand["about"] = cand.get("about", "") + ABOUT_CENSUS
        self.commit(
            cand,
            "describe the site census fields",
            wrap(
                "The about paragraph for what guowang_census_fold.py writes: census verdicts, the capped pass "
                "lists with pass_totals, CHORD passes within 5 deg, and lat_gates."
            ),
            [],
        )

    # ------------------------------------------------------------------ peers' flags
    def peer_flags(self):
        ren = self.db.get("renamed", {})
        held = {}
        for n, e in self.db["satellites"].items():
            if e.get("g2_phase") is not None:
                held.setdefault(e["g2_phase"], []).append(n)
        if self.a.chord_inbox and os.path.isdir(self.a.chord_inbox):
            rows, self.st["chord_offsets"] = read_jsonl_dir(
                self.a.chord_inbox, "chord_crossings_*.jsonl", self.st["chord_offsets"]
            )
            for _, c in rows:
                if not isinstance(c, dict) or c.get("schema") != CHORD_SCHEMA:
                    continue
                if (
                    c.get("outcome") == "power_no_lane"
                    and isinstance(c.get("sep_deg"), (int, float))
                    and c["sep_deg"] <= R_CHORD_DEG
                    and not c.get("ambiguous_with")
                    and c.get("floors_baseline") is not None
                ):
                    n = (
                        str(c.get("name", ""))
                        .replace("HULIANWANG ", "")
                        .replace(" ", "-")
                    )
                    self.flag(
                        "flag_power_no_code",
                        ren.get(n, n),
                        catnum=c.get("catnum"),
                        t_ca=c.get("t_ca_utc"),
                        sep_deg=c["sep_deg"],
                    )
        if self.a.gx10_inbox and os.path.isdir(self.a.gx10_inbox):
            rows, self.st["gx10_offsets"] = read_jsonl_dir(
                self.a.gx10_inbox, "gx10_codes_*.jsonl", self.st["gx10_offsets"]
            )
            for _, g in rows:
                if (
                    not isinstance(g, dict)
                    or g.get("schema") != GX10_SCHEMA
                    or not isinstance(g.get("g2_phase"), int)
                ):
                    continue
                if g["g2_phase"] not in held and not g.get("attributed"):
                    self.flag(
                        "flag_gx10_unheld_code",
                        None,
                        g2=g["g2_phase"],
                        day=g.get("day"),
                    )

    # ------------------------------------------------------------------ run
    def run(self):
        a = self.a
        self.load_state()
        self.state_out = (
            os.path.join(a.out_dir, "fold_state.json") if self.dry else a.state
        )
        self.prns = chord_prns(a.chord_prns)
        self.checks()
        orig = self.text
        self.refresh_site_copy()
        if not fixed_point(self.db, self.floor):
            if not a.migrate:
                self.flag("not_fixed_point")
                raise Abort(
                    "the library is not a fixed point of guowang_db.update(): nothing done (--migrate, SPEC 6 step 0)"
                )
            self.migrate()
        self.about()
        self.held = []
        props = self.gather()
        self.run_proposals(props)
        self.st["offsets"], self.st["pending"] = self.new_offsets, self.held
        self.peer_flags()
        self.save_state()
        if self.dry:
            write_atomic(os.path.join(a.out_dir, os.path.basename(a.db)), self.text)
            diff = difflib.unified_diff(
                orig.splitlines(),
                self.text.splitlines(),
                "a/" + os.path.basename(a.db),
                "b/" + os.path.basename(a.db),
                lineterm="",
                n=2,
            )
            write_atomic(os.path.join(a.out_dir, "diff.txt"), "\n".join(diff) + "\n")
            write_atomic(
                os.path.join(a.out_dir, "flags.json"),
                json.dumps(
                    sorted(
                        self.st["flags"].values(),
                        key=lambda f: (f["kind"], str(f["sat"])),
                    ),
                    indent=1,
                )
                + "\n",
            )
            write_atomic(
                os.path.join(a.out_dir, "fold.log"), "\n".join(self.log_lines) + "\n"
            )
        held = dict(collections.Counter(p.get("held") for p in self.st["pending"]))
        self.log(
            "done: %d commit%s, %d held %s, %d flags"
            % (
                len(self.commits),
                "" if len(self.commits) == 1 else "s",
                len(self.st["pending"]),
                held,
                len(self.st["flags"]),
            )
        )
        return self.commits


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--db", default=gdb.DB_PATH, help="the library (default: this worktree's)"
    )
    ap.add_argument("--proposals-dir", default=os.path.join(BASE, "proposals"))
    ap.add_argument(
        "--chord-inbox",
        default=os.path.join(BASE, "inbox", "chord"),
        help="read for flags only",
    )
    ap.add_argument(
        "--gx10-inbox",
        default=os.path.join(BASE, "inbox", "gx10"),
        help="read for flags only",
    )
    ap.add_argument("--state", default=os.path.join(BASE, "fold_state.json"))
    ap.add_argument("--site-copy", default=SITE_COPY, help="'' copies nothing")
    ap.add_argument("--lock", default=LOCK)
    ap.add_argument("--lock-wait-s", type=float, default=LOCK_WAIT_S)
    ap.add_argument("--branch", default=BRANCH)
    ap.add_argument(
        "--chord-prns",
        help="CHORD's GW chain PRN list; without it every PRN new to the library is flagged",
    )
    ap.add_argument(
        "--migrate",
        action="store_true",
        help="turn a hand-set code reference update() would undo into a verdict (SPEC 6 step 0)",
    )
    ap.add_argument(
        "--apply-theta",
        action="store_true",
        help="apply theta proposals (held by default)",
    )
    ap.add_argument(
        "--allow-gated-codes",
        action="store_true",
        help="write the codes of latitude-gated satellites",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="work on a copy: no lock, no git, no site copy",
    )
    ap.add_argument("--out-dir", help="dry-run output (default %s/fold)" % DRYRUN)
    ap.add_argument(
        "--fresh",
        action="store_true",
        help="dry run: ignore --state (read every proposal)",
    )
    ap.add_argument("--dryrun-root", default=DRYRUN, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.dry_run:
        a.out_dir = a.out_dir or os.path.join(a.dryrun_root, "fold")
        root = os.path.realpath(a.dryrun_root)
        if not (os.path.realpath(a.out_dir) + "/").startswith(root + "/"):
            ap.error("--out-dir must lie under %s" % a.dryrun_root)
        os.makedirs(os.path.join(a.out_dir, "commits"), exist_ok=True)
        for f in glob.glob(os.path.join(a.out_dir, "commits", "*.txt")):
            os.remove(f)
        if a.fresh:
            a.state = None
        a.site_copy = ""
    fold = Fold(a)
    lock = None
    if not a.dry_run:
        lock = take_lock(a.lock, a.lock_wait_s)
        if lock is None:
            print(
                "%s lock %s busy for %.0f s: nothing done"
                % (now_utc(), a.lock, a.lock_wait_s),
                flush=True,
            )
            return 0
    try:
        fold.run()
    except Abort as exc:
        fold.log("abort: %s" % exc)
        try:
            fold.save_state()
        except (AttributeError, OSError):
            pass
        return 1
    finally:
        if lock is not None:
            lock.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
