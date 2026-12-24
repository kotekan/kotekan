#!/usr/bin/env python3
"""The site receiver's records to cs00, a day at a time, and the expiry of the local rows.

    RUN/obs/<chain>_<day>.jsonl            the tracking rows        <chain>_<day>.jsonl.zst
    RUN/gw/csk/gw_csk_<day>.jsonl          GuoWang CSK symbols      gw_csk_<day>.jsonl.zst
    RUN/gw/stream/gw_clock_stream_<day>.jsonl  the clock terms sent gw_clock_stream_<day>.jsonl.zst
    RUN/gw/decoded.jsonl                   GuoWang messages, by t_unix  gw_decoded_<day>.jsonl.zst
    RUN/cs/halves/cs_*_<day>T*.bin         CentiSpace half-symbols  cs_halves_<day>.tar.zst
    RUN/symlog/<signal>/<day>/             L2P and L3OC symbols     symlog_<signal>_<day>.tar.zst
 -> ROOT/<YYYYMM>/

A day is taken once it is over and its files have been still for SETTLE_S. It is compressed on this
host's disk, copied at --mbps, then read back from cs00 and decompressed: the ledger
(RUN/obs_archive_ledger.json, a copy in ROOT) records it when that SHA-256 is the source's. A file
already on cs00 is never written over: if its content is not the source's it is reported as a clash.
The copy and the read-back hold rec_archive.py's lock, so that one job at a time is on cs00; when it
stays taken for --lock-wait the run ends and the next one goes on.

Only the tracking rows expire here, after --keep-days, and only when the ledger has the file as it
is now and its copy is on cs00 at the recorded size. A kill at any moment loses nothing.

    obs_archive.py                 cron, daily (README.md)
    obs_archive.py --dry-run       what it would archive and delete
"""
import argparse
import contextlib
import fcntl
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import time

RUN = "/home/kvand/gnss/standalone/run"
ROOT = "/mnt/cs00/data/kvand/obs_archive/site"
SPOOL = "/var/tmp/kvand-sa/obs_archive"
LOCK = "/var/tmp/gnss-rec/archive.lock"  # held by whatever writes to cs00 from this host (rec_archive.py)
SETTLE_S = 3600.0
CHUNK = 4 << 20
DAY_FILES = ("obs/*_%s.jsonl", "gw/csk/gw_csk_%s.jsonl", "gw/stream/gw_clock_stream_%s.jsonl")
DAY_RE = re.compile(r"_(20\d{6})\.jsonl$")
T_UNIX = re.compile(rb'"t_unix": ?([0-9.]+)')


def utc_day(t):
    return time.strftime("%Y%m%d", time.gmtime(t))


def read_json(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except FileNotFoundError:
        return {}


def write_json(path, obj):
    with open(path + ".tmp", "w") as fh:
        json.dump(obj, fh, indent=0, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(path + ".tmp", path)


class Pace:
    def __init__(self, mbps):
        self.rate, self.n, self.t0 = mbps * 1e6, 0, time.monotonic()

    def __call__(self, n):
        self.n += n
        if self.rate > 0:
            time.sleep(max(0.0, self.n / self.rate - (time.monotonic() - self.t0)))


def chunks(path, pace):
    """A file's bytes as its server has them, without leaving them in this host's page cache."""
    with open(path, "rb") as fh:
        fd = fh.fileno()
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        done = 0
        while b := fh.read(CHUNK):
            yield b
            pace(len(b))
            done += len(b)
            os.posix_fadvise(fd, 0, done, os.POSIX_FADV_DONTNEED)


# ------------------------------------------------------------------ what there is to archive
def key_of(paths):
    """[files, bytes, newest mtime (ns)]: changes when any of them does."""
    st = [os.stat(p) for p in paths]
    return [len(st), sum(s.st_size for s in st), max(s.st_mtime_ns for s in st)]


def items(run, ledger, now):
    """The closed days: [dict(name, day, kind, paths, key)], the oldest first."""
    today, out = utc_day(now), []

    def add(name, day, kind, paths):
        if day >= today:
            return
        key = key_of(paths)
        if now - key[2] * 1e-9 >= SETTLE_S:
            out.append(dict(name=name, day=day, kind=kind, paths=paths, key=key))

    for pat in DAY_FILES:
        for p in glob.glob(os.path.join(run, pat % ("[0-9]" * 8))):
            m = DAY_RE.search(p)
            if m:
                add(os.path.basename(p) + ".zst", m[1], "file", [p])
    for d in glob.glob(os.path.join(run, "symlog", "*", "[0-9]" * 8)):
        day, sig = os.path.basename(d), os.path.basename(os.path.dirname(d))
        files = sorted(glob.glob(os.path.join(d, "*")))
        if files:
            add("symlog_%s_%s.tar.zst" % (sig, day), day, "tar", files)
    halves = {}
    for p in sorted(glob.glob(os.path.join(run, "cs", "halves", "cs_*_*T*.bin"))):
        halves.setdefault(os.path.basename(p).split("_")[2][:8], []).append(p)
    for day, files in halves.items():
        add("cs_halves_%s.tar.zst" % day, day, "tar", files)
    dec = os.path.join(run, "gw", "decoded.jsonl")
    if os.path.exists(dec) and decoded_name(utc_day(now - 86400)) not in ledger and now % 86400 >= SETTLE_S:
        for day, n in decoded_days(dec).items():
            if day < today:
                out.append(dict(name=decoded_name(day), day=day, kind="decoded", paths=[dec], key=[1, n, 0]))
    return sorted(out, key=lambda x: (x["day"], x["name"]))


def decoded_name(day):
    return "gw_decoded_%s.jsonl.zst" % day


def decoded_lines(path):
    """(day, line) of the message file's whole lines."""
    with open(path, "rb") as fh:
        for line in fh:
            m = T_UNIX.search(line)
            if m and line.endswith(b"\n"):
                yield utc_day(float(m[1])), line


def decoded_days(path):
    out = {}
    for day, line in decoded_lines(path):
        out[day] = out.get(day, 0) + len(line)
    return out


# ------------------------------------------------------------------ source -> compressed file
class Tee:
    """The write end of a compressor: hashes, counts and paces what goes through."""

    def __init__(self, out, pace):
        self.out, self.pace, self.sha, self.n = out, pace, hashlib.sha256(), 0

    def write(self, b):
        self.sha.update(b)
        self.n += len(b)
        self.out.write(b)
        self.pace(len(b))
        return len(b)


def feed(it, w):
    if it["kind"] == "file":
        for b in chunks(it["paths"][0], lambda n: None):
            w.write(b)
    elif it["kind"] == "tar":
        with tarfile.open(fileobj=w, mode="w|") as t:
            for p in it["paths"]:
                t.add(p, arcname=os.path.join(it["day"], os.path.basename(p)), recursive=False)
    else:
        for day, line in decoded_lines(it["paths"][0]):
            if day == it["day"]:
                w.write(line)


def compress(it, dst, a):
    """The item in dst, zstd; (SHA-256, bytes) of what went in."""
    with open(dst, "wb") as fh:
        z = subprocess.Popen(["zstd", "-q", "-c", "-%d" % a.level], stdin=subprocess.PIPE, stdout=fh)
        try:
            w = Tee(z.stdin, Pace(a.read_mbps))
            feed(it, w)
        finally:
            z.stdin.close()
            rc = z.wait()
    if rc:
        raise OSError("zstd: exit %d" % rc)
    return w.sha.hexdigest(), w.n


def copy(src, dst, mbps):
    """src to dst, which appears only whole and on the server's disk."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    pace = Pace(mbps)
    with open(src, "rb") as i, open(dst + ".part", "wb") as o:
        while b := i.read(CHUNK):
            o.write(b)
            pace(len(b))
        o.flush()
        os.fsync(o.fileno())
    os.rename(dst + ".part", dst)


def content(path, mbps):
    """(SHA-256, bytes) of an archived file's content, read from the server."""
    z = subprocess.Popen(["zstd", "-q", "-d", "-c"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    # the feeder is a child of its own: this process reads the other end
    pid = os.fork()
    if pid == 0:
        rc = 1
        try:
            z.stdout.close()
            for b in chunks(path, Pace(mbps)):
                z.stdin.write(b)
            z.stdin.close()
            rc = 0
        finally:
            os._exit(rc)
    z.stdin.close()
    h, n = hashlib.sha256(), 0
    while b := z.stdout.read(CHUNK):
        h.update(b)
        n += len(b)
    z.stdout.close()
    fed = os.waitpid(pid, 0)[1]
    if z.wait() or fed:
        return None, n
    return h.hexdigest(), n


# ------------------------------------------------------------------ a run
class Busy(Exception):
    """Another job kept cs00's lock."""


@contextlib.contextmanager
def cs00(path, wait_s):
    with open(path, "a") as fh:
        end = time.monotonic() + wait_s
        while True:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= end:
                    raise Busy(path)
                time.sleep(min(5.0, wait_s))
        yield


def archive(it, a):
    """One item on cs00 and read back: its ledger entry, or None when the file there is another."""
    dst = os.path.join(a.root, it["day"][:6], it["name"])
    tmp = os.path.join(a.spool, it["name"])
    try:
        sha, n = compress(it, tmp, a)
        if it["kind"] != "decoded" and key_of(it["paths"]) != it["key"]:
            raise OSError("changed while it was read")
        with cs00(a.lock, a.lock_wait):
            if not os.path.exists(dst):
                copy(tmp, dst, a.mbps)
            back = content(dst, a.mbps)
        if back != (sha, n):
            return None
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return dict(key=it["key"], sha256=sha, bytes=n, size=os.stat(dst).st_size, at=round(time.time()))


def on_root(root, name, day, size):
    try:
        return os.stat(os.path.join(root, day[:6], name)).st_size == size
    except OSError:
        return False


def expired(run, ledger, a, now):
    """(the rows past their keep time that may go, those that may not)."""
    go, stay = [], []
    for p in sorted(glob.glob(os.path.join(run, DAY_FILES[0] % ("[0-9]" * 8)))):
        if now - os.stat(p).st_mtime < a.keep_days * 86400:
            continue
        name = os.path.basename(p) + ".zst"
        e = ledger.get(name)
        ok = e and e["key"] == key_of([p]) and on_root(a.root, name, DAY_RE.search(p)[1], e["size"])
        (go if ok else stay).append(p)
    return go, stay


def run(a, now=None):
    now = time.time() if now is None else now
    if not os.path.isdir(os.path.dirname(a.root)):
        raise OSError("%s is not there: cs00 not mounted?" % os.path.dirname(a.root))
    path = os.path.join(a.run, "obs_archive_ledger.json")
    ledger = read_json(path)
    res = dict(at=round(now), archived=0, bytes=0, size=0, deleted=0, clash=[], errors=[], kept_past_expiry=[],
               busy=False)
    todo = [i for i in items(a.run, ledger, now) if i["name"] not in ledger
            or i["kind"] != "decoded" and ledger[i["name"]]["key"] != i["key"]]
    if a.dry_run:
        for i in todo:
            print("archive %-40s %10.1f MB" % (i["name"], i["key"][1] / 1e6))
        go, stay = expired(a.run, ledger, a, now)
        print("%d to archive, %.1f GB; %d to delete, %d past expiry without a verified copy"
              % (len(todo), sum(i["key"][1] for i in todo) / 1e9, len(go), len(stay)))
        return res
    os.makedirs(a.spool, exist_ok=True)
    os.makedirs(a.root, exist_ok=True)
    for i in todo[: a.max_files or None]:
        try:
            e = archive(i, a)
        except Busy:
            res["busy"] = True
            break
        except OSError as x:
            res["errors"].append("%s: %s" % (i["name"], x))
            continue
        if e is None:
            res["clash"].append(i["name"])
            continue
        ledger[i["name"]] = e
        write_json(path, ledger)
        res["archived"] += 1
        res["bytes"] += e["bytes"]
        res["size"] += e["size"]
    go, stay = expired(a.run, ledger, a, now)
    for p in go:
        os.unlink(p)
        res["deleted"] += 1
    res["kept_past_expiry"] = [os.path.basename(p) for p in stay]
    res["waiting"] = max(0, len(todo) - res["archived"])
    if res["archived"]:
        write_json(os.path.join(a.root, "ledger.json"), ledger)
    write_json(os.path.join(a.run, "obs_archive_status.json"), res)
    return res


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=RUN)
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--spool", default=SPOOL)
    ap.add_argument("--keep-days", type=float, default=60.0, help="the local tracking rows' keep time")
    ap.add_argument("--mbps", type=float, default=25.0, help="pace on cs00, MB/s (0: unpaced)")
    ap.add_argument("--read-mbps", type=float, default=60.0, help="pace of the local read, MB/s (0: unpaced)")
    ap.add_argument("--level", type=int, default=3, help="zstd level")
    ap.add_argument("--max-files", type=int, default=0, help="archive at most this many (0: all)")
    ap.add_argument("--lock", default=LOCK, help="rec_archive.py's lock")
    ap.add_argument("--lock-wait", type=float, default=1200.0, help="wait this long for it (s)")
    ap.add_argument("--dry-run", action="store_true")
    return ap


def main():
    a = parser().parse_args()
    lock = open(os.path.join(a.run, "obs_archive.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return  # the last run is still copying
    r = run(a)
    if not a.dry_run:
        print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), json.dumps(r), flush=True)
    sys.exit(bool(r["clash"] or r["errors"] or r["kept_past_expiry"]))


if __name__ == "__main__":
    main()
