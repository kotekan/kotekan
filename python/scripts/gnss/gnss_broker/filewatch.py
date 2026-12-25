"""File checks of the control passes, on threads of their own.

A pass that checks a file waits for the disk: on NFS a stat takes 5 s while the server is busy,
and a chain held that long loses telemetry and ends its carrier arcs. So the live broker's passes
use what was last read, and one thread per source checks its files and reads the changed ones.

A check that hangs no longer stops the passes, so it has to be seen: a pass that finds its source
unchecked for LATE periods logs it, and the publisher serves every source's age (get_file_checks).
"""

import threading
import time

from .transport import _log, _log_rl

PERIOD_S = 1.0  # between a thread's checks
LATE = 3  # periods without a finished check
LATE_LOG_S = 600.0  # between a source's log lines about that
_lock = threading.Lock()
_watches = {}  # (name, id(store)) -> its _Watch, which keeps the store alive
_on = False


class _Watch:
    """One source's checks."""

    def __init__(self, name, store, read, period_s, path):
        self.name, self.store, self.read, self.period_s = name, store, read, period_s
        self.path = path
        self.first = threading.Lock()  # held by the first read
        self.thread = None
        self.good = False  # a read has succeeded
        self.error = None  # what the last read raised
        self.t = time.monotonic()  # the last finished check
        self.t_said = None  # the last log line about a late one

    def check(self):
        try:
            self.read(self.store)
            self.good, self.error = True, None
        except Exception as e:
            self.error = "%s: %s" % (type(e).__name__, e)
            _log_rl(
                "filewatch-%s-%s" % (self.name, self.path),
                "file check %s (%s) failed (%s); %s"
                % (
                    self.name,
                    self.path,
                    self.error,
                    "the last read stands" if self.good else "nothing read yet",
                ),
                every_s=600.0,
            )
        self.t = time.monotonic()

    def run(self):
        while _on:
            time.sleep(self.period_s if self.good else min(self.period_s, PERIOD_S))
            self.check()

    def late(self):
        return time.monotonic() - self.t > LATE * self.period_s

    def say_late(self):
        now = time.monotonic()
        with _lock:
            if self.t_said is not None and now - self.t_said < LATE_LOG_S:
                return
            self.t_said = now
        _log(
            "file check %s (%s) is LATE: none has finished for %.0f s (one every %g s); the passes "
            "use the last read" % (self.name, self.path, now - self.t, self.period_s)
        )


def start():
    """Hand the reads to threads from here on. The live broker calls this. A replay and the tests
    do not: their files are read in step with the passes."""
    global _on
    _on = True


def poll(name, store, read, path, period_s=PERIOD_S):
    """Keep `store` current by read(store), which checks a source's files and puts what changed
    into the store, each value whole, since a pass may look at any time. `path` is for the log
    and snapshot().

    The first call for a store runs read and starts its thread; calls that arrive meanwhile wait
    for it, so none sees an empty store. Later calls return at once. Until a read succeeds every
    call raises, and the thread tries again each second. Before start() every call runs read.
    """
    if not _on:
        read(store)
        return
    key = (name, id(store))
    w = _watches.get(key)
    if w is None:
        with _lock:
            w = _watches.setdefault(key, _Watch(name, store, read, period_s, path))
    if w.thread is None:
        with w.first:
            if w.thread is None:
                w.check()
                t = threading.Thread(target=w.run, name="file-%s" % name, daemon=True)
                t.start()
                w.thread = t
    if not w.good:
        raise OSError("%s: nothing read yet (%s)" % (name, w.error))
    if w.late():
        w.say_late()


def snapshot():
    """[{source, path, period_s, age_s, late, error}] of every watched source: the seconds since
    its last finished check, and what that check raised."""
    return [
        {
            "source": w.name,
            "path": w.path,
            "period_s": w.period_s,
            "age_s": round(time.monotonic() - w.t, 1),
            "late": w.late(),
            "error": w.error,
        }
        for w in list(_watches.values())
    ]
