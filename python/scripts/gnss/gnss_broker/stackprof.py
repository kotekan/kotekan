"""A sampling profile of the running broker: where each thread is, many times a second.

faulthandler takes the samples. It stops all threads and writes their stacks from C, which is
safe on a free-threaded build, where a Python reader of another thread's running frame is not.
A sample is wall time: a thread that waits is counted at the line where it waits, and the time
of a numpy or BLAS call at the Python line that made it.

Nothing runs until collect() is called; publish.py calls it for GET /get_profile from the
broker's own host.
"""

import collections
import faulthandler
import os
import re
import tempfile
import threading
import time

MAX_S = 120.0
MAX_HZ = 25.0
_THREAD = re.compile(
    r"(?:Current thread|Thread) 0x([0-9a-f]+)\b.*\(most recent call first\)"
)
_FRAME = re.compile(r'  File "(.*)", line (\d+) in (.*)')
_busy = threading.Lock()


class Busy(RuntimeError):
    """A profile is already being taken."""


def parse(text, names):
    """faulthandler's text -> [(thread name, ((file, line, function), ...))], innermost first.
    `names` is {thread ident: name}; a thread it lacks is "?"."""
    out = []
    for line in text.splitlines():
        m = _THREAD.match(line)
        if m:
            out.append((names.get(int(m.group(1), 16), "?"), []))
            continue
        m = _FRAME.match(line)
        if m and out:
            out[-1][1].append(
                (os.path.basename(m.group(1)), int(m.group(2)), m.group(3))
            )
    return [(name, tuple(frames)) for name, frames in out]


def collect(seconds, hz=10.0, sleep=time.sleep, clock=time.monotonic):
    """{"samples", "seconds", "pause_ms", "stacks": [[count, thread, [[file, line, function],
    ...]], ...]} over `seconds`, the thread that samples left out. pause_ms is the mean time one
    sample took, during which the broker stood still."""
    if not _busy.acquire(blocking=False):
        raise Busy("a profile is running")
    try:
        seconds = min(max(float(seconds), 0.1), MAX_S)
        period = 1.0 / min(max(float(hz), 0.1), MAX_HZ)
        me = threading.current_thread().name
        counts = collections.Counter()
        n, spent, t0 = 0, 0.0, clock()
        with tempfile.TemporaryFile() as f:
            while clock() - t0 < seconds:
                f.seek(0)
                f.truncate()
                a = clock()
                faulthandler.dump_traceback(file=f, all_threads=True)
                spent += clock() - a
                n += 1
                f.seek(0)
                names = {t.ident: t.name for t in threading.enumerate()}
                text = f.read().decode("utf-8", "replace")
                for name, frames in parse(text, names):
                    if name != me and frames:
                        counts[name, frames] += 1
                sleep(max(0.0, t0 + n * period - clock()))
        return {
            "samples": n,
            "seconds": clock() - t0,
            "pause_ms": 1e3 * spent / max(n, 1),
            "stacks": [
                [c, name, list(frames)] for (name, frames), c in counts.most_common()
            ],
        }
    finally:
        _busy.release()
