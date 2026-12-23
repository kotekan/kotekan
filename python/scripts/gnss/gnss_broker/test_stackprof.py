"""The profile names each thread's place, is refused to other hosts, and runs one at a time.

    python3 -m gnss_broker.test_stackprof
"""

import json
import sys
import threading
import time
import urllib.error
import urllib.request

from gnss_broker import stackprof
from gnss_broker.publish import FleetPublisher


def _spin_here(stop):
    x = 0
    while not stop.is_set():
        for i in range(500):
            x += i


def _wait_here(stop):
    stop.wait()


def _churn_here(stop):
    """Frames, dicts and exceptions made and dropped while the samples are taken."""

    def inner(n):
        if n == 0:
            raise KeyError(n)
        return inner(n - 1)

    while not stop.is_set():
        try:
            inner(12)
        except KeyError:
            sorted({i: [i] * 3 for i in range(50)}, key=lambda k: -k)


def _get(url):
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def main():
    text = (
        "Thread 0x00007f01 [bds_b1c] (most recent call first):\n"
        '  File "/a/fleet.py", line 12 in fold\n'
        '  File "/a/cli.py", line 9 in <lambda>\n\n'
        "Current thread 0x00007f02 (most recent call first):\n"
        '  File "/a/x.py", line 1 in y\n'
    )
    assert stackprof.parse(text, {0x7F01: "bds_b1c"}) == [
        ("bds_b1c", (("fleet.py", 12, "fold"), ("cli.py", 9, "<lambda>"))),
        ("?", (("x.py", 1, "y"),)),
    ]

    stop = threading.Event()
    work = [(_spin_here, "spin"), (_wait_here, "wait")] + [
        (_churn_here, "churn%d" % i) for i in range(6)
    ]
    threads = [threading.Thread(target=f, args=(stop,), name=n) for f, n in work]
    for t in threads:
        t.start()
    pub = FleetPublisher(0, lambda *a: None)
    base = "http://127.0.0.1:%d" % pub._srv.server_address[1]
    try:
        got = []
        first = threading.Thread(
            target=lambda: got.append(_get(base + "/get_profile?s=3&hz=25"))
        )
        first.start()
        time.sleep(0.5)
        assert (
            _get(base + "/get_profile?s=0.1")[0] == 409
        ), "a second profile must be refused"
        assert _get(base + "/get_status")[0] == 200, "the publisher serves on meanwhile"
        first.join()
        code, body = got[0]
        r = json.loads(body)
        # A build with a GIL starves the sampler among these spinning threads.
        assert code == 200 and r["samples"] >= 5, (code, r.get("samples"))
        for _, name in work:
            mine = [s for s in r["stacks"] if s[1] == name]
            here = "_%s_here" % name.rstrip("0123456789")
            assert sum(s[0] for s in mine) == r["samples"], (name, "in every sample")
            assert all(any(f[2] == here for f in s[2]) for s in mine), (name, mine[0])
        assert _get(base + "/get_profile?s=x")[0] == 400
        assert _get(base + "/get_profile?s=0.2")[0] == 200, "free again afterwards"
    finally:
        stop.set()
        for t in threads:
            t.join()

    # Another host is refused before anything is sampled.
    class Far(pub._srv.RequestHandlerClass):
        def __init__(self):
            self.client_address, self.sent = ("10.0.0.1", 1), []

        def send_error(self, code, message=None):
            self.sent.append(code)

    far = Far()
    far._profile({})
    assert far.sent == [403], far.sent
    print("ok: %d samples, %.1f ms each" % (r["samples"], r["pause_ms"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
