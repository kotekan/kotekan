#!/usr/bin/env python3
"""The fleet broker keeps its last emits and the row writer asks for those since its last poll,
so two emits that land between polls are both rows. The broker's late cycles make this happen:
the cycle after one is on time and replaces its emit within a few tenths of a second.

Run: python3 test_obs_since.py
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from gnss_broker import publish, transport  # noqa: E402
from gnss_observables import SAMPLE_RATE_HZ, SAMPLES_PER_HOP  # noqa: E402

HOP_S = SAMPLES_PER_HOP / SAMPLE_RATE_HZ
HOP0, STEP = int(1000.0 / HOP_S), 20000  # emit n's hop is HOP0 + n * STEP, 0.1 s apart
PRNS = (3, 7)


class Broker(object):
    """A FleetPublisher with one chain, which also serves the F-engine's sample-0 epoch."""

    def __init__(self):
        self.pub = publish.FleetPublisher(0, lambda *a: None)
        self.view = self.pub.register("l5", signal="L5", band="L5")
        self.t0_ns = int((time.time() - 1000.0) * 1e9)
        self.n = 0  # emits published
        self.url = "http://127.0.0.1:%d" % self.pub._srv.server_address[1]
        get = self.pub._srv.RequestHandlerClass.do_GET

        def do_GET(h):
            if h.path != "/telescope/time0_ns":
                return get(h)
            body = json.dumps({"time0_ns": self.t0_ns}).encode()
            h.send_response(200)
            h.send_header("Content-Length", str(len(body)))
            h.end_headers()
            h.wfile.write(body)

        self.pub._srv.RequestHandlerClass.do_GET = do_GET

    def emit(self):
        """One cycle's rows, published as the DLL stage does; returns the emit's number."""
        transport._TR.tick()
        self.n += 1
        v = dict(p_pow=9.0, p_med=1.0, disc=0.0, q=2.0, q_floor=1.0, present=True)
        v.update(n_src=1, hop=HOP0 + self.n * STEP)
        self.view.update({p: v for p in PRNS}, {}, {})
        return self.n

    def get(self, path):
        with urllib.request.urlopen(self.url + path, timeout=5) as r:
            return json.load(r)

    def close(self):
        self.pub._srv.shutdown()
        self.pub._srv.server_close()


def emits(rows):
    """[(emit number, prn)] of status rows."""
    return [((r["fleet_hop"] - HOP0) // STEP, r["prn"]) for r in rows]


class TestStatusSince(unittest.TestCase):
    def setUp(self):
        self.b = Broker()
        self.addCleanup(self.b.close)

    def test_the_emits_since_a_time_oldest_first(self):
        sent = [self.b.emit() for _ in range(4)]
        rows = self.b.get("/l5/get_status?since=0")
        self.assertEqual(emits(rows), [(n, p) for n in sent for p in PRNS])
        t = [r["pub_t"] for r in rows if r["prn"] == PRNS[0]]
        self.assertEqual(t, sorted(set(t)))
        after = self.b.get("/l5/get_status?since=%r" % t[1])
        self.assertEqual(after, rows[2 * len(PRNS) :])
        self.assertEqual(self.b.get("/l5/get_status?since=%r" % t[-1]), [])
        self.assertEqual({r["chain"] for r in rows}, {"l5"})

    def test_without_since_only_the_newest_emit(self):
        self.b.emit()
        n = self.b.emit()
        rows = self.b.get("/l5/get_status")
        self.assertEqual(emits(rows), [(n, p) for p in PRNS])
        self.assertNotIn("pub_t", rows[0])

    def test_the_store_is_bounded(self):
        sent = [self.b.emit() for _ in range(publish.EMITS_KEPT + 3)]
        rows = self.b.get("/l5/get_status?since=0")
        self.assertEqual(emits(rows), [(n, p) for n in sent[3:] for p in PRNS])

    def test_a_since_that_is_no_number_is_refused(self):
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.b.get("/l5/get_status?since=now")
        self.assertEqual(e.exception.code, 400)


class TestWriter(unittest.TestCase):
    """gnss_observables.py itself, polling the publisher."""

    def setUp(self):
        self.b = Broker()
        self.addCleanup(self.b.close)
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.out = os.path.join(d.name, "rows.jsonl")
        self.polls = []  # what each status poll asked for
        for name in ("_collect", "_collect_since"):
            self._note(name)

    def _note(self, name):
        f = getattr(self.b.pub, name)

        def noted(ids, arg):
            if arg != "dets":
                self.polls.append(arg)
            return f(ids, arg)

        setattr(self.b.pub, name, noted)

    def start(self):
        args = "--combiner l5 --search l5 --sys X --band L5 --carrier-hz 1176450000"
        args += " --chip-rate-hz 10230000 --code-length 10230 --lat 0 --lon 0 --alt 0"
        w = subprocess.Popen(
            [sys.executable, os.path.join(HERE, "gnss_observables.py")]
            + args.split()
            + ["--gw-table", self.out + ".none", "--url", self.b.url]
            + ["--frame0-url", self.b.url, "--out", self.out],
            stderr=subprocess.DEVNULL,
        )
        self.addCleanup(w.wait)
        self.addCleanup(w.kill)
        self.wait(lambda: self.polls)

    def wait(self, done):
        t = time.time()
        while not done():
            self.assertLess(time.time() - t, 60.0, "the writer did not get there")
            time.sleep(0.02)

    def written(self, prn):
        """The emit numbers of a satellite's rows, in file order."""
        if not os.path.exists(self.out):
            return []
        with open(self.out) as f:
            rows = [json.loads(s) for s in f if s.endswith("\n")]
        t = [r["t"] - self.b.t0_ns * 1e-9 for r in rows if r["prn"] == prn]
        return [round((x / HOP_S - HOP0) / STEP) for x in t]

    def run_emits(self):
        """An emit before the writer starts, one after, then two between polls."""
        self.b.emit()
        self.start()
        a = self.b.emit()
        self.wait(lambda: a in self.written(PRNS[-1]))
        b, c = self.b.emit(), self.b.emit()
        self.wait(lambda: c in self.written(PRNS[-1]))
        n = len(self.polls)
        self.wait(lambda: len(self.polls) > n + 2)
        return a, b, c

    def test_two_emits_between_polls_are_both_rows_once(self):
        a, b, c = self.run_emits()
        for p in PRNS:
            self.assertEqual(self.written(p), [a, b, c])

    def test_a_broker_without_the_store_gives_its_newest_emit(self):
        # It ignores the query and serves rows with no pub_t.
        self.b.pub._collect_since = lambda ids, _: self.b.pub._collect(ids, "rows")
        a, _, c = self.run_emits()
        for p in PRNS:
            self.assertEqual(self.written(p)[-2:], [a, c])


if __name__ == "__main__":
    unittest.main()
