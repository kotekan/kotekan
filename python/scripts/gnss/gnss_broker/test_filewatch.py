"""A control pass does not wait for the disk: after filewatch.start() every file it needs is
checked and read on another thread, and a pass gets what was last read.

    python3 -m gnss_broker.test_filewatch

Each reader's source is a file whose stat blocks, as one on NFS does while the server is busy.
TestLiveBroker runs the broker itself against broker_fakefleet.py.
"""

import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.request
from datetime import datetime, timezone
from unittest import mock

import decoded_eph
import gnss_brdc_supply
import gnss_ephemeris as ge
from gnss_broker import almanac, deadreckon, filewatch, prnmap, sky, transport

T = 1.4e9  # GPST
SNX = """+SATELLITE/IDENTIFIER
%s 2010-022A 36585 GPS-IIF
-SATELLITE/IDENTIFIER
+SATELLITE/PRN
%s 2010:148:00000 0000:000:00000 G25
-SATELLITE/PRN
"""


def eph(prn):
    r = dict(sys="G", prn=prn, signal="GPS_L5_CNAV", toe_field="toe", toe_gpst=T)
    return json.dumps({"eph": [dict(r, eph={"toe": 0.0})]})


def table(catnum):
    r = dict(
        sys="W", prn=7, catnum=catnum, health=0, toe_gpst=T, t0_gpst=T, t1_gpst=T + 60.0
    )
    r.update(dt=60.0, pos=[[7e6, 0.0, 0.0]] * 2, vel=[[0.0] * 3] * 2, clk_s=0.0)
    return json.dumps({"records": [r], "transits": [r]})


def pages(name):
    e = {"nav_pages": ["a", "b", "c", "d"], "utc": "2026-12-25T00:00:00Z"}
    return json.dumps({name: e})


class Source(unittest.TestCase):
    """A source file, and the threads on with a check every 20 ms."""

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = os.path.join(d.name, "source.json")
        self.free = threading.Event()  # cleared: a stat of the source blocks
        self.free.set()
        self.waiting = threading.Event()  # a thread is held by one
        self.logs = []
        stat = os.stat

        def held(p, *a, **kw):
            if p == self.path and not self.free.is_set():
                self.waiting.set()
                self.free.wait(30.0)
            return stat(p, *a, **kw)

        poll = filewatch.poll

        def fast(name, store, read, path, period_s=None):
            poll(name, store, read, path, 0.02)

        for m in (
            mock.patch("os.stat", held),
            mock.patch.object(filewatch, "_on", True),
            mock.patch.object(filewatch, "poll", fast),
            mock.patch.object(filewatch, "_log", self.logs.append),
            mock.patch.object(filewatch, "_log_rl", lambda k, m, every_s: None),
            mock.patch.object(sky, "_log"),
            mock.patch.object(deadreckon, "_log_rl"),
        ):
            m.start()
            self.addCleanup(m.stop)
        self.addCleanup(self.free.set)

    def write(self, text):
        time.sleep(0.02)  # no two files of one mtime
        tmp = self.path + ".tmp"
        with open(tmp, "w") as fh:
            fh.write(text)
        os.replace(tmp, self.path)

    def until(self, true, why):
        t = time.monotonic()
        while not true():
            self.assertLess(time.monotonic() - t, 10.0, why)
            time.sleep(0.01)

    def watch(self, store):
        """filewatch.snapshot()'s row of `store`."""
        ws = list(filewatch._watches.values())
        return filewatch.snapshot()[[w.store is store for w in ws].index(True)]


class TestPassesDoNotWait(Source):
    def check(self, text, look):
        """text(k) is the source holding value k; look() is a pass's use of it, giving k."""
        self.write(text(1))
        self.assertEqual(look(), 1, "the first pass reads the file")
        self.assertEqual(look(), 1)
        self.free.clear()
        self.assertTrue(self.waiting.wait(10.0), "no thread checks the file")
        self.write(text(2))
        t = time.monotonic()
        self.assertEqual(look(), 1)
        self.assertLess(time.monotonic() - t, 1.0, "the pass waited for the file")
        self.free.set()
        self.until(lambda: look() == 2, "the change is never read")

    def test_decoded_ephemerides(self):
        rd = decoded_eph.Reader([self.path], poll=filewatch.poll)
        self.check(eph, lambda: rd.entries(T, sys="G")[0][1])

    def test_gw_table(self):
        self.write(table(1))
        st = sky.gw_store(ge, self.path)

        def look():
            sky.gw_refresh(st)
            return st["eph"][("W", 7)][0]["catnum"]

        self.check(table, look)

    def test_gw_transits(self):
        st = sky.gw_transit_store(self.path)
        self.check(table, lambda: list(sky.gw_transits(ge, st))[0][1])

    def test_live_pages(self):
        args = types.SimpleNamespace(gw_live_pages=self.path)
        ctx = types.SimpleNamespace(dr_state={}, args=args)
        self.check(
            lambda k: pages("DIGUI-%d" % k),
            lambda: int(list(deadreckon.gw_live_pages(ctx))[0][6:]),
        )

    def test_brdc_files(self):
        # A file newer than the parsed set is parsed at the next pass.
        def parse(files):
            with open(files[0]) as fh:
                return {"k": int(fh.read())}

        mod = types.SimpleNamespace(
            fetch_brdc=lambda t, block: [self.path],
            parse_rinex_nav=parse,
            predict_all=lambda *a, **kw: {},
        )
        st = {"mod": mod, "eph": None, "eph_t": 0.0}
        now = datetime.now(timezone.utc)

        def look():
            sky.brdc_predict(st, 0.0, 0.0, 0.0, "G", 1, now, 1e9)
            return st["eph"]["k"]

        with (
            mock.patch.object(sky, "_SKY_NEWFILE_CHECK_S", 0.0),
            mock.patch.object(gnss_brdc_supply, "bkg_published", lambda t: 0.0),
        ):
            self.check(str, look)

    def test_igs_registry(self):
        names = {1: "G062", 2: "G063"}
        with (
            mock.patch.object(prnmap, "_IGS_SNX", self.path),
            mock.patch.object(prnmap, "_parsed", {"read": None}),
        ):
            self.check(
                lambda k: SNX % (names[k], names[k]),
                lambda: {"G062": 1, "G063": 2}[prnmap._prn_svn_blocks("G")[25][0]],
            )

    def test_pairs_db(self):
        def db(k):
            sat = lambda role, prn: ("CS01 %s" % role, dict(norad=1, g2_phase=prn - 1))
            return json.dumps({"satellites": dict([sat("P1", 7), sat("P2", k)])})

        def read(path, whole=prnmap.read_pairs_db):
            os.stat(path)  # it opens the file at once, and here a stat is what blocks
            return whole(path)

        st = prnmap.PrnMapState()
        args = types.SimpleNamespace(prn_pairs_db=self.path)
        ctx = types.SimpleNamespace(args=args)
        with mock.patch.object(prnmap, "read_pairs_db", read):
            self.check(db, lambda: prnmap._pairs(ctx, st)[7])
            os.unlink(self.path)
            self.until(lambda: self.watch(st.pairs_db)["error"], "the loss is unseen")
            self.assertEqual(prnmap._pairs(ctx, st), {7: 2}, "the last read stands")


class TestStart(Source):
    """Chains that start together."""

    def chains(self, n, look):
        got = []

        def run():
            t = time.monotonic()
            got.append((look(), time.monotonic() - t))

        ts = [threading.Thread(target=run) for _ in range(n)]
        for t in ts:
            t.start()
        return got, ts

    def test_all_get_the_first_read(self):
        # A chain told "nothing read yet" at startup would run without its signal-capability
        # set until the next re-read, prnmap.CAPABLE_REFRESH_S later.
        self.write(SNX % ("G062", "G062"))
        self.free.clear()
        with (
            mock.patch.object(prnmap, "_IGS_SNX", self.path),
            mock.patch.object(prnmap, "_parsed", {"read": None}),
        ):
            got, ts = self.chains(27, lambda: prnmap.prn_blocks("G"))
            self.assertTrue(self.waiting.wait(10.0))
            time.sleep(0.2)
            self.free.set()
            for t in ts:
                t.join(10.0)
        self.assertEqual([g for g, _ in got], [{25: "GPS-IIF"}] * 27)

    def test_a_first_read_that_fails_holds_them_once(self):
        # The source is missing and each stat takes 0.3 s: no chain waits for more than one, and
        # the thread reads the source once it is there.
        by = []

        def read(st):
            by.append(threading.current_thread().name)
            if not os.path.exists(self.path):
                time.sleep(0.3)
                raise OSError("not there yet")
            st["k"] = 1

        st = {}

        def look():
            try:
                filewatch.poll("late-file", st, read, self.path)
            except OSError as e:
                return str(e)

        got, ts = self.chains(5, look)
        for t in ts:
            t.join(10.0)
        for err, wait in got:
            self.assertIn("not there yet", err)
            self.assertLess(wait, 0.55)
        self.assertEqual(len([n for n in by if n != "file-late-file"]), 1)
        self.assertIn("not there yet", self.watch(st)["error"])
        self.write("")
        self.until(lambda: look() is None, "the source is never read")
        self.assertEqual(st, {"k": 1})
        self.assertIsNone(self.watch(st)["error"])

    def test_a_registry_that_comes_late_is_read_at_startup_and_a_minute_later(self):
        sig = "gps_l5"
        ctx = types.SimpleNamespace(
            args=types.SimpleNamespace(signal_capability=sig),
            alm_sys="G",
            alm_min_prn=19,
            dr_min_prn=19,
            capable=None,
            capable_t=0.0,
        )
        now = prnmap.CAPABLE_REFRESH_S
        snx = (SNX % ("G041", "G041")).replace("GPS-IIF", "GPS-IIR-A")

        def refresh(t):
            with mock.patch.object(almanac, "_now", lambda: t):
                almanac._refresh_capable(ctx)
            return ctx.capable

        with (
            mock.patch.object(prnmap, "_IGS_SNX", self.path),
            mock.patch.object(prnmap, "_parsed", {"read": None}),
            mock.patch.object(almanac, "_log", self.logs.append),
        ):
            self.assertEqual(prnmap.signal_incapable_prns(sig, fresh=True), set())
            with mock.patch.object(filewatch._Watch, "run", lambda w: None):  # no retry
                self.assertIsNone(refresh(now))
                self.write(snx)
                self.assertEqual(prnmap.signal_incapable_prns(sig), set())
                self.assertEqual(prnmap.signal_incapable_prns(sig, fresh=True), {25})
        # That store has no thread: another one for the re-read.
        with (
            mock.patch.object(prnmap, "_IGS_SNX", self.path),
            mock.patch.object(prnmap, "_parsed", {"read": None}),
            mock.patch.object(almanac, "_log", self.logs.append),
        ):
            self.assertIsNone(refresh(now + prnmap.CAPABLE_RETRY_S - 1.0))
            got = refresh(now + prnmap.CAPABLE_RETRY_S)
            self.assertEqual(got, set(range(1, 64)) - {25})
            self.assertEqual((ctx.alm_min_prn, ctx.dr_min_prn), (19, 19))
            self.assertIn("now 62 capable PRN(s)", self.logs[-1])
            # A BeiDou chain's PRN floor is for want of the registry.
            ctx.alm_sys, ctx.args.signal_capability = "C", "bds_b2a"
            self.write(snx.replace("GPS-IIR-A", "BDS-2M").replace("G25", "C14"))
            prnmap._parsed["read"] = None
            self.assertEqual(prnmap.signal_incapable_prns("bds_b2a", fresh=True), {14})
            refresh(now + prnmap.CAPABLE_RETRY_S + prnmap.CAPABLE_REFRESH_S)
            self.assertEqual((ctx.alm_min_prn, ctx.dr_min_prn), (1, 1))
            self.assertEqual(ctx.capable, set(range(1, 64)) - {14})

    def test_each_downloads_the_registry_to_its_own_file(self):
        both = threading.Barrier(2)  # both have their temporary file open

        class Reply(io.BytesIO):
            def read(self):
                both.wait(10.0)
                return super().read()

        with (
            mock.patch.object(prnmap, "_IGS_SNX", self.path),
            mock.patch.object(prnmap, "_IGS_PINNED", False),
            mock.patch.object(prnmap, "_log", self.logs.append),
            mock.patch("urllib.request.urlopen", lambda *a, **kw: Reply(b"registry")),
        ):
            got, ts = self.chains(2, prnmap.ensure_registry)
            for t in ts:
                t.join(10.0)
        self.assertEqual(([g for g, _ in got], self.logs), ([0.0, 0.0], []))
        self.assertEqual(os.listdir(os.path.dirname(self.path)), ["source.json"])


class TestOffThePasses(Source):
    """What a pass no longer sees by itself."""

    def test_a_check_that_hangs_is_logged_and_served(self):
        self.write(table(1))
        st = sky.gw_store(ge, self.path)
        sky.gw_refresh(st)
        self.assertFalse(self.watch(st)["late"])
        self.free.clear()
        self.until(lambda: self.watch(st)["late"], "a check that hangs is not late")
        self.assertGreater(self.watch(st)["age_s"], -0.1)
        for _ in range(3):
            sky.gw_refresh(st)
        self.assertEqual(len(self.logs), 1, self.logs)
        self.assertIn("file check gw-table (%s) is LATE" % self.path, self.logs[0])
        self.free.set()
        self.until(lambda: not self.watch(st)["late"], "it stays late")

    def test_a_read_that_keeps_failing_leaves_the_last_one(self):
        st = {"k": 0}

        def read(st):
            if st["k"]:
                raise ValueError("bad file")
            st["k"] = 1

        filewatch.poll("bad", st, read, self.path)
        self.until(lambda: self.watch(st)["error"], "the failure is not served")
        filewatch.poll("bad", st, read, self.path)
        self.assertEqual(
            (st["k"], self.watch(st)["error"]), (1, "ValueError: bad file")
        )

    def test_a_page_gets_the_week_of_its_read_not_of_the_last_pass(self):
        now = time.time()
        frozen = transport._TR._t
        frozen.v = now - 600.0  # the clock of the pass that asked last
        self.addCleanup(vars(frozen).pop, "v", None)

        def sow(t):
            t += deadreckon.BDT_MINUS_UTC_S - deadreckon.BDT_EPOCH_UNIX
            return json.dumps(
                {"DIGUI-1": {"nav_pages": list("abcd"), "sow": {"1": t % 604800}}}
            )

        args = types.SimpleNamespace(gw_live_pages=self.path)
        ctx = types.SimpleNamespace(dr_state={}, args=args)

        def sent():
            return deadreckon.gw_live_pages(ctx)["DIGUI-1"][1]

        self.write(sow(now - 700.0))
        self.assertAlmostEqual(sent(), now - 700.0, places=3)
        self.write(sow(now - 2.0))
        self.until(
            lambda: sent() != now - 700.0 and sent() > now - 699.0, "a week back"
        )
        self.assertAlmostEqual(sent(), now - 2.0, places=3)


class TestInStep(unittest.TestCase):
    def test_before_start_every_call_reads(self):
        got = []
        with mock.patch.object(filewatch, "_on", False):
            for _ in range(3):
                filewatch.poll(
                    "x", got, lambda st: st.append(threading.get_ident()), ""
                )
        self.assertEqual(got, [threading.get_ident()] * 3)


class TestLiveBroker(unittest.TestCase):
    """gps_distributed_broker.py puts the reads on threads, also while it records, and not in a
    replay."""

    def test_threads_live_and_recording_but_not_in_a_replay(self):
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        fleet = os.path.join(here, "../../../scripts/gnss/broker_fakefleet.py")
        ports = []
        for _ in range(2):
            with socket.socket() as k:
                k.bind(("localhost", 0))
                ports.append(k.getsockname()[1])
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        rec, gw = os.path.join(d.name, "rec.jsonl"), os.path.join(d.name, "gw.json")
        with open(gw, "w") as fh:
            fh.write(table(1))
        args = (
            "--detectors {0}/gps_search --trackers {0}/track --combiner {0}/combiner "
            "--time0-endpoint telescope/time0_ns --rest-url {0} --hops-per-sec 195312.5 "
            "--interval 0.1 --signal gw_1202 --almanac --almanac-source brdc --gw-table {1} "
            "--lat 0 --lon 0 --alt 0 --boresight 180,85"
        ).format("http://localhost:%d" % ports[0], gw)
        env = dict(os.environ, HOME=d.name)
        broker = [sys.executable, "gps_distributed_broker.py"] + args.split()
        live = broker + ["--publish-port", str(ports[1]), "--transcript-write", rec]
        kw = dict(
            cwd=here, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT
        )
        for cmd in ([sys.executable, fleet, "--port", str(ports[0])], live):
            p = subprocess.Popen(cmd, **kw)
            self.addCleanup(p.wait)
            self.addCleanup(p.kill)
        t = time.monotonic()
        got = []
        while not got:
            self.assertLess(
                time.monotonic() - t, 60.0, "no file is checked on a thread"
            )
            time.sleep(0.2)
            try:
                with urllib.request.urlopen(
                    "http://localhost:%d/get_file_checks" % ports[1], timeout=5.0
                ) as r:
                    got = json.load(r)
            except OSError:
                pass
        self.assertEqual([(g["source"], g["error"]) for g in got], [("gw-table", None)])
        time.sleep(1.0)
        p.kill()
        p.wait()
        code = (
            "import sys, gps_distributed_broker as b\nfrom gnss_broker import filewatch\n"
            "try:\n    b.main(sys.argv[1:])\nfinally:\n    print('ON', filewatch._on)\n"
        )
        out = subprocess.run(
            [sys.executable, "-c", code] + args.split() + ["--transcript-read", rec],
            cwd=here,
            env=env,
            capture_output=True,
            text=True,
            timeout=60.0,
        )
        self.assertIn("ON False", out.stdout, out.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
