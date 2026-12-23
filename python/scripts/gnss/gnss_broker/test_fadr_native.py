"""The C++ one-instance fold (native/fadr_solo.cpp) against fleetadr.py's, bit for bit.

The bits are CPython 3.14's (its sum() of complex numbers is compensated); on an older Python the
same streams are compared to 1e-9.
"""

import cmath
import math
import os
import random
import sys
import unittest
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gnss_broker import fleetadr as fa  # noqa: E402
from gnss_broker import telem  # noqa: E402
import test_telem  # noqa: E402

HPR, FFT, NREC = 1920, 64, 20
EXACT = sys.version_info >= (3, 14)
FC = 1207140000.0
MODES = {
    "squared": {},
    "pilot": {"full_cycle": True},
    "wiped": {"wipe_signs": True},
}


class Client(object):
    """A telemetry client that hands out the windows given to it, once."""

    def __init__(self):
        self.f = {}

    def windows(self, chain, lag=1):
        return sorted(self.f)

    def frame_set(self, chain, win):
        return dict(self.f[win])


class Sat(object):
    """A satellite with a carrier residual, C/N0, symbols and faults of its own."""

    def __init__(self, prn, rng, mode):
        self.prn, self.rng, self.mode = prn, rng, mode
        self.cn0 = rng.choice((None, 24.0, 30.0, 36.0, 45.0, 52.0))
        self.hz = rng.choice((0.0, 0.3, 1.0, 8.0, 20.0))
        self.duty = rng.choice(((1.0,), (1.0, 0.01), (1.0, 0.4, 0.7)))
        self.head = rng.choice((0.4, 0.5, 1.0, 0.05))
        self.ph = rng.uniform(-3, 3)
        self.sym = 1.0
        self.fade = None  # (first record, last, amplitude)

    def row(self, k):
        r = self.rng
        amp = 1.0 if self.cn0 is not None else 0.0
        if self.fade and self.fade[0] <= k < self.fade[1]:
            amp *= self.fade[2]
        s = math.sqrt(1.0 / (2.0 * 10 ** ((self.cn0 or 40.0) / 10.0) * 1e-3))
        self.ph -= 2 * math.pi * self.hz * 1e-3
        c = amp * cmath.exp(1j * self.ph)
        e = 3.0 * self.duty[k % len(self.duty)]
        nxt = self.sym if self.mode == "pilot" else r.choice((1.0, -1.0))
        if self.mode == "pilot" and r.random() < 2e-4:
            nxt = -nxt
        f = self.head
        h = f * e * self.sym * c + math.sqrt(f) * e * s * complex(
            r.gauss(0, 1), r.gauss(0, 1)
        )
        t = (1 - f) * e * nxt * c + math.sqrt(1 - f) * e * s * complex(
            r.gauss(0, 1), r.gauss(0, 1)
        )
        self.sym = nxt
        if r.random() < 1e-3:
            e = 0.0
        if r.random() < 2e-4:
            h = complex(float("nan"), 0.0)
        if r.random() < 1e-3:
            h = 0j
        a = h + t if h else t
        dop = -2000.0 + 0.01 * k + 0.3 * r.random()
        cost, rank, src = r.choice(
            ((-1.0, 0.0, 0.0), (0.25, 2.0, 6.0), (0.5, 1.0, 1.0))
        )
        if r.random() < 1e-3:
            cost = float("inf")
        return {
            telem.REC_PRN: float(self.prn),
            telem.REC_DOPPLER: dop,
            telem.REC_P_RE: a.real,
            telem.REC_P_IM: a.imag,
            telem.REC_P_ENERGY: e,
            telem.REC_PH_RE: h.real,
            telem.REC_PH_IM: h.imag,
            telem.REC_TRIM_INC: 1e-4 * r.random(),
            telem.REC_PROJ_COST: cost,
            telem.REC_PROJ_K: rank,
            telem.REC_PROJ_SRC: src,
        }


def frame(win, sats, present, k0):
    rows = {}
    for r in range(NREC):
        for p, s in enumerate(sats):
            v = s.row(k0 + r)
            if present >> r & 1:
                rows.update({(r, p, slot): x for slot, x in v.items()})
    raw = test_telem._make_frame(
        inst="cx40.0",
        win=win,
        n_rec=NREC,
        n_prn=len(sats),
        hops_per_record=HPR,
        fft_len=FFT,
        present=present,
        rows=rows,
    )
    return telem.TelemFrame(telem._HDR.unpack_from(raw, 0), raw, 0.0)


def inner(py, prn):
    """NativeFleetAdr.probe's values from the Python fold's SatAdr."""
    s = py.sats[prn]
    inst = "cx40.0"
    lv, prev = s.lvl.get(inst, [0.0, 0]), s.inst_prev[inst]
    loop = s.loop.get(inst) or fa.SignLoop()
    b = s.blk[inst]
    return (
        lv[0],
        float(lv[1]),
        s.inst_x.get(inst, 0.0),
        float(s.run),
        float(s.dark),
        float(s.noenergy),
        float(s.nb),
        b[0].real,
        b[0].imag,
        prev[2].real,
        prev[2].imag,
        loop.th,
        loop.om,
        loop.amp,
        loop.pow_i,
        loop.pow_q,
        loop.rsum.real,
        loop.rsum.imag,
        loop.rpow,
        float(loop.n),
    )


@unittest.skipIf(
    fa.NativeFleetAdr.lib() is None, "build it: python3 -m gnss_broker.native"
)
class TestNative(unittest.TestCase):
    def same(self, a, b, what):
        if EXACT:
            self.assertEqual(repr(a), repr(b), what)
        else:
            self.close(a, b, what)

    def close(self, a, b, what):
        if isinstance(a, dict):
            self.assertEqual(list(a), list(b), what)
            for k in a:
                self.close(a[k], b[k], (what, k))
        elif isinstance(a, (list, tuple)):
            self.assertEqual(len(a), len(b), what)
            for x, y in zip(a, b):
                self.close(x, y, what)
        elif isinstance(a, float):
            self.assertAlmostEqual(a, b, delta=1e-9 * max(1.0, abs(a)), msg=str(what))
        else:
            self.assertEqual(a, b, what)

    def stream(self, mode, seed, n_pass=60):
        rng = random.Random(seed)
        logs = [], []
        kw = dict(
            hpr=2048, min_inst=1, hps=Fraction(1920000), grid_s=1.0, **MODES[mode]
        )
        py = fa.FleetAdr(log=logs[0].append, **kw)
        cc = fa.NativeFleetAdr(log=logs[1].append, **kw)
        sats = [Sat(p, rng, mode) for p in rng.sample(range(1, 60), 6)]
        cl, win, now, seen = (
            Client(),
            5000,
            1000.0,
            {"arcs": 0, "breaks": 0, "silent": 0},
        )
        for i in range(n_pass):
            cl.f = {}
            x = rng.random()
            if x < 0.08:
                win += rng.choice((1, 2, 3, 5, 40))  # windows lost
            elif x < 0.10 and win > 2000:
                win -= 2000  # an F-engine re-base
            elif x < 0.14:
                now += 31.0  # everything held is forgotten
            if x > 0.9:
                j = rng.randrange(len(sats))
                sats[j] = Sat(rng.randrange(1, 60), rng, mode)
            if x > 0.8:
                s = rng.choice(sats)
                k = win * NREC
                s.fade = (
                    k,
                    k + rng.choice((15, 60, 100, 700)),
                    rng.choice((0.0, 0.05, 0.3)),
                )
            cut = 0
            if (
                rng.random() < 0.3
            ):  # a gap of 41 to 59 records, about SignLoop's longest
                win += 2
                cut = rng.randrange(1, NREC)
            for _ in range(rng.choice((0, 1, 5, 10, 20))):
                present = ((1 << NREC) - 1) & ~((1 << cut) - 1)
                cut = 0
                y = rng.random()
                if y < 0.05:
                    present &= ~(1 << rng.randrange(NREC))
                elif y < 0.08:
                    present &= rng.getrandbits(NREC)
                elif y < 0.09:
                    present = 0
                order = sats if y > 0.05 else rng.sample(sats, len(sats))
                cl.f[win] = {"cx40.0": frame(win, order, present, win * NREC)}
                win += 1
            now += 0.2
            want = {s.prn for s in sats}
            if rng.random() < 0.05:
                want.discard(rng.choice(sats).prn)
            n = [f.fold_windows(cl, "c", want, now) for f in (py, cc)]
            self.assertEqual(n[0], n[1])
            what = "%s seed %d pass %d" % (mode, seed, i)
            self.same(py.publish(FC, now), cc.publish(FC, now), what)
            self.assertEqual(list(py.sats), list(cc.sats), what)
            for p in py.sats:
                self.same(inner(py, p), cc.probe(p), (what, p))
                seen["silent"] += py.sats[p].silent
            self.assertEqual(logs[0], logs[1], what)
        seen["breaks"] = len(logs[0])
        seen["arcs"] = sum(s.n > 500 for s in py.sats.values())
        return seen

    def test_streams(self):
        for mode in MODES:
            tot = {}
            for seed in range(int(os.environ.get("FADR_SEEDS", "6"))):
                for k, v in self.stream(mode, seed).items():
                    tot[k] = tot.get(k, 0) + v
            print(mode, tot)
            # past the LVL_EMA_REC records at which the average of a level is full
            self.stream(mode, 1000, n_pass=300)
            for k, v in tot.items():
                self.assertGreater(v, 0, "the streams never showed: " + k)

    def test_senders(self):
        rng = random.Random(1)
        f = frame(7, [Sat(3, rng, "pilot")], 1, 0)
        log = []
        cc = fa.NativeFleetAdr(min_inst=1, hps=Fraction(1920000), log=log.append)
        with self.assertRaises(ValueError):
            cc._fold([{"a": f, "b": f}], {3}, 0.0)
        cc._fold([{"a": f}], {3}, 0.0)
        one = cc.probe(3)
        cc._fold([{"a": f}], {3}, 0.0)
        self.assertNotEqual(cc.probe(3), one)
        self.assertEqual(log, [])
        cc._fold([{"b": f}], {3}, 0.0)
        self.assertEqual(cc.probe(3), one, "the new sender starts from nothing")
        self.assertEqual(len(log), 1)

    def test_an_error_does_not_fold_a_window_twice(self):
        f = frame(7, [Sat(3, random.Random(1), "pilot")], 1, 0)
        f._buf = f._buf[: telem._HDR_BYTES]
        for cls in (fa.FleetAdr, fa.NativeFleetAdr):
            fl = cls(min_inst=1, hps=Fraction(1920000))
            cl = Client()
            cl.f = {7: {"a": f}}
            with self.assertRaises(Exception):
                fl.fold_windows(cl, "c", {3}, 0.0)
            self.assertEqual(fl.fold_windows(cl, "c", {3}, 0.0), 0)

    def test_a_malformed_frame_is_refused(self):
        for what in ("short", "fft_len"):
            f = frame(7, [Sat(3, random.Random(1), "pilot")], 1, 0)
            if what == "short":
                f._buf = f._buf[:-4]
            else:
                f.fft_len = 0
            fl = fa.NativeFleetAdr(min_inst=1, hps=Fraction(1920000))
            with self.assertRaises(ValueError):
                fl._fold([{"a": f}], {3}, 0.0)

    def test_the_shadow_counts_a_difference(self):
        log = []
        rng = random.Random(2)
        sats = [Sat(3, rng, "pilot")]
        sats[0].cn0 = 50.0
        sh = fa.ShadowFleetAdr(
            min_inst=1, hps=Fraction(1920000), full_cycle=True, log=log.append
        )
        for i in range(40):
            f = {"a": frame(100 + i, sats, (1 << NREC) - 1, i * NREC)}
            sh._fold([f], {3}, 10.0 + 2 * i)
            sh._log_breaks("c")
            if i == 35:
                sh.other.sats[3].adr += 1e-9
            sh.publish(FC, 10.0 + 2 * i)
        self.assertIn(" 0 differ", log[0])
        for i in range(40, 80):
            f = {"a": frame(100 + i, sats, (1 << NREC) - 1, i * NREC)}
            sh._fold([f], {3}, 10.0 + 2 * i)
            sh._log_breaks("c")
            sh.publish(FC, 10.0 + 2 * i)
        self.assertIn(" 1 differ", log[1])


if __name__ == "__main__":
    unittest.main()
