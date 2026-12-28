#!/usr/bin/env python3
"""GuoWang 1202.025 MHz low-rate message: subframes from symbols, and the sender's ephemeris.

The low-rate channel is the sign of each 2 ms frame's ranging half, one 4 ms symbol per frame
pair (250 symbols/s). A 3 s subframe on the BDT 3 s grid is 750 symbols: the 24 uncoded symbols
0xE24DE8 (B-CNAV2's preamble), then 363 bits through the rate-1/2 K = 7 code (G1 = 171, G2 = 133
octal, G1 first, +1 for logic 0; the encoder starts each subframe at zero and is not flushed):
[3-bit page 1..4][20-bit BDT SOW of the subframe's start][316-bit payload][CRC-24Q over the 339
before it]. Pages 1-4 cycle every 12 s. The conventions are docs/chord/guowang/PAYLOAD.md's (on
kv/docs-tree) and lib/stages/gnss/guowang1202Nav's.

Each satellite's pages carry its own ephemeris and clock, re-issued at every BDT 5-minute
boundary (PAYLOAD.md, 2026-11-10 and 11-11): a BeiDou-style 16-parameter set plus third-order
harmonic terms, good to ~1 cm from toe - 100 s to toe + 600 s, and a clock bias (2^-36 s) and
drift. Ephemeris assembles one issue from the four pages and evaluates it.

    decode_subframes(symbols) -> [Subframe]          symbols: +-1 (or soft), 4 ms apart
    Ephemeris.add(subframe); .complete(toe); .words(toe); .position(words, sow)

Self-test: python3 guowang1202_nav.py (encode, corrupt, decode, and evaluate an ephemeris).
"""

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

PREAMBLE = 0xE24DE8
PRE_SYMS = 24
SUB_BITS = 363  # page 3 + SOW 20 + payload 316 + CRC 24
CODED_SYMS = 2 * SUB_BITS
SUBFRAME_SYMS = PRE_SYMS + CODED_SYMS  # 750, 3 s
PAYLOAD_BITS = 316
PAGES = (1, 2, 3, 4)  # a subframe's page, (sow // 3) % 4 + 1 on most senders
CRC24Q_POLY = 0x1864CFB
G1, G2 = 0o171, 0o133

MU = 3.986004418e14
OMEGA_E = 7.292115e-5  # BeiDou's, used for every system (PAYLOAD.md)
RE = 6378137.0
SHELL = {
    50: (1150e3, 50.0),
    86: (1175e3, 86.5),
}  # nominal height, reference inclination


def crc24q(bits):
    """CRC-24Q of a bit sequence, first bit first, zero initial value (gw1202_crc24q)."""
    c = 0
    for b in bits:
        c ^= (int(b) & 1) << 23
        c = ((c << 1) ^ CRC24Q_POLY) & 0xFFFFFF if c & 0x800000 else (c << 1) & 0xFFFFFF
    return c


def _parity(x):
    return bin(x).count("1") & 1


# Trellis: state = the six previous bits as gw1202_nav_encode keeps them; input b enters at bit 6.
_NEXT = np.zeros((64, 2), dtype=np.int64)
_OUT = np.zeros((64, 2, 2), dtype=np.float64)
for _s in range(64):
    for _b in (0, 1):
        _reg = (_b << 6) | _s
        _NEXT[_s, _b] = _reg >> 1
        _OUT[_s, _b, 0] = 1 - 2 * _parity(_reg & G1)
        _OUT[_s, _b, 1] = 1 - 2 * _parity(_reg & G2)


def conv_encode(bits):
    """Symbols (+-1) of `bits` from the zero state, as gw1202_nav_encode makes them."""
    s, out = 0, []
    for b in bits:
        out += [int(_OUT[s, b, 0]), int(_OUT[s, b, 1])]
        s = int(_NEXT[s, b])
    return np.array(out, dtype=np.int8)


# Each next state ns = (b << 5) | (s >> 1) has two predecessors, s = (ns & 31) << 1 and that
# plus one, both entered with b = ns >> 5.
_NS = np.arange(64)
_B = _NS >> 5
_P0 = (_NS & 31) << 1
_P1 = _P0 | 1


def viterbi(symbols):
    """Bits from symbols (+-1 or soft, +1 = logic 0), the encoder starting at zero, end free."""
    r = np.asarray(symbols, dtype=float).reshape(-1, 2)
    n = len(r)
    pm = np.full(64, -1e18)
    pm[0] = 0.0
    prev = np.zeros((n, 64), dtype=np.int64)
    for i in range(n):
        m0 = pm[_P0] + _OUT[_P0, _B, 0] * r[i, 0] + _OUT[_P0, _B, 1] * r[i, 1]
        m1 = pm[_P1] + _OUT[_P1, _B, 0] * r[i, 0] + _OUT[_P1, _B, 1] * r[i, 1]
        take1 = m1 > m0
        pm = np.where(take1, m1, m0)
        prev[i] = np.where(take1, _P1, _P0)
    s = int(np.argmax(pm))
    out = np.zeros(n, dtype=np.int8)
    for i in range(n - 1, -1, -1):
        out[i] = _B[s]
        s = int(prev[i, s])
    return out


def _preamble_symbols():
    return np.array(
        [1 - 2 * ((PREAMBLE >> (23 - k)) & 1) for k in range(PRE_SYMS)], dtype=float
    )


@dataclass
class Subframe:
    index: int  # the preamble's first symbol in the input
    sign: int  # the input's sign: +1 if it carried the symbols as sent
    page: int
    sow: int
    payload: np.ndarray


def decode_subframes(symbols, max_preamble_errors=3):
    """Every CRC-valid subframe in `symbols` (+-1 or soft, 4 ms apart, in time order)."""
    x = np.sign(np.asarray(symbols, dtype=float))
    pre = _preamble_symbols()
    out = []
    last = -SUBFRAME_SYMS
    for i in range(0, len(x) - SUBFRAME_SYMS + 1):
        if i - last < SUBFRAME_SYMS:
            continue
        c = float(np.dot(pre, x[i : i + PRE_SYMS]))
        if abs(c) < PRE_SYMS - 2 * max_preamble_errors:
            continue
        sign = 1 if c > 0 else -1
        coded = sign * np.asarray(
            symbols[i + PRE_SYMS : i + SUBFRAME_SYMS], dtype=float
        )
        bits = viterbi(coded)
        if crc24q(bits[:339]) != int("".join(str(int(b)) for b in bits[339:363]), 2):
            continue
        # All-zero bits pass the CRC whatever the input: a preamble followed by zeroed
        # symbols (a stalled or zero-filled row) decoded as page 0, sow 0 (PRN 894, 12-09..11),
        # and a page outside 1-4 crash-looped gw_nav_table (12-16 00:09-09:42Z).
        if not np.any(bits[:363]):
            continue
        page = int("".join(str(int(b)) for b in bits[0:3]), 2)
        sow = int("".join(str(int(b)) for b in bits[3:23]), 2)
        if page not in PAGES or sow >= 604800:
            continue
        out.append(Subframe(i, sign, page, sow, bits[23:339].copy()))
        last = i
    return out


def _u(p, first, width):
    return int("".join(str(int(b)) for b in p[first : first + width]), 2)


def _s(p, first, width):
    v = _u(p, first, width)
    return v - (1 << width) if v >> (width - 1) else v


# The words of one issue: (page, first payload bit, width, signed, scale), PAYLOAD.md 11-10 and
# 11-11. Angles are in semicircles or circles as the scale says; lengths in metres.
SC, CIRC = math.pi, 2.0 * math.pi
WORDS = {
    "week": (1, 12, 13, False, 1.0),
    "toc_count": (1, 25, 16, False, 1.0),  # SOW / 12 - 1
    "af0": (1, 42, 27, True, 2.0**-36),  # clock bias, s
    "af1": (1, 69, 22, True, 2.0**-50),  # clock drift, s/s
    "issue_tag": (1, 100, 18, False, 1.0),  # boundary SOW / 3 + 1
    "Cus": (1, 140, 25, True, 2.0**-34 * SC),
    "Cuc": (1, 165, 25, True, 2.0**-34 * SC),
    "Cis3": (1, 190, 21, True, 2.0**-34 * SC),
    "Cic3": (1, 211, 21, True, 2.0**-34 * SC),
    "dA": (2, 83, 27, True, 2.0**-10),
    "di": (2, 110, 31, True, 2.0**-35 * SC),
    "Omega_dot": (2, 163, 26, True, 2.0**-45 * SC),
    "Cis": (2, 189, 21, True, 2.0**-34 * SC),
    "dn": (3, 80, 27, True, 2.0**-45 * SC),
    "M0": (3, 130, 36, False, 2.0**-36 * CIRC),
    "Omega0": (3, 166, 36, False, 2.0**-36 * CIRC),
    "e": (3, 202, 30, False, 2.0**-35),
    "omega": (4, 92, 36, False, 2.0**-36 * CIRC),
    "Crs": (4, 128, 26, True, 2.0**-11),
    "Crc": (4, 154, 26, True, 2.0**-11),
    "Crs3": (4, 180, 26, True, 2.0**-11),
    "Crc3": (4, 206, 26, True, 2.0**-11),
}


CLOCK_WORDS = ("week", "toc_count", "af0", "af1", "issue_tag")
# The orbit words' payload bits on each page: (first, width).
ORBIT_BITS = {
    pg: [(w[1], w[2]) for k, w in WORDS.items() if w[0] == pg and k not in CLOCK_WORDS]
    for pg in (1, 2, 3, 4)
}
# Page versions that put an issue this close to its previous issue's arc belong together, m.
AGREE_M = 20.0
# An issue whose page versions all put it farther than this from its previous issue's arc
# (a manoeuvre) takes the newest ones, m.
NEAREST_MAX_M = 1000.0
# How far a sender's message clock (toc_count) may run ahead of its page times, s.
LEAD_MAX_S = 300
# Subframes farther apart than this share no issue, and maybe no sender, s.
PASS_GAP_S = 300
# A clock's reference time (toc) is at most minutes ahead of its use, s; a page 1 sent again unchanged
# puts it up to days behind.
TOC_AHEAD_S = 3600
# A clock whose toc is farther than this behind its issue's toe is an old one sent again, s.
TOC_OLD_S = 600
# The af0 of a page 1 that carries no clock, s (DIGUI-16, 2026-12-24..26, on the first issue of a
# pass; every other sender's is under 60 us).
NO_CLOCK_AF0_S = 976e-6


def _wrap(dt):
    """A difference of two seconds of week, across the end of the week."""
    return (dt + 302400) % 604800 - 302400


def orbit_key(page, payload):
    """The orbit words' bits of a page, as a string: a page's version within an issue."""
    return "".join(str(int(b)) for f, n in ORBIT_BITS[page] for b in payload[f : f + n])


def toc_age(w, sow):
    """Seconds from the clock's reference time to BDT second of week `sow`, across the end of the
    week."""
    toc = (w["toc_count"] + 1) * 12.0
    return (sow - toc + TOC_AHEAD_S) % 604800 - TOC_AHEAD_S


def has_clock(w):
    """False for an issue whose af0 is the NO_CLOCK_AF0_S fill."""
    return abs(w["af0"] - NO_CLOCK_AF0_S) > 1e-9


def old_clock(w):
    """True for an issue whose clock is an old one sent again."""
    return toc_age(w, w["toe"]) > TOC_OLD_S


@dataclass
class Ephemeris:
    """One sender's ephemeris and clock from the four pages of one issue. `shell` is 50 or 86
    (the inclination shell; the satellite's TLE says which). Pages are keyed by the issue, the
    BDT 5-minute boundary their subframe follows (a page is rewritten 12 s after it).

    A page's orbit words can change within an issue, and pages of two versions together give an
    orbit up to kilometres off. Versions are combined only where all four were on the air at one
    time (the spans from first to last sighting overlap) or where they continue the previous
    issue's arc to AGREE_M. An issue with no such combination is not complete yet. A page that
    still carries the previous issue's orbit words is left out.

    Senders change issue on their message clock, page 1's toc_count. DIGUI-69's runs 120 s ahead
    of its page times (every other sender's is level with them, or behind on a page sent again),
    so its pages are keyed by their time plus that lead. Until a pass's first page 1 gives the
    lead, its other pages are held."""

    shell: int
    pages: dict = field(default_factory=dict)  # issue toe -> {page: newest payload}
    versions: dict = field(
        default_factory=dict
    )  # toe -> {page: {orbit_key: [first sow, last sow, payload]}}
    picked: dict = field(default_factory=dict)  # toe -> {page: orbit_key} or None
    lead: int = None  # s, None before the pass's first page 1
    last_sow: int = None
    held: list = field(default_factory=list)  # subframes waiting for the lead

    @staticmethod
    def issue_of(sow):
        return ((sow - 12) // 300) * 300

    def add(self, sf):
        if sf.page not in ORBIT_BITS:
            return
        if self.last_sow is None or abs(_wrap(sf.sow - self.last_sow)) > PASS_GAP_S:
            self.lead, self.held = None, []
        self.last_sow = sf.sow
        if sf.page == 1:
            lead = _wrap((_u(sf.payload, *WORDS["toc_count"][1:3]) + 1) * 12 - sf.sow)
            self.lead = lead if 0 < lead <= LEAD_MAX_S else 0
        self.held = self.held[-PASS_GAP_S // 3 :] + [sf]
        if self.lead is not None:
            for h in self.held:
                self._add(h)
            self.held = []

    def _add(self, sf):
        toe = self.issue_of((sf.sow + self.lead) % 604800)
        k = orbit_key(sf.page, sf.payload)
        if k in self.versions.get(toe - 300, {}).get(sf.page, {}):
            return
        c = (
            self.versions.setdefault(toe, {})
            .setdefault(sf.page, {})
            .setdefault(k, [sf.sow, sf.sow, sf.payload])
        )
        c[0] = min(c[0], sf.sow)
        if sf.sow >= c[1]:
            c[1:] = [sf.sow, sf.payload]
        self.pages.setdefault(toe, {})[sf.page] = sf.payload
        # This issue's choice can change, and so every later one's.
        for t in [t for t in self.picked if t >= toe]:
            del self.picked[t]
        # Issues a caller dropped from pages leave the other maps too.
        if len(self.versions) > len(self.pages):
            for d in (self.versions, self.picked):
                for t in [t for t in d if t not in self.pages]:
                    del d[t]

    def complete(self, toe):
        """True if issue `toe` has four pages that belong together."""
        return self._pick(toe) is not None

    def _pick(self, toe):
        """Issue `toe`'s page versions that belong together, {page: orbit_key}, or None (of the
        four newest versions of each page)."""
        # Each choice needs the previous issue's: from the oldest one not yet made.
        t = toe = int(toe)  # issue_of a float sow is a float
        while t not in self.picked and t in self.versions:
            t -= 300
        for t in range(t + 300, toe + 1, 300):
            self.picked[t] = self._choose(t)
        return self.picked.get(toe)

    def _choose(self, toe):
        v = self.versions.get(toe, {})
        if len(v) < 4:
            return None
        combos = [
            dict(zip((1, 2, 3, 4), ks))
            for ks in itertools.product(
                *(sorted(v[pg], key=lambda k: -v[pg][k][1])[:4] for pg in (1, 2, 3, 4))
            )
        ]
        together = [
            p
            for p in combos
            if max(v[pg][k][0] for pg, k in p.items())
            <= min(v[pg][k][1] for pg, k in p.items())
        ]
        if self.complete(toe - 300):
            t = toe + 150
            prev = self.words(toe - 300)
            ref = {sh: Ephemeris(shell=sh).position(prev, t) for sh in SHELL}

            def miss(p):
                w = self._words({pg: v[pg][k][2] for pg, k in p.items()}, toe)
                return min(
                    np.linalg.norm(Ephemeris(shell=sh).position(w, t) - ref[sh])
                    for sh in SHELL
                )

            for opts, limit in ((combos, AGREE_M), (together, NEAREST_MAX_M)):
                m, i = min(
                    ((miss(p), i) for i, p in enumerate(opts)), default=(limit, 0)
                )
                if m < limit:
                    return opts[i]
        return max(
            together,
            key=lambda p: min(v[pg][k][1] for pg, k in p.items()),
            default=None,
        )

    def words(self, toe):
        """The words of issue `toe`, which must be complete."""
        v = self.versions[toe]
        return self._words({pg: v[pg][k][2] for pg, k in self._pick(toe).items()}, toe)

    @staticmethod
    def _words(p, toe):
        w = {
            k: (_s if sg else _u)(p[pg], first, width) * scale
            for k, (pg, first, width, sg, scale) in WORDS.items()
        }
        w["toe"] = toe
        return w

    def latest(self):
        """(toe, words) of the newest complete issue, or None."""
        for toe in sorted(self.pages, reverse=True):
            if self.complete(toe):
                return toe, self.words(toe)
        return None

    def position(self, w, sow):
        """ECEF position (m) at BDT second of week `sow` from words `w` (PAYLOAD.md's user
        algorithm; the receiver adds nothing)."""
        h, i_ref = SHELL[self.shell]
        t = sow - w["toe"]
        A = RE + h + w["dA"]
        n = math.sqrt(MU / A**3) + w["dn"]
        M = w["M0"] + n * t
        e = w["e"]
        E = M
        for _ in range(20):
            E = M + e * math.sin(E)
        nu = math.atan2(math.sqrt(1 - e * e) * math.sin(E), math.cos(E) - e)
        phi = nu + w["omega"]
        s2, c2, s3, c3 = (
            math.sin(2 * phi),
            math.cos(2 * phi),
            math.sin(3 * phi),
            math.cos(3 * phi),
        )
        u = phi + w["Cus"] * s2 + w["Cuc"] * c2
        r = (
            A * (1 - e * math.cos(E))
            + w["Crs"] * s2
            + w["Crc"] * c2
            + w["Crs3"] * s3
            + w["Crc3"] * c3
        )
        inc = (
            math.radians(i_ref)
            + w["di"]
            + w["Cis"] * s2
            + w["Cis3"] * s3
            + w["Cic3"] * c3
        )
        # Omega0 is the node less GMST at the start of the BDT week, so its Earth-fixed
        # longitude is Omega0 + Omega_dot t - omega_e (toe + t).
        Om = w["Omega0"] + w["Omega_dot"] * t - OMEGA_E * sow
        x, y = r * math.cos(u), r * math.sin(u)
        return np.array(
            [
                x * math.cos(Om) - y * math.cos(inc) * math.sin(Om),
                x * math.sin(Om) + y * math.cos(inc) * math.cos(Om),
                y * math.sin(inc),
            ]
        )

    def clock(self, w, sow):
        """The sender's clock bias (s) at `sow`, from its reference time (toc_count)."""
        return w["af0"] + w["af1"] * toc_age(w, sow)


def _selftest():
    rng = np.random.default_rng(1)
    pre = _preamble_symbols()
    stream, sent = [], []
    for k in range(6):
        sow = 300000 + 3 * k
        page = (sow // 3) % 4 + 1
        payload = rng.integers(0, 2, PAYLOAD_BITS)
        head = [int(b) for b in format(page, "03b") + format(sow, "020b")] + list(
            payload
        )
        crc = crc24q(head)
        bits = head + [int(b) for b in format(crc, "024b")]
        stream += list(pre) + list(conv_encode(bits))
        sent.append((page, sow, payload))
    x = -np.array(stream, dtype=float)  # the stream arrives inverted
    x += rng.normal(0, 0.5, len(x))  # 6 dB per symbol
    x = np.concatenate([rng.normal(0, 1, 137), x])
    got = decode_subframes(x)
    assert len(got) == 6, len(got)
    # A preamble followed by zeroed symbols, and a CRC-valid page 0 or 5: nothing.
    assert decode_subframes(np.concatenate([pre, np.zeros(SUBFRAME_SYMS)])) == []
    for page, n in ((1, 1), (0, 0), (5, 0)):
        head = [int(b) for b in format(page, "03b") + format(300000, "020b")] + [
            1
        ] * PAYLOAD_BITS
        bits = head + [int(b) for b in format(crc24q(head), "024b")]
        assert (
            len(decode_subframes(np.concatenate([pre, conv_encode(bits)]))) == n
        ), page
    eph = Ephemeris(shell=50)
    eph.add(Subframe(0, 1, 0, 300000, np.zeros(PAYLOAD_BITS, dtype=int)))
    assert not eph.pages
    for sf, (page, sow, payload) in zip(got, sent):
        assert (sf.page, sf.sow, sf.sign) == (page, sow, -1)
        assert np.array_equal(sf.payload, payload)
    # An issue built from words: the position at toe sits on the shell.
    eph = Ephemeris(shell=50)
    w = {k: 0.0 for k in WORDS}
    w.update(toe=300000.0, e=1e-4)
    r = np.linalg.norm(eph.position(w, 300000.0))
    assert abs(r - (RE + 1150e3) * (1 - 1e-4)) < 1.0, r

    def put(p, name, value):
        pg, first, width, sg, scale = WORDS[name]
        v = int(round(value / scale)) % (1 << width)
        p[first : first + width] = [int(b) for b in format(v, "0%db" % width)]

    n = math.sqrt(MU / (RE + SHELL[50][0]) ** 3)

    def issue(toe, off_rad=0.0, tag=0):
        """The four pages of an issue `off_rad` along track from the arc through M0 = 1 at
        300000; tag moves words of the other pages by less than 1 mm."""
        pp = {pg: np.zeros(PAYLOAD_BITS, dtype=int) for pg in PAGES}
        put(pp[3], "M0", 1.0 + n * (toe - 300000) + off_rad)
        put(pp[3], "e", 1e-4)
        k = toe // 300 % 100 + tag
        for pg, name in ((1, "Cis3"), (2, "dn"), (4, "Crs3")):
            put(pp[pg], name, k * WORDS[name][4])
        return pp

    def send(eph, pp, sows):
        for sow in sows:
            pg = sow // 3 % 4 + 1
            eph.add(Subframe(0, 1, pg, sow, pp[pg]))

    def miss(eph, toe, off_rad=0.0):
        w = Ephemeris._words(issue(toe, off_rad), toe)
        t = toe + 150
        return np.linalg.norm(eph.position(eph.words(toe), t) - eph.position(w, t))

    JUMP = 1e-4  # ~750 m along track
    # Rewritten part-way through a first issue: not complete until all four pages are the new
    # ones, or while the page seen before the change may be old.
    eph = Ephemeris(shell=50)
    send(eph, issue(300000), range(300012, 300048, 3))
    assert eph.complete(300000) and miss(eph, 300000) < 1.0
    send(eph, issue(300000, JUMP, 1), range(300048, 300060, 3))
    assert miss(eph, 300000) < 1.0  # the last four sightings do not overlap yet
    send(eph, issue(300000, JUMP, 1), range(300060, 300072, 3))
    assert miss(eph, 300000, JUMP) < 1.0
    # Only pages 1 and 3 before the change and 2 and 4 after it.
    eph = Ephemeris(shell=50)
    send(eph, issue(300000), range(300012, 300048, 6))
    send(eph, issue(300000, JUMP, 1), range(300051, 300087, 6))
    assert len(eph.pages[300000]) == 4 and not eph.complete(300000)
    assert eph.latest() is None
    # A page that still carries the previous issue's words is not the new issue's.
    eph = Ephemeris(shell=50)
    send(eph, issue(300000), range(300012, 300048, 3))
    send(eph, issue(300000), range(300312, 300324, 3))
    assert 300300 not in eph.pages
    # One sighting of each page that continues the previous arc is enough.
    send(eph, issue(300300), range(300324, 300336, 3))
    assert eph.latest()[0] == 300300 and miss(eph, 300300) < 1.0
    # A caller drops an issue.
    del eph.pages[300000]
    send(eph, issue(300600), range(300612, 300615, 3))
    assert 300000 not in eph.versions and 300000 not in eph.picked
    print(
        "guowang1202_nav self-test OK: 6/6 subframes through noise and an inverted stream"
    )


if __name__ == "__main__":
    _selftest()
