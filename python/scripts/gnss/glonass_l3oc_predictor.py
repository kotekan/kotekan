"""GLONASS L3OC navigation message decode (the data component of the CDMA open signal, L3OC-d).

Ingests a GnssNavSymbols stage's nav_obs (l3ocd_symbols): one soft value per 5 ms symbol, the
Barker overlay already removed by the tracker code (GLO_L3OC_D_CS). Emits are chained into a
per-PRN symbol history (navobs_align.SymbolHistory). The message is 100 bps through a K=7, rate
1/2 convolutional code, (133, 171) with the 133 symbol first in each bit and no inversion or
interleaving, so each pairing of the history is turned into the shared decoder's convention
(galileo_inav: 171 first, 133 inverted) and Viterbi-decoded. A string is 300 bits (3 s): the
20-bit time mark, type, OMV (the string's start in 3 s steps of the Moscow day), the satellite
number j, flags, a 219-bit information field and a CRC-24Q over bits 1-276. Strings of types 10,
11 and 12 sent back to back give the ephemeris: the PZ-90 state of the centre of mass at tb (a
90 s step of the Moscow day), tau, gamma and beta, built as a gnss_ephemeris record (sys "R")
as glonass_nav_predictor builds L2OF's, so sat_pos_clk propagates it and brdc_xcheck compares
it with BRDC's (whose FDMA state is the L1 antenna's, a metre or two off).

Layout per the GLONASS ICD for the L3 CDMA open signal, edition 1.0 (2016): coding in 2.3, the
string in 4.1-4.4 (figure 4.1, table 4.1), types 10-12 in figures 5.1-5.3 and table 5.2.
Signed fields are sign-magnitude, most significant bit first (4.1.3).
"""

import math
import time

import numpy as np

import gnss_ephemeris as ge
from galileo_inav import crc24q, viterbi_decode
from glonass_nav_predictor import brdc_xcheck, sv_position_glo  # noqa: F401  (decoded_eph)
from navobs_align import HistoryState, SymbolHistory

PREAMBLE = np.array([int(c) for c in "00000100100101001110"], dtype=np.int8)
STRING_BITS = 300
STRING_S = 3.0
HIST_SYMS = 2400  # 12 s: four strings, so a string is decoded with margin on both sides
DECODE_EVERY = 200  # new symbols between decodes (1 s; a decode of the history takes ~25 ms)
STRING_TTL_S = 600.0
UTC_MSK_S = 3 * 3600.0  # GLONASS time is Moscow time, UTC + 3 h


def _u(w, bit, width):
    """Unsigned field starting at ICD bit `bit` (1-based)."""
    v = 0
    for b in w[bit - 1 : bit - 1 + width]:
        v = (v << 1) | int(b)
    return v


def _sm(w, bit, width):
    """Sign-magnitude field starting at ICD bit `bit`: the first bit is the sign."""
    v = _u(w, bit, width)
    m = v & ((1 << (width - 1)) - 1)
    return -m if v >> (width - 1) else m


def header(w):
    return {
        "type": _u(w, 21, 6),
        "omv": _u(w, 27, 15),
        "j": _u(w, 42, 6),
        "unhealthy": int(w[47]),
        "invalid": int(w[48]),
    }


def crc_ok(w):
    return crc24q(w[:276]) == _u(w, 277, 24)


def decode_strings(soft):
    """[(symbol index of the string's first symbol, bits)] for the CRC-valid 300-bit strings in
    a soft-symbol array, trying both pairings and both polarities."""
    out = []
    for ph in (0, 1):
        n = (len(soft) - ph) // 2
        if n < STRING_BITS:
            continue
        pr = soft[ph : ph + 2 * n].reshape(n, 2)
        y = np.empty(2 * n)
        y[0::2] = pr[:, 1]  # the 171 symbol
        y[1::2] = -pr[:, 0]  # the 133 symbol, in the shared decoder's inverted convention
        bits = viterbi_decode(y, known_start=False)
        for inv in (0, 1):
            b = bits ^ inv
            hit = np.flatnonzero(
                np.all(
                    np.lib.stride_tricks.sliding_window_view(b, len(PREAMBLE)) == PREAMBLE,
                    axis=1,
                )
            )
            for i in hit:
                w = b[i : i + STRING_BITS]
                if len(w) == STRING_BITS and crc_ok(w):
                    out.append((ph + 2 * int(i), w))
    return out


def _place(sec_msk, t_rx):
    """The UTC (unix) of a time of the Moscow day, in the day that puts it nearest t_rx."""
    day0 = math.floor((t_rx + UTC_MSK_S) / 86400.0) * 86400.0
    return min(
        (day0 + d * 86400.0 + sec_msk - UTC_MSK_S for d in (-1, 0, 1)),
        key=lambda t: abs(t - t_rx),
    )


def ephemeris_from(s10, s11, s12, prn, t_rx):
    """gnss_ephemeris R record from types 10, 11 and 12 sent back to back."""
    km = 1e3
    tb = _u(s10, 83, 10)
    toe = ge.gpst_of_utc(_place(tb * 90.0, t_rx))
    pos = tuple(_sm(s11, b, 40) * 2.0**-20 * km for b in (58, 98, 138))
    vel = (
        _sm(s11, 178, 35) * 2.0**-30 * km,
        _sm(s11, 213, 35) * 2.0**-30 * km,
        _sm(s12, 58, 35) * 2.0**-30 * km,
    )
    acc = tuple(_sm(s12, b, 15) * 2.0**-39 * km for b in (93, 108, 123))
    if math.sqrt(sum(p * p for p in pos)) < 1.0e7:
        return None
    return dict(
        sys="R",
        prn=prn,
        af0=-_sm(s10, 123, 32) * 2.0**-38,  # -tau, the RINEX convention
        af1=_sm(s10, 155, 19) * 2.0**-48,  # +gamma
        af2=_sm(s10, 174, 15) * 2.0**-57,  # +beta
        frame_time=_u(s10, 27, 15) * STRING_S,
        pos=pos,
        vel=vel,
        acc=acc,
        health=float(max(header(s)["unhealthy"] | header(s)["invalid"] for s in (s10, s11, s12))),
        k=None,
        age=_u(s10, 93, 8) * 0.25,  # E, 6 h steps, as days
        toc_gpst=toe,
        toe_gpst=toe,
        tb=tb,
        slot=_u(s10, 42, 6),
        dtau=0.0,
        dtau_l3=_sm(s12, 177, 18) * 2.0**-38,  # L3OC-p less L3OC-d onboard time
        tau_gps=_sm(s12, 195, 30) * 2.0**-38,
        mod=_u(s10, 74, 3),
        sat_type=_u(s10, 74, 3),
        pc_offset=tuple(_sm(s12, b, 13) * 2.0**-10 for b in (138, 151, 164)),  # m, body frame
    )


def sv_clock_l3oc(eph, t):
    """A decoded record's clock at t, GPST seconds of week: -tau + gamma dt + beta dt^2."""
    tk = (t - eph["toe_gpst"] % 604800.0 + 302400.0) % 604800.0 - 302400.0
    return eph["af0"] + eph["af1"] * tk + eph.get("af2", 0.0) * tk * tk


class _PrnState(HistoryState):
    def __init__(self):
        super().__init__()
        self.sym_s = 0.005
        self.strings = {}  # OMV -> (type, bits, t_decoded, string start on the host clock)
        self.n_str = 0  # distinct CRC-valid strings
        self.n_unhealthy = 0
        self.last_len = 0  # history length at the last decode
        self.eph = None


class GloL3ocPredictor(SymbolHistory):
    hist_max = HIST_SYMS

    def new_state(self):
        return _PrnState()

    def ingest(self, prn, obs):
        try:
            sym_s = int(obs["br"]) * float(obs["rec_dt"])
        except (KeyError, TypeError, ValueError):
            sym_s = 0.0
        super().ingest(prn, obs)
        st = self._p.get(prn)
        if st is not None and sym_s > 0:
            st.sym_s = sym_s

    def _decode(self, prn, st):
        end = st.s0 + len(st.hist)
        if end - st.last_len < DECODE_EVERY and st.last_len > 0:
            return
        st.last_len = end
        now = time.time()
        for i, w in decode_strings(st.hist):
            h = header(w)
            if h["omv"] not in st.strings:
                st.n_str += 1
                st.n_unhealthy += h["unhealthy"] | h["invalid"]
            t_start = st.grid0 + (st.s0 + i) * st.sym_s
            st.strings[h["omv"]] = (h["type"], w, now, t_start)
            if h["type"] == 12:
                self._assemble(prn, st, h["omv"], t_start)
        for k in [k for k, v in st.strings.items() if now - v[2] > STRING_TTL_S]:
            del st.strings[k]

    def _assemble(self, prn, st, omv12, t_rx):
        s10, s11 = st.strings.get(omv12 - 2), st.strings.get(omv12 - 1)
        if s10 is None or s11 is None or s10[0] != 10 or s11[0] != 11:
            return
        e = ephemeris_from(s10[1], s11[1], st.strings[omv12][1], prn, t_rx)
        if e is not None and e["slot"] == prn:
            st.eph = e

    def ephemeris(self, prn):
        st = self._p.get(prn)
        return st.eph if st is not None else None

    def health(self, prn):
        st = self._p.get(prn)
        if st is None:
            return None
        types = sorted({v[0] for v in st.strings.values()})
        return {
            "decoded": st.n_str,
            "flagged": st.n_unhealthy,
            "types": ",".join(str(t) for t in types),
            "eph": st.eph is not None,
        }


def _string(typ, omv, j, info, flags=0):
    """A CRC-valid 300-bit string (for the self-test): header, the 219-bit info field, CRC."""
    w = list(PREAMBLE)
    for v, n in ((typ, 6), (omv, 15), (j, 6), (flags, 10)):
        w += [(v >> (n - 1 - k)) & 1 for k in range(n)]
    w += list(info)
    c = crc24q(w)
    w += [(c >> (23 - k)) & 1 for k in range(24)]
    return np.array(w, dtype=np.int8)


def _selftest():
    """Encode strings with the ICD's (133 first) convention, decode them back."""
    from galileo_inav import _NXT, POLY

    rng = np.random.default_rng(1)
    bits = np.concatenate(
        [_string(t, 5000 + k, 16, rng.integers(0, 2, 219)) for k, t in enumerate((10, 11, 12, 20, 25))]
    )
    s, sym = 0, []
    for b in bits:
        reg = (int(b) << 6) | s
        g171 = bin(reg & POLY[0]).count("1") & 1
        g133 = bin(reg & POLY[1]).count("1") & 1
        sym += [1.0 - 2 * g133, 1.0 - 2 * g171]
        s = int(_NXT[s, int(b)])
    soft = np.array([0.3] * 7 + sym) + rng.normal(0, 0.4, 7 + len(sym))
    got = decode_strings(soft)
    types = sorted({header(w)["type"] for _, w in got})
    assert types == [10, 11, 12, 20, 25], types
    assert all(i % 2 == 7 % 2 for i, _ in got)
    print("glonass_l3oc_predictor selftest: OK (%d strings)" % len(got))


if __name__ == "__main__":
    _selftest()
