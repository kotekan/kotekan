#!/usr/bin/env python3
"""GLONASS P ranging-code check (L1/L2 FDMA, 5,110,000 chips at 5.11 Mcps, 1 s).

The P code is not in the ICD (Lennen, ION GPS-89: a 25-stage maximal LFSR, x^25 + x^3 + 1, reset to
all ones every second). Read as the recurrence s[n+25] = s[n+22] ^ s[n] from s[0..24] = 1, with the
chip sent on the GLONASS second being s[15], it correlated with L2 P on five GLONASS-M satellites
(bladeRF, 2026-12-03); the FINGERPRINT below is that sequence, taken from an independent generator.

Checks, in order: the C++ LFSR literals are parsed back out and asserted; the feedback polynomial is
proven primitive over GF(2), so the code is a segment of one m-sequence; the code is regenerated
independently in python and compared with the fingerprint; and if a compiler is available the C++
output is compared to python's chip for chip.

    python3 glonass_p_code_check.py     # exits non-zero on any mismatch
"""
import os
import re
import subprocess
import sys
import tempfile
import zlib

import kotekan_src

CPP_DIR = kotekan_src.gnss_cpp()
CPP = os.path.join(CPP_DIR, "glonassPCode.cpp")

N = 5110000
REF = {"seed": 0x1FFFFFF, "out_bit": 15, "tap_a": 0, "tap_b": 22, "fb_bit": 24}
FINGERPRINT = (
    0x685DB4E1,
    2555423,
)  # (crc32 of the "01" string with +1 -> "1", count of +1)
PERIOD_FACTORS = (31, 601, 1801)  # 2^25 - 1 = 31 * 601 * 1801


def p_code():
    """s[n+25] = s[n+22] ^ s[n] from s[0..24] = 1, chips s[15..15+N), logic 0 -> +1."""
    s = bytearray(N + 40)
    s[:25] = b"\x01" * 25
    for n in range(N + 15):
        s[n + 25] = s[n + 22] ^ s[n]
    return [1 if b == 0 else -1 for b in s[15 : 15 + N]]


def polymulmod(a, b, p, deg):
    """a * b mod p over GF(2); polynomials as ints, bit k = coefficient of x^k."""
    r = 0
    while b:
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
        if (a >> deg) & 1:
            a ^= p
    return r


def x_pow(e, p, deg):
    r, b = 1, 2
    while e:
        if e & 1:
            r = polymulmod(r, b, p, deg)
        b = polymulmod(b, b, p, deg)
        e >>= 1
    return r


def primitive(p, deg):
    """x has order exactly 2^deg - 1 modulo p."""
    m = (1 << deg) - 1
    return x_pow(m, p, deg) == 1 and all(
        x_pow(m // q, p, deg) != 1 for q in PERIOD_FACTORS
    )


def parse_cpp():
    """Pull the LFSR literals out of the C++ so a typo there fails here, not on the sky."""
    src = open(CPP).read()
    got = {}
    m = re.search(r"uint32_t\s+r\s*=\s*0x([0-9A-Fa-f]+)u", src)
    if m:
        got["seed"] = int(m.group(1), 16)
    m = re.search(r"\(\(r\s*>>\s*(\d+)\)\s*&\s*1u\)\s*\?\s*-1\s*:\s*\+1", src)
    if m:
        got["out_bit"] = int(m.group(1))
    norm = src.replace("(r & 1u)", "((r >> 0) & 1u)")
    m = re.search(
        r"fb\s*=\s*\(\(\(r\s*>>\s*(\d+)\)\s*&\s*1u\)\s*\^\s*\(\(r\s*>>\s*(\d+)\)\s*&\s*1u\)\)",
        norm,
    )
    if m:
        got["tap_a"], got["tap_b"] = int(m.group(1)), int(m.group(2))
    m = re.search(r"r\s*=\s*\(fb\s*<<\s*(\d+)\)", src)
    if m:
        got["fb_bit"] = int(m.group(1))
    return got


def cpp_code():
    """Compile the module with a throwaway main() and read the code back. Returns the chips, None
    if no compiler is available, or a string saying why the compile or the dump failed.
    """
    cxx = next(
        (
            c
            for c in ("g++-12", "g++", "clang++")
            if subprocess.call(
                ["which", c], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
            == 0
        ),
        None,
    )
    if cxx is None:
        return None
    main = r"""
#include "glonassPCode.hpp"
#include <cstdio>
int main() {
    for (int8_t v : glonass::p_code()) std::putchar(v > 0 ? '1' : '0');
    std::putchar('\n');
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src, exe = os.path.join(td, "d.cpp"), os.path.join(td, "d")
        open(src, "w").write(main)
        r = subprocess.run(
            [cxx, "-std=c++17", "-O1", "-I", CPP_DIR, src, CPP, "-o", exe],
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            return "compile failed\n%s" % r.stderr[:800]
        r = subprocess.run([exe], capture_output=True, text=True)
        if r.returncode != 0:
            return "dump exited %d\n%s" % (r.returncode, r.stderr[:800])
    return [1 if b == "1" else -1 for b in r.stdout.strip()]


def main():
    ok = True

    got = parse_cpp()
    for k, want in REF.items():
        if k not in got:
            print("constants: could not parse %s out of the C++" % k)
            ok = False
        elif got[k] != want:
            print("constants: %s = %s in C++, reference says %s" % (k, got[k], want))
            ok = False
    if ok:
        print("constants: seed/output bit/taps/feedback bit all match the reference")

    # s[n+25] = s[n+22] + s[n] has characteristic polynomial x^25 + x^22 + 1 (the reciprocal of
    # Lennen's x^25 + x^3 + 1, which generates the same sequence reversed).
    for name, p in (
        ("x^25+x^22+1", (1 << 25) | (1 << 22) | 1),
        ("x^25+x^3+1", (1 << 25) | (1 << 3) | 1),
    ):
        if primitive(p, 25):
            print("polynomial: %s is primitive (period 2^25 - 1)" % name)
        else:
            print("polynomial: %s is NOT primitive" % name)
            ok = False

    c = p_code()
    if len(c) != N:
        print("length: %d, expected %d" % (len(c), N))
        ok = False
    fp = (
        zlib.crc32("".join("1" if x > 0 else "0" for x in c).encode()),
        sum(1 for x in c if x > 0),
    )
    if fp != FINGERPRINT:
        print(
            "fingerprint: crc=0x%08x pop=%d MISMATCH (stored %s)"
            % (fp[0], fp[1], FINGERPRINT)
        )
        ok = False
    else:
        print(
            "fingerprint: crc=0x%08x pop=%d OK (the sequence that correlated on the sky)"
            % fp
        )

    r = cpp_code()
    if r is None and os.environ.get("GNSS_REQUIRE_CXX"):
        print("bit-exact: no compiler, and GNSS_REQUIRE_CXX is set")
        ok = False
    elif r is None:
        print("bit-exact: no compiler, SKIPPED")
    elif isinstance(r, str):
        print("bit-exact: C++ %s" % r)
        ok = False
    elif r != c:
        bad = (
            next(i for i in range(min(len(r), len(c))) if r[i] != c[i])
            if len(r) == len(c)
            else -1
        )
        print(
            "bit-exact: C++ differs from python (length %d vs %d, first difference %d)"
            % (len(r), len(c), bad)
        )
        ok = False
    else:
        print("bit-exact: C++ matches python on all %d chips" % N)

    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
