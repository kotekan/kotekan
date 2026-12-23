"""The broker's C++ folds, called by ctypes. build() compiles fadr_solo.cpp into a library named after
its source, load() opens the one that fits the source beside it and never builds:

    python3 -m gnss_broker.native        # build what is missing, print the path

A missing or foreign library is load() returning None; the caller folds in Python.
"""

import ctypes
import hashlib
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
# No fused multiply-add and no fast-math: fadr_solo.cpp gives the bits of fleetadr.py.
FLAGS = "-std=c++17 -O2 -ffp-contract=off -Wall -Wextra -fPIC -shared -static-libstdc++ -static-libgcc"
LIB_DIR = os.environ.get("GNSS_NATIVE_DIR", os.path.join(HERE, "lib"))


def path():
    with open(os.path.join(HERE, "fadr_solo.cpp"), "rb") as f:
        tag = hashlib.sha256(f.read() + FLAGS.encode()).hexdigest()[:12]
    return os.path.join(LIB_DIR, "libgnssfadrsolo-%s.so" % tag)


def build():
    out = path()
    if not os.path.exists(out):
        os.makedirs(LIB_DIR, exist_ok=True)
        tmp = "%s.%d.tmp" % (out, os.getpid())
        subprocess.run(
            ["g++"] + FLAGS.split() + ["-o", tmp, os.path.join(HERE, "fadr_solo.cpp")],
            check=True,
        )
        os.replace(tmp, out)
    return out


def load():
    """The library for this source, or None."""
    try:
        return ctypes.CDLL(path())
    except OSError:
        return None
