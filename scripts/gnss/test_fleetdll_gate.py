#!/usr/bin/env python3
"""fleetdll_gate.py's own checks that need no C++ build: what a failing run leaves behind, which
Python it takes for its reference, that the coherent fixture holds the cases it claims, and that
the coherent comparison sees each field.

    python3 scripts/gnss/test_fleetdll_gate.py

The C++ arm is a stub: one that prints an empty answer, so the comparison fails on every PRN,
and one that exits non-zero, so the gate aborts. For the comparison it is the Python arm's own
answer with one thing changed.
"""
import copy
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import fleetdll_gate as gate  # noqa: E402

_fails = []


def check(ok, what):
    print("  [%s] %s" % ("PASS" if ok else "FAIL", what))
    if not ok:
        _fails.append(what)


def _run_gate(stub_body, legs="fold"):
    """(returncode, the directory the gate says it kept or None) for a stub C++ arm."""
    stub_dir = tempfile.mkdtemp(prefix="fleetdll_stub-")
    try:
        stub = os.path.join(stub_dir, "fleetdll")
        with open(stub, "w") as fh:
            fh.write("#!%s\n%s" % (sys.executable, stub_body))
        os.chmod(stub, 0o755)
        r = subprocess.run(
            [
                sys.executable,
                os.path.join(HERE, "fleetdll_gate.py"),
                "--no-build",
                "--exe",
                stub,
                "--legs",
                legs,
            ],
            capture_output=True,
            text=True,
        )
    finally:
        shutil.rmtree(stub_dir)
    m = re.search(r"^kept in (\S+)$", r.stdout, re.M)
    return r.returncode, (m.group(1) if m else None)


def _check_kept(rc, kept, what, fixture="frames.bin"):
    check(rc == 1, "%s: exits 1 (rc %d)" % (what, rc))
    check(
        kept is not None and os.path.isfile(os.path.join(kept, fixture)),
        "%s: names the directory it kept, with the fixture in it (%r)" % (what, kept),
    )
    # Remove only what the gate made: a temp dir of its own prefix.
    if kept and os.path.basename(kept).startswith("fleetdll_gate-"):
        shutil.rmtree(kept, ignore_errors=True)


def test_a_failing_run_keeps_its_fixture_and_says_where():
    rc, kept = _run_gate(
        "import json\nprint(json.dumps({'frames': 0, 'late_frames': 0, 'chains': {}}))\n"
    )
    _check_kept(rc, kept, "a wrong C++ answer")


def test_an_aborted_run_keeps_its_fixture_and_says_where():
    rc, kept = _run_gate("import sys\nsys.exit('stub refuses')\n")
    _check_kept(rc, kept, "a C++ arm that exits non-zero")


def test_a_driver_without_the_coherent_mode_fails():
    rc, kept = _run_gate(
        "import sys\nsys.exit('unknown argument: --coherent')\n", "coherent"
    )
    _check_kept(rc, kept, "a C++ arm without --coherent", "coh_main.bin")


def test_the_reference_is_gnss_brokers():
    check(gate.reference_problem() is None, "this checkout's telem.py is the reference")
    real = gate.telem.__file__
    tree = tempfile.mkdtemp(prefix="fleetdll_stub-")
    try:
        gate.telem.__file__ = os.path.join(
            tree, "python", "scripts", "gnss", "gnss_broker", "telem.py"
        )
        check(gate.reference_problem() is not None, "a tree of no name is refused")
        with open(os.path.join(tree, "pyproject.toml"), "w") as fh:
            fh.write('[project]\nname = "gnss-broker"\n')
        check(gate.reference_problem() is None, "a gnss-broker checkout is accepted")
        os.makedirs(os.path.join(tree, "lib", "stages", "gnss"))
        check(gate.reference_problem() is not None, "a kotekan tree is refused")
    finally:
        gate.telem.__file__ = real
        shutil.rmtree(tree)


def test_the_coherent_fixture_holds_its_cases(arm):
    problems, _facts = gate.coh_fixture_problems(arm)
    check(not problems, "the coherent fixture: %s" % (problems or "every case present"))


def test_the_coherent_comparison_sees_each_field(arm):
    ref = arm.answer("main", gate.CohCase())

    def fields(change, compare=gate.compare_coherent):
        cpp = copy.deepcopy(ref)
        change(cpp)
        return sorted({field for field, _msg in compare(ref, cpp)})

    def row(cpp):
        return cpp["coherent"]["gps_l5"]["prns"]["9"]

    def setting(k, fn):
        return lambda cpp: row(cpp).__setitem__(k, fn(row(cpp)[k]))

    check(fields(lambda cpp: None) == [], "the same answer: no disagreement")
    for k in gate.COH_FLOATS + gate.COH_RATES:
        for what, fn in (
            (
                "3e-9 off",
                lambda v: v * (1 + 3e-9) if k != "rate_sigma_hz" else v + 3e-9,
            ),
            ("null", lambda v: None),
            ("not a number", lambda v: float("nan")),
        ):
            got = fields(setting(k, fn))
            check(got == [k], "%s %s is seen (%s)" % (k, what, got))
        got = fields(setting(k, lambda v: v * (1 + 1e-10)))
        check(got == [], "%s 1e-10 off is not (%s)" % (k, got))
    for k, fn in (
        ("n_src", lambda v: v + 1),
        ("n_rec", float),
        ("present", int),
        ("dropped", lambda v: v + [["cx19.0", 3]]),
        ("per_inst", lambda v: dict(list(v.items())[1:])),
        ("per_inst", lambda v: dict(v, **{"cx19.0": v["cx19.0"] * (1 + 3e-9)})),
    ):
        got = fields(setting(k, fn))
        check(got == [k], "another %s is seen (%s)" % (k, got))
    for what, change in (
        ("missing", lambda cpp: cpp["coherent"]["gps_l5"]["prns"].pop("9")),
        ("extra", lambda cpp: cpp["coherent"]["gps_l5"]["prns"].update({"99": {}})),
    ):
        got = fields(change)
        check(got == ["prns"], "a PRN %s is seen (%s)" % (what, got))
    for k in gate.COH_REPLY:
        got = fields(lambda cpp: cpp["coherent"]["gps_l5"].__setitem__(k, None))
        check(got == [k], "the reply's %s is seen (%s)" % (k, got))
    got = fields(lambda cpp: cpp["coherent"].pop("gps_l5"))
    check(got == ["chain"], "a chain missing is seen (%s)" % got)

    def ring(cpp):
        return cpp["coherent_ring"]["gps_l5"]

    for k, change in (
        ("windows", lambda cpp: ring(cpp)["windows"].pop()),
        ("insts", lambda cpp: ring(cpp)["insts"].reverse()),
        ("fleet_now", lambda cpp: ring(cpp).__setitem__("fleet_now", 0)),
        ("hops", lambda cpp: ring(cpp)["hops"]["cx19.0"]["9"].reverse()),
        ("prn_order", lambda cpp: ring(cpp)["prn_order"]["cx19.0"].reverse()),
    ):
        got = fields(change, gate.compare_coh_ring)
        check(got == [k], "the ring's %s is seen (%s)" % (k, got))


def main():
    print("fleetdll_gate.py checks")
    if gate.reference_problem():
        # A copy of the gate outside gnss-broker has nothing to compare with, and says so.
        rc, kept = _run_gate("")
        check(rc == 1 and kept is None, "refuses to run from this tree (rc %d)" % rc)
        return 1 if _fails else 0
    test_a_failing_run_keeps_its_fixture_and_says_where()
    test_an_aborted_run_keeps_its_fixture_and_says_where()
    test_a_driver_without_the_coherent_mode_fails()
    test_the_reference_is_gnss_brokers()
    arm = gate.CohPython(gate.coh_streams())
    test_the_coherent_fixture_holds_its_cases(arm)
    test_the_coherent_comparison_sees_each_field(arm)
    if _fails:
        print("FAILED (%d)" % len(_fails))
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
