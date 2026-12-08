#!/usr/bin/env python3
"""gen_chord_gnss_config.py's own checks: the off-node instances' defaults and headers, the
aggregator's feed ports, the record-epoch check and which ports the running fleet is asked on.

    python3 config/test_gen_chord_gnss_config.py

Hermetic: the instance branches run before any EOP or bad-input probe, an unpinned epoch probes
nothing, and every probe that does run here goes to a stubbed urllib.request.urlopen.
"""
import argparse
import ast
import contextlib
import copy
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GEN = os.path.join(HERE, "gen_chord_gnss_config.py")
BASE = "config/base/live_config_20260730.json"

sys.path.insert(0, HERE)
import gen_chord_gnss_config as g  # noqa: E402
import gnss_chain_table  # noqa: E402
import gnss_fleet  # noqa: E402

sys.path.append(os.path.join(ROOT, "python", "scripts", "gnss"))
import kotekan_src  # noqa: E402
from gnss_broker import iface  # noqa: E402

_fails = []


def check(ok, what):
    print("  [%s] %s" % ("PASS" if ok else "FAIL", what))
    if not ok:
        _fails.append(what)


def node_cfg():
    with open(g.NODE_FILE) as fh:
        return yaml.safe_load(fh)


def row(descriptor):
    """The chains table's row for a descriptor."""
    return next(r for r in gnss_chain_table.load() if r.descriptor == descriptor)


def spec(descriptor):
    """The --extra-signal DESCRIPTOR:PRNS gen_fleet passes for a descriptor's row."""
    return "%s:%s" % (descriptor, row(descriptor).prns)


def run_gen(*argv, env=None):
    """The generator as a subprocess from the repo root, with env added to this environment:
    (returncode, stdout, stderr)."""
    p = subprocess.run(
        [sys.executable, GEN, *argv],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env=None if env is None else dict(os.environ, **env),
    )
    return p.returncode, p.stdout, p.stderr


def recipe_tokens(text):
    """The REGENERATE WITH recipe in a generated header, split back into argv."""
    lines = text.splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith("# REGENERATE WITH"))
    body = []
    for ln in lines[i + 1 :]:
        if not ln.startswith("#   "):
            break
        body.append(ln[1:].strip())
    return shlex.split(" ".join(body))


class FakeFleet:
    """urllib.request.urlopen for a fleet that serves time0_ns = `ns` everywhere (None: nobody
    answers). Every URL asked is recorded."""

    def __init__(self, ns=None):
        self.ns, self.urls = ns, []

    def __call__(self, url, timeout=None):
        self.urls.append(url)
        if self.ns is None:
            raise OSError("no answer")
        body = json.dumps({"time0_ns": self.ns}).encode()

        class _R(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        return _R(body)


@contextlib.contextmanager
def fleet(fake):
    real = urllib.request.urlopen
    urllib.request.urlopen = fake
    try:
        yield fake
    finally:
        urllib.request.urlopen = real


def run_main(argv):
    """main() in process: (SystemExit message or None, stdout, stderr)."""
    out, err, exc = io.StringIO(), io.StringIO(), None
    saved = sys.argv
    sys.argv = [GEN] + argv
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            g.main()
    except SystemExit as e:
        exc = str(e.code)
    finally:
        sys.argv = saved
    return exc, out.getvalue(), err.getvalue()


def instance_args(**kw):
    a = dict(
        rest_port=None,
        aggregator_instance=None,
        gather_instance=False,
        cube_archive_instance=False,
        frame0_nano=None,
    )
    a.update(kw)
    return argparse.Namespace(**a)


def test_gather_defaults():
    rc, out, err = run_gen("--base", BASE, "--node", "cx19", "--gather-instance")
    check(rc == 0, "gather instance generates (rc %d)" % rc)
    cfg = yaml.safe_load(out)
    n_win = cfg["fleet_trim"]["n_win"]
    check(n_win == 2, "gather fleet_trim.n_win defaults to 2 (got %s)" % n_win)
    check("rest     12051" in err, "gather REST port defaults to 12051")
    check(
        "WARNING" not in err and "unverified" not in err,
        "an unpinned epoch prints no frame0 warning",
    )


def test_cube_default_port():
    rc, _, err = run_gen(
        "--base",
        "config/base/live_config_20260831.json",
        "--node",
        "cx19",
        "--cube-archive-instance",
    )
    check(rc == 0, "cube archiver generates (rc %d)" % rc)
    check("rest     12052" in err, "cube archiver REST port defaults to 12052")


def archive_pins(c):
    return (
        c["cpu_affinity"],
        c["cube_recv"]["cpu_affinity"],
        c["cube_write"]["cpu_affinity"],
    )


def test_cube_archive_cores():
    rc, out, _ = run_gen("--base", BASE, "--node", "cx19", "--cube-archive-instance")
    node = node_cfg()["runtime"]["cpu_affinity"]
    check(
        rc == 0
        and archive_pins(yaml.safe_load(out))
        == (node, node[:6], [node[6 % len(node)]]),
        "the archiver's cores default to runtime.cpu_affinity (rc %d)" % rc,
    )
    rc, out, _ = run_gen(
        "--base",
        BASE,
        "--node",
        "cx19",
        "--cube-archive-instance",
        "--cube-archive-cores",
        "4,5,6,7",
    )
    check(
        rc == 0
        and archive_pins(yaml.safe_load(out)) == ([4, 5, 6, 7], [4, 5, 6, 7], [6]),
        "--cube-archive-cores pins the instance, bufferRecv's threads and the writer ([6] mod 4)",
    )
    rc, _, err = run_gen(
        "--base",
        BASE,
        "--node",
        "cx19",
        "--cube-archive-instance",
        "--cube-archive-cores",
        ",",
    )
    check(rc != 0 and "empty list" in err, "an empty --cube-archive-cores is refused")


def test_instance_refuses_aggregator_port():
    for flag in ("--gather-instance", "--cube-archive-instance"):
        rc, _, err = run_gen(
            "--base", BASE, "--node", "cx19", flag, "--rest-port", "12050"
        )
        check(
            rc != 0 and "refusing port 12050" in err,
            "%s refuses the aggregator's port 12050" % flag,
        )


def test_gather_recipe():
    cores = ",".join(str(c) for c in range(64))
    with tempfile.TemporaryDirectory() as d:
        dest = os.path.join(d, "gather.yaml")
        argv = [
            "--base",
            BASE,
            "--node",
            "cx19",
            "--gather-instance",
            "--rest-port",
            "12051",
            "--gather-cores",
            cores,
        ]
        rc, _, _ = run_gen(*argv[:5], "--out", dest, *argv[5:])
        check(rc == 0, "gather instance writes --out (rc %d)" % rc)
        with open(dest) as fh:
            got = recipe_tokens(fh.read())
    check(
        got == ["config/gen_chord_gnss_config.py"] + argv,
        "gather header recipe splits back to argv, whole tokens, no --out",
    )


def test_headers_carry_the_iface_stamp():
    """Every config written names the interface golden its frames were sized from, on the
    header's second line; the deploy preflight compares a binary's sizing sections with it."""
    line = iface.stamp_line(iface.golden())
    for flags in (
        ["--gather-instance"],
        ["--cube-archive-instance"],
        ["--aggregator-instance", "cx19", "--aggregator-cores", "0,1,2,3,4,5"],
    ):
        rc, out, _ = run_gen("--base", BASE, "--node", "cx19", *flags)
        check(
            rc == 0 and out.splitlines()[1] == line and iface.parse_stamp(out),
            "%s: the header carries the gnss_iface stamp (rc %d)" % (flags[0], rc),
        )
    if kotekan_src.SRC is None:
        print("  [SKIP] node config: no kotekan tree to render the base from")
        return
    # A node config, its live reads (EOP table, bad inputs, frame 0) stubbed out.
    names = (
        "choco_eop_table",
        "live_eop_table",
        "choco_bad_inputs",
        "live_bad_inputs",
        "live_frame0_utc",
        "stock_render_vars",
    )
    real = {n: getattr(g, n) for n in names}
    for n in names:
        setattr(g, n, lambda *a, **k: None)
    try:
        base = kotekan_src.src("config", "chord/pathfinder.j2")
        argv = ["--base", base, "--node", "cx19", "--telem-host", "gnss"]
        exc, out, _ = run_main(argv + ["--cube-host", "cf06"])
    finally:
        for n, f in real.items():
            setattr(g, n, f)
    check(
        exc is None and out.splitlines()[1] == line,
        "a node config carries the gnss_iface stamp (%s)" % exc,
    )


def test_bds3s_prns_root_key():
    """--bds3s-prns is the root key bds3s_prns of the aggregator config (and the node's), which
    every replica-building stage inherits; absent without the flag, refused outside 1..63."""
    agg = ["--aggregator-instance", "cx19", "--aggregator-cores", "0,1,2,3,4,5"]
    for extra, want in (([], None), (["--bds3s-prns", "58"], [58])):
        rc, out, _ = run_gen("--base", BASE, "--node", "cx19", *agg, *extra)
        got = yaml.safe_load(out).get("bds3s_prns") if rc == 0 else "rc %d" % rc
        check(got == want, "aggregator %s: bds3s_prns %r" % (extra, got))
    rc, _, err = run_gen("--base", BASE, "--node", "cx19", *agg, "--bds3s-prns", "64")
    check(rc != 0 and "1..63" in err, "--bds3s-prns 64 is refused (rc %d)" % rc)
    if kotekan_src.SRC is None:
        print("  [SKIP] node config: no kotekan tree to render the base from")
        return
    names = (
        "choco_eop_table",
        "live_eop_table",
        "choco_bad_inputs",
        "live_bad_inputs",
        "live_frame0_utc",
        "stock_render_vars",
    )
    real = {n: getattr(g, n) for n in names}
    for n in names:
        setattr(g, n, lambda *a, **k: None)
    try:
        base = kotekan_src.src("config", "chord/pathfinder.j2")
        argv = [
            "--base",
            base,
            "--node",
            "cx19",
            "--telem-host",
            "gnss",
            "--cube-host",
            "cf06",
        ]
        exc, out, _ = run_main(argv + ["--bds3s-prns", "58"])
    finally:
        for n, f in real.items():
            setattr(g, n, f)
    got = yaml.safe_load(out).get("bds3s_prns") if exc is None else exc
    check(got == [58], "node config: bds3s_prns %r" % (got,))


def test_aggregator_nh_sync():
    """--aggregator-nh-sync SIGNAL turns that extra search from nh_search to nh_sync, and only
    that one; a signal with no extra search is refused."""
    agg = ["--aggregator-instance", "cx19", "--aggregator-cores", "0,1,2,3,4,5"]
    ex = [
        "--aggregator-extra-search",
        "GAL_E5A_Q",
        "--aggregator-extra-search",
        "BDS_B2A_P:58",
    ]
    rc, out, _ = run_gen(
        "--base", BASE, "--node", "cx19", *agg, *ex, "--aggregator-nh-sync", "BDS_B2A_P"
    )
    c = yaml.safe_load(out) if rc == 0 else {}
    b, e = c.get("bds_b2a_search", {}), c.get("gal_e5a_search", {})
    check(
        b.get("nh_sync") is True and b.get("nh_search") is False,
        "bds_b2a_search: nh_sync on, nh_search off (rc %d)" % rc,
    )
    check(
        "nh_sync" not in e and e.get("nh_search") is True,
        "gal_e5a_search keeps nh_search",
    )
    rc, _, err = run_gen(
        "--base", BASE, "--node", "cx19", *agg, "--aggregator-nh-sync", "BDS_B2A_P"
    )
    check(
        rc != 0 and "not an" in err,
        "nh-sync without its search is refused (rc %d)" % rc,
    )


def _node_config(extra):
    """A cx19 node config in process, its probes stubbed (test_bds3s_prns_root_key): the parsed
    YAML, or the SystemExit message."""
    names = (
        "choco_eop_table",
        "live_eop_table",
        "choco_bad_inputs",
        "live_bad_inputs",
        "live_frame0_utc",
        "stock_render_vars",
    )
    real = {n: getattr(g, n) for n in names}
    for n in names:
        setattr(g, n, lambda *a, **k: None)
    try:
        base = kotekan_src.src("config", "chord/pathfinder.j2")
        argv = ["--base", base, "--node", "cx19", "--telem-host", "gnss"]
        exc, out, _ = run_main(argv + ["--cube-host", "cf06"] + extra)
    finally:
        for n, f in real.items():
            setattr(g, n, f)
    return yaml.safe_load(out) if exc is None else exc


def test_search_band():
    """--search-band BDS_B3I: on each node GPU holding B3I channels, a one-element tap and send
    of those channels to the GPU's search port + SEARCH_BAND_PORT_OFFSET; on the aggregator,
    --aggregator-band-search BDS_B3I:58 listens there, merges the feeds and searches them at
    B3I's carrier as bds_b3i_search, scanning the shared NH20's alignments (nh_search; nh_sync
    needs a per-PRN secondary, which B3I has not). Neither flag changes any other block, and a
    band with no port offset or no PRNs is refused."""
    agg = [
        "--aggregator-instance",
        "cx19:11040",
        "cx27:11042",
        "--aggregator-cores",
        "0,1,2,3,4,5",
    ]
    band = ["--aggregator-band-search", "BDS_B3I:58"]
    rc0, out0, _ = run_gen("--base", BASE, "--node", "cx19", *agg)
    rc, out, _ = run_gen("--base", BASE, "--node", "cx19", *agg, *band)
    a = yaml.safe_load(out0) if rc0 == 0 else {}
    b = yaml.safe_load(out) if rc == 0 else {}
    s = b.get("bds_b3i_search", {})
    check(
        s.get("signal") == "BDS_B3I"
        and s.get("prns") == [58]
        and s.get("f_offset") == 1268.52e6
        and s.get("nh_search") is True
        and "nh_sync" not in s
        and s.get("in_buf") == "agg_merged_bds_b3i_buf",
        "bds_b3i_search on its own comb at B3I's carrier, PRN 58, nh_search (rc %d)" % rc,
    )
    lobe = set(range(6442, 6548))  # 1268.52 +- 10.23 MHz, the 195.3125 kHz grid
    check(
        s.get("channel_ids") and set(s["channel_ids"]) <= lobe,
        "its comb is B3I's lobe only (%s..%s)"
        % (min(s.get("channel_ids") or [0]), max(s.get("channel_ids") or [0])),
    )
    ports = {
        v["listen_port"]
        for k, v in b.items()
        if k.startswith("agg_bds_b3i_") and k.endswith("_recv")
    }
    check(
        ports and ports <= {11140, 11141, 11142, 11143},
        "the band feeds listen on each node's base + 100 + gpu (%s)" % sorted(ports),
    )
    check(
        rc0 == 0 and all(b.get(k) == v for k, v in a.items()),
        "no other aggregator block changes",
    )
    for spec, why in (("GAL_E5B_Q:1", "no port offset"), ("BDS_B3I", "give the PRNs")):
        rc2, _, err = run_gen(
            "--base", BASE, "--node", "cx19", *agg, "--aggregator-band-search", spec
        )
        check(rc2 != 0 and why in err, "%s refused: %s (rc %d)" % (spec, why, rc2))
    if kotekan_src.SRC is None:
        print("  [SKIP] node config: no kotekan tree to render the base from")
        return
    n0, n1 = _node_config([]), _node_config(["--search-band", "BDS_B3I"])
    if not isinstance(n0, dict) or not isinstance(n1, dict):
        check(False, "node configs render (%r, %r)" % (n0, n1)[:200])
        return
    cfg = node_cfg()
    b3i = g.covering_channels(
        g.node_channels(cfg, "cx19"),
        1268.52e6,
        10.23e6,
        float(cfg["signals"]["max_doppler_hz"]),
    )
    want = {
        gpu: [i for _, i in g.gpu_pairs_for(cfg, "cx19", gpu, b3i)] for gpu in (0, 1)
    }
    for gpu in (0, 1):
        tap = n1.get("gnss%d_srch_bds_b3i_tap" % gpu)
        send = n1.get("gnss%d_srch_bds_b3i_send" % gpu)
        if not want[gpu]:
            check(tap is None, "gpu%d holds no B3I channel: no band leg" % gpu)
            continue
        check(
            tap is not None
            and tap["chan_ids"] == want[gpu]
            and tap["n_elements"] == 1
            and tap["in_buf"] == "host_voltage_buffer_%d" % gpu
            and send["server_port"] == 11040 + 100 + gpu,
            "gpu%d: B3I tap on %d channels, sent to 11140 + gpu"
            % (gpu, len(want[gpu])),
        )
    check(
        all(n1.get(k) == v for k, v in n0.items() if k != "gnss_header"),
        "no other node block changes",
    )


def test_unknown_descriptor_is_refused():
    for flags, where in (
        (["--gather-instance", "--extra-signal", "GPS_L9_X:1,2"], "--extra-signal"),
        (
            ["--aggregator-instance", "cx19", "--aggregator-extra-search", "GPS_L9_X"],
            "--aggregator-extra-search",
        ),
    ):
        rc, _, err = run_gen("--base", BASE, "--node", "cx19", *flags)
        check(
            rc != 0
            and "%s GPS_L9_X: not a descriptor in the interface golden" % where in err,
            "%s GPS_L9_X is refused, naming it (rc %d)" % (where, rc),
        )
    rc, _, err = run_gen(
        "--base",
        BASE,
        "--node",
        "cx19",
        "--gather-instance",
        "--extra-signal",
        "GPS_L1CA:1,2",
    )
    check(
        rc != 0 and "--extra-signal GPS_L1CA: no row in the chains table" in err,
        "a descriptor the golden has but no chains-table row holds is refused (rc %d)"
        % rc,
    )
    rc, _, err = run_gen(
        "--base",
        BASE,
        "--node",
        "cx19",
        "--gather-instance",
        "--extra-signal",
        "GAL_E5A_Q_CS:2,3",
    )
    check(
        rc != 0
        and "--extra-signal GAL_E5A_Q_CS: PRNs 2,3 are not its chains-table row's"
        in err,
        "PRNs other than the chain's row's are refused (rc %d)" % rc,
    )
    rows = gnss_chain_table.load()
    g._CHAIN_ROWS[:] = [rows[0]._replace(descriptor="GPS_L5_Q_NHX")] + rows[1:]
    args = argparse.Namespace(extra_signal=None, aggregator_extra_search=None)
    try:
        g.check_descriptors(node_cfg(), args)
        msg = None
    except SystemExit as e:
        msg = str(e)
    finally:
        g._CHAIN_ROWS[:] = []
    check(
        msg is not None
        and "chain gps_l5 (id 1): descriptor GPS_L5_Q_NHX is not one signal_by_name"
        in msg,
        "a chains-table descriptor the golden lacks is refused (%s)" % msg,
    )
    cfg = node_cfg()
    cfg["signals"]["primary"] = "GAL_E5A_Q"
    try:
        g.check_descriptors(cfg, args)
        msg = None
    except SystemExit as e:
        msg = str(e)
    check(
        msg is not None
        and "the first row is gps_l5, but signals.primary (GAL_E5A_Q) is chain gal_e5a"
        in msg,
        "a first row that is not the node table's primary is refused (%s)" % msg,
    )
    cfg = node_cfg()
    args = argparse.Namespace(
        extra_signal=["SBAS_L5_I_MC:131"], aggregator_extra_search=["GAL_E5A_Q"]
    )
    g.check_descriptors(cfg, args)  # every name known: no exit


def test_a_kotekan_golden_that_moved_is_warned():
    """The frames are sized from the vendored golden. A kotekan tree whose own golden differs
    from it in signals or a sizing section is warned, naming the sync; the config is the same.
    Nothing is said when the two agree, when they differ elsewhere, or with no golden there."""
    d = tempfile.mkdtemp(prefix="gen_tree_golden_")
    path = os.path.join(d, iface.KOTEKAN_GOLDEN)
    real = kotekan_src.SRC

    def said(doc):
        """What the check says of a tree holding doc as its golden (None: no golden)."""
        if doc is not None:
            with open(path, "w") as fh:
                fh.write(iface.format_golden(doc))
        elif os.path.exists(path):
            os.unlink(path)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            g.check_tree_golden()
        return err.getvalue()

    try:
        os.makedirs(os.path.dirname(path))
        kotekan_src.SRC = d
        doc = copy.deepcopy(iface.golden().doc)
        check(said(doc) == "", "the vendored golden itself: nothing said")
        doc["sections"]["record.cmb"]["CMB_ARC"]["meaning"] += ";x"
        check(said(doc) == "", "a change outside signals and sizing: nothing said")
        for section, key in (
            ("record.elem", "ELEM_FLOATS"),
            ("record.row", "RECORD_FLOATS"),
        ):
            moved = copy.deepcopy(doc)
            moved["sections"][section][key] += 1
            err = said(moved)
            check(
                err.startswith("WARNING: ")
                and " in %s. " % section in err
                and "python3 -m gnss_broker.iface sync --from %s" % d in err,
                "%s moved: warned, naming the sync (%r)" % (section, err[:200]),
            )
        doc["sections"]["record.row"]["RECORD_FLOATS"] += 1
        check(said(None) == "", "no golden in the tree: nothing said")
        kotekan_src.SRC = None
        check(said(None) == "", "no kotekan tree: nothing said")
        with open(path, "w") as fh:
            fh.write(iface.format_golden(doc))
        flags = ("--base", BASE, "--node", "cx19", "--gather-instance")
        rc0, out0, err0 = run_gen(*flags)
        rc1, out1, err1 = run_gen(*flags, env={"KOTEKAN_SRC": d})
        check(
            rc0 == rc1 == 0
            and out1 == out0
            and "sync --from" not in err0
            and "sync --from %s" % d in err1,
            "the generator warns and writes the same config (rc %d, %d)" % (rc0, rc1),
        )
    finally:
        kotekan_src.SRC = real
        shutil.rmtree(d, ignore_errors=True)


def test_recipe_lines():
    prns = ",".join(str(p) for p in range(1, 37))
    argv = [
        "--base",
        "config/chord/pathfinder.j2",
        "--node",
        "cx19",
        "--extra-signal",
        "GAL_E5A_Q:" + prns,
        "--out",
        "x.yaml",
        "--out=y.yaml",
        "--telem-host",
        "h",
    ]
    lines = g.recipe_lines(argv)
    toks = shlex.split(" ".join(ln[1:].strip() for ln in lines))
    want = [
        "config/gen_chord_gnss_config.py",
        "--base",
        "config/chord/pathfinder.j2",
        "--node",
        "cx19",
        "--extra-signal",
        "GAL_E5A_Q:" + prns,
        "--telem-host",
        "h",
    ]
    check(toks == want, "recipe_lines drops --out and keeps the PRN list whole")
    check(
        all(ln.startswith("#   ") for ln in lines), "recipe_lines are '#   ' comments"
    )


def test_nav_symbol_lengths():
    """A chain named in --nav-symbols gets set_nav_symbols_endpoint, and GLO_L2P and BDS_B3I_NH
    also their frame and symbol lengths (NAV_SYMBOL_CHIPS: 1 ms frames, 4 ms and 20 ms
    symbols); B2b-I keeps the default of one code period, so its injector carries neither key."""
    if kotekan_src.SRC is None:
        print("  [SKIP] node config: no kotekan tree to render the base from")
        return
    rows = {r.descriptor: r for r in gnss_chain_table.load()}
    names = ("BDS_B2B_I", "GLO_L2P", "BDS_B3I_NH")
    sigs = ["%s:%s" % (d, rows[d].prns) for d in names]
    exc, cfg = _lane_transfer_node(
        signals=sigs,
        exempt="5940-6626,7982-8144",
        flags=["--epl-from-prompt", "--nav-symbols", ",".join(names)],
    )
    check(exc is None, "cx51 generates with B2b-I, L2 P and B3I taking symbols (%s)" % exc)
    if exc is not None:
        return
    inj = {}
    for gpu in (0, 1):
        for c in cfg["gnss%d_n2dual" % gpu]["commands"]:
            if c["name"] == "cudaGnssInject":
                inj.setdefault(c["signal"], c)

    def nav(c):
        return {k: v for k, v in c.items() if k.startswith(("nav", "set_nav"))}

    for desc, tag, lengths in (
        ("GLO_L2P", "glo_l2p", (5110, 20440)),
        ("BDS_B3I_NH", "bds_b3i", (10230, 204600)),
    ):
        c = inj.get(desc, {})
        check(
            c.get("set_nav_symbols_endpoint", "").endswith(
                tag + "_inject/set_nav_symbols"
            )
            and (c.get("nav_frame_chips"), c.get("nav_symbol_chips")) == lengths,
            "%s takes symbols, %d-chip frames, %d-chip symbols (%s)"
            % ((desc,) + lengths + (nav(c),)),
        )
    c = inj.get("BDS_B2B_I", {})
    check(
        "set_nav_symbols_endpoint" in c
        and "nav_frame_chips" not in c
        and "nav_symbol_chips" not in c,
        "BDS_B2B_I takes symbols at one per code period (no length keys: %s)" % nav(c),
    )

def test_psi_synth_needs_epl():
    """--psi-synth is refused without --epl-from-prompt, before anything is probed."""
    with fleet(FakeFleet(None)) as fake:
        exc, _, _ = run_main(["--base", BASE, "--node", "cx19", "--psi-synth"])
    check(
        exc is not None and "--epl-from-prompt" in exc,
        "--psi-synth alone is refused naming --epl-from-prompt (%r)" % (exc,),
    )
    check(not fake.urls, "the refusal probes nothing")


def test_record_host_needs_gpu_rows():
    """--record-host is refused without --gpu-rows, before anything is probed."""
    with fleet(FakeFleet(None)) as fake:
        exc, _, _ = run_main(["--base", BASE, "--node", "cx19", "--record-host"])
    check(
        exc is not None and "--gpu-rows" in exc,
        "--record-host alone is refused naming --gpu-rows (%r)" % (exc,),
    )
    check(not fake.urls, "the refusal probes nothing")


def test_record_row_keys_are_the_stages():
    """RECORD_ROW_KEYS is GnssGpuRecordAssemble's ROW_KEYS and ROW_ONLY_KEYS: a key it leaves
    out could land on the host, where the stage refuses it or a row would inherit it."""
    if kotekan_src.SRC is None:
        print("  [SKIP] record row keys: no kotekan tree")
        return
    with open(kotekan_src.gnss_cpp("GnssGpuRecordAssemble.cpp")) as f:
        src = f.read()
    keys = set()
    for name in ("ROW_KEYS", "ROW_ONLY_KEYS"):
        m = re.search(r"GnssGpuRecordAssemble::%s = \{(.*?)\};" % name, src, re.S)
        keys |= (
            set(re.findall(r'"(\w+)"', m.group(1))) if m else {"<%s missing>" % name}
        )
    check(
        keys == set(g.RECORD_ROW_KEYS),
        "RECORD_ROW_KEYS is the stage's row keys (only in one: %s)"
        % sorted(keys ^ set(g.RECORD_ROW_KEYS)),
    )


def test_record_host_form():
    """record_host_form: keys every chain shares at one value go on the host, the rest and
    every RECORD_ROW_KEYS key stay in the rows, each row its own worker on its core."""
    blocks = {
        "gnss1_a_n2assemble": {
            "kotekan_stage": "GnssGpuRecordAssemble",
            "cpu_affinity": [57],
            "out_buf": "gnss1_a_n2rec_buf",
            "prns": [1],
            "channel_ids": [7],
            "ctl_buf": "gnss1_rows_ctl_buf",
            "elem_proj_sys": "G",
            "chan_export": True,
        },
        "gnss1_b_n2assemble": {
            "kotekan_stage": "GnssGpuRecordAssemble",
            "cpu_affinity": [50],
            "out_buf": "gnss1_b_n2rec_buf",
            "prns": [1],
            "channel_ids": [7],
            "ctl_buf": "gnss1_rows_ctl_buf",
            "elem_proj_sys": "E",
            "chan_export": True,
            "record_cp_mod_chips": 1.0,
        },
        "gnss1_b_n2rec_buf": {"kotekan_buffer": "standard"},
    }
    g.record_host_form(blocks, [{"pre": "gnss1_b_"}, {"pre": "gnss1_a_"}], 1)
    want = {
        "kotekan_stage": "GnssGpuRecordAssemble",
        "chan_export": True,
        "cpu_affinity": [50, 57],
        "chains": {
            "gnss1_a": {
                "out_buf": "gnss1_a_n2rec_buf",
                "prns": [1],
                "channel_ids": [7],
                "ctl_buf": "gnss1_rows_ctl_buf",
                "elem_proj_sys": "G",
            },
            "gnss1_b": {
                "out_buf": "gnss1_b_n2rec_buf",
                "prns": [1],
                "channel_ids": [7],
                "ctl_buf": "gnss1_rows_ctl_buf",
                "elem_proj_sys": "E",
                "record_cp_mod_chips": 1.0,
            },
        },
        "workers": [
            {"rows": ["gnss1_b"], "cpu_affinity": [50]},
            {"rows": ["gnss1_a"], "cpu_affinity": [57]},
        ],
    }
    check(
        sorted(blocks) == ["gnss1_b_n2rec_buf", "gnss1_records"]
        and blocks["gnss1_records"] == want,
        "record_host_form hosts the rows in gnss_rows order (%s)"
        % json.dumps(blocks.get("gnss1_records"), sort_keys=True)[:300],
    )


def test_combine_row_keys_are_the_stages():
    """COMBINE_ROW_KEYS is GnssCoherentCombiner's ROW_KEYS and ROW_ONLY_KEYS."""
    if kotekan_src.SRC is None:
        print("  [SKIP] combine row keys: no kotekan tree")
        return
    with open(kotekan_src.gnss_cpp("GnssCoherentCombiner.cpp")) as f:
        src = f.read()
    keys = set()
    for name in ("ROW_KEYS", "ROW_ONLY_KEYS"):
        m = re.search(r"GnssCoherentCombiner::%s = \{(.*?)\};" % name, src, re.S)
        keys |= (
            set(re.findall(r'"(\w+)"', m.group(1))) if m else {"<%s missing>" % name}
        )
    check(
        keys == set(g.COMBINE_ROW_KEYS),
        "COMBINE_ROW_KEYS is the stage's row keys (only in one: %s)"
        % sorted(keys ^ set(g.COMBINE_ROW_KEYS)),
    )


def test_combine_host_form():
    """combine_host_form: keys every chain shares at one value go on the host, the rest and
    every COMBINE_ROW_KEYS key stay in the rows, each row its own worker on its core."""
    blocks = {
        "gnss0_a_n2combine": {
            "kotekan_stage": "GnssCoherentCombiner",
            "cpu_affinity": [41],
            "in_bufs": ["gnss0_a_n2rec_buf"],
            "out_buf": "gnss0_a_n2cmb_buf",
            "n_prn": 32,
            "n_elements": 128,
            "record_export": 128,
        },
        "gnss0_b_n2combine": {
            "kotekan_stage": "GnssCoherentCombiner",
            "cpu_affinity": [35],
            "in_bufs": ["gnss0_b_n2rec_buf"],
            "out_buf": "gnss0_b_n2cmb_buf",
            "n_prn": 32,
            "n_elements": 128,
            "record_export": 128,
            "integration_length": 200,
        },
        "gnss0_b_n2rec_buf": {"kotekan_buffer": "standard"},
    }
    g.combine_host_form(
        blocks, [{"pre": "gnss0_b_", "name": "b"}, {"pre": "gnss0_a_", "name": "a"}], 0
    )
    want = {
        "kotekan_stage": "GnssCoherentCombiner",
        "n_elements": 128,
        "record_export": 128,
        "cpu_affinity": [35, 41],
        "chains": {
            "gnss0_a": {
                "in_bufs": ["gnss0_a_n2rec_buf"],
                "out_buf": "gnss0_a_n2cmb_buf",
                "n_prn": 32,
                "chain": "a",
            },
            "gnss0_b": {
                "in_bufs": ["gnss0_b_n2rec_buf"],
                "out_buf": "gnss0_b_n2cmb_buf",
                "n_prn": 32,
                "integration_length": 200,
                "chain": "b",
            },
        },
        "workers": [
            {"rows": ["gnss0_b"], "cpu_affinity": [35]},
            {"rows": ["gnss0_a"], "cpu_affinity": [41]},
        ],
    }
    check(
        sorted(blocks) == ["gnss0_b_n2rec_buf", "gnss0_combine"]
        and blocks["gnss0_combine"] == want,
        "combine_host_form hosts the rows in gnss_rows order, n_prn, out_buf and the broker "
        "chain in each "
        "(%s)" % json.dumps(blocks.get("gnss0_combine"), sort_keys=True)[:300],
    )


def test_telem_row_keys_are_the_stages():
    """TELEM_ROW_KEYS is GnssTelemPack's ROW_KEYS and ROW_ONLY_KEYS."""
    if kotekan_src.SRC is None:
        print("  [SKIP] telemetry row keys: no kotekan tree")
        return
    with open(kotekan_src.gnss_cpp("GnssTelemPack.cpp")) as f:
        src = f.read()
    keys = set()
    for name in ("ROW_KEYS", "ROW_ONLY_KEYS"):
        m = re.search(r"GnssTelemPack::%s = \{(.*?)\};" % name, src, re.S)
        keys |= (
            set(re.findall(r'"(\w+)"', m.group(1))) if m else {"<%s missing>" % name}
        )
    check(
        keys == set(g.TELEM_ROW_KEYS),
        "TELEM_ROW_KEYS is the stage's row keys (only in one: %s)"
        % sorted(keys ^ set(g.TELEM_ROW_KEYS)),
    )


def test_telem_host_form():
    """telem_host_form: the packs as rows of gnss<g>_telem writing one gnss<g>_telem_buf, as
    deep as their buffers together and as wide as the widest, which one GnssTelemSend ships at
    the sum of their pacing; a send key that differs between the chains is refused."""

    def pack(pre, core, max_prn):
        return {
            "kotekan_stage": "GnssTelemPack",
            "in_buf": pre + "n2rec_buf",
            "out_buf": pre + "telem_buf",
            "chain": pre[6:-1],
            "inst": "node.0",
            "n_prn": 32,
            "max_prn": max_prn,
            "n_chan": 4,
            "channel_ids": [1, 2, 3, 4],
            "cpu_affinity": [core],
        }

    def send(pre, mbps):
        return {
            "kotekan_stage": "bufferSend",
            "buf": pre + "telem_buf",
            "server_ip": "10.0.0.1",
            "server_port": 11060,
            "drop_frames": True,
            "max_pacing_rate_mbps": mbps,
            "cpu_affinity": [36],
        }

    def blocks():
        out = {}
        for pre, max_prn, size, mbps in (
            ("gnss0_b_", 14, 1000, 1.25),
            ("gnss0_a_", 32, 2000, 2.5),
        ):
            out[pre + "telem_pack"] = pack(pre, 35, max_prn)
            out[pre + "telem_buf"] = {
                "kotekan_buffer": "standard",
                "metadata_pool": "gnss_pool",
                "num_frames": 32,
                "frame_size": size,
            }
            out[pre + "telem_send"] = send(pre, mbps)
        return out

    pres = [{"pre": "gnss0_b_"}, {"pre": "gnss0_a_"}]
    b = blocks()
    g.telem_host_form(b, pres, 0)
    rows = {
        "gnss0_"
        + c: {
            "in_buf": "gnss0_%s_n2rec_buf" % c,
            "chain": c,
            "n_prn": 32,
            "max_prn": m,
            "n_chan": 4,
            "channel_ids": [1, 2, 3, 4],
        }
        for c, m in (("a", 32), ("b", 14))
    }
    want = {
        "gnss0_telem": {
            "kotekan_stage": "GnssTelemPack",
            "inst": "node.0",
            "cpu_affinity": [35],
            "chains": rows,
            "workers": [
                {"rows": ["gnss0_b"], "cpu_affinity": [35]},
                {"rows": ["gnss0_a"], "cpu_affinity": [35]},
            ],
            "out_buf": "gnss0_telem_buf",
        },
        "gnss0_telem_buf": {
            "kotekan_buffer": "standard",
            "metadata_pool": "gnss_pool",
            "num_frames": 3 * 64,
            "frame_size": 2000,
        },
        "gnss0_telem_send": dict(
            send("gnss0_", 3.75), kotekan_stage="GnssTelemSend", buf="gnss0_telem_buf",
        ),
    }
    check(
        b == want,
        "telem_host_form: one host, one buffer and one GnssTelemSend for the half (%s)"
        % json.dumps(b, sort_keys=True)[:400],
    )
    b = blocks()
    b["gnss0_a_telem_send"]["send_timeout"] = 2
    try:
        g.telem_host_form(b, pres, 0)
        msg = None
    except SystemExit as e:
        msg = str(e)
    check(
        msg
        == "gnss0: --telem-pack-host needs send_timeout the same on every chain's telem_send",
        "telem_host_form refuses a send key the chains differ on (%s)" % msg,
    )


def test_half_rec_buf_form():
    """half_rec_buf_form: the chains' record buffers become gnss<g>_rec_buf, HALF_REC_DEPTH
    frames of one record of every chain after the directory, in gnss_rows order; each host
    names it once on its block, and each row sets its rec_row in place of its own buffer."""
    pres = [{"pre": "gnss1_b_"}, {"pre": "gnss1_a_"}]
    blocks = {
        "gnss1_records": {
            "n_elements": 2,
            "chan_export": True,
            "chains": {
                "gnss1_a": {
                    "out_buf": "gnss1_a_n2rec_buf",
                    "prns": [1, 2, 3],
                    "channel_ids": [7],
                    "gnss_row": {"chain_id": 4},
                },
                "gnss1_b": {
                    "out_buf": "gnss1_b_n2rec_buf",
                    "prns": [5],
                    "channel_ids": [7, 8],
                    "gnss_row": {"chain_id": 9},
                },
            },
        },
        "gnss1_combine": {
            "chains": {
                k: {"in_bufs": [k + "_n2rec_buf"], "n_prn": 1}
                for k in ("gnss1_a", "gnss1_b")
            }
        },
        "gnss1_telem": {
            "chains": {
                k: {"in_buf": k + "_n2rec_buf", "n_prn": 1}
                for k in ("gnss1_a", "gnss1_b")
            }
        },
        "gnss1_a_n2rec_buf": {"kotekan_buffer": "standard"},
        "gnss1_b_n2rec_buf": {"kotekan_buffer": "standard"},
    }
    g.half_rec_buf_form(blocks, pres, 1)
    stride = g.record_stride(2)
    b_bytes = 4 * 1 * (stride + 2 * g.chan_floats())
    a_bytes = 4 * 3 * (stride + 1 * g.chan_floats())
    b_off = 128  # 16 + 48 * 2 = 112, up to 64
    a_off = -(-(b_off + b_bytes) // 64) * 64
    rows = {
        "gnss1_b": {
            "chain_id": 9,
            "n_prn": 1,
            "n_chan": 2,
            "offset": b_off,
            "bytes": b_bytes,
        },
        "gnss1_a": {
            "chain_id": 4,
            "n_prn": 3,
            "n_chan": 1,
            "offset": a_off,
            "bytes": a_bytes,
        },
    }
    bad = []
    if blocks.get("gnss1_rec_buf") != {
        "kotekan_buffer": "standard",
        "num_frames": g.HALF_REC_DEPTH,
        "frame_size": a_off + a_bytes,
        "peek_hold": True,
    }:
        bad.append("gnss1_rec_buf %s" % blocks.get("gnss1_rec_buf"))
    if any(k.endswith("_n2rec_buf") for k in blocks):
        bad.append("a chain's record buffer is left")
    for host, key, value in (
        ("gnss1_records", "out_buf", "gnss1_rec_buf"),
        ("gnss1_combine", "in_bufs", ["gnss1_rec_buf"]),
        ("gnss1_telem", "in_buf", "gnss1_rec_buf"),
    ):
        h = blocks[host]
        if h.get(key) != value:
            bad.append("%s %s %s" % (host, key, h.get(key)))
        for k, row in h["chains"].items():
            if key in row or row.get("rec_row") != rows[k]:
                bad.append("%s %s %s" % (host, k, row))
    check(not bad, "half_rec_buf_form: one record buffer, rows tiling it (%s)" % bad)


def test_rec_offsets_are_the_stages():
    """gnss_record_layout.rec_offsets tiles a frame as gnss::RecDir does: the directory's head,
    entry and wstart widths and REC_ROW_ALIGN are those of gnssRecRows.hpp and .cpp."""
    if kotekan_src.SRC is None:
        print("  [SKIP] record directory: no kotekan tree")
        return
    with open(kotekan_src.gnss_cpp("gnssRecRows.hpp")) as f:
        hpp = f.read()
    with open(kotekan_src.gnss_cpp("gnssRecRows.cpp")) as f:
        cpp = f.read()
    found = [
        re.search(r"constexpr size_t REC_ROW_ALIGN = (\d+);", hpp),
        re.search(r"constexpr size_t HEAD_BYTES = (\d+) \* sizeof\(int64_t\);", cpp),
        re.search(r"sizeof\(RecRow\) == (\d+) \* sizeof\(int64_t\)", cpp),
        re.search(
            r"return HEAD_BYTES \+ n \* \(sizeof\(RecRow\) \+ sizeof\(int64_t\)\);", cpp
        ),
    ]
    bad = [i for i, m in enumerate(found) if m is None]
    if not bad:
        align, head, entry = (int(m.group(1)) for m in found[:3])
        for row_bytes in ([4], [100, 8, 64], [1] * 17):
            want, at = [], 8 * head + len(row_bytes) * 8 * (entry + 1)
            for b in row_bytes:
                at = -(-at // align) * align
                want.append(at)
                at += b
            if g.rec_offsets(row_bytes) != (want, at):
                bad.append(row_bytes)
    check(
        not bad,
        "rec_offsets tiles a frame as gnss::RecDir does (patterns not found or rows "
        "differing: %s)" % bad,
    )


def test_half_rec_buf():
    """--half-rec-buf, on top of --record-host --combine-host --telem-pack-host, puts each half's
    records in gnss<g>_rec_buf and changes nothing else: each chain's rec_row holds what its
    record buffer held without the flag, and the hosts are those without it but for the buffer
    keys. Without the three host flags it is refused."""
    if kotekan_src.SRC is None:
        print("  [SKIP] node config: no kotekan tree to render the base from")
        return
    hosts = [
        "--fold-epl",
        "--gpu-rows",
        "--inject-host",
        "--record-host",
        "--combine-host",
        "--telem-pack-host",
    ]
    exc, plain = _lane_transfer_node(flags=hosts)
    exc_h, half = _lane_transfer_node(flags=hosts + ["--half-rec-buf"])
    check(
        exc is None and exc_h is None,
        "the node configs generate (%s, %s)" % (exc, exc_h),
    )
    if None in (plain, half):
        return
    bad = []
    for gpu in (0, 1):
        name = "gnss%d_rec_buf" % gpu
        rec, cmb, tel = (
            plain["gnss%d_%s" % (gpu, h)] for h in ("records", "combine", "telem")
        )
        rec_h, cmb_h, tel_h = (
            half["gnss%d_%s" % (gpu, h)] for h in ("records", "combine", "telem")
        )
        for k, row in rec["chains"].items():
            old = plain[row["out_buf"]]
            size = eval(old["frame_size"].replace("sizeof_float32", "4"))
            rr = rec_h["chains"][k]["rec_row"]
            if (
                rr["bytes"] != size
                or rr["n_prn"] != len(row["prns"])
                or rr["n_chan"] != len(row["channel_ids"])
                or rr["chain_id"] != row["gnss_row"]["chain_id"]
                or cmb_h["chains"][k]["rec_row"] != rr
                or tel_h["chains"][k]["rec_row"] != rr
                or old.get("numa_node") != half[name].get("numa_node")
            ):
                bad.append("%s %s %s" % (name, k, rr))
        for host, h_, key in (
            (rec, rec_h, "out_buf"),
            (cmb, cmb_h, "in_bufs"),
            (tel, tel_h, "in_buf"),
        ):
            want = copy.deepcopy(host)
            for row in want["chains"].values():
                del row[key]
            got = copy.deepcopy(h_)
            del got[key]
            for row in got["chains"].values():
                del row["rec_row"]
            if got != want:
                bad.append("gnss%d host %s" % (gpu, key))
        # In gnss_rows order, tiling the frame.
        by_row = sorted(rec_h["chains"].values(), key=lambda r: r["gnss_row"]["row"])
        offs, frame = g.rec_offsets([r["rec_row"]["bytes"] for r in by_row])
        if (
            [r["rec_row"]["offset"] for r in by_row] != offs
            or half[name]["frame_size"] != frame
            or half[name]["num_frames"] != g.HALF_REC_DEPTH
            or not half[name].get("peek_hold")
            or "metadata_pool" in half[name]
        ):
            bad.append("%s %s" % (name, half[name]))
    others = {
        k: v
        for k, v in plain.items()
        if not re.fullmatch(r"gnss\d(_\w+_n2rec_buf|_records|_combine|_telem)", k)
    }
    if {
        k: v
        for k, v in half.items()
        if not re.fullmatch(r"gnss\d(_rec_buf|_records|_combine|_telem)", k)
    } != others:
        bad.append("blocks outside the records' buffers and hosts")
    check(
        not bad,
        "one record buffer per half, each row's rec_row its old buffer, nothing else (%s)"
        % bad[:4],
    )
    for missing in ("--record-host", "--combine-host", "--telem-pack-host"):
        exc, _ = _lane_transfer_node(
            flags=[f for f in hosts if f != missing] + ["--half-rec-buf"]
        )
        check(
            exc is not None and "--half-rec-buf requires" in exc,
            "--half-rec-buf without %s is refused (%r)" % (missing, exc),
        )


def test_paths_in_the_kotekan_tree():
    """A recipe records a file in the kotekan tree relative to that tree, wherever the tree
    is, and a relative input not there from the cwd is looked for in it."""
    saved = g.kotekan_src.SRC
    with tempfile.TemporaryDirectory() as d:
        kot = os.path.realpath(d)
        os.makedirs(os.path.join(kot, "config", "chord"))
        open(os.path.join(kot, "config", "chord", "only_here.j2"), "w").close()
        try:
            g.kotekan_src.SRC = kot
            j2 = os.path.join(kot, "config", "chord", "pathfinder.j2")
            check(
                g._rel(j2) == "config/chord/pathfinder.j2",
                "_rel: a file in a separate kotekan tree is relative to it",
            )
            check(
                g._rel(GEN) == "config/gen_chord_gnss_config.py",
                "_rel: a file in this repo is still relative to the repo",
            )
            outside = os.path.join(os.path.dirname(kot), "elsewhere.j2")
            check(g._rel(outside) == outside, "_rel: a file in neither stays absolute")
            g.kotekan_src.SRC = os.path.join(ROOT, "kotekan")
            check(
                g._rel(os.path.join(ROOT, "kotekan", "config", "x.j2"))
                == "config/x.j2",
                "_rel: a kotekan submodule inside the repo wins over the repo",
            )
            g.kotekan_src.SRC = kot
            rel = "config/chord/only_here.j2"
            check(
                g._kotekan_input(rel) == os.path.join(kot, rel),
                "--base: relative and not here, found in the kotekan tree",
            )
            check(
                g._kotekan_input("config/chord/no_such.j2")
                == "config/chord/no_such.j2",
                "--base: in neither place, left as given",
            )
            check(g._kotekan_input(GEN) == GEN, "--base: absolute, left as given")
        finally:
            g.kotekan_src.SRC = saved


def test_aggregator_feed_ports():
    cfg = node_cfg()
    # cx19 (combs 4, 14) holds 6020 on GPU 0 only; cx27 (combs 0, 8) holds 6016 and 6024.
    want = {6016, 6020, 6024}
    real = g.covering_channels
    g.covering_channels = lambda chans, *a, **k: [c[0] for c in chans if c[0] in want]
    try:
        args = argparse.Namespace(
            aggregator_cores="0,1,2,3,4,5",
            search_port_base=11040,
            aggregator_extra_search=None,
            aggregator_nh_sync=[],
            cuda_acquire=False,
        )
        out, feeds, _ = g.build_aggregator_instance(cfg, ["cx19", "cx27"], args, 12050)
        out2, feeds2, _ = g.build_aggregator_instance(
            cfg, ["cx19:11040", "cx27:11046"], args, 12050
        )
    finally:
        g.covering_channels = real
    ports = [out["agg%d_recv" % i]["listen_port"] for i in range(len(feeds))]
    check(
        ports == [11040, 11042, 11043],
        "a node missing a GPU leaves its port unused, later nodes keep base+2k+g (got %s)"
        % ports,
    )
    ports2 = [out2["agg%d_recv" % i]["listen_port"] for i in range(len(feeds2))]
    check(
        ports2 == [11040, 11046, 11047],
        "NODE:BASE puts that node's GPU g on BASE + g, whatever its position (got %s)"
        % ports2,
    )
    try:
        g.aggregator_node("cx19:x", 11040)
        check(False, "a malformed NODE:BASE is refused")
    except SystemExit as e:
        check("NODE:PORT_BASE" in str(e), "a malformed NODE:BASE is refused")


def test_aggregator_spds():
    cfg = node_cfg()
    args = argparse.Namespace(
        aggregator_cores="0,1,2,3,4,5",
        search_port_base=11040,
        aggregator_extra_search=None,
        aggregator_nh_sync=[],
        cuda_acquire=False,
    )
    out, _, _ = g.build_aggregator_instance(cfg, ["cx19"], args, 12050, spds=4096)
    check(
        out["samples_per_data_set"] == 4096,
        "aggregator takes samples_per_data_set from the base",
    )
    with open(os.path.join(ROOT, BASE)) as fh:
        base = json.load(fh)
    base["samples_per_data_set"] = 4096
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "base.json")
        with open(path, "w") as fh:
            json.dump(base, fh)
        rc, out, _ = run_gen(
            "--base",
            path,
            "--node",
            "cx19",
            "--aggregator-instance",
            "cx19",
            "cx27",
            "--aggregator-cores",
            "0,1,2,3,4,5",
        )
    spds = yaml.safe_load(out)["samples_per_data_set"] if rc == 0 else None
    check(spds == 4096, "--aggregator-instance takes --base's samples_per_data_set")


def test_frame0_nano_matches_fleet():
    ns = 1_700_000_000_123_456_789
    argv = [
        "--base",
        BASE,
        "--node",
        "cx19",
        "--gather-instance",
        "--rest-port",
        "12051",
        "--gather-cores",
        "0",
        "--frame0-nano",
        str(ns),
    ]
    with fleet(FakeFleet(ns)) as f:
        exc, out, _ = run_main(argv)
    check(exc is None, "--frame0-nano that the fleet serves is accepted (%s)" % exc)
    check(
        f.urls and all(":12048/" in u for u in f.urls),
        "an instance run asks the nodes on runtime.rest_port, not its own (asked %s)"
        % sorted({u.split("/")[2] for u in f.urls}),
    )
    with fleet(FakeFleet(ns + 10 ** 9)):
        exc, _, _ = run_main(argv)
    check(
        exc is not None and "--frame0-nano" in exc,
        "--frame0-nano 1 s off the fleet's is refused, naming the flag",
    )


def test_check_frame0():
    cfg = node_cfg()
    cfg["fengine"].pop("frame0_utc", None)
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        g.check_frame0(cfg, instance_args(), None)
    check("WARNING" not in err.getvalue(), "check_frame0: no pin, no warning")
    cfg["fengine"]["frame0_utc"] = 1.7e9
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        g.check_frame0(cfg, instance_args(), None)
    check(
        "unverified" in err.getvalue(),
        "check_frame0: an unconfirmed node-file pin warns",
    )
    try:
        g.check_frame0(cfg, instance_args(), 1.7e9 + 5.0)
        check(False, "check_frame0: a node-file pin 5 s off the fleet's is refused")
    except SystemExit as e:
        check(
            "sed -i" in str(e.code),
            "check_frame0: a node-file pin 5 s off the fleet's is refused",
        )


def test_probe_ports():
    # Two stock reference hosts whatever the fleet list holds today.
    cfg = node_cfg()
    real_refs = g.stock_reference_hosts
    g.stock_reference_hosts = lambda cfg: ["cx47", "cx52"]
    try:
        _probe_ports(cfg)
    finally:
        g.stock_reference_hosts = real_refs


def _probe_ports(cfg):
    with fleet(FakeFleet()) as f:
        g.live_eop_table(cfg, instance_args(rest_port=12049), timeout=0.01)
    hosts = {u.split("/")[2] for u in f.urls}
    check(
        "cx19:12049" in hosts, "node config: our nodes asked for EOP on its --rest-port"
    )
    check(
        "cx47:12048" in hosts and "cx52:12048" in hosts,
        "node config: the stock reference nodes asked for EOP on 12048 (asked %s)"
        % sorted(hosts),
    )
    check(
        not any(h.startswith("bringup_order") for h in hosts),
        "bringup_order is not probed as a host",
    )
    with fleet(FakeFleet()) as f:
        g.live_bad_inputs(cfg, timeout=0.01)
    hosts = sorted({u.split("/")[2] for u in f.urls})
    check(
        hosts == ["cx47:12048", "cx52:12048"],
        "bad inputs asked of the stock nodes on 12048 (asked %s)" % hosts,
    )


def test_node_names():
    rc, _, err = run_gen("--base", BASE, "--node", "bringup_order", "--gather-instance")
    check(
        rc != 0 and "unknown node bringup_order" in err,
        "--node bringup_order is refused as an unknown node",
    )
    names = g.node_names(node_cfg())
    check("bringup_order" not in names and "cx19" in names, "node_names: hosts only")


def test_live_ranges_pol_mirror():
    def refused(ranges):
        try:
            g.live_element_ranges({"live_element_ranges": ranges})
        except SystemExit:
            return True
        return False

    check(not refused([[0, 15], [64, 79]]), "32 elements, one range per pol: accepted")
    check(not refused([[0, 47], [64, 111]]), "96 elements, one range per pol: accepted")
    check(
        not refused([[0, 63], [64, 127]]), "128 elements, one range per pol: accepted"
    )
    check(refused([[0, 31], [64, 79]]), "48 elements (unequal pol halves): refused")
    check(refused([[0, 15], [16, 31]]), "two pol-0 ranges: refused")
    check(refused([[0, 63]]), "a single range: refused")
    check(refused([[0, 79], [64, 143]]), "a range past the pol boundary: refused")


def test_load_summary():
    cfg = {
        "runtime": {
            "cpu_affinity": [1, 2, 3],
            "cpu_affinity_gpu0": list(range(10, 20)),
            "cpu_affinity_gpu1": list(range(20, 30)),
        }
    }
    out = {
        "gnss0_a": {"kotekan_stage": "A", "cpu_affinity": [10]},
        "gnss0_b": {"kotekan_stage": "B", "cpu_affinity": [10]},
        "gnss1_c": {"kotekan_stage": "C", "cpu_affinity": [20]},
    }
    s = g.load_summary(out, cfg, [0, 1])
    check(
        s.endswith("(pool of 20)"), "load summary sizes the per-GPU pools (got %r)" % s
    )
    check(s.startswith("core 10: 2 stages"), "load summary leads with the busiest core")


def production_cores():
    """Every logical cpu production's template pins (pathfinder.j2): the numa_halves entries,
    the DPDK lcores and the instance's root cpu_affinity, and the DPDK lcores' HT siblings."""
    src = open(kotekan_src.src("config", "chord", "pathfinder.j2")).read()
    halves = ast.literal_eval(
        re.search(r"\{% set numa_halves = (\[.*?\]) %\}", src, re.S).group(1)
    )
    cores = set()
    for h in halves:
        for k, v in h.items():
            if k.endswith("_cpu"):
                cores.add(v)
            elif k.endswith("_cpus"):
                cores.update(v)
    lcores = [
        int(c)
        for c in re.search(r"lcore_cpu_map: \[([0-9, ]+)\]", src).group(1).split(",")
    ]
    cores.update(lcores)
    cores.add(int(re.search(r"main_lcore_cpu: (\d+)", src).group(1)))
    root = re.search(r"^cpu_affinity: \[([0-9, ]+)\]", src, re.M).group(1)
    cores.update(int(c) for c in root.split(","))
    return cores, {c + 32 for c in lcores}


def test_core_pools_clear_production():
    """The GNSS pools and the node's REST cores never share a logical cpu with production, and
    each GPU pool sits on its GPU's NUMA node with a length coprime to dual_core's stride."""
    if kotekan_src.SRC is None:
        print("  [SKIP] core pools: no kotekan tree holding production's pathfinder.j2")
        return
    prod, dpdk_sib = production_cores()
    rt = node_cfg()["runtime"]
    numa = {
        0: set(range(0, 16)) | set(range(32, 48)),
        1: set(range(16, 32)) | set(range(48, 64)),
    }
    for gpu in (0, 1):
        pool = rt["cpu_affinity_gpu%d" % gpu]
        check(not set(pool) - numa[gpu], "GPU%d pool is on NUMA node %d" % (gpu, gpu))
        check(
            len(pool) % 3 != 0,
            "GPU%d pool length %d is coprime to 3" % (gpu, len(pool)),
        )
    for key in ("cpu_affinity_gpu0", "cpu_affinity_gpu1", "cpu_affinity"):
        clash = sorted(set(rt[key]) & (prod | dpdk_sib))
        check(
            not clash,
            "%s clears production's cores (shared: %s)" % (key, clash or "none"),
        )


def test_bad_inputs_reach_the_gnss_branch():
    """bffs's flagged inputs leave the GNSS branch's static lists: the projection stations, the
    channel-noise inputs and the fleet reference's entries (zeroed, length kept); one fetch per
    run, kept on args."""
    block = {"bad_inputs": [5, 69, 120], "start_time": 1.0, "update_id": "t"}
    real = (g.choco_bad_inputs, g.live_bad_inputs, g.gnss_arraymap.manual_bad_inputs)
    calls = []
    g.choco_bad_inputs = lambda *a, **k: (calls.append(1), (dict(block), "stub"))[1]
    g.live_bad_inputs = lambda *a, **k: None
    g.gnss_arraymap.manual_bad_inputs = lambda *a, **k: set()
    try:
        args = argparse.Namespace()
        bad = g.bad_input_set(_ARR128, args)
        g.bad_input_set(_ARR128, args)
        check(
            bad == {5, 69, 120} and len(calls) == 1, "one fetch per run, kept on args"
        )
        st = g.project_stations("0-6,8-127", bad)
        check(
            st == sorted((set(range(0, 7)) | set(range(8, 128))) - bad),
            "flagged inputs leave the projection stations (%d left)" % len(st),
        )
        d = tempfile.mkdtemp()
        try:
            snap = os.path.join(d, "ref.json")
            with open(snap, "w") as fh:
                json.dump(
                    {"epoch": "E", "bands": {"l5": {"ref": [[0.1, 0.2]] * 128}}}, fh
                )
            a = argparse.Namespace(
                elem_shared_ref_mode="live", elem_sum_shared=True, elem_shared_ref=snap
            )
            keys = g.elem_shared_ref_keys(
                a, "l5", {"elem_positions_epoch": "E"}, 128, bad
            )
            ref = keys["elem_sum_shared_ref"]
            zeros = {
                e for e in range(128) if ref[2 * e] == 0.0 and ref[2 * e + 1] == 0.0
            }
            check(
                len(ref) == 256 and zeros == bad and ref[0] == 0.1,
                "flagged entries of the fleet reference are zero, the rest kept (%s)"
                % sorted(zeros),
            )
        finally:
            shutil.rmtree(d)
        a2 = argparse.Namespace()
        g.choco_bad_inputs = lambda *a, **k: None
        check(g.bad_input_set(_ARR128, a2) == set(), "no source: nothing excluded")
    finally:
        g.choco_bad_inputs, g.live_bad_inputs, g.gnss_arraymap.manual_bad_inputs = real


def test_search_tap_follows_the_reference_element():
    """The acquisition search taps the reference element: one knob, so the search (which
    bootstraps every chain's receiver clock) never sits on a different, possibly dark, feed
    from the one the record headers start from (11-18: element 0 dark, the whole fleet blind)."""
    cfg = node_cfg()
    real = g.rf_monitor_channels
    g.rf_monitor_channels = lambda *a, **k: []
    try:
        got = {}
        for ref in (0, 40):
            blocks = g.build_search_leg(
                cfg,
                "cx19",
                0,
                [325, 326],
                argparse.Namespace(
                    reference_element=ref,
                    rf_stats_period_s=10.0,
                    search_host="10.0.0.1",
                    search_port_base=11040,
                ),
            )[0]
            got[ref] = blocks["gnss0_srch_tap"]["element_offset"]
    finally:
        g.rf_monitor_channels = real
    elem0 = g.live_element_ranges(cfg["array"])[0][0]
    check(
        got == {0: elem0, 40: elem0 + 40},
        "the search tap's element is the reference element (got %s)" % got,
    )


def test_reference_element_must_sit_on_element_0s_dish():
    """Steering refers every element's delay to the reference element, so one on another dish than
    element 0's moves every record off the geometry the fleet and the broker use (11-18: element 40, dish
    E05, 42 m out, cost the 10.23 Mcps chains most of their prompt). Refused at generation."""
    arr = node_cfg()["array"]
    n = g.live_element_count(arr)
    ok = g.elem_steer_keys(
        argparse.Namespace(
            elem_positions_file=None, elem_steer_sign=1.0, reference_element=0
        ),
        arr,
        n,
    )
    check(len(ok["elem_positions_enu"]) == 3 * n, "reference element 0 is accepted")
    try:
        g.elem_steer_keys(
            argparse.Namespace(
                elem_positions_file=None, elem_steer_sign=1.0, reference_element=40
            ),
            arr,
            n,
        )
        check(False, "reference element 40 (E05, 42 m out) is refused")
    except SystemExit as e:
        check(
            "from element 0's dish" in str(e) and "LIVE" in str(e),
            "reference element 40 (E05, 42 m out) is refused, saying how to move it live (%s)"
            % str(e)[:90],
        )


_ARR128 = {"array": {"live_element_ranges": [[0, 63], [64, 127]]}}


def test_bad_inputs_from_file_and_outage_guard():
    """--bad-inputs-from takes the block from a file (gen_fleet --check passes the one the
    config on disk carries) without asking bffs; the recipe header leaves it out; and a list
    flagging more than half the inputs (no data, not bad feeds) refuses the generation rather
    than empty the GNSS branch's element lists."""
    real = (g.choco_bad_inputs, g.live_bad_inputs, g.gnss_arraymap.manual_bad_inputs)
    g.choco_bad_inputs = lambda *a, **k: check(
        False, "bffs asked despite --bad-inputs-from"
    )
    g.live_bad_inputs = lambda *a, **k: None
    g.gnss_arraymap.manual_bad_inputs = lambda *a, **k: set()
    d = tempfile.mkdtemp()
    try:
        path = os.path.join(d, "bi.json")
        with open(path, "w") as fh:
            json.dump(
                {"bad_inputs": [3, 70], "start_time": 1.0, "update_id": "disk"}, fh
            )
        a = argparse.Namespace(bad_inputs_from=path)
        check(g.bad_input_set(_ARR128, a) == {3, 70}, "the block comes from the file")
        check(g.bad_input_block(_ARR128, a)[1] == path, "its source is the file")
        rec = "\n".join(
            g.recipe_lines(["--node", "cx19", "--bad-inputs-from", path, "--out", "x"])
        )
        check(
            "--bad-inputs-from" not in rec and path not in rec and "--node cx19" in rec,
            "the recipe header leaves --bad-inputs-from out (%s)" % rec,
        )
        with open(path, "w") as fh:
            json.dump({"bad_inputs": list(range(65)), "update_id": "outage"}, fh)
        try:
            g.bad_input_set(_ARR128, argparse.Namespace(bad_inputs_from=path))
            check(False, "65 of 128 flagged was applied")
        except SystemExit as e:
            check(
                "outage" in str(e) and "65 of 128" in str(e),
                "an outage list refuses: %s" % e,
            )
        with open(path, "w") as fh:
            json.dump({"bad_inputs": list(range(64)), "update_id": "half"}, fh)
        check(
            len(g.bad_input_set(_ARR128, argparse.Namespace(bad_inputs_from=path)))
            == 64,
            "exactly half is still applied",
        )
        with open(path, "w") as fh:
            json.dump({"not": "a block"}, fh)
        try:
            g.bad_input_set(_ARR128, argparse.Namespace(bad_inputs_from=path))
            check(False, "a file without bad_inputs was accepted")
        except SystemExit as e:
            check("not a bad-input block" in str(e), "a malformed file is refused")
    finally:
        shutil.rmtree(d)
        g.choco_bad_inputs, g.live_bad_inputs, g.gnss_arraymap.manual_bad_inputs = real


_LIVE_NAMES = (
    "choco_eop_table",
    "live_eop_table",
    "choco_bad_inputs",
    "live_bad_inputs",
    "live_frame0_utc",
)


@contextlib.contextmanager
def stubbed(mask, **stubs):
    """The live reads stubbed (None unless given in stubs) and config/gnss_bad_inputs.json
    read as `mask`."""
    real = {n: getattr(g, n) for n in _LIVE_NAMES}
    real_mask = g.gnss_arraymap.manual_bad_inputs
    for n in _LIVE_NAMES:
        setattr(g, n, stubs.get(n, lambda *a, **k: None))
    g.gnss_arraymap.manual_bad_inputs = lambda *a, **k: set(mask)
    try:
        yield
    finally:
        for n, f in real.items():
            setattr(g, n, f)
        g.gnss_arraymap.manual_bad_inputs = real_mask


_HY = set(range(120, 128))


def test_manual_mask_joins_bffs():
    """config/gnss_bad_inputs.json's inputs leave the GNSS branch's lists with bffs's: it
    applies when no bffs source answers, and the outage guard counts bffs's list only."""
    block = {"bad_inputs": [5, 69], "start_time": 1.0, "update_id": "t"}
    with stubbed(_HY, choco_bad_inputs=lambda *a, **k: (dict(block), "stub")):
        check(
            g.bad_input_set(_ARR128, argparse.Namespace()) == {5, 69} | _HY,
            "the mask joins bffs's list",
        )
    with stubbed(_HY):
        check(
            g.bad_input_set(_ARR128, argparse.Namespace()) == _HY,
            "no bffs source: the mask still applies",
        )
    d = tempfile.mkdtemp()
    try:
        path = os.path.join(d, "bi.json")
        for n, ok in ((64, True), (65, False)):
            with open(path, "w") as fh:
                json.dump({"bad_inputs": list(range(n)), "update_id": "u"}, fh)
            try:
                with stubbed(_HY):
                    got = g.bad_input_set(
                        _ARR128, argparse.Namespace(bad_inputs_from=path)
                    )
                check(
                    ok and len(got) == n + 8, "%d from bffs + 8 masked is applied" % n
                )
            except SystemExit as e:
                check(not ok, "%d from bffs + 8 masked refused: %s" % (n, e))
    finally:
        shutil.rmtree(d)


def test_manual_mask_reaches_the_node_config():
    """One node config with the mask and a bffs block: the stations, the channel-noise inputs
    and the shared ref's zeros leave out both; updatable_config/bad_inputs, the science mask
    bffs owns, carries bffs's list only."""
    if kotekan_src.SRC is None:
        print("  [SKIP] node config: no kotekan tree to render the base from")
        return
    sys.path.insert(0, os.path.join(ROOT, "python", "scripts", "gnss"))
    import gnss_arraymap

    key = gnss_arraymap.at(time.time()).key()
    d = tempfile.mkdtemp()
    try:
        bi = os.path.join(d, "bi.json")
        with open(bi, "w") as fh:
            json.dump({"bad_inputs": [5, 69], "start_time": 1.0, "update_id": "t"}, fh)
        ref = os.path.join(d, "ref.json")
        with open(ref, "w") as fh:
            json.dump({"epoch": key, "bands": {"l5": {"ref": [[0.1, 0.2]] * 128}}}, fh)
        argv = [
            "--base",
            kotekan_src.src("config", "chord/pathfinder.j2"),
            "--node",
            "cx51",
            "--telem-host",
            "gnss",
            "--cube-host",
            "cf06",
            "--bad-inputs-from",
            bi,
            "--n2-project",
            "live",
            "--n2-project-stations",
            "0-6,8-127",
            "--rfi-excision-exempt-freq-ids",
            "5971-6076",
            "--n2-project-live-freq-ids",
            "exempt",
            "--n2-project-source",
            "lanes+residual",
            "--elem-dir-publish",
            "all",
            "--elem-dir-hold-s",
            "300",
            "--elem-dir-hold-coh-min",
            "0.25",
            "--elem-dir-hold-frac",
            "0.8",
            "--elem-dir-capture-cos2",
            "0.4",
            "--elem-dir-capture-gain",
            "2.0",
            "--elem-dir-coh-min",
            "0.08",
            "--elem-sum-shared",
            "--elem-shared-ref",
            ref,
            "--elem-shared-ref-mode",
            "live",
            "--fleet-lanes",
            "--lane-resteer",
            "--lane-rank-min-rel",
            "10",
            "--n2-project-eigen-channels",
            "5971-5980,6000",
            "--beam-dump-freq-ids",
            "6122-6185,6395-6594",
            "--track-beam-freq-ids",
            "6144-6164",
            "--extra-signal",
            spec("GW_1202"),
            "--dtv-subtract-freq-ids",
            "2720-2735",
            "--lane-dump-period-s",
            "2",
        ]
        with stubbed(_HY):
            exc, out, err = run_main(argv)
    finally:
        shutil.rmtree(d)
    check(exc is None, "the node config generates (%s)" % exc)
    if exc is not None:
        return
    cfg = yaml.safe_load(out)
    out_set = {5, 69} | _HY
    st = cfg["gnss_n2_project"]["proj_0"]["stations"]
    check(
        st == sorted(set(range(128)) - {7} - out_set),
        "the stations leave out bffs's and the mask's inputs (%d)" % len(st),
    )
    asm = cfg["gnss0_gps_l5_n2assemble"]
    proj = cfg["gnss_n2_project"]["proj_0"]
    check(
        "gnss0_n2assemble" not in cfg
        and cfg["gnss0_gw_1202_n2combine"]["in_bufs"] == ["gnss0_gw_1202_n2rec_buf"]
        and all(
            c["seed_endpoint"] == "/gnss0_%s_inject/set_seeds" % ch
            for c, ch in zip(
                [
                    c
                    for c in cfg["gnss0_n2dual"]["commands"]
                    if c["name"] == "cudaGnssInject"
                ],
                ("gps_l5", "gw_1202"),
            )
        ),
        "every chain's stages carry its broker key, the primary's (gps_l5) included",
    )
    check(
        asm["elem_proj_sys"] == "G"
        and cfg["gnss0_gw_1202_n2assemble"]["elem_proj_sys"] == "G",
        "elem_proj_sys: G for GPS L5 and GuoWang",
    )
    check(
        proj.get("fleet_lanes") is True
        and proj.get("elem_positions_enu") == asm["elem_positions_enu"]
        and proj.get("elem_steer_sign") == asm["elem_steer_sign"]
        and len(proj["elem_positions_enu"]) == 3 * len(proj["tracker_stations"]),
        "--fleet-lanes: the stage carries the assemblers' positions and sign",
    )
    check(
        proj.get("lane_resteer") is True, "--lane-resteer: the stage turns fast lanes"
    )
    check(
        proj.get("lane_rank_min_rel") == 10.0,
        "--lane-rank-min-rel: the stage ranks lanes on a bright mode",
    )
    check(
        proj.get("eigen_channels") == "list"
        and proj.get("eigen_freq_ids") == list(range(5971, 5981)) + [6000],
        "--n2-project-eigen-channels ranges: the stage gets the list",
    )
    check(
        asm.get("elem_dir_publish") == "all"
        and asm.get("elem_dir_hold_s") == 300.0
        and asm.get("elem_dir_hold_coh_min") == 0.25
        and asm.get("elem_dir_hold_frac") == 0.8
        and asm.get("elem_dir_capture_cos2") == 0.4
        and asm.get("elem_dir_capture_gain") == 2.0
        and asm.get("elem_dir_coh_min") == 0.08,
        "--elem-dir-hold-s / -hold-coh-min / -hold-frac / -capture-cos2 / -coh-min: the "
        "assemblers hold a lane 300 s from a mean of coherence >= 0.25 within 0.8 of the "
        "slot's best, call it captured below cos^2 0.4, and publish live from 0.08",
    )
    for g in (0, 1):
        p = cfg["gnss_n2_project"]["proj_%d" % g]
        n = len(p["stations"])
        n_ch = len(
            [f for f in p["live_freq_ids"] if f % 16 == p["live_freq_ids"][0] % 16]
        )
        raw = cfg.get(p.get("lane_dump_buf"), {})
        gate = cfg.get("gnss%d_lanedump_gate" % g, {})
        sink = cfg.get("gnss%d_lanedump_sink" % g, {})
        check(
            p.get("lane_dump_period_s") == 2.0
            and p.get("lane_dump_max_cand") == 96
            and raw.get("frame_size", 0)
            >= 64 + (64 + 4 * n * (n + 1) + 96 * (160 + 8 * n))
            and (raw.get("frame_size", 0) - 64)
            % (64 + 4 * n * (n + 1) + 96 * (160 + 8 * n))
            == 0
            and gate.get("in_bufs") == [p["lane_dump_buf"]]
            and sink.get("in_buf") == gate.get("out_bufs", [None])[0]
            and sink.get("base_dir", "").endswith("/lanedump"),
            "--lane-dump-period-s: gpu%d's GnssN2Project writes lane_dump_buf, a whole number "
            "of channel slots, through a FrameWindowGate into a rawFileWrite (%d channels)"
            % (g, n_ch),
        )
    bd = [
        c
        for c in cfg["gnss0_n2dual"]["commands"]
        if c.get("name") == "cudaGnssBeamDump" and not c.get("beam_lane_owner")
    ]
    check(
        len(bd) == 1
        and bd[0].get("voltage_name") == "voltage"
        and bd[0]["beam_freq_ids"]
        and all(
            f % 16 == bd[0]["beam_freq_ids"][0] % 16 for f in bd[0]["beam_freq_ids"]
        )
        and bd[0].get("beam_eig_mode") == "gated"
        and bd[0].get("beam_eig_gate") == "/gnss0_beamdump_gate",
        "--beam-dump-freq-ids: one cudaGnssBeamDump per GPU on its mod-16 share, reading "
        "`voltage` (cx51 refused the config without voltage_name, 11-02), its eigen beam "
        "gated on gnss0_beamdump_gate",
    )
    from gen_chord_gnss_config import beam_dump_frame_bytes  # g is a loop variable here

    tb = [
        (gpu, c)
        for gpu in (0, 1)
        for c in cfg["gnss%d_n2dual" % gpu]["commands"]
        if c.get("name") == "cudaGnssBeamDump" and c.get("beam_lane_owner")
    ]
    check(
        len(tb) >= 1
        and all(
            c["beam_lane_owner"] == "/gnss%d_gw_1202_n2assemble" % gpu
            and c["beam_targets"] == 2
            and c["beam_name"] == "gnss%d_trackbeam" % gpu
            and c["elem_positions_enu"]
            == cfg["gnss%d_gw_1202_n2assemble" % gpu]["elem_positions_enu"]
            and all(6144 <= f <= 6164 for f in c["beam_freq_ids"])
            and cfg["gnss%d_trackbeam_gate" % gpu]["in_bufs"]
            == ["gnss%d_trackbeam_buf" % gpu]
            and cfg["gnss%d_trackbeam_sink" % gpu]["in_buf"]
            == "gnss%d_trackbeam_gated_buf" % gpu
            and cfg["gnss%d_trackbeam_sink" % gpu]["base_dir"].endswith("/trackbeam")
            and cfg["gnss%d_trackbeam_buf" % gpu]["frame_size"]
            == beam_dump_frame_bytes(len(c["beam_freq_ids"]), 8192, 2)
            and c["beam_eig_mode"] == "gated"
            and c["beam_eig_gate"] == "/gnss%d_trackbeam_gate" % gpu
            for gpu, c in tb
        ),
        "--track-beam-freq-ids: a second cudaGnssBeamDump on each GPU holding a 6144-6164 "
        "channel, steered by the gw_1202 assembler's lanes with its positions, gated and "
        "written under trackbeam (%d GPUs)" % len(tb),
    )
    for g in (0, 1):
        sv = cfg["run_send_voltage"]["gpu_%d" % g]
        names = [c.get("name") for c in sv["commands"]]
        dtv = [c for c in sv["commands"] if c.get("name") == "cudaDtvSubtract"]
        base = int(sv.get("cuda_stream_base", 0))
        sync = [c for c in sv["commands"] if c.get("name") == "cudaSyncStream"]
        copy = sv["commands"][0]
        check(
            names
            == [
                "cudaCopyToRingbuffer",
                "cudaSyncStream",
                "cudaDtvSubtract",
                "cudaSyncStream",
                "cudaOutputData",
            ]
            and len(dtv[0]["dtv_freq_ids"]) == 1
            and 2720 <= dtv[0]["dtv_freq_ids"][0] <= 2735
            and all(
                dtv[0][k] == copy[k]
                for k in (
                    "input_size",
                    "ring_buffer_size",
                    "signal_buf",
                    "gpu_mem_output",
                )
            )
            and dtv[0]["gpu_mem_output"] == "voltage_buffer"
            and dtv[0]["cuda_stream"] == 9
            and sync[0]["cuda_stream"] == 9
            and sync[0]["source_cuda_streams"] == [3 * base]
            and sync[1]["cuda_stream"] == 3 * base + 1
            and sync[1]["source_cuda_streams"] == [9]
            and sv["num_cuda_streams"] == 10
            and sv["out_buffers"]["host_gnss_dtv"] == "gnss%d_dtv_buf" % g
            and cfg["gnss%d_dtvdump_gate" % g]["in_bufs"] == ["gnss%d_dtv_buf" % g]
            and cfg["gnss%d_dtvdump_sink" % g]["in_buf"] == "gnss%d_dtvdump_buf" % g,
            "--dtv-subtract-freq-ids: gpu%d's ring copy-in is followed by cudaDtvSubtract on "
            "stream 9 (after a sync on the copy-in stream) on its one channel of the range, "
            "its output copied out after a sync on stream 9, gated and written" % g,
        )
    check(
        not any(
            2720 <= f <= 2735 for f in cfg["gnss_n2_project"]["proj_0"]["live_freq_ids"]
        ),
        "--dtv-subtract-freq-ids leaves the GNSS N2 projection's live channels alone",
    )
    check(
        asm["chan_noise_norm_elems"] == sorted(set(range(128)) - out_set),
        "the channel-noise inputs leave them out",
    )
    r = asm["elem_sum_shared_ref"]
    check(
        {e for e in range(128) if r[2 * e] == r[2 * e + 1] == 0.0} == out_set,
        "the shared ref's entries for them are zero",
    )
    check(
        cfg["updatable_config"]["bad_inputs"]["bad_inputs"] == [5, 69],
        "updatable_config/bad_inputs is bffs's list, without the mask",
    )
    check(
        "1 tracker elements are outside" in err, "the tracker warning counts only B04X",
    )


def _lane_transfer_node(
    *transfers, signals=None, exempt="5940-6076", flags=(),
):
    """One node config (cx51) with these chains beside GPS L5 (default SBAS L5 and Galileo E6),
    lanes published, the given --lane-transfer specs and any other flags: (SystemExit message or
    None, parsed config)."""
    argv = [
        "--base",
        kotekan_src.src("config", "chord/pathfinder.j2"),
        "--node",
        "cx51",
        "--telem-host",
        "gnss",
        "--cube-host",
        "cf06",
        "--n2-project",
        "live",
        "--rfi-excision-exempt-freq-ids",
        exempt,
        "--n2-project-live-freq-ids",
        "exempt",
        "--n2-project-source",
        "lanes+residual",
        "--elem-dir-publish",
        "all",
    ]
    for e in signals or (spec("SBAS_L5_I_MC"), spec("GAL_E6_C_CS")):
        argv += ["--extra-signal", e]
    for t in transfers:
        argv += ["--lane-transfer", t]
    argv += list(flags)
    with stubbed(set()):
        exc, out, _ = run_main(argv)
    return exc, (yaml.safe_load(out) if exc is None else None)


def test_chain_names_and_lane_transfer():
    """Every chain's stages are named by its broker key, and --lane-transfer names the chain the
    same way: gps_l5 reaches the GPS L5 assembler and not SBAS L5's (both on L5's carrier), and
    a spec naming no chain of the config is refused."""
    if kotekan_src.SRC is None:
        print("  [SKIP] node config: no kotekan tree to render the base from")
        return
    exc, cfg = _lane_transfer_node("gps_l5:1160.0-1166.2")
    check(exc is None, "the node config generates (%s)" % exc)
    if exc is not None:
        return
    for g_ in (0, 1):
        names = {"gps_l5", "sbas_l5", "gal_e6"}
        check(
            all("gnss%d_%s_n2assemble" % (g_, c) in cfg for c in names)
            and not any(
                re.fullmatch(
                    r"gnss%d_(n2assemble|n2combine|telem_pack|cube_send)" % g_, k
                )
                for k in cfg
            ),
            "gpu%d: gnss%d_<chain>_n2assemble for gps_l5, sbas_l5 and gal_e6, none untagged"
            % (g_, g_),
        )
        gps = cfg["gnss%d_gps_l5_n2assemble" % g_]
        sbas = cfg["gnss%d_sbas_l5_n2assemble" % g_]
        off = node_cfg()["nodes"]["cx51"]["gpu_offsets_mod16"][g_]
        got = gps.get("lane_transfer_freq_ids", [])
        check(
            got
            and all(5940 <= f <= 5970 and f % 16 == off for f in got)
            and "lane_transfer_freq_ids" not in sbas,
            "gpu%d: gps_l5:1160.0-1166.2 transfers GPS L5's lanes (to %s), not SBAS L5's"
            % (g_, got),
        )
        check(
            gps["elem_proj_sys"] == sbas["elem_proj_sys"] == "G"
            and cfg["gnss%d_gal_e6_n2assemble" % g_]["elem_proj_sys"] == "E",
            "gpu%d: elem_proj_sys G for GPS and SBAS L5, E for Galileo E6" % g_,
        )
    for bad in ("l5:1160.0-1166.2", "bds_b2a:1160.0-1166.2"):
        exc, _ = _lane_transfer_node(bad)
        check(
            exc is not None and "is not a chain of this config" in exc,
            "--lane-transfer %s refused (%s)" % (bad, exc),
        )


def test_lane_inst_phase():
    """--lane-inst-phase: GnssN2Project carries the transfers by the instrumental phase table
    and every assembler leaves its delays off its transfers; without it neither key is set, and
    without --fleet-lanes it is refused."""
    if kotekan_src.SRC is None:
        print("  [SKIP] node config: no kotekan tree to render the base from")
        return
    xfer = "gps_l5:1160.0-1166.2"
    exc, on = _lane_transfer_node(xfer, flags=["--fleet-lanes", "--lane-inst-phase"])
    exc_off, off = _lane_transfer_node(xfer, flags=["--fleet-lanes"])
    check(
        exc is None and exc_off is None,
        "the node configs generate (%s, %s)" % (exc, exc_off),
    )
    if exc is not None or exc_off is not None:
        return
    for g_ in (0, 1):
        asm = [k for k in on if re.fullmatch(r"gnss%d_\w+_n2assemble" % g_, k)]
        check(
            on["gnss_n2_project"]["proj_%d" % g_].get("lane_inst_phase") is True
            and asm
            and all(on[k].get("lane_transfer_inst_apply") is False for k in asm),
            "gpu%d: the stage carries the transfers, %d assemblers apply no delays"
            % (g_, len(asm)),
        )
        check(
            "lane_inst_phase" not in off["gnss_n2_project"]["proj_%d" % g_]
            and not any("lane_transfer_inst_apply" in off[k] for k in asm),
            "gpu%d: without --lane-inst-phase neither key" % g_,
        )
    exc, _ = _lane_transfer_node(xfer, flags=["--lane-inst-phase"])
    check(
        exc is not None and "--lane-inst-phase needs --fleet-lanes" in exc,
        "--lane-inst-phase without --fleet-lanes refused (%s)" % exc,
    )


def test_n2_project_gpu():
    """--n2-project-gpu 0: GPU 0's projection runs in its run_n2k (cudaGnssN2Project after the
    stock cudaCorrelator, the applied record copied out to N2Accumulate, which reads the stock
    host_correlation_buffer_0), and its GnssN2Project reads the live blocks, one channel per live
    channel, and writes its bases to the command; GPU 1 keeps the CPU path; stock_parity
    declares the changes to the stock blocks; the flag is refused without source lanes or for a GPU 2."""
    if kotekan_src.SRC is None:
        print("  [SKIP] node config: no kotekan tree to render the base from")
        return
    lanes = ["--n2-project-source", "lanes", "--proj-mean"]
    exc, cfg = _lane_transfer_node(flags=lanes + ["--n2-project-gpu", "0"])
    check(exc is None, "the node config generates (%s)" % exc)
    if exc is not None:
        return
    p0, p1 = cfg["gnss_n2_project"]["proj_0"], cfg["gnss_n2_project"]["proj_1"]
    off = node_cfg()["nodes"]["cx51"]["gpu_offsets_mod16"][0]
    n_live = len([f for f in p0["live_freq_ids"] if f % 16 == off])
    n, k = len(p0["stations"]), p0["k_lanes_max"]
    rec = 64 + 4 * n + n_live * (16 + 8 * k * n)
    live = 64 + (4 * n_live + 63) // 64 * 64 + 2 * n_live * 36 * 16 * 16 * 2 * 4
    check(
        p0.get("gpu") is True
        and p0["num_local_freq"] == n_live
        and p0["in_buf"] == "gnss0_n2live"
        and p0["basis_buf"] == "gnss0_lane_basis"
        and "out_buf" not in p0
        and "gnss_n2_proj_buffer" not in cfg
        and cfg["gnss0_n2live"]["frame_size"] == live
        and cfg["gnss0_lane_basis"]["frame_size"] == rec
        and cfg["gnss0_proj_basis"]["frame_size"] == rec,
        "gpu0's stage reads the live blocks of its %d live channels and writes its bases to "
        "gnss0_lane_basis; no projected copy" % n_live,
    )
    run0, run1 = cfg["run_n2k"]["gpu_0"], cfg["run_n2k"]["gpu_1"]
    names = [c["name"] for c in run0["commands"]]
    cmd = run0["commands"][1]
    check(
        names
        == [
            "cudaCorrelator",
            "cudaGnssN2Project",
            "cudaSyncOutput",
            "cudaOutputData",
            "cudaOutputData",
        ]
        and cmd["stations"] == p0["stations"]
        and cmd["live_freq_ids"] == p0["live_freq_ids"]
        and cmd["k_lanes_max"] == k
        and cmd["n2k_correlation_name"] == run0["commands"][0]["n2k_correlation_name"]
        and run0["in_buffers"]["host_lane_basis"] == "gnss0_lane_basis"
        and run0["out_buffers"]["host_n2live"] == "gnss0_n2live"
        and run0["out_buffers"]["host_proj_basis"] == "gnss0_proj_basis"
        and run0["commands"][4]["gpu_mem"] == cmd["gpu_mem_basis"],
        "gpu0's run_n2k: the command after the correlator, the record copied out (%s)"
        % names,
    )
    acc0, acc1 = cfg["n2_accumulate"]["accum_0"], cfg["n2_accumulate"]["accum_1"]
    check(
        acc0["in_buf"] == "host_correlation_buffer_0"
        and acc0["in_proj_basis_buf"] == "gnss0_proj_basis"
        and acc1["in_buf"] == "gnss_n2_proj_buffer_1"
        and "gpu" not in p1
        and p1["out_buf"] == "gnss_n2_proj_buffer_1"
        and [c["name"] for c in run1["commands"]]
        == ["cudaCorrelator", "cudaSyncOutput", "cudaOutputData"],
        "N2Accumulate reads the stock frame on gpu0, the CPU path's copy on gpu1",
    )
    sys.path.insert(0, os.path.join(ROOT, "scripts", "gnss"))
    import stock_parity

    # (the test node sends no N2, so its bufferSend stages are gone: not this flag's)
    _, undeclared = stock_parity.classify(
        stock_parity.differences(stock_parity.render_stock(), cfg)
    )
    mine = [u for u in undeclared if u[1].startswith(("run_n2k", "n2_accumulate"))]
    check(
        not mine,
        "stock_parity declares the run_n2k and N2Accumulate changes (%s)" % mine,
    )
    exc, _ = _lane_transfer_node(flags=["--n2-project-gpu", "0"])
    check(
        exc is not None and "needs --n2-project-source lanes" in exc,
        "--n2-project-gpu with lanes+residual refused (%s)" % exc,
    )
    exc, _ = _lane_transfer_node(flags=lanes + ["--n2-project-gpu", "2"])
    check(
        exc is not None and "GPUs 0 and 1 only" in exc,
        "--n2-project-gpu 2 refused (%s)" % exc,
    )


def test_combiner_out_buf():
    """--no-combiner-out-buf drops each chain's n2cmb_buf and n2sink and the combiner's out_buf,
    and changes nothing else; --combiner-out-buf is the default."""
    if kotekan_src.SRC is None:
        print("  [SKIP] node config: no kotekan tree to render the base from")
        return
    exc, on = _lane_transfer_node()
    exc_on, on2 = _lane_transfer_node(flags=["--combiner-out-buf"])
    exc_off, off = _lane_transfer_node(flags=["--no-combiner-out-buf"])
    check(
        exc is None and exc_on is None and exc_off is None,
        "the node configs generate (%s, %s, %s)" % (exc, exc_on, exc_off),
    )
    if None in (on, on2, off):
        return
    check(on == on2, "--combiner-out-buf is the default")
    pres = [k[: -len("n2combine")] for k in on if k.endswith("_n2combine")]
    check(len(pres) == 6, "6 combiners (%d)" % len(pres))
    check(
        all(
            on[p + "n2combine"]["out_buf"] == p + "n2cmb_buf"
            and on[p + "n2sink"]
            == {"kotekan_stage": "dropAllFrames", "in_buf": p + "n2cmb_buf"}
            for p in pres
        ),
        "default: every combiner writes <chain>n2cmb_buf, which <chain>n2sink drains",
    )
    trimmed = copy.deepcopy(on)
    for p in pres:
        del trimmed[p + "n2cmb_buf"], trimmed[p + "n2sink"]
        del trimmed[p + "n2combine"]["out_buf"]
    check(
        off == trimmed,
        "--no-combiner-out-buf: the default less every n2cmb_buf, n2sink and combiner out_buf",
    )


def test_combine_host():
    """--combine-host, alone or with --no-combiner-out-buf, moves each half's combiners into
    gnss<g>_combine and changes nothing else: read by gnss_fleet.combiner_rows, the host's rows
    are the combiners without the flag, cores included."""
    if kotekan_src.SRC is None:
        print("  [SKIP] node config: no kotekan tree to render the base from")
        return
    for extra in ([], ["--no-combiner-out-buf"]):
        exc, plain = _lane_transfer_node(flags=extra)
        exc_h, hosted = _lane_transfer_node(flags=extra + ["--combine-host"])
        check(
            exc is None and exc_h is None,
            "%s: the node configs generate (%s, %s)" % (extra, exc, exc_h),
        )
        if None in (plain, hosted):
            continue
        cmb = {
            k: v
            for k, v in plain.items()
            if isinstance(v, dict) and v.get("kotekan_stage") == "GnssCoherentCombiner"
        }
        rows = dict(gnss_fleet.combiner_rows(hosted))
        chains = {k: r.pop("chain", None) for k, r in rows.items()}
        check(
            len(cmb) == 6 and rows == cmb,
            "%s: the hosts' rows are the combiners without the flag (%d, %d)"
            % (extra, len(cmb), len(rows)),
        )
        check(
            all(c == gnss_fleet.stage_chain(k, "n2combine") for k, c in chains.items()),
            "%s: each row's chain is its broker chain (%s)" % (extra, chains),
        )
        others = {k: v for k, v in plain.items() if k not in cmb}
        check(
            {k: v for k, v in hosted.items() if not re.fullmatch(r"gnss\d_combine", k)}
            == others
            and sorted(k for k in hosted if re.fullmatch(r"gnss\d_combine", k))
            == ["gnss0_combine", "gnss1_combine"],
            "%s: one host per half, and nothing else changes" % extra,
        )


def test_telem_pack_host():
    """--telem-pack-host, alone or with --combine-host, moves each half's telemetry packs into
    gnss<g>_telem, writing gnss<g>_telem_buf for gnss<g>_telem_send, and changes nothing else:
    read by gnss_fleet.telem_rows, the host's rows are the packs without the flag, less their
    out_buf, and each sends the chain and inst it did."""
    if kotekan_src.SRC is None:
        print("  [SKIP] node config: no kotekan tree to render the base from")
        return
    for extra in ([], ["--combine-host"]):
        exc, plain = _lane_transfer_node(flags=extra)
        exc_h, hosted = _lane_transfer_node(flags=extra + ["--telem-pack-host"])
        check(
            exc is None and exc_h is None,
            "%s: the node configs generate (%s, %s)" % (extra, exc, exc_h),
        )
        if None in (plain, hosted):
            continue
        packs = {
            k: v
            for k, v in plain.items()
            if isinstance(v, dict) and v.get("kotekan_stage") == "GnssTelemPack"
        }
        rows = dict(gnss_fleet.telem_rows(hosted))
        bufs = {g_: [] for g_ in (0, 1)}
        for k, v in packs.items():
            bufs[int(k[4])].append(plain[v.pop("out_buf")])
        check(
            len(packs) == 6
            and {k: dict(r, out_buf=None) for k, r in rows.items()}
            == {k: dict(v, out_buf=None) for k, v in packs.items()},
            "%s: the hosts' rows are the packs without the flag (%d, %d)"
            % (extra, len(packs), len(rows)),
        )
        bad = []
        for g_ in (0, 1):
            buf = hosted.get("gnss%d_telem_buf" % g_) or {}
            if buf.get("num_frames") != g.TELEM_HOST_DEPTH * sum(
                b["num_frames"] for b in bufs[g_]
            ) or buf.get("frame_size") != max(b["frame_size"] for b in bufs[g_]):
                bad.append("gnss%d_telem_buf %s" % (g_, buf))
            send = hosted.get("gnss%d_telem_send" % g_) or {}
            if (
                send.get("kotekan_stage") != "GnssTelemSend"
                or send.get("buf") != "gnss%d_telem_buf" % g_
                or send.get("server_port") != g.TELEM_PORT
            ):
                bad.append("gnss%d_telem_send %s" % (g_, send))

        def others(c):
            return {
                k: v
                for k, v in c.items()
                if not re.match(r"gnss\d(_\w+)?_telem_(pack|buf|send)$", k)
                and not re.match(r"gnss\d_telem$", k)
            }

        if others(plain) != others(hosted):
            bad.append("blocks outside the telemetry legs")
        check(
            not bad,
            "%s: one buffer TELEM_HOST_DEPTH times as deep as the rows' and as wide as the "
            "widest, one GnssTelemSend "
            "per half, and nothing else changes (%s)" % (extra, bad),
        )


def test_upper_l_band_node():
    """On the node table's 150-1600 MHz band cx51 (combs 7 and 13) builds bds_b1i and gps_l1ca
    on both GPUs with the taps 0.5 chip out, and gps_l1ca's lanes transfer to the other live
    channels of its comb in 1560.1-1590.8 MHz."""
    if kotekan_src.SRC is None:
        print("  [SKIP] node config: no kotekan tree to render the base from")
        return
    exc, cfg = _lane_transfer_node(
        "gps_l1ca:1560.1-1590.8",
        signals=(spec("BDS_B1I_NH"), spec("GPS_L1CA_BIT")),
        exempt="5940-6076,7982-8144",
    )
    check(exc is None, "the node config generates (%s)" % exc)
    if exc is not None:
        return
    for g_, b1i, l1 in ((0, 7991, 8071), (1, 7997, 8061)):
        inj = {
            c["signal"]: c
            for c in cfg["gnss%d_n2dual" % g_]["commands"]
            if c["name"] == "cudaGnssInject"
        }
        check(
            inj["BDS_B1I_NH"]["channel_ids"] == [b1i]
            and inj["GPS_L1CA_BIT"]["channel_ids"] == [l1]
            and inj["BDS_B1I_NH"]["dll_spacing"]
            == inj["GPS_L1CA_BIT"]["dll_spacing"]
            == 0.5,
            "gpu%d: B1I on %d and L1 C/A on %d, taps at 0.5 chip" % (g_, b1i, l1),
        )
        off = node_cfg()["nodes"]["cx51"]["gpu_offsets_mod16"][g_]
        want = [f for f in range(7988, 8145) if f % 16 == off and f != l1]
        got = cfg["gnss%d_gps_l1ca_n2assemble" % g_].get("lane_transfer_freq_ids")
        check(
            got == want, "gpu%d: L1 C/A's lanes transfer to %s (%s)" % (g_, want, got)
        )


def test_fleet_lane_plan():
    """--fleet-lane-plan on a node: each GPU's GnssN2Project gets its report and plan buffers,
    its name and what it wants, a GnssFleetPlanSend to the gather and a bufferRecv for the plan.
    Wanted, as freq_id ranges that are the same on both GPUs: each chain's lobe, the
    --lane-transfer targets and the manifest's fleet-lane-transfer, also for a chain the config
    does not build. --fleet-lane-report gives the report half alone. Without either flag the
    config has none of it."""
    if kotekan_src.SRC is None:
        print("  [SKIP] node config: no kotekan tree to render the base from")
        return
    xfer = "gps_l5:1160.0-1166.2"
    live = "5940-6400"
    lanes = ["--fleet-lanes"]
    exc_off, off = _lane_transfer_node(xfer, exempt=live, flags=lanes)
    exc, on = _lane_transfer_node(
        xfer, exempt=live, flags=lanes + ["--fleet-lane-plan"]
    )
    check(
        exc is None and exc_off is None,
        "the node configs generate (%s, %s)" % (exc_off, exc),
    )
    if exc is not None or exc_off is not None:
        return
    check(
        not any("lane_plan" in k or "lane_report" in k for k in off)
        and not any(
            k.startswith("lane_plan") or k.startswith("lane_report")
            for g_ in (0, 1)
            for k in off["gnss_n2_project"]["proj_%d" % g_]
        ),
        "without --fleet-lane-plan: no plan buffer, stage or key",
    )
    projs = [on["gnss_n2_project"]["proj_%d" % g_] for g_ in (0, 1)]
    check(
        projs[0]["lane_plan_wants"] == projs[1]["lane_plan_wants"],
        "both GPUs want the same ranges: the config names no comb",
    )
    wants = {
        c: g.freq_id_ranges(r)
        for c, _, r in (w.partition(":") for w in projs[0]["lane_plan_wants"])
    }
    l2 = {f for f in range(5940, 6401) if 1207.1 <= f * 0.1953125 <= 1248.1}
    check(
        not any(re.fullmatch(r"gnss\d_gps_l2c_n2assemble", k) for k in on)
        and wants.get("gps_l2c") == l2,
        "gps_l2c is wanted on the relay table's channels (%d), a chain the config does not "
        "build" % len(l2),
    )
    for g_ in (0, 1):
        proj = projs[g_]
        asm = on["gnss%d_gps_l5_n2assemble" % g_]
        own = {f for f in asm["channel_ids"] if 5940 <= f <= 6400}
        check(
            proj["lane_plan_node"] == "cx51"
            and proj["lane_plan_gpu"] == g_
            and own
            and own | set(asm["lane_transfer_freq_ids"]) <= wants["gps_l5"],
            "gpu%d: named cx51/%d; gps_l5 is wanted on its %d own channels and its %d "
            "transfer targets" % (g_, g_, len(own), len(asm["lane_transfer_freq_ids"])),
        )
        n_el = len(proj["tracker_stations"])
        rep, plan = (on["gnss%d_lane_%s_buf" % (g_, k)] for k in ("report", "plan"))
        check(
            proj["lane_report_buf"] == "gnss%d_lane_report_buf" % g_
            and proj["lane_plan_buf"] == "gnss%d_lane_plan_buf" % g_
            and rep["frame_size"] == g.lane_report_bytes(n_el, g.LANE_REPORT_MAX_WANTS)
            and plan["frame_size"] == g.lane_plan_bytes(n_el)
            and rep["metadata_pool"] == plan["metadata_pool"] == "gnss_pool",
            "gpu%d: the report frame holds %d entries and %d wants, the plan frame %d lanes"
            % (
                g_,
                g.LANE_REPORT_MAX_ENTRIES,
                g.LANE_REPORT_MAX_WANTS,
                g.LANE_PLAN_MAX_LANES,
            ),
        )
        send = on["gnss%d_lane_report_send" % g_]
        recv = on["gnss%d_lane_plan_recv" % g_]
        check(
            send["kotekan_stage"] == "GnssFleetPlanSend"
            and (send["server_ip"], send["server_port"]) == ("gnss", g.LANE_REPORT_PORT)
            and send["drop_frames"] is True
            and recv["kotekan_stage"] == "bufferRecv"
            and recv["listen_port"] == g.LANE_PLAN_PORT + g_
            and recv["allow_short_frames"] is True,
            "gpu%d: reports to the gather on %d, the plan arrives on %d"
            % (g_, g.LANE_REPORT_PORT, g.LANE_PLAN_PORT + g_),
        )
    check(
        g.freq_id_runs([5, 3, 4, 9]) == "3-5,9-9"
        and g.freq_id_ranges(g.freq_id_runs([5, 3, 4, 9])) == {3, 4, 5, 9},
        "freq_id_runs writes what freq_id_ranges reads",
    )
    exc, _ = _lane_transfer_node(xfer, exempt=live, flags=["--fleet-lane-plan"])
    check(
        exc is not None and "--fleet-lane-plan needs --fleet-lanes" in exc,
        "--fleet-lane-plan without --fleet-lanes refused (%s)" % exc,
    )
    # --fleet-lane-report: the report half alone, and nothing else of the config moves.
    exc, rep = _lane_transfer_node(xfer, exempt=live, flags=["--fleet-lane-report"])
    check(exc is None, "a report-only node generates without --fleet-lanes (%s)" % exc)
    if exc is not None:
        return
    exc, bare = _lane_transfer_node(xfer, exempt=live)
    added = sorted(set(rep) - set(bare))
    keys = {
        g_: sorted(
            set(rep["gnss_n2_project"]["proj_%d" % g_])
            - set(bare["gnss_n2_project"]["proj_%d" % g_])
        )
        for g_ in (0, 1)
    }
    for c in (rep, bare):
        for g_ in (0, 1):
            for k in ("lane_report_buf", "lane_plan_node", "lane_plan_gpu"):
                c["gnss_n2_project"]["proj_%d" % g_].pop(k, None)
    check(
        added
        == [
            "gnss0_lane_report_buf",
            "gnss0_lane_report_send",
            "gnss1_lane_report_buf",
            "gnss1_lane_report_send",
        ]
        and keys[0] == keys[1] == ["lane_plan_gpu", "lane_plan_node", "lane_report_buf"]
        and {k: v for k, v in rep.items() if k not in added} == bare,
        "report-only adds a buffer and a sender per GPU and three keys on the stage, "
        "no plan buffer, receiver or wants; the rest of the config is the same",
    )


def test_fleet_lane_plan_gather():
    """--lane-plan-node on the gather: one bufferRecv for every GPU's reports,
    GnssFleetLanePlan with a plan buffer and a GnssFleetPlanSend per GPU of the node, and the
    rules the manifest's lane tables give. A node without an address is refused."""
    base = (
        "--base",
        BASE,
        "--node",
        "cx19",
        "--gather-instance",
        "--elem-steer-sign",
        "1.0",
    )
    rc, out, err = run_gen(*base)
    check(
        rc == 0 and "fleet_lane_plan" not in yaml.safe_load(out),
        "without --lane-plan-node the gather has no plan stage (rc %d)" % rc,
    )
    rc, out, err = run_gen(*base, "--lane-plan-node", "cx43:10.222.1.43")
    check(
        rc == 0, "the gather generates with a plan node (rc %d: %s)" % (rc, err[-300:])
    )
    if rc != 0:
        return
    cfg = yaml.safe_load(out)
    plan, recv = cfg["fleet_lane_plan"], cfg["lane_report_recv"]
    n_el = len(plan["elem_positions_enu"]) // 3
    check(
        plan["plan_gpus"] == ["cx43/0", "cx43/1"]
        and plan["plan_bufs"] == ["lane_plan_cx43_0_buf", "lane_plan_cx43_1_buf"]
        and all(
            cfg[b]["frame_size"] == g.lane_plan_bytes(n_el) for b in plan["plan_bufs"]
        )
        and plan["max_lanes"] == g.LANE_PLAN_MAX_LANES
        and plan["max_remote"] == g.LANE_PLAN_MAX_REMOTE,
        "a plan buffer per GPU of cx43, sized as the nodes' (%d elements)" % n_el,
    )
    check(
        [
            (cfg["lane_plan_cx43_%d_send" % g_]["server_ip"],)
            + (cfg["lane_plan_cx43_%d_send" % g_]["server_port"],)
            for g_ in (0, 1)
        ]
        == [("10.222.1.43", g.LANE_PLAN_PORT), ("10.222.1.43", g.LANE_PLAN_PORT + 1)]
        and cfg["lane_plan_cx43_0_send"]["kotekan_stage"] == "GnssFleetPlanSend",
        "the plans go to 10.222.1.43 on %d and %d"
        % (g.LANE_PLAN_PORT, g.LANE_PLAN_PORT + 1),
    )
    check(
        recv["listen_port"] == g.LANE_REPORT_PORT
        and recv["allow_short_frames"] is True
        and cfg["lane_report_buf"]["frame_size"]
        == g.lane_report_bytes(n_el, g.LANE_REPORT_MAX_WANTS)
        and g.LANE_REPORT_PORT not in (g.TELEM_PORT, g.GATHER_SERVE_PORT, g.CUBE_PORT),
        "the reports arrive on %d, clear of the other ports, in a frame that holds any "
        "node's" % g.LANE_REPORT_PORT,
    )
    reach = dict(r.split(":") for r in plan["chain_reach_mhz"])
    check(
        plan["chain_gives_way"] == ["gps_l1ca:gps_l2c"]
        and int(reach["gps_l1ca"]) >= 368
        and int(reach["gps_l2c"]) >= 20
        and "cs_1176" not in reach,
        "L1 C/A reaches L2 (%s MHz) and gives way to L2C; a chain within %g MHz of its "
        "targets keeps the common reach"
        % (reach.get("gps_l1ca"), g.LANE_PLAN_REACH_MHZ),
    )
    only = [p.split(":") for p in plan["chain_prn_only"]]
    check(
        len(only) == 1
        and only[0][0] == "gal_e5b"
        and only[0][2] == "14+18"
        and [round(int(f) * 0.1953125, 1) for f in only[0][1].split("-")]
        == [1248.4, 1304.9],
        "E14 and E18's E5b lanes alone over E6 (%s)" % plan["chain_prn_only"],
    )
    for bad in ("cx43", "cx43:gnss", "cx99:10.222.1.99"):
        rc, _, err = run_gen(*base, "--lane-plan-node", bad)
        check(
            rc != 0 and "--lane-plan-node" in err, "--lane-plan-node %s refused" % bad
        )


def _inject_dll_spacing(cfg):
    """{chain key: dll_spacing} of every cudaGnssInject in a node config, per GPU."""
    return {
        gpu: {
            g.broker_chain_name(c["signal"]): c["dll_spacing"]
            for c in cfg["gnss%d_n2dual" % gpu]["commands"]
            if c["name"] == "cudaGnssInject"
        }
        for gpu in (0, 1)
    }


def test_taps_take_the_tables_dll_spacing():
    """Every chain's taps on a node carry its row's DLL spacing, the value the broker's trim law
    takes from the same row; a row changed under the generator moves the taps, and
    dll_spacing_drift names the chain."""
    if kotekan_src.SRC is None:
        print("  [SKIP] node config: no kotekan tree to render the base from")
        return
    rows = gnss_chain_table.load()
    # L2C's row says `fleet`: the taps carry the spacing the fleet derives, the broker's too.
    resolved = gnss_fleet.Fleet().table()
    signals = ["%s:%s" % (r.descriptor, r.prns) for r in rows[1:]]
    # The fleet's two lanes per slot: at four, every chain does not fit the synth axis.
    kw = dict(
        signals=signals, exempt="5940-6626,7982-8144", flags=["--epl-from-prompt"]
    )
    exc, cfg = _lane_transfer_node(**kw)
    check(exc is None, "cx51 generates with every chain of the table (%s)" % exc)
    if exc is not None:
        return
    taps = _inject_dll_spacing(cfg)
    check(
        set(taps[0]) | set(taps[1]) == {r.key for r in rows},
        "both GPUs together build every chain (%s)"
        % sorted(set(taps[0]) | set(taps[1])),
    )
    drift = [
        ln
        for gpu in (0, 1)
        for ln in gnss_chain_table.dll_spacing_drift(resolved, taps[gpu], "gpu%d" % gpu)
    ]
    check(drift == [], "every tap is its row's (%s)" % drift)
    i = next(k for k, r in enumerate(rows) if r.key == "glo_l2oc")
    g._CHAIN_ROWS[:] = (
        rows[:i] + [rows[i]._replace(dll_spacing_chips=0.45)] + rows[i + 1 :]
    )
    try:
        exc, cfg = _lane_transfer_node(**kw)
    finally:
        g._CHAIN_ROWS[:] = []
    drift = gnss_chain_table.dll_spacing_drift(
        resolved, _inject_dll_spacing(cfg)[0], "gpu0"
    )
    check(
        drift == ["gpu0: glo_l2oc dll spacing 0.45, the chains table says 0.4"],
        "a changed row moves the taps, and the drift is named (%s)" % drift,
    )


def test_psi_synth_follows_the_row():
    """Under --psi-synth each chain's injector takes psi_synth from its row: glo_l2p's (no
    short code period) is false and every other chain's true. --inject-host keeps the value in
    each chain's row, so the host's other rows are unchanged."""
    if kotekan_src.SRC is None:
        print("  [SKIP] node config: no kotekan tree to render the base from")
        return
    rows = gnss_chain_table.load()
    want = {r.key: r.psi_synth for r in rows}
    signals = ["%s:%s" % (r.descriptor, r.prns) for r in rows[1:]]
    flags = ["--epl-from-prompt", "--psi-synth"]
    for extra in ([], ["--fold-epl", "--gpu-rows", "--inject-host"]):
        exc, cfg = _lane_transfer_node(
            signals=signals, exempt="5940-6626,7982-8144", flags=flags + extra
        )
        check(exc is None, "cx51 generates with %s (%s)" % (flags + extra, exc))
        if exc is not None:
            continue
        got, hosts = {}, []
        for gpu in (0, 1):
            for c in cfg["gnss%d_n2dual" % gpu]["commands"]:
                if c["name"] != "cudaGnssInject":
                    continue
                if "chains" in c and "psi_synth" in c:
                    hosts.append(gpu)
                for r in (c.get("chains") or {"": c}).values():
                    got[g.broker_chain_name(r["signal"])] = r.get("psi_synth")
        check(
            got == want and got.get("glo_l2p") is False and not hosts,
            "%s: each injector's psi_synth is its row's, glo_l2p's false (%s)"
            % (" ".join(flags + extra), {k: v for k, v in got.items() if v is not True}),
        )


_ARR4 = {"live_element_ranges": [[0, 1], [64, 65]]}


def _epoch4(name="e", wiring="w1", pointing="pA", removed=None):
    """A four-element epoch (dishes 0 and 1, both pols), read through gnss_arraymap."""
    sys.path.insert(0, os.path.join(ROOT, "python", "scripts", "gnss"))
    import gnss_arraymap

    els = {}
    for i in (0, 1, 64, 65):
        els[str(i)] = {
            "dish": i % 64,
            "dish_name": "A0%d" % (i % 64 + 1),
            "slot": i // 64,
            "enu_m": [float(i), 0.0, 0.0],
        }
    if removed is not None:
        els[str(removed)]["removed"] = "test"
    table = {
        "schema": 1,
        "pointings": {
            p: {"dec_deg": None, "bore_az_deg": None, "bore_el_deg": None}
            for p in ("pA", "pB")
        },
        "epochs": [
            {
                "name": name,
                "valid_from": "2026-01-01T00:00:00Z",
                "valid_to": None,
                "pointing": pointing,
                "wiring": wiring,
                "cube_order": [0, 1, 64, 65],
                "elements": els,
            }
        ],
    }
    fh = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump(table, fh)
    fh.close()
    try:
        return gnss_arraymap.JsonBackend(fh.name).epochs()[0]
    finally:
        os.unlink(fh.name)


def steer_keys(ep, positions):
    """elem_steer_keys on _ARR4 with the epoch valid now set to ep and --elem-positions-file
    holding `positions`: (keys, None) or (None, the refusal)."""
    real = g.gnss_arraymap.at
    g.gnss_arraymap.at = lambda *a, **k: ep
    d = tempfile.mkdtemp()
    try:
        path = os.path.join(d, "pos.json")
        with open(path, "w") as fh:
            json.dump(positions, fh)
        a = argparse.Namespace(elem_positions_file=path, elem_steer_sign=1.0)
        return g.elem_steer_keys(a, _ARR4, 4), None
    except SystemExit as e:
        return None, str(e)
    finally:
        g.gnss_arraymap.at = real
        shutil.rmtree(d)


def _dtv_node(args):
    """add_dtv_subtract on a two-GPU node with cx19's combs (offsets 4 and 14)."""
    cfg = {
        "runtime": {"record_dir": "/r"},
        "nodes": {"cxT": {"gpu_offsets_mod16": [4, 14]}},
        "science_band": {"min_freq_id": 1536, "max_freq_id": 7679},
    }
    out = {
        "run_send_voltage": {
            "gpu_%d"
            % k: {
                "commands": [
                    {
                        "name": "cudaCopyToRingbuffer",
                        "input_size": "samples_per_data_set * num_elements * num_local_freq",
                        "ring_buffer_size": "buffer_depth * input_size",
                        "in_buf": "host_voltage_buffer_in",
                        "signal_buf": "host_voltage_ringbuffer_out",
                        "gpu_mem_output": "voltage_buffer",
                    }
                ]
            }
            for k in (0, 1)
        }
    }
    saved = dict(g.GPU_VARS)
    g.GPU_VARS.update({0: [{"cores": {"sink": 7}}], 1: [{"cores": {"sink": 9}}]})
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            g.add_dtv_subtract(out, cfg, args, "cxT", 8192)
    finally:
        g.GPU_VARS.clear()
        g.GPU_VARS.update(saved)
    return out


def test_dtv_targets():
    old = argparse.Namespace(
        dtv_targets="",
        dtv_subtract_freq_ids="2714-2744,2898-2928",
        dtv_lag_min=-16,
        dtv_n_lag=64,
        dtv_sources=3,
        dtv_state_file="",
        dtv_depth=8,
        dtv_frames_per_file=24,
        record_dir="",
    )
    new = copy.copy(old)
    new.dtv_subtract_freq_ids = ""
    new.dtv_targets = "atsc24:2714-2744:-16:64:3; atsc30:2898-2928:-16:64:3"
    check(
        _dtv_node(old) == _dtv_node(new),
        "--dtv-targets with the fleet's two ATSC targets gives the old flags' node config",
    )
    mixed = copy.copy(new)
    mixed.dtv_targets = "atsc24:2714-2744:-16:64:3;atsc30:2898-2928:-4:16:1"
    m = _dtv_node(mixed)
    st = [
        c
        for c in m["run_send_voltage"]["gpu_0"]["commands"]
        if c["name"] == "cudaDtvSubtract"
    ][0]
    a24 = [f <= 2744 for f in st["dtv_freq_ids"]]
    check(
        st["dtv_freq_ids"] == [2724, 2740, 2900, 2916]
        and st["dtv_lag_min"] == [-16 if x else -4 for x in a24]
        and st["dtv_n_lag"] == [64 if x else 16 for x in a24]
        and st["dtv_sources"] == [3 if x else 1 for x in a24]
        and m["gnss0_dtv_buf"]["frame_size"] == g.dtv_frame_bytes(4, 3, 64, True),
        "--dtv-targets: a GPU with two targets gets per-channel lists and the frame with the "
        "lags section",
    )
    # the frame sizes the stage ran with on cf05 (11-05): version 1 and version 2, 2 x 2 x 49
    check(
        g.dtv_frame_bytes(2, 2, 49) == 208528
        and g.dtv_frame_bytes(2, 2, 49, True) == 208544,
        "dtv_frame_bytes matches the stage's output frame, both versions",
    )
    for spec, why in (
        ("a:2714-2720:-16:64:3;b:2720-2730:-8:49:2", "a channel in two targets"),
        ("a:2714-2720:-20:16:1", "lags below -16"),
        ("a:2714-2720:0:65:1", "more than 64 lags"),
        ("a:2714-2720:-16:64:5", "5 sources"),
        ("a:2714-2720:-16:64", "a missing field"),
    ):
        bad = copy.copy(new)
        bad.dtv_targets = spec
        try:
            g.dtv_targets(bad)
            refused = False
        except SystemExit:
            refused = True
        check(refused, "--dtv-targets refuses %s" % why)
    both = copy.copy(new)
    both.dtv_subtract_freq_ids = "2714-2744"
    try:
        g.dtv_targets(both)
        refused = False
    except SystemExit:
        refused = True
    check(refused, "--dtv-targets with --dtv-subtract-freq-ids is refused")


def test_dtv_roll_min_explained():
    args = argparse.Namespace(
        dtv_targets="atsc24:2714-2744:-16:64:3;muos:1844-1944:-4:16:4",
        dtv_subtract_freq_ids="",
        dtv_state_file="",
        dtv_depth=8,
        dtv_frames_per_file=24,
        record_dir="",
    )

    def stages(a):
        n = _dtv_node(a)
        return [
            c
            for k in (0, 1)
            for c in n["run_send_voltage"]["gpu_%d" % k]["commands"]
            if c["name"] == "cudaDtvSubtract"
        ]

    check(
        all("dtv_roll_min_explained" not in c for c in stages(args)),
        "without --dtv-roll-min-explained the stage keeps its default",
    )
    args.dtv_roll_min_explained = 0.005
    st = stages(args)
    check(
        len(st) == 2 and all(c["dtv_roll_min_explained"] == 0.005 for c in st),
        "--dtv-roll-min-explained reaches cudaDtvSubtract on both GPUs",
    )
    args.dtv_roll_min_explained = 1.5
    try:
        stages(args)
        refused = False
    except SystemExit:
        refused = True
    check(refused, "--dtv-roll-min-explained outside [0, 1] is refused")


def test_positions_by_dish():
    """A per-dish positions file maps each element to its dish's position, is keyed by the
    epoch's ref_key (pointing and wiring) and refuses another pointing or a missing dish; the
    older per-epoch form keeps its key."""
    by_dish = {
        "pointing": "pA",
        "positions_by_dish": {"0": [1.0, 2.0, 3.0], "1": [4.0, 5.0, 6.0]},
    }
    ep = _epoch4()
    keys, why = steer_keys(ep, by_dish)
    check(
        why is None and keys["elem_positions_enu"] == [1, 2, 3, 4, 5, 6] * 2,
        "each element takes its dish's position (%s)" % why,
    )
    check(
        keys["elem_positions_epoch"] == ep.ref_key() + "+pos.json",
        "keyed by the ref_key: %s" % keys["elem_positions_epoch"],
    )
    _, why = steer_keys(_epoch4(pointing="pB"), by_dish)
    check(why is not None and "pointing pA" in why, "another pointing is refused")
    one = dict(by_dish, positions_by_dish={"0": [1.0, 2.0, 3.0]})
    _, why = steer_keys(ep, one)
    check(why is not None and "dish(es) [1]" in why, "a missing dish is refused")

    def key(e):
        return steer_keys(e, by_dish)[0]["elem_positions_epoch"]

    check(key(_epoch4(wiring="w2")) != key(ep), "the key moves with the wiring")
    check(key(_epoch4(name="other")) == key(ep), "the key does not move with the name")
    check(
        key(_epoch4(removed=65)) == key(ep),
        "the key does not move with an element marked removed",
    )
    old = {
        "epoch_key": ep.key(),
        "cube_order": [0, 1, 64, 65],
        "positions_enu": [[1.0, 2.0, 3.0]] * 4,
    }
    keys, why = steer_keys(ep, old)
    check(
        why is None and keys["elem_positions_epoch"] == ep.key() + "+pos.json",
        "the per-epoch form keeps the epoch key (%s)" % why,
    )
    _, why = steer_keys(_epoch4(name="other"), old)
    check(why is not None and "solved against epoch" in why, "and its refusal")


def test_fdma_slots():
    """GLONASS L2OF: slot@k lists, and a covering set that is the union of the slots' lobes."""
    from chord_band_plan import chain_covering_channels, parse_slots, signal_table

    check(parse_slots("1,2, 3") == ([1, 2, 3], None), "a CDMA list has no channels")
    check(parse_slots("1@1,10@-7") == ([1, 10], [1, -7]), "slot@k")
    check(parse_slots("25@8") == ([25], [8]), "k = 8, COSMOS 2433's channel")
    for bad in ("1@1,2", "1@9", "1@-8"):
        try:
            parse_slots(bad)
            check(False, "%s refused" % bad)
        except ValueError:
            check(True, "%s refused" % bad)
    w = 0.1953125e6
    chans = [(f, f * w, w) for f in range(6340, 6420)]
    s = signal_table()["GLO_L2OF_MC"]
    one = chain_covering_channels(chans, s, 5e3, [0])
    comb = chain_covering_channels(chans, s, 5e3, [-7, 0, 6])
    check(5 <= len(one) <= 7, "one satellite's lobe is ~6 freq_ids (%d)" % len(one))
    check(
        set(one) < set(comb) and min(comb) == 6361 and max(comb) == 6396,
        "the union spans k = -7..+6: %d..%d" % (min(comb), max(comb)),
    )
    top = chain_covering_channels(chans, s, 5e3, [-7, 6, 8])
    check(
        min(top) == 6361 and max(top) == 6400,
        "k = 8 widens it to %d..%d" % (min(top), max(top)),
    )
    check(
        chain_covering_channels(chans, s, 5e3) == one,
        "no channels list = the k = 0 carrier",
    )
    check(row("GLO_L2OF_MC").dll_spacing_chips == 0.33, "L2OF takes L2C's DLL spacing")


def _upper_band():
    """(freq_id, centre, width) for 7900..8191, the top of the 150-1600 MHz band."""
    w = 0.1953125e6
    return [(f, f * w, w) for f in range(7900, 8192)]


def test_bds_b1i_lobe():
    """BeiDou B1I: a 22-channel lobe that gives each of the sixteen combs one or two channels,
    the comb chains' DLL spacing and B3I's wire rows."""
    from chord_band_plan import chain_covering_channels, signal_table

    cov = chain_covering_channels(_upper_band(), signal_table()["BDS_B1I_NH"], 5e3)
    check(cov == list(range(7982, 8004)), "the lobe is 7982-8003 (%s)" % cov)
    per = [sum(1 for f in cov if f % 16 == r) for r in range(16)]
    check(
        min(per) == 1 and per.count(2) == 6,
        "every comb holds one or two, six hold two (%s)" % per,
    )
    check(row("BDS_B1I_NH").dll_spacing_chips == 0.5, "B1I closes on the chip triangle")
    check(
        row("BDS_B1I_NH").telem_rows
        == row("BDS_B3I_NH").telem_rows
        <= g.telem_rows_max(),
        "B1I ships B3I's wire rows, within the gather's buffer",
    )


def test_gps_l1ca_lobe():
    """GPS L1 C/A: an 11-channel lobe, one channel on each of eleven combs and none on 8-12, the
    comb chains' DLL spacing, and wire rows within the gather's buffer."""
    from chord_band_plan import chain_covering_channels, signal_table

    cov = chain_covering_channels(_upper_band(), signal_table()["GPS_L1CA_BIT"], 5e3)
    check(cov == list(range(8061, 8072)), "the lobe is 8061-8071 (%s)" % cov)
    combs = sorted(f % 16 for f in cov)
    check(
        combs == [0, 1, 2, 3, 4, 5, 6, 7, 13, 14, 15],
        "one channel on each of eleven combs, none on 8-12 (%s)" % combs,
    )
    check(row("GPS_L1CA_BIT").dll_spacing_chips == 0.5, "L1 C/A takes 0.5, as B1I")
    check(
        row("GPS_L1CA_BIT").telem_rows <= g.telem_rows_max(),
        "L1 C/A's wire rows fit the gather's buffer",
    )


def test_gal_e1c_lobe():
    """Galileo E1-C: both BOC(1,1) main lobes, 22 channels, one or two on every comb, the BOC
    chain's DLL spacing, and wire rows within the gather's buffer."""
    from chord_band_plan import chain_covering_channels, signal_table

    cov = chain_covering_channels(_upper_band(), signal_table()["GAL_E1C_CS"], 5e3)
    check(cov == list(range(8056, 8078)), "the lobe is 8056-8077 (%s)" % cov)
    check(
        sorted({f % 16 for f in cov}) == list(range(16)),
        "every comb holds a channel (%s)" % sorted(f % 16 for f in cov),
    )
    check(
        row("GAL_E1C_CS").dll_spacing_chips == 0.2,
        "E1-C takes 0.2, L2OC's 0.4 in its chips",
    )
    check(
        row("GAL_E1C_CS").telem_rows <= g.telem_rows_max(),
        "E1-C's wire rows fit the gather's buffer",
    )


def test_sbas_l1_lobe():
    """SBAS L1: L1 C/A's eleven channels and DLL spacing."""
    from chord_band_plan import chain_covering_channels, signal_table

    cov = chain_covering_channels(_upper_band(), signal_table()["SBAS_L1_SYM"], 5e3)
    check(cov == list(range(8061, 8072)), "the lobe is 8061-8071 (%s)" % cov)
    check(row("SBAS_L1_SYM").dll_spacing_chips == 0.5, "SBAS L1 takes L1 C/A's 0.5")


def main():
    # The generator reads relative paths from the cwd and _rel() resolves every argv token
    # against it, so the in-process calls run from the repo root, as gen_fleet and run_gen do.
    os.chdir(ROOT)
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        print(t.__name__)
        try:
            t()
        except Exception as e:
            check(False, "%s raised %s: %s" % (t.__name__, type(e).__name__, e))
    if _fails:
        print("\n%d FAILED" % len(_fails))
        return 1
    print("\nall passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
