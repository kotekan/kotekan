"""Tests of guowang_census_fold.py. Every write goes to a temporary git repository, site copy, lock
and state; the library under test is made here.

    python3 -I -B -m unittest discover -s . -p test_guowang_census_fold.py   (on cf06)
"""

import contextlib
import copy
import fcntl
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import guowang_census_fold as fold  # noqa: E402
import guowang_db as gdb  # noqa: E402

REL = "python/scripts/gnss/guowang/guowang_1202_db.json"
CAT = {
    "DIGUI-100": 66416,
    "DIGUI-125": 67065,
    "DIGUI-67": 65173,
    "DIGUI-45": 65048,
    "DIGUI-43": 65046,
    "DIGUI-47": 65050,
    "DIGUI-232": 101320,
}
SITE_MISS = [
    "site C 12-09T05:52Z el19 exp41.8/thr40.1 cov240s",
    "site C 12-09T07:43Z el54 exp50.7/thr40.2 cov610s",
]
DIGUI_47 = {  # the hand edit of 12-09 03:57Z, as the library has it
    "status": "transmitting",
    "catnum": 65050,
    "g2_phase": 1605,
    "theta_us": -5.4693,
    "orbit": "tle",
    "measured_utc": "2026-12-09T03:14:56Z",
    "source": "2026-12-09 site standalone (cx40) decode: code 1606's issue toe 270900 (BDT week 1092) lies 0.9 km "
    "from DIGUI-47's TLE; theta = -(broadcast clock bias)",
    "note": "CHORD found it silent on 2026-11-02 and 2026-11-19, the site heard it on 2026-12-09: intermittent.",
    "last_observed_utc": "2026-12-09T03:14:56Z",
    "last_checked_utc": "2026-11-19T12:25:02Z",
    "last_checked_sep_deg": 0.99,
    "passes_found": 0,
    "passes_silent": 2,
    "passes": [
        ["2026-11-02T21:53:38Z", 1.3, False],
        ["2026-11-19T12:25:02Z", 0.99, False],
    ],
}


def make_db():
    ref = dict(
        ref_input=116,
        replica="stretched",
        orbit="broadcast",
        range_rate_m_s=1338.5,
        drift_ns_s=-0.11,
        carrier_minus_tle_ppb=0.1,
    )
    db = {
        "schema": gdb.SCHEMA,
        "about": "GuoWang test library." + gdb.ABOUT_V1 + gdb.ABOUT_V2 + gdb.ABOUT_V3,
        "theta_unknown_us": 0.738,
        "tag_early_us": {"116": 9.813},
        "satellites": {
            "DIGUI-100": dict(
                catnum=66416,
                g2_phase=123,
                theta_us=1.5,
                measured_utc="2026-11-20T10:00:00Z",
                source="beam dump",
                sep_deg=1.2,
                passes=[["2026-11-20T10:00:00Z", 1.2, True]],
                **ref
            ),
            "DIGUI-125": dict(
                catnum=67065,
                g2_phase=1835,
                theta_us=4.195,
                measured_utc="2026-11-22T00:09:49Z",
                source="beam dump",
                sep_deg=1.85,
                passes=[
                    ["2026-11-03T01:14:11Z", 3.6, True],
                    ["2026-11-22T00:09:49Z", 1.85, True],
                ],
                **ref
            ),
            "DIGUI-67": dict(
                catnum=65173,
                g2_phase=None,
                passes=[
                    ["2026-11-10T05:55:51Z", 1.72, False],
                    ["2026-11-20T17:30:22Z", 0.62, False],
                ],
            ),
            "DIGUI-45": dict(
                catnum=65048,
                g2_phase=None,
                passes=[["2026-11-15T00:00:00Z", 2.0, False]],
            ),
            "DIGUI-43": dict(
                catnum=65046,
                g2_phase=1828,
                theta_us=2.0,
                measured_utc="2026-11-12T00:00:00Z",
                source="beam dump",
                sep_deg=2.5,
                passes=[["2026-11-12T00:00:00Z", 2.5, True]],
                **ref
            ),
        },
        "no_sky": [],
        "silent_max_sep_deg": 4.0,
        "renamed": {"DIGUI-H1": "DIGUI-45"},
        "verdicts": {
            "DIGUI-125": [
                [
                    "2026-11-08T23:47:38Z",
                    False,
                    "clipping monitor: the 1268 MHz lobe without the 1202 MHz lobe",
                ]
            ]
        },
        "rejected": {},
    }
    gdb.update(db, {}, {}, {}, 4.0, None)
    return db


def prop(kind, sat, made="2026-12-09T10:00:00Z", evidence=None, basis=None, **f):
    pid = (
        "p-"
        + hashlib.sha1(
            json.dumps([kind, sat, made, f], sort_keys=True).encode()
        ).hexdigest()[:12]
    )
    d = dict(
        schema=fold.PROPOSAL_SCHEMA,
        id=pid,
        made_utc=made,
        kind=kind,
        sat=sat,
        catnum=CAT.get(sat),
    )
    d.update(f)
    d["evidence"] = evidence if evidence is not None else list(SITE_MISS)
    d["basis"] = basis or "site census %s: %s" % (kind, "; ".join(d["evidence"]))
    return d


def stop(sat, utc, made="2026-12-09T10:00:00Z", **kw):
    return prop(
        "status",
        sat,
        made,
        transmitting=False,
        utc=utc,
        est_change_utc=[None, utc],
        p=4e-6,
        **kw
    )


def start(sat, utc, made="2026-12-09T10:00:00Z", **kw):
    kw.setdefault("evidence", ["site A 12-09T03:31Z el14 cn0 35.5 468s"])
    return prop(
        "status",
        sat,
        made,
        transmitting=True,
        utc=utc,
        est_change_utc=[None, utc],
        p=None,
        **kw
    )


def gate(sat, lat=59.8, kind="declared", made="2026-12-09T01:03:00Z"):
    return prop(
        "gate",
        sat,
        made,
        lat_gate=dict(lat_deg=lat, kind=kind, evidence="seen switching", utc=made),
    )


def cpass(sat, utc, sep, found, made="2026-12-09T15:00:00Z"):
    return prop(
        "pass",
        sat,
        made,
        utc=utc,
        sep_deg=sep,
        found=found,
        evidence=[
            "chord %s %.1f deg %s" % ("tracked" if found else "no_power", sep, utc)
        ],
    )


def code(sat, g2, made="2026-12-09T04:00:00Z", old_g2=None, theta=None, sep=56.3):
    return prop(
        "code",
        sat,
        made,
        g2_phase=g2,
        old_g2=old_g2,
        theta_us=theta,
        measured_utc="2026-12-09T03:36:43Z",
        orbit="tle",
        source="site census: 468 s track of PRN %d at the TLE Doppler" % (g2 + 1),
        note="site census new_code",
        sep_deg=sep,
        evidence=["site census track"],
    )


class Repo:
    """A temporary kv/gw1202 worktree with the library, a site directory, inboxes and state."""

    def __init__(self, tmp, db):
        self.tmp = tmp
        self.root = os.path.join(tmp, "wt")
        self.db = os.path.join(self.root, REL)
        os.makedirs(os.path.dirname(self.db))
        with open(self.db, "w") as fh:
            fh.write(gdb.dumps(db))
        for d in ("site", "proposals", "chord", "gx10", "lock"):
            os.makedirs(os.path.join(tmp, d))
        self.site = os.path.join(tmp, "site", "guowang_1202_db.json")
        self.props = os.path.join(tmp, "proposals")
        self.state = os.path.join(tmp, "fold_state.json")
        self.lock = os.path.join(tmp, "lock", "lock")
        self.git("init", "-q")
        self.git("config", "user.email", "test@example.invalid")
        self.git("config", "user.name", "test")
        self.git("config", "commit.gpgsign", "false")
        self.git("checkout", "-q", "-b", "kv/gw1202")
        self.git("add", REL)
        self.git("commit", "-q", "-m", "init")

    def git(self, *args):
        r = subprocess.run(
            ["git", "-C", self.root] + list(args), capture_output=True, text=True
        )
        if r.returncode:
            raise RuntimeError("git %s: %s" % (args, r.stderr))
        return r.stdout.strip()

    def run(self, *extra):
        args = [
            "--db",
            self.db,
            "--proposals-dir",
            self.props,
            "--state",
            self.state,
            "--site-copy",
            self.site,
            "--lock",
            self.lock,
            "--lock-wait-s",
            "1",
            "--chord-inbox",
            os.path.join(self.tmp, "chord"),
            "--gx10-inbox",
            os.path.join(self.tmp, "gx10"),
        ] + list(extra)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = fold.main(args)
        return rc, out.getvalue()

    def propose(self, *props, day="20261209"):
        with open(os.path.join(self.props, "proposals_%s.jsonl" % day), "a") as fh:
            for p in props:
                fh.write(json.dumps(p) + "\n")

    def head(self):
        return self.git("rev-parse", "HEAD")

    def shas(self, since):
        return self.git("rev-list", "--reverse", "%s..HEAD" % since).split()

    def load(self):
        with open(self.db) as fh:
            return json.load(fh)

    def state_json(self):
        with open(self.state) as fh:
            return json.load(fh)


class FoldTest(unittest.TestCase):
    def setUp(self):
        # the proposals are dated 2026-12-09: keep them from expiring whenever the tests run
        self._hold = (
            fold.HOLD_PASS_S,
            fold.HOLD_MAX_S,
            fold.APPLIED_KEEP_S,
            fold.FLAG_KEEP_S,
        )
        fold.HOLD_PASS_S = fold.HOLD_MAX_S = fold.APPLIED_KEEP_S = fold.FLAG_KEEP_S = (
            1e10
        )
        self.tmp = tempfile.mkdtemp(prefix="gwfold_")
        self.repo = Repo(self.tmp, make_db())
        self.base = self.repo.head()

    def tearDown(self):
        fold.HOLD_PASS_S, fold.HOLD_MAX_S, fold.APPLIED_KEEP_S, fold.FLAG_KEEP_S = (
            self._hold
        )
        shutil.rmtree(self.tmp)

    def titles(self, since=None):
        return [
            self.repo.git("log", "-1", "--format=%s", s)
            for s in self.repo.shas(since or self.base)
        ]


class Commits(FoldTest):
    def test_one_change_per_commit_schema_and_readers(self):
        r = self.repo
        with open(os.path.join(r.root, "other.txt"), "w") as fh:
            fh.write("staged, not ours\n")
        r.git("add", "other.txt")
        r.propose(
            gate("DIGUI-67"),
            code("DIGUI-45", 1828),
            start("DIGUI-45", "2026-12-09T03:36:43Z", made="2026-12-09T04:00:01Z"),
            stop("DIGUI-100", "2026-12-09T09:45:40Z"),
            prop(
                "new_entry",
                "DIGUI-232",
                "2026-12-09T11:00:00Z",
                g2_phase=None,
                transmitting=False,
                utc="2026-12-09T10:50:00Z",
                est_change_utc=[None, "2026-12-09T08:00:00Z"],
            ),
            cpass("DIGUI-125", "2026-12-09T14:07:40Z", 2.9, True),
        )
        rc, out = r.run()
        self.assertEqual(rc, 0, out)
        titles = self.titles()
        self.assertEqual(
            len(titles), 7, titles
        )  # about, gate, code, start, stop, new entry, CHORD pass
        self.assertTrue(
            all(t.startswith("gnss: GuoWang 1202 library: ") for t in titles)
        )
        prev = json.loads(r.git("show", "%s:%s" % (self.base, REL)))
        for sha in r.shas(self.base):
            self.assertEqual(
                r.git("show", "--name-only", "--format=", sha).split(), [REL]
            )
            msg = r.git("log", "-1", "--format=%B", sha)
            self.assertIn(
                "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>", msg
            )
            self.assertIn(
                "Claude-Session: https://claude.ai/code/session_017D6dcfWYBV4FqGeNfnBBve",
                msg,
            )
            cur = json.loads(r.git("show", "%s:%s" % (sha, REL)))
            self.assertTrue(fold.fixed_point(cur), sha)
            changed = [
                n
                for n in set(cur["satellites"]) | set(prev["satellites"])
                if cur["satellites"].get(n) != prev["satellites"].get(n)
            ]
            self.assertLessEqual(len(changed), 1, (msg.splitlines()[0], changed))
            prev = cur
        self.assertEqual(
            r.git("diff", "--cached", "--name-only"), "other.txt"
        )  # commit --only left it staged
        # the schema guowang_db.py and the readers expect
        db = gdb.load(r.db)
        with open(r.db) as fh:
            self.assertEqual(gdb.dumps(db), fh.read())
        fold.validate(db, make_db())
        self.assertEqual(gdb.coded(db)["DIGUI-45"]["g2_phase"], 1828)
        self.assertNotIn(
            "theta_us", db["satellites"]["DIGUI-45"]
        )  # no theta: absent, never null
        table = {
            n: (s["g2_phase"], s["theta_us"] * 1e-6 if "theta_us" in s else None)
            for n, s in db["satellites"].items()
            if s.get("g2_phase") is not None
        }  # gw_ephem_table.load_db
        self.assertIsNone(table["DIGUI-45"][1])
        self.assertIn("satellites", gdb.summary_line(db))
        s100 = db["satellites"]["DIGUI-100"]
        self.assertEqual(s100["status"], "no_transmission")
        self.assertTrue(s100["status_basis"].startswith("site census"))
        self.assertEqual(db["satellites"]["DIGUI-45"]["status"], "transmitting")
        new = db["satellites"]["DIGUI-232"]
        self.assertEqual(
            (new["status"], new["g2_phase"], new["passes"], new["catnum"]),
            ("no_transmission", None, [], 101320),
        )
        self.assertEqual(db["lat_gates"]["DIGUI-67"]["lat_deg"], 59.8)
        self.assertIn(
            ["2026-12-09T14:07:40Z", 2.9, True], db["satellites"]["DIGUI-125"]["passes"]
        )
        self.assertIn(fold.ABOUT_CENSUS.strip(), db["about"])
        # the site copy is the committed file, written through a temporary name
        with open(r.site) as fh, open(r.db) as fh2:
            self.assertEqual(fh.read(), fh2.read())
        self.assertEqual(os.listdir(os.path.dirname(r.site)), ["guowang_1202_db.json"])
        st = r.state_json()
        self.assertEqual(
            len(
                [
                    k
                    for k, v in st["applied"].items()
                    if not v[0].startswith(("already", "reject"))
                ]
            ),
            6,
        )

    def test_rerun_makes_no_commit(self):
        r = self.repo
        r.propose(
            stop("DIGUI-100", "2026-12-09T09:45:40Z"),
            start("DIGUI-100", "2026-12-09T12:00:00Z", made="2026-12-09T12:10:00Z"),
            gate("DIGUI-67"),
            cpass("DIGUI-125", "2026-12-09T14:07:40Z", 2.9, True),
        )
        self.assertEqual(r.run()[0], 0)
        head = r.head()
        rc, out = r.run()
        self.assertEqual((rc, r.head()), (0, head), out)
        os.remove(r.state)  # without the state: the library's content says it is done
        rc, out = r.run()
        self.assertEqual((rc, r.head()), (0, head), out)
        self.assertIn("already", out)

    def test_dry_run_touches_nothing(self):
        r = self.repo
        r.propose(stop("DIGUI-100", "2026-12-09T09:45:40Z"), gate("DIGUI-67"))
        with open(r.db) as fh:
            before = fh.read()
        root = os.path.join(self.tmp, "dry")
        out_dir = os.path.join(root, "fold")
        rc, out = r.run("--dry-run", "--dryrun-root", root, "--out-dir", out_dir)
        self.assertEqual(rc, 0, out)
        self.assertEqual(r.head(), self.base)
        with open(r.db) as fh:
            self.assertEqual(fh.read(), before)
        self.assertFalse(os.path.exists(r.site))
        self.assertFalse(os.path.exists(r.state))
        self.assertFalse(os.path.exists(r.lock))
        for f in (
            "guowang_1202_db.json",
            "diff.txt",
            "flags.json",
            "fold_state.json",
            "fold.log",
        ):
            self.assertTrue(os.path.exists(os.path.join(out_dir, f)), f)
        commits = sorted(os.listdir(os.path.join(out_dir, "commits")))
        self.assertEqual(len(commits), 3, commits)  # about, gate, stop
        with open(os.path.join(out_dir, "guowang_1202_db.json")) as fh:
            self.assertEqual(
                json.load(fh)["satellites"]["DIGUI-100"]["status"], "no_transmission"
            )
        with self.assertRaises(SystemExit):
            with contextlib.redirect_stderr(io.StringIO()):
                r.run(
                    "--dry-run",
                    "--dryrun-root",
                    root,
                    "--out-dir",
                    os.path.join(self.tmp, "elsewhere"),
                )


class Passes(FoldTest):
    def test_cap_totals_and_retrim(self):
        r = self.repo
        db = r.load()
        e = db["satellites"]["DIGUI-125"]
        old = [
            ["2026-11-%02dT00:00:00Z" % d, 3.0, d % 3 != 0] for d in range(4, 14)
        ]  # 10 old passes
        e["passes"] = sorted(e["passes"] + old)
        gdb.update(db, {}, {}, {}, 4.0, None)
        gdb.save(db, r.db)
        r.git("commit", "-q", "--only", "-m", "12 passes", "--", REL)
        base = r.head()
        new = [
            cpass("DIGUI-125", "2026-12-0%dT14:00:00Z" % d, 2.0, True)
            for d in (1, 2, 3)
        ]
        r.propose(*new)
        rc, out = r.run()
        self.assertEqual(rc, 0, out)
        got = r.load()
        e = got["satellites"]["DIGUI-125"]
        self.assertEqual(len(e["passes"]), fold.PASS_CAP)
        self.assertIn(
            ["2026-11-22T00:09:49Z", 1.85, True], e["passes"]
        )  # the code reference's pass
        allp = sorted(
            old
            + [
                ["2026-11-03T01:14:11Z", 3.6, True],
                ["2026-11-22T00:09:49Z", 1.85, True],
            ]
            + [["2026-12-0%dT14:00:00Z" % d, 2.0, True] for d in (1, 2, 3)]
        )
        tot = got["pass_totals"]["DIGUI-125"]
        self.assertEqual(e["passes_found"] + tot[0], sum(1 for p in allp if p[2]))
        self.assertEqual(e["passes_silent"] + tot[1], sum(1 for p in allp if not p[2]))
        self.assertEqual(
            (
                e["passes"][0][0]
                if e["passes"][0][0] != "2026-11-22T00:09:49Z"
                else e["passes"][1][0]
            ),
            tot[2],
        )
        self.assertEqual(
            len(r.shas(base)), 2
        )  # about + one bookkeeping commit for the three passes and the trim
        # guowang_db.py update puts the old passes back: the next fold trims again, totals unchanged
        back = r.load()
        gdb.update(back, {"DIGUI-125": {p[0]: p for p in old}}, {}, {}, 4.0, None)
        gdb.save(back, r.db)
        r.git("commit", "-q", "--only", "-m", "reduce-log passes back", "--", REL)
        mid = r.head()
        rc, out = r.run()
        self.assertEqual(rc, 0, out)
        again = r.load()
        self.assertEqual(again["pass_totals"]["DIGUI-125"], tot)
        self.assertEqual(again["satellites"]["DIGUI-125"]["passes"], e["passes"])
        self.assertEqual(len(r.shas(mid)), 1)
        self.assertIn("trimmed", self.titles(mid)[0])

    def test_chord_beyond_5_deg_never_flips(self):
        r = self.repo
        r.propose(
            cpass("DIGUI-125", "2026-12-09T14:07:40Z", 7.5, False),
            cpass("DIGUI-100", "2026-12-09T13:00:00Z", 12.0, False),
        )
        with open(
            os.path.join(self.tmp, "chord", "chord_crossings_20261209T1443Z.jsonl"), "w"
        ) as fh:
            for sep, outcome, amb in (
                (2.0, "no_power", None),
                (3.0, "power_no_lane", None),
                (12.0, "power_no_lane", None),
                (1.0, "power_no_lane", [67066]),
            ):
                c = dict(
                    schema=fold.CHORD_SCHEMA,
                    catnum=67065,
                    name="HULIANWANG DIGUI-125",
                    t_ca_utc="2026-12-09T14:07:40Z",
                    sep_deg=sep,
                    outcome=outcome,
                    prn=None,
                    lane_coh=None,
                    floors=0.97,
                    floors_baseline=0.98,
                )
                if amb:
                    c["ambiguous_with"] = amb
                fh.write(json.dumps(c) + "\n")
        with open(
            os.path.join(self.tmp, "gx10", "gx10_codes_20261205.jsonl"), "w"
        ) as fh:
            for g2, att in (
                (1157, []),
                (1835, []),
                (1500, [{"catnum": 67065, "name": "DIGUI-125"}]),
            ):
                fh.write(
                    json.dumps(
                        dict(
                            schema=fold.GX10_SCHEMA,
                            day="2026-12-05",
                            g2_phase=g2,
                            prn=g2 + 1,
                            n_rows=10,
                            first_utc="2026-12-05T12:47:10Z",
                            last_utc="2026-12-05T20:37:55Z",
                            runs=[],
                            attributed=att,
                            searched=True,
                        )
                    )
                    + "\n"
                )
        rc, out = r.run()
        self.assertEqual(rc, 0, out)
        db = r.load()
        self.assertEqual(db["satellites"]["DIGUI-125"]["status"], "transmitting")
        self.assertEqual(db["satellites"]["DIGUI-100"]["status"], "transmitting")
        self.assertEqual(
            self.titles(),
            ["gnss: GuoWang 1202 library: describe the site census fields"],
        )
        flags = r.state_json()["flags"].values()
        self.assertEqual(
            [
                (f["sat"], f["sep_deg"])
                for f in flags
                if f["kind"] == "flag_power_no_code"
            ],
            [("DIGUI-125", 3.0)],
        )
        self.assertEqual(
            [f["g2"] for f in flags if f["kind"] == "flag_gx10_unheld_code"], [1157]
        )

    def test_disagreeing_pass_held_until_the_census_agrees(self):
        r = self.repo
        p = cpass("DIGUI-125", "2026-12-09T14:07:40Z", 2.9, False)
        r.propose(p)
        r.run()
        db = r.load()
        self.assertEqual(db["satellites"]["DIGUI-125"]["status"], "transmitting")
        st = r.state_json()
        self.assertEqual([x["id"] for x in st["pending"]], [p["id"]])
        r.propose(
            stop("DIGUI-125", "2026-12-09T13:58:20Z", made="2026-12-09T15:40:00Z")
        )
        head = r.head()
        r.run()
        db = r.load()
        self.assertEqual(db["satellites"]["DIGUI-125"]["status"], "no_transmission")
        self.assertIn(
            ["2026-12-09T14:07:40Z", 2.9, False],
            db["satellites"]["DIGUI-125"]["passes"],
        )
        self.assertEqual(len(r.shas(head)), 2)  # the stop, then the pass
        self.assertEqual(r.state_json()["pending"], [])


class Gates(FoldTest):
    def test_gated_satellite_never_silent_south_of_its_line(self):
        r = self.repo
        chord_only = stop(
            "DIGUI-125",
            "2026-12-09T14:07:40Z",
            evidence=["chord no_power 14:07:40Z 2.9deg"],
        )
        r.propose(
            gate("DIGUI-125"),
            cpass("DIGUI-125", "2026-12-09T14:07:40Z", 2.9, False),
            chord_only,
            code("DIGUI-67", 1695),
            start("DIGUI-67", "2026-12-09T02:26:52Z", made="2026-12-09T04:00:02Z"),
        )
        r.propose(gate("DIGUI-67"))
        rc, out = r.run()
        self.assertEqual(rc, 0, out)
        db = r.load()
        self.assertEqual(db["satellites"]["DIGUI-125"]["status"], "transmitting")
        self.assertNotIn(
            ["2026-12-09T14:07:40Z", 2.9, False],
            db["satellites"]["DIGUI-125"]["passes"],
        )
        self.assertIsNone(db["satellites"]["DIGUI-67"]["g2_phase"])  # held_gated
        self.assertEqual(db["satellites"]["DIGUI-67"]["status"], "transmitting")
        st = r.state_json()
        self.assertEqual(
            sorted(x["held"] for x in st["pending"]),
            [
                "code of a latitude-gated satellite",
                "stop of a gated satellite without a site miss",
            ],
        )
        kinds = {f["kind"] for f in st["flags"].values()}
        self.assertTrue({"held_gated", "held_gated_stop"} <= kinds, kinds)
        # a stop judged on site misses (the census counts gate-on seconds only) goes through
        r.propose(
            stop("DIGUI-125", "2026-12-09T15:00:00Z", made="2026-12-09T15:10:00Z")
        )
        r.run()
        self.assertEqual(
            r.load()["satellites"]["DIGUI-125"]["status"], "no_transmission"
        )
        # coord lifts the hold on gated codes
        r.run("--allow-gated-codes")
        self.assertEqual(r.load()["satellites"]["DIGUI-67"]["g2_phase"], 1695)

    def test_declared_gate_kept_over_learned(self):
        r = self.repo
        r.propose(
            gate("DIGUI-67"),
            gate("DIGUI-67", 58.0, "learned", made="2026-12-09T05:00:00Z"),
        )
        r.run()
        self.assertEqual(r.load()["lat_gates"]["DIGUI-67"]["kind"], "declared")


class Codes(FoldTest):
    def test_conflict_theta_and_chord_slot(self):
        r = self.repo
        r.propose(code("DIGUI-43", 999))  # made against no code, the library has 1828
        r.propose(
            prop(
                "theta",
                "DIGUI-100",
                "2026-12-09T12:00:00Z",
                theta_us=1.873,
                measured_utc="2026-12-09T11:00:00Z",
                source="site census: full-pass fits",
                note="theta_lib 1.500 us",
            )
        )
        r.propose(code("DIGUI-45", 1700))
        rc, out = r.run()
        db = r.load()
        self.assertEqual(db["satellites"]["DIGUI-43"]["g2_phase"], 1828)
        self.assertEqual(db["satellites"]["DIGUI-100"]["theta_us"], 1.5)
        self.assertEqual(db["satellites"]["DIGUI-45"]["g2_phase"], 1700)
        kinds = {f["kind"] for f in r.state_json()["flags"].values()}
        self.assertTrue(
            {"code_conflict", "held_theta", "flag_chord_slot"} <= kinds, kinds
        )
        r.run("--apply-theta")
        e = r.load()["satellites"]["DIGUI-100"]
        self.assertEqual(
            (e["theta_us"], e["measured_utc"], e["g2_phase"]),
            (1.873, "2026-12-09T11:00:00Z", 123),
        )
        for k in fold.THETA_DROP:
            self.assertNotIn(k, e)

    def test_chord_prns_list(self):
        r = self.repo
        path = os.path.join(self.tmp, "prns.json")
        with open(path, "w") as fh:
            json.dump({"prns": [1701]}, fh)
        r.propose(code("DIGUI-45", 1700))
        r.run("--chord-prns", path)
        kinds = {f["kind"] for f in r.state_json()["flags"].values()}
        self.assertNotIn("flag_chord_slot", kinds)

    def test_census_verdicts_capped(self):
        r = self.repo
        props = []
        for k in range(10):
            t = "2026-12-%02dT10:00:00Z" % (10 + k)
            props.append((stop if k % 2 == 0 else start)("DIGUI-125", t, made=t))
        r.propose(*props)
        r.run()
        vs = r.load()["verdicts"]["DIGUI-125"]
        self.assertEqual(
            sum(1 for v in vs if v[2].startswith("site census")),
            fold.CENSUS_VERDICTS_KEPT,
        )
        self.assertEqual(
            vs[0][2], "clipping monitor: the 1268 MHz lobe without the 1202 MHz lobe"
        )
        self.assertEqual(r.load()["satellites"]["DIGUI-125"]["status"], "transmitting")


class Checks(FoldTest):
    def test_migration_digui47(self):
        r = self.repo
        db = r.load()
        db["satellites"]["DIGUI-47"] = copy.deepcopy(DIGUI_47)
        gdb.save(db, r.db)
        r.git("commit", "-q", "--only", "-m", "hand edit", "--", REL)
        base = r.head()
        self.assertFalse(fold.fixed_point(r.load()))
        rc, out = r.run()
        self.assertEqual((rc, r.head()), (1, base), out)
        self.assertIn(
            "not_fixed_point", {f["kind"] for f in r.state_json()["flags"].values()}
        )
        rc, out = r.run("--migrate")
        self.assertEqual(rc, 0, out)
        self.assertIn("DIGUI-47", self.titles(base)[0])
        db = r.load()
        e = db["satellites"]["DIGUI-47"]
        self.assertEqual(
            (e["status"], e["last_observed_utc"], e["g2_phase"]),
            ("transmitting", None, 1605),
        )
        self.assertEqual(
            db["verdicts"]["DIGUI-47"][0][:2], ["2026-12-09T03:14:56Z", True]
        )
        self.assertTrue(
            db["verdicts"]["DIGUI-47"][0][2].startswith("site standalone (cx40) decode")
        )
        self.assertTrue(fold.fixed_point(db))

    def test_hand_formatted_library_aborts(self):
        r = self.repo
        with open(r.db, "w") as fh:
            json.dump(make_db(), fh, indent=2)
        r.git("commit", "-q", "--only", "-m", "reformat", "--", REL)
        head = r.head()
        rc, out = r.run()
        self.assertEqual((rc, r.head()), (1, head), out)
        self.assertIn("dumps() form", out)

    def test_new_entry_with_code(self):
        r = self.repo
        r.propose(
            prop(
                "new_entry",
                "DIGUI-232",
                "2026-12-09T11:00:00Z",
                g2_phase=1700,
                transmitting=True,
                utc="2026-12-09T10:50:00Z",
                theta_us=None,
                orbit="tle",
                source="site census: 400 s track",
                sep_deg=40.1,
                evidence=["site census track"],
            )
        )
        rc, out = r.run()
        self.assertEqual(rc, 0, out)
        e = r.load()["satellites"]["DIGUI-232"]
        self.assertEqual(
            (e["status"], e["g2_phase"], e["passes"]),
            ("transmitting", 1700, [["2026-12-09T10:50:00Z", 40.1, True]]),
        )
        self.assertNotIn("theta_us", e)
        self.assertTrue(fold.fixed_point(r.load()))

    def test_uncommitted_edit_and_wrong_branch_abort(self):
        r = self.repo
        r.propose(stop("DIGUI-100", "2026-12-09T09:45:40Z"))
        db = r.load()
        db["satellites"]["DIGUI-100"]["note"] = "hand"
        gdb.save(db, r.db)
        rc, out = r.run()
        self.assertEqual((rc, r.head()), (1, self.base), out)
        self.assertIn("uncommitted", out)
        r.git("checkout", "-q", "--", REL)
        r.git("checkout", "-q", "-b", "other")
        rc, out = r.run()
        self.assertEqual((rc, r.head()), (1, self.base), out)

    def test_lock_contention(self):
        r = self.repo
        r.propose(stop("DIGUI-100", "2026-12-09T09:45:40Z"))
        with open(r.lock, "a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            rc, out = r.run()
        self.assertEqual((rc, r.head()), (0, self.base), out)
        self.assertIn("busy", out)
        self.assertFalse(os.path.exists(r.state))
        rc, out = r.run()
        self.assertEqual(rc, 0, out)
        self.assertNotEqual(r.head(), self.base)

    def test_bad_lines_and_gnss_broker(self):
        r = self.repo
        with open(os.path.join(r.props, "proposals_20261209.jsonl"), "w") as fh:
            fh.write(
                "not json\n"
                + json.dumps(dict(schema="other/1", id="p-000000000000"))
                + "\n"
            )
            fh.write(json.dumps(stop("DIGUI-100", "2026-12-09T09:45:40Z")) + "\n")
            fh.write(
                json.dumps(stop("DIGUI-125", "2026-12-09T09:45:40Z"))[:40]
            )  # partial line: not yet read
        rc, out = r.run()
        self.assertEqual(rc, 0, out)
        st = r.state_json()
        self.assertEqual(st["bad_lines"], 2)
        self.assertEqual(
            r.load()["satellites"]["DIGUI-100"]["status"], "no_transmission"
        )
        self.assertEqual(r.load()["satellites"]["DIGUI-125"]["status"], "transmitting")
        broker = os.path.join(self.tmp, "gnss-broker", "guowang_1202_db.json")
        os.makedirs(os.path.dirname(broker))
        shutil.copy(r.db, broker)
        rc, out = r.run("--db", broker)
        self.assertEqual(rc, 1, out)
        self.assertIn("gnss-broker", out)


class ReviewFixes(FoldTest):
    """The 12-09 review: a concurrent writer is never overwritten, learned gates wait and can be
    withdrawn, a site theta on a code proposal is held unless it is the entry's first, no entry
    under a placeholder name.
    """

    def edit_between(self, also=None):
        """Patch gather() to write a hand verdict (another writer, no lock) after checks()."""
        r, orig = self.repo, fold.Fold.gather

        def gather(this):
            d = r.load()
            d.setdefault("verdicts", {}).setdefault("DIGUI-43", []).append(
                ["2026-12-09T12:00:00Z", False, "coord hand verdict"]
            )
            with open(r.db, "w") as fh:
                fh.write(gdb.dumps(d))
            if also:
                also()
            return orig(this)

        fold.Fold.gather = gather
        self.addCleanup(setattr, fold.Fold, "gather", orig)

    def test_concurrent_edit_is_never_overwritten(self):
        r = self.repo
        r.propose(stop("DIGUI-100", "2026-12-09T09:00:00Z"))
        self.edit_between()
        rc, out = r.run()
        self.assertEqual(rc, 1, out)
        self.assertIn("changed on disk", out)
        self.assertIn(
            "DIGUI-43", r.load().get("verdicts", {})
        )  # the other writer's edit stays
        self.assertFalse(
            any("DIGUI-100" in t for t in self.titles())
        )  # no commit over it
        kinds = {f["kind"] for f in r.state_json()["flags"].values()}
        self.assertIn("concurrent_edit", kinds)

    def test_failed_commit_restores_only_its_own_candidate(self):
        r = self.repo
        r.propose(stop("DIGUI-100", "2026-12-09T09:00:00Z"))
        lock = os.path.join(r.root, ".git", "index.lock")
        open(lock, "w").close()  # another git process: the commit fails
        rc, out = r.run()
        os.remove(lock)
        self.assertEqual(rc, 1, out)
        self.assertEqual(
            r.git("status", "--porcelain"), ""
        )  # the committed bytes are back
        rc, out = r.run()
        self.assertEqual(rc, 0, out)
        self.assertEqual(
            r.load()["satellites"]["DIGUI-100"]["status"], "no_transmission"
        )

    def test_learned_gate_waits_and_is_withdrawn(self):
        r = self.repo
        young = prop(
            "gate",
            "DIGUI-45",
            "2026-12-09T12:00:00Z",
            lat_gate=dict(
                lat_deg=59.7,
                kind="learned",
                evidence="2 switch latitudes",
                utc="2026-12-09T11:50:00Z",
            ),
        )
        r.propose(young)
        r.run()
        self.assertNotIn(
            "DIGUI-45", r.load().get("lat_gates", {})
        )  # census-only until it stands
        old = prop(
            "gate",
            "DIGUI-45",
            "2026-12-17T12:00:00Z",
            lat_gate=dict(
                lat_deg=59.7,
                kind="learned",
                evidence="2 switch latitudes",
                utc="2026-12-09T11:50:00Z",
            ),
        )
        r.propose(old)
        r.run()
        self.assertEqual(r.load()["lat_gates"]["DIGUI-45"]["lat_deg"], 59.7)
        r.propose(code("DIGUI-45", 1828, made="2026-12-17T13:00:00Z"))
        r.run()
        self.assertIsNone(r.load()["satellites"]["DIGUI-45"]["g2_phase"])  # held_gated
        r.propose(
            prop(
                "gate_withdrawn",
                "DIGUI-45",
                "2026-12-17T14:00:00Z",
                lat_gate=dict(lat_deg=59.7, kind="learned"),
                utc="2026-12-17T13:50:00Z",
                evidence=["site A 12-17T13:40Z el40 track 48.5-55.0 N"],
            )
        )
        rc, out = r.run()
        self.assertEqual(rc, 0, out)
        db = r.load()
        self.assertNotIn("DIGUI-45", db.get("lat_gates", {}))
        self.assertEqual(
            db["satellites"]["DIGUI-45"]["g2_phase"], 1828
        )  # the held code goes through
        self.assertTrue(any("withdrawn" in t for t in self.titles()))
        self.assertTrue(fold.fixed_point(db))

    def test_declared_gate_is_not_withdrawn(self):
        r = self.repo
        r.propose(gate("DIGUI-67"))
        r.run()
        r.propose(
            prop(
                "gate_withdrawn",
                "DIGUI-67",
                "2026-12-10T00:00:00Z",
                lat_gate=dict(lat_deg=59.8, kind="learned"),
                utc="2026-12-10T00:00:00Z",
            )
        )
        r.run()
        self.assertEqual(r.load()["lat_gates"]["DIGUI-67"]["kind"], "declared")

    def test_site_theta_on_a_first_code_is_applied(self):
        r = self.repo
        r.propose(code("DIGUI-45", 1700, theta=6.73))
        r.run()
        e = r.load()["satellites"]["DIGUI-45"]
        self.assertEqual((e["g2_phase"], e["theta_us"]), (1700, 6.73))
        msg = r.git("log", "-1", "--format=%B")
        self.assertNotIn("No theta", msg)
        self.assertIn("not a CHORD pass", msg)

    def test_site_theta_replacing_a_library_theta_is_held(self):
        r = self.repo
        r.propose(code("DIGUI-43", 1900, old_g2=1828, theta=6.73))
        r.run()
        e = r.load()["satellites"]["DIGUI-43"]
        self.assertEqual(e["g2_phase"], 1900)
        self.assertNotIn("theta_us", e)
        self.assertIn("site theta is held", r.git("log", "-1", "--format=%B"))

    def test_first_theta_is_applied_from_older_passes(self):
        """A theta for an entry with none goes in without --apply-theta, even when measured
        before the code reference, which keeps its measured_utc."""
        r = self.repo
        r.propose(code("DIGUI-45", 1700))
        r.run()
        r.propose(
            prop(
                "theta",
                "DIGUI-45",
                "2026-12-09T12:00:00Z",
                theta_us=6.06,
                measured_utc="2026-12-09T01:00:00Z",
                source="site rows backfill",
            )
        )
        r.run()
        e = r.load()["satellites"]["DIGUI-45"]
        self.assertEqual(
            (e["theta_us"], e["measured_utc"], e["g2_phase"]),
            (6.06, "2026-12-09T03:36:43Z", 1700),
        )

    def test_no_entry_under_a_placeholder_name(self):
        r = self.repo
        r.propose(
            prop(
                "new_entry",
                "GUOWANG-30 OBJECT C",
                "2026-12-09T11:00:00Z",
                transmitting=False,
                utc="2026-12-09T10:50:00Z",
                g2_phase=None,
            )
        )
        r.run()
        self.assertNotIn("GUOWANG-30 OBJECT C", r.load()["satellites"])


if __name__ == "__main__":
    unittest.main()
