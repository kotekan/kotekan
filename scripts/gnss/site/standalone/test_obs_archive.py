"""obs_archive.py: closed days reach the archive whole, and no row goes without a verified copy."""
import fcntl
import io
import json
import os
import subprocess
import sys
import tarfile

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import obs_archive as O  # noqa: E402

NOW = 1798100000.0  # 2026-12-24 08:13Z
OLD = NOW - 86400.0


def put(path, data, t=OLD):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(data)
    os.utime(path, (t, t))


def unzstd(path):
    return subprocess.run(["zstd", "-dcq", path], stdout=subprocess.PIPE, check=True).stdout


@pytest.fixture
def site(tmp_path):
    run, root = str(tmp_path / "run"), str(tmp_path / "cs00" / "site")
    os.makedirs(os.path.dirname(root))
    put(run + "/obs/gps_l5_20261223.jsonl", "".join('{"prn": %d}\n' % (i * i % 9973) for i in range(300000)).encode())
    put(run + "/obs/gps_l5_20261224.jsonl", b"today\n", NOW)
    put(run + "/obs/gps_l5.log", b"no day\n")
    put(run + "/gw/csk/gw_csk_20261223.jsonl", b"csk\n")
    put(run + "/symlog/l2p/20261223/a.sym", b"\x00\x01" * 5000)
    put(run + "/symlog/l2p/20261223/a.json", b"{}")
    put(run + "/cs/halves/cs_823_20261223T140204.bin", b"\x07" * 999)
    lines = [json.dumps({"prn": 1, "t_unix": t}) + "\n" for t in (OLD - 86400, OLD, OLD + 1, NOW)]
    put(run + "/gw/decoded.jsonl", "".join(lines).encode() + b'{"prn": 1, "t_uni')
    a = O.parser().parse_args(["--run", run, "--root", root, "--spool", str(tmp_path / "spool"), "--mbps", "0",
                               "--read-mbps", "0", "--lock", str(tmp_path / "lock"), "--lock-wait", "0"])
    return a, lines


def test_closed_days_are_archived_whole(site):
    a, lines = site
    r = O.run(a, NOW)
    assert not r["errors"] and not r["clash"] and r["waiting"] == 0
    d = a.root + "/202612/"
    assert sorted(os.listdir(d)) == [
        "cs_halves_20261223.tar.zst", "gps_l5_20261223.jsonl.zst", "gw_csk_20261223.jsonl.zst",
        "gw_decoded_20261222.jsonl.zst", "gw_decoded_20261223.jsonl.zst", "symlog_l2p_20261223.tar.zst"]
    assert unzstd(d + "gps_l5_20261223.jsonl.zst") == open(a.run + "/obs/gps_l5_20261223.jsonl", "rb").read()
    assert unzstd(d + "gw_decoded_20261223.jsonl.zst").decode() == "".join(lines[1:3])
    t = tarfile.open(fileobj=io.BytesIO(unzstd(d + "symlog_l2p_20261223.tar.zst")))
    assert t.extractfile("20261223/a.sym").read() == b"\x00\x01" * 5000 and len(t.getnames()) == 2
    assert not os.listdir(a.spool)
    assert O.run(a, NOW)["archived"] == 0


def test_a_file_still_being_written_waits(site):
    a, _ = site
    os.utime(a.run + "/obs/gps_l5_20261223.jsonl", (NOW - 60, NOW - 60))
    O.run(a, NOW)
    assert not os.path.exists(a.root + "/202612/gps_l5_20261223.jsonl.zst")


def test_a_bad_copy_is_reported_and_never_written_over(site):
    a, _ = site
    dst = a.root + "/202612/gps_l5_20261223.jsonl.zst"
    put(dst, b"not this")
    r = O.run(a, NOW)
    assert r["clash"] == ["gps_l5_20261223.jsonl.zst"] and open(dst, "rb").read() == b"not this"
    late = NOW + 61 * 86400
    r = O.run(a, late)
    assert "gps_l5_20261223.jsonl" in r["kept_past_expiry"] and os.path.exists(a.run + "/obs/gps_l5_20261223.jsonl")


def test_a_damaged_copy_is_not_recorded(site, monkeypatch):
    a, _ = site
    whole = O.copy

    def bad(src, dst, mbps):
        whole(src, dst, mbps)
        with open(dst, "r+b") as fh:
            fh.seek(os.path.getsize(dst) // 2)
            b = fh.read(1)
            fh.seek(-1, 1)
            fh.write(bytes([b[0] ^ 0xFF]))

    monkeypatch.setattr(O, "copy", bad)
    r = O.run(a, NOW)
    assert "gps_l5_20261223.jsonl.zst" in r["clash"] and "gps_l5_20261223.jsonl.zst" not in O.read_json(
        a.run + "/obs_archive_ledger.json")


@pytest.mark.parametrize("break_it", ["none", "copy gone", "copy short", "source changed", "ledger gone"])
def test_rows_expire_only_with_a_verified_copy(site, monkeypatch, break_it):
    a, _ = site
    O.run(a, NOW)
    src, dst = a.run + "/obs/gps_l5_20261223.jsonl", a.root + "/202612/gps_l5_20261223.jsonl.zst"
    assert os.path.exists(src)
    monkeypatch.setattr(O, "archive", lambda it, a: None)
    if break_it == "copy gone":
        os.unlink(dst)
    elif break_it == "copy short":
        os.truncate(dst, 10)
    elif break_it == "source changed":
        put(src, b"other")
    elif break_it == "ledger gone":
        os.unlink(a.run + "/obs_archive_ledger.json")
    O.run(a, NOW + 61 * 86400)
    assert os.path.exists(src) == (break_it != "none")
    assert os.path.exists(a.run + "/gw/csk/gw_csk_20261223.jsonl")


def test_it_waits_for_the_other_jobs_on_cs00(site):
    a, _ = site
    with open(a.lock, "a") as other:
        fcntl.flock(other, fcntl.LOCK_EX)
        r = O.run(a, NOW)
        assert r["busy"] and r["waiting"] == 6 and not os.listdir(a.root) and not os.listdir(a.spool)
    assert O.run(a, NOW)["archived"] == 6


def test_dry_run_changes_nothing(site):
    a, _ = site
    a.dry_run = True
    O.run(a, NOW)
    assert not os.path.exists(a.root) and not os.path.exists(a.run + "/obs_archive_ledger.json")


def test_no_mount_is_an_error(site, tmp_path):
    a, _ = site
    a.root = str(tmp_path / "absent" / "site")
    with pytest.raises(OSError):
        O.run(a, NOW)
