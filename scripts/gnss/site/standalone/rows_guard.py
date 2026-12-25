#!/usr/bin/env python3
"""The free space of the disk that holds the standalone's rows (cron, every 5 min).

Below --alarm-gb the status says so; below --stop-gb the row loggers (--unit) are stopped, and stay
stopped until someone starts them: the disk is also this host's system disk.

    RUN/rows_guard.json    {at, free_gb, alarm, stopped}
"""
import argparse
import json
import os
import subprocess
import time


def verdict(free_gb, alarm_gb, stop_gb):
    return "stop" if free_gb < stop_gb else "alarm" if free_gb < alarm_gb else "ok"


def active(unit):
    return subprocess.run(["systemctl", "--user", "is-active", "-q", unit]).returncode == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="/home/kvand/gnss/standalone/run")
    ap.add_argument("--rows", default="/var/tmp/kvand-sa/rows")
    ap.add_argument("--unit", default="sa-obs.service")
    ap.add_argument("--alarm-gb", type=float, default=1700.0)
    ap.add_argument("--stop-gb", type=float, default=1000.0)
    a = ap.parse_args()
    # cron has no session: the user manager's socket is still where it always is
    os.environ.setdefault("XDG_RUNTIME_DIR", "/run/user/%d" % os.getuid())
    s = os.statvfs(a.rows)
    free = s.f_bavail * s.f_frsize / 1e9
    v = verdict(free, a.alarm_gb, a.stop_gb)
    stopped = v == "stop" and active(a.unit)
    if stopped:
        subprocess.run(["systemctl", "--user", "stop", a.unit], check=True)
    if v != "ok":
        print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "%.0f GB free: %s%s"
              % (free, v, ", %s stopped" % a.unit if stopped else ""), flush=True)
    path = os.path.join(a.run, "rows_guard.json")
    with open(path + ".tmp", "w") as fh:
        json.dump(dict(at=round(time.time()), free_gb=round(free, 1), alarm=v != "ok", stopped=not active(a.unit)), fh)
    os.replace(path + ".tmp", path)


if __name__ == "__main__":
    main()
