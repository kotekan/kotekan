#!/usr/bin/env python3
"""site_render.py NODE.yaml [--preview-cores] [--force]: render the gx10's standalone receiver (this branch's
config/bladerf_gnss.yaml and ../systemd, ../nav_decode, ../broker) for the copy on a CHORD site node.

Writes, under ROOT (~/gnss/standalone):
  render/units/            the user units, for ~/.config/systemd/user (installing them is KV's go)
  run/systemd/nav_decode/  the decoders' settings, which the units read
  config/bladerf_site.yaml kotekan's config
  run/broker/chains_l5.yaml the broker's
  run/site.env             GNSS_SITE for the table units, once NODE.yaml gives the position
A config file that has changed since the last render (the bootstrap writes the site into the broker yaml) is
not overwritten: the render stops, unless --force.

Why the gx10's files cannot be used as they are:
- ~/.config/systemd/user is in the NFS home that every site host shares, and already holds the VM stack's
  gnss-broker.service and gnss-viewer.service. Every unit is renamed gnss-X -> sa-X (the gw-/cs- tables
  -> sa-gw-/sa-cs-, gnss.target -> sa.target) with every reference to it, and gets ConditionHost.
- ~/.cache/kotekan_gps is the live CHORD broker's BRDC store; a second writer there once blanked the fleet's sky
  for 45 min. Every unit runs with HOME=ROOT/home (python's expanduser reads $HOME; ssh does not, so ssh keys
  still come from the real home).
- Paths: the gx10's worktree, state dir, venvs and system python map to the site's (MAP); kotekan runs a
  deployed copy (ROOT/bin/kotekan, never a build dir on NFS).
- Feeds: the gx10 pushes its outboxes through the tunnel into the VM's /home/gnss_tunnel/oddsats/gx10_nav/.
  Here the outboxes are in the NFS home, which the VM reads, so the pushes go (pointing the VM's readers at
  them is a CHORD-side step, KV's go). The nav-symbol tunnel stays, retargeted from the gx10's gateway to the
  gnss VM: GnssNavSymbolSend keeps 127.0.0.1:12080, and the VM relay is unchanged.
- gnss-sky serves the site position at /api/config: it binds to NODE.yaml's sky_bind, else 127.0.0.1.
- Cores and GPU come from NODE.yaml's core_map and gpu_id; --preview-cores leaves the gx10's.
- NODE.yaml's unit_cpus, when set, is every unit's CPUAffinity except kotekan's, which pins its own threads:
  the node's CPUs that share no physical core with kotekan's input chain and pool. Every unit but kotekan's
  also runs with one BLAS thread: numpy's pool is otherwise one worker per allowed CPU, and a call wakes them
  on kotekan's cores too.
- NODE.yaml's stage_name_cores gives a stage, by its config name, its own cpu_affinity (the node's cores).
- NODE.yaml's buffer_frames sets a buffer's num_frames, by its config name: the front end's depth in frames.
- NODE.yaml's prn_swaps replaces PRNs in an anchored PRN list ({anchor: {old: new}}), for a satellite the
  gx10's list lacks (R13's L3OC, 12-11), so the node boots on it instead of a post after every restart.
- NODE.yaml's mirror: false drops the raw L2 mirror (its kotekan section, the mirror units, mirror_freq_ids);
  sq_line: false drops the codeless squared lines (its kotekan section and sa-sq-line.service). Both retired on
  cx40 12-22 (KV: 1.8 + 0.7 cores, no node had taken MIRR since 12-16 and nothing read MPHS).
- NODE.yaml's cs_prior, when set, is the CentiSpace prior that cs_pass_feed and cs_corr_apply read in place of
  the site's own outbox/gx10_cs_orbit.json (the gx10's, until the site's cs_orbit_product has 3 days of logs).
Fails (exit 2) on anything gx10-specific left after the mapping.
"""
import argparse
import os
import re
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)  # scripts/gnss/site/standalone
ROOT = "/home/kvand/gnss/standalone"
WT = "/home/kvand/gnss/standalone-wt"
BUNDLE = WT + "/scripts/gnss/site/standalone"
RUN = ROOT + "/run"
# Longer gx10 paths first: code the bundle carries, then state.
MAP = [
    ("/home/lwlab/gnss/wt-chord-gnss/build-rel/kotekan/kotekan", ROOT + "/bin/kotekan"),
    ("/home/lwlab/gnss/wt-chord-gnss/config/bladerf_gnss.yaml", ROOT + "/config/bladerf_site.yaml"),
    ("/home/lwlab/gnss/wt-chord-gnss", WT),
    ("/home/lwlab/gnss/bladerf/run_obs.sh", BUNDLE + "/run_obs.sh"),
    ("/home/lwlab/gnss/bladerf/run_viewer.sh", BUNDLE + "/run_viewer.sh"),
    ("/home/lwlab/gnss/bladerf/cs/feed/outbox", RUN + "/cs/feed/outbox"),
    ("/home/lwlab/gnss/bladerf/cs/feed", BUNDLE + "/cs/feed"),
    ("/home/lwlab/gnss/bladerf/gw/feed", BUNDLE + "/gw/feed"),
    ("/home/lwlab/.cache/kotekan_gps", ROOT + "/home/.cache/kotekan_gps"),
    ("/home/lwlab/gnss/bladerf", RUN),
    ("%h/gnss/bladerf", RUN),
    ("/home/lwlab/gnss/venv-ft/bin/python", ROOT + "/venv-ft/bin/python"),
    ("/usr/bin/python3", ROOT + "/venv/bin/python3"),
]
# PATH: the gx10's run_obs.sh and run_viewer.sh call a bare python3, which is the system's (no numpy) on a node.
ENV = ["HOME=%s/home" % ROOT, "PATH=%s/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" % ROOT, "GNSS_BLADERF_DIR=" + RUN, "GNSS_SITE_YAML=%s/broker/chains_l5.yaml" % RUN,
       "GNSS_OBS_DIR=%s/obs" % RUN, "GNSS_CS_DIR=%s/cs" % RUN]
ONE_BLAS_THREAD = ["OPENBLAS_NUM_THREADS=1", "OMP_NUM_THREADS=1", "MKL_NUM_THREADS=1"]
PUSH = re.compile(r" --push\b| --dest \S+| --ssh-config \S+")
TUNNEL_CMD = ("ExecStart=/usr/bin/ssh -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 "
              "-o ServerAliveCountMax=4 -N -L 127.0.0.1:12080:127.0.0.1:12080 gnss")
LEFTOVER = re.compile(r"/home/lwlab|%h/|wt-chord-gnss|chord_gnss_tunnel|gnss_tunnel|chord-gnss|0\.0\.0\.0")


def rename(name):
    if name == "gnss.target":
        return "sa.target"
    if name.startswith("gnss-"):
        return "sa-" + name[len("gnss-"):]
    if name.startswith(("gw-", "cs-")):
        return "sa-" + name
    if name.startswith("sa-"):  # the site's own units (sa-sq-line), already named for it
        return name
    raise ValueError("site_render: no rename rule for %s" % name)


# A unit's dependency directives: a dropped unit (NODE.yaml drop_units) must not stay pulled in by another unit (the
# target's Wants); an emptied directive goes whole, since a bare "Wants=" would reset the list.
DEPS = re.compile(r"^(Wants|Requires|After|Before|BindsTo|PartOf)=(.*)$", re.M)


def drop_refs(txt, names):
    """txt with the units `names` taken out of its dependency directives."""
    def keep(m):
        units = [u for u in m.group(2).split() if u not in names]
        return "%s=%s" % (m.group(1), " ".join(units)) if units else ""
    return DEPS.sub(keep, txt)


UNIT_REF = re.compile(r"\b(gnss-[A-Za-z0-9_-]+(?:@[A-Za-z0-9_%]*)?\.(?:service|timer|target)|gnss\.target|"
                      r"(?:gw|cs)-[A-Za-z0-9_-]+\.(?:service|timer))\b")


class Render:
    def __init__(self, node, preview, force):
        self.node, self.preview, self.force = node, preview, force
        self.bad = []

    def cores(self, spec):
        """The node's cores for a gx10 core list ("6, 7" or "6,7"), as strings."""
        if self.preview:
            return re.split(r"\s*,\s*", spec.strip())
        out = []
        for c in re.split(r"\s*,\s*", spec.strip()):
            if int(c) not in self.node["core_map"]:
                raise SystemExit("site_render: gx10 core %s is not in core_map" % c)
            out.append(str(self.node["core_map"][int(c)]))
        return out

    def paths(self, txt):
        for old, rep in MAP:
            txt = txt.replace(old, rep)
        return txt

    def check(self, name, txt):
        for i, line in enumerate(txt.splitlines(), 1):
            if self.node.get("cs_prior"):
                line = line.replace(self.node["cs_prior"], "")
            if self.node.get("sky_bind"):
                line = line.replace("--bind %s " % self.node["sky_bind"], "")
            if not line.lstrip().startswith("#") and LEFTOVER.search(line):
                self.bad.append("%s:%d: %s" % (name, i, line.strip()))

    def write(self, path, txt, guarded):
        """Write path; a guarded file is left alone (and the render stops) if it changed since the last render."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        last = path + ".rendered"
        if guarded and os.path.exists(path) and not self.force:
            cur = open(path).read()
            if not os.path.exists(last) or open(last).read() != cur:
                raise SystemExit("site_render: %s changed since the last render; compare with %s, then --force" % (path, last))
        open(path, "w").write(txt)
        if guarded:
            open(last, "w").write(txt)

    def unit(self, f):
        txt = self.paths(open(os.path.join(SRC, "systemd", f)).read())
        txt = UNIT_REF.sub(lambda m: rename(m.group(1)), txt)
        txt = drop_refs(txt, {rename(d) for d in self.node.get("drop_units") or []})
        txt = re.sub(r"taskset -c ([0-9,]+)", lambda m: "taskset -c " + ",".join(self.cores(m.group(1))), txt)
        txt, n_push = PUSH.subn("", txt)
        notes = ["Rendered by drao/site_render.py from ../systemd/%s for %s." % (f, self.node["node"])]
        if n_push:
            notes.append("The tunnel push is removed: the VM reads the outbox from the NFS home.")
        if f == "gnss-chord-tunnel.service":
            txt = re.sub(r"^ExecStart=.*$", TUNNEL_CMD, txt, flags=re.M)
            notes.append("Retargeted: kvand's own ssh to the gnss VM, not the gx10's gateway.")
        prior = self.node.get("cs_prior")
        if prior:
            own = RUN + "/cs/feed/outbox/gx10_cs_orbit.json"
            txt = txt.replace("--prior " + own, "--prior " + prior)
            txt = re.sub(r"^(ExecStart=.*cs_pass_feed\.py)", r"\1 --prior " + prior, txt, flags=re.M)
            if "--prior " + prior in txt:
                notes.append("--prior is NODE.yaml's cs_prior, not the site's own product.")
        if "mirror_phase.py" in txt:
            txt = txt.replace("--server 127.0.0.1:12091", "--server %s:12091" % self.node["mirror_relay"])
            notes.append("MPHS goes to NODE.yaml's mirror_relay.")
        if "nav_symbol_anchor.py" in txt and self.node.get("navsym_hold_sats"):
            txt = re.sub(r"^(ExecStart=.*nav_symbol_anchor\.py)", r"\1 --hold-sats " + self.node["navsym_hold_sats"], txt, flags=re.M)
            notes.append("--hold-sats is NODE.yaml's navsym_hold_sats.")
        if self.node.get("gw_seed_stream"):
            txt, n = re.subn(r"^(ExecStart=.*gw_nav_table\.py)", r"\1 --site-stream " + self.node["gw_seed_stream"], txt,
                             flags=re.M)
            if n:
                notes.append("--site-stream is NODE.yaml's gw_seed_stream: CHORD's GuoWang locks seed the site's table.")
        if self.node.get("gw_site_checks"):
            txt, n = re.subn(r"^(ExecStart=.*gw_nav_table\.py)", r"\1 --site-checks " + self.node["gw_site_checks"], txt,
                             flags=re.M)
            if n:
                notes.append("--site-checks is NODE.yaml's gw_site_checks: the feed's measured broadcast-clock errors.")
        if f == "gnss-kotekan.service":
            # kotekan places sample 0 from the system clock once, at start: wait for chrony (synced, under
            # 5 ms left to correct; up to 10 min, then start anyway). After cx40's 12-11 reboot it started
            # before chrony's first NTP sample, and the long-code chains (L2C CL, GLONASS L2P) never locked.
            txt, n = re.subn(r"^(ExecStart=)", "ExecStartPre=-/usr/bin/chronyc waitsync 120 0.005 0 5\nTimeoutStartSec=900\n\\1",
                             txt, count=1, flags=re.M)
            if n != 1:
                raise SystemExit("site_render: no ExecStart in %s for the chrony wait" % f)
            notes.append("Waits for chrony to sync before kotekan places sample 0.")
        if "sq_line.py" in txt and not self.node.get("mirror", True):
            # No mirror band: MPHS epochs from kotekan's frame0 and sq_line's own grid instead.
            txt = re.sub(r"^(ExecStart=.*sq_line\.py)", r"\1 --band ''", txt, flags=re.M)
            notes.append("--band '': no mirror band (NODE.yaml mirror: false).")
        if "mirror_clock.py" in txt:
            txt = re.sub(r"^(ExecStart=.*mirror_clock\.py)", r"\1 --unit sa-kotekan", txt, flags=re.M)
            notes.append("--unit is the site's kotekan unit: mirror_clock ignores obs rows from before its start.")
        if "sky_server.py" in txt:
            if "--bind" in txt:
                raise SystemExit("site_render: %s already sets --bind; check it" % f)
            txt = txt.replace("server/sky_server.py", "server/sky_server.py --bind %s" % self.node.get("sky_bind", "127.0.0.1"), 1)
            txt = txt.replace('--name "gx10 bladeRF"', '--name "DRAO %s bladeRF"' % self.node["node"])
        if "[Unit]\n" in txt:
            hdr = "".join("# %s\n" % n for n in notes) + "# The comments below are the gx10's.\n"
            # gethostname() is the short name on some hosts and the FQDN on others (cx40): accept both.
            hosts = "ConditionHost=|%s\nConditionHost=|%s.*\n" % (self.node["node"], self.node["node"])
            txt = txt.replace("[Unit]\n", "[Unit]\n%s%s" % (hdr, hosts), 1)
        if "[Service]\n" in txt:
            svc = "".join("Environment=%s\n" % e for e in ENV)
            if f != "gnss-kotekan.service":
                svc += "".join("Environment=%s\n" % e for e in ONE_BLAS_THREAD)
                if self.node.get("unit_cpus"):
                    svc += "CPUAffinity=%s\n" % self.node["unit_cpus"]
            # A site node's user journal may not be readable (cx40): a unit without its own log appends to one.
            if "StandardOutput=" not in txt:
                stem = rename(f)[:-len(".service")]
                # NODE.yaml local_logs: real-time units log to local disk, never NFS (kotekan logs on the
                # calling thread, bladeRFInput inside its read loop: an NFS stall stalled the RX, 12-10).
                logdir = self.node["local_log_dir"] if stem in (self.node.get("local_logs") or []) else RUN + "/runs/live"
                svc += "StandardOutput=append:%s/%s.log\nStandardError=inherit\n" % (logdir, stem)
            txt = txt.replace("[Service]\n", "[Service]\n" + svc, 1)
        return txt

    def kotekan_config(self):
        txt = self.paths(open(WT + "/config/bladerf_gnss.yaml").read())
        txt = txt.replace(RUN + "/fftwf_wisdom_gx10", RUN + "/" + self.node["fftw_wisdom"])
        txt = re.sub(r"cpu_affinity: \[([0-9, ]+)\]",
                     lambda m: "cpu_affinity: [%s]" % ", ".join(self.cores(m.group(1))), txt)
        n_gpu = len(re.findall(r"^\s+gpu_id: \d+$", txt, flags=re.M))
        if n_gpu != 1:
            raise SystemExit("site_render: expected one gpu_id in bladerf_gnss.yaml, found %d" % n_gpu)
        txt = re.sub(r"^(\s+gpu_id: )\d+$", lambda m: m.group(1) + str(self.node["gpu_id"]), txt, flags=re.M)
        if self.node.get("gain") is not None:
            txt, n = re.subn(r"^(\s+gain: )\d+(.*)$", lambda m: "%s%d  # NODE.yaml gain (the gx10's line: %s)" % (
                m.group(1), int(self.node["gain"]), m.group(2).strip().lstrip("# ")), txt, flags=re.M)
            if n != 1:
                raise SystemExit("site_render: expected one gain line in bladerf_gnss.yaml, found %d" % n)
        if not self.node.get("mirror", True):
            # NODE.yaml mirror: false: no raw L2 mirror (its buffers and stages); P(Y) goes as WBIT records.
            txt, n = re.subn(r"^# ---- Mirror channels about GPS L2 .*?(?=^# ---- Semi-codeless GPS P\(Y\))", "",
                             txt, flags=re.M | re.S)
            if n != 1 or re.search(r"kotekan_stage: GnssMirror|mirror_valve", txt):
                raise SystemExit("site_render: expected one mirror section to drop, found %d" % n)
        else:
            # The mirror goes to CHORD's relay; grid_offset_ns is only the start value, mirror_clock posts it.
            txt, n = re.subn(r"^(\s+server_ip: )127\.0\.0\.1(\n\s+server_port: 12090)$",
                             lambda m: m.group(1) + self.node["mirror_relay"] + m.group(2), txt, flags=re.M)
            txt, k = re.subn(r"^(\s+grid_offset_ns: )\d+$",
                             lambda m: m.group(1) + str(int(self.node["mirror_grid_offset_ns"])), txt, flags=re.M)
            if n != 1 or k != 1:
                raise SystemExit("site_render: expected one mirror send to :12090 and one grid_offset_ns, found %d and %d"
                                 % (n, k))
        if not self.node.get("sq_line", True):
            # NODE.yaml sq_line: false: no codeless squared lines (sq_valve, GnssSqLine) and no sa-sq-line.
            txt, n = re.subn(r"^# ---- Codeless squared lines on L2 \(GnssSqLine\) ----\n.*?(?=^# ---- |\Z)", "",
                             txt, flags=re.M | re.S)
            if n != 1 or re.search(r"kotekan_stage: GnssSqLine|sq_valve|sq_in_buf", txt):
                raise SystemExit("site_render: expected one squared-line section to drop, found %d" % n)
        spares = self.node.get("glo_search_prns")
        if spares:
            # NODE.yaml glo_search_prns: the L2OF search for these slots only; broker_config hints it for them alone.
            t = yaml.safe_load(txt)["glo_search"]
            hz = dict(zip(t["prns"], t["prn_freq_offset_hz"]))
            txt, n = re.subn(r"^    prns: \*glo_prns\n    prn_freq_offset_hz: \*glo_offsets\n(?=    f_offset: 21.0e6\n    n_channels: 64\n    channel_ids:)",
                             "    prns: %s  # NODE.yaml glo_search_prns: the spares in no BRDC, whose clock only a search finds\n"
                             "    prn_freq_offset_hz: %s\n" % (spares, [hz[p] for p in spares]), txt, flags=re.M)
            if n != 1 or yaml.safe_load(txt)["glo_search"]["prns"] != spares:
                raise SystemExit("site_render: expected one glo_search PRN list, found %d" % n)
        # NODE.yaml navsym_relay: the nav-symbol feed straight to CHORD's navrelay, not through a tunnel.
        if self.node.get("navsym_relay"):
            txt, n = re.subn(r"^(\s+server_ip: )127\.0\.0\.1(\n\s+server_port: 12080)$",
                             lambda m: m.group(1) + self.node["navsym_relay"] + m.group(2), txt, flags=re.M)
            txt, k = re.subn(r"through the tunnel \(gnss-chord-tunnel\.service\) at\n# 127\.0\.0\.1:12080\.",
                             "at\n# %s:12080 (NODE.yaml navsym_relay)." % self.node["navsym_relay"], txt)
            if n != 1 or k != 1:
                raise SystemExit("site_render: expected one navsym send to :12080 and its comment, found %d and %d" % (n, k))
        # The semi-codeless P(Y) WBIT records go to the same relay (port 12094).
        txt, n = re.subn(r"^(\s+server_ip: )127\.0\.0\.1(\n\s+server_port: 12094)$",
                         lambda m: m.group(1) + self.node["mirror_relay"] + m.group(2), txt, flags=re.M)
        if n != 1:
            raise SystemExit("site_render: expected one pw_despread send to :12094, found %d" % n)
        # NODE.yaml mirror_freq_ids: the mirror band's freq_id range (inclusive), and its buffers sized to match.
        if self.node.get("mirror", True) and self.node.get("mirror_freq_ids"):
            lo, hi = (int(v) for v in self.node["mirror_freq_ids"])
            txt, a = re.subn(r"^(\s+min_freq_id: )6180$", lambda m: m.group(1) + str(lo), txt, flags=re.M)
            txt, b = re.subn(r"^(\s+max_freq_id: )6390$", lambda m: m.group(1) + str(hi), txt, flags=re.M)
            txt, c = re.subn(r"^(\s+frame_size: )211 \* 3125 \* 8$", lambda m: "%s%d * 3125 * 8" % (m.group(1), hi - lo + 1),
                             txt, flags=re.M)
            if (a, b, c) != (1, 1, 2):
                raise SystemExit("site_render: mirror_freq_ids expected 1 min, 1 max, 2 frame sizes, found %d %d %d" % (a, b, c))
        # NODE.yaml stage_config: keys added to a stage, by its kotekan_stage kind.
        for kind, keys in (self.node.get("stage_config") or {}).items():
            add = "".join("\\1%s: %s  # NODE.yaml stage_config\n" % (k, v) for k, v in keys.items())
            txt, n = re.subn(r"^(\s+)(kotekan_stage: %s)\n" % re.escape(kind), r"\1\2\n" + add, txt, flags=re.M)
            if n != 1:
                raise SystemExit("site_render: expected one %s stage for stage_config, found %d" % (kind, n))
        # NODE.yaml stage_cores: a stage's own cpu_affinity, in the node's cores (not mapped).
        for kind, cores in (self.node.get("stage_cores") or {}).items():
            txt, n = re.subn(r"^(\s+)(kotekan_stage: %s)$" % re.escape(kind),
                             lambda m: "%s%s\n%scpu_affinity: %s  # NODE.yaml stage_cores" % (
                                 m.group(1), m.group(2), m.group(1), list(cores)), txt, flags=re.M)
            if n != 1:
                raise SystemExit("site_render: expected one %s stage for stage_cores, found %d" % (kind, n))
        # NODE.yaml stage_name_cores: the same for a stage named by its config block (a kind with several stages).
        for name, cores in (self.node.get("stage_name_cores") or {}).items():
            # The block's own cpu_affinity (in the gx10's cores) gives way to the node's.
            txt = re.sub(r"^(%s:\n(?:[ \t]+.*\n)*?)[ \t]+cpu_affinity: .*\n" % re.escape(name), r"\1", txt, count=1,
                         flags=re.M)
            txt, n = re.subn(r"^(%s:\n)(\s+)(kotekan_stage: \S+)$" % re.escape(name),
                             lambda m: "%s%s%s\n%scpu_affinity: %s  # NODE.yaml stage_name_cores" % (
                                 m.group(1), m.group(2), m.group(3), m.group(2), list(cores)), txt, flags=re.M)
            if n != 1:
                raise SystemExit("site_render: expected one stage named %s for stage_name_cores, found %d" % (name, n))
        for anchor, swaps in (self.node.get("prn_swaps") or {}).items():
            def swap(m, swaps=swaps):
                prns = [int(x) for x in m.group(2).split(",")]
                missing = [o for o in swaps if int(o) not in prns]
                if missing:
                    raise SystemExit("site_render: prn_swaps: %s not in &%s" % (missing, anchor))
                prns = [int(swaps.get(p, p)) for p in prns]
                return "%s%s]  # NODE.yaml prn_swaps %s" % (m.group(1), ", ".join(str(p) for p in prns), dict(swaps))
            txt, n = re.subn(r"^(\s+prns: &%s \[)([0-9, ]+)\]$" % re.escape(anchor), swap, txt, flags=re.M)
            if n != 1:
                raise SystemExit("site_render: expected one one-line list &%s for prn_swaps, found %d" % (anchor, n))
        for name, n_frames in (self.node.get("buffer_frames") or {}).items():
            txt, n = re.subn(r"^(%s:\n(?:[ \t]+.*\n)*?[ \t]+num_frames: )\S+$" % re.escape(name),
                             lambda m: "%s%d  # NODE.yaml buffer_frames" % (m.group(1), int(n_frames)), txt, flags=re.M)
            if n != 1:
                raise SystemExit("site_render: expected one buffer %s with num_frames for buffer_frames, found %d" % (name, n))
        hdr = "# Rendered by scripts/gnss/site/standalone/drao/site_render.py for %s from config/bladerf_gnss.yaml.\n" % self.node["node"]
        # NODE.yaml root_config: keys at the config's root, which every stage that looks one up reads
        # (kotekan searches a stage's block, then its parents). They go after the document marker.
        root = "".join("%s: %s  # NODE.yaml root_config\n" % (k, v) for k, v in (self.node.get("root_config") or {}).items())
        if root:
            txt, n = re.subn(r"^---\n", lambda m: m.group(0) + root, txt, count=1, flags=re.M)
            if n != 1:
                raise SystemExit("site_render: expected a '---' line in bladerf_gnss.yaml for root_config")
        return hdr + txt

    def broker_config(self):
        txt = self.paths(open(os.path.join(SRC, "broker", "chains_l5.yaml")).read())
        site = self.node.get("site")
        if site:
            for k, v in zip(("lat", "lon", "alt"), site):
                txt, n = re.subn(r"^(\s+%s: )null$" % k, lambda m: m.group(1) + repr(float(v)), txt, flags=re.M)
                if n != 1:
                    raise SystemExit("site_render: expected one '%s: null' in chains_l5.yaml, found %d" % (k, n))
        spares = self.node.get("glo_search_prns")
        if spares:
            txt, n = re.subn(r"^(        detectors: \S+/glo_search\n)", lambda m: m.group(1) + '        detectors-prns: "%s"\n' % ",".join(map(str, spares)),
                             txt, flags=re.M)
            txt, k = re.subn(r"^        # A wide 20 ms search costs ~40 narrow hints[^\n]*\n        warm-search-prns: 1\n",
                             "        warm-search-prns: 0\n", txt, flags=re.M)
            if n != 1 or k != 1:
                raise SystemExit("site_render: expected one glo_search detector and one warm search, found %d and %d" % (n, k))
        opts = "".join("    %s: %s  # NODE.yaml broker_common\n" % (k, v) for k, v in (self.node.get("broker_common") or {}).items())
        if opts:
            txt, n = re.subn(r"^common:\n", lambda m: m.group(0) + opts, txt, flags=re.M)
            if n != 1:
                raise SystemExit("site_render: expected one 'common:' in chains_l5.yaml, found %d" % n)
        return txt


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("node_file")
    ap.add_argument("--preview-cores", action="store_true", help="leave the gx10's cores (preview only)")
    ap.add_argument("--force", action="store_true", help="overwrite config files changed since the last render")
    a = ap.parse_args()
    node = yaml.safe_load(open(a.node_file))
    r = Render(node, a.preview_cores, a.force)

    units = sorted(f for f in os.listdir(os.path.join(SRC, "systemd")) if f.endswith((".service", ".timer", ".target"))
                   and (node.get("mirror", True) or not f.startswith("gnss-mirror-"))
                   and (node.get("sq_line", True) or f != "sa-sq-line.service")
                   and not (node.get("navsym_relay") and f == "gnss-chord-tunnel.service")
                   and f not in (node.get("drop_units") or []))
    for f in units:
        txt = r.unit(f)
        r.check(rename(f), txt)
        r.write(os.path.join(ROOT, "render", "units", rename(f)), txt, guarded=False)
    for f in sorted(os.listdir(os.path.join(SRC, "nav_decode"))):
        txt = r.paths(open(os.path.join(SRC, "nav_decode", f)).read())
        txt = re.sub(r"^CORE=([0-9,]+)", lambda m: "CORE=" + ",".join(r.cores(m.group(1))), txt, flags=re.M)
        r.check("nav_decode/" + f, txt)
        r.write(os.path.join(RUN, "systemd", "nav_decode", f), txt, guarded=False)
    txt = r.kotekan_config()
    r.check("bladerf_site.yaml", txt)
    r.write(os.path.join(ROOT, "config", "bladerf_site.yaml"), txt, guarded=True)
    txt = r.broker_config()
    r.check("chains_l5.yaml", txt)
    r.write(os.path.join(RUN, "broker", "chains_l5.yaml"), txt, guarded=True)
    if node.get("site"):
        r.write(os.path.join(RUN, "site.env"), "GNSS_SITE=%s\n" % ",".join(str(v) for v in node["site"]), guarded=True)
    if node.get("mirror", True):
        r.write(os.path.join(RUN, "mirror.env"), "MIRROR_GRID_OFFSET_NS=%d\n" % int(node["mirror_grid_offset_ns"]),
                guarded=True)
    print("site_render: %s: %d units, %d decoder settings, kotekan + broker configs; cores %s; site %s"
          % (node["node"], len(units), len(os.listdir(os.path.join(SRC, "nav_decode"))),
             "LEFT AT THE GX10'S (preview)" if a.preview_cores else "mapped", node.get("site") or "NOT SET"))
    if r.bad:
        sys.stderr.write("site_render: gx10-specific text left after the mapping:\n  " + "\n  ".join(r.bad) + "\n")
        sys.exit(2)


if __name__ == "__main__":
    main()
