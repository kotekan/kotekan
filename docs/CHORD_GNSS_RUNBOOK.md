# CHORD GNSS runbook — the whole stack, on `gnss`

**The GNSS stack runs on `gnss.site.chord-observatory.ca` under systemd. It is not on cf06 any
more.** If you are about to run something on cf06 that isn't the cube, stop and read §6.

Everything below was exercised on 2026-09-17, and the timings are measured, not estimated.

---

## 1. The three commands

```sh
ssh gnss systemctl --user start  gnss-stack.target     # up   (~20 s)
ssh gnss systemctl --user stop   gnss-stack.target     # down (~0 s)
ssh gnss systemctl --user status 'gnss-*'              # what is running
```

That is the whole of routine operation. **The nodes are not in it** — see §5.

⚠️ **`--user`, always.** These are systemd *user* units (there is no root on this VM yet).
Without `--user` systemd looks for system units, finds nothing, and says so confusingly.

## 2. What runs where

| | where | unit | cost |
|---|---|---|---|
| broker | **gnss** | `gnss-broker` | 1.43 cores |
| gather | **gnss** | `gnss-gather` | 0.84 |
| aggregator (GPU) | **gnss** | `gnss-aggregator` | 0.76 + 34% of an L40S |
| obs writers ×9 | **gnss** | `gnss-obs@<chain>` | 0.15 total (~1% each; 20-90% each means the per-row ephemeris cost is back) |
| live viewer :8080 | **gnss** | `gnss-viewer` | 0.02 |
| — | | | **3.19 of 6 cores (53%)** |
| cube archiver | cf06 | `cubearch_up.sh` | writes 32.5 GB/h to NFS |
| cube compactor | cf06 | `cubecompact_loop.sh` | periodic heavy analysis |
| static cube viewer :8877 | cf06 | `beamview_up.sh` | serves the exported cube |

**The ten chains** are `gps_l5`, `gps_l2c`, `gal_e5a`, `gal_e5b`, `gal_e6`, `bds_b2a`,
`bds_b2b`, `bds_b3i`, `glo_l3oc` (since 2026-10-17) and `glo_l2oc` (since 2026-10-18;
docs/CHORD_MULTIBAND.md section 6).

### Scheduled jobs

Every periodic job we run, from kvand's crontabs (the nodes have none). Each crontab line carries
a one-line comment. Before restoring an entry, run `crontab -l`: installing a file replaces the
whole table.

| host | when | job | does | output |
|---|---|---|---|---|
| gnss | daily 12:17 | `scripts/gnss/site/eop_cron.sh` | regenerates the on-disk node configs when their EOP table ends earlier than choco's and `gen_fleet --check` still passes (#173), so a relaunch never starts on a table that has ended. The write keeps each file's bad inputs (`gen_fleet --keep-bad-inputs`), so it changes the EOP table only and keeps working while bffs flags every input in an outage. It pushes nothing: since 11-13 choco keeps the running nodes' live table (development mode) | `/var/tmp/gnss-logs/eop_cron.log` |
| gnss | every 5 min | `scripts/gnss/site/bad_inputs_cron.py` | pushes bffs's bad-input list to the running nodes when it changes (choco skips ours: maintenance mode) | `/var/tmp/gnss-logs/bad_inputs_cron.log` |
| gnss | every 5 min | `scripts/gnss/site/elem_ref_cron.sh` | #154 safety net: every assembler's shared element model against the fleet reference. With `ELEM_REF_ACT=1` (set in the crontab) it re-posts the reference to an instance that lost it or is pinned off it, re-takes a band's reference from the fleet consensus when it no longer describes the models, and takes a first one for a band that has none (a new chain; `ELEM_REF_HOLD` names bands to leave without). It also logs each F-engine start's whole-sample input steps (`fengine_steps.py show`), measured from the models it keeps from each pass, and with `ELEM_REF_ACT=1` turns a reference entry made under an earlier start by them | `fixtures/obs/elem_ref/{ALERT,current.json,watch.log,auto_ref.json,models/,replaced/}`, `fixtures/obs/fengine_steps/sample_steps.json` |
| gnss | hourly :23 | `logrotate -s /var/tmp/gnss-logs/.logrotate.state scripts/gnss/site/logrotate.conf` | rotates the service logs daily or past 4 GB (copytruncate, 10 gzipped generations; #172) | `/var/tmp/gnss-logs/logrotate.log` |
| gnss | every 6 h, :41 (`41 */6 * * *`) | `scripts/gnss/site/tle_refresh.py` | re-fetches each Celestrak TLE cache `~/.cache/kotekan_gps/tle_<GROUP>.txt` older than 3 days and replaces it atomically; a failed fetch, or one that is not whole checksummed TLE sets, keeps the stale copy. The broker's TLE fallbacks (the almanac without BRDC, the signal-capability gate without the IGS registry) read whatever copy is there and never refresh it at start, which keeps replays deterministic | `/var/tmp/gnss-logs/tle_refresh.log` (one line per run) |
| gnss | every 10 min | `/home/kvand/gnss/venv/bin/python scripts/gnss/site/gw_ephem_table.py --hours 3 --sep-deg 118 --el-min 0` | writes the GuoWang TLE table `/var/tmp/gnss-guowang/gw_ephem.json` (every pass above the horizon of the satellites in `guowang_1202_db.json`, atomic; KV 11-03: track to the horizon) that the gw_1202 chain reads as its orbits (`gw-table`), and every DIGUI satellite's passes within 10 deg, plus `~/.cache/guowang/hidden_digui.tle`'s when present (`transits`), that every chain adds to its transit sky (`gw-transits`); ~5 s, ~80 MB, ~0.5 MB | `/var/tmp/gnss-logs/gw_ephem_table.log` |
| gnss | every 2 h, :20 | `/home/kvand/gnss/venv/bin/python scripts/gnss/site/gw_hidden_tle.py`, run from the `~/gnss/gw1202-wt` worktree | writes current TLEs for the 27 inferred (uncatalogued) GuoWang satellites, `~/.cache/guowang/hidden_digui.tle`, from their catalogued in-plane neighbours in the newest hulianwang cache; read by gw_ephem_table (transits), the beam-dump scheduler (`--extra-tle`) and the reducer | `/var/tmp/gnss-logs/gw_hidden_tle.log` |
| gnss | every 30 min, :07 and :37 | `scripts/gnss/site/guowang_db_sync.sh`, run from the `~/gnss/gw1202-wt` worktree | folds gw_reduce's GuoWang beam-dump reductions (cf06, cf05) into `guowang_1202_db.json` with `guowang_db.py update` and commits the file on kv/gw1202 when it changes; never pushes | `/var/tmp/gnss-logs/guowang_db_sync.log` |
| cf06 | every 15 min | `scripts/gnss/site/chain_health_cron.sh` | flags a chain under 30 % fleet_present for 15+ min | `fixtures/obs/health/{ALERT,current.json,health.log}` |

Nothing pages. An ALERT file exists only while its condition holds:
`ls /home/kvand/gnss/fixtures/obs/{health,elem_ref}/ALERT`.

⚠️ **The EOP and bad-input jobs patch the RUNNING nodes, not the config files.** A relaunched node
loads `config/generated/chord_gnss_<node>_multi.yaml` with the tables of the last regeneration.
Regenerate before the files' EOP table ends: on 10-06 it ended at 00:00Z, and after the F-engine
outage every relaunch died on it until the next hourly push happened to reach the node.

Periodic but not cron: the cube compactor (`cubecompact_loop.sh` on cf06, which also refreshes the
beam-cube viewer), and cf06's system `auto-updates-reboot.timer`. That timer checks daily at
02:30Z and reboots cf06 about weekly near 03:03Z, which takes down only the cube leg (section 6).

## 3. Is it healthy? Four numbers, one minute

```sh
ssh gnss 'curl -s http://127.0.0.1:12060/status | python3 -m json.tool | head -20'   # broker
ssh gnss 'curl -s http://127.0.0.1:12051/fleet_trim/get_stats | head -20'            # gather
ssh gnss 'curl -s http://127.0.0.1:12050/gps_search/get_detections | head -5'        # search
ssh gnss 'nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader'  # GPU
```

Healthy, as measured today:

| | good | bad |
|---|---|---|
| gather frames | **~2120/s**, `bad_frames 0` | falling, or bad_frames climbing |
| late frames | **0.15-0.25%** | >1%, or rising steadily |
| chains | all 8, **10-15 armed / 5-10 present** each | a chain at 0 armed |
| GPU | **30-40%, ~1.5 GB** | 0% with data flowing = the search is not running |
| load average | **3-4.5** of 6 cores | >8 — something is spinning (see #134) |

⚠️ **Armed is not present.** `n_prn` is how many the broker is commanding; `present` is how many
are actually being seen. `present` well below `armed` for minutes is the interesting fault.

## 4. Auto-recovery — what fixes itself, and what does not

**Fixes itself.** Every unit has `Restart=on-failure`. Measured today by `kill -9`:

| | back in |
|---|---|
| obs writer | < 15 s |
| viewer | ~33 s (it waits for the broker's chain list to settle — that delay is deliberate, §7) |
| broker, gather, aggregator | seconds, then the fleet re-arms (below) |

**A full stop/start costs almost nothing** as long as the nodes stay up: measured today, armed
and present were back at 99/64 immediately, detections within seconds, and the trim loop
re-closed inside a minute. The nodes hold their own tracking; the VM services only re-attach.

**A gather restart keeps the standing trims** (the fleet trim store is on local disk): measured
2026-09-27, the E5a and L5 trim readbacks were unchanged across one. What it does cost is one
fleet-ADR arc break on every chain while the node senders reconnect (their retry is 30 s, so all
89 are back within ~30 s). The older warning here, that a restart wipes every trim, predates the
trim store.

⚠️ **Every fleet-ADR arc breaking at once, every few minutes, is the gather's input buffer
overflowing** -- not the sky, not a node. The broker logs `FADR BREAK <chain>: ... gap5..25` on all
eight chains within a second; the gather's `/metrics` shows it directly:
`kotekan_buffer_recv_dropped_frame_total{stage_name="/telem_recv"}` climbing. The buffer's two
consumers are pinned to single cores, so a saturated VM starves them and whole windows are dropped
from every sender at once (2026-09-27: VM ~97% busy from obs writers doing a whole-sky ephemeris
prediction per row; fixed, and the buffer raised to 8192 frames, ~3.9 s). Check the load first.

A `FADR BREAK` line's `silent<n>` says how many of the arc's dark records were records that
arrived with a prompt 10 dB below the instance's own level: the trackers held their keys but the
prompts carried no signal (a bright satellite crossing the beam, #155), so the fold ended the arc
instead of integrating noise. Rows carry the live count as `fadr_n_silent`. A `silent0` break with
a gap is a transport or node event as before.

**Does NOT fix itself:**

* **A node restart is needed** whenever `telem-host` or `search-host` changes in
  `config/gnss_fleet_chord.yaml` — nodes read those once at startup (§5).
* **An F-engine restart** needs chive refreshed *first*, then the nodes. Symptom: the fleet looks
  alive and acquires nothing. Compare chive's `start_ctime` against when the F-engine actually restarted —
  the nodes will faithfully latch a stale epoch. **The broker and the obs writers do fix
  themselves** here: both re-read `/telescope/time0_ns` every 60 s and exit 3 when it has moved,
  and systemd restarts them on the new epoch (the writers open a new day file). A writer that
  outlived a re-base used to file the new session onto the old day, tens of hours in the past,
  with its geometry evaluated there; that is what the exit is for.
  **Check an epoch in one line:** `arriving_seq / 195312.5 + frame0_ctime` must land on the wall
  clock. A wrong frame0 shifts every sample's time uniformly, so nothing inside the data can see
  it; on 2026-08-27 the recording looked normal and was 52.6 h out.
* **A stale epoch on the nodes is now detected** (`gnss_broker/timebase.py`). If the nodes come
  back from a re-base on the epoch chive *used* to serve, the broker log carries one line
  `*** TIME BASE SUSPECT (gps_l5): N satellites disagree with the model by X Hz rms … ONE epoch
  shift of +S s (+H h) explains …`, `/status` shows `time_base_suspect: true` with `time_base_dt_s`,
  every published row carries the flag, and the writers **withhold geometry** until it clears
  (`TIME BASE CLEAR`). The cure is the one above — refresh chive, restart the nodes — and the
  broker and writers then restart themselves. A `SUSPECT` line saying the shift does *not*
  explain it is a different fault (ephemeris, front end), not the epoch.
* **The ephemeris refresh no longer stalls the broker.** `fetch_brdc` hands the loop what is on
  disk and fetches on a thread; before, a slow mirror blocked every chain for 20-30 s, the 10.7 s
  telemetry ring overflowed, and every fleet-ADR arc broke at once. A `BRDC hourly merge` line
  with no gap in the log timestamps around it is the healthy signature.
* **Reboot:** ⚠️ the mechanism is in place (`Linger=yes`, `gnss-stack.target` in
  `default.target.wants`) but **has not been tested with an actual reboot** — that needs root.
  Check it the first time the VM reboots.

## 5. The nodes

Not in the target, on purpose — they are six machines, they need sudo, and cycling them costs a
fleet-wide re-arm.

```sh
for n in $(python3 config/gnss_fleet.py hosts); do scripts/gnss/site/node_up.sh $n restart; done
scripts/gnss/site/eop_push.sh        # on gnss: pushes the table eop_cron.sh staged
```

**The fleet is one list**, `nodes:` in `config/gnss_fleet_chord.yaml`. Everything else that names
the nodes is derived from it by `config/gnss_fleet.py`: each node's search port (11040 + 2 x its
position in the list), the aggregator's feeds, every chain's node endpoints in the chains yaml (the
keys set to `fleet`, one URL per GPU that holds the chain's channels), the site scripts' host lists
and the stock reference hosts (the site's other hosts). `python3 config/gnss_fleet.py table` shows
it. Growing or shrinking it:

1. A joining host must already be in `config/chord_gnss_node.yaml` `nodes:` with its combs:
   `python3 config/gnss_fleet.py combs <host> --write` reads them from its frames (stock kotekan is
   enough). It must have the node hardware setup and be in choco's maintenance mode. Append it to
   the list.
   A leaving host is not deleted: set it `role: off`, so no other node's port moves.
2. Commit, release to gnss-broker, then `scripts/gnss/gen_fleet.py config/gnss_fleet_chord.yaml` and
   `--check`. It writes the node configs and the aggregator's, and removes a role-off node's config.
3. Restart the aggregator. Start the joining node (`node_up.sh <node> restart`) or stop the leaving
   one (`node_up.sh <node> down`). Then recv1 (Jim), which must see each sender's new config.
4. At least 10 min after the aggregator (#211), restart the broker: it reads the endpoint lists at
   start. A leaving node then goes back to production (choco maintenance mode off).

**The combs are read, not typed.** `python3 config/gnss_fleet.py combs` compares every host's combs
(the freq_id mod 16 its frames carry, per GPU) with the node table. gen_fleet.py will not write a
config, and `--check` fails, while a fleet host's frames disagree with its line. While running, the
broker logs `COMB MISMATCH` for any tap whose frames move off the table (an F-engine rewiring, #194),
and get_rf marks that tap with `comb_table`. Either way: `combs --write`, regenerate, restart that
node, then the aggregator and, 10 min later, the broker.

**Bring the gather and the aggregator up BEFORE restarting nodes into them.** Sixty senders
retrying a dead listener is ~2 log lines a second across the fleet.

**After an F-engine outage or re-base, restart the nodes only after the broker has re-anchored**
(its 3-strike relaunch, `starting 8 chain(s)`, then the new epoch in its time-anchor line). A node that
starts first pins its shared element models on noise (09-28 20:15Z: R pol0 E6 0.15). The nodes'
own `Restart=on-failure` relaunches will usually beat the broker, so plan on a `restart` loop
afterwards. **Since 10-06 (#154) the models pin to a fleet reference** (`elem-shared-ref`, mode
live), so a noise pin should heal by itself within ~10 min of the anchor, with no restart. Until a
re-base has confirmed that, check `fixtures/fix0928/canary/snap_xinst.py` (R ≥ 0.95 in every band)
before reaching for the `restart` loop. Per-instance offsets from the reference:
`python/scripts/gnss/elem_shared_ref.py status <the manifest's elem-shared-ref file>`.
The reference carries the F-engine's gains. When they change, it stops describing the models
(similarity < 0.5), every node falls back to its own pin, and nothing heals (10-08). The cron re-takes
such a band into `fixtures/obs/elem_ref/auto_ref.json` and posts it; ALERT then says to copy that file
into `config/`, point `elem-shared-ref` at it and regenerate.
A new chain's band has no entry in the reference, so its instances each start on their own pin. A
chain with one channel per GPU (L2C, L1 C/A) reads its code phase as the phase slope across GPUs,
so those pins are a code offset that changes at every restart (11-12: L1 C/A +20, -273 and -8 m
against L5 in three hours). The cron takes the band's first reference once it has gone 15 min
without one and two thirds of its instances agree; a restarted node is re-posted on the next pass.
The own pin, which a band without a reference relies on (GuoWang 1202, GLONASS L2 FDMA, a new chain),
is latched only once 4 warm shadows (every warm one, when fewer are warm) match the model at shape
similarity 0.7. A latched pin that a mature model has stayed below 0.5 of for 120 s is dropped and
re-taken from the reference element (`pin_drops` in `/get_elem_cal`; config
`elem_sum_shared_pin_*`), so an instance pinned on noise heals without a restart (12-11 23:14Z: the
nodes started on a stale broker clock, and gw_1202 sat at R 0.69 / 0.34 until they were restarted).

**After any long node outage, restart the broker once the nodes are back, re-base or not.** An
F-engine outage usually forces this on its own: the new frame0 trips the broker's 3-strike relaunch.
Other outages do not. On 10-01 the nodes were down ~5.5 h for X-engine work with frame0 unchanged,
and the broker kept dead-reckoning every satellite's held code phase the whole time. When the
nodes returned, many were tens of chips off, and the broker slews a held phase back at 0.05
chips per step, ~0.25 chips/min. Twenty minutes later E23 and E31 were still ~20 chips off on E5a,
and the Galileo position solve was in the hundreds of metres. A restart re-seeds every satellite
from the orbit model. Do it outside a transit freeze, then check broker.log for CHAIN DIED at T+60 s.
Since 2026-10-26 the broker does this itself when the WHOLE fleet was unreachable for at least
--fleet-return-restart-s (1200 s): once half the nodes answer again (or 180 s after the first), and
outside a transit, it logs `STOPPING THE BROKER ... (10-01 rule)` and exits 4 for systemd to
relaunch. A partial outage does not trigger it; restart by hand after a long one. Its node tracker
(gnss_broker/nodehealth.py) logs `NODE DOWN` / `NODE UP` per node origin, stops calling a DOWN node
(probing /telescope/time0_ns every 15 s instead), and says on `NODE UP` whether frame 0 changed.
A fleet that goes dark again before the restart fires cancels it. `NODE UP` also re-reads the
pointing at once: a broker started while the fleet was dark has no boresight, so every transit guard
is off until it does, and until then (at most 300 s) no solve confirms the receiver clock. A broker
started dark has latched no anchor and measured nothing, so its first return needs no restart.

**The non-GNSS half of every node config is production's, and a gate holds it there.** The
generator builds on `config/chord/pathfinder.j2` rendered stock, the same templates choco renders
for its own nodes and recv1. It injects the two values stock nodes receive over REST: choco's EOP table, and
bffs's bad-input list, which choco relays only when the list changes. `scripts/gnss/stock_parity.py`
diffs the stock half against the render and fails on any difference not declared in the script.
`gen_fleet.py` runs it on every write and `--check`, and
`stock_parity.py <config> --live cx47` checks the stock half, live values included, against a running
stock node. When production's template changes, take develop's copy, regenerate, and check.
**choco has our nodes in development mode**: each runs its own config, and choco pushes only its stored
updatable values, the live EOP table among them (verified 11-13: its 12:00Z refresh reached every node
before our cron ran). `scripts/gnss/site/eop_cron.sh` (daily 12:17) keeps the EOP table in the on-disk
configs current for relaunches, and `scripts/gnss/site/bad_inputs_cron.py` (every 5 min) pushes bffs's
bad-input list when it changes. Logs: `/var/tmp/gnss-logs/{eop,bad_inputs}_cron.log`.
**recv1 remembers each sender's config by host:port, and new content from the same node is fatal
there** (ConfigTracker). After any node-config change, restart the nodes first and then recv1 (Jim).

**Only a `node_up.sh` start carries the unit's properties.** Those relaunches reuse whatever the last
`node_up` start set, including `LimitCORE=infinity`. Without it, a crash leaves no core, only glibc's
one line in `/tmp/gnss_node.log`.

**Where a core goes is the node's `kernel.core_pattern`.** It is set per boot:
`sudo sysctl -w kernel.core_pattern=/var/crash/core.%e.%p.%t.%s`. apport's stock pipe drops the core
of a binary replaced since the process started, which a live deploy does. A core is ~44 GB, and `%e`
names the faulting thread. The recipe and the gdb line are in bug list #153.

The four things that have stopped a node bring-up, in the order they bit (2026-09-14), with the
symptom of each:

1. **The baked EOP table had expired.** Every node runs ~60 s, then exits on `Requesting EOP later
   than in table`. `node_up.sh` refuses below 12 h of headroom and prints the regen. The live
   table is REST-only, so a node restart reverts to the config's copy until choco's next push
   (development mode); `eop_push.sh` pushes it by hand.
2. **choco's maintenance mode was off.** Nodes die within ~60 s with `ERROR: /kill endpoint called`
   as the last log line, one per minute. Nothing in this tree sends `/kill`.
3. **chive served the epoch from before an F-engine re-base.** `port_axis_gate.py` says both ports
   agree and the broker sees nothing. Refresh chive, then start the nodes.
4. **The broker came up under the GIL.** The gather logs `dropped client fd N ... could not take a
   frame within 200 ms` every ~15 s, every chain but L5 shows `ALL 12 instances stale`, and nodes
   log `trim EXPIRED with no /set_trim`. The broker must run on `venv-ft`.

**The obs writers and the broker must run the same generation of the code.** On 2026-09-11 a new
published field (`fadr_g_hist`, #117) went unrecorded for 26 minutes because only the broker had
been restarted. If a change spans the two, restart both.

### The kotekan interface

A kotekan built since the interface registry describes what its GNSS stages exchange with the
broker (`kotekan --interfaces-json`, GET /version, GET /interfaces/gnss). The broker carries the
document it speaks, pinned to a kotekan commit (`python/scripts/gnss/gnss_broker/iface.py`).

- **Before a start.** `node_up.sh`, `cubearch_up.sh --check` and `run_component.sh` (gather,
  aggregator) run the binary's `--interfaces-json` and refuse it when it disagrees with the golden,
  or with the frame sizes the config was generated for (the config's `# gnss_iface:` header line).
  A binary built before the registry, an unstamped config, or a check that cannot run only warns.
  `GNSS_SKIP_IFACE=1` skips it alone; `GNSS_SKIP_PREFLIGHT=1` also skips `node_up.sh`'s EOP and
  F-engine checks.
- **While running.** The broker re-reads every origin in the chains yaml (60 s, 10 s after a
  failure) and serves the verdicts at `curl -s http://127.0.0.1:12060/get_iface`, with a summary per
  chain in `/get_chains`. One read: `python3 -m gnss_broker.iface check-fleet` (from
  `python/scripts/gnss`). MISMATCH logs an ERROR naming the paths and both values.
- **Mode.** `warn` by default. `echo enforce > /var/tmp/gnss-logs/iface_mode` fences a MISMATCH
  node like a node that is down; `echo off >` stops the reads; delete the file to go back to the
  chains yaml's `iface:` (default warn). No restart. The gather and the aggregator are never fenced.
- **Moving the pin** is a broker commit: `python3 -m gnss_broker.iface sync --from <kotekan tree>`.
  `gen_fleet.py --check` ignores the stamp line, so a moved pin does not stop `eop_cron.sh`.
  Sync from a tree, not from a dirty build's REST: a dirty build names no commit, and `sync`
  wants `--commit` for it.
- **A kotekan commit that changes `lib/stages/gnss/gnss_interface.json` is a flag day for the
  starts.** A changed leaf the role compares, even one meaning token, refuses that role's starts
  until the broker's golden is synced. The stamp check covers the sizing sections the role's
  frames are sized from: the node's telem, record.row, record.chan, record.elem, gpu_chain, cube
  and metadata, the gather's telem, record.row, record.chan and metadata, the archiver's cube
  and metadata, the aggregator's metadata. On a config stamped from the broker's golden, a changed or missing leaf there
  refuses and an added one warns; on a config stamped from another golden, a section that moved
  warns, and refuses only where the binary also disagrees with the broker's golden. Deploy the
  three together: the sync (a broker commit), `scripts/gnss/gen_fleet.py
  config/gnss_fleet_chord.yaml` plus the gather, aggregator and archiver configs (their commands
  are in `stack_components.sh` and `cubearch_up.sh`), then the restarts. `GNSS_SKIP_IFACE=1` is
  the override for one start. A change only in record.elem, record.cmb or enums refuses nothing.
- **Rolling back past the stamp** (to a commit whose `gen_fleet.py` has no `_drop_stamp`): in
  the same step, regenerate the configs with the rolled-back generator (`gen_fleet.py
  config/gnss_fleet_chord.yaml`, then `--check`). That generator's `--check` reads every stamped
  config as DIFFERS, and `eop_cron.sh` then stops regenerating them. The EOP table baked into
  them runs out within days, and `node_up.sh` refuses a start with less than 12 h of it left.

### Rows asked by chain

A node generated with `--inject-host`, `--record-host` or `--combine-host` serves each GPU half's
rows of that stage at one path by chain, `/gnss<g>_<host>/<verb>?chain=<chain>` (`rest/host_rows`),
beside the rows' own paths. The broker asks a row by chain only on the halves the manifest hosts
(the chains yaml's `node-hosts: fleet`); every other request goes to the row's own path. A host
that answers 404 by chain runs an older form or binary than the manifest says: the broker logs
`WARN ... answered 404` with the URL and asks that host's rows at their own paths for 60 s. With
`fleet-trim-half-targets: true` in the chains yaml's `common:`, the gather posts each hosted half's
set_trim once per window for all its chains (`rest/fleet_trim_batch`, docs/CHORD_FAST_TRIM.md).
`kotekan_gnss_rest_legacy_hits_total{stage_name,path}` on each node counts what still reaches the
rows' own paths; judge it with `increase()`, since it restarts with the node.

The broker's golden lists `rest/host_rows` for a node and `rest/fleet_trim_batch` for the gather,
so a broker checkout with them refuses older node and gather binaries at their next start,
whatever `fleet-trim-half-targets` says. The deploy order is therefore:

1. Node cycle onto a binary that serves `rest/host_rows`, from the current gnss-broker checkout.
2. Rebuild the gather's binary (`GNSS_BIN`, which the aggregator also runs) and restart the
   gather alone. An aggregator restarted here puts the broker restart 10 min later (#211).
3. Fast-forward gnss-broker and restart the broker. Its watcher must read the gather MATCH.
4. Put the generator flags the node configs were rendered with in the manifest's `common:`.
   Without them `node-hosts: fleet` resolves to none, so the broker asks every row at its own
   path, and a config regenerated from the manifest is the unhosted form. Regenerate (`--check`
   must pass), restart the broker, then gnss-lanerelay, which reads the hosts from the on-disk
   configs at its start.
5. `fleet-trim-half-targets: true`, and restart the broker.

Roll back in the reverse order: the previous gnss-broker checkout first (it asks every row at its
own path, which every binary serves), then the gather, then the nodes. `GNSS_SKIP_IFACE=1` lets one
start through out of order.

On-demand tests of the 404 fallback and the start checks (not CI): `python3 scripts/gnss/rows_by_chain_tests.py`.

## 6. ⚠️ cf06: what is still there, and what will hurt you

**Still on cf06, legitimately:** the cube archiver, the cube compactor, the static cube viewer
on :8877. All of it is the beam-cube product — offline analysis, not the live stack. See
[`CHORD_BEAMCUBE_RUNBOOK.md`](CHORD_BEAMCUBE_RUNBOOK.md). Both its L40S are free, and that is
where GPU benchmarking should live (`CUDA_VISIBLE_DEVICES=1`); the VM's single GPU is in
production use.

**⚠️ The cf06 `stack_up.sh` is gone; do not restore it from history.** It predates the move and
would start a *second* broker, gather and aggregator alongside the VM's, and two brokers would
command the same fleet.

**The per-component launchers of the live stack are gone too** (`broker_restart.sh`,
`gather_up.sh`, `agg_up.sh`, `obs_up.sh`, `viewer_up.sh`). Their `pkill` patterns matched the
units' own processes, so systemd relaunched its copy beside the hand-started one. Start, stop
and restart the live stack with `systemctl --user` (§10).

## 7. Two deliberate delays, so they are not mistaken for faults

* **The viewer waits up to 300 s to start** (`wait_for_broker_chains.sh`), until the broker's
  chain count stops changing for 15 s. It discovers the chain list **once** and caches it, so
  starting it against a half-built broker leaves it showing 1 or 2 chains of 8. That happened.
* **The broker must run free-threaded 3.14t** (`GNSS_PY=/home/kvand/gnss/venv-ft/bin/python`)
  **and with `OPENBLAS_NUM_THREADS=1`** and its three siblings. Both are in the unit. Under the
  GIL every non-L5 chain dies; without the BLAS cap the process spends two thirds of its cycles
  in OpenBLAS's busy-wait (#134). Neither failure is loud.

## 8. Logs

`/var/tmp/gnss-logs/` on the VM — local disk, not the NFS home (259 MB/h of appends where
`O_APPEND` is not atomic), and not `/tmp` (cleared on boot). ~0.7 GB/day.

```sh
ssh gnss 'tail -f /var/tmp/gnss-logs/broker.log'
ssh gnss 'systemctl --user status gnss-broker.service -n 40'
```

Archive before any deliberate teardown you might want to explain later:
`gzip -1 -c /var/tmp/gnss-logs/broker.log > /home/kvand/gnss/logs/broker_$(date -u +%Y%m%d_%H%M%S).log.gz`

The service logs under `/var/tmp/gnss-logs/` rotate hourly by `scripts/gnss/site/logrotate.conf` (daily or past 4 GB,
`copytruncate` because the units hold the files open, 10 gzipped generations). `broker.log.1.gz` and older hold what a
long `tail` of `broker.log` used to.

## 9. Profiling, when it is slow

* **py-spy does not work here.** 0.4.2 cannot read free-threaded 3.14 (`failed to get
  gil_thread_id`). Do not spend time on it.
* **perf needs root** (`kernel.perf_event_paranoid = 4`) and is the fastest real answer:
  `sudo perf record -F 999 -g -p <pid> -- sleep 30 && sudo perf report --stdio --no-children
  --sort dso,symbol`. It found #134 in one screen.
* **`kill -USR1 <broker pid>` dumps every thread's stack** to the log. **ONCE.** As a sampler it
  has killed the broker.
* For a real profile, replay under `broker_equiv` — side-effect-free, no root, no ptrace.

## 10. One definition

**`scripts/gnss/site/stack_components.sh` is the single source of truth** for what each component is
— its argv, its environment, and its working directory. Nothing else defines those.

```
stack_components.sh            what to run, and with what environment
       |
       +-- run_component.sh    execs it in the FOREGROUND
                        |
                        +----- systemd  ExecStart=run_component.sh <name>     (the live path)
```

⚠️ **Why the units exec a foreground runner** and not a daemonising launcher: a script that
*daemonises* (`nohup setsid … &`, `disown`) and `pkill`s a previous instance first is three
faults at once under systemd — `Type=simple` expects `ExecStart` to *be* the process, `setsid`
detaches the child from the unit's cgroup so supervision is lost entirely, and the internal
`pkill` races systemd's own restart.

### The gate that makes #134 impossible to repeat

```sh
ssh gnss 'cd /home/kvand/gnss/kotekan && ./scripts/gnss/site/stack_contract_gate.sh'
```

It compares each **running** process against the definition — **argv *and* environment** —
reports each one, and exits non-zero if any mismatched. The environment half is the point: #134 was a faithfully
reproduced command line with a dropped `export`, which an argv-only comparison would pass.

**Run it after any change to a unit, a launcher, or the definition.** Expect
`checked 17 component(s), 0 mismatch(es)`: broker, gather, aggregator, viewer, rail, lanerelay and the
eleven obs writers. Run with no component named on a host where none is running, it checked
nothing and exits non-zero.

### Editing

```sh
# change what a component IS  -> scripts/gnss/site/stack_components.sh
# change how it is SUPERVISED -> scripts/gnss/site/systemd/gnss-<x>.service
ssh gnss 'sh /home/kvand/gnss/kotekan/scripts/gnss/site/systemd/install_user_units.sh'
ssh gnss 'systemctl --user restart gnss-<unit>.service'
ssh gnss 'cd /home/kvand/gnss/kotekan && ./scripts/gnss/site/stack_contract_gate.sh'
```

⚠️ The viewer is `PartOf=gnss-broker.service`: a `stop` of the broker stops the viewer, and the later `start`
of the broker does not bring it back (a `restart` of the broker does restart it). After stopping the broker by
name, start `gnss-viewer` by name too. On 2026-10-12 a telemetry flag day stopped broker and gather at 12:20Z and
left the viewer down for two hours.
