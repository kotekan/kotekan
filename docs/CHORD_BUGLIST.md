# CHORD GNSS — open items

What is open on the CHORD side (branch `kv/chord-gnss`). Closed items are in
[`CHORD_BUGLIST_CLOSED.md`](CHORD_BUGLIST_CLOSED.md); their narratives are in git history.

**Last reconciled: 2026-12-17**, against kv/chord-gnss `a5481bd3a` (the nodes run int26 `a37cf16ae`, which it contains)
and gnss-broker main `2c701c79200` as deployed on cx40, with live reads: four reviewers read every open entry, a fifth
folded December's session items into new entries, and a sixth tried to refute each proposed closure (summary
`~/gnss/builds/buglist_review_20261217/SUMMARY.md`). Closed: **#248, #240, #205, #226 res** and the R09 probe line;
**#245, #239, #238, #234, #232, #231, #227 res, #225, #219, #201, #198, #195, #158, #246** closed with a residual line
kept below (#239's under #241, #227 res's under #218, #219's in #191 step 3, #195's in #261); **#233** merged into #171.
Parts closed: #191 (0a, 0c, step 2, step 3 on six chains), #190 (a, c, d), #120 (the VM half, the cube leg), #119 (the
root cause), #144 res (GLONASS), #223 (gps_l5). Kept open on the check: **#216**, **#191 step 1 for Galileo**. Opened:
**#251-#266**. After the pass (KV 12-17): closed #181 and #182 (won't fix), #232 residual, #241, #169 residual, #245 residual and #56 residual; fixed and landed #252, #253, #222, #192 residual; opened #267, #268 and #269. 12-18 (thinking): opened #270 and #271. 12-19 (thinking): opened #272. Previous passes: 2026-11-21, 2026-10-13 after the dead-code merge, 2026-10-11 at `0011cf3b1`, 2026-09-12
at `b45949144`.

**Fleet state (12-17):** eight GNSS X-engines on int26 `a37cf16ae`; cx19 stops being the unprojected control at
cycle-20261217c. The stack runs on cx40 since 12-15 17:34Z (broker 12160, gather 11161, cube archiver 12148, gnss-sky
8190) from gnss-broker main `2c701c79200`; gnss-viewer is retired and gnss-sky replaces it. F-engine start 1797470062
(12-17 01:14:22Z), C01 -> RFIA1 (inputs 16/80 masked).

**This copy is canonical;** gnss-broker's docs/CHORD_BUGLIST.md and _CLOSED stop at #244 (`3dde2ac7a5a`, 11-25) and
are a pointer since gnss-broker main `9a0a33b7c8f`. **Check node-config claims against gnss-broker main:** kotekan's
config/gnss_fleet_chord.yaml is a 12-08 mirror (a review against it would keep #232 and #234 open). **KV decides:**
re-sync that file, or label it as a mirror.

**Signs:** `code_resid_m` is meas - model now, so October numbers in the entries carry the opposite sign. The reviewers
date the flip differently (11-21 or 12-02 21:40Z).

**Tags** (in each heading; 2026-12-17, KV):
- `[quick]` a few hours of our own work: no sky, no node cycle: #270, #269, #267, #266, #257, #256, #230, #216, #211, #198, #171, #152, #144, #120, #119.
- `[offline]` analysis on data already archived: #271, #264, #263, #262, #261, #260, #259, #254, #249, #243, #242, #234, #231, #220, #218, #204, #203, #201, #190, #157, #155, #145, #97.
- `[sky]` needs new sky data or a soak: #258, #247, #237, #224, #223, #221, #191.
- `[cycle]` ships only with a node binary cycle: #272, #271, #268, #225, #217, #187, #158, #156.
- `[KV]` waits on a KV decision (the entry's **KV decides** line): #268, #262, #251, #246, #238, #228, #217, #215, #191, #184, #158, #151.
- `[external]` waits on someone outside: Jim, hardware, upstream: #270, #255, #236, #165, #120.
- `[parked]` set aside by KV: #274, #265, #250.

**How to read the marks.** `[tree]` = checked against the working tree, with the check named.
`[live]` = measured on the running fleet, with the date and the number. `[bench]` / `[archive]` =
measured offline, which still works with the fleet down. `[carried]` = believed, not re-checked —
treat as a claim. Every entry names its check or says it has none.

**This file holds only what is outstanding.** An item LEAVES it the moment it closes — it is not
ticked off in place — and a partial result leaves too: the finding moves to
`CHORD_BUGLIST_CLOSED.md` and what stays here is the remaining question, in as few lines as it
takes to state. A list where closed and open items sit side by side stops answering "what is
left", which is the only question it exists to answer.

---

## The axis this list is sorted on, and why it changed

This list has now been ranked three times on whichever resource was scarce — node restarts, then
unconfounded sky time, then analyst time — and each of those constraints evaporated before the
ranking did. The 2026-09-10 reconcile found the real pattern:

**Nine of thirteen entries in the old Active section were written from numbers that a later
discovered *pipeline* fault had generated.** No amount of experimental hygiene catches that,
because both arms of any A/B carry the same defect. Every one of them was eventually found the
same way: **regress a per-(satellite, arc) rate against a physical variable. A physical cause
scales with a physical variable — Doppler, Doppler rate, elevation. A pipeline fault scales with
a COMMAND — a trim, a forecast lead, a configured cap.**

So the first question about any entry here is *is the observable trustworthy*, and the list is
sorted on the only thing that gates the survivors: **where the fix lives.** A fix in the broker
ships today; one in the node binary waits for a cycle; one in the wire format needs a version
bump; one on a bench needs no deployment at all.

---

## The instrument as configured, 2026-09-10 (pair columns updated 2026-10-11)

Resolved through the broker's own loader (`scripts/gnss/broker_multi.load` on
`config/gnss_chains_chord.yaml`) rather than by reading the yaml by eye — the 08-22 pass recorded
that check as not run, and doing it is what found the two errors below. **Eight chains, not five.**

| chain | search | C++ code loop | joint | deep gate | carrier command | notable |
|---|---|---|---|---|---|---|
| gps_l5 | **yes** (only chain) | yes | `rate,slew` | hand list `4 9 27` | — | `model-primacy-max: 32` |
| gal_e5a | no | yes | `clk,rate` | `33` | **on**, cap 10 Hz | the formal pair with e5b (10-11): `rrate-phase-feed` on both, neither feeds the joint state |
| gal_e5b | no | yes | `clk,rate` | `33` | **on**, cap 10 Hz | twin of e5a |
| gal_e6 | no | yes | `clk,rate` | — | — | |
| bds_b2a | no | yes | `clk,rate` | — | **on**, cap 10 Hz (matched 10-11) | |
| bds_b2b | no | yes | `clk,rate` | — | — | twin of b3i |
| bds_b3i | no | yes | `clk,rate` | — | — | twin of b2b |
| gps_l2c | no | yes | `clk,rate` | — | — | `dll-spacing 0.4` (lobe fix) |

**All eight chains now hold a closed C++ code loop and consume the joint state.** The old
three-tier split ("three chains have a loop, two have nothing") is dead. Only gps_l5 has a
search, which is still the frame: every `search admits` mechanism is gps_l5-only, and the other
seven are dead-reckon.

**The gal_e5a/gal_e5b pair is the formal comparison pair since 2026-10-11 (#125):** matched on every non-endpoint
key, so any A/B on it changes exactly one. bds_b2b / bds_b3i remain a second twinned pair (same constellation, same
PRNs, `joint-consume` and nothing else). The joint state is GPS-fed only again.

**State at 2026-10-12 17:05Z, when the F-engine went off for about a week.** Nodes, gather and aggregator run d30be5f66
(telemetry v8, #158; the L5 code fix, #177, verified on the sky); the broker runs the fleet-ADR silence gate (#155
candidate 2) and the projection fields since 13:26Z. Our bad-inputs cron is held for the outage (#164). At the return:
the broker re-anchors to the new F-engine epoch before the nodes are cycled, the cron is restored once bffs posts a
list from valid data, the aggregator's L5 search is judged (#177), and the local commits on kv/chord-gnss are pushed
on KV's word. The memory note `chord-handoff-20261012-fengine-off` has the rollback binaries and the build dirs to keep.

**10-13: the dead-code removal is merged (`d505f3943`, 339 files, −39k lines).** The gather, aggregator and cube-archiver
configs are regenerated; the six node configs, the unit reinstall and the broker/obs/viewer restarts are KV's to run
(auto mode refuses them); the node binary `fleet-d505f3943` joins the canary at the return, with `gather-d505f3943` for
the aggregator and gather. #184–#187 below are what the removal left for later. 221 local commits, unpushed.

---

## Open — the fix is in the BROKER or a script (ships today, no node cycle)

### #270 [quick, external] — GPS L1 C/A's TEC coverage is 82% of DRAO's, against 96-99% on the pilot pairs: its unwiped nav bits make the coherent C/N0 read ~27 dB low, so the TEC tool's gate cuts healthy samples (2026-12-18, thinking; KV: "put the c/a ... on the todo list")
**What [archive; memory chord-tec-night-20261214, fixtures/tec_1218]:** night 12-17 02-13Z. `gnss_tec_chord.py`'s
`--cn0-min 15` gate on `cn0_kcoh_dbhz` drops 38.1% of gps_l1ca grid rows (L5 2.2%, L2C 0.6%, L1C 3.4%); the dropped
rows' prompt C/N0 is 40.5 dB-Hz (p50), and prompt minus kcoh is 26.9 dB on L1 C/A against 7-12 dB on the pilots
(`l1ca_gate.py`). L1 C/A's own fleet arcs restart only 6 times; L5 x L1CA arcs end at gate holes instead. Against DRAO
(`truth_cmp.py`, hourly day 351): gate 15 -> 82% of DRAO's sat-epochs, shape 0.27 TECU; gate 5 -> 92%, 0.31; gate -5 ->
93%, 0.31; 1-s noise 0.010-0.011 TECU throughout (`gate_test.sh`). What is left is the squared fold's half-cycle steps
(256 repaired, 871 short pieces cut at steps; more short pieces at the lower gate).
**Fix now [quick]:** gate data chains (gps_l1ca, bds_b1i, bds_b3i) lower, or on the prompt C/N0, in the tool;
`--max-noise-tecu` still drops a replica on noise.
**Fix for good [external]:** wipe L1 C/A's LNAV bits from a site bit source, as GLONASS L2OF's are, which also lifts the
squaring. KV 12-18: no C/A bit source until the new year and new standalone hardware.
**Check:** L5 x L1CA holds >= 95% of DRAO's sat-epochs with shape <= 0.3 TECU.

### #269 [quick] — a joint clock rate that goes NaN kills the chains that read it: gx10's broker lost 13 of 15 chains
for 43 h (2026-12-17, gx10)
**What [carried, gx10 session 12-17]:** at 12-16 00:47:43Z gx10's broker took a ~5077-chip joint clock step, its joint
clock rate went NaN, and 13 of its 15 chains died on ValueError from the NaN (deadreckon gw_nav_fields and others).
gw_1202 was among them, so gx10 decoded no GuoWang pages from then until its restart at 12-17 19:33Z. CHORD's broker
and the DRAO site broker run the same deadreckon code; neither has a CHAIN DIED in today's log.
**Next:** find where a NaN rate can enter the joint clock (the step's rate estimate), refuse a non-finite rate there,
and make the consumers skip a non-finite value rather than raise. A chain death should also restart the chain or the
broker (gx10 sat dead for 43 h).
**Check:** a replay or unit test with a 5000-chip step keeps every chain alive and the rate finite.
**Evidence [carried, gx10]:** gx10:/home/lwlab/gnss/bladerf/broker/nan_clock_20261216/broker_journal_0047Z.log (2934
lines, 19:47:25-19:50:00 EST, coordinates filtered; worktree kv/bladerf-gnss at its 12-15 17:17Z start). From 19:47:30
local, JOINT-CLK[trk] "COAST (refused: step -5077.142 chips from the last adopted joint clock)" on glo_l2of, glo_l3oc,
bds_b2b and glo_l2oc, and gal_e5a/e5b refuse an E13 ESCAPE implying ~-1415 chips. The first NaN is 19:47:43.025 on
glo_l3oc ("dead-reckon: (l-a) +nan ppm from the JOINT[trk] state", "clock-freq bias +nan Hz"). 13 CHAIN DIED lines
follow by 19:49:32: gw_1202's traceback runs deadreckon.py:2629 dr_seed -> gw_nav_fields -> gw_nav_frame ("cannot
convert NaN to integer ratio"); the other 12 "cannot convert float NaN to integer". Where the rate first goes NaN is
not found.
**Root cause [gx10 journal + tree, 12-17]:** not a one-off. From 12-16 00:24Z gx10's tracker-fed state ran away (rate
0.0002 -> 0.5 chips/s in 4 min, then pinned at the 1 chip/s clamp, sigma flipping 0/inf, clk to 5e6 chips) while the
search-fed state stayed at -1102.6 chips; the -5077-chip "step" was trk minus search. gx10's and the DRAO site's
kotekan-tree state_filter.py (569801637, 11-21) lacked gnss-broker 1b37711cd6e (12-10): it zeroed P[0,1] directly,
which can leave P indefinite (CHORD's own 12-10 divergence), inside a loop where every chain is primary and the feeders
consume the clock, rate and slew they feed. Then every "abs(x) > bound" gate let the NaN through.
**Fixed:** DRAO site kv/standalone-site c742a574f, live 21:01Z (state_filter = broker main + the two below; deadreckon
and cli ported). gnss-broker kv/nan-guard-269 2b965c252eb (NaN refused in the filter and every joint consumer) and
b51ef3b2c03 (trk_unfit runaway gate --joint-trk-runaway-rate 0.1 chips/s / --joint-trk-runaway-chips 100 against the
search-fed state; the filter starts cold after three rate clamps in 60 s): gnss-broker main b51ef3b2c03, live with
the 12-17 21:15Z cut-over. gx10: kv/bladerf-gnss 6d9f38a5c, live 21:03Z (KV's OK). All three healthy after restart
(DRAO site trk n=25 sigma 0.037, gx10 n=13 sigma 0.039; no NaN, no runaway, no chain deaths). Left: a dead chain still
does not restart the broker (only all-dead exits); close #269 after a quiet week.

### #267 [quick] — silent GuoWang codes pass the presence gate for minutes at a time: the broker arms and releases them,
and every release ends in a trim WARN (2026-12-17, review of #169)
**What [live, cx40 broker.log 15:21Z; tree]:** gw_1202's QPOP over 900 s: 1243 present 10% (44/447, q 3.10±0.66), 1443
31%, 1696 17%, 556 0%. These are latitude-gated codes, silent at DRAO (memory gw-latitude-gated-silence-20261212), and
1243 cycles armed -> released in FLEET-TRIM READBACK ("1243:-0.008(rel)" 15:04:33Z). They lead cx43's trim expiries
(1243 103, 1443 83, 1696 82, 556 74 since ~02:00Z). guowang_db.py has a --silent list that the presence gate does not
use, and the broker has no latitude gate.
**Next:** keep a code the library marks silent at our latitude out of presence (or out of the arm set), and check how a
silent code reaches q ~3 at all (noise floor, a neighbour code's sidelobe).
**Check:** the four codes' QPOP present fraction near 0 and no arm/release cycles for them over a day.

### #266 [quick] — a broker start can fail to import skyfield on some chains, which silently disables their signal-capability filter until the next restart (2026-12-17, review E)
**What [live, cx40 broker.log]:** at the broker start of 12-17 01:20:53Z, `signal-capability` printed "block lookup
FAILED (No module named 'skyfield') -> filter DISABLED" on gps_l5 and glo_l3oc. The other chains in the same start
loaded the registry. The 01:31Z restart was clean. Why the import failed is not known.
**Next:** add "block lookup FAILED" to the post-restart grep, next to CHAIN DIED; then find why the import failed.
**Check:** no "block lookup FAILED" line after a broker restart.
**12-17 detection, to land [tree, gnss-broker kv/buglist-fixes-1217 `95bbacd3746`]:** fleet_health's broker_start check reads
every start in the log's tail (the newest start's failed chains make it bad; an earlier failed start shows as
"earlier"), and the runbook's post-restart grep names the line. Open: why the import failed.
**12-17 landed:** gnss-broker main 9a0a33b7c8f; a manual run reads broker_start {"bad": false, "carried": true}.

### #264 [offline] — fadr_abs jumps on 4.5% of GuoWang 2-s steps against the polled gauge (2026-12-17, dtv)
**What [archive, dtv's 16-instance poll 12-17 11:31Z; memory chord-beammaps-dtv-20261210]:** fadr_abs (kv/fadr-abs
`0f8638d8fc4`, the gauge-free fleet phase the beam maps use) differs from the polled gauge by > 0.05 cycle on 4.5% of
GuoWang 2-s steps. thinking's reading [carried]: an |A|-weighted mean over a signed subset of instances that churns
between steps.
**Next:** hold the subset (or the weights) fixed across a step, or flag the steps where it changed.
**Check:** the same poll shows < 0.5% of steps past 0.05 cycle.

### #262 [KV, offline] — QZSS L6 arcs break 35-88 times per satellite-hour, against 0-2 on the other symbol chains: site L6 gaps and wrong CSK values (2026-12-16, thinking + coord; review C2)
**What [archive, fadr arcs 12-16; memory chord-svn49-mirror-pickup-20261216 and the coord handoff 12-16 ~09:3x-10:0xZ;
builds/l6gap_1216/]:** L6D 35-53, L6E 38-88 arcs/sat-h in every fold mode (19:16-20:55Z: L6D 43.4 on J201, L6E 74.0 on
J211). Two causes found. (1) Site L6 gaps: the site's qzss_l5 tracker loses prompt for 3-20 s every 1.5-2.5 min, the L6
despread gates off, and 4-9 s holes follow. (2) Wrong CSK values at a median conf of ~3 sigma. Only J201/J211 are
streamed; the other L6D slots despread on the bare code (memory chord-qzss-j195-flap-20261212). Since 12-16 21:54Z the
relay posts conf on L6 values (`--post-conf 11,12`, dad17e3afde); no L6 recount since. A J09 lane through a hole should
be held (elem_dir_hold_s 1500 s, a static source), but nobody has shown it (review E). The site clock fix f61dc31c4 is
committed; its deployment is not confirmed [carried, review C2].
**Fix:** at the site, hold the L6 slot through short L5 losses, or fix the qzss_l5 DLL slips; the node's conf_min on L6
values.
**KV decides:** set the node's conf_min on L6 values (int26 has the masking); and keep this as its own entry, or fold it
into #245's residual.
**Check:** an L6 recount on a night after the fix: L6D/L6E within 2x of the other symbol chains.

### #261 [offline] — sbas_l5 PRN 133 and glo_l2p R25 cycle release -> rail: each re-seed lands off the peak again (2026-12-17, reviews A and E; the sbas_l5 split from review C2)
**What [live, cx40 broker.log 12-17]:** the lobe referee (185c96248, closed #195) releases a railed PRN and restarts it
from its seed, so a PRN whose seed sits more than a clamp from its peak cycles release -> rail every ~2.6 min. sbas_l5
PRN 133 was released 10 times in 45 min (10:01-10:46Z, trim +0.83..+1.47, at the 1.47-chip clamp); glo_l2p R25 16 times
by 13:30Z, 13 of them 11:49-13:30Z (review E). Standing offsets on the same satellites: sbas_l5 readback 02:00-13:07Z
(1300+ readbacks) S131 median -0.29 chip (p10/p90 -0.46/-0.15), S133 -0.53 (-1.47/+0.73), S135 +0.23 (+0.09/+0.38),
all -0.19 (review C2); on 11-21 it read +0.48 chip median with PRN 133 ~+1.5 (the old "Smaller, still true" line).
Out-of-band trims 12-17 10:28-12:41Z: sbas_l5 -0.203 and glo_l2p -0.082 chips (review B).
**Next:** where PRN 133's and R25's seeds come from against the trim each settles at, and why S131 and S135 sit ~0.5
chip apart. Under the no-tables rule the per-satellite offset is the root to find, not a constant to store.
**Check:** at most one release a day for each.

### #260 [offline] — 12-17 02:52-03:04Z: gal_e5a's and bds_b2a's own clock walked 2.5 chips off TRK_STATE, and every cycle adopted the difference (2026-12-17, review B)
**What [live, cx40 broker.log, review B]:** the "legacy" clock in their `JOINT-CLK[trk]` lines walked +0.19 chip per
30 s (153.07 -> 155.61 chips) while TRK_STATE held 151.98-152.07, with ADOPTED every cycle (|delta| up to 3.55 chips,
inside joint_clk_max_chips 5), and snapped back at 03:02:47Z. In the same minutes gps_l5 logged 87 cp-fit flushes with
no transit near (#119) and the e5a search monitor printed garbage. The other four trk chains stayed under 0.9 chip: only
the 1176.45 MHz chains moved. Not a #152 latch (B: 0 latch minutes 12-16/17 on TRK_STATE against the search clock).
**Candidate (unchecked):** the pooled l-a rate, fed by the same band's cp fits (#191 step 4).
**Next:** those chains' l-a rate and cp-fit history over 02:45-03:10Z, and whether any arc broke.
**Check:** none yet; it has been seen once.

### #257 [quick] — DTV tools stop silently: steering skipped for 25 h on a stale frame0.json, and the 10-min saves stop when Kerberos lapses (2026-12-15, dtv)
**What [carried, dtv D 12-15 20:30Z and 12-12 02:20Z; tree kv/dtv dtv_steer.py:508]:** gnss-dtv-steer skips a GPU whose
frame0 (builds/gw1202/frame0.json[-1]) is off the latest frame. With the 12-14 19:07Z start missing from that file,
steering was off 12-14 19:14Z -> 12-15 20:48Z (131k "skipped" lines) while the unit stayed active. fleet_bringup now
appends the entry (gw_frame0_sync.py wrote 12-17's at 01:26:19Z), and after any frame0 change steering drops its
assignments until an identify. The watcher's saves go over ssh (rsync): a lapsed ticket stops them and node /tmp copies
pile up.
**Fix:** each raises an ALERT, and the steer unit fails, after N minutes skipped or unsaved; #171 has to carry it to a
person.
**Check:** a stale frame0.json or an expired ticket gives an ALERT within 10 min.

### #256 [quick] — DTV: MUOS channels trip whenever they are restored from unfolded or > 15-min-old weights, and the watcher's recovery has three holes (2026-12-17, dtv)
**What [carried, memory chord-dtv-handoff-20261106 12-03 .. 12-17 01:54Z; tree kv/dtv]:** MUOS (fids 1844-1944) tripped
after restores on 12-03, 12-08 (16 ch), 12-11 (24), 12-15 (cx19 1846) and 12-17 01:27Z (22, from 3-h-old saves across
the outage); each needs a fresh setup + identify on KV's go (12-17: 02:12-02:44Z, in a CX-1-clear window, #231
residual). Holes: a second trip of one channel waits RETRY_S 3600 s (`scripts/dtv/dtv_roll.py:370`) and a restart
resets the count; a restore built from a save taken in the tripped state loads the channel '-/-' with trips 0 and never
recovers; the watcher restores only a GPU it sees 600..30000 frames after its start.
**Next:** the watcher runs setup + identify itself after a stale or unfolded restore (the fold itself is #251); retry the
second trip; never save a tripped channel's state.
**Check:** an F-engine start with no hand setup ends at 317/317 with 0 trips.

### #251 [KV] — an F-engine start cannot be folded until someone measures its pol_step by hand: since 12-17 01:14Z the lane relay sends no instrumental phase and DTV restores are unfolded (2026-12-17, thinking + dtv)
**What [live 13:20Z and 13:37Z, tree]:** `fixtures/obs/lane_relay/current.json` inst_phase knots 0, why_none "the
pol_step of start 1797470062 (2026-12-17T01:14:22Z) were not measured" (C1: cx43 inst_phase_knots 0 on both GPUs,
13:00Z), so every carried lane rides the pooled delays of #246, which the relay does not log. elem_ref_cron measures a
start's sample steps itself (01:40:03Z), but pol_step is set only by hand (`fengine_steps.py pol-step FRAME0 N`,
measured with kv/dtv `dtv_polstep.py`), and `steps_between` refuses any span that crosses a row without one.
sample_steps.json: 12-14 19:07Z has neither steps nor pol_step; 12-16 and 12-17 have steps only; the last pol_step is
the 12-11 21:02Z start. The relay's table was cal_1216 (start 1797380148), so it ran until the 01:14Z start. The same
gap leaves every DTV restore since 01:45Z unfolded (#256) and pre-12-14 saves unfoldable. With cx19 projecting
(cycle-20261217c) cal_1217 (07:51Z) is the last directly solved Tau A cal; later starts need `cal_steps.py` on the table.
A table built from cal_1217 needs no pol_step today: `steps_between` returns zeros when the table's start equals the
data's start, and cal_1217 was solved under 1797470062 (review E). Every later start still needs pol_step.
**Also [carried, thinking]:** G03's inputs 50/114 were nulled at 04:31Z (the row's +3/+2 is the board fill; the analog
moved -3.39/-0.39 ns), but the posted auto_ref (01:40Z) still carries the turn: fold_steps never re-folds an entry made
under the current start.
**Next:** measure pol_step at each start the way elem_ref_cron measures the steps; re-fold current-start entries on a
row edit; log the relay's pooled table.
**KV decides:** measure 1797470062's pol_step (dtv_polstep, which writes the step table), or build the relay's table
from cal_1217 now; and whether pol_step is measured automatically at each start.
**Check:** current.json inst_phase knots > 0 within an hour of a start with no hand step; dtv's restore log says folded.

### #250 [parked] — the site's GLONASS sign check catches a slip only after CHORD has wiped 1-3 rows with the wrong sign: hold a weak satellite before it slips (2026-12-17, KV: "We should park this work until after the holiday break -- can you add to the todo list to investigate this in the new year?")
**What [live, 12-17]:** the standalone site's `nav_symbol_anchor.py` (kv/standalone-site) checks each GLONASS stream's
sign on every string's time mark, every 2 s (6c976b087). Since 05:18Z it also holds a satellite unresolved after any
re-anchor, re-acquired streams included, until its marks agree for 30 s with no gap over 6 s (9fc6c64d6). thinking's
05:29-06:00Z read: CHORD's non-common L1OF/L2OF breaks fell from 28.5/h (02:45-03:25Z) to 13.5/h, none more than 2 s
inside any of 7 holds, at 3.1% of L2OF satellite-time held. What is left is catch lag: each burst's first 1-3 breaks
(1-6 s), before the next mark shows the slip.
**Open:** a gate that holds a satellite before its first slip. The streams that slip are weak at the site: rising or
setting, 13-25 of 30 marks a minute, Hamming corrections climbing, re-acquired several times (R14 at 46 dB thrashed for
5 min). Candidates: a mark-rate gate, a C/N0 floor, a re-acquisition count. Each costs held time on healthy satellites,
so weigh breaks prevented against seconds held.
**Check:** `[archive]` the anchor log (`~/gnss/standalone/run/runs/live/sa-navsym-anchor.log`, HH:MM:SS only),
`nav_decode_glo.log` (marks per minute per PRN), and thinking's split and hold reads with the replay script in
`~/gnss/builds/glo_hold_1217/`. A candidate gate replays against those break lists before it goes live.
**12-17 [live, guowang; carried, coord]:** a real R04 flip at 01:55:57Z was caught 14 s late (its mark ~8 s late; guess:
nav_decode's window chaining across the flip): 1 of 5 catches. A site anchor restart clears every hold and UNSTABLE mark (both in memory),
so a hunting stream posts resolved again until its next re-anchor.

### #274 [parked] — the site's code libraries have no single source of truth: unify GuoWang and CentiSpace into one library with one write path (2026-12-20, KV: "let's get the unified library plan into the todo", for after the holiday run; until then a person stays in the loop)
**What [live, cx40 units and crontab, 12-20]:** the GuoWang library is `guowang_1202_db.json` on kv/gw1202
(`~/gnss/gw1202-wt`): git-tracked, written under `/var/tmp/gnss-guowang-db/lock` by the census fold (gnss-gw-census-fold,
every 30 min), which copies it to `standalone/run/gw/`. The site table (sa-gw-ephem-table), CHORD's table (crontab */2
from gw1202-wt, then gnss-gw-navtable), code_discover and the orbit archive read it. The CentiSpace list is
`standalone/run/cs/cs_db.json`: a plain file with `.bak` copies only, written in place by sa-code-discover
(auto-apply since 12-19 19:02Z, KV), read by sa-cs-ephem-table, the site broker's prnmap and sa-cs-corr, whose table
gnss-cs-site-table copies to CHORD. CHORD's cs_1176 `detectors-prns`, `detections-pair` and the aggregator's
cs_1176_search are typed by hand (gnss-broker main `bc1c42a75cf`, 12-19).
**Gaps:** (a) code_discover's GuoWang finds reach nothing (`--census-inbox=` empty since 12-12, over false-code fears);
(b) gnss-broker main still carries an 11-21 GuoWang library (230 satellites against 235), the default path of
`guowang_db.py` and `gnss_beam_cube.py`; (c) kv/gw1202 holds ~1036 commits that exist only on our disk; (d) gx10 keeps
hand copies of both; (e) CHORD's CentiSpace lists drift with every automatic addition.
**Plan (none approved):** (1) cs_db into git under the shared lock, code_discover writing proposals for the fold;
(2) reconnect GuoWang discoveries to the census inbox behind the CentiSpace gate (SNR >= 6, |offset| <= 1 kHz);
(3) retire the stale gnss-broker copy and point every default at the library; (4) generate CHORD's cs_1176 lists from
the library (coord; needs a cycle for the aggregator); (5) gx10 reads the library at bring-up; (6) **KV decides:** push
kv/gw1202 off-site (a private branch is fine). Two files, one place, one writer: merging the formats buys little.
**Check:** none yet; the inventory above is the 12-20 read. Memory: guowang-library-unify-todo-after-holiday.

### #242 [offline] — in a boresight transit the trk chains fall back to the search-fed joint state and adopt its clock (2026-11-23, from the restart analysis)
**What [live, cx40 broker.log 12-17, review A]:** the tracker-fed joint state (TRK_STATE) takes no updates while a
satellite is in the transit cone (jtrk withholds its feed), goes stale, and every `joint-source trk` chain (gal_e5a,
bds_b2a, gal_e5b, bds_b2b, bds_b3i, gal_e6) switches to the search-fed state. 12-17 after the bring-up: 5 fallbacks on
every trk chain (01:41, 02:03, 07:53, 09:15, 10:59Z; 3.5-20 min each, ~69 min in all), in the same windows as the JTRK
"held: transit" lines. 785 JOINT-CLK[trk->search] lines, all ADOPTED: |delta| max 0.87 chip, 57 over 0.5, none over
1 chip; steps at the switches -0.14..+0.25 chip. On 11-21 tracker minus search reached +2.6 chips
(cf06:/var/tmp/kvand-restart-1121/joint_all.log). Likely causes of the drop, not attributed: 3c56ba37036 (11-21) and
2d728d540e5/1741f2c09f6 (12-06).
**Open:** whether the 0.5-0.9-chip adoptions in a transit cost Galileo arcs (#155). The #119 gate keeps false detections
out of the cp-fit history, not out of the clock solve the search state reads.
**Next:** per transit, the consumers' JOINT-CLK adoptions and their code_resid_m against the arc losses.

### #238 residual [KV] — the broker's frame0 anchor is a float64: 75 ns early on every chain (2026-12-17)
**Open:** the broker's utc0_sample0 is a float64, so the frame0 anchor is 75 ns early on every chain (3814.7 ns against
the true 3890 ns; memory chord-sample-grid-gpst-20261204). It affects absolute timing only.
**Closed 12-17:** the track-beam loop the entry was about was retired 12-09 (CHORD_BUGLIST_CLOSED.md).
**12-17 [tree, guowang]:** not quick: utc0_sample0 is one float in the broker's context, used across deadreckon
and fleetadr; carrying frame0 as integer ns plus a fraction touches every user and the replay digests. The 75 ns
is common to every chain, so the receiver clock absorbs it. **KV decides:** carry it exactly, or won't-fix.

### #231 residual [offline] — CHUANGXIN 1-03 / 1-04 at 369.05 MHz: null them (2026-12-17)
**Open:** null CX-1-03/04 at 369 MHz by DTV-side steering or a separate stage. #190 cannot do it: GnssN2Project covers
1140-1304.9 MHz (61c07f2c5). dtv_steer.py is built for MUOS: its 10 s update, 30 s rate and per-pass eigen start need
checking against a LEO that crosses the sky in ~13 min. Until then the pass freeze holds 8 GPUs ~15 % of the day, and DTV
setups must wait for CX-1-clear windows.
**Closed 12-17:** the pass freeze, live since 11-21 (kv/dtv `cd9eb77d2`, `--pass-tle`, cx1.tle by cron)
(CHORD_BUGLIST_CLOSED.md).

### #230 [quick] — no alert for the first GuoWang satellites at 1174.404 MHz: the filed odd 50° planes would land inside the L5 / E5a band, and railing will be the first sign (2026-11-07, KV: "our first indication will be railing at 1174, so maybe we should set up some sort of watch there, maybe flag as a todo, we can likely hand that to Jim to add to the Prometheus / grafana alerts")
**What:** the ITU filing (CM20 2023) puts 216 more GuoWang satellites in 12 odd 50° planes at
1174.404 MHz (GPS L5 - 2.046 MHz), RAAN midway between the 12 flying 1202.025 MHz planes; the polar
rings may instead use 1178.496 MHz (L5 + 2.046). None fly yet. The gw_1202 chain and the beam dump do
not cover either carrier, but the F-engine does: a satellite at the filed pfd (-129.3 dB(W/m2/MHz), the
same as 1202) clips the 4-bit samples in a narrow block of channels on a close pass, as the 1202 ones do.
**Watch:** freq IDs 6003-6023 (1172.36-1176.45 MHz) for 1174.404, and 6024-6044 (1176.45-1180.54 MHz)
for 1178.496 (f = freq ID x 195.3125 kHz). Signature: the clip fraction rising together across the
block for 1-3 min, fleet-wide in the same seconds, with no GPS or Galileo L5 transit to explain it.
Quiet-sky L5 already has a broad clip hump over 1173-1180 MHz, so alert on a pass-shaped excess over
each channel's quiet-sky rate, not a fixed threshold. Source: gnss-rail.service (rail_watch.py record,
per-channel hi/lo clip fraction every second).
**Proposal (for Jim):** export a per-band clip fraction for the two blocks to Prometheus and add a
Grafana alert on that excess. When it fires, match the time against the predicted 1174 slots and add the
channels to the beam dump to decode codes and IDs.
**12-17 [tree, live, review A]:** CentiSpace-1 G05 (cs_1176, lobe 1174.4-1178.5 MHz, fids 6013-6034) sits in both watch
blocks, so a pass-shaped alarm must exclude its passes. A launch into the odd planes shows first in gp_refresh's
last-30-days set (e3302aabbdf, 12-16). The input is live: gnss-rail on cx40 writes fixtures/obs/rf_chan_<day>.jsonl.
Fold this into the oddsat alarm plan, which is planned but not built.
**Status:** filed 11-07, not started. Orbits, numbers and channels: the GuoWang Full Build page
(https://claude.ai/artifact/FKaSJgsCPb3HYuxg6DVEMR; sources in builds/gw1202/future/).

### #211 [quick] — restart ORDER: a broker restart on a cold search throws the model-primary chains onto grating lobes; the rule is scripted, one gate is unbuilt (2026-10-19, measured, self-healing)
**What:** on 10-19 a broker restart within minutes of an aggregator restart bootstrapped on a cold search, and every
model-primary chain walked back from grating lobes for half an hour (CHORD_BUGLIST_CLOSED.md). **Rule:** the
aggregator is the one instance never to cycle beside the broker; restart the broker only once the aggregator's LABEL
CONSENSUS / relabel lines have quieted (>= 10 min). It is scripted in fleet_bringup.sh (0c97e5f41a7, 12-12): the broker
restarts in the first quiet window at least 10 min after the aggregator, then a gps_l5 clock gate (12-17 01:31Z: 0 CHAIN
DIED, BOOTSTRAP 6 sats). Guards since [tree, review A]: 2d728d540e5 (12-06, the NH offset must settle before it is
published or hinted: the relabel holdoff), 1741f2c09f6 (12-06, seeds withheld while a solve is coming), 79bbcab556b and
5d29fbcbd21 (12-12, NH-JOINT and bias guards). #106 folded in (11-21): after each restart 3-4 gps_l5 PRNs sit at the
1.47-chip trim clamp from ~t+0.5 to t+5 min, settled by t+7.
**Open:** the gate "no slew while the joint state is unestablished and the tracker is proven on peak" is not built
(10-20: before the joint feed, a fresh broker's dead-reckon model lacks each band's learned tau and slews on-peak
trackers by a chain-wide gap, ~100 m for ~5 min). No restart on a cold search has been tried with the new guards, since
fleet_bringup avoids one.
**Check:** the 10-19 judge after a broker restart: at T+20 min every model-primary chain has 0 excursions and no lobe
walk, and 0 CHAIN DIED.

### #220 [offline] — the GLONASS chains (glo_l3oc, glo_l2oc, glo_l2of) carry per-satellite / per-signal code offsets against the GPS/Galileo/BeiDou chains, so none can join the tracker-fed joint state (2026-10-28)
**What:** all three GLONASS chains are unfed and stay `joint-source: search`.
- **Chain medians** (m, clock included, isb_obs_ext 10-26 06-13Z): glo_l3oc 4463.48 vs gps_l5 4450.93, so L3OC sits
  ~+12.5 m.
- **Per satellite:** R10 -37 m (trim -1.08), R16 -14 m.
- **#210** found glo_l3oc's +44 U / +8 N / +5 E (10-19) to be a SATELLITE-SIDE term (the FDMA broadcast clock that
  the R records carry), with a month-scale day-to-day of 4-8 m.
- **New 10-28: glo_l2of** (FDMA L2, live since 17:00Z) adds per-frequency-channel (k) inter-frequency biases, the
  known FDMA hardware delay per carrier, on top. glo_l2oc is CDMA, and its offset has not been measured.
**Next:**
- re-run isb_obs_ext with glo_l2of rows once the obs archive has a night of them;
- the per-k structure of L2OF against L2OC/L3OC on the same satellites (M+/K carry several);
- decide whether GLONASS joins TRK_STATE with its own clock term (an inter-system bias state, which §6.2 ruled out
  for the per-signal offsets) or stays on search.
Root-cause first: no calibration table (KV 10-24).
**11-21 (KV): #210's L3OC table is root-caused here, not kept as the fix.** `GLO_L3_BIAS_M` (`5e9befd9c`, per SVN:
the two K2s transmit L3OC ~135-138 m early against the FDMA broadcast clock, three K1+/K1B ~41-44 m late) stays live as a
stopgap, since pulling it puts R06/R08 ~4.6 chips off. Find where the term comes from (L3OC's own CDMA navigation-message
clock, or a published C3 bias), then drop the table. Until then: R28 (SVN 809) unmeasured, re-measure at a slot change.
**12-16/17 [archive, isb_obs_ext; live, broker.log; reviews A and B]:** glo_l3oc's chain median reads -3.8 / -4.3 m from
gps_l5 (meas - model; the 10-26 +12.5 m is the old sign). Against the L3OC median R10 reads +41.3 / +38.9 m (trim
-1.01 / -1.07 chips) and R13 +30.4 / +46.7 m (trim -1.22 / -1.35). glo_l2oc - glo_l3oc is +33..+40 m on
R06/08/19/20/23 but -2.1 and -3.9 m on R10/R13, so R10/R13's L3OC carries a ~+40 m term their L2OC does not. Slots 10 and
13 are not in GLO_L3_BIAS_M (it covers SVN 803/804/807/808/813). R13's L3OC trim (-1.35) sits at 92 % of the 1.47-chip
clamp: at the clamp the chain loses R13, and the term uses half of L2OC's 73-m referee bar (#201 residual). Out-of-band
trims 12-17 10:28-12:41Z: glo_l2oc -0.199, glo_l3oc +0.104 chips. Same class as SVN 807/808/813: root-cause it, no
constant.

### #204 [offline] — fleet-wide window starvation: five storms overnight, the 00:23 rotation stalls the broker, and the runbook's check is gone (2026-10-18)
**What:** five clusters of FADR BREAK on 8-10 chains within ~2 s, all `silent0` gap 255-263 on every PRN: 03:07:44,
03:08:20, 03:09:16, 03:26:18, 03:57:30Z; none after 03:58Z (10-17 13-24Z ran 5-85 such clusters per hour, and 00:23-02:4xZ
today 1-24 per 10 min, so better, not new). In 3 of the 5 every chain first logged "COMB-DLL: no windows yet" /
"PROMPT-CN0: no estimate (no windows)" for ~11-16 s while TELEM kept counting frames (gaps 0, ~715 windows per 30 s) and
the broker log had no gap over 0.8 s: the loss is inside the broker (the ~10.7 s window ring) or between TELEM and the
chains, cause not found. **The runbook's check (section 4) cannot be run:** the gather exports no
`kotekan_buffer_recv_dropped_frame_total{stage_name="/telem_recv"}` (kotekan omits a counter until it first counts; it
has never fired since 10-13 21:08:57Z), so a gather overflow is not what these were. **The 00:23Z logrotate stalls the
broker:** copytruncate + gzip of ~1.9 GB (broker 750 MB + aggregator 1.0 GB at the time) made broker passes overrun the
2-s interval 138 times in 00:23-00:25Z (49/52/32 a minute, worst 3.42 s, against <= 6 a minute otherwise). Tonight's
pair is projected at ~2.1 GB aggregator + ~1.55 GB broker (aggregator ~87 MB/h of per-pass /gps_search lines since the
F-engine return; not new: 10-12 was 1.10 GB). Also 11:20-11:28Z: 69 overruns with user CPU at 66-67 %, cause unknown,
and the nodes logged a burst of "trim EXPIRED" then. **Fix [script]:** rotate under `nice -n 19 ionice -c3` and
`compresscmd` at low priority (or delaycompress), or cut the aggregator's per-pass INFO lines (NHPROF + per-PRN result,
~160 lines/s) to DEBUG; re-add a drop counter the runbook can read (export 0 at start); then find what empties the
broker's window ring for 11-16 s.
**11-21 review:** the GC pacing is gnss-broker `23357a68` (live as gc-interval-s 21600), not `decca102e` (the fleet-ADR non-finite fix), and nothing links the 10-18 storms to GC. Not done: nice/ionice/delaycompress in scripts/gnss/site/logrotate.conf, and a drop counter on the gather's :12051/metrics.
**12-17 [live, cx40, review A]:** the host is cx40 now; logrotate.conf moved unchanged (be1dddbdbbc: no nice, ionice or
delaycompress; cron :23). broker.log grows ~4.2 GB/day, so the 4G maxsize rotates mid-day at an unplanned hour, and gzip
runs at normal priority. The gather still exports no /telem_recv recv_dropped counter (12:21Z). 12:23Z: the
1176/E6/B3I chains spend 1.1-1.4 s of each 2-s pass (max 2.1-2.9 s, 3-10 % overrun), with no capacity gauge or alert.

### #203 residual [offline] — gps_l5's search clock solve drops to not-established with 5-7 satellites present (2026-11-21)
**Open:** gps_l5's search clock solve drops to "not established" with 5-7 satellites present (64 WITHHELD lines 02:41-03:04Z 11-21); why it scatters is unexplained.
12-17 02:00-12:20Z [live, review A]: "nh hint: search solve not established" in 78 two-minute windows, donor WITHHELD in
43 minutes per chain (bds_b3i), 17 of them in hour 02; the 12-06/12-12 solve changes (73c090e1a6a, 2d728d540e5) did not
remove it. The spells also gate NH hint learning (searchhint.py:161). **Next:** log n present and the solve's scatter at
each not-established verdict (clockhealth).
**Closed 11-21:** #191 step 0c COAST `a3bfeabfc`: bds_b3i held 152.26 -> 151.88 over 02:47-03:07Z 11-21, 0 JOINT-CLK refusals (CHORD_BUGLIST_CLOSED.md).

### #201 residual [offline] — L2OC still leaves its peak ~4 times in 12 h (2026-12-17)
**Open:** L2OC still leaves its main peak ~4 times in 12 h (12-17: R06, R08 and R10 twice, each released by the glo_l3oc
referee and re-armed in 30-38 s). What kicks a settled loop off its peak is open, as are fix (2), the birth test for later
BOC chains (test the seed at cp and cp +-1 chip, keep the strongest fleet q), and fix (3), holding the integrator while
the PRN is not present (not built). R10/R13's L3OC carries a ~+40 m term (#220), which uses half of the 73-m referee bar
on those two.
**Closed 12-17:** fixes (1) and (4), `--xband-referee glo_l3oc` (3c9c4df4467) (CHORD_BUGLIST_CLOSED.md).

### #198 residual [quick] — a parallel fleet roll takes ~3.3 min to REST and ~6.5 min to frames; the stop/start split is unmeasured (2026-12-17)
**Open:** cycles roll all eight nodes in parallel: 12-16 regen 20:59:57Z, node_up x8 "up" 21:03:15Z, frames
21:03:38-21:06:43Z (cycle-20261216w/go.log). Whether a node's ~3.3 min is the stop or the start is unmeasured.
**Closed 12-17:** the serial ~30 s per node is gone with the parallel roll (CHORD_BUGLIST_CLOSED.md).

### #184 [KV] — four finished A/B arms stay in the broker because retiring them moves the replay digests (2026-10-13)
**What [tree]:** the removal pass retired every finished A/B except the ones whose live arm changes the `broker_equiv`
digest of the seven recorded replays: `--n2-combiners` (the path-B population), `--seed-bias-source` ema/slow with
`--seed-bias-alpha`, state_filter's median gauge, and fits' optional `fft_len` precision argument. Each keeps a dead arm
and its flag. The replays predate the L5 code fix (#177) and telemetry v8, so re-blessing their digests under the new
arms would bless a run nobody can reproduce.
**Fix:** once the F-engine is back, record fresh replays from the live chains, retire the four arms and re-bless the
digests in one commit. Check: `broker_equiv` identical on the new replays before and after the retire.

**10-13, the goldens (`8a392bd66`, `d6042214b`, `8b276f8ab`):** three of the six committed `scripts/gnss/fixtures/*.digest`
had been red since c4512de93. Bisected on cf06: `broker_onsky_l5` moved at f29211e30 then 34acbcf90 (#161: the NH hint
learns nothing while the solve is unestablished); `broker_onsky_e5a_20260826` and `b2a_20260826` at f94da37de (the lobe
DLL changed the gather taps' shape, so the recorded per-instance replies no longer parse and the two comb cycles fall to
the polled discriminator). Every move has its commit; all seven are re-blessed at the current tree, `l5_holds` has its
first golden, and `broker_equiv.py check` is green on all seven. **What the bisect exposed:** the three 08-26 replays
diverge from their recordings on the gather GETs (~1760 `TRANSCRIPT DIVERGENCE` lines each), so no golden exercises the
C++-taps arm or `PROMPT-CN0` from recorded taps — the gate covers the polled fallback, not the arm that runs live. The
fresh captures this entry waits for must be recorded with the gather GET order the replay asks for (or the replay made
order-tolerant), or the comb-taps arm stays uncovered.
**KV decides:** retire the four arms and re-bless the digests at the current tree, or keep waiting for fresh replays.

### #216 [quick] — the fleet's node list: one list in the manifest, but three scripts and the DTV watcher still type their own, and nothing runs the test (2026-10-25, KV: "fix up hardcoded node lists, make sure we're able to scale up and down quickly")
**What [tree, live 12-17, reviews A and E]:** the fleet list (`nodes:` in config/gnss_fleet_chord.yaml, derived by
config/gnss_fleet.py; d586d7bede2, 10-25) is in main and in use: cx47 went off (ffc852e8f0c, 12-15) and back
(ddf2bd5d8c9, 12-16) with one line each, and gps_l2c/qzss_l2c dll-spacing is `fleet` since b79af0c62b6 (11-24); the
built parts are in CHORD_BUGLIST_CLOSED.md. Kept open on the check (E): `test_fleet_hosts.py` FAILS on 2c701c79200 with
three hand-typed host lists, fleet_bringup.sh:33, fleet_health.py:33 and gw_frame0_sync.py:39 (which already leaves out
cx42/cx47), all on the December bring-up and health path. Outside the repo: the cf06 gnss-dtv-watch unit's
`dtv_roll.py --nodes cx19,...,cx52` and chord_gnss_node.yaml:90 `bringup_order`. Nothing runs the test, so nothing
noticed, and cx47 went out and back this week.
**Fix:** the three scripts and the DTV watcher read config/gnss_fleet.py; a cycle guard or CI runs
`test_fleet_hosts.py`.
**Check:** `test_fleet_hosts.py` passes on main, and something runs it.
**12-17 fixed, to land [tree, gnss-broker kv/buglist-fixes-1217 `8603a0e65a2`]:** fleet_bringup.sh, fleet_health.py and
gw_frame0_sync.py read config/gnss_fleet.py; test_fleet_hosts.py passes (0 found). Left: cx40's fleet_health cron
line passes its own --nodes, and dtv's watcher unit its own list; nothing runs the test in a cycle guard yet.
**12-17 landed:** gnss-broker main 9a0a33b7c8f (`8603a0e65a2`); cx40's fleet_health cron line no longer passes
--nodes (coord). Left: dtv's watcher unit types its own --nodes, chord_gnss_node.yaml's bringup_order, and no
cycle guard runs test_fleet_hosts.py.

### #215 [KV] — a mask change still costs a regen and a node restart: a live REST element mask is the one direction left (2026-10-25, KV: "a weirdly large amount of processing")
**What [tree, 12-17, review A]:** (a) inputs out for hardware reasons are a mask (config/gnss_bad_inputs.json,
dd6432e9434), not an epoch, and (b) the positions and the shared ref are keyed by ref_key (pointing + cube_order +
wiring); both are live (CHORD_BUGLIST_CLOSED.md). The 12-17 RFIA1 change masked inputs 16/80 and opened a new epoch, and
ref_key did not move (2c701c79200). The kotekan -> gnss-broker split release is gone: epochs commit straight to
gnss-broker (1183a83bf56, 2c701c79200). Left: (c) a live mask set over REST, like the elem-proj switch, persisted by the
manifest at the next routine regen; it does not exist in a37cf16ae. A static mask still costs a regen and a node
restart.
**KV decides:** build (c), or close the entry.
**Check:** none until (c) is wanted.

### #218 [offline] — ⚠️ IMPORTANT: GuoWang: what scales to ~850 satellites above the horizon when 1268.52 MHz has no code? (2026-10-28, KV: "potentially disastrous if they're all broadcasting, we don't have the modes to blank that much sky")
**What [live, archive 12-12..12-14, review A]:** the emitter is GuoWang (identified 10-27..29, CHORD_BUGLIST_CLOSED.md).
1202.025 MHz is coded and laned: gw_1202 locked 136 of 163 coded transmitters on 12-12, seeded from the site feed, with
model lanes for risers (6eacd8ed236); the projected main-lobe residual went from 28-30 to 1.0 Jy (12-14 against
12-05/07). 1268.52 MHz has no repeating code (729a19635, 11-02), so no waveform subtraction there. It is laned by
transfer from 1202, by a 1268-only model group for 27 satellites silent at 1202 (relay live 12-12 19:53Z on
sources_gw_fleet_1268.json) and by first-sidelobe lanes on every node (355b57c1ca6, 12-14). The 1261.9-1275.6 MHz lump
read 3.2-4.05 Jy projected (4-5 % of control) on the 12-13 night, against 5.0-7.4 Jy before.
**Why it matters (10-28):** ~180 launched, ~13,000 filed (~7,000 near 1,145 km, ~6,000 at 500-600 km). Fully deployed:
~800-900 above the horizon, 300-400 above 15 deg, ~70 above 45 deg, and main-beam crossings every ~10-20 s. Their summed
sidelobe power is then ~+10 dB over system noise in 1258-1279 MHz and full rank, so no projection removes it (113
elements per channel). A known code allows waveform subtraction, which costs no spatial modes.
**Open:** the strategy at 1268, where there is no code to subtract. Not done from 10-28: tell the SNIFFLES authors (arXiv
2608.12999) if they lack 1202/1268.
**Code database (from #227 residual):** 27 satellites bright at 1268 have no 1202 code; DIGUI-180/182 were never heard.
The DIGUI-67 code 1696 is only on the local branch kv/gw1202 96317a9e2. **KV decides:** push kv/gw1202 96317a9e2.
**Check:** the projected 1261.9-1275.6 MHz level against control as satellites are added (12-13: 4-5 %).

### #190 [offline] — the projection's open half: a detector of unknown emitters, and model lanes for catalogued emitters no chain tracks (2026-10-13, KV: "swap over once we get back on sky")
**What [tree, live 12-17, review B]:** GnssN2Project projects lanes, not the N^2's own eigenvectors: lanes since kotekan
80c5f17ca (10-20), on the GPU since 8d6f7320a (11-27); eigen_channels only feeds null_db (CHORD_BUGLIST_CLOSED.md). Model
lanes for catalogued emitters are live: kotekan 1923589a3 (lane_model, 12-11) and 63c01cbc7 (per-source gate, 12-12);
broker 859742d1093, 6eacd8ed236, dffc30ad3a0; the cx40 relay runs
GNSS_LANE_MODEL=fixtures/proj_1211/model/sources_gw_fleet_1268.json (groups SVN49, guowang, guowang1268). The three
no-lane emitters of 12-11 are covered: R13 on glo_l3oc (77947466bfc), USA 203 (SVN 49) on a model lane, CentiSpace
object D (69585) on cs_1176. Tier 2 (BRDC-known, no lane) is covered by tracking: unhealthy satellites are tracked and
laned since 11-27. Design: memory chord-project-all-known-sats-design.
**Open:** (1) a detector of unknown emitters on the residual that feeds the list (the oddsat alarm plan); (2) model lanes
as the standing path for any catalogued emitter no chain tracks. A satellite leaks while its lock is down: #258. CX-1 at
369 MHz is outside the stage's 1140-1304.9 MHz (#231 residual).
**Check:** any judge needs a control other than cx19, which stops being one at cycle-20261217c.

### #191 [KV, sky] — close the joint receiver state out: the BeiDou and Galileo levels, gps_l2c's admission, retire the fallbacks (2026-10-14, KV: "work on getting this finished when the sky comes back")
**What [live 12-17, reviews A, B and E]:** TRK_STATE is fed by seven chains (jtrk.py, `joint-trk-feed`; 2186 JTRK gal,
2184 bds and 729 gps lines on 12-17), and six consume `clk,rate,slew` from it (be0ed1dbdd7, eaf2ebb10b3). The +12 m
per-signal steps were the 10-24 floating-point modulo in the range model (50fd24b46); steps 0a, 0c, 2 and step 3 on the
six chains are closed (CHORD_BUGLIST_CLOSED.md). Plan: docs/CHORD_JOINT_TRACKING.md section 6, with no per-constellation
bias state (KV 10-14).
- **Step 0b:** troposphere and Klobuchar are live since 10-19, but the ±2 m code re-survey gate never closed. The 12-05
  code solve put the height 14 m below the carrier solve; the 12-06 carrier solve tied to IGS DRAO differs from the
  config position by a few metres (memory chord-abspos-drao-tie-20261206). The config position is unchanged since
  dc89bdc1568 (10-19). **KV decides:** move the model position to the 12-06 carrier solve, or leave it.
- **Step 1 (kept open):** BeiDou reads +6.1..+7.3 m against gps_l5 on all three chains (12-17, meas - model), agreeing
  within 1.2 m: a constellation term (10-25: 4-5 m, old sign). Check it against the station run's sign, then root-cause
  it (no constant, KV 10-24). Galileo is kept open on the check (E): the 1-m gate passes on one window only. Chain
  medians minus gps_l5, E5a/E5b/E6: 12-17 +0.21/-0.04/+1.00 m, 12-14 -0.66/-0.94/+1.47 m, 12-15 -2.80/-2.54/-2.73 m.
  The Galileo level moves ~3 m from day to day, beyond the ~1 m satellite-set noise. Close it when the gate holds on
  several daily windows, or when the day-to-day Galileo-GPS level (a system-time term?) is explained. L2C closed with
  #219.
- **Step 1a:** the e5a_search monitor is still live (gal_e5a `detectors-monitor: true`; SEARCH-MONITOR 5-min median
  +0.048 chip at 12:42Z; garbage at 02:56Z). **KV decides:** keep it as the Galileo gauge, or retire it (aggregator
  regen).
- **Step 3:** done on gal_e5a/e5b/e6 and bds_b2a/b2b/b3i. gps_l2c reads within 1 m of gps_l5 on the same satellites
  (5 windows 12-14..12-17, p10/p90 about ±2 m; from #219): admit it to TRK_STATE. The level moved with DLL spacing in
  October: re-measure after any spacing or fleet change. **KV decides:** admit gps_l2c now (a config change plus a
  broker restart), or wait. Then decide which other chains step 3 covers: gps_l5's own clock (#94 S1; it runs
  `joint-consume: rate,slew`), glo_l3oc (#220), the L1/L2/SBAS/QZSS chains. Out-of-band trims 12-17 10:28-12:41Z:
  glo_l2oc -0.199, sbas_l5 -0.203, glo_l3oc +0.104, glo_l2p -0.082 chips.
- **Step 4:** SatBiasFilter is the live fallback for an unsettled b (1399 lines on 12-17, e.g. 11:19:19Z gal_e5a PRN 12
  "b not settled (sigma 0.100 >= 0.080) -> legacy (clock + SatBiasFilter)"), and gps_l5 still has cp-rate-model-primary
  1 (the pooled l-a rate). It needs a rule for rising satellites before the filter can go.
**Check:** step 1's gate on several daily windows; the standing readback trims per chain median within ±0.05 chips after
step 3 (met on the six chains, ±0.016).

### #171 [quick] — the ALERT files and heartbeats reach no one: publish them to CHORD's Prometheus / Grafana (2026-10-09; #233 merged 12-17, KV 11-20: "Ultimately we should be publishing all the viewer metrics to a prometheus endpoint so it can be scraped and viewed in our larger CHORD grafana setup")
**What [live 12-17, reviews A and B]:** three ALERT producers, and nothing reads any of them. (1)
`fixtures/obs/elem_ref/ALERT` has stood since 12-16: 1202 and l2of have no reference, and the configs still carry
elem_shared_ref_20261216_ghrecable.json while auto_ref.json is in use (a regen item). (2) cx40 `fleet_health.log` holds
170 ALERT lines (e.g. 12:35:27Z "choco: recv/recv1 missing", OK at 12:40:21Z); its recv1 ALERT is false (#252). (3)
`fixtures/obs/health/ALERT` (chain_health_cron, cf06) is clear now. The DTV tools stop with no ALERT at all (#257), and
the broker fails quietly when the gather link is refused (from #131: telem.py reconnects forever). The /alerts stopgap
(d57bea9fd7e) retired with gnss-viewer (444c5606085, 12-10/11), and gnss-sky returns 404 on /alerts and /metrics.
**Fix:** a small gnss-sky panel or exporter over fleet_health.json and the ALERT files (with their heartbeats), served
as /metrics in the Prometheus text format so the site's Grafana scrapes and alerts on them. Fix #252's false recv1
ALERT before forwarding.
**Check:** an ALERT from each producer reaches the site's Grafana.

### #158 residual [KV, cycle] — the row projection is off since 10-20: re-enable it, or delete elem_proj and REC_PROJ_COST (2026-12-17)
**Open:** the bright-satellite row projection has been off fleet-wide since 10-20 (361ef97a2ba: the assembler slot
saturated at 96 elements), so REC_PROJ_COST is never set and every obs row reads proj_b -1 (11-23..12-17). joint_sigma is
still the constant 0.3; the trk feed is gated by the transit veto instead. **KV decides:** re-enable the row projection
(it needs an O(n) direction tracker and spread assembler slots), or delete elem_proj and REC_PROJ_COST.
**Closed 12-17:** the export (telemetry v8), the dB judge (10-12) and phase 1c (superseded by lanes)
(CHORD_BUGLIST_CLOSED.md).

### #144 residual [quick] — the L5-band chains' transit sky has no LEO, and C58's pointing stops at a cx40 reboot
**What [live 12-16/17, review B]:** the GLONASS half is closed (#129). Open: `gw-transits: 1` is set on six chains
(gal_e5b, bds_b2b, glo_l3oc, gw_1202, bds_b3i, gal_e6); gps_l5, gal_e5a and bds_b2a carry neither it nor CentiSpace (X,
in band at 1176.45 MHz, within 0.4 deg on 12-11, vetoed only in cs_1176's own sky). C58 (NORAD 40748) is in the broker's
eph through TLE pointing records since 11-28 (13e3a909e34; common `extra-nav` chord_pointing.rnx; oddsat_pointing writes
"C58 R25" every 30 min), but gnss-oddsat-pointing is a transient unit on cx40 and stops at a reboot (#120). No C58 close
pass appears in the 12-16/17 logs. Evidence `fixtures/projtest/unk/`.
**Next:** add CentiSpace (X) and `gw-transits` to the L5-band chains' transit sky, or write down why not. Close the C58
half at its first `BORESIGHT TRANSIT C58` line once oddsat-pointing has a unit.

### #151 residual [KV] — the seeds and the sky still keep two ephemerides
The reload cadence is fixed (`b2223cc7a`, closed). EPH-REBASE (#101), off on every chain since 10-11 (#125), was
removed 2026-10-13 with its "no step is computed" half (the census, the shared-store flag and the popped step are at
`be7d46e8e`); what remains is the two-copies design note:
- **Two copies, two phases.** The seeds' copy (`dr_state["eph"]`) reloads on the broker's start phase and
  the sky's (the shared `receiver.brdc()` store) on its own, so a seed model step can land up to 15 min from
  the sky's.
- **Fix:** one ephemeris for the seeds and the sky. The geometry-only transit sky moved to #144.
- **12-17 [tree, review B]:** since 313f3774094 (12-12) the sky re-parses a newer cached file within 30 s, so after a
  new file it leads the seeds (900-s reload) by up to ~15 min. No symptom recorded. **KV decides:** unify the two
  copies, or close as won't-fix.

### #152 [quick] — the joint clock latches chips off the search clock and nothing notices or re-latches it (2026-09-28)
**Twice now a transit has left the shared joint clock confidently wrong, adopted fleet-wide.** 09-23
08:00–10:39Z, after E31 at 0.3°: joint − legacy +2.0 chips. 09-28 from 13:09Z, after C13 at 3.0°: −1.8 to −2.4
chips until C33's pass began at 13:38 (the pass then reshuffled it to −0.7 by 14:03). Both sit inside the
5-chip JOINT-CLK bound, which limits a per-cycle delta and nothing persistent, so every 10.23-Mcps consumer
adopted them. Presence looked normal, but gal_e5a and bds_b2a `code_resid_m` moved −94 / −92 m (3.1 chips)
against their pre-transit level while gal_e5b, gal_e6 and bds_b3i did not [live 09-28, obs 12:25–12:45 vs
13:13–13:30]. The 09-23 latch took ~3 h to decay; the 09-28 one showed no decay in the 30 min before C33
disturbed it.
**Mechanism (JOINT[shadow] summaries, 09-28).** JFEED ingests y = seed + trim − model from model-primary
trackers whether or not they are on the peak, so a runaway seed (#142) comes back as a measurement. Before
12:58 the per-satellite biases were GPS −0.2..−0.7, Galileo +0.1..+0.4 chips; after the runaway E8/E15 read
−27..−33, E3/E26/E13 −4..−8. The gauge (median b = 0) moved clk −2.2 and every search-anchored GPS b went
+2.0 to compensate: a self-consistent state at sigma 0.048 that nothing pulls back.
**Detector — built and replayed on 41 h of broker.log** (`fixtures/obs/joint_latch_detect.py`, offline,
exit 1 on a latch). d = median(joint − legacy) per minute over the 10.23-Mcps consumers (the JOINT-CLK
lines; gal_e6/gps_l2c excluded until #143). A minute counts only when gps_l5's own search solve is healthy
(≥ 3 integrity residuals with |r| < 1 chip, none BAD) and no BORESIGHT TRANSIT veto fired in the previous
5 min, because the legacy clock itself goes bad in passes (#142). LATCH = |d − 0.3| > 1 chip for 10 counted
minutes. Healthy d: p1 / p50 / p99 = −0.02 / +0.22 / +0.44 chips. It fires on exactly the two known latches
(09-23 08:00Z, d +2.02; 09-28 13:08Z, d −2.19) with no false alarm over 09-23 00:45–11:55Z and 09-27
08:00Z – 09-28 13:55Z, 21 transits among them [archive]. ⚠️ A ROLLING baseline fails: it absorbs a slowly
decaying latch and then fires on the recovery (09-23 11:13Z), so ref is a fixed band. ref is a gauge
convention (median b over the current membership): re-derive it when the membership changes, e.g. after #150.
**Independent product-side check,** no broker internals: the gal_e5a − gal_e5b difference of median
`code_resid_m` (same Galileo satellites) went −0.3 → −87 m, which as geometry-free code is ~600 TECU;
bds_b2a − bds_b3i moved −90 m. It can run from the obs files in the cf06 health cron.
**10-11: the latch pathway is gone.** e5a's model-primary feed into the joint state was removed (#125), so JFEED now
carries only gps_l5's search solve and no runaway Galileo seed can reach the joint clock. The detector stays as the
backstop; the kick below is PARKED unless d leaves ±1 chip again. Check: run `joint_latch_detect.py` over the next
week's log — zero alarms closes this.
**Kick (parked) — none exists today** (the broker serves no joint-clock lever; its `/set_carrier_trim` and
`/set_nh_prn_offset` levers were removed 2026-10-13). In order
of preference: (1) in-broker RE-ANCHOR on the alarm: move the joint's gauge until its clock agrees with the
healthy search clock + ref (clk by +δ and every b by −δ, so no prediction inside the joint moves — only
the clock level the consumers adopt),
re-birth the model-primary satellites whose b sits > 3 chips from the median, and log it as loudly as TIME
ANCHOR; (2) the fallback that already works: a strike counter → `os._exit` → systemd restart, the 9c56c1682
pattern (costs ~10 min of L5 settling and one arc break). **Prevention** is upstream of both: take JFEED only
from on-peak trackers (present, q above floor), freeze it inside the transit veto, and land #142 — the
detector stays as the backstop.
**Check:** replaying the 09-23 and 09-28 windows alarms within 10 min of onset and the re-anchor brings d back
inside ±1 chip of ref; zero alarms on a quiet day; e5a/b2a `code_resid_m` returns to its pre-transit level.

**10-13: the detector replayed over the whole log, 09-18 22:33Z → 10-13 12:56Z (20,849 scored minutes; healthy d
p1/p50/p99 −0.15/+0.21/+0.46 chips).** Three alarms: the two known (09-23 +2.02, 09-28 −2.19) and a THIRD, **10-06
10:27–12:15Z, d −1.96**: gps_l5's search was dead 07:10–10:23Z (0 integrity residuals, dead-reckon clock frozen at
133.74 chips, the joint at ~137, unscored), and when it re-acquired at ~150.0 the joint followed only to 148.2 and sat
2.0 chips low for 1 h 45 min, recovering by itself 12:11–12:18Z. Before #125, so the e5a-feed mechanism; zero alarms
10-07 → 10-12 17:07Z (the last gps_l5 solve before the F-engine went off). Two things to carry: (1) the healthy-d
reference moved with the membership, as warned — p50 +0.22 through 10-10, +0.13 on 10-11, −0.06 on 10-12 — so
`--ref 0.3` is now asymmetric; re-derive it on the first full day back; (2) the detector is blind exactly when the
joint is worst: the joint sat ~13 chips off for 3 h on 10-06 while gps_l5 had no solve, unscored by design (a second
metric that needs no legacy clock, e.g. the gal_e5a − gal_e5b `code_resid_m` difference, would see it).
**Check stays open:** a week of zero alarms after #125 (only ~1.7 scored days exist, 10-11 16:22 → 10-12 17:07Z). Run:
the `JOINT-CLK | gps_l5 dead-reckon clock | BORESIGHT TRANSIT` lines of each rotated log through
`fixtures/obs/joint_latch_detect.py`, per file and concatenated in order (its >1 h backward-jump rule assigns days;
verify the rollover count against the rotation dates). Helpers and the per-day table: `~/gnss/builds/readynow/work152/`.
**10-17:** `joint_latch_detect.py` over the 12:47–13:17Z log: 21 scored minutes, no latch (healthy d p50 −0.01, p99 +0.89 chips, the establishment transient inside). Continue the week.
**12-17 [live, review B]: the detector is blind.** Since 10-28 the six step-3 chains print `JOINT-CLK[trk]: legacy`
(7133 lines on 12-17); joint_latch_detect.py:31 matches only `JOINT-CLK: legacy`, and its CONS (:30) are those chains,
so it has read none of their lines since. B's stand-in (TRK_STATE clock minus gps_l5's search clock, per minute where
the search was healthy) found 0 latch minutes in 1507: 12-16 03:27-22:05Z p1/p50/p99 -0.296/-0.085/+0.041 chip, 12-17
01:31-12:38Z -0.291/-0.091/+0.013. #260 (12-17 02:52Z) is a known non-latch. **Next:** retarget the detector at the
`JOINT-CLK[trk]` lines against the search clock, run a week (two days done, 0 alarms), close.
**12-17 [tree, archive]:** fixtures/obs/joint_latch_detect.py matches `JOINT-CLK[trk]` again, and its integrity
pattern takes the `a-0` ages (it scored 27 of ~295 minutes without that); backup `.bak_20261217_trkregex`.
02:18-15:18Z 12-17: 0 latches over 378 scored minutes, healthy d p50 -0.09/-0.10 chips. **Next:** rerun over the
week's logs on ~12-24 and close; nothing runs it on a schedule.

### #155 [offline] — dTEC arcs die in transits of 1176-MHz emitters: the fleet ADR holds the arc while the victim band's residual is dark (2026-09-29)
**What:** the tracking lock holds through transits since #142, but dTEC product arcs did not: on 09-29 only 39% of
E5a × E6 arcs survived a transit (26/67), against 96-99% in quiet windows, and 58% came out SLIPPED (arc key held, level
displaced). Mechanism, one case (E16 through C39, 09-29 04:24-04:47Z): E5a's C/N0 sat at 6-19 dB-Hz for ~5 min while E6
stayed near 40, the fold kept integrating the commanded Doppler with all 12 instances vouching, and the level moved
-362 E5a cycles. Arcs survive transits of satellites with nothing at 1176 MHz and mostly die in those of 1176 emitters
(GPS IIF, Galileo, BDS-3). With projection and candidate 2 (an honest FleetAdr, live 10-12) 91-92% survived on quiet
nights (CHORD_BUGLIST_CLOSED.md).
**12-17 [archive, review B]:** the census tool takes the boresight per epoch (911a431a9dc, 11-21). Its 12-16 run
(00:30-20:50Z, 8 transits) cannot judge transits: every chain lost lock in the same seconds at 10:04:17-34Z and
11:25:56-26:03Z (clock lurches? #255), which dominates both arms. Where arcs held, the Galileo closure jump median was
0.49/0.68 TECU on transits against 0.66/0.68 on controls: at baseline. In the R13 window (2.4 deg, 15:25-15:40Z) GPS L5 x
L2C SLIPPED 4 of 5. Candidate 1 (the row projection) is off since 10-20 (#158) and is dropped.
**Open:** survival with the fleet-wide break seconds excluded. Candidate 3 is untested: bridge the dark band's residual
rate from a locked sibling band of the same satellite (on 10-11 E6 stayed >= 31 dB-Hz while E5a/E5b were dark).
**Next:** bring gnss_transit_arcs.py up to the product (E5a x E1C since bd7d4b40fd5, 15 dB-Hz, half-cycle repair), then
rerun on a lurch-free night. TEC is parked (KV).
**Check:** `python/scripts/gnss/gnss_transit_arcs.py`, run on cf06 from `fixtures/tec_wander` (~2 min; the exact
command is in the page footer). Page https://claude.ai/artifact/15dmeuuxeESKk2WNsANhmU (built by
`fixtures/tec_wander/page/make_page.py`).
**Traps:**
  - Order grid hops by (F-engine epoch, hop), never by a row's `t`. `fadr_g_hist` times inherit
    the poll time and swap neighbours; the first pass faked 63% NO ARC that way.
  - A row's `carr_resid_m` is dominated by the ~100-ms record-count stamp (±40 m). Judge a
    band's ADR only at exact grid hops.

### #119 [quick] — `--fit-flush-on-reject`: the flushes moved to the transit cone's edges, and the revert trigger is still to be rewritten (2026-09-10; root cause 11-21)
**What [live 12-17, review B]:** the root cause was in-band boresight transits leaking into the other PRNs' searches,
and the in-cone fix (3c56ba37036) is live (CHORD_BUGLIST_CLOSED.md): 0 in-cone flushes on 12-17, and G13 cost 36 flushes
against ~410 per pass before. But 91 of the 186 flushes on 12-17 (all gps_l5, ~17/h) fell just outside the 5-deg cone
(dr_clock_transit_freeze_deg): G13 01:59:08-02:02:46Z (31, before its cone entry at 02:02:58Z) and 02:22-02:23Z (5,
after exit); C35 08:03-08:06Z (7); G32 09:33-09:44Z (32, exit 09:30:31Z); E26 10:57:50-10:58:34Z (4) and 11:19-11:25Z
(12). Separately, 87 flushes at 02:52-03:04Z on PRNs 4/6/9/13/25/26 with no transit within 5 min; their dumps' det dop
values are round search-grid values (-500, -2625, +2562 ...), not one leaker's Doppler (#260). The guard itself stays:
the rejected rates are physically impossible.
**Fix:** give the detection gate its own radius, wider than the 5-deg cone; rewrite the revert trigger to count
out-of-cone flushes only; read the 02:52Z cluster's dumps.
**Check:** the flushes per transit just outside the cone (12-17: G13 36, G32 32) on the next full-sky day.

### #120 [quick, external] — the stack's boot path on cx40: untested across a reboot, and two units would not come back (2026-10-11; moved to cx40 12-15)
**What [live 12-17, reviews B and E]:** the stack runs on cx40 since 12-15 17:34Z as user units (`ConditionHost=|cx40`,
`Linger=yes`; gnss-stack.target and gnss-cubevm.target enabled, WantedBy default.target). cx40 has not rebooted since
the move (up since 12-11 21:04Z), and the target-stop propagation is untested there (the 12-15 cut-over stopped units by
name; on the VM, 10-11, the target's stop did not reach the broker or the gather). gnss-cubevm-arch, gnss-fengine and
gnss-lanerelay are `disabled` but pulled by their enabled targets (list-dependencies). gnss-mirror-relay (gps_l2pw's
pw-relay) is `static` and gnss-oddsat-pointing (C58/R25 pointing, #144 residual) is `transient`: neither is in a
target, and neither would come back. cf06's crontab runs chain_health_cron.sh and tle_refresh.py from
~/gnss/kotekan/scripts (pre-split copies), not gnss-broker main. gnss-viewer.service is still in gnss-broker's systemd
dir; gnss-sky's unit is in no repo. The obs writers show NRestarts 3 each from the 12-17 bring-up (not looping now).
**Fix:** an [Install] for gnss-mirror-relay and a unit file for gnss-oddsat-pointing; then a reboot.
**KV decides:** a cx40 reboot test at a quiet hour, with Jim.
**Check:** after the reboot: `loginctl show-user kvand -p Linger` = yes; every `gnss-*` unit active with NRestarts 0
(the obs writers wait for their anchor and must not loop); no CHAIN DIED in broker.log at T+60 s.
**12-17 [tree, gnss-broker kv/buglist-fixes-1217 `0d41e9bec73`]:** scripts/gnss/site/systemd/gnss-oddsat-pointing.service, the
transient's command, WantedBy=gnss-stack.target; not installed (swapping the transient restarts the pointing
writer). gnss-mirror-relay's [Install] waits on KV's MIRR decision.
**12-17 installed (KV):** gnss-oddsat-pointing.service from gnss-broker main replaced the transient unit on cx40 at
21:51Z, enabled under gnss-stack.target; it wrote chord_pointing.rnx (C58, R25) at 21:51:24Z. Left: the mirror relay's
[Install] (KV's MIRR decision), cf06's crontab on pre-split script copies, gnss-sky's unit in no repo, and the reboot
test with Jim.

## Open — the fix is in the NODE BINARY (queue for the next cycle)

### #273 [cycle, measure first] — a choked network path cost N2 data: 12-18 00:30-05:30Z the GPU-1 GNSS instance of cx43, cx44 and cx51 ran ~4.5 s behind, and over the same span the N2 of exactly that GPU's comb phase lost 10-30% of its frames (2026-12-19, thinking; KV: "There was network work ... could that be data choking on the 1G line? (We've since moved off it.)" ... "Yes, go ahead.")
**Seen:** broker FADR LATE from ~00:30Z 12-18: cx44.1, then cx43.1, then cx51.1 (by 00:40Z) fold every window
without a sender, a steady ~106 windows (~4.5 s) behind with no telemetry gaps, until the 05:30Z fleet restart (the
12:30 am ET network window). The N2 `lost` field on the same nodes' GPU-1 comb phase (cx43 ph14, cx44 ph13, cx51 ph15)
is 10-30% for the same span, 0 elsewhere, and pbar_real drops those channels (the stripes in the 12-18 waterfall).
**Reading:** the onset matches the end of Andre's cx42/cx47 network work (12-18 00:43Z) and the end matches the network
window, so the three instances' traffic most likely moved onto a constrained (1G) path. GnssTelemSend does not block
the GPU chain (drop_frames: true, drop_threshold 0.6 of 2592 frames), and ~4.3 s of queue at that threshold matches the
lag, so the sender sat at its drop threshold. The N2 loss then most likely came from the same path, with our telemetry
(up to ~36.6 kB x ~360 frames/s, ~100 Mbps per instance, an estimate; pacing cap 202 Mbps) a large share of its load.
Not measured: which link those instances used, and its counters (KV/Andre).
**Fix (to scope):** (1) our telemetry must never compete with N2 on a narrow path: pace it to what it needs, not 202
Mbps, and decimate before dropping; (2) the broker alarms when an instance sits at a constant lag or folds every
window without it (FADR LATE at 100% for minutes is not a transient); (3) a ~4 s queue is too deep for a live
feed: drop_threshold or num_frames so the lag at the threshold is well under a second.
**Check:** with a link capped at 1G in a bench test, N2 of the node's own comb phase loses nothing while telemetry
decimates, and the broker alarm fires.

### #272 [cycle] — with gpu: true, GnssN2Project labels its measured lane vectors (lane_meas_buf, the lanemeas files) one frame late, ~42 ms, and extrapolates their directions to that time (2026-12-19, dtv found it, thinking confirmed; KV: "go ahead ... let's get this fixed and in")
**What [tree]:** in process_frame one `t_int` serves two uses. With gpu it is t_frame + 1.5 frames, right for
build_lanes, whose basis the GPU applies from the next frame; the same value went to inchannel_lanes ->
record_measured, which labels the measured V and moves each candidate's los to that time, while the data centre is
t_frame + 0.5 frames. The CPU path (t_frame + (t + 0.5) dt_int) was right.
**Not the GW ~0.1 s lane offset:** too small and the wrong sign; dtv shows that one is a direction error, not a time
label (12-19). Until the fix ships, analyses of gpu-path lanemeas records shift them back one frame.
**Fix:** kotekan kv/gnss-lanemeas-time (on 5ee982ce9): the measurement time goes to inchannel_lanes, the next-frame time
only to build_lanes. Ships with the next node binary.
**Check:** lanemeas record times = frame centre (t_frame + 0.5 frame) on a gpu node.

### #271 [cycle, offline] — GLONASS L1OF tracks 18 slots of DRAO's 24: the slots on k = -4/-3 (R02 R06 R18 R22) straddle the F-engine's 1600 MHz Nyquist edge and those on k = -7 (R10 R14) share channels with k = 0's folded image, so the glo_l1of chain leaves all six out (2026-12-18, thinking; KV: "put the ... glonass straddle bands on the todo list")
**What [archive + reasoning]:** L2OF x L1OF TEC on 12-17 is the best GLONASS pair against DRAO (shape 0.35 TECU, noise
0.022) but holds 66% of DRAO's sat-epochs (55 vs 89 sat-h). The exclusions date from the 12-10 tracker build (memory
chord-glonass-l1-tracker-20261210): each channel is flagged wholly direct or wholly second-zone (conj_flip/conj_mask).
**Why it should work (reasoning, unmeasured):** the part of a straddling signal above 1600 MHz folds back conjugated
and mirrored, ~0.5 MHz from the replica's carrier and moving against its Doppler, so a 1 ms correlation rejects it: k = -4
tracks as a direct chain and k = -3 as a second-zone chain, each losing the folded sideband (~1 dB) plus a little
self-noise; a widely linear replica (x and x*) would recover that too. k = -7 and k = 0's image share the C/A code but sit
62.5 kHz apart, which the correlator separates; it needs its own chain over the shared channels, not new physics.
**Next:** test offline on a voltage capture holding freq_ids 8162-8191 if one exists; then chains for k = -4, -3, -7
(fleet build, regen, node cycle).
**Check:** L2OF x L1OF on all 24 slots DRAO sees, the new slots' shape vs DRAO within 0.1 TECU of the others'.

### #268 [KV, cycle] — the generator gives time-multiplexed chains half their band: L2C and L6 lanes miss the outer
half of the main lobe, and J09's L6 leaks there at coherence 0.98 (2026-12-17, #245's check)
**What [tree; archive, cf06 n2_1217n43/n2_1216n43]:** `chord_band_plan.chain_covering_channels` takes the descriptor's
per-code `chip_rate_hz` (L2C CM/CL 511.5 kcps, QZSS L6D/E 2.5575 Mcps), but these codes are time-multiplexed on a stream
at twice the rate. The node's own band plan doubles it (gnssBandPlan.cpp:19), and the interface golden says
half_bandwidth_hz 1.023 MHz (L2C) and 5.115 MHz (L6D); the generator does not. So qzss_l6d/e cover 1276.19-1281.31 MHz
instead of 1273.6-1283.9, and gps_l2c/qzss_l2c ±0.51 instead of ±1.02 MHz. #245's check, 12-17 night (cx43, pol 0, per
input): the covered L6 channels hold J09 at the second mode's level (top 0.0002-0.0019, median 0.0003; J09 coherence
0.02-0.52), but the projected channels outside the cover (1274.61, 1275.20, 1281.45, 1283.98, 1284.57 MHz) keep J09 at
0.0009-0.0096, coherence 0.98-0.99, with the projector only 0.29-0.56 deep toward it; 12-16 repeats it. Every leaking
channel lies outside the cover and every clean one inside it.
**Fix:** take the half bandwidth from the golden (or double the rate for `time_multiplexed`) in chain_covering_channels,
with a test that the generator's cover equals gnssBandPlan's for every descriptor. More channels per L2C and L6 chain
(load, lane budget); it ships with a regen and a node cycle. Bears on #247 (G31's L2 remnant: L2C's outer main lobe).
**KV decides:** fix at the next cycle.
**Check:** after the cycle, the outer L6 channels' top eigenvalue at the second mode's level, and J09's coherence there
below ~0.5 (rerun `~/gnss/builds/qzss_l6_check_1217/l6_track_dec.py`; the 12-16/17 runs are beside it).

### #263 [offline] — SVN 49 is not lit through the mirror: the mirror lane follows the brightest satellite, and the model lane cannot be re-learned while it is projected (2026-12-16, thinking)
**What [archive + cx51 canary 12-16; memory chord-svn49-mirror-pickup-20261216]:** the mirror path works end to end on
G31 (overlap^2 0.94-0.99 with its native L2 lanes; 12.1 sigma at 14:26Z) after two fixes: the node packed
conj(template) (kotekan kv/mirror-svn49 3d4b60aa3, live switch set_template_conj), and CHORD's raw channel sample sits
one hop before the broker's tau (POSTed, tau 9721). SVN 49 is not lit: the pinned slot collapses onto G03 (with
deflation, 079109901, onto the next undeflated satellite). Its relay model lane (svn49_g_1211_gh1216.npz) cannot be
re-learned: the learn reads projected N2, where the relay already removes it (|m^H t|^2 ~0 on 12-16).
**KV decides:** the next steps: coherent averaging of mirror rows for pinned slots; the +1 hop in GnssMirrorRecv/Grid so
a cold start is right without a POST; a re-learn pass with the SVN 49 model off on some nodes. kv/mirror-svn49 and
--mirror-prn-alias exist only locally.
**Check:** the pinned slot's mirror lane points at SVN 49 above the alias level on a pass.

### #254 [offline] — a bring-up still needs a re-pin restart of all eight nodes, and four bands' shared models never agree (2026-12-17, coord)
**What [tree + live 12-17]:** fleet_health's pin check (R < 0.95 on a band with >= 4 warm instances = "a model pinned on
noise"; its docstring: "only a node restart re-pins it") drives fleet_bringup's step 7, which restarts every node.
12-17: the first judge (01:37:22Z) flagged bds_b1i, bds_b3i, glo_l2oc, glo_l2of, gw_1202, sbas_l1; the re-pin at
01:40:22Z healed the first five. The second flagged gal_e5a, glo_l1of, gps_l1ca (R ~0.92), which healed unaided by
02:30Z through elem_ref_cron re-posts (thinking: a whole-instance constant following the GPU, not G03). Habitually low
on every judge since 12-12: sbas_l1 (0.79-0.96), gw_1202, glo_l2of (GPU-1 halves of cx43/44/51), qzss_l6d pol X
(0.52-0.88 on all 16, ill-determined). Closed #154 built the fleet reference so that a noise pin heals without a restart.
**Open:** why a pin still needs a restart (a REST re-pin, or the reference re-post reaching the pin); a judge that tells
a model pinned apart from one still converging; the four habitual bands.
**Check:** a bring-up with no re-pin restart reaches R >= 0.95 on every non-habitual band within 30 min.

### #249 [offline] — a GNSS satellite's lane is applied with geometry 0.2-0.55 s old: the steering table is rebuilt only per 3.5 mm of path error, and MEO lanes are not turned to the frame's time (2026-12-01, KV: "Let's file the MEO geometric corrections as a bug in the buglist -- they're far subdominant right now")
**What [live, cx43 GPU 0, 12-01 14:15Z; `~/gnss/fixtures/l5_floor_1201/README.md`, `lane_sf.py`, `gate_lag.py`]:** the
lane path has no transport delay to speak of: the 10.5 ms records and the N2 frames both run about 0.55 s behind the wall
clock and reach `GnssN2Project` in step. The lateness is in the geometry the lane carries:
- `ElemSteer::refresh` (`gnssElemSteer.hpp`) rebuilds a slot's table when the path error across the array reaches
  `REBUILD_PATH_M` 3.5 mm or after `REBUILD_S` 0.5 s. For a GNSS satellite (1.0-1.6e-4 rad/s, array extent 73.6 m) that
  is every 0.30-0.48 s: measured steps 0.342 s (G01) and 0.388 s (C41) = 3.5 mm / (rate x 73.6 m). The published lane is
  conj(D(last rebuild)) x the averaged steered row, and `get_lanes`' `t_utc` is that rebuild time.
- The rows inside the 0.5 s average were steered with a table up to one interval old, so the average sits another half
  interval behind.
- `build_lanes` turns a lane to the frame's time only above `LANE_RESTEER_RATE` 1e-3 rad/s (`GnssN2Project.hpp`): LEO
  only.
Together the lane's geometry is 0.5-1.5 rebuild intervals behind the frame it is applied to (mean about 0.36 s).
**Size:** a strong lane turns 0.3-0.43% per s^2 from geometry alone, so this leaves about 0.05% of a satellite's power
(-33 dB). The L5 core's proportional leak measures 0 +- 0.1-0.17% and its floor is additive (the same write-up), so
this is far below what limits the projection today.
**Fix (node, two small changes):** (1) rebuild the table of a slot that publishes lanes at every record (about 900
phasors per satellite per rebuild), or lower `REBUILD_PATH_M` by 10x; (2) set `LANE_RESTEER_RATE` to 0 so every lane
with a track is turned to the frame's time (`lane_turn`: about 226k phasors per frame per GPU, 6-9 ms of one thread
over two workers; the stage uses 17.5-19 ms of the 42 ms frame on all seven nodes, 12-01).
**When [tree, 12-17, review C1]:** unchanged in a37cf16ae (REBUILD_S 0.5, REBUILD_PATH_M 3.5e-3, LANE_RESTEER_RATE
1e-3). The additive floor and the unattributed 0.31 Jy went with the noise model (98efa6786, live 12-01 17:47Z), so the
gate is now whether the lanes' own leak limits, which is #243. A third age term, unmeasured: plan lanes (adaed72b5,
12-08) are evaluated a sixth of the channels per frame, and slow movers are not turned. Check with `lane_sf.py` on a
`get_lanes` poll: the raw change of a strong lane at 1 s lag should fall from 0.24-0.66% to the re-steered 0.13-0.43%.

### #246 residual [KV] — the fleet-wide instrumental phase turns on only with the start's steps and pol_step (2026-12-17)
**Open:** the table turns on only with the start's sample steps and pol_step, and it has been off since the 12-17 01:14Z
F-engine start (inst_phase_knots 0 on cx43, 13:00Z): #251. 1.35 ns rms per input is left unexplained (review C1).
**Closed 12-17:** the mechanism, one process-wide phase per element and channel (68b387067, 8fa418881, 670a4fa16,
603125712) (CHORD_BUGLIST_CLOSED.md).

### #234 residual [offline] — a chain with more live PRNs than telem rows drops rows (2026-12-17)
**Open:** a chain whose live PRNs exceed its telem rows drops rows: gps_l5 (32 PRNs, 14 rows) did for ~20 min at the
12-17 01:17Z boot (every node's gnss0/gnss1 gps_l5_telem_pack "more live PRNs than the 14 wire rows ... DROPPING PRN 29
onwards" through window 1401+; none after the 01:40Z restart; cause not read). Fix: the generator refuses it (gps_l5
32/14, glo_l2of/l2p 25/14, gps_l1ca and gal 32/20), or the boot despreads no more PRNs than rows.
**Closed 12-17:** gw_1202, telem-rows 24 (26d4927c0fc) (CHORD_BUGLIST_CLOSED.md).
**12-17 [tree, guowang]:** not a quick generator refusal: gps_l5 has 32 PRNs and 14 rows by design (about 10-14
are up), and the pack drops only PRNs that were despread. Read why 32 were despread at the 01:17Z boot (no broker
PRN map yet?) before choosing a fix.

### #228 [KV] — gw_1202 lanes are held for up to elem_dir_hold_s = 1500 s, a GNSS-sized hold on LEO satellites: held GuoWang lanes fill the lane budget (2026-11-06, KV: "hold off on the lane hold fix, please file as a todo")
**What:** a slot whose row falls below elem_dir_coh_min keeps publishing its last coherent direction, steered with
the current geometry, for elem_dir_hold_s (GnssGpuRecordAssemble). The value is 1500 s on every assembler. That
suits a MEO satellite whose bright pass takes the tracker's lock; a GuoWang satellite crosses the beam in seconds
and sets minutes later.
**Evidence:** cx27/gnss0 lane dump, 10:14:13Z 11-06, 1200.000 MHz: k 39 of k_lanes_max 40, with gw_1202 lanes held
5-1058 s among them; null depth there 5.7 dB. Each lane costs 1/n of the sky. One channel only; no measurement yet
that the held lanes cost depth on a satellite in the beam.
**Proposal:** a per-chain hold (seconds for gw_1202), or drop a held lane once its satellite is far from boresight.
Buys lane budget, not depth: tracked GuoWang lanes are rebuilt every frame (11-06 dumps: coh 0.68-0.76, held 0 s).
**Status:** parked by KV 11-06; ~/gnss/builds/cube-vm-move/lanedump_read.py reads the dumps.
**12-17 [live, review C1]:** elem_dir_hold_s is still 1500 on every assembler. Built since: the hold-agree gate
(790a63ab1, elem-dir-hold-agree-cos2 0.3, live 12-11), the plan takes live sources before held ones (74ed57a83), and
k_lanes_max is 72 (was 40). Since 01:40Z held lanes are 20-26 % of gw_1202's lane publishes (cx43/cx44, 4 GPUs),
hold_expired 0 (a pass ends before 1500 s), hold_refused 10-16 M. Whether held GW lanes cost depth is still unmeasured.
**KV decides:** a per-chain hold for gw_1202 in seconds, or close as covered by the agree gate.

### #225 residual [cycle] — re-read cx19's projection load once it projects (2026-12-17)
**Open:** re-read cx19's frame_ms and projection cores after cycle-20261217c (9cce147e338 drops its
`n2-project: "off"`, so it takes the common GPU path).
**Closed 12-17:** OpenMP workers (14face496, c01ad0c76) and the GPU projection (8d6f7320a): frame_ms 21.5-23.5 of
41.9 ms on 7 nodes (CHORD_BUGLIST_CLOSED.md).

### #217 [KV, cycle] — the assemblers' transit freeze holds every PRN's inter-pol weights for 400-600 s per transit and leaves no trace (2026-10-26; raised 12-17)
**What [live 12-17, review C1; carried, dtv]:** `GnssGpuRecordAssemble::shared_frozen()` and `gnss::formation_frozen()`
hold the element model through a boresight transit on the broker's `_bore` post. REST /get_elem_cal exports
shared_frozen, form_frozen and bore_sep_deg (422ea1bf8, 11ab0ee25), but only at poll time: there is no gauge (cx43
/metrics has no "frozen" series), no log line, and the elem archive does not record them. dtv 16: the freeze holds every
PRN's inter-pol weights on the band for 400-600 s per MEO transit (5-7 a day), which leaves CHORD's exported phase wrong
by tens of degrees; dtv masks those windows offline from geometry (tau/geo_freeze_mask.py). dtv 20: get_elem_cal's
`held` means shadow_held, the normal in-track state, not frozen, and it is not documented.
**Fix:** a `kotekan_gnss_record_assemble_shared_frozen` gauge (0/1) plus the `_bore` separation, one INFO line on entry
and exit, and document `held`. The node fix (exempt the transiting PRN, keep inter-pol learning) is with KV, on no
branch.
**KV decides:** build the node fix, or not.
**Check:** the gauge reads 1 through the next boresight transit, and the INFO lines bracket it.

### #187 [cycle] — clean-up that waits on the new binaries and the restarted broker (2026-10-13; moved here 12-17: node work)
**What [tree]:** (a) the generator still emits keys the C++ now reads only to refuse other values (cudaGnssInject
`conjugate`, `phi_fp16`, `despread_max_chips`, `despread_chips_centered`, `trim_endpoint`; cudaCorrelatorDual
`gnss_freq_map`, `gnss_synth_compact`, `rfi_all_pass`), so a regenerated config still starts on d30be5f66; (b) the
REST replies carry `addressable` (GnssGpuRecordAssemble) and `pow_fft_len` (GnssCoherentCombiner) for the old broker.
**12-17 [tree, review A]:** unchanged at 2c701c79200 / a37cf16ae: the generator still emits all eight keys; the REST
replies still carry `addressable` (gnssRecordChain.cpp:1828, whose comment says the broker needs it) and `pow_fft_len`
(gnssCombinerChain.cpp:1330); the broker reads neither.
**Fix:** stop emitting the keys and the two REST fields, then drop the reads, at the next node binary; fix the stale
comment at gnssRecordChain.cpp:1828 in the same change. Check after each step: `gen_fleet --check` and
`--check-config` on all nine configs.

The entries below came from the 10-12 comment review and are unconfirmed or dormant.

### #156 [cycle] — `get_chord_metadata()` reads an object's `parent_pool` while `deepCopy` can be assigning it (object-content race; found 2026-09-30)
- **What:** `chordMetadata::deepCopy` does `*this = *chord_other` under both objects' locks, and that assigns the weak_ptr
  `parent_pool` (chordMetadata.cpp:157-174 at a37cf16ae). `get_chord_metadata()` and `metadata_is_chord` read
  `mc->parent_pool.lock()` with no lock (chordMetadata.cpp:661, 669, 678, 691).
  So a thread that holds no frame and inspects a slot `copy_metadata` is filling races the `deepCopy` into it.
- **Found by** the adversarial TSan review of #1714: a lock-free observer, get_chord_metadata() on a copy_metadata target.
  The slot atomics don't cover it, because it's a race on the object's contents, not the slot.
- **Impact:** believed rare. It needs copy_metadata plus a reader outside the frame protocol. No crash is attributed to it,
  but a weak_ptr read racing its assignment is UB.
- **Fix candidates:**
  - Read `parent_pool` under the object's lock (one accessor).
  - Not "stop `deepCopy` copying it": the comment at chordMetadata.cpp:168-173 (809fc3fbd, #1619) calls inheriting the
    pool load-bearing, since detached copies from cudaCopy*Ringbuffer need it (review C1).
  - Upstream.
- **Check:** the #1714 frame-cycle test with B observed through get_chord_metadata() (the template in the TSan review
  avoided exactly this), run under TSan (cf06:/var/tmp/kvand-tsan-review, `setarch -R`).

### #145 residual [offline] — ElemCal keeps only the last element with rho² > 0.99
The reference-weight defect is fixed (`978561481`, closed). Left from the same review [tree, a37cf16ae, review C1]: of
the elements with rho² > 0.99 the last is kept at the median weight of the solved elements and the others get 0
(gnssElemCal.hpp:244-288); the weights are all zero only when every gated element exceeds 0.99. Unmeasured. The likely
case is a bright GuoWang main-beam pass (~73 dB-Hz, ~32 dB per element per 10.5 ms record, so rho² ~0.999: an estimate).
**Check:** a replay of a bright GW pass through ElemCal from the element archive, or a count of elements held back per
PRN.

---

## Open — bench or offline, no deployment at all

### #265 [parked] — the TEC receiver constant stepped from -15 to about -21 TECU between 12-05 and 12-12 (2026-12-14, thinking; TEC parked by KV)
**What [archive; memory chord-tec-night-20261214]:** K was -15.0 ± 1 TECU on 12-03..05 and -22.3/-21.2/-20.8 on
12-12..14 (rx E1-E5a +2.6 ns). Galileo 1-s noise is also up ~20% since 12-10 (0.015 -> 0.019). Nights 12-06..12-11 are
not run yet.
**Next:** `fixtures/tec_1205/absn/run_night.sh` on 12-06..12-11 (DRAO days on cf06; fetch 340/341/345) to date the step,
then match it against that week's cycles and site work.
**12-18, the Galileo noise (thinking, KV asked):** a three-cornered hat over E5a/E1C/E6 (`fixtures/tec_1214/gal_hat.py`,
robust sigma) puts it on E6: own carrier noise 0.35-0.46 mm on 12-05..12-10, 0.53-0.70 mm on 12-11..12-15, 0.50 on 12-17
(E5a and E1C ~20% up, then back). C/N0 unchanged and every satellite raised together: an instrument floor, ~5x thermal.
Onset 12-10 ~20Z..12-11 04Z, recovered 12-16 04-06Z (F-engine restart + fresh setup). Mechanism not found; no longer present.
**Check:** the step dated to one change.

### #259 [offline] — the E6 projected residual is up 33% on every node since the 12-17 F-engine start, and cx19's control 4x since the 12-16 start, neither explained (2026-12-17, thinking)
**What [archive, matched sidereal pairs; cf06 /var/tmp/kvand-deproj/figs_1217n; memory chord-l5-wide-blips-20261216]:**
projected, 12-16 -> 12-17: E6 1276-1295 MHz 0.77 -> 1.02 Jy, all 7 nodes alike; L5, skirt, GW 1199-1206, E5b, L2, B3I
within ±13%. cx19's control has read ~4x higher across the whole band since 12-16 (reference floor 1.25x), the same on
12-17. Same start [carried, coord handoff]: a gps_l5 RF CLIPPING warning at 03:29Z 12-16. Earlier (12-14, thinking
pickup): a ~2 Jy bump at 1284 MHz on both node groups, not GuoWang, unexplained.
**Candidates:** for E6, the relay's missing instrumental phase since 01:14Z 12-17 (#251); for cx19, new F-engine gains
or the cal_1216 scale. The control comparison ends with cycle-20261217c; a gain change would still touch every node.
**Check:** E6 back near 0.77 Jy once #251's table is live; the 12-16 start's F-engine gain table against 12-15's.

### #258 [sky] — the projector leaks a bright satellite's own response while its tracker has lost prompt lock: the sidereal "L5 blips" (2026-12-17, KV: "could these be dropped locks?")
**What [archive + live 12-17; memory chord-l5-wide-blips-20261216; fixtures/l5blip_mf/]:** the predicted blip at
02:26:55Z (cx43, 6 projected L5 channels) imaged as GPS 25: 0.605 at its direction against 0.534 for the best alias in
a ±6 deg grid, and a median of 0.007 for the other 31 satellites. GPS 25 lost prompt lock at 02:26:44/54Z (C/N0 22.8).
It fades and loses lock at az 257.5, el 67.3 (31 deg off the pointing) on 11 of 12 nights. The sidereal chains of wide
L5 blips (41 pairs vs 9.9 by chance over two weeks) are such lapses at recurring sky spots; a bright satellite's lock
loss within ±21 s precedes 29.5% of quiet-sky blips (control 16.6%).
**Open:** (1) what the stage does with a satellite whose lock drops (its lane leaves or goes stale for part of a 21-s
bin): hold its last lane through short losses (node, after the mechanism is shown on a lane dump); (2) why GPS 25 loses
lock at that spot every sidereal day (the pol-null hypothesis).
**KV decides:** the per-PRN pol_w poll at GPS 25's next pass.
**Check:** the next predicted chain member images nothing above the alias level. (Review B suggested #190; it is a
separate mechanism with its own test.)

### #247 [sky] — G31 near the horizon keeps 12-31% of its L2 power in the projected channels (2026-11-26, KV: "I'm a little worried about that G31 remnant, we should be tracking it still ... Let's add a buglist entry and dig into it after the delay rework.")
**What [archive, 11-26 05-07Z, `fixtures/deproj_1125/sat_fit.py` + `l2_who.py`]:** power per input toward G31 (IIR-M,
has L2C; el 5-14), projected / control: 1227.93 MHz (where gps_l2c measures) 0.0006 / 0.0052 = 12%; 1226.17 MHz 0.0009 /
0.0029 = 31%; 1229.30 MHz 0.0006 / 0.0030 = 21%. The GPS L2C satellites as a whole keep 0.26% at 1227.93 and
1.2-1.7% at 1226.17 / 1229.30.
**Not yet known:** whether gps_l2c held G31 over the window (lock, C/N0, lane coherence, held or aged lanes), whether its
lane lost the basis (`lane_rank_min_rel`, `k_lanes_max`), or whether at low elevation multipath or blockage by
neighbouring dishes makes its response differ from the plane wave sat_fit.py fits (a lane would still null the true
response, so the fit could overstate what is left).
**12-17 [reviews C2 and E]:** no G31 re-measure since 11-26. Candidates since: (1) the old 40-lane cap cut relayed L2C
lanes for G26/G29/G31 (11-28), and n2-project-lanes-max is 72 now; (2) 1226.17 and 1229.30 MHz lie outside L2C's main
lobe but inside P(Y)'s, and gps_l2pw gives P(Y) lanes since 2eb80db87f4 (12-09), carried over its lobe since
5e55517c4f1 (12-15); (3) carried L2 lanes ride pooled delays until #251 is fixed. The ratios are projected/control,
and cx19 stops being the control at cycle-20261217c; after it no live channel is unprojected.
**Next:** sat_fit on one G31 low pass with gps_l2pw lanes, naming the control used; then a lane dump at a low pass
(arming needs KV's go).
**KV decides:** re-measure G31 while cx19 is still unprojected (before cycle-20261217c), or accept a method with no
control (sat_fit projected against model).
**12-17 candidate [tree]:** #268: gps_l2c covers only ±0.51 MHz of L2C's ±1.02 MHz main lobe, so G31's L2C
outer lobe has no covering lane.

### #243 [offline] — the node's lane projection leaves ~8x the imprint of an ideal MEO projector in the fully laned stretch (2026-11-24, KV: "I would like to dig into the 8x expectations, but let's file that a buglist item and we'll come back to it")
**What [archive, 11-20 N2]:** in 1212.3-1218 MHz the beam statistic's negative eigen-part (the unrecorded projector's
hole) reads 617 on the node against 98 for 24 ideal moving MEO lanes; per bin the node has 11-15 modes below 0.1 and
another 14 between 0.1 and 0.5, against 18 and 6 ideal. Same on all 14 comb phases. Write-up:
`~/gnss/fixtures/deproj_1124/README.md`, "Fourth pass".
**Open:** why the nulls are part-deep. Candidates: lanes entering and leaving inside a 21 s bin (coherence gate,
k_lanes_max budget order, fleet-lane age), direction jitter frame to frame. A recorded mean projector removes the
imprint either way, so this sets how much sky the lanes cost, not the floor.
**Next:** with the mean projector recorded, read P̄'s spectrum per bin against the ideal; a lane dump over one bin
gives the per-frame lane set.
**12-14 [archive, memory chord-source-flux-correction-20261214]:** what the imprint costs the sky is measured and the
record recovers it: Tau A through cx43's projmean records, main-lobe response median 0.38 (5-95% 0.11-0.72); as recorded
0.34 of expected, 1.016 of the nearest clean control after the correction from P̄; in-bin lane motion not seen at the 4%
level. The 11-20 numbers above predate the noise model (12-01), the GPU projector (11-27), k 72 and in-channel lanes
(12-04): re-measure on current data before digging into why 11-15 modes per bin are part-deep.

### #237 [sky] — the array-mean beam's own phase and amplitude from fast GuoWang crossings: think it through once the GW birds track well (2026-11-22, KV: "we should keep this option in mind, maybe add a todo to think it through carefully once the GW birds track well")
**What:** the complex beam maps (`~/gnss/fixtures/beamjones_1121/`, 11-21) give every feed over the coherent array
mean, g_e(u)/Ḡ(u), per channel, X and Y. Ḡ(u) itself (pieces 2 and 3: magnitude and the phase every feed shares) cancels in
every product, and along a MEO pass its phase is degenerate with the carrier (range, clocks, ionosphere), which drift on the
same minutes. A GuoWang LEO bird moves ~0.4 deg/s: the 3-deg main lobe in ~8 s, a sidelobe in 2-3 s. Orbit and slant TEC
are smooth over that, so the fast part of the records' carrier phase and amplitude would be Ḡ, broad shape included.
**What must hold:** the satellite clock over ~10 s (~1e-12 for a few deg at 1.2 GHz; unknown); per-element or steered data
at <= 1 s (the 12-s cube smears a crossing over ~4.5 deg); and tracking good enough to hold phase through a crossing,
which waits on the precise ephemerides and nav bits fed forward for the overlay (11-22). GuoWang is at 1194-1208 and
1250-1285 MHz, so the clean product is both pieces at those frequencies; the L5 maps tie in through the main lobe only.
**12-17, the blocker now [carried, dtv 18 and 24; memory chord-beammaps-dtv-20261210]:** GuoWang tracks well (gw_1202
locked 136/163 on 12-12). Low-orbit satellites (GuoWang, CentiSpace) walk ~2x the MEO level per root-degree off the beam
(13-18 against 6.4-8.8 mm/sqrt(deg)); the walk is direction-fixed (the sidereal repeat removes 80-89%), its cause is
open, and there are no absolute ties between passes yet. Satellites on a shared path agree to 3-4 mm at 1176.45 MHz, so
several constellations can fill one map.
**Next:** once the LEO walk is understood, see what is recorded at <= 1 s; on a few main-lobe passes remove a smooth
trend and check that crossing passes agree in shared cells (the beam is fixed on the sky, clock noise is not).

### #223 [sky] — GDV map, after a few days' soak: the day/night amplitude, direct surface evaluation (2026-10-30, KV: "file the GDV questions as todo for once we've soaked a few days")
Live since 10-30 17:41Z: config/gdvmap_taua_20261030.json, a per-band penalised (az, el) surface fitted on 66 h
(builds/gdv_refit_1030/out/RESULTS.md), sampled into the broker's cells and read by the 2-deg kernel lookup. Open:
- **Diurnal amplitude.** The north-low excess is x0.5-0.9 of the all-hours map from 20 to 06 h local mean solar time
  and x1.3-1.55 at 12-16 h, on every date and satellite, frequency-independent (not the ionosphere). An amplitude in
  local time buys a further 0.15-0.45 m at north-low in cross validation. Decide after a stable week: is it local
  solar or sidereal time (separable after ~2 weeks), does it follow site temperature, and is a time term in the
  range model worth it?
- **Refit on the soak.** Rerun builds/gdv_refit_1030 (leave-one-day-out) on the week from 10-31 with no change to
  the cp_predicted terms, dll spacing, chain set or pointing; rows carry gdv_m, so under meas - model the pre-map
  residual is code_resid_m + gdv_m (or use code_resid_meas_m).
- **Lookup.** Sampling the surface into cells and re-smoothing with the 2-deg kernel costs up to 0.2 m at north-low
  (E5b, B2a, B2b) against evaluating the surface; a node-grid format with bilinear lookup would remove it.
- Standing level differences the map does not touch: Galileo E5 vs E6 ~+1.4 m; per-satellite B2a/B2b offsets.

### #224 [sky] — Tau A beam, after a few days' soak: per-satellite levels, the east-west core, residual compression (2026-10-30, KV: "file the beam questions as todo for once we've soaked a few days")
State: builds/beam_taua_1029/out/RESULTS.md (final, unbinned, envelope, night2night). The builder now subtracts the
5-min pedestal and divides by its low envelope (5bb428fb2), keeps the closest satellite's rows in a vetoed minute
(--veto-keep-own) and places each l0 row at its own time (27a47a23e). Open:
- **Per-satellite levels draw the streaks.** Passes differ by 1.4-1.9 dB (per-satellite constants 1.5-1.9 dB rms
  on 10-28 against DRAO's 0.6 dB transmitter spread). Solve beam + per-satellite + per-pass jointly (the 09-22
  streak_joint method) on the soak's rows; compare per PRN with DRAO; Galileo IOV still reads ~2.4x DRAO in dB.
- **The east-west core.** Every boresight pass on 10-28/29 ran within 16 deg of N-S, so only the N-S width is
  measured (13-17 % wider than early October on L5/E5/B2, 29-35 % with L2C/B3I/GLONASS; pol 1 flat-topped, P 1.6-1.85).
  A 2-D Tau A core needs passes on other headings or one satellite's level tied across its passes.
- **Residual compression.** Per-input clip at the transit peak is 12.5-15 % now against 7-8 % in early October;
  L2C reaches 27-32 % one-sided in-band and B3I's quiet level is 6 LSB^2. Revisit with the F-engine gain table
  (fixtures/obs/fengine_gain_cuts_wanted_20261030.csv) once it is loaded.
- **Far sidelobes are upper bounds** until a --unbiased master (the default drops samples under the pedestal).
- **The element set changed:** the 12-15 G/H recabling and the 12-17 C01 -> RFIA1 change both change the element set the
  beam is built from.

### #221 [sky] — the beam-cube level still varies 0.6-2 dB over a day, and a single night's skirt repeats only to ~1-1.4 dB: origin unknown (2026-10-30, KV: "figure out the origin of the residual variation in the level")
Since 5bb428fb2 a master divides each sample by the low envelope of its pedestal (10th percentile of the 5-min
pedestal over +-2 h) instead of the 5-min pedestal, which carries every satellite near the beam (0.7-1.4 dB between
quiet bins 10-20 min apart, 6-9 dB over 10-29, x3-10 in a boresight transit). What is left and not explained:
- **The envelope itself moves 0.6-2 dB over the day** (10-29 rung12, per sender/subband/element; < 0.1 dB bin to
  bin). Gain drift (analog, temperature) or sky noise (the Galaxy through the beam and sidelobes)? Test: is the drift
  common to every element and instance (gain on a shared path, or sky) or per element (front end); does it follow
  LST (sky) or local time / site temperature (gain); compare the out-of-band channels the rail recorder taps.
- **Night-to-night per-cell scatter** (envelope masters, single night, nside 128): 1.1-1.4 dB at 5-8 deg, 0.9-1.1 at
  8-15, 1.0 at 15-30, 1.2-1.3 at 30-90. Each cell is one satellite track, so per-satellite level (EIRP, attitude,
  1.5-1.9 dB rms per-PRN spread) is the leading suspect; the masters carry no per-satellite normalisation.
- **Beyond 2.5 deg the map core falls 2-5 dB less than the transit cuts**: other satellites' passes at 2.4-4.8 deg
  fill those cells at their own levels (same suspect).
Analysis and products: builds/beam_taua_1029/out/{envelope,night2night,early_oct}/ and RESULTS.md; scripts
scratch_kv/cubefix/pedestal_variability.py, pedestal_lowenv.py.

### #157 [offline] — `test_buffer_peek` fails its `peeks_won > 0` check under ThreadSanitizer (flaky under slowdown; found 2026-09-30)
- **What:** under TSan's slowdown the worker thread wins every iteration, so `BOOST_CHECK(peeks_won > 0)`
  (tests/boost/test_buffer_peek.cpp:428, and the similar check at :524, at a37cf16ae) fails. It failed 6/11 runs on #1714's commit and
  5/11 on develop. It passes without TSan, and TSan reports no race.
- **Why it matters:** it blocks running the buffer tests under TSan in CI. #153 showed that TSan is the tool that catches
  this class of bug.
- **Fix:** make the contention deterministic (a barrier so the peek goes first at least once), or check "not vacuous" some
  other way. Upstream test code.

### #97 residual [offline] — the source defect fires at its original rate
**[live]** 44 `SOURCE PERIOD DISAGREES` in 57 minutes (~46/h, against the pre-fix 37–49/h), at
snr 531 with a 0.0-chip within-period residual — so the search's period label is wrong on strong,
clean detections. The command side is fixed (the label is now a fleet consensus, so no single
satellite moves its own seed) and the node-side consensus cut the ±1 class, but not ±3/±6.
**12-17 [live, cx40 broker.log 01:23-13:05Z, review C2], still true:** 315 `SOURCE PERIOD DISAGREES` on gps_l5 (~27/h;
11-21: ~29/h); offsets +1 (124), +2 (116), +18 (43; the log prints m mod 20, so this is -2) and 32 others; 130 at
snr >= 300 with |residual| < 0.6 chip. New: bds_b3i 17 and bds_b2a 4 lines, offsets +6..+99, now that those chains have
searches.
**Next: the per-detection `(nh, cp_long, snr)` stream against injection.** A node-side dig.

## Open — blocked upstream

### #236 [external] — IRIG-B couples into the F-engine sample clock: a 10 Hz timing pattern common to every satellite caps record coherence at ~0.946 (2026-11-21, paper item 5; cause 12-13)
**What [live 11-21; cause 12-13, dtv and thinking, review C2]:** in a 120-s capture of the gather's :11061 records (11-21,
`~/gnss/fixtures/record_phase_1121/`, gnss_paper `86c957b`) the per-record prompt phase carries a 10.0 Hz pattern locked
to F-engine time modulo 100 ms, 0.76 rad peak-to-peak, identical on every satellite; |r_1| saturates at 0.946. The cause
(12-13): the timing system's IRIG-B DC time code couples into the F-engine sample clock, ~170-185 ps while the line is
high, the same on all 8 boards; markers precede every 0.1-s tick and the BCD time decodes off the phase (memory
chord-beammaps-dtv-20261210). It scales with f_c: a timing term. Mitigation: gnss-broker 01a2e4e218e, 57c34bb00b0,
5afc98bee04, 40872ca5871, `fadr-irig: "170,0.2,0.2,7168"`, live since the 12-13 19:31:50Z restart (the rows' share
10.7-11.6 -> 1.2-1.3 mm). The records, N2 and get_records still carry it.
**Blocked on:** the root fix in the site's timing (Jim/Andre); KV 12-13: a month or more away.
**KV decides:** put the IRIG-B root fix on kv-agenda.md (it is not there now).
**Check:** once the coupling is fixed, the 10 Hz pattern is gone from a record capture; then remove fadr-irig.

### #165 [external] — recv1's ConfigTracker exits whenever an X-engine reconnects with a different config or binary, so every node cycle restarts recv1 (2026-10-10; widened 2026-11-21)
**What [live 10-10/11]:** `ConfigInfo` carries the sender's version, commit and cmake settings; when a node
reconnects on a new binary the receiver FATALs on the mismatch, so every binary rollout costs recv1 a restart and
about a minute of N² gap — and every recv1 restart is a #164 exposure.
**Fix (chord):** compare the fields that describe the stream, not the build. Ours: none.
**10-17, twice, from recv1's journal (KV):** 12:48:24Z `ConfigTracker: conflicting upstream content present for host: 10.222.1.19, port: 12048` (cx19, the canary on the new binary) → `/buffer_recv_bad_feed_mask: bufferRecv worker thread caught FatalError … shutting down` → `Main process exited, status=1` at 12:49:23, up again 12:49:33; 12:56:17Z the same for 10.222.1.27 (cx27, with the other five) → `code=dumped, status=6/ABRT` at 12:57:23, up 12:57:33 and stable since (every later cycle was the same binary). Each costs recv1 about a minute of N² plus the restart's #164 exposure; the second death was an abort with a core, not a clean exit.

**10-17 third recurrence:** 17:35:29Z, two minutes after cx51's #189 canary cycle (NRestarts 5).

**10-17 evening:** two more, at the stage-2 canary (19:49:45Z) and the fleet cycle (20:03:06Z); NRestarts 8.
**11-21:** broader than the title said: configTracker.hpp FATALs on any change to an upstream's ConfigInfo (config or build) and on a failed fetch, so every X-engine cycle restarts recv1: 3 restarts at the 11-19 R2 cycle, 12 at the 11-20 calibration-mode revert. KV is raising it with Jim.
**12-17 [tree, live; reviews C2 and D]:** unchanged at origin/chord 43291b89e (configTracker.hpp:1093-1098 FATALs on
conflicting upstream content, :760-766 on a failed fetch); the cycle scripts stop and start recv1 after the nodes by
design. recv1 restarted at 02:43:33Z and 05:46:11Z on 12-17, with no data 05:14-05:46Z. 02:43Z is the end of the DTV
MUOS setup (02:12-02:44:05Z): a candidate trigger, not shown. 12-16: stops at 03:42Z and 04:08Z while Jim updated
recv1. The acq dirs acq_20261216_210806 and acq_20261217_013049 were moved to
/mnt/cs00/data/kotekan_vis_files/waterfalls/subset/, not lost. **Next:** ask Jim for recv1's journal at 02:43Z and
05:46Z.

## Open — measured, real, and nobody's lever

### #255 [external] — CHORD's sample clock lurches against GPS: 53 episodes on the night of 12-13/14, the same class as #147 but 5-15x smaller (2026-12-14, KV: "very concerning... nail down in the hardware asap")
**What [archive, dtv 12-13 19:34 -> 12-14 15:08Z; memory chord-dtv-pickup-20261214, chord-beammaps-dtv-20261210]:** 53
episodes in 19.6 h (9.6% of minutes), the largest 32 ns in 7 min (07:39Z); also seen 12-12. The lurches are common to
every MEO satellite with code 0.94-1.04 x carrier (corr 0.999): the sampling time moves; a timestamp label error would
scale with range rate. Rate steps 2-7e-10 hold for seconds; not one node, not a transit, not a VM stall; the standalone
shows none at the same threshold. #147 was a ~3 ppb step with a -127 ns code step held for 14 min: the same class,
5-15x larger and far longer. All night the rate also toggles between discrete levels (902 corners/h > 6 sigma, 98%
alternating, dwell 1 s; OADEV 4.6e-11 at 1 s against the standalone's 3.0e-12).
**Caveats [review E]:** 53 is one night's count; 12-15 used another threshold (13 minutes at > 20x), and no count exists
after 12-15. The toggle (|next/prev| 1.00) looks like a bounded delay modulation, not a frequency error: check it against
#236's IRIG-B coupling and the fadr-irig correction before blaming the reference. A bounded delay cannot make the 32-ns
lurches themselves.
**Cost:** half-cycle steps are 4-8x likelier near lurches, but only 15-26% of steps fall there, and the B1C/E1C L1-band
background is not clock-tied (12-15 13:50Z). Whether the 12-16 fleet-wide break seconds (10:04:17-34Z and
11:25:56-26:03Z on every chain, #155) are lurches is a question, not a finding. GW SD jumps (gw_grid.py's grid clock
cancels most).
**Lever:** the F-engine sample-clock reference (GPSDO/maser or the distribution PLL): its logs at the episode times
(cf06 sdx/n1214/lurch_1214.json) and a per-board split of the common term. KV 12-16: "clocks a mess, accept for now
(hardware fix weeks out)".
**KV decides:** put the IRIG-B root fix (#236) on kv-agenda.md; this entry stays "accept for now" (KV 12-16).
**Check:** a night with 0 episodes at the standalone's threshold.

### Smaller, still true
- **Every trim release ends in a node WARN "trim EXPIRED"** (~460/h on cx43, all chains; #169 residual, closed 12-17):
  the gather's FleetDll leaks a released trim and erases it below 1e-3 chips without posting a final 0
  (gnssFleetDll.hpp), so the node's 4-s TTL zeroes ~1e-3 chips (gnssTrackChain.cpp expire_trims_locked) and WARNs.
  Harmless; it buries a real controller loss. Fix: post an exact 0 before the erase (gather), or WARN only above ~0.01
  chips (node).
- **The kept beam-dump stage** (cudaGnssBeamDump, gated, beam_ref_input 100; KV 12-17: keep it as a diagnostic, #241
  closed): its weights have a free phase origin per channel (#239), so any reuse must re-reference offline (rawref_1118).
- **Atmosphere applied twice in the resurvey tools** (gx10, 2026-11-21; narrowed 12-17, review C2): gnss_resurvey.py
  still subtracts Saastamoinen by default (unless --no-tropo) while the broker's model carries it; gnss_resid_vs_el.py
  defaults to `--atmos none` (safe), but its help says it adds the model back while the code subtracts, and under
  meas - model adding back is `+`. Fix: troposphere off by default, both tools add back the rows' own tropo_m/iono_m
  with the right sign, and fix the help text.
- **#37** GPS block map vs sky: the registry exists; the join to the beam maps does not.
- **#40** the deep fold's rate search wrong-bins onto overlay sidebands — **demoted**: the coarse
  feed is now only the re-acquisition path. The fix is to retire the consumer (use phase
  accumulation for re-acquisition too), which needs a slip-recovery path first.
- **Record-format hygiene** (narrowed 12-17, review C2): the combiner and record chain still index record slots raw
  (`rec[0]`, `rec[3]` ...) where the REC_* constants exist (gnssRecord.hpp); use them, and move UTC from every PRN row to
  the frame header, which carries utc0 now. Python not re-checked.
- **Node log lines carry no timestamp** (review C2, cx43 12-17): no WARN in /tmp/gnss_node.log can be timed against
  broker events (#169 res). Prefix one in node_up's redirect or kotekan's log format.

---

## Standing traps — the ones that have cost the most

- **Verify the tree, not the summary.** Every mark here names a grep, a commit or a live number.
  `[verified]` with no named check is indistinguishable from `[carried]` a week later.
- **Delete stale measurements; do not date them and move on.** A table with a date on it still
  gets read as the answer. This pass deleted several rather than re-dating them.
- **A fix deployed onto a restart transient will look like it worked** — and one reverted on a
  restart transient will look like it was wrong. Judge a broker restart at t+10 min, and separate
  the sky (setting satellites) first.
- **A running process hides a deleted library until its next restart.** Every deployed binary
  here has a RUNPATH into an NFS build dir (`readelf -d <binary> | grep RUNPATH`); the gather's
  pointed at `~/gnss/builds/gather-2d852b79e`, deleted as cruft on 10-12 after checking only process
  argv, and the gather died at its next restart with the fleet blind at the broker for 6 min.
  Before deleting a build dir, list what every live kotekan has mapped (`/proc/<pid>/maps`). The
  gather, broker and site kotekan run on cx40 now.
- **A fleet cycle restarts every satellite's trim.** Cycles roll all eight nodes in parallel (~3.3 min
  to REST, ~6.5 min to frames, 12-16) and restart the broker after them. The applied trim lives on each
  node, so a cycle restarts every satellite's trim from zero on all 16 instances; judge nothing on the
  cycle's transient. The last measurement (09-10, a fleet-wide roll) pinned the loop at the clamp for
  ~6 min and took ~30 to settle; it has not been re-measured under the parallel roll.
- **A pipeline fault scales with a command; a physical cause scales with a physical variable.**
  Regress per-satellite rates against Doppler, Doppler rate and elevation before believing any
  new observable.
- **Nothing is per-node or per-instance.** A per-instance quantity is a bug (this cost the
  frame-boundary carrier phase five weeks), and a per-GPU asymmetry is a bug until proven
  otherwise (#114, measured symmetric 11-21).
- **An artifact nobody regenerates is a souvenir**, and an instrument nobody owns is dead within
  a fortnight (joint_latch_detect.py blind since 10-28, #152; test_fleet_hosts.py failing with nothing
  running it, #216; the /alerts panel gone with gnss-viewer, #171).
- **A gate vouches for what its fixture runs and nothing else.** #108's fix rode the fleet for
  12 hours before anything tested it; the only prior evidence was an offline harness.
