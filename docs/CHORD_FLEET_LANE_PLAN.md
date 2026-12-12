# Fleet lane plan: one choice of lane source per satellite and channel, made in the gather

Status, 2026-12-08: built (GnssN2Project, GnssFleetLanePlan, GnssFleetPlanSend, the generator's
`--fleet-lane-report`, `--fleet-lane-plan` and `--lane-plan-node`), tested in one process and
as two instances over localhost. Not yet run on a node. It replaces the lane part of the relay of
docs/CHORD_FLEET_LANES.md.

## Why

A lane is a tracked satellite's per-element response on one channel. A chain measures it on
its own channels of one GPU; every other channel gets it by a carry. Without the plan the
carry is decided inside each GPU: a transfer target takes the nearest channel that GPU's chain
published this round (gnssRecordChain.cpp), whatever its quality. Two consequences, both seen
on cx43 on 2026-12-08 (fixtures/fleet_lane_1208):

- The source depends on the GPU's comb. With comb phase 1 the E5b and B2b chains' lowest own
  channel is 1197.07 MHz, 0.16 MHz inside the main lobe's null. When that channel published,
  the E5 gap channels of that GPU took their E5b and B2b lanes from it and rose tenfold; the
  other GPU's channels 0.6 MHz away did not.
- Nothing checks a source against anything else.

Measured on the 12-02 lane dumps (the same directory's README): a lane carried from the other
GPU's channel 1.4 MHz away matches the lane measured there to overlap^2 0.97, as well as any
estimate tried. The match falls with separation (0.91 at 4.7 MHz, 0.86 at 9-12 MHz). A mean
or a fit over the lobe is worse than the nearest channel, and its extrapolation much worse.
Between a channel below and one above, linear interpolation beats the nearer one alone
(0.91 to 0.94 in the middle of a 12.5 MHz bracket).

So a GPU projects a satellite from its own measurement wherever it has a good one: nothing
knows that channel better, and nothing has to travel. Everywhere else the lane comes from a
source chosen once for the whole fleet out of every GPU's measurements, one below the channel
and one above.

Which one: the channel expected to miss least of the satellite on the target. A measured lane
misses a share of its satellite that falls with its coherence (matched against its neighbours,
cx43's lanes of 2026-12-08: 1.5 % above a coherence of 0.6, 4.5 % at 0.3-0.6, 12 % at 0.15-0.3,
25 % below), and a carried one a further 2 % per MHz (the figures above). The nearest channel
that passes is not that channel: the combs together cover every channel, so the nearest is the
one at the lobe's edge that just reaches `coh_min`. On cx43's lane dump of 2026-12-09 the plan's
lanes in the E5 gap came from sources of coherence 0.09 and left 5.6 % of each satellite along
an independent channel's lane, where that GPU's own channel 2.7 MHz inside the null (coherence
0.5) left 1.0 %. A second channel on the same side adds nothing to the better one; a source on
the other side of the target does, so a lane's chain may name siblings: the E5 gap lies
between the E5a and E5b lobes of the same satellites.

"Good" is measured, not modelled: a lane is a source only if it agrees with the fleet's lanes
of the same satellite on the channels beside it. The same test decides whether a GPU's own
lane stands. A chain's channel at the edge of its lobe keeps its own lane while that lane
follows its satellite, and takes the plan's when it does not. (A threshold on the code's
spectrum was tried first and dropped: it needs each signal's spectrum, and the plain sinc^2
of the descriptor's chip rate is wrong for a time-multiplexed code such as L2C CL.)

The relay (scripts/gnss/site/lane_relay.py) is outside kotekan: it polls sixteen GPUs over
REST and its cycles average 1.9 s, a quarter of them over 2 s. A node that stops hearing from
it drops the relayed lanes after 10 s and carries on with its own transfers, without a sign.
The plan path is kotekan buffers, and a node without a current plan projects its own
measurements only: the carried channels pass as they came, and it says so.

## What

Three pieces. All frames travel by bufferSend and bufferRecv; no REST in the path.

1. **Node, source side.** GnssN2Project writes, every `lane_report_period_s` (1.0, in whole
   frames, on the same sequence numbers on every node), a report frame: every measured
   (not carried) lane entry on its GPU's board that passes `lane_coh_min`, live or held, with
   its channel, coherence, power, hold age, track and direction on the element axis; and the
   (chain, channel) pairs this GPU wants lanes for. `lane_plan_wants` gives those as ranges
   of freq_ids per chain, the same on every GPU: each chain's lobe, the targets of
   `lane-transfer` and `lane-transfer-prns`, and the relay's table (`fleet-lane-transfer`).
   The stage asks for the live channels it holds, as its frames name them, so no config says
   which GPU holds which channel. A GnssFleetPlanSend carries the report to the gather.
   A node with `lane_report_buf` alone (`--fleet-lane-report`) reports and projects as it
   did: a plan node's sources are every GPU's measurements, so every node reports before
   any takes the plan.

2. **Gather.** GnssFleetLanePlan keeps the newest report of every GPU and answers each
   report of a plan GPU at once with that GPU's plan (one GnssFleetPlanSend per GPU). For
   every (chain, PRN, wanted channel):
   - candidates are that satellite's measured entries of the same chain on any GPU, in a
     report fresher than `source_max_age_s` and with coherence of at least `coh_min`;
   - a candidate is dropped if it disagrees with the fleet's live measurements on the
     channels next to it: turned to its neighbour's channel by the geometric delay, overlap^2
     under `neighbour_min` (0.5) with the nearest live entry below and with the nearest live
     entry above within `neighbour_mhz` (4). A held entry is no witness (a pass's leakage
     held on two adjacent channels would vouch for itself). A live candidate with no live
     neighbour stays; a held one needs a live neighbour that agrees;
   - if a candidate that passed is on the wanted channel itself, the GPU measures the
     satellite there and gets no lane;
   - otherwise the lane's sources come from the candidates within the chain's reach:
     `reach_mhz` (12), or what the chain's tables ask for (`chain_reach_mhz`: E5b's lanes go
     30 MHz, L1 C/A's 369 MHz to L2). Below the channel and above it, a live candidate before
     a held one (a held entry's coherence is the one it had when kept), and of those the one
     that misses least: its coherence's share plus `carry_loss_per_mhz` (0.02) times the
     distance.
     Both are sent when the lane between them (the receiver mixes them linearly in frequency)
     is expected to miss less than the better one alone, else that one;
   - `chain_siblings`: the candidates of a lane include the sibling chains' lanes of the same
     PRN (gal_e5b: gal_e5a; bds_b2b: bds_b2a), which the neighbour test has passed among
     their own chain's channels. A sibling's lane travels with the plan even from the
     receiving GPU, which looks its own board up by the lane's chain.
   Two rules keep what the relay and the generator did before. `chain_gives_way`: L1 C/A's
   lane is left out where L2C has that satellite's lane (it is for the satellites with no
   L2C). `chain_prn_only`: on E6's channels only E14 and E18 get an E5b lane.
   The plan names each source by (node, GPU, channel). A source on the receiving GPU is
   named only: that GPU uses its own board entry. A source on another GPU travels with its
   direction and track.

3. **Node, receiving side.** GnssN2Project reads the plan frames. While it holds a plan
   younger than `lane_plan_max_age_s` (3.0, on the data clock), the plan's lanes join the
   board's: per (satellite, channel) the one or two sources, each turned to the channel and
   the frame's time as a fleet lane is (gnssFleetLane.hpp: geometry along the track, the
   instrumental phase table), and with two sources their mean weighted by the distance to
   the other. A plan lane for a satellite the board holds a measured lane of on that channel
   takes the board's place: the gather sends one only when the board's failed the neighbour
   test (`lane_plan_replaced_total`). The assemblers' own transfers stay on the board and
   are not used, nor are lanes posted at `set_lanes`. The in-channel update and the
   protected sources work on the lanes as before.

   Without a current plan the carried channels get no lanes: they pass as they came, and the
   stage says so (`lane_plan_stale_frames_total`, a WARN once a minute, the projector
   record's rank there). There is no fallback to a local transfer.

## Frames

Little-endian, version 1 (gnssFleetPlan.hpp). Both carry the F-engine sequence number of the
frame they were built on.

Report (node to gather): header `magic "LNRP", version, node (char[8]), gpu, n_elem, n_entry,
n_want, seq (int64), t_utc (double)`; `n_entry` entries `chain (char[24]), prn, freq_id,
flags (bit 0 held), coh, power, held_s, t_utc, los[3], los_rate[3]` (doubles) and
`q[n_elem]` complex<float>; `n_want` pairs `chain (char[24]), freq_id`.

Plan (gather to node): header `magic "LNPL", version, n_elem, n_lane, n_remote, seq, t_utc`;
`n_lane` records `chain, prn, freq_id (target), n_src (1 or 2)` and per source
`node (char[8]), gpu, freq_id, remote (index into the remote block, -1 = the receiver's own
board)`; `n_remote` source entries as in the report.

The buffers are sized for the most a frame may hold (the generator's LANE_REPORT_MAX_ENTRIES
2048, LANE_PLAN_MAX_LANES 4096, LANE_PLAN_MAX_REMOTE 2048); a set that does not fit is cut by
lowest coherence and counted. GnssFleetPlanSend sends each frame at the length its header
counts, and the receivers take short frames. Reports go to the gather on 11062; GPU g of a
node listens for its plan on 11080 + g.

## What stays outside

The instrumental phase table, the pooled delays and the protected sources change slowly
(tens of seconds to hours) and stay on `set_lanes` (docs/CHORD_FLEET_LANES.md), posted by the
relay. They can move into the gather later, and the relay's lanes be switched off once every
node takes the plan.

## Lag

A source on the receiver's own GPU has none: the plan only names it. A source from another
GPU is a report period plus one hop old, and is turned along its track to the frame's time
at the node, so what ages is the element response, which the lane average already smooths
over `elem_dir_tau_s`. A LEO near the beam is the case that needs seconds; its own-channel
lanes are local, and its carried ones are as old as the relay's or less.

The average itself lags a response that changes: a LEO satellite crosses the dishes' sidelobes
in seconds, and a 0.5 s average is then half a second behind. `elem_dir_fit: 1` on a chain's
assembler makes the lane a line per element (level and slope, the same e-folding time) read
`elem_dir_lead_s` past the last record: no lag for a steady drift, at about 2.5 times the
average's noise power. `--elem-dir-response` sets it per chain.

## Failure

| what fails | what happens |
|---|---|
| the gather, or the link | every GPU's plan ages out in `lane_plan_max_age_s`; each GPU projects what it measures, carried channels nowhere; gauges and the record show it |
| one node's reports | its measurements leave every plan after `source_max_age_s`; the others' targets fall to the next nearest source; that node gets no plan and projects its own measurements only |
| one node's plan link | that node projects its own measurements only |
| a source goes bad | the neighbour test drops it; the target takes the next nearest |

## Tests

- tests/boost/test_gnss_fleet_plan.cpp: the frames, the choice of sources (a weak nearest
  channel against a coherent one further in, a sibling chain across a gap, one source or
  two), the neighbour test, a far chain that gives way, a range for some PRNs only.
- config/ci-tests/cpu_batch/run_n2accum_gnssproject_plan.yaml: report, gather stage and plan
  in one process.
- The same two halves as two instances over localhost (not in CI): reports and plans at
  their own lengths through GnssFleetPlanSend and bufferRecv.
- config/test_gen_chord_gnss_config.py test_fleet_lane_plan and test_fleet_lane_plan_gather.

The neighbour test on real lanes (fixtures/fleet_lane_1208/neighbour_replay.py over cx43's
lane dump of 2026-12-08 14:04-15:45Z, its two GPUs as the fleet, so neighbours 0.6 or 2.5 MHz
apart): a live lane fails in 0.1 % of cases at coherence over 0.6, 0.1-3 % at 0.3-0.6, 1-6 %
at 0.15-0.3 and 21-38 % at 0.08-0.15. Held lanes fail in half or more of the cases. The
channels at a lobe's null fail nearly always: E5b's and B2b's lowest on comb 1 (1197.07 MHz,
the channel of the 12-08 stripes) 100 % and 94 %, B3I's highest (1278.32 MHz) 91 %, L3OC's
highest (1212.11 MHz) 99.7 %, against 3-12 % on the E5a, L5 and E6 edge channels.

Still to do: every node reporting, then one node taking the plan as the canary.
