# Fleet lane plan: one choice of lane source per satellite and channel, made in the gather

Status: design, 2026-12-08. Not built. Replaces the relay of docs/CHORD_FLEET_LANES.md.

## Why

A lane is a tracked satellite's per-element response on one channel. A chain measures it on
its own channels of one GPU; every other channel gets it by a carry. Today the carry is
decided inside each GPU: a transfer target takes the nearest channel that GPU's chain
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

So a GPU projects a chain's own channels from its own measurement, as now: nothing knows
those channels better, and nothing has to travel. Every other channel, a carried channel,
takes its lane from a source chosen once for the whole fleet out of every GPU's measurements:
the nearest good channel below and the nearest above. The combs together cover every channel,
so that source is rarely more than a channel or two inside the lobe's edge.

That only holds if "own" means a channel where the chain's signal is strong. Today a chain owns
every channel of its main lobe, down to the null. The generator will leave the skirt out
(`lane-own-min-db`, the code spectrum's level below the lobe's peak, about -10 dB): a skirt
channel is a carried channel like those of the gap.

The relay (scripts/gnss/site/lane_relay.py) is outside kotekan: it polls sixteen GPUs over
REST and its cycles average 1.9 s, a quarter of them over 2 s. A node that stops hearing from
it drops the relayed lanes after 10 s and carries on with its own transfers, without a sign.
The plan path moves into kotekan buffers, and a node without a current plan projects its own
channels only: the carried channels pass as they came, and it says so.

## What

Three pieces. All frames travel by bufferSend and bufferRecv; no REST in the path.

1. **Node, source side.** GnssN2Project writes, every `lane_report_period_s` (1.0, in whole
   frames, on the same sequence numbers on every node), a report frame: every measured
   (not carried) lane entry on its GPU's board that passes `lane_coh_min`, live or held, with
   its channel, coherence, power, hold age, track and direction on the element axis; and the
   list of (chain, channel) pairs this GPU needs a lane for: each chain's carried channels
   (`lane_plan_wants`, today's `lane_transfer_freq_ids` plus the skirt). A bufferSend carries
   it to the gather.

2. **Gather.** A new stage, GnssFleetLanePlan, keeps the newest report of every GPU. On each
   report sequence number, once every GPU expected has reported or `plan_wait_ms` has passed,
   it builds one plan per GPU and sends it back (one bufferSend per GPU). For every
   (chain, PRN, target channel) that GPU asked for:
   - candidates are that satellite's measured entries of the same chain on any GPU, fresher
     than `plan_source_max_age_s`;
   - a candidate is dropped if its coherence is under `plan_coh_min`, or if it disagrees with
     the fleet's measurements on the channels next to it: turned to its neighbour's channel by
     the geometric delay, overlap^2 under `plan_neighbour_min` (0.5) with the neighbour below
     and with the neighbour above, where both exist within `plan_neighbour_mhz` (4);
   - of what is left, the nearest channel below the target and the nearest above, each
     within `plan_reach_mhz` (12) of it.
   The plan names each source by (node, GPU, chain, PRN, channel). A source on the receiving
   GPU is named only: that GPU uses its own board entry, with no trip through the gather. A
   source on another GPU travels with its direction and track.

3. **Node, receiving side.** GnssN2Project reads the plan frames. On a chain's own channels
   the lanes are the board's, as now. While the stage holds a plan younger than
   `lane_plan_max_age_s`, the plan's lanes join them on the carried channels: per (satellite,
   channel) the one or two sources, each turned to the channel and the frame's time as a fleet
   lane is today (gnssFleetLane.hpp: geometry along the track, the instrumental phase table),
   and with two sources their mean weighted by the distance to the other (the common phase of
   the second aligned on the first). The assemblers publish no transfers of their own
   (`lane_transfer_freq_ids` empty in a plan config), so a carried channel has the plan's lanes
   or none. The in-channel update and the protected sources work on the lanes as before.

   Without a current plan the carried channels get no lanes: they pass as they came, and the
   stage says so (`lane_plan_stale_frames_total`, a WARN once a minute, the projector
   record's rank there). There is no fallback to a local transfer.

## Frames

Little-endian, version 1. Both carry the F-engine sequence number of the frame they were
built on.

Report (node to gather): header `magic "LNRP", version, node (char[8]), gpu, n_elem, n_entry,
n_want, seq (int64), t_utc (double)`; `n_entry` entries `chain (char[24]), prn, freq_id,
flags (bit 0 held), coh, power, held_s, t_utc, los[3], los_rate[3]` (doubles) and
`q[n_elem]` complex<float>; `n_want` pairs `chain (char[24]), freq_id`.

Plan (gather to node): header `magic "LNPL", version, n_elem, n_lane, n_remote, seq, t_utc`;
`n_lane` records `chain, prn, freq_id (target), n_src (1 or 2)` and per source
`node (char[8]), gpu, freq_id, remote (index into the remote block, -1 = the receiver's own
board)`; `n_remote` source entries as in the report.

The frame sizes are fixed by config (`lane_report_max_entries`, `lane_plan_max_lanes`,
`lane_plan_max_remote`); a set that does not fit is truncated by lowest coherence and counted.

## What stays outside

The instrumental phase table, the pooled delays and the protected sources change slowly
(tens of seconds to hours) and stay on `set_lanes` (docs/CHORD_FLEET_LANES.md), posted by the
relay with its lanes switched off. They can move into the gather later.

## Lag

A source on the receiver's own GPU has none: the plan only names it. A source from another
GPU is a report period plus one hop old, and is turned along its track to the frame's time
at the node, so what ages is the element response, which the lane average already smooths
over `elem_dir_tau_s`. A LEO near the beam is the case that needs seconds; its own-channel
lanes are local, and its carried ones are as old as the relay's are today or less.

## Failure

| what fails | what happens |
|---|---|
| the gather, or the link | every GPU's plan ages out in `lane_plan_max_age_s`; own channels are projected, carried channels nowhere; gauges and the record show it |
| one node's reports | its measurements leave every plan after `plan_source_max_age_s`; the others' targets fall to the next nearest source; that node gets no plan and projects its own channels only |
| one node's plan link | that node projects its own channels only |
| a source goes bad | the neighbour test drops it; the target takes the next nearest |

## Build order

1. `gnssFleetPlan.hpp`: the frames (pack, unpack) and the choice of sources as plain
   functions; boost tests on synthetic boards (nearest free channel; the neighbour test; own
   sources named, not sent; truncation).
2. GnssN2Project: the report frame; the plan frame, its lanes on the carried channels, none
   there without a plan; gauges.
3. GnssFleetLanePlan, the gather stage.
4. Generator and fleet yaml (`fleet-lane-plan: true`, `lane-own-min-db`): own channels
   without the skirt, the wants, the buffers, the bufferSend and bufferRecv pairs and ports,
   the gather's stage; the relay's `--no-lanes`.
5. A replay of lane dumps through the choice of sources (fixtures), then one node pair as
   the canary: a plan config on one node's two GPUs with a gather of its own.
