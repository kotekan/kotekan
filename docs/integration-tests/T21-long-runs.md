# T21. Long runs at production cadences

**Planned.** Check continuity over at least three complete cycles of the slowest
operation under test. Count FPGA time and wall time separately. Use a continuous
run to catch stalls, dropped frames and memory growth. Replay longer observations
through individual stages to check their time and file boundaries.

[T10](T10-long-run.md) covers 8640 input frames (362 s) with short mask and FRB2
weight lifetimes. [T15](T15-fringe-stop.md) covers 4320 frames (181 s) of drift.
Keep both tests for the shorter runs.

## Variants

| Part | Test | Coverage after startup | Clock |
| --- | --- | --- | --- |
| Continuity | T10 with production lifetimes, all telescopes | 100800 input frames, 70 min 28 s | FPGA |
| Counters | T10 past 2³² samples since the start, all telescopes | 525288 input frames, 6 h 7 min (CHIME 263144, 3 h 4 min) | FPGA |
| Rate | Pathfinder X-engine and receiver | Five 40-bin N2 files per stream, 70 min 7 s | Real time |
| Restart | Pathfinder X-engine and receiver | Separate restarts inside a file, lost stream and stalled writer | Real time |
| Replay | Pathfinder BB power writer | Three 4096-frame files per output under test | Replay |
| Replay | Pathfinder N2 accumulation | Three Earth rotations, 12288 bins | Replay |
| Replay | CHIME science receivers | Three 512-sample files per writer | Replay |

The parts are independent. Give each its own runner entry and report it separately.
Continuity, counters and the replays run on the Level 1 hosts. Rate and restart need a
two-GPU X-engine node and a receiver with space for 391 GB of N2 files.

Use the rendered config to compute the counts. Extend a run if a partial first cycle
would leave fewer than three full cycles. Set the runner timeout from the processing
rate, startup and drain time. Its default of 1800 s is too short at real time.

## X-engine continuity

Add a manual variant of T10 with its off-axis tone, noise, packet loss and changing bad
inputs. Take the lifetimes from the production configs. `chime_upgrade_2numa.j2` has a
mask and FRB1 phase lifetime of 24 frames and an FRB2 weight lifetime of 60.3979776 s.
`config/chord/pathfinder.j2` has a mask and BB phase lifetime of one frame. CHORD has
no production config; keep the template's values. At 41.94304 ms per input frame the test
spans 70 weight lifetimes for FRB2 and, on CHIME, HFB2.

- Check every frame number, FPGA interval, mask change and beam ID. Predict the first
  sample of each stream independently, including PFB startup and writer decimation.
- Compare beam positions, flags and source response immediately before and after
  updates. On CHIME check HFB2 against the HFB1 averages and the updated beam weights
  as in [T13](T13-beam-shape.md). A late update by one frame must fail.
- Reuse T10's resident memory test and report GPU memory separately. Its limit of
  32 MiB between the first and last third of the run bounds a leak below 1 MiB per
  minute here. Stream the checks and keep representative frames around transitions.
  Saving the full voltage input would require about 49 TB per pathfinder GPU.

## Counters

[T1](T1-timing.md) starts above 2³³ and covers the absolute FPGA count. It does not
cover counts since the start of the run. Run this variant manually. Continue for 1000 frames
past 2³² samples, giving 525288 frames on the pathfinder and CHORD and 263144 on CHIME.
Write every stream for 16 frames at the start, around 2³¹ samples and around 2³²
samples, and one frame in 1000 otherwise. Apply T10's checks to all written frames.
The tone must stay in its predicted slot with the same power on both sides of each
crossing. At the rates estimated for T15, 1.5 and 4 times real time, this takes about
9 h on CHORD and 12 h on CHIME.

## Pathfinder sustained rate

Use the `chord` branch's `config/chord/pathfinder.j2`, `bb.j2` and `recv.j2` settings
with `dtv_enabled: false`. Add the [T19](T19-hi-emission.md) U=8 chain to the coarse
N2 path. Set both accumulators to 4096 bins per Earth rotation. Each 40-bin file
spans 841.45 s. Start at a file boundary and continue feeding data through the last
close. Run the following two checks separately.

1. **One X-engine node.** Run both GPUs with the production channel assignment.
   Reuse the benchmark input buffers with advancing FPGA ticks. Consume both N2
   outputs without decimation. Require 8192 samples per input every 41.94304 ms
   and exactly 464 coarse and 768 fine frames per bin per GPU. Record burst times,
   buffer occupancy and memory use.
2. **Receiver at full array load.** Use the measured timing to simulate eight nodes
   sending at the same bin boundary. Give the 16 GPU streams distinct frequency
   assignments and representative visibility and weight distributions. Use separate
   `hdf5N2Write` instances for the 7424 coarse and 12288 fine channels. Set
   `input_upchannelization_factor: 8`, `min_freq_id: 6656` and `max_freq_id: 8191`
   on the fine writer. Keep production rounding, bitshuffle and LZ4 settings.

Require zero dropped, late or duplicate frames. Verify every entry of `frames_added`,
the frequency maps and consecutive bin indices across closes. Record peak occupancy
and close times. The backlog must drain before the next close. Report compressed bytes
per day and the corresponding mean transfer rate. The five file pairs contain 391 GB
of visibilities and weights before compression.

### BB pointings and power

Enable BB explicitly. `sumBBBeamPower` and the second BB output need `develop` after
[#2018](https://github.com/kotekan/kotekan/pull/2018). Hold the pointing table constant for 35 minutes, then change the
tracking target once. Check the initial record, three repeats at `pointing_record_period`
(14305 frames, 600 s), the new record and three repeats timed from the change.
Check the effective FPGA tick and one record per GPU at each event.

Write one tracking beam with `num_times_per_output` = 32 and one fixed beam at the
supported maximum of 32768. The default is 1 for both. For a value k, each power
sample combines k GPU bins of 256 FPGA ticks. A frame has 32 such samples and spans
k × 41.94304 ms. At the maximum, align the first complete frame to the measurement
interval to get three full frames of 1374.39 s each. Compare all four polarization
products with sums of the valid GPU bins and check sample spacing and timestamps,
including the first frame after each long idle interval.

## Restart and lost input

Use the rate test setup with [T22](T22-calibration-closure.md)'s gains in force.
In separate runs, send SIGTERM to the X-engine or the receiver in the middle of
a file and restart that process after 60 s.
Keep the FPGA clock advancing. When the receiver stops, require each writer to
close its open file within `join_timeout` and leave nothing in `.partial/`.
Check that writers using acquisition directories start a new one.

- **X-engine restart.** Predict the missing bins from the last input before shutdown
  and the first usable FPGA ticks after startup, including the fine PFB delay.
  `N2Accumulate` waits for the next complete bin. Check the first complete ERA
  bin of each stream and account for every missing interval. Require unit gains
  until the solution is posted again and a fresh BB pointing record at startup.
- **Receiver restart.** Keep the X-engine running. Compare the files across the
  restart with the frames sent and received, allowing for buffered frames. The
  X-engine must retain its gains and pointing schedule. Check for missing or
  duplicate data by frequency and absolute bin index across both acquisitions.
- **Lost stream.** Stop one of the 16 GPU streams for two bins and resume it. Its
  frames must be missing from `frames_added` for those bins only. The other frequencies
  must be complete, and the stream must rejoin in the bin of its FPGA interval.
- **Stalled receiver.** Pause the writer for longer than `subset_recv_depth` bins. The
  dropped frames must be counted and marked as missing in the file. No frame may be
  written under another time or frequency. Send one stream later than
  `late_frame_grace_seconds` and check that the closed file does not change.

## Receiver and accumulator replays

Feed consecutive timestamps as fast as the stages accept data. Cross the last boundary
while input continues so shutdown cannot hide a missed file change.

- **BB power.** With one continuously written beam at k = 32768 and 16 GPU streams,
  a 4096-frame file spans 4.07 days. Replay three files plus the first records of a
  fourth into the fixed beam writer. Check each beam, frequency group and FPGA
  interval exactly once, allowing for arrival order.
- **N2.** Feed synthetic correlations for one coarse channel and its eight fine
  channels over 71.8 h of sky time. Supply Earth orientation data for the whole
  run. Cross three wraps from ERA bin 4095 to 0. The absolute bin index must
  advance by one. Check the 500- and 502-frame bins, agreement of FPGA intervals
  and the predicted fringe phase across each wrap.
- **CHIME.** Use the separate `chime_science_run_recv.yaml` and
  `chime_science_run_recv_hfb.yaml` settings with a local dataset broker. Start the
  replay at `bufferRecv`, so that the frames pass `applyGains` and `baselineCompression`
  before `VisWriter`. Replay three 512-sample files through `VisWriter` and `HFBWriter`
  at their input cadences (4 h 16 min at 10 s per sample). Continue into the fourth
  file past the late-frame window. Check the last and first timestamps, channel sets
  and data on either side of each close. Post T22's gains to `applyGains` and compare
  each stacked visibility with the calibrated products of its stack.
