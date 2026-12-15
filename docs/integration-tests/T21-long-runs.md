# T21. Long runs at production cadences

**Planned.** Check continuity over at least three complete cycles of the slowest
operation under test. Count FPGA time and wall time separately. Use a continuous
run to catch stalls, dropped frames and memory growth. Replay longer observations
through individual stages to check their time and file boundaries.

[T10](T10-long-run.md) covers 8640 input frames (362 s) with short mask and FRB2
weight lifetimes. [T15](T15-fringe-stop.md) covers 4320 frames (181 s) of drift.
Keep both tests for the shorter runs.

## Variants

| Test | Coverage after startup | Clock |
| --- | --- | --- |
| T10 with production lifetimes, all telescopes | 100800 input frames, 70 min 28 s | FPGA |
| Pathfinder X-engine and receiver | Five 40-bin N2 files per stream, 70 min 7 s | Real time |
| Pathfinder BB power writer | Three 4096-frame files per output under test | Replay |
| Pathfinder N2 accumulation | Three Earth rotations, 12288 bins | Replay |
| CHIME science receivers | Three 512-sample files per writer | Replay |

Use the rendered config to compute the counts. Extend a run if a partial first cycle
would leave fewer than three full cycles. Set the runner timeout from the processing
rate, startup and drain time. Its default of 1800 s is too short at real time.

## X-engine continuity

Add a manual variant of T10 with its off-axis tone, noise, packet loss and changing bad
inputs. Keep the production mask, phase and weight lifetimes. At 41.94304 ms per input
frame the test spans 70 weight lifetimes of 60.3979776 s for FRB2 and, on CHIME, HFB2.

- Check every frame number, FPGA interval, mask change and beam ID. Predict the first
  sample of each stream independently, including PFB startup and writer decimation.
- Compare beam positions, flags and source response immediately before and after
  updates. On CHIME check HFB2 against the HFB1 averages and the updated beam weights
  as in [T13](T13-beam-shape.md). A late update by one frame must fail.
- Reuse T10's resident memory test and report GPU memory separately. Stream the checks
  and keep representative frames around transitions. Saving the full voltage input
  would require about 49 TB per pathfinder GPU.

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

Enable BB explicitly. Hold the pointing table constant for 35 minutes, then change the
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
  `chime_science_run_recv_hfb.yaml` writer settings. Replay three 512-sample files
  through `VisWriter` and `HFBWriter` at their input cadences (4 h 16 min at 10 s
  per sample). Continue into the fourth file past the late-frame window. Check the
  last and first timestamps, channel sets and data on either side of each close.
