# Upstream PR plan: `kv/chord-gnss` to `develop`

**Status 2026-12-02.** This replaces the staged plan of 2026-10-09 (stages 1-8), which the
GuoWang work and the fused GPU pipeline overtook. Stages 1, 3 and 4 merged; the GNSS code now
goes up as four large, additive PRs on top of a handful of small generic ones. DTV is out of
this plan. The previous version is `ed66a2ede:docs/CHORD_UPSTREAM_PR_PLAN.md`.

PRs target `develop`. `chord` is Jim's `develop` plus open PRs; `kv/chord-gnss` is `chord` plus
our work, and is what the CHORD GNSS nodes run.

## 0. Update 2026-12-18

The plan below stands; the prep did not happen, and the branch kept growing.

- **Prep (§2) not landed.** The descriptor rework (item 1, 5e838f569) stayed on
  `kv/upstream-prep` and is not in `kv/chord-gnss`. Since then 9 commits touched
  `gnssChannelizedReplica.cpp` and 8 touched `gnssSignal.hpp`, and new signals arrived (GPS
  P(Y), QZSS L6D/L6E), so item 1 is redone on the current signals, not rebased.
  `GnssN2RecordAssemble`, `cudaGnssPsiBench` and the legacy REST counter are all still in.
- **Size.** Against `chord` (merge base 11ed171d6, 12-17) the kotekan-bound part is 325 files,
  +85.8k lines (262 files, +70.4k on 12-02). The edits to files `develop` already has are 43 files,
  ~3k lines. Most of the growth is new GNSS code for G and P: the SVN 49 mirror stages, the P(Y)
  code and receiver, the fleet lane plan, rows subtract, the nav mask, in-channel lanes, and
  more of the projector record in `N2Accumulate`.
- **New generic (X) items.** Per-subscription validators in `configUpdater` (core kotekan, own
  PR), and the interface registry (already listed).
- **Open PRs.** #1922 approved 12-10, not merged. #1881 still shows changes requested; nothing
  since the 12-02 re-review request. #1809 still waits on André. New: draft #2016 (bufferSend
  bounded connect, ends on a stop), held for KV's review of the diff.
- **`chord`** is 2 commits ahead of our merge base, so syncing stays cheap.
- **Projection** is still changing (mirror, rows subtract, in-channel lanes): P stays last.

Next, in order: land §2 items 1, 3 and 6 on `kv/chord-gnss` and run them through a node
cycle; get #1922 merged and move #1881 and #1809; open the `configUpdater` and interface-registry
PRs; then cut GNSS PR 1 (signals).

## 1. Where it stands

| PR | What | State |
|---|---|---|
| #1640 | stage 1: upstream fixes with no GNSS in them | merged 09-08 |
| #1675 | stage 3: per-stream GPU command locks | merged 10-21 |
| #1750 | stage 4: DPDK capture faults stop kotekan cleanly | merged 10-20 |
| #1699, #1713, #1751, #1752, #1800, #1801, #1805-#1808, #1810 | off-plan fixes and features | merged 09-30 .. 11-06 |
| [#1809](https://github.com/kotekan/kotekan/pull/1809) | bufferSend: opt-in `max_pacing_rate_mbps` | open; review asked of André 12-02 |
| [#1881](https://github.com/kotekan/kotekan/pull/1881) | optional NVTX ranges | open; Jim's four changes made 12-02, re-review requested |
| [#1922](https://github.com/kotekan/kotekan/pull/1922) | bladeRF 2.0 producer, int8 input to fftwEngine | open |

**Size.** Against Jim's `chord` (merge base `acdd815bc`) our work is 849 files, +406k lines,
almost all added. Only 279 files are bound for kotekan (C++, CUDA, boost tests, CI configs):

| Group | Files | Lines | Goes up as |
|---|---:|---:|---|
| S signals | 59 | 7.8k | GNSS PR 1 |
| H host core | 19 | 5.5k | GNSS PR 2 |
| G GPU tracking | 127 | 45.8k | GNSS PR 3 |
| P projection | 20 | 7.2k | GNSS PR 4 |
| X generic | 35 | 2.7k | small PRs (§3) |
| D DTV | 7 | 3.7k | separately, later |
| U unused | 2 | 0.2k | removed first |
| K branch-only | 6 | 1.3k | never |

Our edits to files `develop` already has are 39 files and ~1.3k lines, nearly all in X. The
rest of the 406k never goes to kotekan: the broker and its tooling (`python/scripts` 122k,
`scripts/gnss` 37k, `scripts/dtv` 11k), the config generator, calibration data
(`config/*.json`) and our docs. They live in gnss-broker. File-by-file grouping:
`fixtures/upstream_1202/upstream_inventory_1202.md` (outside the repo).

## 2. Prep on our branch first

Each item goes through a normal node cycle on `kv/chord-gnss` before any PR is cut, so the PRs
carry code the array has run.

1. **Signal descriptors (done, `kv/upstream-prep` 5e838f569, not deployed).** Each
   descriptor carries a fixed `SignalId`, its PRN range, and its code function (plus the
   BeiDou-3S one for B2a/B2b/B3I); the 48-branch name dispatch in `gnssChannelizedReplica.cpp`
   and the name-prefix PRN checks are gone. Generators, descriptors, overlays and band plan
   build as `kotekan_gnss_signals`. Equivalent to the old dispatch for all 52 signals,
   PRN -1..2100, with and without BeiDou-3S (identical chips, identical throws). This is the
   11-10 layer-5 design (`kv/pr-gnss-signals`) redone on today's 52 signals.
2. **Legacy per-row REST paths (R3 of the signal-as-index migration).** Not removable yet: on
   12-02 the nodes still served 75-120 requests/s each on them, almost all `set_nav_symbols` from the
   nav-symbol relay (`scripts/gnss/site/nav_symbol_relay.py`), plus `set_trim` (~1/s),
   `set_seeds` (`gnss_bootstrap.py`), `get_status` and `get_spectrum`. Move those callers to the
   per-half paths (`/gnss<g>_inject/<verb>` with `{"chain", "body"}`), confirm
   `kotekan_gnss_rest_legacy_hits_total` stays flat, then drop the paths and the counter.
3. **`GnssN2RecordAssemble`**, the only registered stage no config uses (the fleet runs
   `fold-epl`): remove it with the generator's non-fold path and `--fold-epl`. Every other stage
   is live on the nodes, the gather, the cube archiver or the gx10 bladeRF receiver.
4. **Untangle the group order.** `frameWindowGate` (X) includes G's `gnss::FrameWindowBoard`:
   move the board into the gate. `fftwEngine`/`bladeRFInput` (#1922) include
   `GnssChanMetadata` (H): put the metadata type in its own small PR, or keep `sample_seq` out of
   #1922. `test_gnss_bds3s` (S) drives the replica bank (H): move its two bank cases to H's test.
5. **Site-specific text** in upstream-bound files: dated notes, `#NNN` bug-list numbers, host
   names (DRAO, cx51, gx10), `fixtures/` paths, citations of `docs/CHORD_*` and of the broker's
   python, and comments that state contracts with gnss-broker. About 200 lines across ~80 files;
   done per group as each PR is cut, in AGENTS.md style.
6. Optional: drop `cudaGnssPsiBench` (1.7k lines, a prototype bench nothing runs) and the four
   kernels only it calls.

## 3. Generic PRs (X), before the GNSS stack

Small, no GNSS in them, and G needs most of them:

- #1809 bufferSend pacing (open); then `frame_send_bytes()` (GnssTelemSend) and the
  `end_connect_thread()` stop-race fix, which our branch has and #1809 does not.
- #1881 NVTX (open).
- #1922 bladeRF / int8 fftwEngine (open), with the `GnssChanMetadata` decision above.
- Interface registry: `--interfaces-json`, `/interfaces/<name>`, digests in `/version`.
- `FrameWindowGate`, with a test.
- `restServer::has_callback`.
- GPU process: `gpuCommand::profile_rows`, `cudaProcess` blocking sync, pipeline streams at the
  highest priority.
- Ring buffers: `cudaCopyToRingbuffer` data lag and write cursor; `cudaCopyFromRingbuffer`
  deferred metadata check.
- `test_FrameDescSerialize` whole-archive link.

## 4. The GNSS PRs

Four, in this order, each cut from `develop` and building and testing on its own. All four
add files; none changes behaviour outside GNSS.

1. **Signals (S)**, ~60 files / 8k lines. The code generators (GPS, Galileo, BeiDou incl.
   BeiDou-3S, GLONASS, QZSS and SBAS rows, GuoWang code and data signs), the signal
   descriptors, overlays, band plan and `kotekan_gnss_signals`, with boost tests against
   published chips. Standard C++ only; depends on nothing.
2. **Host core (H)**, ~20 files / 5.5k. `ChannelizedReplicaBank`, the despread result type
   and CPU despread, acquisition definitions and the FFTW engine, seed transport,
   `GnssChanMetadata` and its pool branch, with the tests that check the GPU path's math on
   CPU. Open questions for review: whether the search keeps its CPU fallback, and whether
   `dspPfbPrototype` gives way to develop's `pfbPrototype` (#1752).
3. **GPU tracking path (G)**, ~127 files / 46k. The large one; reviewed in sub-areas:
   kernels; the two-input correlator (`external/n2k_dual`, a clone; `external/n2k` is
   untouched); despread, acquisition and tracking commands; CHORD input, dequantize and search;
   record assembly; coherent combiner; telemetry, gather and fleet trim; the interface
   document; beam dump and cube writer. The gx10 bladeRF receiver's stages (2.4k) can ride with
   #1922 or follow it. If Jim would rather, G splits at record assembly into two PRs.
4. **Projection (P)**, ~20 files / 7k, last. `GnssN2Project`, its math and CUDA kernel, the
   projector record in `N2Accumulate` (record v3 with the noise model), and the CI configs.
   Projection is still changing (nav-bit feed-forward and decoded GuoWang ephemerides from the
   on-site standalone, the MEO geometry fix #249), so it waits until that settles.

**DTV** (`cudaDtvSubtract`, 3.7k) stays out of the GNSS PRs: as its own PR later, after a
neutral kernel file for `launch_beam_eig` (now in the beam-dump kernel), a namespace other than
`gnss_cuda`, a CI config without the beam dump, and the ring-buffer X PR.

## 5. How each PR is cut

1. Bring the files on `kv/chord-gnss` to their upstream form (§2) and run them on the array.
2. Cut a branch from `develop` in its own worktree with exactly the group's files; split the
   shared CMake lists (`lib/stages`, `lib/cuda`, `tests/boost`, `cmake/Options.cmake`).
3. CUDA `-Werror` and CPU-only builds; boost tests; `cpu_batch` and `gpu_batch`;
   `tools/lint.sh` and `tools/cmakelint.sh`; `tools/ci_select_jobs.py` patterns for new GPU
   paths.
4. Our own review before anyone else sees it: KV, plus an independent read of the diff. Then
   open it ready for review, with a description of a few sentences.
5. After it merges, reset `kv/chord-gnss` to the merged files.

## 6. Out of kotekan

The broker, its tests and tooling, the site scripts and the config generator stay in
gnss-broker. kotekan keeps only the CI configs in `config/ci-tests`. The generator
(`config/gen_chord_gnss_config.py`, 5.8k lines, plus 2.9k of tests) gets pared down after the
kotekan PRs are in. The 22k-line `config/gnss/example_chord_gnss_cx51_multi.yaml` is one
generated node config, not the generator, and is stale (it still names `GnssN2RecordAssemble`).

## 7. Open questions

1. GNSS PR 3's size (46k lines): one PR, or two split at record assembly?
2. `n2k_dual`: ship the clone in G, or propose the two-input extension to n2k itself?
3. Standalone CUDA check executables (`cuda_gnss_*_test`) build from `lib/cuda`; upstream may
   want them under `tests/`.
4. The broker acceptance fixtures are 38-100 MB transcripts outside git, so the broker's
   equivalence gate cannot run upstream. This only matters if the broker ever goes up.
