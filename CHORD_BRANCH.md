# chord branch contents

This file exists only on the `chord` branch. It lists how `chord` differs from `develop`. See the "chord branch" section of AGENTS.md for the workflow.

Base: `develop` at `b4a01af38` (#1926).

## Open PRs carried in chord

| PR | Branch | Head in chord | In chord since | Head since | Subject |
|---|---|---|---|---|---|
| #1732 | `jbm/eigen-phase-mask` | `dbe6a1008` | 2026-10-03 | 2026-11-05 | EigenMaskedSubspaceSolver: subspace steps on the masked matrix, phase reference |
| #1743 | `jbm/dish_pointings` | `6bba47a3c` | 2026-10-17 | 2026-11-05 | Fringestop only array dishes; require a set pointing |
| #1843 | `jbm/rest-logs` | `076aed9d2` | 2026-11-04 | 2026-11-20 | Serve recent log lines at /logs |
| #1844 | `jbm/n2-truncate` | `b3ddcf97d` | 2026-11-05 | 2026-11-20 | hdf5N2Write: optional weight-based truncation of vis and weights |
| #1847 | `jbm/gpu-ring-graph` | `7b3fc8f2b` | 2026-11-04 | 2026-11-05 | Pipeline graph: GPU rings as host ring nodes, GPU tables, /pipeline_gpu_svg |
| #1848 | `jbm/n2-switch-per-freq` | `9d6821aeb` | 2026-11-05 | 2026-11-05 | hdf5N2Write: record fringestop and second-stage RFI switches per frequency |
| #1849 | `jbm/n2-gains` | `0f6ce14b4` | 2026-11-05 | 2026-12-01 | bufferGains: buffer posted calibration gains; N2Accumulate records them |
| #1851 | `jbm/async-start` | `944510918` | 2026-11-05 | 2026-11-06 | kotekan: start the pipeline on its own thread, report it in /status |
| #1903 | `jbm/incoherent-search` | `5510aebd4` | 2026-11-17 | 2026-11-30 | Incoherent-beam pulse search: IncoherentBeamPower and IncoherentBeamSearch |
| #1938 | `eschnett-claude/baseband-beamformer-shared-memory-bff285` | `751d949a0` | 2026-12-01 | 2026-12-02 | Baseband beamformer: 32-bit sums, output scaled by a multiplier (`bb_scale`); merged into `develop` as `c6d1653ca` |
| #1954 | `ar/chord_baseband_dump` | `6c52f116d` | 2026-12-03 | 2026-12-03 | Triggered baseband dumps on the pathfinder: 69 s ring in `host_voltage_buffer`, `recv_baseband.j2` for the receiver on the baseband VM |
| #1970 | `jbm/bb-beams` | `5449abda9` | 2026-12-01 | 2026-12-03 | Tracking beams: gain weights in calcBBPhase, updatable pointings and their record in setBBBeams, cudaBasebandBeamPower. The head's code, without its merge of `develop` `2522bf86a`: `53fe45f39`, `fa737a8ae` and `5449abda9` (the sign of the phases follows the Nyquist zone) are cherry-picked |
| #1979 | `jbm/pathfinder-464` | `89744c18d` | 2026-12-01 | 2026-12-02 | Pathfinder kernels for 464 frequencies, with the upchannelization schedule applied to 150 to 1600 MHz. Not #1979's head: `chord` keeps our regeneration until #1979 merges into `develop` |
| #1983 | `jbm/n2accumulate-skipped-fraction` | `4fbf08f64` | 2026-12-03 | 2026-12-03 | N2Accumulate: report skipped_frames as a fraction (ports #1982 from `chime/upgrade`) |
| #1984 | `jbm/eigen-baseline-mask` | `dda4452cd` | 2026-12-03 | 2026-12-03 | EigenN2Iter: mask the baselines shorter than `min_baseline_m` (15 m in the pathfinder config) |

The PR branches carry the site config they need, so config/chord in `chord` is `develop` plus these heads.

## Chord-only commits

| Commit | Files | Change |
|---|---|---|
| `12f44fcb5` | `CHORD_BRANCH.md`, `AGENTS.md` | This file and the chord workflow notes |
| `f74eefb93` and the merge of #1970 | `config/chord/{bb,telescope,pathfinder,recv}.j2` | Baseband tracking beams (`bb_enabled`, off by default); site config, not in a PR because it uses #1849's gains buffer |
| `7ea202789` | `config/chord/{pathfinder,recv}.j2` | N2AutoSpectrum reads the subset N2; the X-engines no longer send the full N2 |
| `838828e36` | `lib/stages/N2AutoSpectrum.{cpp,hpp}`, `tests/boost/test_N2AutoSpectrum.cpp` | N2AutoSpectrum leaves the Missing elements' columns NaN for a DishInputs input; chord-only by choice, no PR to `develop` |
