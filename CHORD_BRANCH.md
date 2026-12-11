# chord branch contents

This file exists only on the `chord` branch. It lists how `chord` differs from `develop`. See the "chord branch" section of AGENTS.md for the workflow.

Base: `develop` at `41eb1bca1`.

## Open PRs carried in chord

| PR | Branch | Head in chord | In chord since | Head since | Subject |
|---|---|---|---|---|---|
| #1732 | `jbm/eigen-phase-mask` | `dbe6a1008` | 2026-10-03 | 2026-11-05 | EigenMaskedSubspaceSolver: subspace steps on the masked matrix, phase reference |
| #1743 | `jbm/dish_pointings` | `6bba47a3c` | 2026-10-17 | 2026-11-05 | Fringestop only array dishes; require a set pointing |
| #1843 | `jbm/rest-logs` | `076aed9d2` | 2026-11-04 | 2026-11-20 | Serve recent log lines at /logs |
| #1844 | `jbm/n2-truncate` | `b3ddcf97d` | 2026-11-05 | 2026-11-20 | hdf5N2Write: optional weight-based truncation of vis and weights |
| #1847 | `jbm/gpu-ring-graph` | `7b3fc8f2b` | 2026-11-04 | 2026-11-05 | Pipeline graph: GPU rings as host ring nodes, GPU tables, /pipeline_gpu_svg |
| #1848 | `jbm/n2-switch-per-freq` | `31b261c47` | 2026-11-05 | 2026-12-09 | hdf5N2Write: record fringestop and second-stage RFI switches per frequency |
| #1849 | `jbm/n2-gains` | `0f6ce14b4` | 2026-11-05 | 2026-12-01 | bufferGains: buffer posted calibration gains; N2Accumulate records them |
| #1851 | `jbm/async-start` | `56ed1e8aa` | 2026-11-05 | 2026-12-09 | kotekan: start the pipeline on its own thread, report it in /status |
| #1903 | `jbm/incoherent-search` | `05775d56c` | 2026-11-17 | 2026-12-09 | Incoherent-beam pulse search: IncoherentBeamPower and IncoherentBeamSearch |
| #1979 | `jbm/pathfinder-464` | `89744c18d` | 2026-12-01 | 2026-12-02 | Pathfinder kernels for 464 frequencies, with the upchannelization schedule applied to 150 to 1600 MHz. #1979 merged into `eschnett-claude/frb-upchan-fds` (#1976) as `803544608`, not into `develop`; `chord` keeps our regeneration until #1976 merges. The upchan kernels were regenerated with #1987's `upchan.jl` in the merge of `develop` `4396c7942`, and the baseband beamformer kernel with `develop`'s `bb.jl` (#2010) in the merge of `728e22560`; `verify_baseband_beam_power.j2` has 464 frequencies |
| #2013 | `jbm/bb-int8` | `ec19abea1` | 2026-12-11 | 2026-12-11 | bb.jl: int8 baseband beams for the chord and pathfinder setups; `bb_voltage_scale` in calcBBPhase. The pathfinder kernel is regenerated at 464 frequencies in the merge |
| #2018 | `jbm/bb-stokes` | `92eebd8a7` | 2026-12-11 | 2026-12-11 | cudaBasebandBeamPower: four polarization products in place of the summed power (on top of #2013) |
| #2019 | `jbm/bb-fixed-pointing` | `638ea8f5d` | 2026-12-11 | 2026-12-11 | setBBBeams: a tracking beam can have a fixed pointing (`az_deg`, `el_deg`); choco's tracking job sends them |
| #2022 | `jbm/bb-beam-dump` | `8a7bf9bc8` | 2026-12-11 | 2026-12-11 | basebandDumpBeamformer: a dump request with `beamformed` gives the beams, formed on the CPU with the phases of the time (on top of #2013); not in the site config yet |
| #1984 | `jbm/eigen-baseline-mask` | `dda4452cd` | 2026-12-03 | 2026-12-03 | EigenN2Iter: mask the baselines shorter than `min_baseline_m` (15 m in the pathfinder config) |

The PR branches carry the site config they need, so config/chord in `chord` is `develop` plus these heads.

## Chord-only commits

| Commit | Files | Change |
|---|---|---|
| `12f44fcb5` | `CHORD_BRANCH.md`, `AGENTS.md` | This file and the chord workflow notes |
| `f74eefb93`, the merge of #1970 and the merge of `develop` `728e22560` | `config/chord/{bb,telescope,pathfinder,recv}.j2` | Baseband tracking beams (`bb_enabled`, off by default); site config, not in a PR because it uses #1849's gains buffer. Since the merge of `728e22560`, `bb.j2` has #2010's scale ring buffer; since the merge of #2013, `bb_voltage_scale` 0.33 in place of `bb_gain`; since the merge of #2018, the power buffers are int16 with the `PP` axis |
| `7ea202789` | `config/chord/{pathfinder,recv}.j2` | N2AutoSpectrum reads the subset N2; the X-engines no longer send the full N2 |
| `838828e36` | `lib/stages/N2AutoSpectrum.{cpp,hpp}`, `tests/boost/test_N2AutoSpectrum.cpp` | N2AutoSpectrum leaves the Missing elements' columns NaN for a DishInputs input; chord-only by choice, no PR to `develop` |
