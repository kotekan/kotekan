# chord branch contents

This file exists only on the `chord` branch. It lists how `chord` differs from `develop`. See the "chord branch" section of AGENTS.md for the workflow.

Base: `develop` at `5df58af6b`.

## Open PRs carried in chord

| PR | Branch | Head in chord | In chord since | Head since | Subject |
|---|---|---|---|---|---|
| #1732 | `jbm/eigen-phase-mask` | `dbe6a1008` | 2026-10-03 | 2026-11-05 | EigenMaskedSubspaceSolver: subspace steps on the masked matrix, phase reference |
| #1743 | `jbm/dish_pointings` | `6bba47a3c` | 2026-10-17 | 2026-11-05 | Fringestop only array dishes; require a set pointing |
| #1843 | `jbm/rest-logs` | `076aed9d2` | 2026-11-04 | 2026-11-20 | Serve recent log lines at /logs |
| #1844 | `jbm/n2-truncate` | `b3ddcf97d` | 2026-11-05 | 2026-11-20 | hdf5N2Write: optional weight-based truncation of vis and weights |
| #1847 | `jbm/gpu-ring-graph` | `7b3fc8f2b` | 2026-11-04 | 2026-11-05 | Pipeline graph: GPU rings as host ring nodes, GPU tables, /pipeline_gpu_svg |
| #1848 | `jbm/n2-switch-per-freq` | `31b261c47` | 2026-11-05 | 2026-12-09 | hdf5N2Write: record fringestop and second-stage RFI switches per frequency |
| #1849 | `jbm/n2-gains` | `74abe918b` | 2026-11-05 | 2026-12-11 | bufferGains: buffer posted calibration gains; N2Accumulate records them |
| #1851 | `jbm/async-start` | `56ed1e8aa` | 2026-11-05 | 2026-12-09 | kotekan: start the pipeline on its own thread, report it in /status |
| #1903 | `jbm/incoherent-search` | `8c8b798a8` | 2026-11-17 | 2026-12-09 | Incoherent-beam pulse search: IncoherentBeamPower and IncoherentBeamSearch |
| #1979 | `jbm/pathfinder-464` | `89744c18d` | 2026-12-01 | 2026-12-02 | Pathfinder kernels for 464 frequencies, with the upchannelization schedule applied to 150 to 1600 MHz. #1979 merged into `eschnett-claude/frb-upchan-fds` (#1976) as `803544608`, not into `develop`; `chord` keeps our regeneration until #1976 merges. The upchan kernels were regenerated with #1987's `upchan.jl` in the merge of `develop` `4396c7942`, and the baseband beamformer kernel with `develop`'s `bb.jl` in the merges of `728e22560` (#2010) and `bd8612a78` (#2013 with #2020: int8 beams, 7 blocks per SM); `verify_baseband_beam_power.j2` has 464 frequencies |
| #2018 | `jbm/bb-stokes` | `ffe3b3519` | 2026-12-11 | 2026-12-12 | cudaBasebandBeamPower: four polarization products in place of the summed power; sumBBBeamPower: one frame per beam with its own cadence, truncation and write switch (`/updatable_config/bb_beam_outputs`), `beam_id` in chordMetadata and in its byte format |
| #2019 | `jbm/bb-fixed-pointing` | `b2356c958` | 2026-12-11 | 2026-12-12 | setBBBeams: a tracking beam can have a fixed pointing (`az_deg`, `el_deg`); choco's tracking job sends them |
| #2022 | `jbm/bb-beam-dump` | `1693f1997` | 2026-12-11 | 2026-12-15 | basebandBeamReadout: a dump request with `beamformed` gives the beams, read from a host ring of the GPU's beams; open requests overlap, a dump is best effort, and the readout waits up to `max_request_ahead_s` for samples ahead of the ring. Output frames have out_buf's size (`bb_dump_samples_per_frame`, 1024 on chord) from a frequency's first sample on, so only its last frame is padded. The PR was rewritten on 2026-12-12: `chord` no longer carries its `basebandDumpBeamformer` |
| #2024 | `jbm/bb-dump-write` | `2637d9973` | 2026-12-13 | 2026-12-13 | BasebandFileRaw: no wait for each frame to reach the disk, and each file's frames written in groups of up to 512 KiB; a dump of baseband beams was written to cs00 at 3 MB/s. BasebandWriter closes idle files without its lock, keeps the lock file of a file with a failed write, no longer aborts on a write error, and has `frequencies_per_file` (a file for a block of frequencies). Only whole pages are written out after each group, and a file's pages are dropped at close: on NFS a write into a page in flight waited for a COMMIT (~20 MB/s to cs00) |
| #1995 | `pilotproxy-fixed-word` | `32a4ec69e` | 2026-12-11 | 2026-12-14 | PilotProxy: fixed-word detector (core 6.0.0), DTV gate, relay and bundles (`dtv_gate` and `dtv_relay` off by default; holds #2004 to #2007) |
| #2008 | `n2accumulate-dtv-gate` | `d9d04ae87` | 2026-12-11 | 2026-12-11 | N2Accumulate: optional DTV gate input (its head is in the branch of #1995) |
| #1984 | `jbm/eigen-baseline-mask` | `c31210990` | 2026-12-03 | 2026-12-11 | EigenN2Iter: mask the baselines shorter than `min_baseline_m` (15 m in the pathfinder config) |

The PR branches carry the site config they need, so config/chord in `chord` is `develop` plus these heads.

## Chord-only commits

| Commit | Files | Change |
|---|---|---|
| `12f44fcb5` | `CHORD_BRANCH.md`, `AGENTS.md` | This file and the chord workflow notes |
| `f74eefb93`, the merge of #1970 and the merge of `develop` `728e22560` | `config/chord/{bb,telescope,pathfinder,recv}.j2` | Baseband tracking beams (`bb_enabled`, off by default); site config, not in a PR because it uses #1849's gains buffer. Since the merge of `728e22560`, `bb.j2` has #2010's scale ring buffer; since the merge of #2013, `bb_voltage_scale` 0.33 in place of `bb_gain`; since the merge of #2018, the power buffers are int16 with the `PP` axis; since the merge of `jbm/bb-beam-output`, `sumBBBeamPower` in place of the `/bb_write_enabled` switch, and recv1 takes int32 frames of one beam; since 2026-12-12, a dump request with `beamformed` gives the beams, written by `recv_baseband.j2` under `beams/triggered`: `cudaOutputData` copies the GPU's beams to `host_bb_beams_buffer_<n>` (480 frames, 20 s, in hugepages taken from the baseband ring, which is 1410 frames with the beams) and `basebandBeamReadout` reads the dumps from it; since 2026-12-13, `write_baseband_beams` writes one file per event (`frequencies_per_file: 8192`) |
| `004bcbd8d` | `config/chord/{bb,telescope,pathfinder,recv}.j2` | recv1 writes the beam products below `/mnt/cs00/data/beams` (`incoherent_search`, `tracking`, `fixed`, `pointing`); a second `sumBBBeamPower` with `/updatable_config/bb_fixed_outputs` sends the beams with a fixed pointing to their own port and directory |
| `4025c240f` | `config/chord/{telescope,pathfinder,bb,dtv,incoherent}.j2` | The X-engines send to recv1 and the baseband receiver at their 25 GbE data-network addresses (`recv_ip` 10.225.0.51, `baseband_recv_ip` 10.225.0.49 in `telescope.j2`) |
| `7ea202789` | `config/chord/{pathfinder,recv}.j2` | N2AutoSpectrum reads the subset N2; the X-engines no longer send the full N2 |
| `5d4dfe65a` | `config/chord/recv.j2` | `join_timeout` 300 s on `hdf5_N2_write_subset`, which finalizes its open file on exit (~115 s) |
| `838828e36` | `lib/stages/N2AutoSpectrum.{cpp,hpp}`, `tests/boost/test_N2AutoSpectrum.cpp` | N2AutoSpectrum leaves the Missing elements' columns NaN for a DishInputs input; chord-only by choice, no PR to `develop` |
