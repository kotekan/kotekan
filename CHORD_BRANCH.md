# chord branch contents

This file exists only on the `chord` branch. It lists how `chord` differs from `develop`. See the "chord branch" section of AGENTS.md for the workflow.

Base: `develop` at `082298040`.

## Open PRs carried in chord

| PR | Branch | Head in chord | In chord since | Head since | Subject |
|---|---|---|---|---|---|
| #1848 | `jbm/n2-switch-per-freq` | `08e06079d` | 2026-11-05 | 2026-12-15 | hdf5N2Write: record fringestop and second-stage RFI switches per frequency |
| #1903 | `jbm/incoherent-search` | `8c8b798a8` | 2026-11-17 | 2026-12-09 | Incoherent-beam pulse search: IncoherentBeamPower and IncoherentBeamSearch |
| #1979 | `jbm/pathfinder-464` | `89744c18d` | 2026-12-01 | 2026-12-02 | Pathfinder kernels for 464 frequencies, with the upchannelization schedule applied to 150 to 1600 MHz. #1979 merged into `eschnett-claude/frb-upchan-fds` (#1976) as `803544608`, not into `develop`; `chord` keeps our regeneration until #1976 merges. The upchan kernels were regenerated with #1987's `upchan.jl` in the merge of `develop` `4396c7942`, and the baseband beamformer kernel with `develop`'s `bb.jl` in the merges of `728e22560` (#2010) and `bd8612a78` (#2013 with #2020: int8 beams, 7 blocks per SM); `verify_baseband_beam_power.j2` has 464 frequencies |
| #2019 | `jbm/bb-fixed-pointing` | `b2356c958` | 2026-12-11 | 2026-12-12 | setBBBeams: a tracking beam can have a fixed pointing (`az_deg`, `el_deg`); choco's tracking job sends them |
| #2022 | `jbm/bb-beam-dump` | `2c1d0aed0` | 2026-12-11 | 2026-12-15 | basebandBeamReadout: a dump request with `beamformed` gives the beams, read from a host ring of the GPU's beams; open requests overlap, a dump is best effort, and the readout waits up to `max_request_ahead_s` for samples ahead of the ring. Output frames have out_buf's size (`bb_dump_samples_per_frame`, 1024 on chord) from a frequency's first sample on, so only its last frame is padded. The PR was rewritten on 2026-12-12: `chord` no longer carries its `basebandDumpBeamformer`; bufferSend reconnects before a frame if the receiver has closed the connection |
| #2024 | `jbm/bb-dump-write` | `2637d9973` | 2026-12-13 | 2026-12-13 | BasebandFileRaw: no wait for each frame to reach the disk, and each file's frames written in groups of up to 512 KiB; a dump of baseband beams was written to cs00 at 3 MB/s. BasebandWriter closes idle files without its lock, keeps the lock file of a file with a failed write, no longer aborts on a write error, and has `frequencies_per_file` (a file for a block of frequencies). Only whole pages are written out after each group, and a file's pages are dropped at close: on NFS a write into a page in flight waited for a COMMIT (~20 MB/s to cs00) |
| #1984 | `jbm/eigen-baseline-mask` | `c31210990` | 2026-12-03 | 2026-12-11 | EigenN2Iter: mask the baselines shorter than `min_baseline_m` (15 m in the pathfinder config) |
| #2037 | `jbm/misc-fixes` | `b76529f6b` | 2026-12-17 | 2026-12-17 | hdf5FileWrite: `compression_level` and `frames_per_flush` (in `chord` as `d0f93d638` since 2026-12-16); `fpga_controller` on the F-engine service's port 8080 (in `chord` as `5c27c03e0` since 2026-11-23); Buffer creates its frames on fewer threads if one cannot be started |
| #1980 | `eschnett-claude/pathfinder-n2-upchannelization-1def99` | `463a5b1d0` (in part) | 2026-12-17 | 2026-12-17 | N2 correlator of upchannelized channels. Not merged: the PR is on #1976 (not in `develop`), whose kernels conflict with ours. Its three N2 commits `cc9127c8a`, `fa3023719`, `96fbb2971` are cherry-picked as `ad7993470`, `df08c5b10`, `387dd856f`; its kernel commits `5a7268672` and `463a5b1d0` are not, so the U = 8 upchannelizer holds 64 coarse channels here, not 96. The binary N2 metadata gains `freq_upchan_factor` and `freq_upchan_index`: senders and receivers must be this build together. Replace with a merge once #1980 is on `develop` |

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
| `d0f93d638` | `config/chord/recv.j2` | recv1 writes the tracking beams at `compression_level` 3, flushed at most every 384 frames (`frames_per_flush`); the two options are in #2037. Directly on `chord` (2026-12-16) |
| `1dfc4b74f` | `config/chord/recv.j2` | `bb_power_buffer` 65536 frames (294912 since): recv1 keeps a tracking beam's frames while `hdf5N2Write` writes its file. Directly on `chord`, no PR to `develop` (2026-12-16) |
| `804ba14b2` | `config/chord/recv.j2` | Longer beam files: 131072 frames for `tracking`, 32768 for `fixed`, 2304 for `pointing`. Directly on `chord`, no PR to `develop` (2026-12-17) |
| `d54f8db98`, `911649fd6` | `config/chord/{telescope,pathfinder}.j2` | Cabling: rows G and H share their boards like the other rows (2026-12-15); the RFI antenna RFIA1 is on C01's inputs (2026-12-16) |
| `887fa057f` and the commit of this row | `config/chord/{upchan_n2,telescope,pathfinder,recv}.j2`, `config/fengine/include/n2k_upchan_pathfinder.j2` | Upchannelized N2 of 1300 to 1500 MHz (`upchan_n2_enabled`, off by default): a second correlator on the X-engines for local channels 368 to 431, U = 8, sent to recv1, which writes `/mnt/cs00/data/kotekan_vis_files/upchan`. The fengine config of #1980 is cut to the same 64 channels |
| the commit of this row | `lib/metadata/chordMetadata.hpp` | `get_freq_upchan_index()` gives 0 for each coarse frequency when the index is unset, as the X-engine capture leaves it; the upchannelizers of #1980's chain read it. For #1980, not yet in a PR |
