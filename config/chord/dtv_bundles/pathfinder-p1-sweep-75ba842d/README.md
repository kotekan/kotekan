# pathfinder-p1-sweep-75ba842d

Pathfinder `fine_decision_v3` bundle for channels 18, 24 and 29 and the channel-37 control, for the gate test with local decisions (test plan P1b). Channels 18, 24 and 29 carry `mask_qualification` (reviewer Dylan Gormley, test report `p1_report.json`, sha256 `d77946b3…7089ef`), so `/dtv_mask_enabled` can be switched on. The control carries none, as in `pathfinder-run1-day1-ef14658c`.

Made with PilotProxy 306873e (core 6.0.0):

```bash
pilot-proxy export-runtime-weight-bundle \
  --receiver-profile configs/receiver_profiles/chord_pathfinder_dtv_fengine.json \
  --detector-core-profile configs/detector_core/pilotproxy_cuda_local_reference_power_ratio.json \
  --weight-coordinate-system post_nyquist_zone_normalization \
  --physical-channel 18 --physical-channel 24 --physical-channel 29 --physical-channel 37 \
  --output-dir exported
```

then the words and `summed_inputs` written into `pilot_profiles.json`. `pilot-proxy pathfinder-words` and `pilot-proxy bind-pathfinder-words` (PilotProxy 2148c70) reproduce the words and this bundle byte for byte from the record below; see `docs/RUNNING_THE_DETECTOR.md` in PilotProxy. `pilot-proxy validate-runtime-weight-bundle` passes. The weights are byte-identical to `pathfinder-run1-day1-ef14658c`; the contract is the current one (`pilotproxy_detector_contract_v3`).

## Words

The rule of `pathfinder-run1-day1-ef14658c`, on every frame of Pathfinder Run 1 and Run 2: the 0.99 quantile of the channel-37 control's statistic on the night frames, times `mu0` of the channel over `mu0` of the control, rounded up. Control quantile 94866 over 5,083,375 night frames.

| Channel | `chord_freq_id` | Word (Q16) | eta | Status | `mu0` | Kept, both runs | `summed_inputs` |
|---|---|---|---|---|---|---|---|
| 18 | 2531 | 95453 | 1.4565 | calibrated | 1.0107800 | 21.9% | 109 |
| 24 | 2715 | 94927 | 1.4485 | calibrated | 1.0052059 | 0.0% | 109 |
| 29 | 2869 | 95391 | 1.4556 | calibrated | 1.0101234 | 72.1% | 109 |
| 37 | 3115 | 94866 | 1.4475 | control | 1.0045648 | 99.17% | 109 |

The same rule on Run 1 alone gives a control quantile of 95069, and on Run 2 alone 94198.

Sources:

- Record: `RFIM/Datasets/pathfinder-p1-sweep-2026-12-09/` in the WVURAIL library: `p1/p1_report.json` (sha256 `d77946b3…7089ef`, the check and sweep of each acquisition, and the words), `p1/words/default_words.json` (sha256 `ca982b8e…`), `results.md` and the scripts. These digests and those of the two input-count files are in `source_product_sha256`.
- Run 1 (2026-11-21 02:10 to 2026-11-23 17:54 UTC): the pair `[n_peak, d_rho]` recomputed from the fine powers of the 13 combined acquisitions in `RFIM/Datasets/pathfinder-run1-2026-11-21/combined/`, since Run 1 recorded no `dtv_stat`. The recomputation reproduces all 114,688 recorded pairs of a Run 2 file, and PilotProxy's `fine_stat_v3` on 42,476 sampled Run 1 blocks.
- Run 2 (2026-11-24 01:48 to 2026-11-25 01:48 UTC): the recorded `dtv_stat` of `cx50:/mnt/cs00/data/dtv/acq_20261124_014555_224241326`.
- Night frames: the Sun geometrically below the horizon at latitude 49.3208, longitude -119.6236, the rule of CHIME's 21 cm analyses (CHIME Collaboration 2023, ApJ 947, 16, Sec. III.2.7).
- `mu0`: the `null_power_ratio` of each profile, from the weights.
- `summed_inputs`: the median good-input count per frame over both runs, from the visibilities' bad feed mask on cx50 (PilotProxy `tools/pathfinder_input_counts.py`; range 95 to 114, 2.4% of frames more than 10% from 109). Kotekan warns while the live count differs from it by more than 10%.

Not sourced:

- The 0.99 quantile is a choice, not derived. It is recorded as `null_quantile`.

## Use

For P1b, set `dtv_runtime_bundle_dir` to `/usr/local/etc/kotekan/chord/dtv_bundles/pathfinder-p1-sweep-75ba842d` and `dtv_gate: true` when rendering `pathfinder.j2`. `dtv.j2` still defaults to `pathfinder-run1-day1-ef14658c`.
