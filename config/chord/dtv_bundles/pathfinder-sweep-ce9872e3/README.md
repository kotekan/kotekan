# pathfinder-sweep-ce9872e3

Pathfinder `fine_decision_v3` bundle for channels 18, 24 and 29 and the channel-37 control, for the detect-only word sweep (test plan P1) and the relay runs in shadow mode (P2). Detect-only: no channel carries `mask_qualification`, so `/dtv_mask_enabled` cannot be switched on with it.

No BAO forecast applies to the Pathfinder, so PilotProxy has no fixed word for it, and `bind-fixed-words` refuses a CHIME word table on the Pathfinder receiver. P1 records the pair `[n_peak, d_rho]` of every frame and chooses words offline, so the words here change only the recorded `dtv_mask` and the live check, not the sweep.

Made with PilotProxy 0017dd7 (core 6.0.0):

```bash
pilot-proxy export-runtime-weight-bundle \
  --receiver-profile configs/receiver_profiles/chord_pathfinder_dtv_fengine.json \
  --detector-core-profile configs/detector_core/pilotproxy_cuda_local_reference_power_ratio.json \
  --weight-coordinate-system post_nyquist_zone_normalization \
  --physical-channel 18 --physical-channel 24 --physical-channel 29 --physical-channel 37 \
  --output-dir exported
```

The words were then written into `pilot_profiles.json` by a short script that calls PilotProxy's `_write_sha256sums` and `validate_runtime_weight_bundle`, since no PilotProxy command binds a Pathfinder word. `pilot-proxy validate-runtime-weight-bundle` passes. The weights are byte-identical to `pathfinder-run1-day1-ef14658c`. The contract is the current one (`pilotproxy_detector_contract_v3`); `ef14658c` carries v2.

## Words

The words of `pathfinder-run1-day1-ef14658c` (kotekan#1932), by the same rule: the 0.99 quantile of the channel-37 control's statistic on the night frames of Pathfinder Run 1, times `mu0` of the channel over `mu0` of the control, rounded up.

| Channel | `chord_freq_id` | Word (Q16) | eta | Status | `mu0` |
|---|---|---|---|---|---|
| 18 | 2531 | 95591 | 1.4586 | calibrated | 1.0107800 |
| 24 | 2715 | 95064 | 1.4506 | calibrated | 1.0052059 |
| 29 | 2869 | 95529 | 1.4577 | calibrated | 1.0101234 |
| 37 | 3115 | 95003 | 1.4496 | control | 1.0045648 |

Sources:

- Control quantile 95003 and the per-channel words: Run 1 record `RFIM/Datasets/pathfinder-run1-2026-11-21/analysis/run1-sidereal-2026-11-23/23.93h/` in the WVURAIL library, `bundle.report.json` (sha256 `8a24864d…f4b053`, `control_quantile_q16`, `default_word_rule`, `channels.*.word_q16`) and `calibrate.json` (sha256 `70e0f15d…9500b1`, the plan with the captures and the epoch). Both digests are in `source_product_sha256`.
- Night frames: the Sun geometrically below the horizon at the site, latitude 49.3208, longitude -119.6236 (`calibrate.json`), the rule of CHIME's 21 cm analyses (CHIME Collaboration 2023, ApJ 947, 16, Sec. III.2.7; PilotProxy cb3a5f3 `sun.py`).
- `mu0`: the `null_power_ratio` of each profile, from the weights. The bundle's values equal the report's.
- Data: 23.93 h (one sidereal day) of Run 1, whose epoch is 2026-11-21 02:10 to 2026-11-23 17:54 UTC; PilotProxy cb3a5f3.

Not sourced:

- The 0.99 quantile is a choice of the Run 1 calibration, not derived. It is recorded as `null_quantile`.
- The words hold for the inputs live in Run 1, which the record does not count. No `summed_inputs` is recorded, so Kotekan does not warn on a change of the input count.

## Use

Set `dtv_runtime_bundle_dir` to `/usr/local/etc/kotekan/chord/dtv_bundles/pathfinder-sweep-ce9872e3` when rendering `pathfinder.j2`. `dtv.j2` still defaults to `pathfinder-run1-day1-ef14658c`.
