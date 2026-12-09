# chime-fixed-word-5a180a8b

CHIME `fine_decision_v3` bundle with the fixed words of channels 14, 21, 23, 25 and 29 and the channel-37 control. Detect-only: no channel carries `mask_qualification`.

Made with PilotProxy 0017dd7 (core 6.0.0):

```bash
pilot-proxy export-runtime-weight-bundle \
  --receiver-profile configs/receiver_profiles/chime_dtv_fengine.json \
  --detector-core-profile configs/detector_core/pilotproxy_cuda_local_reference_power_ratio.json \
  --weight-coordinate-system post_nyquist_zone_normalization \
  --physical-channel 14 --physical-channel 21 --physical-channel 23 --physical-channel 25 \
  --physical-channel 29 --physical-channel 37 --output-dir exported
pilot-proxy bind-fixed-words --bundle-dir exported --words projects/chime_atsc/fixed_word/words.json \
  --reviewer "Dylan Gormley" \
  --epoch "CHIME fixed words, pilotproxy 0017dd7 projects/chime_atsc/fixed_word (dissertation dd3399da analytic/words.json)" \
  --control-word-q16 76891 --output-dir bound
pilot-proxy validate-runtime-weight-bundle --bundle-dir bound
```

The weights and pilot profiles of these six channels are byte-identical to those of `chime-first-56005bb7` (kotekan#1880). Only the contract (core 6.0.0) and the words differ.

## Words

| Channel | `chime_freq_id` | Word (Q16) | eta | Status | Source |
|---|---|---|---|---|---|
| 14 | 844 | 82768 | 1.2629 | calibrated | word table, row 14 |
| 21 | 736 | 77594 | 1.1840 | calibrated | word table, row 21 |
| 23 | 706 | 76221 | 1.1630 | calibrated | word table, row 23 |
| 25 | 675 | 75541 | 1.1527 | calibrated | word table, row 25 |
| 29 | 614 | 72743 | 1.1100 | calibrated | word table, row 29 |
| 37 | 491 | 76891 | 1.1733 | control | dissertation `words.json`, `measured` row 37 |

- Word table: PilotProxy `projects/chime_atsc/fixed_word/words.json` at 0017dd7 (schema `pilotproxy-fixed-word-v8`, sha256 `a42c763b…d8f7aa`, `table_sha256` `4029be16…28aa81`). `fixed-words --summed-inputs 2048` on the committed inputs rewrites it byte for byte. Its rule and inputs are in PilotProxy `docs/FIXED_WORD.md`.
- The five words equal the `measured` rows of dissertation `data/assembly/analytic/words.json` at dd3399da (sha256 `df59b75a…e625b`). All 23 DTV rows of the two tables agree.
- The five channels are the ones within the 5-year observing budget at their words (`within_budget` in the table; 3.48, 2.25, 2.37, 2.75 and 1.98 years).
- Control word: the same rule applied to channel 37 at the control's own noise, with random-phase coupling (no transmitter). The PilotProxy table has no channel-37 row, so the word is given with `--control-word-q16`. It is recorded, and masks only with `mask_control`.
- `summed_inputs` is 2048, the receiver profile's input count, which the words assume.
- Reviewer: the name `bind-fixed-words` requires. No `--qualify`, so the reviewer is recorded but no channel is qualified.

## Use

Detect-only (test plan C2, C3). Set `dtv_runtime_bundle_dir` to the installed directory. The other 18 DTV channels (15 to 20, 22, 24, 26 to 28, 30 to 36) are not in the bundle. A masked run needs a new bundle bound with `--qualify` and the report of the detect-only run.
