# chime-fixed-word-03c20ced

CHIME `fine_decision_v3` bundle with the fixed words of channels 14, 16, 21, 23, 25 and 29 and the channel-37 control. Detect-only: no channel carries `mask_qualification`.

Made with PilotProxy 7ed8c7a (core 6.0.0):

```bash
pilotproxy export-runtime-weight-bundle \
  --receiver-profile configs/receiver_profiles/chime_dtv_fengine.json \
  --detector-core-profile configs/detector_core/pilotproxy_cuda_local_reference_power_ratio.json \
  --weight-coordinate-system post_nyquist_zone_normalization \
  --physical-channel 14 --physical-channel 16 --physical-channel 21 --physical-channel 23 \
  --physical-channel 25 --physical-channel 29 --physical-channel 37 --output-dir exported
pilotproxy bind-fixed-words --bundle-dir exported --words projects/chime_atsc/fixed_word/words.json \
  --reviewer "Dylan Gormley" \
  --epoch "CHIME fixed words, pilotproxy 7ed8c7a projects/chime_atsc/fixed_word (dissertation 481b2e09 analytic/words.json)" \
  --control-word-q16 76862 --output-dir bound
pilotproxy validate-runtime-weight-bundle --bundle-dir bound
```

Against the bundle added in kotekan#1880 (`chime-first-56005bb7`, 24 channels):

- Weights: the seven coefficient banks are byte-identical to that bundle's banks of the same channels. `weights.bin` holds only these seven, so it is a different file.
- Pilot profiles: all seven profile records differ. Each has the `fine_decision_v3` `fine_calibration` with its fixed word in place of the `fine_decision_v1` one, and no `positive_excess_half_threshold_num`/`_den`. Channels 16, 21, 23, 25, 29 and 37 also have a new `weight_bank_index` and `weight_bank_offset_bytes` (768, 2688, 3456, 4224, 5760, 8832 to 384, 768, 1152, 1536, 1920, 2304); channel 14 stays at offset 0.
- The contract is core 6.0.0.

## Words

| Channel | `chime_freq_id` | Word (Q16) | eta | Status | Source |
|---|---|---|---|---|---|
| 14 | 844 | 83349 | 1.2718 | calibrated | word table, row 14 |
| 16 | 813 | 82627 | 1.2608 | calibrated | word table, row 16 |
| 21 | 736 | 77162 | 1.1774 | calibrated | word table, row 21 |
| 23 | 706 | 76026 | 1.1601 | calibrated | word table, row 23 |
| 25 | 675 | 75483 | 1.1518 | calibrated | word table, row 25 |
| 29 | 614 | 75723 | 1.1554 | calibrated | word table, row 29 |
| 37 | 491 | 76862 | 1.1728 | control | dissertation `words.json`, `measured` row 37 |

- Word table: PilotProxy `projects/chime_atsc/fixed_word/words.json` at 7ed8c7a (schema `pilotproxy-fixed-word-v10`, sha256 `eb19b29c…8cb446`, `table_sha256` `a87a7e1c…501df7`). `fixed-words --summed-inputs 2048` on the committed inputs rewrites it byte for byte. Its rule and inputs are in PilotProxy `docs/FIXED_WORD.md`.
- The words take the pilot passband factor as the detector reads the pilot: the tone gain of the channelizer model at the measured pilot line, times the response of the stored four-bit target weight, less the pilot's leak into the reference, over the noise gain of the recorded control spectrum.
- The six words equal the `measured` rows of dissertation `data/assembly/analytic/words.json` at 481b2e09 (sha256 `d23f1481…8f9463`). All 23 DTV rows of the two tables agree.
- The six channels are the ones within the 5-year observing budget at their words (`within_budget` in the table; 3.41, 2.47, 2.29, 2.38, 2.76 and 1.71 years).
- Control word: the same rule applied to channel 37 at the control's own noise, with random-phase coupling (no transmitter). The PilotProxy table has no channel-37 row, so the word is given with `--control-word-q16`. It is recorded, and masks only with `mask_control`.
- `summed_inputs` is 2048, the receiver profile's input count, which the words assume.
- Reviewer: the name `bind-fixed-words` requires. Without `--qualify` it is not written into any bundle file: `pilot_profiles.json` carries the reviewer only inside a channel's `mask_qualification` record, which this bundle has none of. The reviewer of this bundle is kept only in the command above.

## Use

Detect-only. Set `dtv_runtime_bundle_dir` to the installed directory. The other 17 DTV channels (15, 17 to 20, 22, 24, 26 to 28, 30 to 36) are not in the bundle. A masked run needs a new bundle bound with `--qualify` and the report of the detect-only run.
