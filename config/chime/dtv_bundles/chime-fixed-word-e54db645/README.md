# chime-fixed-word-e54db645

CHIME `fine_decision_v3` bundle with the fixed words of channels 14, 16, 21, 23, 25 and 29 and the channel-37 control. Detect-only: no channel carries `mask_qualification`.

Made with PilotProxy b94ecb0 (core 6.0.0):

```bash
pilot-proxy export-runtime-weight-bundle \
  --receiver-profile configs/receiver_profiles/chime_dtv_fengine.json \
  --detector-core-profile configs/detector_core/pilotproxy_cuda_local_reference_power_ratio.json \
  --weight-coordinate-system post_nyquist_zone_normalization \
  --physical-channel 14 --physical-channel 16 --physical-channel 21 --physical-channel 23 \
  --physical-channel 25 --physical-channel 29 --physical-channel 37 --output-dir exported
pilot-proxy bind-fixed-words --bundle-dir exported --words projects/chime_atsc/fixed_word/words.json \
  --reviewer "Dylan Gormley" \
  --epoch "CHIME fixed words, pilotproxy b94ecb0 projects/chime_atsc/fixed_word (dissertation 133ebb25 analytic/words.json)" \
  --control-word-q16 77024 --output-dir bound
pilot-proxy validate-runtime-weight-bundle --bundle-dir bound
```

Against the bundle added in kotekan#1880 (`chime-first-56005bb7`, 24 channels):

- Weights: the seven coefficient banks are byte-identical to that bundle's banks of the same channels. `weights.bin` holds only these seven, so it is a different file.
- Pilot profiles: all seven profile records differ. Each has the `fine_decision_v3` `fine_calibration` with its fixed word in place of the `fine_decision_v1` one, and no `positive_excess_half_threshold_num`/`_den`. Channels 16, 21, 23, 25, 29 and 37 also have a new `weight_bank_index` and `weight_bank_offset_bytes` (768, 2688, 3456, 4224, 5760, 8832 to 384, 768, 1152, 1536, 1920, 2304); channel 14 stays at offset 0.
- The contract is core 6.0.0.

## Words

| Channel | `chime_freq_id` | Word (Q16) | eta | Status | Source |
|---|---|---|---|---|---|
| 14 | 844 | 83422 | 1.2729 | calibrated | word table, row 14 |
| 16 | 813 | 82837 | 1.2640 | calibrated | word table, row 16 |
| 21 | 736 | 77581 | 1.1838 | calibrated | word table, row 21 |
| 23 | 706 | 76140 | 1.1618 | calibrated | word table, row 23 |
| 25 | 675 | 75524 | 1.1524 | calibrated | word table, row 25 |
| 29 | 614 | 76029 | 1.1601 | calibrated | word table, row 29 |
| 37 | 491 | 77024 | 1.1753 | control | dissertation `words.json`, `measured` row 37 |

- Word table: PilotProxy `projects/chime_atsc/fixed_word/words.json` at b94ecb0 (schema `pilotproxy-fixed-word-v10`, sha256 `aed7a1b2…b78b88`, `table_sha256` `9f9f8aec…02cfb0`). `fixed-words --summed-inputs 2048` on the committed inputs rewrites it byte for byte. Its rule and inputs are in PilotProxy `docs/FIXED_WORD.md`.
- The six words equal the `measured` rows of dissertation `data/assembly/analytic/words.json` at 133ebb25 (sha256 `d96c4883…67f548`). All 23 DTV rows of the two tables agree.
- The six channels are the ones within the 5-year observing budget at their words (`within_budget` in the table; 3.40, 2.46, 2.25, 2.38, 2.75 and 1.69 years).
- Control word: the same rule applied to channel 37 at the control's own noise, with random-phase coupling (no transmitter). The PilotProxy table has no channel-37 row, so the word is given with `--control-word-q16`. It is recorded, and masks only with `mask_control`.
- `summed_inputs` is 2048, the receiver profile's input count, which the words assume.
- Reviewer: the name `bind-fixed-words` requires. Without `--qualify` it is not written into any bundle file: `pilot_profiles.json` carries the reviewer only inside a channel's `mask_qualification` record, which this bundle has none of. The reviewer of this bundle is kept only in the command above.

## Use

Detect-only. Set `dtv_runtime_bundle_dir` to the installed directory. The other 17 DTV channels (15, 17 to 20, 22, 24, 26 to 28, 30 to 36) are not in the bundle. A masked run needs a new bundle bound with `--qualify` and the report of the detect-only run.
