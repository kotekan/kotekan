# DTV detector bundles

Each directory is a PilotProxy runtime bundle, named `<purpose>-<first 8 digits of the sha256 of sha256sums.txt>`. `dtv.j2` uses the installed `pathfinder-run1-day1-ef14658c` unless `dtv_runtime_bundle_dir` names another directory. Kotekan reads `fine_decision_v3` bundles only. A bundle is never edited in place, so new words get a new directory. Each new bundle's `README.md` gives the commands that made it and the source of each word. To make one, see `docs/RUNNING_THE_DETECTOR.md` in the [PilotProxy repository](https://github.com/WVURAIL/pilotproxy).

| Bundle | Channels | Use |
|---|---|---|
| `pathfinder-run1-day1-ef14658c` | 18, 24, 29, control 37 | The default. `fine_decision_v3` words set in commissioning from the night frames of the channel-37 control. All three channels are qualified for masking, so `/dtv_mask_enabled` can be on |
| `pathfinder-sweep-ce9872e3` | 18, 24, 29, control 37 | The words of `ef14658c` at the current contract, for the detect-only word sweep and the relay runs. Detect-only: no channel is qualified for masking |
| `pathfinder-p1-sweep-75ba842d` | 18, 24, 29, control 37 | `fine_decision_v3` words from every frame of Pathfinder Runs 1 and 2 by the rule of `ef14658c`, with `summed_inputs`, for the gate test with local decisions (P1b). Channels 18, 24 and 29 are qualified for masking |
