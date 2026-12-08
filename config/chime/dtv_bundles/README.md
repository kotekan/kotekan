# DTV detector bundles

Each directory is a PilotProxy runtime bundle, named `<purpose>-<first 8 digits of the sha256 of sha256sums.txt>`. Set `dtv_runtime_bundle_dir` to the absolute path of one directory. A bundle is never edited in place, so new words get a new directory. To make one, see `docs/RUNNING_THE_DETECTOR.md` in the [PilotProxy repository](https://github.com/WVURAIL/pilotproxy).

No CHIME bundle is shipped. A CHIME bundle takes `fine_decision_v3` fixed words (`pilot-proxy bind-fixed-words`); Kotekan reads no other decision version.
