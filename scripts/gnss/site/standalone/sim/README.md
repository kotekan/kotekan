# Tracker replay on a synthetic capture

`sim_l5.sh [SIM_DIR]` builds `gnss_iqsim` if needed (`build.sh`), writes 40 frames of int8 I/Q at
122.88 MSPS holding one GPS L5 pilot (PRN 3, +1000 Hz, code phase 2000.25 chips, 60 dB-Hz) plus
noise, replays them through `sim_track.yaml` (rawFileRead -> fftwEngine -> GnssQuantize44 ->
GnssChordDequantize -> cudaGnssTrack on GPU 0 -> rawFileWrite) with the tracker seeded at the
injected values, and prints PRN 3's E/P/L per record for frames 10-11 (`epl_read.py`). It
refuses to start while another kotekan runs.

On the gx10 (12-08, build-rel of kv/bladerf-gnss) PRN 3 holds dop +1000.00, cp 2000.250, |P|
about 1.45e5 with |E| and |L| about 0.55 of it and equal, argP within +-4 deg, and
|P|/sqrt(E_P) 58-65. A wrong code phase shows as |E| and |L| apart, a wrong carrier as argP
walking.

`gnss_iqsim OUT N_FRAMES SEQ0 signal,prn,dop,cp,cn0[,nh[,bit_periods]] ...` takes any signal in
gnssSignal.hpp, several at once; `sim_track.yaml`'s tracker holds GPS L5 PRNs 3, 10, 24 and 1.
`cpu_affinity` in `sim_track.yaml` is the gx10's.
