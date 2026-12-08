#!/bin/bash
# One GPS L5 pilot through fftwEngine and the CUDA tracker: write 40 frames (0.64 s) of a
# synthetic capture with PRN 3 at +1000 Hz, code phase 2000.25 chips, 60 dB-Hz, replay it with
# the tracker seeded at the same values, and print the E/P/L of frames 10-11.
# usage: sim_l5.sh [SIM_DIR (default /tmp/gnss_sim)]
set -e
H=$(dirname "$(readlink -f "$0")")
S=${1:-/tmp/gnss_sim}
mkdir -p "$S/amp"
rm -f "$S"/amp/*.dump
[ -x "$H/gnss_iqsim" ] || "$H/build.sh"
"$H/gnss_iqsim" "$S/amp/l5_0000000.dump" 40 196608000000 GPS_L5_Q,3,1000,2000.25,60
sed "s#SIM_DIR#$S/amp#g" "$H/sim_track.yaml" > "$S/sim_track.yaml"
"$H/run_sim.sh" "$S/sim_track.yaml" "$S/sim_track.log" /l5_track/set_seeds \
    '[{"prn":3,"doppler_hz":1000.0,"code_phase_chips":2000.25,"ref_hop":0}]'
grep -E "FATAL|ERROR" "$S/sim_track.log" || true
python3 "$H/epl_read.py" "$S/amp/epl_0000000.dump" 4 12 --frames 10:12
