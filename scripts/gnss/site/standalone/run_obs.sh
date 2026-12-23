#!/bin/bash
B=${GNSS_BLADERF_DIR:-/home/lwlab/gnss/bladerf}
# Start a gnss_observables.py writer per chain, for the viewer's position self-survey
# (run_viewer.sh --pvt-obs-globs). The site comes from the broker yaml, since the code residuals
# are against the broker's model site. Logs go to obs/<chain>_<UTC date>.jsonl. A chain's
# residuals measure range only while its code loop holds the replica on the peak: E5a and B2a
# have since fit-hist-len 40 (before it their DLL held, and their residuals only returned the
# model's site). GuoWang's writer takes its geometry from the broker's table, from the
# decoded-ephemeris arcs only.
# Stop them with: pkill -f "^python3 -u gnss_observables.py"
cd "$(dirname "$(readlink -f "$0")")/../../../../python/scripts/gnss" || exit 1
Y=${GNSS_SITE_YAML:-$B/broker/chains_l5.yaml}
eval $(python3 -c "
import re; s = open('$Y').read()
print(' '.join('%s=%s' % (k.upper(), re.search(r'\n    %s: ([-0-9.]+)' % k, s).group(1))
               for k in ('lat', 'lon', 'alt')))")
[ -n "$LAT" ] || { echo "set lat/lon/alt in $Y" >&2; exit 1; }
O=$B/obs
mkdir -p $O
for c in gps_l5:G gal_e5a:E bds_b2a:C qzss_l5:J; do
    chain=${c%:*}
    nohup python3 -u gnss_observables.py --url http://127.0.0.1:12060 --combiner $chain \
        --search $chain --sys ${c#*:} --band $chain --carrier-hz 1176450000 \
        --chip-rate-hz 10230000 --code-length 10230 --lat $LAT --lon $LON --alt $ALT \
        --frame0-url http://localhost:12048 --samples-per-hop 64 --sample-rate-hz 122.88e6 \
        --out "$O/${chain}_%Y%m%d.jsonl" >> $O/$chain.log 2>&1 &
done
# chain:sys:carrier:chip rate:code length.
for c in gps_l2c:G:1227600000:511500:10230 qzss_l2c:J:1227600000:511500:10230 \
         bds_b3i:C:1268520000:10230000:10230 \
         gal_e6:E:1278750000:5115000:5115 \
         gal_e5b:E:1207140000:10230000:10230 bds_b2b:C:1207140000:10230000:10230 \
         sbas_l5:S:1176450000:10230000:10230; do
    IFS=: read chain sys fc chip len <<< "$c"
    nohup python3 -u gnss_observables.py --url http://127.0.0.1:12060 --combiner $chain \
        --search $chain --sys $sys --band $chain --carrier-hz $fc \
        --chip-rate-hz $chip --code-length $len --lat $LAT --lon $LON --alt $ALT \
        --frame0-url http://localhost:12048 --samples-per-hop 64 --sample-rate-hz 122.88e6 \
        --out "$O/${chain}_%Y%m%d.jsonl" >> $O/$chain.log 2>&1 &
done
# GLONASS: L2OF and L2P are FDMA (each satellite at the band + k * 437.5 kHz, k from its
# broadcast record), L3OC and L2OC are CDMA.
for c in glo_l2of:1246000000:511000:511:437500 glo_l2p:1246000000:5110000:5110:437500 \
         glo_l3oc:1202025000:10230000:10230:0 glo_l2oc:1248060000:2046000:40920:0; do
    IFS=: read chain fc chip len fdma <<< "$c"
    nohup python3 -u gnss_observables.py --url http://127.0.0.1:12060 --combiner $chain \
        --search $chain --sys R --band $chain --carrier-hz $fc --fdma-spacing-hz $fdma \
        --chip-rate-hz $chip --code-length $len --lat $LAT --lon $LON --alt $ALT \
        --frame0-url http://localhost:12048 --samples-per-hop 64 --sample-rate-hz 122.88e6 \
        --out "$O/${chain}_%Y%m%d.jsonl" >> $O/$chain.log 2>&1 &
done
nohup python3 -u gnss_observables.py --url http://127.0.0.1:12060 --combiner gw_1202 \
    --search gw_1202 --sys W --band gw_1202 --carrier-hz 1202025000 --chip-rate-hz 2046000 \
    --code-length 2046 --lat $LAT --lon $LON --alt $ALT --frame0-url http://localhost:12048 \
    --samples-per-hop 64 --sample-rate-hz 122.88e6 \
    --gw-table $B/gw/gw_ephem.json \
    --out "$O/gw_1202_%Y%m%d.jsonl" >> $O/gw_1202.log 2>&1 &
# CentiSpace-1 (cs_1176, constellation X): GuoWang's form, on its own TLE table (bladerf/cs).
nohup python3 -u gnss_observables.py --url http://127.0.0.1:12060 --combiner cs_1176 \
    --search cs_1176 --sys X --band cs_1176 --carrier-hz 1176450000 --chip-rate-hz 2046000 \
    --code-length 2046 --lat $LAT --lon $LON --alt $ALT --frame0-url http://localhost:12048 \
    --samples-per-hop 64 --sample-rate-hz 122.88e6 \
    --gw-table $B/cs/cs_ephem.json \
    --out "$O/cs_1176_%Y%m%d.jsonl" >> $O/cs_1176.log 2>&1 &

# Stay as the caller's process (gnss-obs.service runs this script): exit when any logger does,
# so systemd restarts the set.
wait -n
exit 1
