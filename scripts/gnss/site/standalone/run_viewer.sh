#!/bin/bash
B=${GNSS_BLADERF_DIR:-/home/lwlab/gnss/bladerf}
# The GNSS live viewer for the standalone receiver, as CHORD runs it (stack_components.sh,
# viewer): GPS panel only, reading the broker's publisher (publish-port 12060 in
# broker/chains_l5.yaml). Start it after the broker: it reads the chain list once.
# Open http://<gx10>:8080/
cd "$(dirname "$(readlink -f "$0")")/../../../../python/scripts/js_viewer" || exit 1
for i in $(seq 60); do curl -s -m 2 http://127.0.0.1:12060/get_chains | grep -q '"chain"' && break; sleep 2; done
# The site comes from the broker yaml: the self-survey's code residuals are against the
# broker's model site. Obs logs come from run_obs.sh; GuoWang's decode health from gw_nav_table.
Y=${GNSS_SITE_YAML:-$B/broker/chains_l5.yaml}
eval $(python3 -c "
import re; s = open('$Y').read()
print(' '.join('%s=%s' % (k.upper(), re.search(r'\\n    %s: ([-0-9.]+)' % k, s).group(1))
               for k in ('lat', 'lon', 'alt')))")
[ -n "$LAT" ] || { echo "set lat/lon/alt in $Y" >&2; exit 1; }
exec python3 -u livebeam_server.py --no-power-stream --http-port 8080 --ws-port 8539 \
    --kotekan-rest-port 12060 --lat $LAT --lon $LON --alt $ALT --unified \
    --pvt-obs-globs '$B/obs/*_20[0-9]*.jsonl' \
    --decode-health-dir $B/decode_health \
    --gw-table $B/gw/gw_ephem.json \
    --frontend-rest localhost:12048 --frontend-stage bladerf_input
