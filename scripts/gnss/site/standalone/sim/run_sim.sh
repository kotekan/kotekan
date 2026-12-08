#!/bin/bash
# Replay a synthetic capture: start kotekan on CONFIG, post SEEDS_JSON to ENDPOINT as soon as
# the REST server answers, and wait for the replay to end.
# usage: run_sim.sh CONFIG LOG ENDPOINT SEEDS_JSON   (kotekan from $KOTEKAN, else build-rel)
K=${KOTEKAN:-$(dirname "$(readlink -f "$0")")/../../../../../build-rel/kotekan/kotekan}
pgrep -x kotekan > /dev/null && { echo "kotekan is already running; stop it first" >&2; exit 1; }
$K -c "$1" > "$2" 2>&1 &
for i in $(seq 1 100); do
    curl -s -m 1 -X POST -H 'Content-Type: application/json' -d "$4" "localhost:12048$3" \
        -o /dev/null -w "%{http_code}" 2> /dev/null | grep -q 200 && break
    sleep 0.05
done
wait
