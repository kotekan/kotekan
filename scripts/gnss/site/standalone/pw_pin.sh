#!/bin/bash
# pw_pin.sh PID CPU...: give each of GnssPwDespread's workers one cpu of its own.
#
# The stage's cpu_affinity is one mask for all its threads, and two workers that wake together
# on one cpu wait for each other. Run once kotekan is up (sa-kotekan's ExecStartPost): waits up
# to 60 s for the threads, then pins the reader and the workers, in thread order, to the cpus
# given. The stage's own thread, which only sends, keeps the mask.
set -u
pid=$1
shift
cpus=("$@")
for _ in $(seq 60); do
    tids=()
    for t in /proc/"$pid"/task/*; do
        [ "$(cat "$t"/comm 2> /dev/null)" = /pw_despread ] && tids+=("$(basename "$t")")
    done
    if [ "${#tids[@]}" -gt "${#cpus[@]}" ]; then
        mapfile -t tids < <(printf '%s\n' "${tids[@]}" | sort -n)
        for i in "${!cpus[@]}"; do
            taskset -pc "${cpus[$i]}" "${tids[$((i + 1))]}" > /dev/null
        done
        exit 0
    fi
    sleep 1
done
echo "pw_pin.sh: no GnssPwDespread workers under pid $pid" >&2
