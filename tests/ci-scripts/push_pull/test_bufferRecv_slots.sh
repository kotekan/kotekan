#!/usr/bin/env bash

# Runs one bufferRecv with three slot buffers (bufs) and senders that all use
# the same config, and checks that:
#   - three senders each get a slot, and frames reach all three slots;
#   - a fourth sender is refused while the three are connected;
#   - a sender that is stopped and restarted gets its slot back and frames flow.
#
# Usage: test_bufferRecv_slots.sh [kotekan_binary]
# Without an argument the binary is taken from <repo>/${KOTEKAN_BUILD_DIRNAME:-build}.

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
KOTEKAN_EXECUTABLE="${1:-${SCRIPT_DIR}/../../../${KOTEKAN_BUILD_DIRNAME:-build}/kotekan/kotekan}"
if [ ! -x "${KOTEKAN_EXECUTABLE}" ]; then
    echo "kotekan executable not found: ${KOTEKAN_EXECUTABLE}"
    exit 1
fi
KOTEKAN_EXECUTABLE="$(realpath "${KOTEKAN_EXECUTABLE}")"

WORK_DIR="${TMPDIR:-/tmp}/kotekan-${USER}/bufferRecv_slots"
rm -rf "${WORK_DIR}"
mkdir -p "${WORK_DIR}"
cd "${WORK_DIR}" || exit 1

RECV_LOG="${WORK_DIR}/recv.log"
ERROR=0

# start_sender <n> <log>: launch sender <n> (REST port 1937<n>); sets SENDER_PID[n].
declare -A SENDER_PID
start_sender() {
    "${KOTEKAN_EXECUTABLE}" -c "${SCRIPT_DIR}/test_bufferRecv_slots_send.yaml" \
        -b 127.0.0.1:1937$1 > "$2" 2>&1 &
    SENDER_PID[$1]=$!
}

# stop_instance <label> <pid> <log>: stop one instance and report a non-zero exit.
stop_instance() {
    kill $2
    wait $2
    local status=$?
    if [ $status -ne 0 ]; then
        echo "kotekan instance $1 exited with status $status. Log follows:"
        cat "$3"
        ERROR=1
    fi
}

# frames <k>: frames received so far into slot k.
frames() {
    grep -c "into frame: slot_buffer_$1\[" "${RECV_LOG}"
}

# check_flowing <label>: every slot gets new frames within a few seconds.
check_flowing() {
    local before=() k
    for k in 0 1 2; do before[$k]=$(frames $k); done
    sleep 3
    for k in 0 1 2; do
        if [ "$(frames $k)" -le "${before[$k]}" ]; then
            echo "$1: no new frames in slot $k"
            ERROR=1
        fi
    done
}

"${KOTEKAN_EXECUTABLE}" -c "${SCRIPT_DIR}/test_bufferRecv_slots_recv.yaml" \
    -b 127.0.0.1:19370 > "${RECV_LOG}" 2>&1 &
RECV_PID=$!
sleep 2
for n in 1 2 3; do start_sender $n "${WORK_DIR}/send_$n.log"; done
sleep 5

echo "== three senders"
for k in 0 1 2; do
    grep -q "slot $k <- 127.0.0.1:" "${RECV_LOG}" || { echo "slot $k never assigned"; ERROR=1; }
done
check_flowing "three senders"

echo "== a fourth sender is refused"
start_sender 4 "${WORK_DIR}/send_4.log"
sleep 3
if ! grep -q "Refusing connection from 127.0.0.1:[0-9]*: all 3 slots are in use" "${RECV_LOG}"; then
    echo "fourth sender was not refused"
    ERROR=1
fi
stop_instance 4 ${SENDER_PID[4]} "${WORK_DIR}/send_4.log"
check_flowing "after refusing the fourth sender"

echo "== restart sender 2"
stop_instance 2 ${SENDER_PID[2]} "${WORK_DIR}/send_2.log"
mv "${WORK_DIR}/send_2.log" "${WORK_DIR}/send_2_first.log"
sleep 1
RELEASED=$(grep -c "slot [0-2] released by" "${RECV_LOG}")
if [ "${RELEASED}" -ne 1 ]; then
    echo "expected one slot release after stopping sender 2, got ${RELEASED}"
    ERROR=1
fi
FREED=$(grep -o "slot [0-2] released by" "${RECV_LOG}" | head -1 | cut -d' ' -f2)
start_sender 2 "${WORK_DIR}/send_2.log"
sleep 3
if [ "$(grep -c "slot ${FREED} <- 127.0.0.1:" "${RECV_LOG}")" -ne 2 ]; then
    echo "restarted sender 2 did not get slot ${FREED} back"
    ERROR=1
fi
check_flowing "after restarting sender 2"

for n in 1 2 3; do stop_instance "sender $n" ${SENDER_PID[$n]} "${WORK_DIR}/send_$n.log"; done
stop_instance receiver ${RECV_PID} "${RECV_LOG}"

if [ $ERROR -ne 0 ]; then
    echo "bufferRecv slots test failed! Logs are in ${WORK_DIR}"
    exit 1
fi

grep "slot [0-2] \(<-\|released\)\|Refusing" "${RECV_LOG}"
rm -rf "${WORK_DIR}"
echo "bufferRecv slots test passed."
exit 0
