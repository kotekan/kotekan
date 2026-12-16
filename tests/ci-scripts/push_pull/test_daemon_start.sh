#!/usr/bin/env bash

# Starts kotekan with no config and drives it over REST, as choco does. A
# config that fails the static checks is refused with 400 and leaves kotekan
# idle. A good config is accepted at once and built on its own thread; /status
# goes to running, and /stop takes it back to idle. A config that passes the
# checks but fails in a stage constructor makes kotekan exit with an error.
#
# Usage: test_daemon_start.sh [kotekan_binary]
# Without an argument the binary is taken from <repo>/${KOTEKAN_BUILD_DIRNAME:-build}.

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
KOTEKAN_EXECUTABLE="${1:-${SCRIPT_DIR}/../../../${KOTEKAN_BUILD_DIRNAME:-build}/kotekan/kotekan}"
if [ ! -x "${KOTEKAN_EXECUTABLE}" ]; then
    echo "kotekan executable not found: ${KOTEKAN_EXECUTABLE}"
    exit 1
fi
KOTEKAN_EXECUTABLE="$(realpath "${KOTEKAN_EXECUTABLE}")"

WORK_DIR="${TMPDIR:-/tmp}/kotekan-${USER}/daemonStart"
rm -rf "${WORK_DIR}"
mkdir -p "${WORK_DIR}"
cd "${WORK_DIR}" || exit 1

URL="127.0.0.1:12948"
ERROR=0

fail() {
    echo "FAIL: $*"
    ERROR=1
}

# config <stage type> <value>: testDataGen -> ExampleConsumer, with the
# producer's stage type and its constant `value` (JSON) given.
config() {
    cat <<EOF
{
    "log_level": "warn",
    "cpu_affinity": [1],
    "telescope": {"num_polarizations": 2, "num_dishes": 2},
    "main_pool": {"kotekan_metadata_pool": "chordMetadata", "num_metadata_objects": 4},
    "data_buffer": {"kotekan_buffer": "standard", "num_frames": 2, "frame_size": 2048,
                    "metadata_pool": "main_pool"},
    "gen_data": {"kotekan_stage": "$1", "type": "const", "value": $2, "out_buf": "data_buffer",
                 "array_shape": [2048], "dim_name": ["S"]},
    "consume": {"kotekan_stage": "ExampleConsumer", "in_buf": "data_buffer"}
}
EOF
}

# post <path> <json>: print the HTTP status.
post() {
    curl -s --max-time 5 -o /dev/null -w '%{http_code}' -H 'Content-Type: application/json' \
        -d "$2" "${URL}$1"
}

# wait_status <running> <starting>: poll /status until it reports both, as
# Python literals (True/False). Fails after 30 s.
wait_status() {
    for _ in $(seq 60); do
        if curl -sf --max-time 2 "${URL}/status" | python3 -c "
import json, sys
s = json.load(sys.stdin)
sys.exit(0 if (s['running'], s.get('starting')) == ($1, $2) else 1)" 2>/dev/null; then
            return 0
        fi
        sleep 0.5
    done
    return 1
}

"${KOTEKAN_EXECUTABLE}" -b "${URL}" > kotekan.log 2>&1 &
KOTEKAN_PID=$!
wait_status False False || fail "kotekan did not come up idle"

code=$(post /start "$(config noSuchStage 1)")
[ "$code" = 400 ] || fail "/start with an unknown stage type returned $code, not 400"
wait_status False False || fail "kotekan is not idle after a refused /start"

# Hold the telescope's GPS reply until we have checked the REST endpoints.
# Repeat with a different CORS allowlist when replacing the telescope.
trigger='{"event_id":1, "start_unix_seconds":-1, "duration_nano":1000000,
          "file_path":"test", "dm":0, "dm_error":0}'
for origin in http://first.example http://second.example; do
    python3 - "${URL}" "$(config testDataGen 1)" "$origin" "$trigger" <<'PY' || fail "startup with $origin"
import json
import select
import sys
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer

address, config_json, origin, trigger_json = sys.argv[1:]
config = json.loads(config_json)
trigger = json.loads(trigger_json)


class GPS(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"frame0_nano": 1000000000}')


def check(path, expected, data=None, request_origin=None):
    conn = HTTPConnection(address, timeout=5)
    headers = {"Content-Type": "application/json", "Origin": request_origin or origin}
    body = json.dumps(data) if data is not None else None
    method = "GET" if data is None else "POST"
    conn.request(method, path, body, headers)
    reply = conn.getresponse()
    content = reply.read()
    conn.close()
    if reply.status != expected:
        sys.exit(f"{method} {path} returned {reply.status}, expected {expected}: {content}")
    return reply.headers, content


with HTTPServer(("127.0.0.1", 0), GPS) as gps:
    config["fpga_controller"] = {"host": "127.0.0.1", "port": gps.server_port}
    config["telescope"].update(query_gps=True, require_gps=True, gps_host_info="/fpga_controller")
    config["rest_server"] = {"cors_allow_origins": [origin]}
    check("/baseband", 503, trigger)
    check("/start", 200, config)
    if not select.select([gps], [], [], 10)[0]:
        sys.exit("Telescope did not request GPS time")
    headers, body = check("/status", 200)
    status = json.loads(body)
    if status["running"] or not status["starting"]:
        sys.exit(f"Unexpected status during startup: {status}")
    if headers.get("Access-Control-Allow-Origin") != origin:
        sys.exit(f"Missing CORS header for {origin}")
    check("/start", 402, config)
    check("/stop", 402)
    check("/baseband", 503, trigger)
    check("/baseband", 200)
    headers, _ = check("/config", 503, request_origin="http://first.example")
    if origin != "http://first.example" and "Access-Control-Allow-Origin" in headers:
        sys.exit("Previous CORS allowlist still in effect")
    gps.handle_request()
PY
    wait_status True False || fail "the pipeline did not reach running"
    code=$(curl -s --max-time 5 -o /dev/null -w '%{http_code}' "${URL}/config")
    [ "$code" = 200 ] || fail "/config returned $code after the start, not 200"
    code=$(post /baseband "$trigger")
    [ "$code" = 200 ] || fail "/baseband returned $code after the start, not 200"

    code=$(curl -s --max-time 5 -o /dev/null -w '%{http_code}' "${URL}/stop")
    [ "$code" = 200 ] || fail "/stop returned $code, not 200"
    wait_status False False || fail "kotekan is not idle after /stop"
done

# A string `value` passes the static checks and fails in testDataGen's constructor.
code=$(post /start "$(config testDataGen '"one"')")
[ "$code" = 200 ] || fail "/start of a config that fails to build returned $code, not 200"
for _ in $(seq 60); do
    kill -0 ${KOTEKAN_PID} 2>/dev/null || break
    sleep 0.5
done
if kill -0 ${KOTEKAN_PID} 2>/dev/null; then
    fail "kotekan did not exit after a failed start"
    kill -9 ${KOTEKAN_PID}
fi
wait ${KOTEKAN_PID}
status=$?
[ $status -ne 0 ] || fail "kotekan exited with status 0 after a failed start"

if [ $ERROR -ne 0 ]; then
    echo "daemon start test failed! Log follows:"
    cat kotekan.log
    exit 1
fi

echo "daemon start test passed (exit status $status after the failed start)."
exit 0
