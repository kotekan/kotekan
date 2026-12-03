#!/bin/bash
# The single definition of what each GNSS component runs. Sourced, never executed.
#
# Each definition carries the argv and the environment together. A unit written from a
# component's command line alone drops every variable that is not on it, such as the broker's
# OPENBLAS_NUM_THREADS=1.
#
# The units exec a foreground runner, not a daemonising launcher. A launcher that does
# `nohup setsid ... &` plus `disown`, and `pkill`s a previous instance first, breaks systemd:
#   * `Type=simple` expects ExecStart to be the process; a script that backgrounds and exits
#     looks like a service that died on startup, and its cgroup is then stopped with it;
#   * the backgrounded child is not the unit's main PID, so Restart= never sees it die;
#   * the internal `pkill` races systemd's own restart logic.
#
#     stack_components.sh          <- what to run, and with what environment  (here)
#            |
#            +-- run_component.sh  <- execs it in the foreground
#                           |
#                           +-- systemd ExecStart=          (the live path)
#
#     stack_contract_gate.sh       <- checks a running process still matches this file
#
# Usage:
#     . stack_components.sh
#     gnss_component broker          # -> sets GNSS_EXEC[], GNSS_CWD; exports the env
#     "${GNSS_EXEC[@]}"
#
# @author Keith Vanderlinde
set -u

# shellcheck source=kotekan_src.sh
. "$(dirname "${BASH_SOURCE[0]}")/kotekan_src.sh"
# shellcheck source=iface_preflight.sh
. "$(dirname "${BASH_SOURCE[0]}")/iface_preflight.sh"
GNSS_K=${GNSS_K:-$GNSS_CHECKOUT}                   # the GNSS checkout: this one
# The kotekan tree, for its build; empty when there is none, which only the components that
# run kotekan notice. No definition exports it: the broker speaks the interface golden it
# carries (gnss_broker/iface.py) and reads nothing from kotekan.
GNSS_KOTEKAN=$(gnss_kotekan_src "$GNSS_K") || true
GNSS_ROOT=${GNSS_ROOT:-/home/kvand/gnss}
GNSS_VENV=${GNSS_VENV:-$GNSS_ROOT/venv}            # 3.12, everything except the broker
GNSS_VENV_FT=${GNSS_VENV_FT:-$GNSS_ROOT/venv-ft}   # 3.14t free-threaded, the broker only

# The kotekan binary: the DPDK-free build. These components run on the gnss VM and cf06, never
# on a cx node (the nodes run the DPDK build through node_up.sh).
GNSS_BIN=${GNSS_BIN:-$GNSS_KOTEKAN/build_nodpdk/kotekan/kotekan}

GNSS_BROKER_URL=${GNSS_BROKER_URL:-http://127.0.0.1:12060}
GNSS_FRAME0_URL=${GNSS_FRAME0_URL:-}   # the obs writers' frame-0 node; empty: the fleet's first
GNSS_OBS_OUT=${GNSS_OBS_OUT:-$GNSS_ROOT/fixtures/obs}
GNSS_SITE_LL=${GNSS_SITE_LL:-"--lat 49.3199845 --lon -119.62262691 --alt 528.4"}  # = config/gnss_chains_chord.yaml common (ellipsoidal alt)

# ── the chains and their RF constants ─────────────────────────────────────────────────
# Not free parameters: carrier, chip rate and code length must match the SignalDef the broker
# runs, which it logs at startup ("signal gps_l5: SignalDef(...)"); if a chain's signal
# changes, take the numbers from that line. L2C's chips are CM chips at 0.5115 Mcps (the
# CM/CL multiplex), 586 m each, not 29 m. L2OC's are 2.046 Mcps chips (the BOC/TDM expansion
# is in the code table), 146.5 m each; code_len is the 20 ms primary, not the 1 s baked code.
# L2OF's carrier is the k = 0 centre (each satellite sits k x 437.5 kHz off it) and code_len the
# 511-chip C/A primary, not the 20 ms Manchester-tiled code; 587 m chips at 511 kcps.
# L2P's are 5.11 Mcps chips (58.7 m) on L2OF's carriers; code_len the 1 ms primary, not the 1 s code.
#   chain  sys carrier_hz   chip_rate_hz  code_len
GNSS_CHAIN_RF="
gps_l5  G 1176450000 10230000 10230
gal_e5a E 1176450000 10230000 10230
bds_b2a C 1176450000 10230000 10230
gal_e5b E 1207140000 10230000 10230
bds_b2b C 1207140000 10230000 10230
bds_b3i C 1268520000 10230000 10230
gal_e6  E 1278750000  5115000  5115
gps_l2c G 1227600000   511500 10230
glo_l3oc R 1202025000 10230000 10230
glo_l2oc R 1248060000  2046000 40920
glo_l2of R 1246000000   511000   511
glo_l2p R 1246000000  5110000  5110
sbas_l5 S 1176450000 10230000 10230
bds_b1i C 1561098000  2046000  2046
gps_l1ca G 1575420000  1023000  1023
gal_e1c E 1575420000  1023000  4092
sbas_l1 S 1575420000  1023000  1023
qzss_l5 J 1176450000 10230000 10230
qzss_l2c J 1227600000   511500 10230
"

gnss_chains() { echo "$GNSS_CHAIN_RF" | awk 'NF {print $1}'; }

gnss_chain_rf() {          # gnss_chain_rf <chain> -> "chain sys carrier chip code"
    echo "$GNSS_CHAIN_RF" | awk -v c="$1" '$1 == c {print; found=1} END {exit !found}'
}

gnss_components() { echo "broker gather aggregator viewer obs rail"; }   # the VM's stack
gnss_cube_components() { echo "cubearch cubecompact cubestage"; }            # the cube leg

# ── the definitions ────────────────────────────────────────────────────────────────────────
gnss_component() {
    local name=${1:?gnss_component <broker|gather|aggregator|viewer|obs|rail|cubearch|cubecompact|cubestage>}
    GNSS_CWD=""
    # The interface preflight's role for a kotekan that run_component.sh starts here (its
    # config is GNSS_EXEC[2]); empty for the rest. cubearch_up.sh --check runs the archiver's.
    GNSS_IFACE_ROLE=""
    case "$name" in

    broker)
        # Free-threaded 3.14t. Under the GIL the gather keeps dropping the broker's connection
        # and every chain reports all instances stale; L5 alone keeps working, which makes the
        # failure look survivable.
        export GNSS_PY="${GNSS_PY:-$GNSS_VENV_FT/bin/python}"
        # One BLAS thread. numpy's OpenBLAS pool starts a busy-spinning worker per core, and
        # the joint filter's small matmuls wake all of them; the spin takes most of the CPU
        # and starves the telemetry reader. At these sizes one thread is also faster. Part of
        # the command, not an optimisation.
        export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
        GNSS_EXEC=("$GNSS_PY" -u "$GNSS_K/scripts/gnss/broker_multi.py"
                   "${GNSS_CHAINS_YAML:-$GNSS_K/config/gnss_chains_chord.yaml}")
        ;;

    gather)
        # The config is generated and untracked. Regenerate it with
        #   config/gen_chord_gnss_config.py --base config/base/live_config_20260730.json \
        #       --node cx19 --gather-instance --rest-port 12051 --fleet-trim-windows 2 \
        #       --gather-cores 0,1,2,3,4,5 --out config/generated/chord_gnss_gather.yaml
        # fleet-trim-bandwidth in config/gnss_chains_chord.yaml assumes --fleet-trim-windows 2.
        GNSS_EXEC=("$GNSS_BIN" --config
                   "${GNSS_GATHER_CFG:-$GNSS_K/config/generated/chord_gnss_gather.yaml}"
                   --bind-address "0.0.0.0:${GNSS_GATHER_REST:-12051}")
        GNSS_IFACE_ROLE=gather
        ;;

    aggregator)
        # The search runs on the GPU (use_cuda_acquire), so GNSS_BIN must be a CUDA build, not
        # a -DUSE_CUDA=OFF tree. The config is generated and untracked: gen_fleet.py
        # config/gnss_fleet_chord.yaml writes it from the manifest's aggregator: block.
        GNSS_EXEC=("$GNSS_BIN" --config
                   "${GNSS_AGG_CFG:-$GNSS_K/config/generated/chord_gnss_agg6_cuda.yaml}"
                   --bind-address "0.0.0.0:12050")
        GNSS_IFACE_ROLE=aggregator
        ;;

    viewer)
        # The cwd is load-bearing: the script is named by a relative path, and it serves its
        # static files from its own directory.
        GNSS_CWD="$GNSS_K/python/scripts/js_viewer"
        GNSS_EXEC=("$GNSS_VENV/bin/python" -u livebeam_server.py
                   --no-power-stream --http-port "${GNSS_VIEWER_PORT:-8080}" --ws-port 8539
                   --kotekan-rest-port "${GNSS_BROKER_PORT:-12060}"
                   $GNSS_SITE_LL --unified
                   --pvt-obs-globs "$GNSS_OBS_OUT/[gb]*_20[0-9][0-9][0-9][0-9][0-9][0-9].jsonl")
        ;;

    obs)
        # One writer per chain; $GNSS_CHAIN names it.
        local row
        row=$(gnss_chain_rf "${GNSS_CHAIN:?set GNSS_CHAIN for the obs component}") || {
            echo "stack_components: no RF row for chain '${GNSS_CHAIN}'" >&2; return 1; }
        # shellcheck disable=SC2086  # deliberate word split of the table row
        set -- $row
        local frame0=$GNSS_FRAME0_URL
        [ -n "$frame0" ] || frame0=$(gnss_fleet_rest_url "$GNSS_K") || return 1
        GNSS_EXEC=("$GNSS_VENV/bin/python" -u "$GNSS_K/python/scripts/gnss/gnss_observables.py"
                   --url "$GNSS_BROKER_URL" --combiner "$1" --search "$1"
                   --sys "$2" --band "$1"
                   --carrier-hz "$3" --chip-rate-hz "$4" --code-length "$5"
                   $GNSS_SITE_LL --frame0-url "$frame0"
                   --out "$GNSS_OBS_OUT/$1_%Y%m%d.jsonl")
        ;;

    rail)
        # Per-channel 4+4b rail fraction and band power from every GPU's voltage tap, every pass
        # (1 s on the nodes). Standalone: reads the fleet list and the nodes' rf_stats and
        # nothing else, so it can never touch the control path.
        GNSS_EXEC=(/usr/bin/python3 -u "$GNSS_K/scripts/gnss/site/rail_watch.py" record
                   --out "$GNSS_OBS_OUT/rf_chan_%Y%m%d.jsonl")
        ;;

    lanerelay)
        # Lane directions between nodes (docs/CHORD_FLEET_LANES.md): every second, each
        # projecting GPU's get_lanes to every other's set_lanes. Standalone: reads the fleet
        # files, the generated configs and the nodes' REST and nothing else, so it can never
        # touch the control path; if it dies the nodes fall back to their local lanes.
        # GNSS_LANE_INST_PHASE: the instrumental phase table the relay sends along (#246).
        GNSS_EXEC=("$GNSS_VENV/bin/python" -u "$GNSS_K/scripts/gnss/site/lane_relay.py" run
                   --status "$GNSS_OBS_OUT/lane_relay"
                   ${GNSS_LANE_INST_PHASE:+--inst-phase "$GNSS_LANE_INST_PHASE"})
        ;;

    navrelay)
        # Data symbols streamed from the gx10's bladeRF receiver through its SSH tunnel to
        # 127.0.0.1:12080, posted to the chains that wipe them (set_nav_symbols). Standalone:
        # reads the generated configs and the sender's stream; a capture of every record for
        # the offline checks. If it dies the chains simply stop wiping.
        GNSS_EXEC=(/usr/bin/python3 -u "$GNSS_K/scripts/gnss/site/nav_symbol_relay.py" run
                   --capture "$GNSS_OBS_OUT/nav_symbols")
        ;;

    fengine)
        # The F-engine gain requests and the transit forecast, for choco and grafana: GET
        # /fengine_gains (the request), /transit_windows (the next 2 h of transits and quiet
        # windows) and /metrics (Prometheus) on :12070. Advisory: --ack-only keeps the table the
        # F-engine runs in force until it acknowledges a request. Standalone: reads the nodes'
        # taps, the gain archive and the TLE caches, so it can never touch the control path.
        GNSS_EXEC=("$GNSS_VENV/bin/python" -u "$GNSS_K/scripts/gnss/site/fengine_gains.py" run
                   --ack-only --out "$GNSS_OBS_OUT/fengine_gains"
                   --port "${GNSS_FENGINE_PORT:-12070}"
                   --baseline-table 20261023T210749Z_chord_pathfinder_digitalgain
                   --transit-hours 2 --transit-opts=--fetch)
        ;;

    cubearch)
        # The far side of the beam-cube push leg (the gnss VM; cf06 before 11-03), one bufferRecv
        # on :11070 for the whole fleet's windows and a GnssCubeWrite onto /mnt/cs00. Start it before the nodes
        # (cubearch_up.sh says why). The pre-flight (config present, archive dir writable,
        # sender/receiver frame_size agree, the binary's interface) is `cubearch_up.sh --check`,
        # which gnss-cubearch.service runs as ExecStartPre.
        GNSS_EXEC=("$GNSS_BIN" -c
                   "${GNSS_CUBEARCH_CFG:-$GNSS_K/config/generated/chord_gnss_cubearch.yaml}")
        ;;
    cubecompact)
        # cf06 only: the compactor loop (raw -> L0 -> rungs -> the daily publish), with the
        # same five arguments cubecompact_up.sh passes. h5py lives in venv, not venv-ft.
        local root=${CUBE_ROOT:-/mnt/cs00/data/kvand/gnss_cube}
        GNSS_EXEC=("$GNSS_K/scripts/gnss/site/cubecompact_loop.sh" "$GNSS_VENV/bin/python"
                   "$GNSS_K/python/scripts/gnss/gnss_cube_compact.py"
                   "${CUBE_RAW:-$root/raw}" "$root" "${CUBE_COMPACT_PERIOD:-300}")
        ;;
    cubestage)
        # The staging loop (cube_staging_loop.sh says what a pass does) on the archiver's
        # directory CUBE_STAGE: fold into L0, ship to raw_zst, then up to CUBE_BACKLOG files of
        # the old raw backlog. CUBE_READERS and CUBE_BATCH set the fold's memory and
        # CUBE_MAX_READ_MBPS and CUBE_SHIP_MBPS cap the fold's and the ship step's reads. One L0
        # writer: never beside cubecompact on the same root.
        local root=${CUBE_ROOT:-/mnt/cs00/data/kvand/gnss_cube}
        GNSS_EXEC=("$GNSS_K/scripts/gnss/site/cube_staging_loop.sh" "$GNSS_VENV/bin/python"
                   "$GNSS_K/python/scripts/gnss/gnss_cube_compact.py"
                   "${CUBE_STAGE:?cubestage needs CUBE_STAGE}" "$root"
                   "${CUBE_BACKLOG:-150}" "${CUBE_PAUSE:-30}" "${CUBE_READERS:-4}"
                   "${CUBE_BATCH:-12}" "${CUBE_MAX_READ_MBPS:-0}" "${CUBE_SHIP_MBPS:-0}")
        ;;
    *)
        echo "stack_components: unknown component '$name' (have: $(gnss_components) $(gnss_cube_components))" >&2
        return 1 ;;
    esac
}
