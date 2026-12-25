# Standalone bladeRF GNSS receiver: the service files

The pieces of the gx10's standalone receiver that live outside kotekan, for a copy at the site.
kotekan itself runs `config/bladerf_gnss.yaml` from this branch.

## What is here

- `systemd/`: the user units. `gnss.target` pulls in kotekan, the broker, the observables
  loggers, both viewers, the nav decoders (`gnss-nav-decode@<name>`, settings in
  `nav_decode/<name>.env`), the GuoWang and CentiSpace tables and feeds, the nav-symbol anchors
  and the symbol logger. The timers rebuild the GuoWang and CentiSpace tables every 10 min and
  the CentiSpace prior hourly.
- `broker/chains_l5.yaml`: the broker config, with the antenna position left blank.
  `fadr-native: 2` needs the C++ fold built with the broker's Python after every change of its source
  (`python3 -m gnss_broker.native` in python/scripts/gnss); without it the fold runs in Python and the
  log says so.
- `discover/code_discover.py` (`gnss-code-discover.service`): the code discovery, which sweeps the
  codes of uncoded GuoWang and CentiSpace objects with kotekan's `gw_discover` and `cs_discover`
  and reports what it confirms (the census inbox, cs_db.json, `discover/discoveries.jsonl`).
- `run_obs.sh`, `run_viewer.sh`: the observables loggers and the js_viewer, both taking the
  position from the broker yaml.
- `cs/`: the CentiSpace per-pass feed (`feed/cs_pass_feed.py`), the hourly prior
  (`feed/cs_orbit_product.py`, with `analysis/live_theta.py` and `analysis/fitlive.py`), their
  geometry (`analysis/thgeom.py`, `p2_symbols/passes.py`, `p2_symbols/rxsite.py`), and
  `restart_ok.py` with `cs_transits.py`, which writes the transit lists it checks.

## Settings

- The antenna position: `lat`, `lon` and `alt` in the broker yaml, and `GNSS_SITE=lat,lon,alt` in
  `~/gnss/bladerf/site.env` for the two table units. The scripts stop with "set lat/lon/alt"
  until it is filled in.
- Paths, defaulting to the gx10's: `GNSS_BLADERF_DIR` (state and logs), `GNSS_SITE_YAML` (the
  broker yaml), `GNSS_OBS_DIR` (observables logs), `GNSS_CS_DIR` (CentiSpace state: outbox,
  work, live fits, transit lists). The units still name the gx10's paths
  (`/home/lwlab/gnss/...`); edit them for the site.
- `cpu_affinity` in `config/bladerf_gnss.yaml` and `CORE=` in the nav decoder settings are the
  gx10's cores.
- The gx10 reaches the site through `gnss-chord-tunnel.service`, and its feeds push with rsync
  over that ssh config (`--dest`, `--ssh-config`). At the site, point `GnssNavSymbolSend` and the
  feeds' `--dest` at the gnss VM directly and leave the tunnel out. `GnssMirrorSend` stays at
  127.0.0.1: the mirror relay runs on the same box (below).

## Rules kept on the gx10

- No kotekan or broker restart during a CentiSpace transit: run `cs/restart_ok.py` first, with
  `cs/cs_transits.py` run daily for the next day.
- One change per restart.

## The L2 mirror feed (to CHORD)

kotekan's mirror path (GnssMirrorBand, GnssMirrorCheck, GnssMirrorSend) is in bladerf_gnss.yaml:
MIRR records go to 127.0.0.1:12090. gnss-mirror-clock posts the GPS time of sample 0 and CHORD's
channel-sample grid offset (MIRROR_GRID_OFFSET_NS in ~/gnss/bladerf/mirror.env); gnss-mirror-phase
sends the per-satellite rotation models (MPHS) to 127.0.0.1:12091. The CHORD mirror relay
(gnss-broker scripts/gnss/site/mirror_relay.py) runs on the same box, takes 12090/12091 and serves
the nodes on 12092/12093. GnssMirrorBand's fftw_wisdom is the gx10's (Arm); on another CPU make one
with `fftwf-wisdom -m cof393216` (without it the transform is ~1.6x slower).

## The semi-codeless P(Y) feed (to CHORD)

kotekan's pw_despread (GnssPwDespread, in bladerf_gnss.yaml behind pw_valve) despreads each L2C
satellite's raw L2 voltage with its P code and sends a dump per W bit (22 chips) as WBIT records
to `server_ip:server_port`: at the site, the mirror relay's WBIT port. gnss-pw-models feeds it
each satellite's code phase and carrier from the broker's L2C chain (pw_models.py); with it
stopped the satellites stop after 10 s. `get_status` on the stage shows each satellite's state,
code offset and C/N0, and mirror_sink.py `--wbit-port` checks the records. The stage needs about
a third of a core for six satellites; give it a core of its own where the pool is busy.


## The archive on cs00

`obs_archive.py` copies each closed day of the receiver's records (tracking rows, GuoWang CSK symbols,
clock stream and messages, CentiSpace half-symbols, L2P and L3OC symbols) to
`/mnt/cs00/data/kvand/obs_archive/site/<YYYYMM>/`, zstd, and reads each copy back. It also deletes the
local tracking rows after `--keep-days`, only those with a verified copy. On cx40, cron:

    5 1 * * * .../gnss-broker/scripts/gnss/site/reduce_run.sh site-obs-archive /usr/bin/python3 -B .../standalone/obs_archive.py --keep-days 7
    10 17,21 * * * (the same)

The last run is in `run/obs_archive_status.json` (`clash`, `errors` and `kept_past_expiry` are empty
when all is well), the verified copies in `run/obs_archive_ledger.json`, and the log is
`/var/tmp/gnss-logs/reduce_site-obs-archive.log`.

The records themselves are on cx40's disk, in `/var/tmp/kvand-sa/rows`; `run/obs`, `run/gw/csk`,
`run/gw/stream`, `run/gw/decoded.jsonl`, `run/cs/halves` and `run/symlog` are links to them, which no
other host can follow. `rows_guard.py` (cron, every 5 min) watches that disk's free space: below
1,700 GB `run/rows_guard.json` has `alarm` true, below 1,000 GB it stops `sa-obs`, which then has to
be started by hand.
