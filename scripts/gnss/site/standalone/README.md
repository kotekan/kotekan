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
  over that ssh config (`--dest`, `--ssh-config`). At the site, point `GnssNavSymbolSend`,
  `GnssMirrorSend` and the feeds' `--dest` at the gnss VM directly and leave the tunnel out.

## Rules kept on the gx10

- No kotekan or broker restart during a CentiSpace transit: run `cs/restart_ok.py` first, with
  `cs/cs_transits.py` run daily for the next day.
- One change per restart.
