# GNSS Sky

A live sky view of the navigation satellites: a full-screen hemisphere with every GPS,
Galileo, BeiDou, GLONASS, SBAS and GuoWang satellite above the horizon, their tracks, and, when
a receiver is attached, what it is locked to, how strongly, and the navigation data it is
decoding. It runs as a plain web page on phones and desktops.

The browser propagates orbits itself (SGP4 on Celestrak TLEs, through the vendored
satellite.js), so motion is smooth and the time control can replay or fast-forward the sky.
The server sends the elements once and the receiver's state each second.

## Running

```
python3 server/sky_server.py --port 8090 --site-yaml <broker yaml> \
    --broker http://localhost:12060 \
    --decode-health-dir <dir> --navdec-dir <dir> --gw-table <gw_ephem.json> \
    --nav-sources '<nav_decode env glob>' --nav-progress-dir <dir> \
    --obs-glob '<observables logs glob>'
```

Then open `http://<host>:8090/`. The server needs kotekan's `python/scripts/gnss`
(`--kotekan-scripts`) for the TLE PRN mapping and the BRDC parser, and `sgp4`.

- `--obs-glob` fills the lock history from the observables logs at start (about 2 s for 4 h).
- `--nav-progress-dir` reads nav_decode's `--progress-file` output: the card's decoded-message
  ticks.
- `--horizon` draws the measured horizon (`fixtures/horizon/horizon_YYYYMMDD.json`, from
  satellite sets): each antenna's set mask as a line, and `--horizon-own` (`site` or `chord`)
  names this receiver's, whose ground and weakened band above it are shaded (Layers, Horizon).

On the gx10 it runs as the user unit `gnss-sky.service` under `gnss.target` (Nice=10); its log
is `bladerf/runs/live/gnss_sky.log`, and the lock history is kept in
`~/.cache/gnss-sky/history.json` across restarts.

The site position is served to the browser (`/api/config`): do not expose this server
publicly with a private site.

## Demo mode

The site button in the header shows the sky from a list of places, or the viewer's own
location (which browsers allow only over https or on localhost). `?lat=..&lon=..&name=..` opens
on a site directly. Away from the receiver's site the receiver's overlay is off; the SBAS GEOs
are re-projected from the receiver's view of them.

Without `--site-yaml`/`--lat` and `--broker` the server shows orbits only and the page starts in
demo mode, at DRAO. GuoWang and the SBAS GEOs then need the receiver's files and are absent.

## Server endpoints

| path | |
|---|---|
| `/api/config` | site, receiver name, signal chains |
| `/api/elements` | TLEs (GPS, Galileo, BeiDou, GLONASS from Celestrak; GuoWang from its OMM file) |
| `/api/gw_passes` | per GuoWang satellite, its newest pass the site census judged, heard or silent (`--gw-census`) |
| `/api/horizon` | the measured horizon: per antenna its set mask and received level against elevation by azimuth (`--horizon`) |
| `/api/stream` | server-sent events: the live state each second |
| `/api/state` | the live state once |
| `/api/arcs` | per satellite, the spans with lock over the last 4 h |
| `/api/sat?key=G06` | one satellite: C/N0 history per signal, ephemeris sources (`&cat=` NORAD number for GuoWang) |
| `/api/bits?key=G06` | one satellite: the newest nav symbol decisions per decoded signal |

## Layout

- `server/sky_server.py`: HTTP server (standard library only, plus sgp4 and kotekan's GNSS
  helpers)
- `web/js/orbit.js`: SGP4 to az/el, incremental tracks
- `web/js/sky.js`: the hemisphere (Canvas 2D)
- `web/js/ui.js`: constellation panel, satellite card, tooltip
- `web/js/catalog.js`: what each constellation and block broadcasts, nav message structure
- `web/js/app.js`: data, frame loop, time control

## Next

- GuoWang's 1500 bit/s channel relays GPS, Galileo and BeiDou ephemerides; the card lists it,
  but this receiver does not decode that channel yet
- Which message or subframe each decoded event was (the decoders know; the progress file
  carries only counts)
- A static deployment for teaching (no server: a bundled element set, or a CORS-friendly
  element source), with GuoWang and SBAS elements of their own
