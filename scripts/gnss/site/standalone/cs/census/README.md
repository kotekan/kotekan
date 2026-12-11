# CentiSpace census (site)

`cs_census.py` judges every pass of every CentiSpace object in the site's element file over the
site antenna, and flags changes. It judges and flags only. It never changes tracking, config,
`cs_db.json` or any live file. It writes only to its `--out-dir`.

## Run

```
cd /home/kvand/gnss/standalone-wt/scripts/gnss/site/standalone/cs/census
/home/kvand/gnss/standalone/venv/bin/python3 -I -B cs_census.py                      # the timer's run
/home/kvand/gnss/standalone/venv/bin/python3 -I -B cs_census.py --out-dir DIR \
    --start 2026-12-10T00:00:00Z                                                     # a backfill into DIR
```

Each run judges the passes that set in `[last_done, now - 5 min)`, at most 2 days of them, then
moves `last_done`. On a fresh `--out-dir` it starts at `--start` (default: now - 1 day). A
two-day backfill takes about 5 s on cf06.

## Inputs (read only)

- `run/cs/omm/cs05_omm_latest.json`: the objects and their elements (skyfield SGP4, UTC as in
  `guowang_passes.ts_unix`).
- `run/cs/cs_db.json`: the codes (PRN = g2_phase + 1).
- `config/bladerf_site.yaml` `cs_search.prns`: which code the receiver tracks (the pilot).
- `run/obs/cs_1176_YYYYMMDD.jsonl`: the tracker's rows.
- `run/runs/live/sa-cs-feed.log`: the feed's `confirmed` events. They are a cross-check only:
  a pass's `feed` is true when one is logged by 5 min after it sets.
- The site position, via `cs/p2_symbols/rxsite.py`. It is never printed.

## Verdicts

A pass is the object's run above the horizon, peaking at 15 deg (`EL_MIN`) or higher. Its verdict
is one of:

| verdict | meaning |
|---|---|
| `no_code` | The receiver searches none of the object's codes: no `cs_db.json` entry, or none in `cs_search.prns`. |
| `tracked` | At least 10 rows of its pilot with `prompt_lock` and `fleet_present`. |
| `no_data` | Rows of any CentiSpace PRN or noise probe cover under half of the pass's seconds above 15 deg. The receiver was down. |
| `dark` | Not tracked, and the pass peaked at 30 deg (`DARK_EL`) or higher. |
| `low` | Not tracked, and the pass peaked below 30 deg. It is neither dark nor tracked. |

`prompt_lock` alone is not a lock. It is false only when `s4_raw` and `fleet_present` both call
the tap blind. On 12-10 it was true on 80% of 221k noise-probe rows, and `fleet_present` was
true on none of them.

A pilot's rows start when the search acquires it, so a dark pass usually has `rows: 0`. That
looks the same as a pilot the broker did not hint. The kotekan log, which would separate the
two, is not read in v1.

A tracked pass records:

- `first_lock` and `last_lock`;
- `cn0_max` and `cn0_med` (`cn0_coh_dbhz` over the locked rows);
- `lock_frac30`, the fraction of its seconds above 30 deg with a locked row within 2 s.

## Outputs (`--out-dir`, default `/home/kvand/gnss/builds/cscensus`)

- `census.json`: per object (keyed by catnum) the name, `pilot`, `prns`, counters `n`, `last_tracked`,
  `dark_run`, `dark_since` and the last 20 passes. It also holds `flags`: `dark` (an object
  that went dark), `new_transmitter` (an external detection of an object the receiver has no
  code for, or of a catnum not in the element file), and `code_not_searched`.
- `events.jsonl`: one line per event, never repeated for the same pass. `t` is the run's time,
  and `pass_rise` names the pass.
  - `new_object`: a catnum in the element file that the state has not seen. Every object raises
    one on the first run.
  - `first_tracked`.
  - `went_dark`: 2 consecutive dark passes. `low`, `no_data` and `no_code` passes neither count
    nor break the run.
  - `back`: tracked after `went_dark`.
  - `external_detection`: one per inbox line, with `new_transmitter: true` when the receiver has
    no code for the object.
- `state.json`: `last_done`, per-object state, inbox offsets and the last 50 detections.

## Inbox

Other receivers (gx10, CHORD) drop `*.jsonl` files into `--inbox` (default `OUT_DIR/inbox`). Each
line is one detection:

```
{"catnum": 69585, "utc": "2026-12-11T09:18:35Z", "source": "gx10", "detail": "free text or any JSON value"}
```

`catnum`, `utc` and `source` are required. `detail` is optional. `"detected": false` marks a null (the
receiver looked along the pass and saw nothing): it is logged as `external_null` and raises no flag. Append to a file; do not rewrite it. Each
file is read from where the last run stopped. Lines that fail to parse are counted in
`census.json` `inbox_bad`.

## Tests

```
/home/kvand/gnss/standalone/venv/bin/python3 -s -E -B -m unittest discover -s tests -v
```

The tests use synthetic passes and rows: a no_code object, prompt_lock without fleet_present, a
dark run, a no_data gap, inbox detections, reruns and 30-min slices against one run.
