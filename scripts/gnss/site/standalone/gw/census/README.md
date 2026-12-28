# Site GuoWang transmission census

`gw_census.py` judges every pass of every GuoWang object over the site antenna (cx40) from the logs
the site already writes, keeps each satellite's state (unknown, candidate, transmitting, silent,
gone) and writes timestamped events and proposals for the library fold
(`gw1202-wt/python/scripts/gnss/guowang/guowang_census_fold.py`). The design is
`/home/kvand/gnss/builds/gwcensus/SPEC.md`; this file lists what the code does where it differs or
adds detail. It reads only; it never prints the site position.

## Files

- `gw_census.py`: one run (the `sa-gw-census` timer, every 10 min), the replay, the writers.
- `census_inputs.py`: incremental readers of `obs/gw_1202_YYYYMMDD.jsonl`, `sa-broker.log`
  (`narrowed search` lines, dated from the file's mtime), `sa-kotekan.log` (`/gw_search` detections),
  the table and feed snapshots, the inbox files and the OMM sets.
- `census_cover.py`: pass enumeration on a 10 s grid, the antenna model, coverage and the outcome of
  each pass.
- `census_state.py`: the state machine and the measured parameters.
- `implied_writer.py`: the site's implied list (`--apply-implied` only).
- `gates.json`: the declared latitude gates (DIGUI-35, -67, -82: judged north of 59.8 N only).
- `sa-gw-census.service`, `sa-gw-census.timer`: unit templates, not installed.
- `tests/`: `python3 -I -B -m unittest discover -s tests` from this directory (on cf06).

## Outputs (`--out-dir`, default `/home/kvand/gnss/builds/gwcensus`)

| path | what | size |
|---|---|---|
| `site/ledger_YYYYMMDD.jsonl` | one line per pass, filed by set time; gzipped at the first run after 01:00Z the next day (late lines of a gzipped day are added as a further gzip member) | 12-09 mix: ~460 KB open, ~75 KB gzipped per day |
| `census.json` | per-satellite state and the measured parameters (`params`) | ~65 KB, overwritten |
| `events.jsonl` | start, stop, stop_withdrawn, conflict, new_code, code_change, theta_jump, theta_convention, gate_*, elements_moved, elements_settled, renamed, implied_*, flags | ~34 KB/day (12-09 replay, first day) |
| `proposals/proposals_YYYYMMDD.jsonl` | `gw-census-proposal/1` lines for the fold | a few KB/day steady |
| `proposals/gw_implied_next.json` | the implied list the census would write | overwritten |
| `digest.log` | one line per UTC day, at the first run after 00:10Z | |
| `slots.json` | `gw_slot_rule.py --out` output, refreshed when a newer OMM set appears | |
| `site/state/` | reader offsets, ownership timeline, satellite state, the model's samples, a 105 min row buffer | < 1 MB |

`--dry-run` puts all of it under `/home/kvand/gnss/builds/gwcensus/dryrun/` (any `--out-dir` must lie
there) and refuses `--apply-implied`.

### Ledger line

```json
{"v":1,"cat":67065,"sat":"DIGUI-125","rise":"13:58:20","set":"2026-12-09T14:18:20Z","el":62.6,"az":151,"lat":[25.9,50.1],"csep":2.9,"code":1835,"cs":"lib","mates":["DIGUI-123"],"own_s":1210,"exp":51.6,"thr":39.2,"cov_s":800,"out":"C","acq":{"weak":8.0},"elem":"20261209T1425"}
```

Null and zero fields are left out on every line. `rise` is a time of day (passes last under 25 min),
`elem` the OMM set's fetch stamp to the minute, `mates` only on C, W, G and U lines. `acq` holds the
matched track (`t0`, `t1`, `cn0` [median, max], `dres` median Doppler residual Hz), the strongest
detection (`snr`), a weaker detection that does not count (`weak`, see below) and foreign senders
(`snd`, PRNs).

Outcomes: `A` confirmed track; `U` short track, detection at the covered level, or a foreign sender;
`C` covered >= `cover_min` with nothing at the covered level; `W` hinted, covered under `cover_min`;
`G` covered only outside the gate; `N` with `why` in nocode, notabled, owned:NAME, prn_not_searched,
search_down, obs_down (no observables heartbeat), search_stalled (the gw_search thread not
passing), sky_dead, low_el (hinted, E never above the threshold), off_station, model (no coverage
model yet), stale_elements (the object's elements over 36 h old at the pass), moved_elements (its
newest element set over 5 km from the set before it).

## How a pass is judged

- **Objects and passes.** Every object of the newest OMM set at or before the window (from either
  cache, the site's or the VM's; attribution uses the same sets), SGP4 through skyfield on a 10 s grid from 45 min before the window. A pass
  rises and sets inside the grid and reaches 10 deg (`gw_pass_fit.EL_MIN`).
- **Codes.** Library `g2_phase` (`lib`), else the implied list (`implied`), else a unique slot-rule
  code (`slot_pred`, not searched: `notabled`), else `slot_bounded` or `none`.
- **Ownership.** The site table's records (`gw/gw_ephem.json`, snapshotted every run, 6 h kept). A
  time no snapshot covered (a replay, a gap) uses the table's own rule: one_per_prn with the site's
  zenith boresight, the holder highest in the sky.
- **Attribution.** Each PRN's locked rows go to its holders through `gw_pass_fit.satellite_passes`
  (50 Hz). A confirmed track is >= 60 s with >= 30 rows. Rows matching no holder, in runs of 60 s,
  are tested against every object in the sky: one match is an `unexpected_sender`, several are
  `ambiguous_track`, none an `unknown_track`.
- **Covered seconds.** Owned, PRN in `gw_prns` (the site yaml), a `narrowed search` line with hints
  pushed within 20 s, a noise-probe row (PRNs 1-3, the observables' heartbeat) within 5 s, the
  gw_search thread passing (between two dated `/gw_search` detection lines in `sa-kotekan.log`, at
  least half the `pass best snr` lines `pass_interval_s` gives; 12-09: one every 2.0 s), another
  satellite's rows within 30 min, E >= c_det + m, gate on. Detection times use the kotekan stream's
  own `record epoch ... frame0_utc` (kept in the state), else `obs/gw_1202.log`; with neither the
  kotekan offset does not advance and the horizon holds.
  `cover_min` = max(30 search passes, 2 x hint_ttl_s) = 60 s from the yaml.
- **Antenna model.** E = a[sat] + g_gw(el) + r(az, el) from the beam map; a[sat] is the median of
  C/N0 minus the shape over the satellite's tracks (last 20), a_GW their median (>= 5 satellites);
  sigma_model the robust spread of C/N0 - shape - a_GW over the newest 3000 10-s samples; m =
  1.645 sigma. eta is fitted from every search detection (6 <= SNR <= 50) against the prompt C/N0
  of the same PRN within 3 s; c_det = 10 log10(5 / (eta 0.002)). 12-09: eta 0.79-0.99, c_det
  34.0-35.0, sigma 3.5 dB, threshold 40.7 dB-Hz.
- **Weak detections.** A detection counts as evidence of transmission only at the SNR a satellite
  at the covered threshold gives, 1 + eta 0.002 10^(thr/10) (~13 at 40.7 dB-Hz). On 12-09 the 15
  silent p4/p7/p8 codes had 161 detections at SNR 6-10 and no lock, while a satellite at its
  expected C/N0 (44-52 dB-Hz) gives SNR 50-300 and locks. These are reported as `acq.weak` and do
  not turn a C into a U.
- **Gates.** Declared (`gates.json`); presumed for every object above 60 deg inclination until a
  track reaches south of 57.8 N (59.8 N less the 2 deg spread of the observed switch latitudes);
  learned for a polar object with >= 2 switch latitudes (`gate_crossing`: a polar track that ends
  (starts) with >= `cover_min` of covered, owned time after (before) it), L = the highest of them,
  >= 3 tracks none starting south of L - 2 deg, and >= 2 covered segments of `cover_min` wholly south
  of L - 2 deg unheard. A learned gate is census-only for 7 days; then it is proposed (`gate`). A
  track south of L - 2 deg clears it; a proposed one is then withdrawn (`gate_withdrawn`).
- **Names.** The state follows the catnum: an object renamed in the catalogue (a placeholder
  'GUOWANG-30 OBJECT x' named) keeps its history (`renamed`); no `new_entry` is proposed under a
  placeholder name (`provisional_name_held`).

## Elements

A pass is looked for where the catalogue's elements put the satellite, so a miss says nothing when
the satellite has left them. Two rules keep such passes out of the misses (`census_cover.STALE_S`,
`MOVED_KM`); a track or a detection counts whatever the elements.

- **Moved.** Each object's newest set is held against the set before it, at the newer epoch
  (`element_history`, `moved_km`). Sets of a satellite that keeps its mean motion differ by at most
  2.2 km (33,282 pairs, 2026-11-12 to 12-28); a manoeuvre gives tens to thousands. Over 5 km apart,
  the object's passes are `N moved_elements` and CHORD's `no_power` crossings are not misses, until
  a set agrees with the one before it (events `elements_moved`, `elements_settled`; `census.json`
  has `elements_moved_km`). The misses since the older set's epoch are withdrawn, and a stop from
  transmitting that rested on them: event `stop_withdrawn`, with a `status` proposal back to
  transmitting.
- **Stale.** Elements over 36 h old: of the gaps that long between a coded satellite's sets, 22 %
  (36-48 h) to 71 % (over 72 h) ended with the satellite over 5 km from where the older set had it;
  under 24 h, 0.6 %.

On the ledger of 12-09 to 12-28 (3,722 covered misses) the two rules leave out 114 and 120. Seven of
the 63 stops rested on moved elements alone: DIGUI-130, -132 and -135 on 12-22 (heard again within a
day), DIGUI-226, -227 and -229 on 12-23 (226 and 227 transmit from new slots), DIGUI-123 on 12-27.
`../../discover/code_discover.py` uses the same two limits: a sweep at such elements is no negative.

## State

Bootstrap from the library (transmitting, silent, unknown). A confirmed track from any source
starts; silence needs the gate-on misses since the last track to satisfy prod p_miss <= 1/R and to
span at least one orbital period (from the elements). p_miss per source is the Wilson 95 % upper
bound over covered passes of satellites tracked within +-24 h (0.2 until 100 of them); R is the
measured covered opportunities per 30 days (9000 until 6 h are kept). A miss within 2 h after a
track is a `conflict`, not counted. Misses on an implied or slot-rule code are probes: they set
`code_unheard` (event `implied_unheard`) and never make a satellite silent. CHORD crossings
(`inbox/chord`) count within R_chord (min of 5 deg and the first 1 deg bin whose hit rate's Wilson
upper bound is under 0.95, over satellites the site tracked within +-12 h), not ambiguous, with a
baseline, gate on; 5-30 deg and ambiguous ones support only. gx10 code days (`inbox/gx10`) give
positive evidence only. So do the site's code discoveries (`inbox/site_discover`,
`gw-census-site-discover/1` lines from `../../discover/code_discover.py`: a code confirmed by
re-checks at an object's TLE Doppler), each read as a gx10 code day attributed to its object; one
on the object's implied or slot-rule code is a `new_code`, as a CHORD track on it is.

## Proposals (`gw-census-proposal/1`)

`{schema, id ("p-" + sha1 12), made_utc, kind, sat, catnum, ..., evidence (<= 8), basis (<= 300 chars)}`:

- `status`: `transmitting`, `utc` (the deciding evidence), `est_change_utc`, `p` (library satellites).
- `new_entry`: an object not in the library: `g2_phase` (null unless measured), `transmitting`, `utc`.
- `code`: `g2_phase`, `old_g2`, `theta_us`, `measured_utc`, `orbit`, `source`, `note`, `sep_deg`
  (CHORD's boresight separation at the detection time).
- `theta`: `theta_us`, `measured_utc`, `source`, `note` (two passes an orbit apart within 3 sigma_pop,
  more than 5 sigma_pop off the library), only while the median of site theta minus library theta
  over >= 10 satellites is within 1 us of 0; otherwise one `theta_convention` event a day (12-09:
  +2.5 us over 91 passes: nothing proposed).
- `gate`: `lat_gate` {lat_deg, kind declared|learned, evidence, utc (learned: when it was learned), ...}.
- `gate_withdrawn`: `lat_gate` {lat_deg, kind learned}, `utc`: a learned gate a track cleared.
- `pass`: `utc`, `sep_deg`, `found`: a covered CHORD crossing agreeing with the census state; a
  disagreeing one waits up to 7 days.

## slots.json (from gw_slot_rule.py)

Read as `{"satellites" (or "objects"): {name: {catnum, unit, slot, placed, on_station, code: {g2,
status}}}}` (flat `g2_phase`, `code_status` also accepted); status is measured, predicted, forced,
bounded or unknown. Without the file the implied list is left alone.

## Running

    # live (the unit does this; HOME and GNSS_SITE_YAML as in sa-gw-ephem-table)
    /home/kvand/gnss/standalone/venv/bin/python3 -I -B gw_census.py
    # replay of a day from a fresh state (logs read from their start), into dryrun/
    /home/kvand/gnss/venv/bin/python3 -I -B gw_census.py --dry-run --replay-from 2026-12-09T00:53 --replay-until 2026-12-09T15:30 --max-read-mb 3000

Deployment (each step on KV's go): copy the two units to `~/.config/systemd/user/` on cx40,
`systemctl --user daemon-reload`, `systemctl --user enable --now sa-gw-census.timer`. The implied
list is written only after a drop-in adding `--apply-implied`.
