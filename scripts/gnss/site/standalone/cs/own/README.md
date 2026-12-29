# CentiSpace elements of our own

The catalogue follows a CentiSpace manoeuvre a day or more late. Until it does, the CentiSpace table
points both receivers at the old orbit: 69587 burned on 2026-12-28 at about 14:15 UTC and was 2 s
(15 km) ahead of its set twelve hours later. `cs_own_elements.py` finds such a satellite from the
receivers' own passes and fits elements that stand in until the catalogue has caught up.

`cs_orbit_fit.py` has the model and the rule; `cs_own_elements.py` reads the rows and writes the file.

## What is measured

The rate of the accumulated carrier phase between two rows of one arc, on rows with a steady prompt
(`s4_raw` < 0.45). Not `prompt_lock`, which is true on noise, and not `dop_rec_hz`, which is the
tracker's own model: a fit to it finds the catalogue again. CHORD (`fadr_cycles` at `fadr_hop`) knows
the Doppler modulo 46.57 Hz, so a set of elements is judged by how well all rows of a pass agree with it
modulo that, with one frequency offset a pass. Times and intervals come from the hop counts, not from
the row labels, which are 20-40 ms late, nor from differences of unix times, which are too coarse.
Rows on the orbit scatter by 0.25 Hz.

## The rule (cs_orbit_fit.decide)

| Step | Condition |
|---|---|
| Our set starts | the catalogue's newest set misses the newest pass by more than 0.30 s along the orbit (2.2 km), or fits it at no shift, and one orbit fits the newest two or three passes better than any other |
| It is refitted | after every pass, over the passes since the burn (60 h at most) |
| It is dropped | the catalogue's newest set misses none of the newest three passes by more than 0.15 s |
| | or no pass for 72 h |
| | or it is off the newest pass itself and no new orbit is found within 12 h |

A set is for the time after its burn: earlier rows must not be reprocessed with it. It changes only while
the satellite is below the horizon, and every change is logged with the miss of both sets.
`cs_elements_fetch.py` uses a row while its EPOCH is later than the catalogue's, so a file nobody renews
gives way by itself. ELEMENT_SET_NO 0 marks the rows; `gw_ephem_table.py` writes `own_elements` on their
records.

## Tested on

The rows of 2026-12-12 to 12-29, replayed pass by pass: 1303 passes of 15 satellites, 1299 on the
catalogue orbit and none of them called off it. The other four are 69587's after its burn; from the first
of them on it had our set, which missed the next three by 0.05-0.15 s where the catalogue missed them by
1.7-2.2 s. Made-up burns of 0.0006 to 0.02 rev/day are found by the second pass after them.

A satellite that does not transmit cannot be followed: 68359 moved while it was silent (last heard
12-21) and nothing here saw it.

    python -I -B tests/test_cs_own_elements.py    # about a minute

## Files

`--state`: `status.json` (the newest verdict per satellite), `events.jsonl` (sets fitted, refitted,
dropped), `rows.npz` and `state.json` (what a run keeps for the next). Units: `systemd/`, not rendered by
`site_render.py`.
