# Beam phase maps: three cross-checks (December 2026)

Three independent measurements of the CHORD pathfinder's beam phase now exist, and each pair of them has
been compared. This note records the comparisons: what was measured, the numbers, what each does and does
not test, and where the scripts and data are. State of 2026-12-23. Numbers are from two or three days of
data each; none is a final product.

| name | what it is | carries |
| --- | --- | --- |
| gold map | CHORD's steered-beam carrier phase minus the standalone receiver's, same satellite, same second | the array-mean phase of the X sub-beam against a reference antenna |
| LEO-only map | CHORD's own GuoWang carrier in short patches of sky, no reference antenna | the same, minus everything smoother than a patch |
| lane (transfer) map | the projection's lane vectors, per input | phase differences across the array only; no array-mean phase |

Summary:

1. **The reference is flat.** Against the IGS station DRAO (338 m away, calibrated antenna) the standalone
   antenna's phase pattern is 2.1-2.5 mm rms per signal, 1.5 mm in the mean of four signals (section 1).
2. **The gold map is CHORD's.** A map made from CHORD's GuoWang carrier alone shows the gold map's sidelobe
   structure: cell against cell r = +0.74 on 8,991 one-degree cells, zero for the map moved on the sky. Within
   40 deg of the pointing the structure is there at full scale. Below 35 deg of elevation about half of the
   gold map's 2 mm of fine structure is absent from CHORD's own data: most likely the standalone's own
   pattern (section 2).
3. **Tracker and projection see the same instrument.** The phase of the Y sub-beam against the X sub-beam, as a
   map of direction, agrees between the tracker's pol weights (BeiDou B3I) and the lane vectors (GuoWang) at
   1268 MHz to 13 deg (8 mm) on 802 common pixels, while the pattern itself covers the whole circle (section 3).
4. **And the same change with frequency.** From 1203 to 1268 MHz the Y-against-X pattern changes by 45-49 deg
   (robust spread) on both sides, and the two agree on that change to 24 deg (16 mm) on 470 pixels, r = +0.66,
   against r = 0 for the moved map (section 4). The array-mean part of a transfer cannot be tested this way.

## 0. Conventions that matter here

- **The gold map is built from the pol-0 series.** The absolute phase of the X sub-beam is the fleet carrier
  plus `Da = dop - fadr_abs[0] + frac(46 hop / 125)` (mod one cycle; `gwabs_1220/mk_abs.py`): it comes from
  the fraction of a cycle recorded with each row and is not accumulated. Every comparison below uses it. With
  the fleet carrier as deployed the LEO-only map shows only 0.37 of the gold structure. The accumulated fleet
  carrier differs from the pol-0 series in two ways (measured 2026-12-21). The larger on a LEO pass: it steps,
  about once in 30 s per satellite by more than 10 mm, because updates of the Doppler model reach the
  instances 40-100 ms apart while the fleet value pairs the median increment with the median accumulated
  phase. The smaller: it follows the continuous inter-pol convention of `gnssPolCombine.hpp`, which depends
  on the path a satellite took. For MEO tracks neither matters at track crossings (10.1 mm against 10.5 mm,
  samples with X share of at least 0.30), and the MEO maps are made from the fleet carrier as deployed.
- **A lane vector has no array-mean phase.** It is `(R - N) w`, normalised, with `w^H v` real and positive. So
  a lane-built map cannot be set against the gold map directly; what the two share is any difference between
  parts of the array, of which Y against X is the cleanest.
- **The tracker's pol-weight phase is the conjugate of the sub-beam phase**: `psi = arg(w1 conj w0)` equals
  minus the lanes' `arg(Y_all conj(X_all))`, up to a constant. Found by trying both signs.
- Maps are per pointing (az 180.00, el 62.70) and per array configuration (dish slots 52-59 moved on
  2026-12-15 23:11Z).

## 1. The reference: the standalone antenna against IGS station DRAO

Why not absolute phase from LEO passes on the standalone alone: with one frequency the ionosphere does not
separate (1 TECU is 279 mm at 1202 MHz; fitted with MEO hand-overs the split is uncertain by 357 mm).

Method. The standalone's carrier minus DRAO's for the same satellite cancels ionosphere, troposphere, orbit and
satellite clock over 338 m. DRAO's hourly 30-s RINEX is public; its antenna (TWIVC6050 SCIS) has a robot
calibration in `igs20.atx`, applied as `y + u . PCO - PCV`. Solved together: one clock per 30-s epoch, one
constant per arc (arcs tied through the raw accumulator where the site broker restarted them, ties tested and
split where they fail), the baseline per signal, and a sky map in 15-deg cells. Signals in common: GPS L5 and
L2C, Galileo E5a and E6. No BeiDou at DRAO.

Result, 2026-12-20 to 12-22:

- 2,636 of 2,681 arcs tied; residual 5.5 mm (7.7 / 5.7 / 4.8 / 4.6 mm from low to high elevation).
- Pattern, constant and tilts removed: 2.1-2.5 mm rms per signal; mean of the four 1.54 mm rms, a signal
  scatters 1.74 mm about it. Rings within +-0.9 mm; zenith cap -0.3 to -1.5 mm.
- Two halves of the satellites agree at r = +0.24 (L5), +0.69 (L2C), +0.81 (E5a), +0.39 (E6); half their
  difference 1.4-2.7 mm. A pattern added to the data comes back at 0.81-0.92.
- Phase centre against the surveyed position used by the stack: 0.190 m west, 0.334 m north, 0.391 m below,
  relative to DRAO's RINEX header position; the four signals agree within 1 mm east, 1.2 mm north, 3.5 mm up.
- Finer than 15 deg: about 2.3 mm rms of sky-fixed structure in 3-deg cells, correlated between L5 and E5a
  (r about 0.5) and not across 50-100 MHz: reflections from metres away, at either site.

Limits: DRAO's calibration is a type mean; DRAO's own surroundings are in the difference; elevation above 15
deg; only the sky the MEOs cover; a tilt of the pattern cannot be told from a position error.

Figure: `figures/beam_crosschecks/standalone_vs_drao_1220_1222.png`.

## 2. CHORD from GuoWang alone, against the gold map

Idea (KV): a LEO crosses tens of degrees before the ionosphere changes, so over a short patch of a pass the
ionosphere, the orbit error and the satellite clock are a low-order polynomial, and what is left is the beam.
Patches tied together give a map with no reference antenna in it, less everything smoother than a patch.

Method. CHORD's GuoWang carrier on the fleet grid hops (1.0066 s), pol-0 series, against each satellite's own
broadcast orbit and clock (pages from the standalone's decoder, used only as an archive). Time is F-engine
start + hop x 5.12 us + 14.74 us in integer nanoseconds. Passes are cut into patches of 60 s with a quadratic
each; CHORD's time base is one unknown per grid hop, common to the satellites in view; a one-degree sky map is
found by alternating with that fit. Days 2026-12-21 and 12-22, which are not in the gold map (nights 12-16
to 12-20). 533,000 samples, 9,600 patches, elevation above 15 deg. Residual 6.2 mm robust (4.3 mm with 30-s
patches, 10.2 mm with 120 s).

Comparison. The gold phase is interpolated to each sample, unwrapped along the track, and both series lose the
same polynomial per patch. The null is the gold map moved by (11, 7) deg on the sky. The scale of the gold
structure in the CHORD-only series is estimated with the gold map's two halves of nights (A: 12-16/17, B: 12-18
and 12-20, each levelled alone) as instruments, which removes the bias from the gold map's own noise:
`beta = (cov(s, gA) + cov(s, gB)) / (2 cov(gA, gB))`, jackknife errors. The yardstick is the moved map added
to the data at unit scale.

| region | beta | an added pattern comes back at |
| --- | --- | --- |
| all | 0.86 +- 0.01 | 0.83 |
| elevation 15-25 | 0.40 +- 0.03 | 0.97 +- 0.06 |
| elevation 25-35 | 0.58 +- 0.04 | 0.96 +- 0.05 |
| elevation 35-50 | 0.85 +- 0.01 | 0.84 +- 0.06 |
| elevation 50-90 | 0.93 +- 0.01 | 0.78 +- 0.04 |
| 20-40 deg from the pointing | 0.94 +- 0.01 | 0.78 +- 0.06 |
| 40-90 deg from the pointing | 0.72 +- 0.01 | 0.90 +- 0.04 |
| nulls (two moved maps) | +0.10 +- 0.02, -0.02 +- 0.02 | |

- Cell against cell (8,991 cells with 12 or more samples): r = +0.74, difference 4.6 mm rms; null r = 0.00.
- The CHORD-only map by itself repeats between random halves of the passes at r = +0.37 (5.8 mm): two days do
  not make a stand-alone map.
- With 30-s patches beta is 0.71 overall, with 120 s 0.89, with the same dependence on elevation. No
  yardstick was run at those lengths.

Reading. Above 35 deg the CHORD-only series carries the gold structure at the full scale the method returns.
Below 35 deg it carries 40-60 % of it although the method returns 96-97 % of an added pattern there. The part
of the gold map that is not in CHORD's own data is 1.5-1.8 mm rms at 60-s scales (0.9-1.0 mm at 30 s, 2.5-2.6
mm at 120 s). The gold map contains the standalone's pattern by construction, and section 1 finds that
pattern at the same size, so that is the likely origin. It has not been shown directly.

Not tested: anything within 8 deg of the pointing (few patches, and the gold phase cannot be unwrapped safely
across the main lobe's edge).

Two traps. A phasor coherence per patch with a free quadratic reads 0.93 for the true map and for a moved
map alike, because the beam phase is smooth along a 60-s track outside the main lobe; it cannot discriminate.
And the test needs the pol-0 series (section 0).

Figure: `figures/beam_crosschecks/leo_only_vs_gold_1221_1222.png`.

## 3. Y against X at 1268 MHz: tracker pol weights against lane vectors

Two code paths that share nothing but the instrument. The tracker learns per satellite the weights `(w0, w1)`
that combine the X and Y sub-beams; `psi = arg(w1 conj w0)` is logged every 2 s (`fixtures/tec_1205/gauge_log.py`,
MEO bands on cx27 and cx51). The projection measures per frame a lane vector over the 128 inputs; summed over
the Y inputs and over the X inputs, with one constant per channel removed, it gives `Y_all conj(X_all)`
(`gwabs_1220/pol_sky.py`).

- Tracker: BeiDou B3I (1268.52 MHz), 2026-12-17 to 12-21, 596,000 samples of 33 satellites, directions from
  the broadcast orbits, 1.8-deg pixels in direction cosines; one constant per node, F-engine start and
  stretch of log (31), found by alternating with the map.
- Lanes: GuoWang, 1265-1272 MHz, 2026-12-19 17:21Z to 12-20 12:52Z, 511 passes, the three strongest lanes
  of a frame only.
- The pattern covers the whole circle (spread 115-135 deg).
- 802 common pixels: resultant of the difference 0.955, robust scatter 12.7 deg = 8.3 mm, 93 % within 30 deg.
  The lane map moved on the sky (four shifts): resultant 0.12-0.24, 18-28 % within 30 deg.
- Each side against itself: tracker cx27 against cx51 0.7 deg; tracker odd against even days 12.6 deg; lanes
  odd against even passes 15.4 deg. The cross difference is at the two sides' own noise.

Different satellites (BeiDou, GuoWang), different days, different code. One trap: the Jammalamadaka-SenGupta
circular correlation is not usable on a pattern this wide (it read +0.94, -0.66 and +0.08 on nested sets of
the same pixels); use the resultant of the difference, its robust scatter and a moved-map null.

Figure: `figures/beam_crosschecks/xy_tracker_vs_lanes_1268.png`.

## 4. Transfer between frequencies

The comparison asked for was gold(a) - gold(b) against the transfer map at a and b. A lane-built transfer map
has no array-mean phase (section 0), so the part that can be tested is how the Y-against-X pattern CHANGES
between two frequencies.

- Lanes: the same GuoWang records at 1195-1212 MHz (40 channels, centre 1203.5) and at 1262-1275 MHz (24
  channels, centre 1268.2), 2026-12-19 05:45Z to 14:43Z, one F-engine start. The transfer is formed per pass
  and pixel (bins of the two bands within 90 s) and averaged per pixel: 926 pairs on 595 pixels with lanes of
  rank below 6 (49 pairs with the three strongest only).
- Tracker: the `psi` maps of BeiDou B3I (1268.52 MHz) and Galileo E5b (1207.14 MHz) on cx27, 2026-12-17 to
  12-21, differenced on 1,723 common pixels.
- The transfer pattern is 45-49 deg in robust spread on both sides (the Y-against-X pattern itself 105-120 deg).
- Tracker against lanes, 470 common pixels: resultant 0.876, robust difference 24 deg (16 mm), r = +0.66,
  74 % within 30 deg. The lane map moved on the sky (four shifts): resultant 0.24-0.36, 26-31 % within 30 deg,
  r between -0.08 and +0.05. With the three strongest lanes only: 38 pixels, 18.5 deg, r = +0.83.
- For scale, in this data set: lanes against themselves (interleaved halves) 11.5 deg; tracker E5b against the
  1195-1212 lanes 13.3 deg on 992 pixels; tracker B3I against the 1262-1275 lanes 14.1 deg on 533 pixels (a
  second set of lane data that confirms section 3). A transfer is the difference of two such maps, so 19-20
  deg is expected from noise alone, before the 4 MHz between E5b and the centre of the low lane band.
- Galileo E6 (1278.75 MHz) minus E5b against the same lane transfer: 30.5 deg, r = +0.45. E6 sits 10 MHz above
  the lane band, and E6 against the 1262-1275 lanes is itself 22-24 deg where B3I gives 13-14: the pattern
  changes measurably over 10 MHz.

Limits: the two tracker bands are different constellations; one node; the tracker's low band is 4 MHz from
the lanes'; the B3I map's constants settled only to 6 deg here (the IGSO tracks tie its stretches weakly).

Figure: `figures/beam_crosschecks/xy_transfer_1203_1268.png`.

## 5. Where things are

- Standalone against DRAO: `~/gnss/builds/gwsite_1222/` (README sections 1-2; `sd_drao.py`, `stitch_x.py`,
  `sd_plot.py`).
- LEO-only map: same directory (README section 3; `grid_xc.py`, `gw_chord_model.py`, `gw_fine_c.py`,
  `finec_plot.py`; gold cells in `gold/`).
- Y against X and its transfer: `~/gnss/builds/pol_log_1223/` (`xy_cmp.py`, `psi_maps.py`, `xfer_cmp.py`,
  `xy_plot.py`, `xfer_plot.py`, `lanes_1219.sh`; `pol_log.py` logs the
  GuoWang 1202 pol weights of cx27 since 2026-12-23 00:26Z into `~/gnss/fixtures/pol_gauge_gw/cx27/`).
- Gold map: `~/gnss/builds/gwabs_1220/` (`gw_gridr.py`, `mk_abs.py`, `circ_map.py`, `cplx_sky.py`; products
  in `maps/`).

## 6. Open

- Section 2: the origin of the missing low-elevation structure, shown directly (gold minus CHORD-only cells
  against the standalone's MEO fine map; needs more GuoWang days). A yardstick at 30 and 120 s.
- Sections 3 and 4 at 1202 MHz with the tracker's GuoWang pol weights (logged from 2026-12-23) and lanes of the
  same hours; more than one node.
- The sign convention of `psi` against the sub-beam phase, from the code rather than from the fit.
