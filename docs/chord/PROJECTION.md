# CHORD GNSS stack: the N² projection

What the N² projection does on the nodes, what it records, how its result is measured and what limits it. Consolidated 2026-11-25 from the Claude memory files and analysis notes named at the end of each section. Dates are when a fact was measured; commit hashes are on kv/chord-gnss. The lane contract (what a lane is, how lanes travel between nodes) is in [../CHORD_FLEET_LANES.md](../CHORD_FLEET_LANES.md); open issues are in [../CHORD_BUGLIST.md](../CHORD_BUGLIST.md).

## 1. The stage

**`GnssN2Project` replaces each live channel's N² block V by (I − QQᴴ) V (I − QQᴴ), in the copy `N2Accumulate` reads.** Q holds the channel's lane directions, orthonormalised: one lane is a tracked satellite's per-element response on that channel. The search and tracking chains read the unprojected data. Only channels in `live_freq_ids` are written (5939-6626, 1160.0-1294.1 MHz; 43 live channels per GPU on the decimated comb).

**As run since 2026-11-25: source lanes, `k_lanes_max` 40, `lane_rank_min_rel` 10, `fleet_lanes`, `lane_resteer`.** About 27 lanes per live channel and 27-28 fleet lanes per GPU; 113 stations (a fresh render of the station list gives 112). A lane is a 0.5 s average of the steered prompt row. With source lanes the `eigen_channels` list only feeds the `null_db` metric.

**cx19 is the control: its comb phases (freq_id mod 16 = 4 and 14) are not projected.** Every comparison of projected against unprojected sky uses those two phases against the other 14.

**One projection per 42.0 ms frame (verified 2026-11-25).** `samples_per_data_set` = `sub_integration_ntime` = 8192, so a frame holds one integration: 23.79 frames per second, about 500 per 21 s N² bin. A lane moves within a bin, so the bin's N² is an average over about 500 different projectors (section 3).

**Fringe smear inside one 42 ms integration is not the limit: a GuoWang satellite overhead smears to −32 dB, a MEO satellite to −66 dB (1202 MHz, 74 m baseline; 2026-11-24).**

**The channel loop runs on `num_workers` OpenMP threads; 2 per GPU fit the frame period (#225, 2026-11-25).** Gauge `kotekan_gnss_n2project_frame_ms`: 27-31 ms of the 42 ms period fleet-wide with 2 workers (cpus 15+47 and 19+51), 30-37 ms single-threaded. The node's `log_level` is WARN, so the stage's INFO lines do not appear; read the gauges.

Sources: chord-gnss-n2project-stage.md, chord-projection-handoff-20261125.md, chord-225-n2project-threading-parked-20261120.md, fixtures/deproj_1124/README.md (third pass)

## 2. The stock N² this lands in

**The N² files are fringestopped within each 21 s bin since 2026-11-19: check `/fringestop_enabled` per file.** See [CONVENTIONS.md](CONVENTIONS.md) section 6.

**RFI excision can remove the GNSS bands from the N²: read `frac_lost` per file before using any day, and use only (channel, bin) with `frac_lost` < 0.05.** From about 2026-11-20 21:30 UTC to the node cycle of 2026-11-25 01:55 UTC the GNSS bands read `frac_rfi` near 1: on 2026-11-22 only 7-22% of (channel, bin) kept `frac_lost` < 0.05 (L5 0.20, E5b 0.22, L2 0.07, B3I 0.07, E6 0.18; out of band 0.95-0.99). The files' `rfi_frame_excision_enabled` (the second-stage `RfiFrameMask`, switch `/rfi_second_stage_enabled`, which has no GNSS exemption) reads 1 from 2026-11-21 to 2026-11-24 about 18:00 UTC and 0 after, but the loss lasted until the nodes restarted. From the acquisition of 2026-11-25 05:40 UTC `frac_rfi` is 0 in 1160-1294 MHz and every (channel, bin) is kept.

**Tap channel 5971 (1166.2 MHz) clips 95% of the day: leave it out of any "no clipping anywhere" selection.**

Sources: chord-n2-fringestop-on-20261119.md, chord-deproj-quiet-vs-rail-20261124.md

## 3. The mean-projector record

**`N2Accumulate` records, per bin and live channel, C = Σ nₛ Qₛ Qₛᴴ / Σ nₛ over the accepted frames (93bc715f1, on the nodes since 2026-11-25 02:05 UTC).** `GnssN2Project` writes each frame's Q into `basis_buf`; `N2Accumulate` reads it (`in_proj_basis_buf`) and writes one frame per bin (`out_proj_mean_buf`), in the output's station order, with the same fringestop phases as the visibilities. The bin's mean projector is I − C. A bin with no free output frame is dropped and counted (`kotekan_N2accumulate_proj_mean_dropped_total`).

**Files: `/tmp/gnss/projmean/<node>_gnss{0,1}_projmean_NNNNNNN.raw` on each node, 171 bins of 21 s per file.** `rawFileWrite` puts a 4-byte metadata size before each frame. Frame size = 64 + 4n + n_slots × (16 + 4n(n+1)) bytes: 2216908 at n = 113 with 43 slots (2178032 at n = 112). The layout is in `N2Accumulate.hpp`. Reader: `fixtures/deproj_1124/projmean_read.py` (pass the frame size).

**How to judge a record: C's eigenvalues lie in [0, 1], its trace is the mean lane count, and `n_valid` matches the visibilities' normalisation.** Checked on 7 nodes on 2026-11-25 (`fixtures/deproj_1124/pmcheck_1125.py`).

**Why it is needed: the projection leaves an imprint −σ²QQᴴ in the noise, and the bin average of 500 moving projectors is not a projector.** In synthetic tests (blank-sky matrices through moving lanes, 2026-11-24) the recorded C takes the beam statistic of section 5 from 119-1927 back to 2.0-2.9, against 1.5 for blank sky; the per-frame weights are not needed. The same test on recorded sky has not been done.

Sources: chord-proj-mean-record-20261124.md, fixtures/deproj_1124/README.md (fourth and fifth pass)

## 4. The lane dump

**With `lane_dump_buf` the stage writes every lane candidate and its verdict, one frame every 2 s, into `gnss{0,1}_lanedump_raw`; a `FrameWindowGate` (`gnss{0,1}_lanedump_gate`) passes them to disk only inside an armed window.** Arm with a POST to `<gate>/arm` with `{"start_seq", "end_seq"}`; files land in `/tmp/gnss/lanedump`. The stage never waits on the dump (`kotekan_gnss_n2project_lane_dump_dropped_total`). The dump is the direct test of why nulls go away at a bright pass (section 6).

Sources: chord-projection-handoff-20261125.md, GnssN2Project.hpp

## 5. Measuring the result

**Eigenvalue measure: per (channel, bin), the eigenvalues w of the N² matrix whitened by the per-input noise.** The noise is fitted on the control channels (factor model) and interpolated in log over frequency, so the noise level is 1. R = Σ over w > 1.25 of (w − 1)/n is the coherent power above the noise per input; `top` = (w₀ − 1)/n; K counts w < 0.5 (nulls); D = Σ over w < 1 of (1 − w)/n is the noise power removed. Scripts: `fixtures/deproj_1124/` (`run_all.sh`, `summ2.py`, `table.py`).

**The measure's floor is about −15 dB: 1297-1312 MHz, where nothing is projected, reads R = −14.8 dB.** The noise bulk is not flat (1.15 down to 0.77: crosstalk and sky). A residual below the floor needs a differenced measure.

**Rail class per bin comes from the tap-channel clip records (`fixtures/obs/rf_chan_<date>.jsonl`): "quiet" = no clipping in any tap 5972-6626 within ±10.6 s.**

**Beam statistic y: the variance of adjacent quiet-bin differences of a formed beam, in thermal units (`beamfit.py`); blank sky gives 1.5.** Thermal reference: SEFD per dish 12.5 kJy, 19-21 mJy per 10-minute block.

Sources: fixtures/deproj_1124/README.md, chord-deproj-quiet-vs-rail-20261124.md

## 6. Results

**Quiet bins (2026-11-20, 561 bins = 20% of the day): L5 and E5b reach the measure's floor; the other bands sit at −9 to −14 dB.** Median coherent power per input, dB re the noise:

| band | control | projected | suppression | K | noise removed |
|---|---|---|---|---|---|
| L5 | −4.8 | −14.9 | 9.9 | 31 | 33% |
| E5 gap | −8.0 | −12.0 | 4.0 | 29 | 30% |
| E5b | −5.3 | −18.2 | 12.8 | 28 | 33% |
| L2 | −7.1 | −12.8 | 5.8 | 32 | 33% |
| GLONASS L2 | −7.9 | −10.6 | 2.7 | 9 | 13% |
| B3I | −3.3 | −8.9 | 5.5 | 26 | 29% |
| E6 | −5.8 | −12.3 | 6.5 | 12 | 17% |
| E6 upper | −7.8 | −14.1 | 6.1 | 16 | 18% |

The L5 and E5b suppression is a lower limit: there is little left to remove. About 30 nulls cost a third of the noise power. All 14 projecting comb phases agree within about 1 dB. 61% of bins have no clipping in L5.

**While a band rails, the bright satellite still goes down 23-25 dB, but the other nulls go away.** L5 by the band's own clip fraction (2026-11-20):

| clip fraction | bins | control R | projected R | K | D |
|---|---|---|---|---|---|
| none | 1750 (61%) | −4.7 | −14.9 | 31 | 33% |
| < 1e-3 | 663 (23%) | −1.0 | −14.2 | 27 | 31% |
| 1e-3..1e-2 | 155 (5%) | +4.8 | −11.7 | 21 | 24% |
| > 1e-2 | 285 (10%) | +9.8 | −8.2 | 7 | 13% |

Above 3e-2 there are no stable nulls. Why the nulls go away is not established: it fits #229 (lanes carrying the bright source dropped as duplicates), but near-far contamination of the lanes has not been separated from clipping.

**Blank-sky beams in E5b stand 42 / 91 / 46 σ above thermal (1197-1202 / 1202-1207 / 1207-1212 MHz; 2026-11-20 data).** Median y by band, projected (control): below 1202 MHz 11955 (36987); 1202-1208.1 9672 (226103); 1208.1-1212.3 872 (123074); above 1212.3 1036 (27711). An ideal projection of 24 MEO lanes gives 121; with GuoWang above 10° added, 1927.

Sources: fixtures/deproj_1124/README.md, chord-deproj-quiet-vs-rail-20261124.md

## 7. What limits it

**By band (2026-11-24):**
- Above 1208 MHz the floor is the node's own unrecorded imprint, about 8 times the ideal (#243). The mean-projector record is the fix.
- 1208.1-1212.3 MHz: GPS L2 sidelobes, which have no lane.
- Below 1208 MHz: GuoWang power and the imprint of the GuoWang lanes.
- 1268 MHz: no GuoWang chain, so no lane.

**By mechanism (2026-10-29):**
- Laned bands reach 13-17 dB (L5 13.5 median, 16.7 p90; E5b 13.3, 17.5; L2 on the phases holding L2C 14.3, 19).
- Unlaned signals stay: GPS L2 on the phases without L2C 2.2-3.2 dB; GLONASS L2 5-7.7 dB with 2-4 lanes; B3I 6-6.7 dB, its floor GuoWang; E6 10.7, 15.
- A bright pass rails the F-engine's 4-bit quantiser: odd-order products appear, the other chains lose steering and the lane count falls from about 25 to 3.
- The crosses and autos carry the imprint −σ²QQᴴ.

Sources: chord-deprojection-limits-20261029.md, fixtures/deproj_1124/README.md (second to fourth pass)
