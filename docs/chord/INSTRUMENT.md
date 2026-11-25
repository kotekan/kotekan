# CHORD GNSS stack: instrument facts

Measured properties of the CHORD pathfinder's signal chain that analysis depends on: the band edges, what rows G and H pass to the ADC, the beam and the grid, packet loss, and the satellites that show in the N² data. Consolidated 2026-11-25 from the memory files listed at the end. Dates are the measurement's (MM-DD, 2026). Paths starting `fixtures/` or `builds/` are under `~/gnss`; hashes are on kv/chord-gnss unless named otherwise. An open question carries the word "open" and its date.

## 1. Analog band edges

KV's description of the analog chain, 11-11, when the F-engine band was widened to 200-1600 MHz (freq_id 1024-8191). These are design values, not a measurement made by this stack.

- The analog system is designed for 300-1500 MHz, with a low-pass at 1500 MHz: only a few dB down by ~1550 MHz, ~30 dB by 1700 MHz. 1500-1600 MHz was originally an alias exclusion zone; 1600-1700 MHz folds back as 3200 − f.
- The 1500-1600 MHz bands are not for science recovery. They are useful only as GNSS (L1/E1/B1C/B1I), to feed the joint state and TEC.
- Expected, not measured (open, 11-11): Iridium (1616-1626.5 MHz) folds onto 1573.5-1584 MHz, on top of GPS L1 C/A, E1 and B1C, probably ~10 dB down.
- The low end is set by the LNA. The single-ended LNAs (rows A-F) cut off sharply a little above 300 MHz; the differential LNAs (rows G, H) run to ~150 MHz, so the 200-300 MHz sky is mainly rows G and H. On 11-18, with the VHF carriers of §2 in hand, KV put the rows G/H low end at ~100 MHz.
- 0-200 MHz is deleted at the F-engine.

## 2. Rows G and H pass VHF carriers to the ADC

Measured 11-18 on archived data (the array was dark from 11-13), in the 28 usable inputs of rows G and H, with the two GuoWang components (1202.025 and 1268.52 MHz) as the bright in-band signals.

Each component has copies shifted by ±100.68, ±127.87 and ±143.52 MHz (weak ones at 139.82 and 154.30), at −51 to −70 dB:

| Offset (MHz) | Copy over the copied component, median (dB) | VHF carrier's share of in-band power at the ADC, median | Copy above the ADC's own second-order term (dB) |
|---|---|---|---|
| ±100.68 | −56.7 | 0.38 % | 16.4 |
| ±127.87 | −65.7 | 0.08 % | 15.3 |
| ±143.52 | −58.4 | 0.54 % | 13.0 |

- Strongest copies: −51.1 dB (input 123 = H04 second pol), −51.8 (input 56 = H01), −53.2 (input 127 = H08). Rows A to F show none (median input below −73 dB).
- The copies are second order. A copy is the same fraction of whatever is copied (follow test slope 1.12 ± 0.25), and it goes dB for dB with the VHF carrier across inputs (slopes 0.74, 0.64, 0.80, biased low by the 10-17 day gap between the carrier and the copy data).
- The VHF carriers reach the ADC only in rows G and H: up to 4.8 % of in-band power in input 123, and 37 dB lower in rows A to F. With the chains off (10-15 snapshots) the carrier is absent, so it comes down the analog chain. Ferrites did not lower it.
- The ADC's own second-order term (kappa = c2 × total = 4.62e-6, from the aliased sums 2f1, 2f2 and f1+f2 seen in all inputs) is short of the copies by the last column (median 14.7 dB), so the mixer is most likely an analog stage; the data do not exclude a larger ADC coefficient for L-band × VHF than for L-band × L-band. Rows G and H are the last four of the F-engine's 16 boards (gain columns 96-127), so the row pattern alone cannot separate LNA from board. KV attributes the mixing to the LNAs (11-18): rows A-F cut below 300 MHz, rows G and H pick up the low-frequency power.
- The remedy is linear: X dB of VHF rejection ahead of the mixing stage takes X dB off every copy. Until a filter goes in, treat rows G and H as carrying copies of every bright in-band signal at those offsets.

The kappa and the last column are from the re-extraction with the right gain columns (§3). The other numbers are from the first extraction; the re-extraction left the copy levels within 0.1 dB of it. Data and scripts are in the paper repo `~/gnss/guowang_paper` (ce2494f; note `review/REPLY_GUOWANG_20261118b.md`, a930bc7): `scripts/linearity_copies.py`, `linearity_adc_snapshot.py`, `linearity_copies_figures.py`, `linearity_wide.py`, `linearity_carriers.py`, and `data/linearity_copies*`, `linearity_adc_snapshot*`, `linearity_wide*`, `linearity_carriers*`. Scratch: `~/gnss/builds/gw1202/linearity_1117/` (`passes41b` is the re-extraction).

## 3. Gain-table columns and raw ADC spectra

Found 11-18 during the work of §2.

- The vis archive's `digital_gains/gain_coeff` (1, 8192, 128) has its columns in F-engine order (board of 16, channel of 8), not correlator input order: `gain_column(i) = (i % 64 // 8) * 16 + (i // 64) * 8 + i % 8` (`scripts/linearity_extract.py`, evidence `data/linearity_gainmap.csv`, both in the paper repo). The archive's `index_map/label` is wrong for rows G and H; use the GNSS chain's array map `dish(i)`.
- Gain-route check: an input's own column against the paper's median-gain route gives +0.084 dB at 1202 and +0.001 dB at 1268 (129 passes).
- Raw ADC spectra per input are on cf06 at `/mnt/cs00/data/signal_quality_snapshots/<local time>/psd_data.npz`: `d_adc (128, 8192)` in slot order, `dish_map`, 200 integrations, from 2026-10-15 on; `summary.txt` notes the day's hardware work. They cover 0 to 1600 MHz, so they show what the vis archive cannot (below 150/300 MHz).

## 4. Primary beam at the Tau A pointing

Measured 11-12 at the Tau A pointing (el 62.70).

E-W FWHM, from the four Tau A transits 11-07..11-11 (the `cal_taua.py` track arrays, `cf06:/var/tmp/kvand-hi21/cal_11*.npz`, Gaussian plus offset):

| | 1100-1150 MHz | 1300-1350 MHz |
|---|---|---|
| pol 0 | 3.4-3.6 deg | 2.6-2.75 deg |
| pol 1 | 3.06-3.09 deg | 2.6-2.75 deg |

- The days agree to 0.1 deg. Interpolated (~ν^−1.2): 3.1 deg at 1176 MHz, 3.0 at 1202.
- N-S FWHM: 3.4-3.6 deg at 1176 MHz, along G13's track at 0.06 deg (11-03, rows A-F).
- An earlier figure of 2.48 deg had no measurement behind it.
- A satellite at 1150 km crosses the beam in ~10 s (0.30-0.32 deg/s). Five GuoWang passes 11-09..11-11, in the GNSS taps' per-second channel power (the rail recorder's `rf_chan_*.jsonl`, upstream of the projection), give a crossing of 9-9.5 s FWHM at 0.31 deg/s, ~2.9 deg along track (chain in `fixtures/paper_1112/README.md`).

## 5. Array grid

From the 10-24 position solve (gnss-broker `config/elem_positions_taua_20261024_by_dish.json`), read 11-12.

- Columns 6.300 m and rows 8.500 m apart (±3 mm): 44.1 × 59.5 m between dish centres, longest baseline 74.07 m.
- 55 dishes are solved to ~1 cm. The independent halves of the night agree to 0.4 cm horizontal, the two pols to 1.4 cm at worst.

## 6. GuoWang pass rates and projection removal

Measured 11-12.

- Pass rates, 11-08..11-11, for all 205 satellites in the TLEs, hidden ones included (`fixtures/paper_1112/gw_passrate.py`): per day 15 passes within 1 deg of boresight, 22 within 1.5, 44 within 3, 85 within 6 (the scheduler planned 84). Above the horizon at one time: median 17, max 25.
- Projection removal against the cx19 control, which runs without the projection (`gwb_*.txt`, 4 nights): GuoWang 1202 median 15-17 dB, 1268 median 9-10 dB, p90 17-21 dB; G13 GPS L2 13-21 dB. §8 has a later measurement that reads differently.

## 7. Packet loss on port 0

Measured 11-12 from recv1's subset archive (`fixtures/wideband_bringup/history/README.md`).

- Read `frac_pl` for packet loss, not `frac_lost`, which also counts SK excision (`frac_rfi`). Each file's `config_json` names a GNSS sender's host and commit; a stock config does not name its host, and the list is in node order only when all eight are present.
- History: zero loss under all GNSS builds 10-02..10-12 and 10-20..10-24 (128 inputs included; newest clean build ceb2cd57e). From the 10-25 release (412b94c0b: `--n2-project-cpus 15,19`, cross-product projection, cx47 and cx52 join) loss on port 0 only, the fleet median by build running from 0.1 % to 1.3 %, with port 1 at the stock floor throughout and no loss on any stock run (11-01..02, 11-12). cx19 (projection off) stayed clean 10-25..10-31 and lost packets from 11-02. Whole packets are dropped: the loss is uniform across a comb's channels.
- Not from this stack: 10-17..10-19, loss on all 16 combs, both ports, stock nodes included (after the power cycle).
- Cause, found 11-12 16:04Z: kotekan buffers default to `numa_node` 0, so the `gnss1_*` buffers sat on node 0 beside both NIC ports and the port-0 DPDK workers. Fix d34a91c01 (fleet-c916173b2): `bind_gnss_buffers_numa` in `gen_chord_gnss_config.py` binds `gnss<g>_*` to `host_voltage_buffer_<g>`'s node. A new stage's buffers must sit on its GPU's NUMA node. The earlier leads (the projection core, an 11-02 stage, hugepages) were wrong.
- After the fix all 8 GNSS nodes are at the stock level: NIC missed ≤ 0.0006 %, distributor drops 0. Archive check (recv1 `acq_20261112_160813`, 16:08-16:20Z, 76 bins): port-0 `frac_pl` median 0-0.0008 %, p90 0.001-0.003 %, worst bin 0.007 %, no bin above 0.1 % on any of the 16 combs, against 75 % of bins above 0.1 % on 11-02..11-11.
- Judge a build by port-0 `frac_pl` against a stock run: `history/pl_now.py` on a fresh `pl_extract.py` acquisition npz. Run `pl_extract.py` on cf05; the cf06 archive link can be saturated by other users' jobs.

## 8. Stripes in the N² waterfalls are GuoWang passes

Measured 11-19 on recv1's subset acquisition `acq_20261119_032039`, the first with 21 s bins ([CONVENTIONS.md](CONVENTIONS.md) §6). The statistic is r, the top eigenvalue `eval` (stock eigencalc, per channel per bin) over its 15-bin running median.

- The short horizontal stripes in the GNSS-band waterfalls are GuoWang (DIGUI) satellites passing within ~8 deg of boresight. Of 60 events 03:20-17:06Z, 57 match a predicted pass (`guowang_passes.find_passes`, TLE cache + `published_hulianwang.tle`) within ±16 s, less than one bin, at separations 0.07-8.3 deg. Most come from passes 2-8 deg out, in the sidelobes, which are far more frequent than the transits within 1.5 deg.
- Spectrum: always the same two blocks, 1194-1208 and 1250-1285 MHz, up to 50-80× the background. Outside them r = 1.000 at the event bins. No flags fire (`frac_rfi` 0 there).
- Timing: the satellites of one orbital plane follow ~6.3 min apart (DIGUI-190/89/189/87/188 at 06:15-06:41Z, two launches interleaved), and a new train comes every ~2 h.
- The stripes have the same strength on cx19's unprojected streams (4, 12) as on the projected ones: on this day the N² projection neither caused nor removed them. §6 gives median removals of 15-17 dB (1202) and 9-10 dB (1268) from four earlier nights; the two measurements were not compared (open, 11-25).
- Not new: `acq_20261112_160813` (10 s bins) shows the same, 8 of 8 matched within ±7 s.
- Predicted passes within 4 deg with no stripe: 4 are `no_transmission` in `builds/gw1202/constellation.json`, 4 are not in it (DIGUI-200/201/203/228), 1 is unknown (DIGUI-164).
- Open (11-19): 3 unmatched events (07:38, 08:02, 08:07Z), mild (r ~1.4) and broadband over all of 1150-1300 MHz and every stream, are something else and were not followed up.

Tools, run on cf06 with `~/gnss/venv`: `builds/stripes_20261119/{gather_meta,stripes,spec,match_gw,outside,perstream}.py` (`gather_meta ACQ_DIR meta.npz`, then the rest in that directory; `run1112/` is the 11-12 repeat). A flag mask for these passes can come from `builds/gw1202/forecast_passes.py`.

## Sources

Memory files consolidated here (`~/.claude/projects/-home-kvand-gnss/memory/`): chord-analog-band-edges.md, chord-rows-gh-vhf-copies-20261118.md, chord-primary-beam-fwhm-taua-20261112.md, chord-port0-packet-loss-history-20261112.md, chord-n2-stripes-are-guowang-20261119.md.
