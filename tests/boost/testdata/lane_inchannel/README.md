# Real lane-dump channels for test_gnss_lane_inchannel

`lane_inchannel_cx43_1203.bin` holds three channels of one GnssN2Project lane-dump frame and the
offline reference results that GnssN2Project's `lane_inchannel` and `lane_protect` arithmetic must
reproduce. `make_fixture.py` wrote it:

    make_fixture.py cx43_as_run_1747.yaml cx43_gnss0_lanes_0000140.raw lane_inchannel_cx43_1203.bin 5958 6502 6598

## Source

- **Dump:** cx43 GPU 0, file `cx43_gnss0_lanes_0000140.raw` of the 2026-12-03 Tau A transit dump,
  first frame (seq 111640707072, 08:46:28Z, 34 s after transit). 112 stations, 128 tracker elements.
- **Config:** the as-run cx43 config of that night: stations, tracker_stations,
  elem_positions_enu, noise_model_pairs.
- **Channels:** 1163.672 MHz (37 transferred lanes, the quiet band), 1269.922 MHz (B3 / GuoWang
  1268, 29 of 45) and 1288.672 MHz (E6, 22 of 32; native and fleet lanes as well).
- **Noise model:** the dump holds none, so N on the node model's entries (the autos and the
  same-dish pairs) is the offline per-frame fit (`refine_test.py fit()`).
- **Protected source:** Tau A at the frame time, geometry only (D(f, e) with elem_steer_sign 1 in
  the N^2 frame), as the node builds it without the instrumental phase table.

## Reference

Version 2 (2026-12-04) adds the successive step's lanes and projector probes; the version 1 data
are unchanged.

The offline code (`fixtures/lane_refine_1203`: `taua_gate.py`, `xpol_test.py`, `refine_test.py`)
on Rs = R - N with the gate z > 8 and the anchor at 3 noise edges (variant z8a3): z per
transferred lane, the updated lanes (`xlanes`), and the projector of `orth()` of the lanes with
and without `protect()`, applied to Tau A's steering vector and to a random probe.

## Layout

Little-endian. Header: char[8] "LANEINCH"; int32 version (1), n, n_elem, n_pairs, n_ch, n_x;
double samples per integration, z_min, anchor, t_utc, elem_steer_sign, los[3]. Then int32
isx[n], int32 e2a[n_elem], double positions[n_elem][3], int32 pairs[n_pairs][2]. Per channel:
int32 freq_id, K, n_updated, 0; complex64 R's upper triangle (row-major, i <= j); double d[n];
complex128 s[n_pairs]; int32 xfer[K]; complex64 lanes[K][n] (as dumped); complex128 w[n]; double
z[K] (-1 where xfer != 1); int32 updated[K]; complex64 updated lanes[n_updated][n]; complex128
probe[n]; complex128 [4][n]: (I - Q Q^H) x for Q unprotected then protected, x = w then the probe.
Version 2 then adds, per channel, the successive step (`lane_inchannel_successive`, the gated
lanes strongest first, each on the block projected off the halves of those measured before it;
`successive()` in make_fixture.py, after defl_test2.py's sz8a3): int32 n_updated_s; int32
updated_s[K]; complex64 updated lanes[n_updated_s][n]; complex128 [4][n] as above for its
projector. Version 3 then adds, per channel, the same four items for each whole-vector deflation
variant (`successive_full()`, after defl_test6.py) in the order natives out as full vectors
(`lane_inchannel_native_deflate`), measured lanes out as full vectors (`lane_inchannel_full_deflate`),
both.
