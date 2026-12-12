# T15: Fringe stopping and drift

T15 follows sources that drift with the sky through N2, BB and FRB2 for several minutes of
simulated time. It checks that N2 fringe stopping rotates the visibilities of each correlation
frame as it should, that it can be switched by REST, that a BB tracking beam stays on its source,
and that fixed BB and FRB2 beams see the source drift through their response. Level 1 runs for a
few seconds with sources at fixed grid directions and fringe stopping off (T2, T9) or unchecked.

## Errors this test catches

- **Wrong fringe-stopping sign or rate**: a rotation that doubles the drift instead of cancelling
  it, a rotation at the wrong rate (wrong site, wrong time origin, wrong frequency), or none at
  all. In 10 s bins on the longest baselines these lose from a few percent (pathfinder) to all
  of the amplitude (CHORD at 1.5 GHz).
- **Wrong reference time**: phases referred to the bin start instead of its centre, which turns
  the bin-centre phase of a drifting source.
- **REST switch at the wrong time**: fringe stopping changing at another bin than the first at or
  after the posted time, or the `fringestop_enabled` metadata not following it.
- **Truncation**: the int32 accumulation of rotated floats (T6) beyond its model.
- **Tracking beams that do not track**: BB phases for a stale or wrong position, which lose the
  source as it drifts.
- **Wrong drift through fixed beams**: a beam response that differs from the array factor (BB)
  or the steered beam (FRB2) as the source passes.

## Input

All variants start 3 alignment steps (3 frames, CHIME 9) before a boundary of 240-frame bins
near `2^33`, and have complex Gaussian noise of σ = 2.8 LSB per component without repetition
(`noise_period_frames: 0`), without the F-engine channel shape, and RFI excision off. Two tones
of amplitude a (0.06 LSB per input on the pathfinder and CHORD, 0.05 on CHIME) follow `track`s of
fixed CIRS positions, computed with `kit.grid_track` for the array centre (`origin_itrs_lat_deg`,
`origin_itrs_lon_deg`; CHIME `inst_lat`, `inst_long`), with a point every 100 frames:

- A, polarization 0, δ = +0.3 channel widths: at the middle of the run on the FRB2 beam nearest
  (0, 0.01), about 0.01 from the phase centre (zenith).
- B, polarization 1, δ = −0.3: at (0.25, −0.2) at the middle of the run.

The CIRS positions come from `kit.cirs_position`, the inverse of `kit.grid_track`. A drifts by
4.7e-5 per second in n_x. The tones differ by an integer number of cycles per frame, so the
cross-polarization products hold no signal; the check uses the same-polarization cross products.

## Models

For CHIME the check maps each N2 station from cylinder order to its beamformer
input before computing the baseline. It keeps the order of the two stations in
each written product, which fixes the sign of the imaginary part.

**Visibilities.** Element e = p D + d carries β c_e(t), c_e the tone coefficient of its source
(`kit.tone_coefficient` at the track direction, linear within a frame as the generator makes it)
and β = `kit.tone_gain`(a, σ), the coherent gain of int4 rounding (the third harmonic adds 1e-9).
The noise is independent between inputs, so V_ab = β² c_a c_b*, with V_ab = E_a conj(E_b) (T2).

**Fringe stopping.** `N2Accumulate` multiplies the correlation frame centred at t by
exp(i(φ_a − φ_b)), φ_e from `Telescope::fill_fringestop_phases_1d` for the direction n(t) at t
of the CIRS point at the phase centre n0 (zenith) at the bin centre. A model with rotation sign s
uses P_e(t) = exp(−i s z k r_e·(n(t) − n0)), z the sign of the Nyquist zone (T2), k = 2πν/c at
the channel centre, n(t) from
`kit.grid_track`, and

    M_ab = (1/n) Σ_i ⟨Y_a Y_b*⟩_i,   Y_e = β c_e P_e,

over the n frames of the bin (2-point Gauss-Legendre within a frame, exact for the linear
coefficient). Since V_ab ∝ exp(i z k r_ab·n), s = +1 cancels the drift of a source at the phase
centre, s = −1 doubles it and s = 0 is no rotation. At the bin centre all three agree; they differ
by the smearing within the bin, about Φ²/24 of the amplitude for a drift phase Φ = k |r_ab·Δn|
over the bin. In 24-frame bins Φ reaches 0.05 rad (pathfinder) to 0.2 rad (CHORD); in 240-frame
bins 0.55 to 2 rad.

**Truncation.** With rotation, the int32 accumulator truncates the rotated float sum of every
pair of frames towards zero, −½ sign(S_j) per component on average for the running sum S_j after
pair j. For a weak source S_j ~ N(m_j, j σ_p²), σ_p² = S V_aa V_bb for frames of S samples, and
E[sign S_j] = erf(m_j / √(2j) σ_p) ≈ √(2/π) m_j / (√j σ_p), so the bias is linear in the frame
averages: Σ_i h_i ⟨Y_a Y_b*⟩_i with h_i = −√(S/2π) H_j / (N √(V_aa V_bb)), H_j = Σ_{k≥j} k^(−1/2)
over the P pairs, N the samples of the bin. It lowers the amplitude by 0.07% (24-frame bins) to
0.2% (240-frame bins). The check requires x = √N |M| / V_aa ≤ 0.35 at the end of a bin, so that
the cubic term of the erf stays below 4% of the bias (x ≤ 0.32 here).

**Gains.** Per bin, frequency and group of products, the least-squares complex gain
Σ w M* V̂ / Σ w |M|² with w = 2N / (V̂_aa V̂_bb): for white noise the variance of V̂_ab is
V_aa V_bb / 2N per component. The groups are the quartiles of the drift phase Φ, per polarization
(one source each). The gains of the bins with `fringestop_enabled` and of those without are
averaged over bins and frequencies, with errors from the weighted scatter of the per-bin,
per-frequency gains; the scatter agrees with the white-noise error within 1%. The expected model
(s = +1 with truncation; s = 0 without fringe stopping) must give 1 + 0i within
`kit.sigma_threshold` of the number of gains; each alternative (s = −1, 0, +1 without
truncation; on `site` also s = ±1 for latitude and longitude 0) must be excluded where the
expected model predicts it to deviate by more than twice the threshold.

**REST switch.** Check the flag in every frequency and bin. Separately, fit the
observed visibility to M_off + a (M_on − M_off) by weighted least squares. For
Δ = M_on − M_off, the error in a is 1/√(Σ w |Δ|²). Check a = 0 before bin 5 and
a = 1 from bin 5, both per bin and over each set of five bins. Combining bins
matters on the pathfinder, where the change is only about 1.75σ per bin.

**BB.** The coherent tone amplitude per written frame, beam and frequency in polarization 0,
â = Σ_t J(t) exp(−2πi k_A t / T) / T, gives the tone power |â|² − 2s², s² the noise per
component of â from the frame. The model is (β_out t)², t = G β a |Σ_d exp(2πi(ν_c n_b − ν n_A)·
r_d / c)|, G = `bb_gain` / √D (`calcBBPhase`), ν_c the channel centre, ν the tone
frequency, n_A the track direction at the frame centre, n_b the beam position (the tracking
beam at `kit.grid_track` for the centre of its phase lifetime, T0), and β_out the tone gain of the
output rounding (unity in the int8 runs) for the beam noise σ_bb² = G² D Var(Q) per component. The power averaged over
frequencies is compared per frame and beam.

**FRB2.** In the fine channel of tone A in each coarse channel (the FRB2 slot whose sky frequency
is nearest the tone), the mean of each written frame in the FRB2 beams of A's row within 4 beam
spacings of its path against A R_A + B R_B + N, with R the steered beam `kit.frb2_response` at
the tone's direction and frequency at the frame centre (T13), and A, B, N fitted per fine
channel. Tone B shares A's slot in the channels without upchannelization (U = 1), and there a
grating lobe of B reaches A's row (up to 0.85 of A's peak on CHORD, 2.3 on the pathfinder);
elsewhere its term is negligible. Errors from the time samples of the frame (`check_beamshape.pooled_errors`).

The BB and FRB2 values together pass within `kit.sigma_threshold` of their number.

## Variants

| variant | bins | written | fringe stopping |
|---|---|---|---|
| `fs` | 180 × 24 frames (181 s) | N2 every 10th bin; BB every 120th frame (36), tracking positions; FRB2 6 frames | on |
| `fs_long` | 12 × 240 frames (121 s) | N2 | on |
| `nofs` | 8 × 240 frames | N2 | off |
| `rest` | 10 × 240 frames | N2 | off, POST on from bin 5 |
| `site` (CHIME) | 8 × 240 frames | N2 | on, `inst_lat` / `inst_long` from config/fengine |

`fs` has 15 (pathfinder), 95 (CHORD) or 31 (CHIME) fixed BB beams on A's row, spaced uniformly
over A's path and two beam widths (at the highest frequency) beyond it, and one tracking beam on
A (`bb_tracking_beams`). `rest` starts with fringe stopping off and POSTs
`{"enabled": true, "valid_at_time_ns": t}` to `/fringestop_enabled` as soon as the REST server
answers, t the middle of bin 4 (jinja variable `fringestop_rest`). `site` reads `inst_lat` and
`inst_long` from config/fengine/include/fengine_chime.j2, the production CHIME setup, and leaves
them out if absent (jinja variable `inst_site`).
