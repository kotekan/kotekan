# T0: Inputs

T0 checks the test voltages themselves. The Level 2 tests compare kotekan's outputs with models
of its inputs, so the inputs must follow those models first: the F-engine channel shape of the
noise, the int4 rounding, noise that does not repeat, the tone coefficients including the
aliases from neighbouring channels, the covariances of a correlated noise source, and drifting
tones.

## Errors this test catches

- **Wrong noise shape**: a noise filter that does not reproduce the F-engine autocorrelation
  (wrong prototype, window, taps or spectral factor), or white noise where shaped noise is
  configured.
- **Wrong noise level or distribution**: an rms that is not `noise_rms`, a table-based Gaussian
  with the wrong variance or tails, -8 in the voltages.
- **Discontinuities**: a noise filter that restarts at every frame or at the pool boundary.
- **Repetition**: noise that repeats although `noise_period_frames` is 0, or does not repeat
  with its period.
- **Wrong tone coefficients**: a missing alias, an alias with the wrong channel response, the
  wrong sky frequency (Nyquist-zone sign) or the wrong geometric phase, or `channels` that
  remove the aliases of a listed line or keep unlisted lines.
- **Wrong noise source**: a delay with the wrong sign, sky frequency or dish position; one
  delay per channel instead of one per frequency (no bandwidth decorrelation); lines of the
  neighbouring channels without their response or delay; amplitudes that are not shared by all
  inputs; the wrong power or polarization weights.
- **Block-edge artefacts**: an overlap-add window whose squares do not add to 1, gaps or double
  counting between blocks, blocks that restart at frame boundaries.
- **Wrong track**: a coefficient that is not interpolated within a frame, directions taken at
  the wrong samples, a track that is not held beyond its ends.
- **Wrong shared models** (`models`): a `kit.grid_track` with the wrong time scale, site, sign
  convention or grid axes; BB tracking beams at the wrong sample of their lifetime or at the
  wrong site (CHIME without `inst_lat` and `inst_long`); FRB2 weights that do not
  interpolate the FRB1 beams; an array factor with the wrong sign.

## Input model

`testSkySignal` (lib/testing/testSkySignal.hpp) generates the voltages.

**F-engine channel shape.** With `fengine_num_taps` M > 0, the F-engine PFB has the prototype
`h = pfb_prototype(N, M, fengine_window)` of length L = N M, with N = `num_samples_per_frame`
(16384 for the pathfinder and CHORD, 2048 for CHIME). A channel responds to a line x channel
widths from its centre with

    H(x) = Σ_r h[r] cos(2π x (r − (L−1)/2) / N) / Σ_r h[r],

the zero-phase response with H(0) = 1. The coarse samples are spaced N ADC samples apart, so
the lines of all channels f + j at offset δ alias onto δ in channel f. For white ADC noise the
output noise has the spectrum and autocorrelation

    P(δ) = Σ_j H(δ + j)² = Σ_m ρ̂[m] e^{2πi m δ},
    ρ̂[m] = ρ[m] / ρ[0],   ρ[m] = Σ_r h[r] h[r + m N],

with |m| < M and ∫ P = 1 over a channel. For the sinc-Hamming prototype with M = 4:
ρ̂ = (1, 0.15717, −0.03280, 0.00125) and H(±0.5) = 0.497 (N = 16384; N = 2048 differs in the
sixth digit).

**Shaped noise.** The generator filters complex white noise w at the coarse sample rate,

    n[t] = noise_rms Σ_{l<M} q[l] w[t − l],   Σ_l q[l] q[l + m] = ρ̂[m],

so that `noise_rms` stays the standard deviation per component. q is the minimum-phase
spectral factor of ρ̂, computed with Bauer's method: the rows of the Cholesky factor of the
banded Toeplitz matrix `ρ̂[|i − j|]` converge to q. A factor of length M exists because
P(δ) > 0 (Fejér–Riesz). The constructor checks that the float taps reproduce ρ̂ within 1e-6
and stops otherwise; the realized error is below 1e-7. For M = 4, q = (0.98571, 0.16510,
−0.03348, 0.00127). w is indexed by the absolute sample (modulo the noise period), so the
filter runs continuously across frames, and with a period of P frames also across the wrap.

**Table-based Gaussian.** With the channel shape or `noise_period_frames: 0`, w comes from
one splitmix64 hash per sample: 16 bits index a table of 2^16 Rayleigh magnitudes, 16 bits a
table of 2^16 phasors e^{2πik/2^16}. Each magnitude is the root of the mean of −2 log v over its
bin of v ∈ (0, 1], so E|w|² = 2 exactly. Without these keys the generator uses Box-Muller and
the voltages are byte-identical to the generator before the channel shape existed.

**Tones.** With the channel shape, a tone of k cycles per frame (δ = k/T) has the coefficient

    g = A w_p e^{iφ} Σ_{|j|≤2} H(δ + j) exp(−2πi ν_{f+j}(δ) τ_d)

in channel f, where `ν_{f+j}(δ) = ν_0 ± (channel + j + δ) Δν` is the sky frequency of the
line of channel f + j (`kit.sky_frequency`; minus in the second Nyquist zone, CHIME). A source
with `channels` has lines only in the listed coarse channels; their aliases into the
neighbouring simulated channels remain. The delay is τ_d = −z n·r_d / c, where z is +1 in odd Nyquist zones and −1 in even zones. `kit.tone_coefficient` mirrors this in numpy.

**Drifting tones.** A source with `track: [[seq, n_x, n_y], …]` has the direction n(seq)
interpolated linearly between the points and held at the first and the last point outside
them. In the frame that starts at t_f the coefficient is

    g(t) = g_0 + (t − t_f)/T (g_1 − g_0),

with g_0 and g_1 the coefficients above for n(t_f) and n(t_f + T). Tracks need
`noise_period_frames: 0`. `kit.track_direction` and `kit.track_coefficient` mirror this.

**Noise sources.** A source `{snr, direction, pol, active_inputs}` is the same complex
Gaussian sky noise in every dish, delayed by τ_d = −z n·r_d / c at every frequency. It is built by
weighted overlap-add (WOLA) per input: blocks of N_b = 4096 samples with a hop of H = 2048,
block b starting at sample t_0 + bH, and the window w[n] = sin(π(n + ½)/N_b). Block b of
channel f and dish d is the inverse FFT of

    Y_d[k] = Σ_{|j|≤2} H(δ_k + j) a(f + j, k, b) exp(−2πi ν_{f+j}(δ_k) τ_d),

δ_k = k/N_b in [−½, ½), times w; overlapping blocks are added. The line amplitudes a are
complex Gaussian (the table Gaussian, one hash per line, bin and block), the same for all inputs
and both polarizations, independent of the receiver noise and never repeating. Input (p, d)
gets w_p Y_d. With E|a|² = 2 snr σ² / Σ_k Σ_j H(δ_k + j)², the source has the power snr σ² w_p²
per component; its spectrum is Σ_{|j|≤2} H(δ + j)², normalized, which differs from P(δ) by
at most 3e-7 relative (|H(x)| < 2.8e-4 for |x| ≥ 2.5). Noise sources need `noise_period_frames: 0` and FFTW.

The window's squares add to 1 for overlapping blocks, and for a pair of samples m apart the
windows add to Σ_b w[t − bH] w[t + m − bH] = cos(πm/N_b) except within m samples of a block
edge; both are within 2.6e-6 of 1 for m ≤ 3. Each block is circular, but the covariance is
negligible beyond |m| ≈ 5, so the wrap does not matter. The source is therefore stationary with

    E[x_a[t] x_b[t + m]*] = 2 snr σ² w_pa w_pb Σ_k Σ_j H(δ_k + j)²
                            exp(−2πi ν_{f+j}(δ_k)(τ_a − τ_b) − 2πi δ_k m) / Σ_k Σ_j H(δ_k + j)²

(`kit.source_visibility`). For a ≠ b this is the visibility with bandwidth decorrelation over
the channel and its aliases; for m > 0 and τ_a = τ_b it is the source's autocorrelation, ρ̂[m]
to within 3e-7.

**Tracking beams.** `setBBBeams` writes one position frame per phase lifetime L; a tracking
beam at the CIRS position (α, δ) is at the grid direction of that position at the lifetime's
centre, seq + L/2, computed in double and written as float32. `kit.grid_track` models this
independently of `Telescope`: the sample s is at the UNIX time `frame0_nano` + s Δt (Δt =
`num_samples_per_frame` / `adc_frequency`, 5120 or 2560 ns), the Earth rotation angle is erfa's
`era00` with UT1 = UTC, and

    n_grid = A E R3(ERA) n_cirs,   n_cirs = (cos δ cos α, cos δ sin α, sin δ),

with R3 the rotation about the pole (`erfa.c2tcio` without precession-nutation and polar
motion), E the rows east, north and up at the site's latitude and longitude, and A the rows
`grid_x_axis`, `grid_y_axis`. The site is `origin_itrs_lat_deg` / `origin_itrs_lon_deg` for
`CHORDTelescope` and `inst_lat` / `inst_long` for `CHIMETelescope` (`kit.telescope_site`). This
is kotekan's model without an EOP table, which ignores DUT1, polar motion and diurnal
aberration; it is what the Level 2 checks compare kotekan with, not the true sky position.

## Rounding model

The voltages are rounded to integers and clamped to [−7, 7]. Let x ~ N(0, σ²) per component,
σ = `noise_rms`, and θ = ±½, ±3/2, …, ±13/2 the thresholds, so that Q(x) = −7 + Σ_θ 1[x > θ].

- **Histogram and rms**: `kit.rounding_probabilities`, P(k) = Φ((k+½)/σ) − Φ((k−½)/σ) with
  the tails added to ±7.
- **Autocorrelation**: for a Gaussian pair with correlation r, Mehler's expansion gives
  E[Q(x)Q(y)] = Σ_{n odd} a_n² rⁿ / n!, with a_n = E[Q(x) He_n(x/σ)] = Σ_θ He_{n−1}(θ/σ) φ(θ/σ),
  since d/du (He_{n−1} φ) = −He_n φ (`kit.quantized_correlation`). The leading term is
  Bussgang's (σβ₀)² r with β₀ = Σ_θ φ(θ/σ)/σ = 0.98804 for σ = 2.8. Lag m has r = ρ̂[m]; the
  shaped noise is a sum of near-Gaussian white noise, so the pairs are jointly Gaussian.
- **Correlated inputs**: inputs a and b with standard deviations σ_a, σ_b per component and
  covariance V = E[x_a x_b*] have per component pair the correlation Re V / (2σ_a σ_b) (real
  with real, imaginary with imaginary) and Im V / (2σ_a σ_b) (imaginary with real), so
  E[Q(x_a) Q(x_b)*] = 2 [C(Re V/2σ_aσ_b) + i C(Im V/2σ_aσ_b)] with
  C(r) = Σ_{n odd} a_n(σ_a) a_n(σ_b) rⁿ / n! (`kit.quantized_correlation` with `sigma_b`).
  With a noise source, σ_p² = σ² (1 + snr w_p²).
- **Tone gain**: a component of the tone is c cos ψ with c = |g|. The expected output is
  m(y) = E[Q(y + x)] = −7 + Σ_θ Φ((y − θ)/σ), and the coherent average is β(c) g with
  β(c) = (1/πc) ∫ m(c cos ψ) cos ψ dψ (`kit.tone_gain`), which tends to β₀ for c → 0 and is
  0.98665 at c = 1. The noise is the same per component, so real and imaginary parts have the
  same gain. Each input carries at most one tone, so there are no intermodulation terms.

**Pulses.** A pulse (`pulses`) is sky noise like a noise source, emitted per line with the
intensity envelope I(s) = exp(−4 ln 2 (s/FWHM)²) and dispersed with Δt(ν) = K_DM DM (ν⁻² −
ν_ref⁻²) at every sky frequency of the line: the delay at the line centre as a shift of the
emitted samples, the rest as a chirp applied by overlap-save in blocks long enough for the
largest delay spread within a line. `kit.pulse_power` gives the expected power per input and
sample, Σ_j Σ_m |g_j[m]|² a² I(s − m − k_j), from the same filters g_j. The Boost case
`sky_pulse_blocks` checks that the voltages do not depend on the block size or on how a frame
is filled, and that each channel arrives at its delay.

## Checks

The inputs are independent, so the check takes the statistical error of every mean from the
scatter between inputs (histograms: between 64 groups of inputs). All values of a variant are
compared at once, at `kit.sigma_threshold(n)` standard deviations for n values (3σ for one,
about 3.9σ for 25, 4.6σ for 800). Missing dishes are left out. On CHIME the output `voltage` is
the transposed voltage, in the same [T, F, P, D] order as on the other telescopes.

**Noise** (`noise`, `periodic`), three frames:

- The fraction of each value −7…7 against P(k); no −8.
- Lag 0 (the variance, reported as rms) and lags 1 to 3 per component against
  E[Q(x)Q(y)] for r = ρ̂[m]; and the same lags for the pairs across the two frame boundaries
  only.
- The correlation of frames k and k′ at equal samples is 0; with `noise_period_frames: 2`,
  frames 0 and 2 are byte-identical instead.
- The frame time from inventVoltage's timing statistics (reported, not checked). `noise` runs
  40 frames for it, writing only `rfi_S012tilde` after the third. It includes the waits for
  the pipeline, which copies the transposed voltage to the host on CHIME.

**Tones** (`tones`), three frames, in the same noise without repetition:

- Tone A, pol 0, every channel: A = 1, n = (0.5, 0.4), δ = 0.430, so that the
  alias of channel f − 1 has H(δ − 1) = 0.35 next to H(δ) = 0.64. The direction is far from
  zenith so that the sky frequencies of the lines differ visibly in phase.
- Tone B, pol 1: A = 1.5, n = (−0.3, 0.6), δ = −0.4, `channels` = [c₁ + 1, c₃] (c_i the i-th
  simulated channel). Channel c₁ holds only the alias H(0.6) = 0.29 of the line of c₁ + 1,
  channel c₃ only its own line H(−0.4) = 0.70, every other channel nothing.
- Per input, the coherent average M over the three frames against β(|g|) g. The noise variance
  v of a coherent average comes from 8 off-tone frequencies ±1…±4 cycles per three frames
  (orthogonal to the tone) of all inputs of that polarization. Then χ² = Σ |M − β g|² / (v/2)
  has 2 degrees of freedom per input; its error includes the error of v.
- The least-squares gain Σ (βg)* M / Σ |βg|² over all inputs and per channel with a line,
  real part against 1 and imaginary part against 0, with error √(v / 2Σ|βg|²).

**Noise source** (`source`), three frames, a source with S/SEFD 0.5, n = (0.45, 0.55) (45°
from zenith, along the diagonal of the arrays) and pol = (1, 0.7) in the same noise:

- The inputs of 64 dishes (all on the pathfinder; on CHORD and CHIME spread over the array,
  including the two with the smallest and the largest delay, 62 distinct dishes). Per segment of
  128 samples and channel the covariance of all input pairs, R_ab = mean x_a x_b*. Their
  statistical error is that of the source power realized in each segment, which is common to all
  pairs, plus the receiver noise; it comes from the scatter between the 192 (CHIME 384) segments.
- Least-squares gains Σ m* R / Σ |m|² against the model m (the rounded `kit.source_visibility`),
  real part against 1 and imaginary part against 0: per polarization pair (pol 0, cross
  polarization, pol 1), per channel and per dish (all pairs with that dish).
- **Bandwidth decorrelation**: the pairs in four quartiles of the baseline delay |Δν (τ_a − τ_b)|;
  the gain of the shortest quartile, and the gains of the others relative to it, in which the
  realized source power cancels. Reported: the relative gains against a narrow-band model (the
  full correlation at the channel centre), which the check must exclude.
- Lags 0 to 3 per polarization, against the rounded sum of receiver noise σ² ρ̂[m] and the
  source's autocorrelation.
- **Stationarity**: the overall gain and the variance per polarization at 16 positions of 128
  samples within the hop (block edges and frame boundaries fall at position 0), with the error
  from the scatter of all segments. The window property above is checked as part of the model.

**Track** (`track`), three frames, a tone with A = 1, δ = 0.2, φ = 0.5, pol (1, 0.6), held at
n = (0.2, −0.1) until 0.5 frames, then moving along x until 2.25 frames and along y until 2.5
frames, then held, in the same noise. Its speed is set so that the phase of any input changes
by at most a quarter turn per frame (highest sky frequency, dish farthest from the origin):
the track moves by 0.07° (pathfinder), 0.03° (CHORD) and 0.11° (CHIME).

- Per input and half frame, the coherent average M against the average of β(|g(t)|) g(t) over
  the half frame (16 points). The noise variance of a coherent average comes from the
  off-tone frequencies ±1…±4 cycles per half frame; the sum of the coefficients at +n and −n
  cancels the leakage of the tone's linear change within the half frame, which otherwise
  inflates the noise by 2%. χ² over all inputs and half frames, and the gain per half frame.
- Reported: χ² for the coefficient of the direction at the frame centre, without interpolation.

**Models** (`models`), the BB pipeline with lifetimes of 3 frames and 8 position frames
(about 1 s):

- Two tracking beams at fixed CIRS positions, near the grid directions (0.1, 0.05) and
  (0.3, −0.25) at the first sample, next to `bb_num_beams` − 2 fixed beams on a line at
  n_x = −0.4 (`bb_beam_layout` `manual`). The positions are fixed numbers rather than computed
  with `kit.grid_track`, so that a model error does not cancel. Every frame k has
  `fpga_seq_num` seq0 + k L, the fixed beams and all ids as configured, and the tracking beams
  equal `kit.grid_track` at seq0 + k L + L/2 within one float32 ulp. Reported: the deviation at
  the lifetime start instead, which the check must exclude.
- The written `itrs_lat_deg` and `itrs_lon_deg` equal the array centre (`origin_itrs_lat_deg`
  and `origin_itrs_lon_deg`; CHIME `inst_lat` and `inst_long`).
- T2's tone (A = 0.75 in 2.8 LSB noise) on a `track` that follows the first tracking beam
  (points from `kit.grid_track` at every frame boundary): the BB power peaks in that beam
  (`kit.bb_peak_line`). This also runs `calcBBPhase` and the BB kernel with tracking beams.
- `kit.frb2_frequencies` gives `frb2_num_frequencies` frequencies for every
  `cudaCalcFRB2Weights` command (FRB2; on CHIME also HFB2 with the `upchan_hfb` schedule), the
  count that kotekan checks its own schedule against.
- `kit.frb2_weights` at a direction where 2θ_M = 3 and 2θ_N = 2 are integers is one-hot at
  FRB1 beam (p, q) = (3, 2) within float16 rounding: U(p, M, θ) is 1 for p = 2θ and 0 for the
  other integers, since the trapezoid sum of cos(πks/M) over s = 0…M vanishes for k ≠ 0 mod
  2M. Checked at a sample of FRB2 frequencies (`kit.frb2_frequencies`).
- `kit.array_factor` equals the BB beam of the geometric phases, Σ_d g_d(n) g_d(n_b)*
  (`kit.geometric_phases`, as in T2), within 1e-9, and the number of dishes at the beam.

**Pulses** (`pulse`, `pulse_dm`), with S/SEFD 1 at the peak, FWHM 4 ms in intensity and
n = (0.3, 0.2):

- `pulse`, three frames, DM 0, the peak at the second frame boundary in every channel. The
  power per component per bin of 128 samples, averaged over the inputs, against the rounded
  variance of receiver noise plus `kit.pulse_power`, with the error from the scatter between
  channels at least five apart (they share no lines). The same for the fluence. Over the
  781 samples around the peak, the covariance of 120 pairs of 16 dishes (pol 0) against
  `kit.source_visibility` scaled by the pulse power, after rounding, from the scatter of the
  residuals between channels. The model one bin late must fail.
- `pulse_dm`, four frames, DM = 100 pc cm⁻³ in up to eight adjacent channels from the
  configured channel with the lowest sky frequency, as many as its FRB output band holds
  (CHORD: 2), referred to the second. The power per bin against the model. The error
  combines the rounded power of each input, correlated over the F-engine filter, and the
  pulse common to all inputs. At any time the dispersed pulse fills a narrow sub-band, so the
  common part uses K Σ_k p_k² over 64 sub-bands of power p_k. The model with DM reversed and
  the model without the sweep within a channel must fail.

## Variants

`noise`, `tones`, `source`, `track`, `pulse`, `pulse_dm` and `models` use
`noise_period_frames: 0`, `periodic` uses
2. All start at `2^33 + 7·T` rounded up to the output alignment, with σ = 2.8 LSB; all but `models` with the sinc-Hamming F-engine
shape with M = 4.
