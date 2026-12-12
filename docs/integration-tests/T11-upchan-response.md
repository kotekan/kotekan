# T11: Upchannelizer response

T11 measures the complex response of every fine channel of every upchannelizer to a tone, as
a function of the tone's offset in the coarse channel, and compares it with the window model.
It also checks the leakage of a line into the neighbouring coarse channels, how the fine
channels of adjacent coarse channels tile the band, and the response in time to a tone that
switches on and off. Level 1 (T2) checks only the fine channel and phase at one offset.

## Errors this test catches

- **Wrong window**: a different taper (Hamming instead of Hanning), cutoff or number of taps,
  a window in the wrong precision, or a window not normalized by 1/U.
- **Wrong fine-channel frequencies**: a fine channel whose centre is shifted, mirrored labels,
  a wrong `freq_upchan_index`, or a wrong sky frequency in the second Nyquist zone.
- **FFT errors**: a wrong twiddle factor, which leaks fine channels into each other or adds a
  phase; a wrong `upchan_gain` per fine channel or in the wrong precision.
- **Wrong time alignment**: a window that starts a sample early or late against the output
  label, which shows in the phase of every offset and in the edges of a windowed tone.
- **Aliases**: lines of neighbouring coarse channels with the wrong channel response, or the
  wrong fine channel in the neighbour.

## Signal model

The input is complex Gaussian noise of σ = 2.8 LSB per component with the F-engine channel
shape (sinc-Hamming, 4 taps, `fengine_num_taps`), without repetition (`noise_period_frames:
0`), and weak tones from zenith, rounded to int4 (T0). A tone of amplitude A at δ cycles per
sample (k cycles per frame) has the coefficient (`kit.tone_coefficient`)

    g = A Σ_{|j|≤2} H(δ + j)

in a coarse channel whose neighbours also carry the line, and A H(δ + j) in a channel whose
neighbour f + j alone carries it (`channels`). The upchannelizer of factor U outputs for the
output sample labelled L (T2)

    Ē_u = β_out G_u β_in g exp(2πi δ (w − t0)) R_u(δ),    w = L − (M − 1) U / 2,
    R_u(δ) = (1/U) Σ_{s<MU} W(s) exp(2πi (δ − c_u) s),     c_u = (u − (U − 1)/2) / U,

with W the sinc-Hanning window (`kit.upchan_window`), M = 4, G_u the float16 `upchan_gain`
(0.8 √U rounded), and β_in, β_out the int4 tone gains of the input (σ = 2.8: 0.988) and of the
output (`kit.tone_gain`, which includes clipping at ±7). R_u depends only on the offset from
the fine-channel centre, x = U (δ − c_u) fine-channel widths, and is periodic in δ with period
1. |R(0)| = 1.0127 (+0.11 dB), |R(±½)| = 0.501, |R(±1)| = 0.0061 (−44 dB), and |R| falls
below 2e-4 (−75 dB) beyond two fine channels.

**Coherent estimate.** Per input i, fine channel u and coarse channel f, the time average
M = ⟨Ē exp(−2πi δ (w − t0))⟩ over N output samples. The inputs of one group share one tone,
and the estimate of R_u(δ) is the least-squares combination over the group's inputs and the
channels, R̂ = Σ m* M / (G_u Σ |m|²) with m = β_in g, compared with β_out R_u.

**Noise model.** The int4 input noise has the per-component autocovariance c(l) at lags
l ≤ 3: the rounded-Gaussian variance at lag 0 and `kit.quantized_correlation(σ, ρ̂[l])`
otherwise (T0). The upchannelizer output of fine channel u, z(n) = Σ_s h_s x(nU + s) with
h_s = (G_u/U) W(s) exp(−2πi c_u s), has the autocovariance

    C(m) = (G_u/U)² Σ_l 2 c(|l|) exp(2πi c_u (mU − l)) A(mU − l),   A(k) = Σ_s W(s) W(s + k),

so a coherent average over N samples has the variance S(δ U) / N per complex value, with
S(f) = β0² Σ_m C(m) exp(−2πi f m) + 2 (q − β0² σ_z²) its spectral density: the filtered noise
at the tone frequency, times the Bussgang gain β0 of the output rounding, plus the white
rounding noise (q the rounded variance of σ_z² = C(0)/2). This is the error of every R̂, half
per component. The PFB factors are 16, 32 and 64 for CHORD and the pathfinder.
CHIME shares a single U = 128 PFB between FRB and HFB.

## Checks

The pass rule: every value against its model within `kit.sigma_threshold` of the number of
values compared, complex values per component (5.4σ to 5.8σ here).

**`offsets`.** One tone per group of inputs, in every coarse channel, at δ_k = frac(k φ) − ½
(φ = (√5 − 1)/2, k cycles per frame rounded), so that each fine channel of every U sees
offsets at many fractional positions; δ_0 = −½ is the coarse edge. 128 groups of one input on
the pathfinder, 512 groups of two (CHORD) and four (CHIME) inputs. A = 0.3: a tone at a
fine-channel centre reaches 0.81 √U A = 2.75 LSB at U = 128 in 2 LSB of noise.

- R̂_u(δ_k) for every U, u and k, real and imaginary part.
- The least-squares gain of all R̂ of one U against the model, and per bin of |x|: centre
  (|x| < 0.1), fine-channel edge (0.4 to 0.5, the scalloping), neighbouring fine-channel centre
  (0.9 to 1.1, the leakage), stopband (≥ 2).
- Per offset, Σ_u |R̂_u|² against Σ_u |R_u|², which ranges from −3.0 dB at the fine-channel
  boundaries to +0.11 dB at the centres: the window is amplitude-complementary.
- The peak of every fine channel: the shift Δ_u of R_u that fits |R̂_u| near the peak
  (|x| ≤ 1), against 0, and the sky frequency `kit.sky_frequency(c, c_u + Δ_u/U)` against
  that of `freq_upchan_index` (falling with u on CHIME).
- A phase φ of the odd input samples: R̂ − R against (e^{iφ} − 1)/2 (R_u − R_{u+U/2}), since
  R_u − R_{u+U/2} is twice the odd samples' part of R_u. Such an error rotates every fine channel
  by φ/2 and adds an image of fine channel u + U/2. Its real part is part of the pass rule, the
  rotation must be 0 within `kit.sigma_threshold` of the number of upchannelizers.

**`adjacent`.** `frequency_channels` replaces the channels of each U band by as many
consecutive channels, centred on the configured channels of each FRB output band.
The tones are at 0.3 ≤ |δ| < 0.5,
alternating in sign, and group k has lines only in the channels c with c ≡ k (mod 3). The
line channel and each neighbour are checked on their own: channel c with H(δ), channel c − 1
with the alias H(δ + 1) (strong for δ < 0) and c + 1 with H(δ − 1) (δ > 0), at the same fine
offset δ (where |H| ≥ 0.02). Also:

- The gain of each class against the model, the peaks as in `offsets`, and the odd samples.
- The fine-channel centres of consecutive channels (from the metadata, `kit.sky_frequency`)
  are spaced Δν/U, also across the coarse-channel boundaries, and the measured peaks of fine
  channel U − 1 of c and 0 of c + 1 are one spacing apart within their error.
- Band tiling (reported): per line, the power of the fine channels of the line channel and its
  neighbours whose centres lie within two fine channels of the line's sky frequency, relative
  to A². This includes the F-engine response and the scalloping of the fine channels.

**`edge`.** T1's tone at T2's offset (19.5/64, CHIME 39.5/128), A = 0.6, time-limited, in
16 groups of inputs whose windows start 1000 + 17 g samples into two consecutive frames and
last 3000 + 5 g samples, so that the edges fall at 16 positions relative to the output samples.
Per group, output sample near an edge and fine channel, the coherent average over the group's
inputs and the channels against

    (1/U) Σ_s W(s) exp(2πi (δ − c_u) s) [w + s inside the window],

the partial sum of the window, with the int4 output rounding of every sample
(E[Q(y + n)] = −7 + Σ_θ Φ((y − θ)/σ_z), which also models the clipping of CHIME's HFB
plateau). Reported: the least-squares gain over the samples on the slopes of the tone's fine
channel (5% to 95% of the plateau).

## Variants

| variant    | input                                                                    | frames written |
|------------|--------------------------------------------------------------------------|----------------|
| `offsets`  | one tone per group at δ_k = frac(k φ) − ½, A = 0.3, all channels         | 8              |
| `adjacent` | consecutive channels; 0.3 ≤ \|δ\| < 0.5, lines in every third channel     | 8              |
| `edge`     | windowed tone, A = 0.6, 16 groups, two windows each                      | 3              |

All start at `2^33 + 7·T` (rounded up to the CHIME output alignment), with σ = 2.8 LSB, the
F-engine shape and the production gains. Only the upchannelizer outputs are written
(`upchan_U<U>_voltage`).
