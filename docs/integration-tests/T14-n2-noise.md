# T14: N2 amplitude and noise

T14 measures the N2 visibilities of a correlated source, their scatter between integrations and
the weights that `N2Accumulate` writes, and compares each with a model of int4 quantization of
correlated Gaussian voltages, within the statistical error. Level 1 (T2, T6, T8) checks phases,
products and counts, but not amplitudes or noise.

## Errors this test catches

- **Wrong amplitude**: visibilities normalized by the wrong number of samples, a lost factor in
  the accumulation, conjugated or swapped products of one polarization pair, or a correlator
  that does not see the int4 voltages as rounded (the int4 efficiency of 0.987 at 2.8 LSB is
  measured to 3e-4).
- **Wrong weights**: a variance estimator that does not estimate the variance of the
  visibilities: a missing normalization by the valid samples or the pairs, the wrong treatment
  of a pair whose frames have different counts (CHIMEv1's bias correction) or of a frame without
  samples, or weights that assume white noise.
- **Wrong noise**: a visibility scatter between integrations that differs from the model, e.g.
  because sub-integrations overlap or are dropped, or because the input noise is not what the
  generator claims (fourth moments of the noise source).
- **Lost samples**: counts that do not follow the loss, weights that do not scale with the valid
  samples, visibilities that change with the loss.

## Input

All variants start at `2^33 + 7·T` rounded up to the output alignment and have complex Gaussian noise without repetition
(`noise_period_frames: 0`) with the F-engine channel shape (sinc-Hamming, 4 taps), and a
correlated noise source (`noise_sources`, T0) with the same signal in both polarizations
(`pol` [1, 1]). Receiver noise σ_rx = 2.8/√(1 + snr) and source together give 2.8 LSB per
component, rounded to int4. Fringe stopping is off, and RFI excision is off: a strong source is
common to all inputs, so their spectral kurtoses are correlated and the feed average fluctuates
more than the thresholds assume (Level 3).

- `weak`: S/SEFD 0.03 at n = (0.05, 0.08) (5.4° from zenith), correlation r = snr/(1 + snr) =
  0.029 between any two inputs before decorrelation.
- `strong`: S/SEFD 1 at n = (0.5, 0.5) (45°), r = 0.5; on CHORD the longest baselines have
  Δν Δτ = 0.10, a bandwidth decorrelation of 1.8%.
- `loss`: `weak` with T8's random loss at 1% (`loss_seed` 8) and, in every bin, the second half of
  its second correlation frame (the counts of the first pair differ by half a frame) and all of
  its third (a pair with one frame without samples). Lost voltages are 0+0i, as the receivers
  write them (T8).

`N2Accumulate` integrates 8 correlation frames (8192 samples on the pathfinder and CHORD, 16384
on CHIME) per bin (`n2_num_subintegrations_per_bin`), 4 pairs for the variance estimate.
54 bins of the first 8 local frequencies are written (`write_decimation`).

## Models

For CHIME the check maps each N2 station from cylinder order to its beamformer
input before computing the baseline. It keeps the order of the two stations in
each written product, which fixes the sign of the imaginary part.

`cudaCorrelator` correlates the int4 voltages (`voltage_name: voltage`, CHIME `xposed_voltage`)
directly, so only the input rounding stands between the Gaussian voltages and N2. Let
W_ab(m) = E[x_a(t) x_b(t + m)*] be the covariances of the Gaussian voltages at lags |m| ≤ 3
(`kit.source_visibility` with its lag, plus the receiver noise 2 σ_rx² ρ[m] for a = b; the
F-engine autocorrelation ρ has 3 lags), element a = p D + d, σ² = W_aa(0)/2 per component, and
r = W_ab(0) / (2σ²) = r_re + i r_im. Q is int4 rounding of each component, z = Q(x_a) Q(x_b)*.

**Amplitude.** V_ab = E[z] = 2 (C(r_re) + i C(r_im)) with C = `kit.quantized_correlation`
(Mehler, T0), V_aa = 2 E[Q²]. The check compares V̂_ab / √(V̂_aa V̂_bb) per bin with
V_ab / V_aa by a least-squares gain Σ m* ρ̂ / Σ |m|² per frequency, polarization pair (pol 0,
cross-polarization including the two polarizations of one dish, pol 1) and quartile of the
baseline delay Δν |τ_a − τ_b|, with the error from the scatter of the gain between the bins.
Reported: the gain against the unrounded correlation r (the int4 efficiency), against linear
rounding (only the first term of Mehler's expansion, a_1² r: the nonlinearity), and against a
narrow-band source (the source covariance at the channel centre: the bandwidth decorrelation).

**Noise.** The variance of V̂ = Σ_t z_t / N per component is c / N with

    c = Var(z_t) + Σ_{m≠0} Cov(z_t, z_{t+m}).

For Gaussian voltages without rounding, by Isserlis' theorem,

    c_re = ½ Σ_m Re[W_aa(m) W_bb(m)* + W_ab(m) W_ab(−m)],
    c_im = ½ Σ_m Re[W_aa(m) W_bb(m)* − W_ab(m) W_ab(−m)],

so c_re + c_im = Σ_m W_aa(m) W_bb(m)*, not V_aa V_bb (white noise): the F-engine colours the
noise, and with it c / (V_aa V_bb) is 1.050 for a weak source (1 + 2 Σ_{m>0} ρ̂[m]² after
rounding). The second term splits the variance between the real and the imaginary part by the
phase of a strong source: at r = 0.5, Re V has 1.6 times the variance of Im V for a real V.

Rounding changes the fourth moments. The zero-lag term is exact
(`kit.quantized_product_moments`): with x = r + i i, the pairs (r_a, r_b) and (i_a, i_b) have the
correlation r_re, (i_a, r_b) r_im and (r_a, i_b) −r_im, and

    E[(Re z)²] = 2 M(r_re) + 2 T,   E[(Im z)²] = 2 M(r_im) − 2 T,

M(r) = E[Q(x)² Q(y)²] by Mehler's expansion of Q² (coefficients Σ_θ 2θ He_{n−1}(θ/σ) φ(θ/σ)),
and T = E[Q(r_a) Q(r_b) Q(i_a) Q(i_b)] by the expansion over the four correlations of the cycle
r_a − r_b − i_a − i_b − r_a,

    T = Σ a_{k1+k4} a_{k1+k2} a_{k2+k3} a_{k3+k4} r_re^{k1+k3} r_im^{k2} (−r_im)^{k4}
        / (k1! k2! k3! k4!),

a_n the Hermite coefficients of Q. A simulation of 2^24 samples agrees within its error (0.05%);
the Gaussian form with the rounded covariances (the "equivalent Gaussian") is 3.5% high at
r = 0.5 (5.8% for Re V when V is real). For the lags, with X the components (r_a, i_a, r_b,
i_b), g = Re z or Im z and C(m) the covariance between X_t and X_{t+m} from W(m),

    Cov(g(X_t), g(X_{t+m})) = ½ tr(H C H Cᵀ) + O(C⁴),   H = E[∂²g],

the odd orders vanish since Q is odd, and the entries of H, e.g. E[Q′(r_a) Q′(r_b)], follow
from Mehler's expansion with shifted coefficients, Σ_n a_{n+j} a_{n+k} r^n / n! / σ^{j+k}. A
simulation with a lag-1 correlation of 0.27 agrees within 0.1%; the equivalent Gaussian is off
by up to 0.9% there. For an autocorrelation, c = 2 Σ_m Cov(Q(x_t)², Q(x_{t+m})²) per component,
exact by Mehler's expansion of Q².

The scatter between the n = 54 bins, Σ_k N_k (V̂_k − V̄)² / (n − 1) with V̄ = Σ N_k V̂_k / Σ N_k,
estimates c for bins of any N_k; the check compares its sum over a class of products (the three
polarization pairs, and the autocorrelations per polarization) with that of c, per component
and frequency, with the error from the scatter of the per-bin terms.

**Weights.** `EvenOddPosDef` (pathfinder, CHORD) sums q = n0 n1/(n0 + n1) |c1/n1 − c0/n0|² over
the k pairs of correlation frames with samples in both frames (c the sums, n the counts) and
writes N k / Q; each q estimates c_re + c_im, so E[N / weight] = c_re + c_im. `CHIMEv1` (CHIME)
sums |c1 − c0|² over all pairs, subtracts |V̂|² Σ Δn² (Δn = n1 − n0) and writes N² / var;
E[|c1 − c0|²] = (n0 + n1) c + |V|² Δn² and E|V̂|² = |V|² + c/N, so
E[N / weight] = c (1 − Σ Δn² / N²). The difference of two frames' sums keeps the correlation
of neighbouring samples, so both estimators are unbiased for coloured noise, up to the
correlation across the frame boundary (3e-6). The check compares the mean of N / weight over
the bins with this, per class and frequency. A single weight is the reciprocal of an estimate
from 4 pairs, which is not an unbiased weight; the check uses N / weight. With a frame without
samples, CHIMEv1's bias correction is large for the autocorrelations: |V̂|² − |V|² times n1²
gives N / weight a scatter of about 50% per bin.

**Per product.** The time average V̄ of every product against V, with the error √(c / Σ N) per
component.

The pass rule: every aggregate (V_aa per polarization; the gains, real and imaginary, per
polarization pair and delay bin; the scatter per class and component; N / weight per class),
per frequency and as the mean over the 8 frequencies, which are independent (351 values),
within `kit.sigma_threshold` of their number (4.47σ), and every product within the threshold of
the number of products (5.6σ on the pathfinder to 6.5σ on CHIME). The products of one source
are correlated, so the aggregates use errors from the scatter between bins, which include
this; the threshold of the products is conservative for correlated values.

## Variants

| variant | source | loss | written |
|---|---|---|---|
| `weak` | S/SEFD 0.03 at 5.4° | none | 54 bins × 8 frequencies |
| `strong` | S/SEFD 1 at 45° | none | as `weak` |
| `loss` | as `weak` | 1% random, half a frame and a frame per bin | as `weak` |

Written: 54 bins of the first 8 local frequencies (`write_decimation` [8, F]), 432 correlation
frames from the first bin boundary, one frame after `2^33 + 7·T`.
