# T12: Loading and quantization efficiency

T12 measures how every requantization loads its output and how much of a correlated source's
signal survives it: the int4 input, the upchannelizer (including the shared U = 128 PFB on
CHIME), the baseband beamformer (BB), the FRB1 float16 accumulation, the FRB2 interpolation
and the FRB3 quantization. It compares each with a model, within the statistical error, and
reports the loading (rms against its target, fraction at saturation) and the efficiency of each stage.
Level 1 (T3) only checks that the int4 outputs are neither mostly zero nor mostly clipped.

## Errors this test catches

- **Wrong loading**: an `upchan_gain` or `bb_gain` that does not reach its output, a window or
  gain in the wrong precision, a missing factor in the BB scale; per fine channel, a flat gain
  where the input spectrum is not flat.
- **Wrong rounding**: truncation instead of rounding, a biased rounding mode, clamping to the
  wrong range, an extra rounding step (e.g. an intermediate int8), which change the int4
  histogram, its mean or its rms at the level of 1e-4.
- **Lost signal**: a requantization that keeps less of the source than its model, e.g. a gain
  that under-loads the int4 output, or a beamformer that rounds before it sums.
- **FRB1**: missing or extra samples in the time accumulation, output and input gains other
  than the kernel's float16 constants, a biased float16 accumulation.
- **FRB2 and FRB3**: interpolation weights other than `kit.frb2_weights`, FRB3 offsets or
  scales that do not give the quantization noise of uniform rounding.
- **F-engine input**: gains that do not fit the spectrum and level of a real F-engine
  (RadioTelescopeFEngine.jl).

## Input

The generated variants have complex Gaussian noise of σ LSB per component in total (receiver
noise of σ/√(1 + snr) plus the source), with the F-engine channel shape (sinc-Hamming, 4 taps),
without repetition, and a correlated noise source (`noise_sources`, T0) at zenith with S/SEFD
`snr` per input and the same signal in both polarizations (`pol` [1, 1]). At zenith every dish
sees the source without delay, so all inputs share it with the correlation coefficient
r = snr/(1 + snr) before rounding.

`fengine` reads the file of RadioTelescopeFEngine.jl (`bin/<telescope>.jl`, 25 frames, the
production channels), with `hdf5FileReadSingleFile` as in `config/fengine`
(`data/fengine_<telescope>_init/voltage.h5`).
Use the current RadioTelescopeFEngine.jl scripts with the geometric delay −n·r/c,
conjugated channels in even Nyquist zones and 464 pathfinder frequencies.
CHIME gets its lost samples from `testDataGen`, as in `config/fengine`. The
file contains uniform ADC noise passed through a 4-tap PFB and a Cyg A-like
source at angles (0.02, 0.03) rad. The source has independent polarizations
and S/SEFD of 0.3 on the pathfinder and CHORD and 0.06 on CHIME. The input
also contains tones that clip selected channels. The check measures the
input from the written voltages: the channels whose rms exceeds the lower quartile by 20% hold the tones
and are left out of the source statistics. Before fitting the chain, check the
covariance projected onto the source direction against the injected S/SEFD after input
rounding and the cross-polarization covariance against zero.
From the other channels the check takes the rms, the lags 1 to 3 and the
source covariance between the inputs of one polarization (with the source phases
exp(−2πi ν τ_d) of the narrowband delay that RadioTelescopeFEngine.jl applies), and inverts the
rounding models below for the unrounded σ, autocorrelation ρ̂ and correlation r.

One BB beam and one FRB2 beam point at the source (`bb_beam_layout` and `frb2_beam_layout`
`manual`, the other beams at their production positions).

## Models

**Input.** Rounding to int4 gives the rounded-Gaussian variance per component and, between two
inputs that share the source, the covariance 2 C(r) with C = `kit.quantized_correlation`
(Mehler, T0). The efficiency of the input rounding is the correlation coefficient after over
that before, C(r) / (q r), with q the rounded variance: 0.987 at σ = 2.8 LSB.

**Upchannelizer: loading.** The fine channel u of factor U outputs
z(n) = (G_u/U) Σ_s W(s) exp(−2πi c_u s) x(nU + s), rounded to float16 and then to int4. Its
noise before rounding (check_upchan.output_noise, T11) follows from the input autocovariance:
the F-engine shape P(δ) and the window make it flat for U = 2 and give the edge fine channels
0.71 times the σ of the centre ones for U ≥ 16, which a flat `upchan_gain` leaves under-loaded.
The rounded Gaussian of this σ (the analytic chain) predicts the rms well, but not the fraction
at ±7: the int4 input is clipped at ±7, about 2.5σ, so for small U, where a few window taps
dominate, the output has lighter tails than a Gaussian, e.g. 0.56 of the Gaussian ±7 fraction
at U = 2 for σ = 2.8. The check therefore compares the histogram with a reference simulation:
2^27 samples of Gaussian noise with the input's σ and ρ̂ (the generator's spectral factor),
rounded to int4, upchannelized with the window and the float16 gains (polyphase FFT in
float64), rounded to float16 and then to the nearest integer, clamped. Per fine channel the
rms², the ±7 fraction and the mean are compared with the simulation; the errors combine the
scatter between 64 time segments of the data and between the 32 chunks of the simulation.
Reported: the analytic chain, the edge/centre ratio and the design target of #1784, the rounded
Gaussian of 0.8 √(Σ W²/U) σ_in, i.e. 2.0 LSB for white input of 2.8 LSB.

**Upchannelizer: efficiency.** The source covariance between two inputs after the
upchannelizer, before rounding, is the filtered input covariance (output_noise of the
cross-covariance 2 C(r ρ̂[l]) at lags l < 4: the source has the shape of the receiver noise).
After rounding, the Gaussian chain gives the rounded bivariate Gaussian (`rounded_product`, an
exact integral over one variable of the conditional mean of the other) for a strong source
(correlation ≥ 0.05), and 2 g c for a weak one, with c the covariance per component and g the
linear gain of the output rounding: g = E_c[m(c)²] / σ_c², m(c) = E[Q(z + c)] from the
simulated distribution of z, smoothed by the source component c (Bussgang's β0² for Gaussian z).
The measured covariance is (|Σ_d w_d* Q_pd|² − Σ_d |Q_pd|²) / (D (D − 1)) per polarization, with
the source phases w_d, and for the generated source also the product of the two
polarizations' sums. Its least-squares gain against the model, times the model's correlation
coefficient after over before the output rounding, is the measured efficiency of the
upchannelizer; times the input efficiency, that of the sky.

**BB.** The beamformer forms J = clamp((S Σ_d A_d E_d + 2²³) >> 24), component by
component (T4). The clamp is ±127 on the pathfinder and CHORD and ±7 on CHIME.
The check verifies S = round(`bb_gain` 2²⁴ / √Σ_d |A_d|²) for the written weights A.
The unrounded voltage y has variance
(S / 2²⁴)² (Σ_d |A_d|² (v − c) + |Σ_d A_d w_d|² c), where v and c are the rounded
input variance and covariance. The check uses three models.

- y Gaussian, with the Edgeworth correction of the inputs' kurtosis (the rounded inputs are
  platykurtic), for beams that the source hardly reaches;
- a Gaussian mixture over the source for beams in which the source has more than 1% of the
  power: given the source s, the beam is Gaussian with the mean (S / 2²⁴) Σ_d A_d m(s w_d) and the
  summed variances, m(u) = E[Q(u + n)] per component, which compresses a strong source; the
  average over s (a grid of 25² or, above 50% source power, 81² points over ±5σ) gives the light tails
  of a beam that the int4 input compresses;
- for a beam whose phases are the same real integer for all dishes (a beam at zenith on a source
  at zenith), the exact distribution: given s, the inputs are independent, the sum has
  their convolved distribution. Apply the scale, rounding and clamp to every possible sum.

The polarization product E[J0 J1*] of the source beam measures the source in the beam; its
correlation coefficient after over before the final rounding is the BB efficiency.

**FRB1.** For output factor U, the kernel sums B = I/U adjacent PFB bins of factor I,
over T = 192/I time samples (384/I for CHIME). Parseval gives the sum over the 2M × 2N
beams as 4MN |fp16(input_gain W)|² fp16(output_gain) Σ_{t,b,p,d} |Ē|², with
input_gain = 1/(2√(MN)) and output_gain = 1/(T B).
The check recomputes this sum from the written upchannelized voltages (U = 1: the coarse
voltages) for every FRB1 sample and fine channel they cover. Each beam value carries random
float16 roundings, of T B accumulations and about 16 others, of relative variance 2^−22/3 each;
every beam sum must agree within the pass rule with this error, and the mean deviation, the
float16 bias of the accumulation, must be below 2^−11.

**FRB2.** FRB2 = Σ_{q,p} W2[f, r, q, p] I1[t, f, q, p] with W2 = U(q) U(p) from `kit.frb2_weights`
at the written beam positions and `kit.frb2_frequencies`, for 16 beams including the source beam.
`kit.frb2_weights` computes U(p) and U(q) with the kernel's float32 cosine recurrence
(`lib/cuda/cudaCalcFRB2WeightsKernel.cu`), which differs from the cosine sum at the 1e-4 level
for M = 256. The kernel accumulates in float32 (`accumulate_float32`), so FRB2 must agree within
half a float16 spacing of the output and one float16 spacing of every weight.

**FRB3.** The quantizers' CPU versions (`cpu_quantize4_chunk`, `cpu_quantize8_chunk`), which
the code calls the reference for the GPU kernels, round y = (x − offset)/scale in float32 with
the stored float16 offset and scale to the nearest integer and clamp it. Every FRB3 code must
equal this, except where y lies within 1e-4 of a rounding tie (the float32 resolution of y).
Reported: the quantization noise against that of this correct rounding, against scale²/12 below
saturation (uniform rounding; not exact when the step is only a few float16 spacings of FRB2, as
for CHIME's 8-bit codes), and the efficiency σ²_FRB2 / (σ²_FRB2 + noise) per beam and
frequency. CHIME stores an offset and scale for each 16 × 16 frequency and time
chunk. The checker uses baseband order and rejects reserved codes, invalid parameters
and differences larger than one code, including at ties.

The statistical comparisons use `kit.sigma_threshold`. The FRB1 bias, FRB2
interpolation and FRB3 reconstruction have separate rounding bounds.

## Variants

| variant | input rms | source (S/SEFD) | purpose |
|---|---|---|---|
| `rms1.5`, `rms2`, `rms2.8`, `rms4` | 1.5, 2, 2.8, 4 LSB | 0.5/D at zenith | loading; efficiencies in the linear regime (D·snr = 0.5 in the BB source beam) |
| `frb` | 2.8 LSB | 0.02 | compression point (100 Jy FRB) |
| `bright` | 2.8 LSB | 0.3 (CHIME 0.06) | compression point (Cyg A) |
| `fengine` | RadioTelescopeFEngine.jl | 0.3 (CHIME 0.06) at (0.02, 0.03) rad | an independent F-engine |

The generated variants start at `2^33 + 7·T`, `fengine` at the file's first sample (0). Written:
3 frames of the upchannelized voltages (every U, CHIME U = 128) and of BB, the BB phases
and scales, 1 frame of FRB1, FRB2, FRB3 with offset and scale, the FRB2 beam
positions, and the voltage (4 frames where FRB1 has U = 1 channels, otherwise 1).
