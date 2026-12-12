# T13: Beam sensitivity and FRB2 beam shape

T13 measures how much of a source the BB, FRB1 and FRB2 beams keep, how the FRB1 and FRB2
(on CHIME also HFB1 and HFB2) beams respond to a source at any position, and the statistics of
the noise in the FRB1, FRB2 and HFB1 intensities. Each is compared with a model within the
statistical error. Level 1 (T2, T7) only checks that the peak is in the right beam.

## Errors this test catches

- **Lost sensitivity**: a beamformer that keeps less of a source than the T12 efficiencies and
  the array factor predict, e.g. wrong phases for some dishes, a beam that points slightly off,
  or BB phases that smear the band more than one phase per coarse channel does.
- **Wrong FRB2 interpolation**: weights at the wrong frequency (the coarse channel instead of
  the fine channel, or the wrong order of the fine channels in a Nyquist zone), at the wrong
  position, or in the wrong precision. These shift the FRB2 beams in proportion to their angle
  from zenith and leave every Level 1 peak check intact near zenith.
- **Wrong FRB1 beams**: a mirrored or sheared beam grid, wrong dish cells, wrong twiddles,
  which change the response between FRB1 grid points.
- **Wrong noise statistics**: FRB1 beams with different gains, a time integration over the wrong
  number of samples (the χ² degrees of freedom), the wrong overlap of neighbouring beams, or
  FRB2 weights that correlate the beams differently than W2 G W2ᵀ.

## Input

All variants start at `2^33 + 7·T` rounded up to the output alignment and have complex Gaussian noise of σ = 2.8 LSB per component
without repetition (`noise_period_frames: 0`).

- `noise`: the noise alone, with the F-engine channel shape (sinc-Hamming, 4 taps).
- `zenith`, `far`: noise with the F-engine shape plus a correlated noise source (T0) with
  S/SEFD 0.5/D per input, the same in both polarizations, at zenith and far from zenith:
  n = (0.35, 0.35) (30°) on the pathfinder and CHORD, 58° north on CHIME. One BB beam and one
  FRB2 beam point at the source (`manual` layouts: the production grid moved so that its beam
  nearest the source, or nearest the grid centre, sits on it; CHIME's BB column (±43.6°) moves
  its top beam onto the source, since moving the centre would put beams below the horizon),
  and the beams farthest from it are replaced by beams midway to its neighbours (4 BB, 8 FRB2).
- `shape`: noise without the F-engine shape, and one tone per FRB2 fine channel at its centre,
  restricted to its coarse channel (`channels`), with amplitude 0.4/√U LSB. The tones sit around one FRB2 beam far from zenith (the production
  grid moved to n = (0.35, 0.35); CHIME: its production beam nearest 58° north), at offsets of
  −1 to 1 FRB1 beam spacings in steps of 1/4 along M and N (81 positions), and midway to its 8
  neighbours. The offsets are assigned to the fine channels with a stride of 37, so every U and
  the band samples different parts of the beam.
- `shape_hfb` (CHIME): as `shape` for the HFB, around production HFB2 beam 966 (40.0° north),
  1024 tones in the fine channels u < 64 of each coarse channel, so that the U = 128 image of
  fine channel u + 64 (T11) holds no tone.

## Models

**Input and upchannelizer.** The int4 input and the upchannelizer follow T12: the source
correlation of two inputs in fine channel u after the output rounding is x_u times the
variance of an input, with x_u from the T12 chain (`check_loading.upchan_source_model`: the
filtered source covariance and the linear gain of the output rounding, or C(r)/q
for the direct U = 1 path). For grouped PFB bins the check sums signal and noise
powers separately, then forms their ratio.

**Source lines.** The source spectrum in a coarse channel is described by its lines j = −2..2
(the alias lines of the F-engine channel shape) in 32 bins per channel width: line j at offset
δ has the sky frequency ν_{c+j}(δ) and, in fine channel u, the power Σ H(δ_k + j)² |R_u(δ_k)|²
over the noise-source bins δ_k of the bin, normalized per fine channel (BB: |R| = 1).

**BB.** `check_loading.bb_model` with the source spectrum: the source power in beam b before
rounding is Σ_lines w |Σ_d A_bd exp(−2πi ν τ^s_d)|² with the written phases A and scales, so
the bandwidth smearing of a beam on an off-zenith source is

    ⟨|(1/D) Σ_d exp(−2πi (ν_c (τ^s_d − τ^b_d) + δ Δν τ^s_d))|²⟩_P,

since `calcBBPhase` uses one phase per coarse channel (ν_c). (⟨|(1/D) Σ_d exp(2πi δν τ_d)|²⟩
with the delay τ_d between source and beam would predict no smearing for a beam on the
source.) The beams are Gaussian (Edgeworth correction of the input
kurtosis), and a beam with equal phases (zenith) gets T12's exact lattice model. Checked per
beam: the rms² per polarization and the product of the two polarizations, which only the
source contributes to (`check_loading.rounded_product`).

**FRB1.** The FRB1 kernels form F[q, p] = Σ_{n,m} W exp(iπ (p m / M + q n / N)) E_{nm} on the
dish grid of `kit.frb1_cells` (`kit.frb1_field`). Relative to the mean over beams, the
intensity of beam k in fine channel u is

    e_k = 1 + x_u (B_k / D − 1),    B_k = Σ_lines w_u |F_k(ν_line)|²,

with unit weights and D the number of cells with a dish (Parseval makes the mean over beams
1). The fitted factor of x_u per U is the measured source correlation over the T12 chain; the
source power over the noise power in a beam is x B / D / (1 − x), D·S/SEFD·η for a beam on
the source.

**Simultaneous tones.** Every tone in one coarse channel advances by the same phase
from one PFB window to the next. Even small sidelobes of the PFB therefore interfere
coherently. In bin b, sum R_b(δ_j) exp(2πi δ_j w) F_j over the tones j before squaring,
where w is the first window start relative to the first input sample (T11). Sum the
powers of the bins in each output channel with the squared PFB gains, and normalize
by the response to its own tone alone. Call this power |F|². Fit A |F|² + N per
channel. Both the fit and the residuals use the variance a + b |F|² fitted across
beams. This estimates the noise floor from many beams instead of a single short
time series.

**FRB2 and HFB2.** FRB2 = Σ W2 I1, with W2 from `kit.frb2_weights`, which computes U(p) and
U(q) with the kernel's float32 cosine recurrence. The model applies W2 at the sky
frequencies of the fine channels (`kit.frb2_frequencies`) to the FRB1 model:
1 + x(B/D − 1) for the source, A |F|² + N for a tone (N Σ W2 for the noise floor). This equals
for an isolated tone the beam steered at the FRB2 position, |AF(n_s − n_b, ν)|² (`kit.frb2_response`), up to the
float16 weights. In even Nyquist zones the sky frequency decreases with fine-channel
index. The fit reports the shift of the steered beam relative to zero, with errors
from the time segments. It also reports the deviations of the tones at least a quarter beam from every FRB1 grid point;
the response to the tones midway to the neighbours over the peak (the coverage of the
production grid). HFB2 is W2 applied to the average of 20 HFB1 samples; its errors are those of
W2 applied to the written HFB1 samples (8 HFB2 samples are too few for their scatter).

**Noise.** Each intensity sums Tds = 192/U samples (CHIME 384/U, HFB1 16384/128)
per polarization. For a PFB factor I these cover B = I/U bins and T = Tds/B time
samples. `noise_terms` computes the covariance between every pair of bins at each
lag from the PFB taps and input autocovariance, then applies Mehler's expansion to
each component pair. S is the sum of the squared covariances over bins and time
divided by q², with q the mean component variance. K = T Σ_b k4_b / (2 D q²)
accounts for each bin's fourth cumulant.

    Var(I) / E[I]² = (S + K) / (2 Tds²) + ε16 Tds / 3,

the last term the float16 accumulation (ε16 the mean relative variance of a float16 rounding).
The estimate around the mean of n samples is low by (1 + 2 C1)/n, C1 the correlation of
consecutive intensities. Two beams with the overlap γ_kl = Σ_cells e^{iπ(Δp m/M + Δq n/N)} / D
have the correlation (S |γ|² + K) / (S + K + 2 Tds² ε16 Tds / 3) (`frb1_overlap`), and every
beam has the same mean. FRB2 beams have the variance v1 W2 G W2ᵀ and the correlation
W2_r G W2_sᵀ (normalized), G the FRB1 intensity correlation, a circular convolution.

The pass rule: every value against its model within `kit.sigma_threshold` of the number of
values (5.0σ to 6.3σ). Errors come from 128 time segments (HFB1 per sample) and, for the
noise beam means, from the χ² model.

## Variants

| variant | input | outputs |
|---|---|---|
| `noise` | noise, F-engine shape | FRB1, FRB2 (1 frame each), CHIME also HFB1 (20 samples) |
| `zenith`, `far` | noise and a source with S/SEFD 0.5/D | BB (16 frames) with phases and scales, FRB1, FRB2 |
| `shape` | noise and one tone per FRB2 fine channel | FRB1, FRB2 |
| `shape_hfb` (CHIME) | noise and one tone per HFB fine channel u < 64 | HFB1 (160 samples), HFB2 (8 samples) |
