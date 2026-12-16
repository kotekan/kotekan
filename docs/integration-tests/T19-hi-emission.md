# T19. H I emission in N2 visibilities

**Planned for the pathfinder, CHORD and CHIME.** Check an extended source with an
analytic visibility, then follow a simulated H I sky through transit. On the pathfinder
recover a line resolved by the additional U=8 correlator in
[#1980](https://github.com/kotekan/kotekan/pull/1980).

## Errors this test catches

- Station reordering or complex conjugation that reverses the apparent motion of a source.
- Wrong frequency order, line broadening or a flux error at a coarse-channel boundary.
- Mismatched time bins, incorrect sample counts or a loss mask applied at the wrong resolution.
- Cross-polarization products that are conjugated or assigned to the wrong pair.
- Index maps, weights or conjugation in the production N2 files that differ from the buffers.

## Input

| Sky | Pathfinder and CHORD coarse channels | CHIME coarse channels |
| --- | --- | --- |
| Near 600 MHz | 3056, 3057, 3071, 3072, 3085, 3086 | 505–520 |
| Galactic H I | 7269–7276 | Outside the band |

The first row gives common centres at 596.875, 600 and 602.734375 MHz. CHIME has twice
the coarse-channel width and the opposite frequency order. Keep receiver noise in unused
slots. Include neighbouring frequencies in the F-engine response even where the node
receives only one of the overlapping channels.

Build every sky from point components, each an independent complex Gaussian field per
polarization with its own spectrum. Share a component's field across feeds and overlapping
channels with the appropriate geometric delays and beam factors. The correlator is linear
in the sky covariance, so a few components with known spectra test it as well as a
pixel map does. The generator's cost grows with components × inputs × channels. Put the
components only in the channels of the table, and state their number and the generation
time per frame in the test note. For the prediction, sum the brightness times the complex
fringe over the components for each distinct baseline. For the Gaussian of the analytic
case use Gauss–Hermite nodes, and add nodes until the quadrature error is small compared
with the statistical error.

## Variants

### Analytic source

Use an unpolarized elliptical Gaussian with a flat spectrum near 600 MHz. Hold it fixed
in grid coordinates and disable fringe stopping. Specify apparent brightness per unit
area in direction cosines, including the primary beam and solid angle factor. Use centre
μ = (0.004, −0.003), FWHM 0.6° by 0.3° and major axis 30° from the x axis. Let Σ be its
covariance and S its integrated power per polarization. For the planar test arrays the
same-polarization sky contribution before filtering and quantization is

    V_ab = S exp(−2π² qᵀΣq) exp(2πi z q·μ),    q = (ν/c) (r_a − r_b) in the grid plane.

Use [T15](T15-fringe-stop.md)'s station order for `E_a conj(E_b)`, with z = −1 on
CHIME and +1 elsewhere. Compare real and imaginary parts on short, long, redundant
and non-parallel baselines, including those that resolve out the source. Fit the flux,
centroid, size and orientation jointly. Include receiver noise in autocorrelations and
check that cross-polarization products have zero mean.

Repeat with a point source that has [T17](T17-pulsars.md)'s polarization ellipse and no
Faraday rotation. The cross-polarization products must then hold the predicted complex
`X conj(Y)` on every baseline, with the sign of its imaginary part.

### Drifting sky

Enable fringe stopping. Observe two short intervals centred 60 s before and after
transit by setting the start times independently. Use a fixed seed and a single H I
brightness scale per sky. Add a smooth continuum. Repeat with the continuum alone,
keeping its noise realization and the receiver noise fixed between the paired runs.
The int4 rounding does not cancel in the difference of a pair. Use the pair to show
the line, and take the errors from eight seeds.

- **Redshifted emission.** Near 600 MHz (redshift 1.37) use the same sky on all three
  telescopes: 16 point components within 2° of the transit point, each with a Gaussian
  line of 0.5 MHz (one standard deviation) at a centre between 597 and 603 MHz. Fit
  the amplitude of the predicted visibilities after continuum subtraction, and the
  centre and width of each line. Check the continuum control for a false detection.
  A statistical detection of a random field, as in the
  [CHIME 21 cm measurements](https://arxiv.org/abs/2202.01242), would test the analysis
  more than the correlator and is left out.
- **Galactic emission.** Use a cloud with a velocity gradient from −10 to +10 km/s
  and a local line FWHM of 12 km/s. Add a spatially offset component at +40 km/s
  with a 30 km/s FWHM. Use topocentric radio velocities about the
  [H I rest frequency](https://science.nrao.edu/facilities/vla/docs/manuals/propvla/frequency-sweep-resource-setup)
  of 1420.405751 MHz. The narrow component spans 56.9 kHz or 2.33 pathfinder fine
  channels. Fit its width, integrated flux and sky centroid as a function of velocity
  in the fine data. Use that fit to predict the coarse visibilities with the coarse
  response. Also check each resolution independently against the injected sky.

### Pathfinder line at the production cadence

Isolate the 12 km/s component at zero velocity. Repeat with the centre on the boundary
of channels 7272 and 7273 at 1420.41015625 MHz, 4.405 kHz above the rest frequency.
Keep the flux, sky position and seed fixed. In [T0](T0-inputs.md) check that before
quantization the four-tap sinc-Hamming filter puts about 57% of the power received
by this pair in 7272 and 43% in 7273 at rest. The split at the boundary is equal.

Use fringe stopping, `bin_in_ERA: true` and `num_bins_per_rotation: 4096` for both
correlators (21.036 s per bin on average). Choose two consecutive complete bins
containing 500 and 502 correlation frames. Predict the bin of each even/odd pair
from the Earth rotation angle at its centre. With no loss each frame contributes
8192 ticks and 1024 samples per fine channel. Each run writes 928 coarse and 1536
fine frames per GPU (0.23 GiB of visibilities and weights).

Check the complex residuals at (7272, 7) and (7273, 0) and the coarse power split
after accounting for filtering and quantization. Fit the line centre, width and flux
with one scale for both bins and line positions.

## Output and checks

1. For the short variants use eight bins of eight frames (2.68435456 s total).
   The visibilities and weights of all local channels take 0.91 GiB on the pathfinder,
   2.25 GiB on CHORD and 3.00 GiB on CHIME per observation before compression.
   For both cadences allow the U=8 chain its one-frame startup delay and retain
   complete common bins. Match by `fpga_start_tick` and verify the bin indices and
   lengths. Check all 768 fine channels per GPU by `freq_id`, `freq_upchan_factor`,
   `freq_upchan_index` and `freq_MHz`. For coarse ID f and index u = 0,…,7 the
   expected centre in MHz is (f + (u + 0.5)/8 − 0.5) × 0.1953125.
2. Use [T14](T14-n2-noise.md)'s channel and quantization model and T15's time
   average. Include the U=8 PFB, gain and second quantization for fine N2. Apply
   the [shared criteria](README.md#acceptance-criteria) to the complex residuals
   and fitted parameters. Include covariance between redundant baselines and between
   streams. Reject conjugated visibilities, swapped frequency planes, a missing edge
   channel and a one-frame shift of the fine data.
3. Repeat a short run with T14's packet loss across a frame
   boundary. Predict the fine-channel mask from the PFB support. Check valid, lost
   and flagged FPGA ticks and the usable variance pairs for `EvenOddPosDef`. Use
   N = `n_valid_fpga_ticks` / U for T14's mean N / weight check. A clean short bin
   on the pathfinder has 65536 ticks and 8192 samples per fine channel.
4. Write one analytic run on the pathfinder through `hdf5N2Write` as well, with the
   rounding, bitshuffle and LZ4 settings of `config/chord/recv.j2`. Read it with the
   common reader. The frequency, input and product maps, the conjugation, the time
   axis, the flags and `frames_added` must equal those of the test writer. Visibilities
   and weights must agree within `err_sq_lim` and `weight_fixed_precision`. On CHIME
   pass the same frames through `n2FrameToVisFrame` and check the product order and
   conjugation of its output.
