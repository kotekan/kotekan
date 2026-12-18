# T19. H I emission-line spectroscopy in N2

**Partly implemented** in python/integration-tests/check_hi.py: the redshifted and Galactic
lines (`place_0` to `place_2`) and the velocity gradient (`gradient`, pathfinder) with output
checks 1 and 2. The production cadence, packet loss (check 3) and the written files (check 4)
are not implemented yet. Each place runs three times with the same seed: with the lines, with
the redshifted line 10 % wider at the same flux and the 3 km/s Galactic line, and with the
continuum only. The continuum is a source of its own, listed first, so all three runs share
its noise and the receiver noise. The point is 0.3° from zenith, so a conjugation shows.
The runs use 16 bins of 8 frames, and the checks use the same dishes as
[T23](T23-sky-structure.md).

The coarse model is T23's. The fine model rounds the covariance of the inputs at every coarse
lag, passes it through the U=8 PFB with its gains, and rounds it again. Its errors include the
fine-sample lags that the PFB windows overlap. Each fit uses, per channel, the cross power in
the phase of the model. It follows the source power along the quadratic through models with
the sources scaled by 0, 1 and 2, starting from the run's own model. The fits run per bin from
a perturbed start; their errors come from the scatter over the 16 bins.

Planned for the pathfinder, CHORD and CHIME. Recover the flux, centre and width
of a single line. On the pathfinder compare coarse N2 with the additional U=8
correlator in [#1980](https://github.com/kotekan/kotekan/pull/1980), then measure
the velocity gradient of a cloud. [T23](T23-sky-structure.md) tests extended
emission and weak lines against a bright foreground.

## Errors this test catches

- Reversed frequencies, line broadening or a flux step at a channel boundary.
- A phase error that reverses the apparent velocity gradient.
- Mismatched time bins, incorrect sample counts or a loss mask applied at the wrong resolution.
- Index maps, weights or conjugation in the production N2 files that differ from the buffers.

## Input

| Line | Pathfinder and CHORD coarse channels | CHIME coarse channels |
| --- | --- | --- |
| Redshifted H I | 3064, 3068, 3072, 3073, 3076, 3080 | 505–520 |
| Galactic H I | 7269–7276 | Outside the band |

Use one unpolarized point source with a Gaussian line on a flat continuum. Give
the line and continuum independent Gaussian electric fields as in [T0](T0-inputs.md).
Share each field across feeds and overlapping channels. Include the response to
neighbouring frequencies even where the node receives only one of the overlapping
channels. Keep receiver noise in unused slots. Enable fringe stopping and follow
the source through transit.

## Variants

### Redshifted H I

Use a line at 600 MHz (redshift 1.37) with standard deviation 0.5 MHz. The six
pathfinder and CHORD samples cover the peak and both wings. The two outer samples
constrain the continuum. Five centres coincide with CHIME channels 516, 514, 512,
510 and 508. CHIME has twice the channel width.
Repeat with the peak halfway between 3072 and 3073, then halfway between CHIME
channels 511 and 512. Use the same sky frequencies on all three telescopes.

Fit a continuum level, integrated line flux, centre and width to the complex
visibilities using each telescope's channel response. Check that the fit can
distinguish a 10 % increase in width at fixed integrated flux. Repeat with just
the continuum and test for a spurious line at the injected position and width.

### Galactic H I

Use topocentric radio velocities about the
[H I rest frequency](https://science.nrao.edu/facilities/vla/docs/manuals/propvla/frequency-sweep-resource-setup)
of 1420.405751 MHz. Start with a 12 km/s FWHM line at rest. It spans 56.9 kHz,
or 2.33 pathfinder fine channels. In short runs move its centre through a fine
channel centre, a fine edge and the coarse edge. Repeat with a 3 km/s line
unresolved by the fine channels.

Fit the resolved profile in the pathfinder fine data. For unresolved lines check integrated
flux and the power split between channels with the intrinsic width fixed. Predict the
pathfinder coarse visibilities from the fine fit and the coarse response. Check
both resolutions independently against the injected spectrum. On CHORD check
the coarse power split and flux using the known intrinsic profile.

### Velocity gradient on the pathfinder

Distribute the 12 km/s emission along a line on the sky with a linear velocity
gradient from −10 to +10 km/s. Add a spatially offset component at +40 km/s
with a 30 km/s FWHM. Use [T23](T23-sky-structure.md)'s generator and observe
60 s before and after transit. Fit the sky centroid as a function of velocity from
the complex fine visibilities. Check the sign and magnitude of the gradient
and the integrated flux of each component. Reversing the gradient must fail.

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
2. Use [T14](T14-n2-noise.md)'s channel and quantization model and the time average
   from [T15](T15-fringe-stop.md). Include the U=8 PFB, gain and second quantization
   for fine N2. Apply the [shared criteria](README.md#acceptance-criteria) to the residuals
   and fitted parameters. Include covariance between redundant baselines and between
   streams. Reject conjugated visibilities, swapped frequency planes, a missing edge
   channel and a one-frame shift of the fine data.
3. Repeat a short run with T14's packet loss across a frame
   boundary. Predict the fine-channel mask from the PFB support. Check valid, lost
   and flagged FPGA ticks and the usable variance pairs for `EvenOddPosDef`. Use
   N = `n_valid_fpga_ticks` / U for T14's mean N / weight check. A clean short bin
   on the pathfinder has 65536 ticks and 8192 samples per fine channel.
4. Write one redshifted line run on the pathfinder through `hdf5N2Write` as well,
   with the rounding, bitshuffle and LZ4 settings of `config/chord/recv.j2`. Check
   the frequency, input and product maps, conjugation, time axis and flags against
   the test frames. Construct the expected `frames_added` from their frequency and
   bin IDs, including holes for absent streams. Check positive weights to relative
   precision `weight_fixed_precision` and each visibility component to
   `sqrt(0.5 * err_sq_lim / w)` with the stored weight w. Check zero weights exactly.
   On CHIME pass the same N2 frames through `n2FrameToVisFrame` and check the
   product order and conjugation.
