# T18. Dispersed FRBs

**Planned for the pathfinder, CHORD and CHIME.** Recover a burst from the FRB3
intensities available to a downstream search. Compare it with the same burst in FRB2
to measure the effect of output quantization.

## Errors this test catches

- A time offset or a frequency label error that biases the fitted dispersion measure.
- Missing dispersion within a coarse channel, especially in the lowest pathfinder band.
- A change in fluence at a grouping boundary or a pointing error that mimics a spectral feature.
- Wrong FRB3 offsets or scales, clipping, or a discontinuity between output frames.

## Input

Inject a single Gaussian pulse with 4 ms FWHM in intensity and a flat spectrum.
Use [T17's dispersion law](T17-pulsars.md#dispersion-and-polarization) at 715 MHz.
Apply dispersion within each coarse channel before int4 rounding. At 150 MHz and
DM = 100 pc cm⁻³ the delay spread is 48.0 ms across a pathfinder coarse channel and
0.75 ms across a U=64 output bin. The generator's 4096-sample block spans 20.97 ms
there. Carry the delay across blocks and test for wraparound in [T0](T0-inputs.md).

## Variants

- **Timing control.** Use DM = 0 across the receiver band, including the
  [T16](T16-frequency-boundaries.md) pairs. Put the peak near an output frame boundary.
- **Dispersed.** Use DM = 100 pc cm⁻³ with the same frequency coverage. Include a
  run with the source off the beam centre. Cover the entire sweep, including baseline
  on both sides. Check the burst in the target beam and its neighbours.
- **High DM.** Use DM = 2000 pc cm⁻³ around 715 MHz. Fit only 1.5625 MHz and include
  two extra coarse channels on either side for leakage. Replace the nearest slots in
  each band and retain receiver noise in all slots. The GPU processes the full local
  channel count.

| Telescope | Coarse channels with margins | Coarse channels in fit | FRB bins in fit | FRB2 and FRB3 (MiB) |
| --- | --- | --- | ---: | ---: |
| Pathfinder | 3655–3666 | 3657–3664 | 48 | 1032 |
| CHORD | 3655–3666 | 3657–3664 | 48 | 1130 |
| CHIME | 214–221 | 216–219 | 64 | 193 |

For high DM, place the peak at 715 MHz halfway through the first output frame relative
to its first FPGA tick. The fitted sweep lasts 71 ms. Including margins the pulse fits
in one 256-sample frame (251.65824 ms). The sizes include all beams and frequencies
of that frame, with codes, offsets and scales before compression.

## Checks

1. Keep FRB2, FRB3, offsets, scales, packet loss masks and beam positions. Apply
   [T12](T12-loading.md)'s rounding checks. Reconstruct each valid intensity from its
   code and the scale and offset for that chunk. Use the written time and frequency
   axes after verifying them against the schedules.
2. Fit one arrival time and DM across the band. Compare the width, spectral fluence,
   SNR and ratios between neighbouring beams with the signal integrated over each
   bin's time and frequency response and [T13](T13-beam-shape.md)'s beam model.
   Repeat the fit on FRB2. Include shared noise in the errors on the differences.
3. On CHORD and the pathfinder channel 3661 changes the PFB factor from 64 to 32
   and the FRB output factor from 8 to 4. At high DM the delay spread per output
   bin increases from about 1.11 to 2.22 ms. On CHIME it stays near 1.11 ms.
   Check for a step in the timing, width and fluence residuals with the
   [shared criteria](README.md#acceptance-criteria). The control must recover
   zero DM. Require the fit to detect a one-sample offset in one band and the
   reconstruction check to reject a scale taken from the wrong chunk.
