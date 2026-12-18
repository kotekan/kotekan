# T18. Dispersed FRBs

**Planned for the pathfinder, CHORD and CHIME.** Recover a burst from the FRB3
intensities available to a downstream search. Compare it with the same burst in FRB2
to measure the effect of output quantization. On the pathfinder also recover it from
the incoherent beam, and on every telescope from a triggered baseband dump.

## Errors this test catches

- A time offset or a frequency label error that biases the fitted dispersion measure.
- Missing dispersion within a coarse channel, especially in the lowest pathfinder band.
- A change in fluence at a grouping boundary or a pointing error that mimics a spectral feature.
- Wrong FRB3 offsets or scales, clipping, or a discontinuity between output frames.
- A burst that the RFI excision flags, or a baseband dump whose window misses the burst
  at some frequencies.

## Input

Inject a single Gaussian pulse with 4 ms FWHM in intensity and a flat spectrum.
Modulate complex Gaussian sky noise with it, as in T17. One burst is one realization
of that noise: a 24.4 kHz bin holds about 24 independent samples per polarization in
each 0.983 ms output sample. Run the timing control and the high DM variant with eight
seeds. Use [T17's dispersion law](T17-pulsars.md#dispersion-and-polarization) at 715 MHz.
Apply dispersion within each coarse channel before int4 rounding. At 150 MHz and
DM = 100 pc cm⁻³ the delay spread is 48.0 ms across a pathfinder coarse channel and
0.75 ms across a U=64 output bin. The generator's 4096-sample block spans 20.97 ms
there. Carry the delay across blocks and test for wraparound in [T0](T0-inputs.md).

## Variants

- **Timing control.** Use DM = 0 across the receiver band, including the
  [T16](T16-frequency-boundaries.md) pairs. Put the peak near an output frame boundary.
- **Dispersed.** Use DM = 100 pc cm⁻³ with the same frequency coverage. Include a
  run with the source off the beam centre. Cover the entire sweep, including baseline
  on both sides. Check the burst in the target beam and its neighbours. The sweep takes
  18.28 s on the pathfinder, 4.43 s on CHORD and 1.94 s on CHIME. With one frame of
  baseline on each side that is 75, 20 and 10 output frames, or 76, 22 and 1.9 GiB
  of FRB2 and FRB3.
- **Independent input.** Repeat the timing control and one dispersed burst on CHIME
  with voltages from RadioTelescopeFEngine.jl, read as in [T12](T12-loading.md)
  `fengine`. Choose a DM whose sweep fits the 25-frame file: DM = 40 pc cm⁻³ crosses
  the CHIME band in 0.78 s. Its FRB mode ignored the source direction and cut the burst
  at the low-frequency end when last reviewed. Fix both first.
- **Excision.** Repeat the dispersed variant with the production RFI excision, at the
  flux of the other runs and at ten times that flux.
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

### Incoherent beam (pathfinder)

Add `IncoherentBeamPower` and `IncoherentBeamSearch` from
[#1903](https://github.com/kotekan/kotekan/pull/1903) to the pathfinder template. This is
the pulse search the production pathfinder runs. Use the search settings of
`config/chord/recv.j2`, including its masked bands. One node sends one of the 16 halves,
and the search treats the other channels as missing. Of the 464 local slots, 48 lie
below the first searched channel at 300 MHz and 177 in masked bands. That leaves 239.

The search differs from the FRB path in ways that set the input.

- It sums power over the D feeds. Its SNR grows as √D where a coherent beam's grows as
  D, and does not depend on the source direction.
- It limits single samples to 3σ and masks a sixteenth of the band that is far above its
  noise. One 1.31 ms sample of one channel has a thermal σ of 1/√(256 D) of its mean,
  1/181 for 128 feeds. Choose the flux for a predicted SNR of 15. That is a peak S/SEFD
  of about 0.004 per input, or 0.7σ in one sample of one channel.
- It subtracts the channel average at each time, which removes a burst at DM = 0. A
  candidate below `trigger_min_dm` = 100 gets the flag `low_dm`. Use DM = 150 pc cm⁻³.
- It refers arrival times to the top channel at 1599.8 MHz. At DM = 150 the burst
  arrives there 0.974 s before it arrives at 715 MHz, and at 300 MHz 6.67 s later.
- It reports nothing for `holdoff_s` = 120 s after the start. It writes a candidate
  once the highest trial DM has been searched for its arrival, 66.7 s later.

Use three runs of 370 s (8822 input frames). Only the RFI statistics, the power frames
and the search outputs are written.

- **Bursts.** One burst at 60 s and eight from 150 s to 290 s, 20 s apart, alternating
  between two directions. Each has its own noise.
- **Undispersed.** One burst at DM = 0 at 150 s with ten times the flux.
- **Noise.** No burst.

### Baseband dump

Wire `basebandReadout` as in the production configs. During the dispersed variant POST
a trigger to `/baseband` with the burst's arrival time, DM = 100 and a `dm_error` of 1.
On the pathfinder repeat with `beamformed` from
[#2022](https://github.com/kotekan/kotekan/pull/2022). `basebandApiManager` refers the
trigger to 400 MHz, not to 715 MHz.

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
4. With excision on, report the fraction of flagged samples along the sweep and away
   from it, and the change in fluence and width in FRB2 and FRB3 at both fluxes.
5. Check the uint16 power against `round(256 S1 / S0)` of the written RFI statistics
   for valid data and zero for missing data. Match candidates to the injected bursts
   in time and DM. The burst at 60 s must give no candidate. Each later burst must
   give one candidate without flags. Predict the winning boxcar from the summed
   power with the search's normalization, zero-DM subtraction and rounded delays.
   The reported `fpga_seq` and zero-based column 128 of the 256-sample cutout mark
   the start of that window at the top frequency. Count nonzero int8 values in that
   column for `num_channels`. A valid channel can round to zero.

   Compare the midpoint of the first and last sample centres in that window with
   the predicted pulse peak to within one sample. Require DM within
   one trial step (0.15). Compare SNR and width over the eight bursts with the
   [shared criteria](README.md#acceptance-criteria), and between the two directions.
   The burst at DM = 0 must give no candidate without a flag. The noise run must give
   none above 8σ. Report its rate above the reporting threshold of 5.5σ. The check
   must fail when the power frames are shifted by two samples or the frequency order
   is reversed.
6. For every frequency the dump must start and end at the samples that `K_DM` and the
   trigger give, and hold the burst at the predicted sample. Its voltages must equal
   the saved input, or the BB output for a beam dump. Also send a trigger so late that
   the highest frequencies have left the buffer. The status of each frequency must say
   what was dumped, and the files must agree with it.
