# T17. Pulsars in tracking BB beams

**Planned for the pathfinder, CHORD and CHIME.** Follow a dispersed pulse train with a
tracking BB beam. Recover the period, reference phase and pulse profile from the two
complex polarizations. Use a millisecond pulsar to measure Faraday rotation.

## Errors this test catches

- A sample slip between BB frames, a phase jump at a tracking update or unequal channel delays.
- Incorrect dispersion within a coarse channel, including wraparound at generator block edges.
- Unequal polarization gains, a relative phase error or conjugation in the wrong Nyquist zone.
- Tracking coordinates taken in the wrong frame, which moves the beam off a catalogued source.

## Input

Use the direction of [T0](T0-inputs.md)'s tracking beam 1000 and keep the other beams
fixed. Modulate complex Gaussian sky noise with the square root of a periodic Gaussian
intensity profile. Use a constant topocentric period and fresh noise each rotation.
Reuse the underlying noise realization across the three millisecond pulsar runs.

| Variant | Period (ms) | Intensity FWHM (ms) | DM (pc cm⁻³) | RM (rad m⁻²) |
| --- | ---: | ---: | ---: | ---: |
| Ordinary, unpolarized | 97.3 | 4.0 | 30 | 0 |
| Millisecond, timing control | 5.003 | 0.2 | 0 | 0 |
| Millisecond, dispersed | 5.003 | 0.2 | 30 | 0 |
| Millisecond, dispersed and rotated | 5.003 | 0.2 | 30 | +100 |

On CHORD and the pathfinder use the [T16](T16-frequency-boundaries.md) channel pairs
and retain both ends of the band. BB writes coarse channels. On CHIME use 58, 62, 217,
218, 248, 285, 520, 605, 688, 757, 833, 844, 896, 955, 956 and 978. The list holds T16's
pairs 217/218 and 955/956. Spread the samples in wavelength squared to distinguish the
injected RM from aliases.

### Dispersion and polarization

For this test and [T18](T18-frbs.md) refer arrival times to 715 MHz. Use the value of
`K_DM` in `basebandApiManager.hpp` with frequencies in Hz. The delay in seconds is

    Δt(ν) = K_DM DM (ν⁻² − ν_ref⁻²).

Apply a dispersive phase to the electric field whose group delay is Δt. Generate pulses
at their retarded emission times, including pulses emitted before recording starts.
At DM = 30 the sweep over the pathfinder band takes 5.48 s. Generate each channel with
its own bulk delay and carry filter history over block and frame boundaries. At 150 MHz
the delay spread within a single channel is 14.4 ms, almost three millisecond periods.

For the ordinary pulsar use two independent polarizations of equal power. For the
millisecond pulsar use a fixed ellipse with 80% linear polarization and
`2 Im(X conj(Y)) / I = +0.6` in the sky convention. Rotate the field before the F-engine
filter. The position angle is 20° at 715 MHz.

Define the sky convention in the test note before the first run. State the direction
of each polarization index on the sky, for example index 0 along the grid's x axis
(east). Measure the position angle from north through east, as the IAU does. State
whether positive V is right-handed in the IEEE sense. The sign of a recovered RM or V
means nothing until these are fixed.

    χ(ν) = π/9 + RM [(c/ν)² − (c/ν_ref)²]

Conjugate the CHIME voltages for the second Nyquist zone and undo that convention when
interpreting the cross product. Average the predicted complex linear polarization over
each channel with its power response. At 150 MHz and RM = +100 the angle changes by
59.6° across 195.3125 kHz. The four-tap F-engine response alone retains about 85% of
the linear polarization there. See [Fine et al. on bandwidth depolarization](https://academic.oup.com/mnras/article/520/4/4822/7031766).

The F-engine channels overlap. About 5 % of a channel's power is aliased from its
neighbours. Coherent dedispersion at the channel's own frequency moves that part by the
delay of one channel width, 14.4 ms at 150 MHz and DM = 30. Include these images in the
predicted profile.

### Catalogue position

Add a run that takes the position of B0329+54 from the ATNF catalogue (ICRS, with proper
motion to the epoch of the run). Compute its direction at the array with Astropy,
including precession, nutation, aberration and Earth orientation data. Inject the ordinary
pulsar from that direction. Give `tracking_beams` the coordinates as an operator would,
in the frame its documentation names. `setBBBeams` takes CIRS positions. ICRS coordinates
passed unchanged are off by up to 0.014° of precession per year since 2000, or 0.38° in
2027. The pathfinder beam is 0.17° wide at 1500 MHz. Use `require_eop: true`.

## Output and checks

Write 48 consecutive BB frames (2.01326592 s) and the beam IDs and positions on both
sides of the phase update after 24 frames. Place a 715 MHz pulse peak on the update.
Save the input voltages of the first and last channel and of one T16 pair as well.
The BB voltages per run occupy 10.875 GiB on the pathfinder, 6.75 GiB on CHORD and
0.75 GiB on CHIME before compression.

1. Check FPGA ticks, beam IDs and positions as in T0 and [T15](T15-fringe-stop.md).
   Coherently dedisperse each channel at the specified DM before detecting power.
   Discard incomplete filter edges. Fit a common period and reference phase and fold
   at the measured period. Compare the absolute phase modulo one turn, width, mean
   profile, fluence and SNR in each sub-band and in the sum. Check both sides of the
   tracking update without refitting the time origin. Apply the written scales, which
   change with the phases.
2. Folding cannot see a slip of one sample (5.12 µs against a pulse of 0.2 ms). Form
   the beam from the saved input voltages and the written phases in Python. Correlate
   it with the BB output frame by frame at lags −2 to 2. The peak must stay at lag 0
   with the correlation that the output rounding predicts. At lag 1 the correlation of
   the input noise is 0.157 (T0).
3. Subtract the off-pulse baseline and fold the two powers and `X conj(Y)`. Check I,
   the power difference Q, twice the real cross term U and the signed imaginary cross
   term. Fit Q + iU across all channels for RM and the reference angle modulo 180°.
   Search −300 to +300 rad m⁻² and check competing peaks. Compare both the profile
   and pulse-integrated polarization. The unpolarized control must give zero polarized
   flux within its uncertainty.
4. Apply the [shared criteria](README.md#acceptance-criteria) with uncertainties from
   independent pulse groups and receiver noise. After correcting for rotation, compare
   the two dispersed runs. Require the checks to detect a polarization swap, conjugated
   voltages, a step of one sample at the update and dedispersion at coarse centres alone.
5. In the catalogue run the beam must keep the sensitivity of [T13](T13-beam-shape.md)'s
   model for the Astropy direction. Report the offset between that direction and the
   written beam position, and the part that kotekan's model without DUT1, polar motion
   and diurnal aberration explains (T0). The check must fail for ICRS coordinates
   passed as CIRS.
6. Repeat the dispersed millisecond run with the production RFI excision. Report the
   fraction of flagged samples on and off the pulse, and the change in the folded
   profile and flux.
