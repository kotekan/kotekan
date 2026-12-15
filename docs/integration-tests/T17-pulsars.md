# T17. Pulsars in tracking BB beams

**Planned for the pathfinder, CHORD and CHIME.** Follow a dispersed pulse train with a
tracking BB beam. Recover the period, reference phase and pulse profile from the two
complex polarizations. Use a millisecond pulsar to measure Faraday rotation.

## Errors this test catches

- A sample slip between BB frames, a phase jump at a tracking update or unequal channel delays.
- Incorrect dispersion within a coarse channel, including wraparound at generator block edges.
- Unequal polarization gains, a relative phase error or conjugation in the wrong Nyquist zone.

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
218, 248, 285, 520, 605, 688, 757, 833, 844, 896, 954, 955 and 978. Spread the samples
in wavelength squared to distinguish the injected RM from aliases.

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

    χ(ν) = π/9 + RM [(c/ν)² − (c/ν_ref)²]

Conjugate the CHIME voltages for the second Nyquist zone and undo that convention when
interpreting the cross product. Average the predicted complex linear polarization over
each channel with its power response. At 150 MHz and RM = +100 the angle changes by
59.6° across 195.3125 kHz. The four-tap F-engine response alone retains about 85% of
the linear polarization there. See [Fine et al. on bandwidth depolarization](https://academic.oup.com/mnras/article/520/4/4822/7031766).

## Output and checks

Write 48 consecutive BB frames (2.01326592 s) and the beam IDs and positions on both
sides of the phase update after 24 frames. Place a 715 MHz pulse peak on the update.
The BB voltages per run occupy 10.875 GiB on the pathfinder, 6.75 GiB on CHORD and
0.75 GiB on CHIME before compression.

1. Check FPGA ticks, beam IDs and positions as in T0 and [T15](T15-fringe-stop.md).
   Coherently dedisperse each channel at the specified DM before detecting power.
   Discard incomplete filter edges. Fit a common period and reference phase and fold
   at the measured period. Compare the absolute phase modulo one turn, width, mean
   profile, fluence and SNR in each sub-band and in the sum. Check both sides of the
   tracking update without refitting the time origin.
2. Subtract the off-pulse baseline and fold the two powers and `X conj(Y)`. Check I,
   the power difference Q, twice the real cross term U and the signed imaginary cross
   term. Fit Q + iU across all channels for RM and the reference angle modulo 180°.
   Search −300 to +300 rad m⁻² and check competing peaks. Compare both the profile
   and pulse-integrated polarization. The unpolarized control must give zero polarized
   flux within its uncertainty.
3. Apply the [shared criteria](README.md#acceptance-criteria) with uncertainties from
   independent pulse groups and receiver noise. After correcting for rotation, compare
   the two dispersed runs. Require the checks to detect a polarization swap, conjugated
   voltages, a timing step at the update and dedispersion at coarse centres alone.
