# T22. Calibration closure

**Planned for the pathfinder, CHORD and CHIME.** Give every input an unknown complex gain.
Solve for the gains from the eigenvectors of a calibrator, as the calibration service does.
Feed the solution back and check that the beams and visibilities of a second source are
restored. Reuse these gains for the restart tests in [T21](T21-long-runs.md).

## Errors this test catches

- Gains applied inverted or conjugated, or in another element order than the eigenvectors.
  CHIME writes N2 in cylinder order and takes gains in beamformer order.
- Gains applied to the wrong frequency, or from the wrong time.
- A change of eigenvector basis mistaken for a change in input phase or delay.
- Beam weights or scales that do not follow the gains, and lose sensitivity or change the
  beam noise.
- N2 files that record stale gains or gains in the wrong order.

## Input

Extend `testSkySignal` with a complex response per input e and sky frequency ν,

    c_e(ν) = a_e exp(i (φ_e + 2π ν τ_e)).

Draw a_e from [0.7, 1.4], φ_e from [0, 2π) and τ_e from [−2, 2] ns with one splitmix64 hash
per input and a `gain_seed`. Multiply the sky signal of each input by c_e before the
F-engine filter. Keep the receiver noise at 2.8 LSB in every input, as the F-engine's
digital gains make it. The true gain is g_e = 1/c_e, in kotekan's convention that the
calibrated voltage is g E. Mark three inputs bad with [T9](T9-bad-feed-mask.md)'s mask
for the whole run.

Use two unpolarized noise sources from [T0](T0-inputs.md) with independent polarizations.

| Source | S/SEFD per input | Direction | Purpose |
| --- | ---: | --- | --- |
| A, calibrator | 0.3 (CHIME 0.06), as for Cyg A | n = (0.10, 0.15) | Solve the gains |
| B, target | A / 10 | n = (−0.25, 0.20) | Check the solution at another position |

Inject the sources in 16 coarse channels and leave receiver noise in the other slots.
On the pathfinder and CHORD use the first and last local slot, the 3660/3661 pair of
[T16](T16-frequency-boundaries.md) and 12 slots spaced evenly between them. On CHIME
use all 16 channels of [T17](T17-pulsars.md)'s list. Write N2 for these channels only.

Add `EigenN2Iter` with `num_ev: 2` to the pathfinder and CHORD templates. Keep the
CHIME eigensolver and set `mask_flagged_inputs: true` on all three telescopes.
Wire `bufferGains` to `calcBBPhase` and `N2Accumulate`. This needs
[#1849](https://github.com/kotekan/kotekan/pull/1849) from `develop`. Use N2 bins of
24 frames and write eight bins per source.

## Variants

- **Solve.** Source A alone with unit gains. Write N2 with eigenvalues and eigenvectors.
- **Apply.** Run B alone three times with the same seed. Use unit gains, the solution
  from the first run and the true gains. Give the gains in the initial config block. Write N2,
  BB voltages, phases and scales, and FRB2.
- **Polarized calibrator.** After solving with A, observe A again with the known
  polarization ellipse of [T17](T17-pulsars.md) and no Faraday rotation. Use the
  cross products to determine the relative phase of the two polarizations. Apply
  the result to a polarized B and recover its complex `X conj(Y)` in BB and N2.
- **REST.** Source A for eight bins, no source for at least two, then B. Solve from the
  first eight bins while kotekan runs and POST the solution to
  `/updatable_config/gains`, as choco does. On CHIME POST the directory of the gain
  files to `/updatable_config/frb_gain/0`.
- **Calibrated voltage.** Repeat the second apply run with `bb_voltage_scale` in place of
  `bb_gain`.

Allow enough time to solve and post before the scheduled boundary in the REST run.
An update must carry every local frequency. Post unit gains for the slots without a source.

## Solution

The Python check plays the calibration service. In the narrow-band limit before
rounding, the response of input e at position r_e to A is

    v_e ∝ c_e exp(i z k r_e·n_A),    k = 2πν/c,

with z = −1 on CHIME and +1 elsewhere. The unpolarized source excites two modes.
Their powers can differ because the input amplitudes and masks differ. Recover
the two polarizations from the span of the leading eigenvectors by minimizing
the power on inputs of the opposite polarization. Allow changes in order, phase
and mixing of nearly degenerate modes.

Remove the geometric phase from each mode and normalize it using its eigenvalue
and the known flux. Use the reciprocal as the initial gain estimate. Fit
the response amplitudes and phases to the measured eigenpairs using
[T14](T14-n2-noise.md)'s filtered, quantized covariance, including receiver
noise and each input's own rms. Apply the same baseline mask as the eigensolver. The brighter calibrator
and weaker target have different int4 responses. Predict each at its own flux.

Choose one good reference input r per polarization across all bins and frequencies.
An unpolarized A leaves one arbitrary phase per polarization at each frequency.
Set the phase of g_r to zero in each bin before averaging the eight solutions.
Compare |g_e c_e| with one and the phase of (g_e c_e)/(g_r c_r) with zero.
Fit the phase of g_e/g_r over the 16 channels with slope −2π(τ_e − τ_r),
accounting for phase wraps. Only the polarized run fixes the relative X–Y phase.

## Checks

1. Check the eigenvalue count, flags, element order and frequency IDs exactly.
   Require finite, nonnegative `erms` for the unpolarized solve. Compare the
   leading eigenvalues with the masked covariance prediction. The bad inputs
   must not contribute to the solution.
2. Check amplitudes, relative phases and differential delays for every good input.
   Take errors from the scatter between bins. Rephasing or exchanging the two
   eigenvectors must leave the solution unchanged after referencing.
   The check must reject a conjugated solution, two swapped inputs, a shift by one
   frequency row, and an error of 2 % in amplitude or 0.02 rad in phase in one input.
   In the polarized run also reject a 0.02 rad offset common to all Y inputs.
3. In the apply runs, compare the BB beam on B with [T13](T13-beam-shape.md)'s model.
   Before quantization the ratio of source power to noise power for weights g/|g|²
   is S_B Σ |c_e|² over the good inputs. For unit gains it is S_B |Σ c_e|² / D,
   with D the number of good inputs in that polarization. Compare the measured
   powers for solved and true gains including rounding and the uncertainty in the
   solution. Check the written phases and scales against `calcBBPhase`. Before
   int8 rounding the largest weight has |A| = 127.5. The rounded weights give
   S = `bb_gain` 2²⁴ / √(Σ |A|²).
   Check constant receiver noise with `bb_gain`. With `bb_voltage_scale` recover
   S_B after subtracting the predicted noise and accounting for quantization.
4. `N2Accumulate` records the gains in `output_order`. Check the uncalibrated
   visibilities of B first. Apply g_a conj(g_b) in the reader and compare the
   calibrated visibilities with T14's model.
5. With polling, check each consumer against its own logged update frame. With
   [#2031](https://github.com/kotekan/kotekan/pull/2031), schedule an update at
   a common BB phase and N2 bin boundary, then repeat one FPGA tick inside a bin.
   Predict the first phase matrix and the first N2 input frame starting at or
   after the requested time separately. Check BB weights at each matrix change.
   Each N2 bin must record the gains in force when the bin closes, even if they
   changed mid-bin. Check the preceding and following bins too.
6. On CHIME write the solution as `loadFeedGains` files and compare the FRB2 beam on B
   with T13's model. `calcBBPhase` is the only weight stage that reads `bufferGains`.
   The FRB1 weights of CHORD and the pathfinder take no gains. Record their FRB2 response
   with the gain errors as the baseline, and add the closure check when they do.

Apply the [shared criteria](README.md#acceptance-criteria) to all statistical comparisons.
