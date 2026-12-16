# T22. Calibration closure

**Planned for the pathfinder, CHORD and CHIME.** Give every input an unknown complex gain.
Solve for the gains from the eigenvectors of a calibrator, as the calibration service does.
Feed the solution back and check that the beams and visibilities of a second source are
restored. All other Level 4 tests assume identical, calibrated inputs.

## Errors this test catches

- Gains applied inverted or conjugated, or in another element order than the eigenvectors.
  CHIME writes N2 in cylinder order and takes gains in beamformer order.
- Gains applied to the wrong frequency, or from the wrong time.
- Eigenvectors that mix the polarizations of an unpolarized source, or a phase reference
  that changes between frequencies or bins.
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

Add `EigenN2Iter` with `num_ev: 2` and `mask_flagged_inputs: true` to the pathfinder and
CHORD templates, as in `config/chord/pathfinder.j2`. Wire `bufferGains` to `calcBBPhase`
and `N2Accumulate`. This needs [#1849](https://github.com/kotekan/kotekan/pull/1849), which
is on `develop` but not yet in this branch. Use N2 bins of 24 frames and write eight bins.

## Variants

- **Solve.** Source A alone with unit gains. Write N2 with eigenvalues and eigenvectors.
- **Apply.** Source B alone, three times with the same seed: unit gains, the solution from
  the first run and the true gains. Give the gains in the initial config block. Write N2,
  BB voltages, phases and scales, and FRB2.
- **REST.** Source A for eight bins, no source for two, then source B. Solve from the
  first eight bins while kotekan runs and POST the solution to
  `/updatable_config/gains`, as choco does. On CHIME POST the directory of the gain
  files to `/updatable_config/frb_gain/0`.
- **Calibrated voltage.** Repeat the second apply run with `bb_voltage_scale` in place of
  `bb_gain`.

An update must carry every local frequency. Post unit gains for the slots without a source.

## Solution

The Python check plays the calibration service. For input e at position r_e, source A gives

    v_e ∝ c_e exp(i z k r_e·n_A),    k = 2πν/c,

with z = −1 on CHIME and +1 elsewhere. An unpolarized source gives two equal eigenvalues,
so the two eigenvectors span both polarizations in an arbitrary mixture. Rotate the pair
so that each vector vanishes on the inputs of the other polarization. Then

    g_e = α exp(i z k r_e·n_A) / v_e,

with |α| from the eigenvalue and the injected flux of A. Average the eight bins.
An unpolarized calibrator leaves one phase per polarization and frequency undetermined.
Compare with the truth up to that phase and report it.

## Checks

1. Check the eigenvalue count, `erms`, flags, element order and frequency IDs exactly.
   A negative `erms` marks a solve that did not converge. The two largest eigenvalues
   must agree with S_A Σ |c_e|² per polarization over the good inputs, in units of the
   receiver noise power and with [T14](T14-n2-noise.md)'s quantization model. The bad
   inputs must not appear in the eigenvectors.
2. Compare g_e c_e with 1 in amplitude and phase for every good input and frequency.
   Fit τ_e from the phases of the 16 channels. Take errors from the scatter between bins.
   The check must reject a conjugated solution, two swapped inputs, a shift by one
   frequency row, and an error of 2 % in amplitude or 0.02 rad in phase in one input.
3. In the apply runs, compare the BB beam on B with [T13](T13-beam-shape.md)'s model.
   With weights g/|g|², the ratio of source power to noise power is S_B Σ |c_e|² over the
   good inputs. With unit gains it is S_B |Σ c_e|² / D. The solved and the true gains must
   agree within the statistical error. Check the written phases and scales against
   `calcBBPhase`'s rule: the largest weight has |A| = 127.5, and
   S = `bb_gain` 2²⁴ / √(Σ |A|²).
   The beam noise must not change with the gains. With `bb_voltage_scale` the beam power
   on B must equal S_B in calibrated units.
4. `N2Accumulate` records the gains and does not apply them. The `gain` dataset must
   equal the posted values in `output_order` for every bin they were in force, and unit
   gains before. Apply g_a conj(g_b) to the visibilities of B in the reader and compare
   amplitudes and phases with T14's model.
5. In the REST run the BB phases and the N2 `gain` records must change at the sample
   `calcBBPhase` logs for the new gains, and nowhere else. With
   [#2031](https://github.com/kotekan/kotekan/pull/2031) that sample is the posted time.
6. On CHIME write the solution as `loadFeedGains` files and compare the FRB2 beam on B
   with T13's model. `calcBBPhase` is the only weight stage that reads `bufferGains`.
   The FRB1 weights of CHORD and the pathfinder take no gains. Record their FRB2 response
   with the gain errors as the baseline, and add the closure check when they do.

Apply the [shared criteria](README.md#acceptance-criteria) to checks 2 to 4.
