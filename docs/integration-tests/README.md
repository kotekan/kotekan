# X-engine integration tests

The Level 1 and 2 sections record validation results. The
[Level 4 plan](#level-4-planned-astronomy-tests) describes the proposed tests for review.

## Level 1

The [developer guide](../sphinx/dev/dev_integration_tests.rst) lists the 26 default
runs per telescope. The T1–T10 notes give the input and acceptance criteria.
T9 includes the separate REST case. The additional run compared with the earlier
25-run matrix is T7 `updates`.

### 2026-12-12

Validated the Level 1 changes through `9c1a91d39` on `develop` at `5df58af6b`.
The Release CUDA build used `WITH_TESTS=ON` and `WITH_BOOST_TESTS=ON`.
The scratch build included the FRB kernels and packet-loss handling from
#1968 and #1976, a 464-channel int8 pathfinder BB kernel from `b8607a77c`,
and fixed tracking pointings from #2019. The CHIME templates follow #2002
at `ce0f6e791`. Those production changes are separate from this test PR.
Repeat the matrix after integrating the production branches.

| Telescope | NVIDIA A40 host | Runs passing | T10 resident memory change |
| --- | --- | ---: | ---: |
| Pathfinder | cx67, T3–T5 reruns on cx68 | 26/26 | +0.9 MiB |
| CHORD | cx67, T3–T5 reruns on cx68 | 26/26 | +0.5 MiB |
| CHIME | cx68 | 26/26 | +0.4 MiB |

Counts include successful rechecks and reruns after correcting the tests.
All long runs covered 8640 input frames. The CHIME L40S host was unavailable.
All 78 configs passed `--dry-run`. The 15 CPU controls, Boost
`sky_tone_phase` and `test_frb_tone_chime.j2` passed.
For the saved pathfinder and CHORD T1, T2 and T6 runs, all 1720 file hashes
matched before and after `--check-only`.

The first runs exposed four issues in the checks. Weak off-axis BB tones
need coherent power estimates. The FRB packet-loss writer labels its
allocated tail with −1. The direct CHORD FRB1 kernel rounds each of 192
successive additions. CHIME's two-dish fringes need unit weights to resolve
the normalized pattern. The corrected checks retain the spatial peak and
fringe thresholds.

## Level 2

### 2026-12-12

Tested the Level 2 cases on #1776 at `da276d282`. The
Release CUDA build used FFTW and the production changes listed above,
including the 24576 frequency slots from #1976. The CHIME site check
read `config/fengine/include/fengine_chime.j2` from #2002 at `ce0f6e791`.

| Telescope | NVIDIA A40 hosts | T0 | T11 | T12 | T13 | T14 | T15 | Total |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pathfinder | cx67, cx68 | 6 | 3 | 7 | 4 | 3 | 4 | 27/27 |
| CHORD | cx67, cx68 | 6 | 3 | 7 | 4 | 3 | 4 | 27/27 |
| CHIME | cx67, cx68 | 6 | 3 | 7 | 5 | 3 | 5 | 29/29 |

Counts include reruns and rechecks of saved output. All 23 CPU controls
and the Boost `sky_tone_phase` case passed.

- [T12](T12-loading.md) rejected older F-engine inputs for all three
  telescopes on the source covariance. The runs used a CHORD file with
  the corrected delay sign and new pathfinder and CHIME files from
  RadioTelescopeFEngine.jl at `a9af992`.
- [T13](T13-beam-shape.md) includes coherent leakage between simultaneous
  tones. For CHIME `shape_hfb`, χ² per value was 1.001 for HFB1 and 0.977
  for HFB2. The largest residual was 5.54σ over 4,219,904 values (limit 6.18σ).
- [T15](T15-fringe-stop.md) checked the 4320-frame drift and the REST
  switch on each telescope. The pathfinder resolves the rotation over
  five bins on either side of the switch. Its uncertainty in a single
  bin is 0.57 of the change.

## Level 4. Planned astronomy tests

These tests are proposals for review. The T0 pulse variants, T16, T23 and part of T19 have
runner entries; the other tests have none yet.
Level 3 is reserved for RFI excision: the false-flag rate of the spectral kurtosis on
Gaussian noise, and whether a bright noise-like source is flagged. It has no plan yet.

Use the same build, Jinja templates, generators, readers and Python checks as Levels 1 and 2.
Each astronomy test runs one X-engine node. Choose its coarse channels for the signal under
test and keep the number of local slots in each band. Recover the source parameters from the
written products. T21 also proposes separate receiver tests.

| Test | Telescopes | What to recover |
| --- | --- | --- |
| [T16. Frequency boundaries](T16-frequency-boundaries.md) | All | Relative gain, phase, delay, arrival time and fluence across changes of resolution |
| [T17. Pulsars](T17-pulsars.md) | All | Period, profile, polarization and rotation measure from tracking BB voltages |
| [T18. FRBs](T18-frbs.md) | All | Dispersion measure, arrival time, width and fluence from FRB3 and FRB2, the incoherent beam and baseband dumps |
| [T19. H I emission-line spectroscopy](T19-hi-emission.md) | All | Line profiles and the velocity gradient of a cloud, including U=8 N2 on the pathfinder |
| [T20. H I absorption](T20-hi-absorption.md) | CHIME | Absorption lines in the hyperfine beams (HFB) |
| [T21. Long runs](T21-long-runs.md) | All | Continuity at production cadences, sustained rate on the pathfinder, restarts and receiver file changes |
| [T22. Calibration closure](T22-calibration-closure.md) | All | Input gains from a calibrator, and the beams and visibilities of a second source with those gains |
| [T23. Sky structure and foregrounds](T23-sky-structure.md) | All | Extended-source visibilities and weak H I emission against a bright continuum |

### 2026-12-16

Ran the pathfinder on cx67 (A40) with a Release CUDA build of #2030 with the pulse generator,
over the Level 2 production changes (#1968, #1976, #2002, #2019 and the 464-channel BB
kernel). #1980 is not merged, so the U=8 N2 chain was left out.

- [T0](T0-inputs.md) `pulse`: peak bin 13.604 LSB² (model 13.595), 433 values within 4.52σ,
  covariances of 120 dish pairs within 3.0σ. `pulse_dm`: χ²/dof 1.017 over 2048 bins, all
  within 4.84σ; arrival centroids 3.142, 2.000, 0.863 and 0.157 frames in channels 768–771.
  All three deliberate errors fail.
- [T11](T11-upchan-response.md) `adjacent` passes unchanged.
- [T16](T16-frequency-boundaries.md) `tones`: five boundaries in the upchannelizers, gain
  ratios within 0.25 % (errors 0.14 %), phase steps at most 0.002 rad, residual delay
  0.0002 ± 0.0002 ns. All four deliberate errors fail.

The same day, a second build added develop at `082298040` and #1980 at `463a5b1d0`, with the
pathfinder BB, upchannelizer and FRB kernels regenerated from the merged sources. The runs
above repeat unchanged, T11 `adjacent` now with the split at 6656. T16 `n2` (8128 baselines,
errors from a jackknife over inputs): the baseline phases of coarse 6656 and of its eight
U=8 fine channels agree with coarse 6655 within 0.0019 rad (at most 1.5σ); a 0.05 rad step
fails at 35σ or more. The Boost N2 tests pass on that build.

### 2026-12-17

On the same build, T16 `pulse` and `pulse_dm` (DM = 100 pc cm⁻³) pass at all seven pathfinder
boundaries, including 5984/5985 into the direct U=1 band. Noise level ratios are 1 within
0.21 % (errors 0.10–0.15 %), fluence over the model 0.946 to 1.034 (errors 2.3–2.6 %),
arrival times within 0.36 output samples (errors 0.15). A 1 % gain step and a one-sample shift
fail at every boundary, swapped labels in the tiling check. In both variants 6656 arrives
about 0.3 output samples after 6655 (2.5σ); the runs share the receiver noise.

CHORD and CHIME ran on the same tree with their kernels regenerated; CHIME also merged #1968
and #2002. T0 `pulse` and `pulse_dm`, T11 `adjacent` and T16 `tones`, `pulse` and `pulse_dm`
pass on both. T0 `pulse_dm` has χ²/dof 1.06 (CHORD, 2 channels) and 0.99 (CHIME, 8 channels
at 418 MHz). T16 noise level ratios are 1 within 0.1 % (errors 0.08–0.12 %), arrival times
within 0.22 output samples; all deliberate errors fail.

- T16 `tones` first failed on CHORD at 3660/3661 (−3.8σ): the output tone gain of the U=64
  chain, whose tones come near the int4 clamp, was interpolated between five amplitudes. With
  65 the per-slot factors are 1 within 0.08 %.
- On CHIME the tone factors of the 16 slots first scattered 3.15 times their errors (slot 738
  0.22 % low, 217/218 with a common phase of 0.0016 rad), the same with another noise seed,
  and absent in the input voltages. The tones of 17 groups turned by 0 or ±1/4 cycle per
  U=128 sample. A tone of amplitude 1 reaches about 9 LSB there, beyond the int4 clamp, and the
  rounding gain of a tone that visits only one to four phases depends on its phase, which
  kit.tone_gain averages over. With an odd number of cycles per frame every tone visits at
  least 128 phases in every upchannelizer. The scatter ratios are now 1.00 (CHIME), at most
  1.02 (pathfinder) and 1.34 (CHORD U=64, whose tones reach 6.4 LSB). The pipeline is not
  involved. Gain ratios across the boundaries are 1 within 0.26 % (pathfinder, errors 0.14 %),
  0.10 % (CHORD, 0.05–0.07 %) and 0.03 % (CHIME, 0.03 %).

FRB3 and HFB, on the same tree: in `pulse` and `pulse_dm` every FRB3 code of the checked beams
reconstructs FRB2 within half a step on all three telescopes (up to 5.4·10⁷ samples), FRB3
noise level ratios are 1 within 0.19 % (errors 0.10–0.14 %) and arrival times within 0.36
samples. CHIME `pulse_hfb`: eight HFB bins tile each of the 256 FRB bins; HFB1 noise level
ratios are 1 within 0.03 % (errors 0.02 %), fluence over the model within 1.8 % (errors 0.5 %),
arrival times within 0.02 frames; HFB2 noise level ratios within 0.03 %. All deliberate errors
fail.

[T23](T23-sky-structure.md) ran on the same tree with the extended noise sources. With the new
generator, T0 (all variants), T14, and T16 `n2` and `pulse` pass again on the pathfinder.

- `gaussian`: 112 Gauss–Hermite nodes on the pathfinder and CHORD, 136 on CHIME. On the
  pathfinder and CHORD the fitted flux, centre, widths and angle agree with the source within
  1.8σ (flux 0.5001, angle 30.00° and 29.98°). On CHIME the flux is 0.032 % ± 0.008 % high
  (3.9σ from the scatter over eight bins), and the other parameters are within 1.5σ.
- `polarized`: Q/I, U/I and V/I on the sky are 0.6128, 0.5143, 0.5992 (pathfinder), 0.6122,
  0.5141, 0.6002 (CHORD) and 0.6126, 0.5141, 0.6000 (CHIME); the source has 0.6128, 0.5142 and
  0.6000. The pathfinder's V/I is 3.2σ low against the scatter over eight bins. CHIME recovers
  V through the conjugation of the second Nyquist zone.
- `multiple`: the residuals of both intervals and both seeds are within 4.4σ on the
  pathfinder and CHORD (232 values) and within 4.6σ on CHIME (612 values). This includes the
  baselines on which the two brightest points nearly cancel (130 and 448) or add. A conjugated
  cross product, two swapped neighbouring planes and a 1 % gain step above 600 MHz all fail.
- `foreground`: the line scale from the eight pair differences is a = 0.9988 ± 0.0012
  (pathfinder), 1.0000 ± 0.0009 (CHORD) and 1.0004 ± 0.0006 (CHIME). The continuum runs
  alone give a = −0.003 ± 0.005, −0.002 ± 0.004 and 0.003 ± 0.002. The prediction without
  lines fails at 815σ, 1076σ and 1768σ. About 2 % of the input components reach ±7.

The first version took the errors of the residuals from a jackknife over inputs, as T16 `n2`
does. On CHORD the cross-polarization products of the unpolarized Gaussian on the shortest
baselines then failed at 5.8σ (3.1σ on the pathfinder). On those baselines every product
shares the fluctuations of the same two sky fields, and leaving out one input does not remove
them.
The errors now follow from the rounded covariance of the inputs. The scatter over bins agrees
with them to within 9 % in every variant on every telescope. T16 `n2` compares phases, which
the common fluctuation of a point source does not change.

Watch items: the CHIME Gaussian flux (3.9σ), the pathfinder's V/I (−3.2σ), and channel 3068's
longest quarter in the pathfinder foreground runs (−3.3σ and −3.1σ, which share the continuum
within each pair). All three are within their thresholds.

### 2026-12-18

[T19](T19-hi-emission.md) `place_0` to `place_2` ran on all three telescopes, and `gradient` on
the pathfinder, on the same tree. Each place has three runs with 16 bins each. The fitted
parameters agree with the injected ones within 2.9σ, except one centre on CHIME (below). The
redshifted line has F = 0.37599 MHz (peak snr 0.3) and σ = 500 kHz, and the 12 km/s Galactic
line F = 0.018156 MHz and σ = 24.14 kHz.

- Pathfinder: the residuals are within 3.3σ in the coarse and 4.0σ in the fine channels (4040
  values per place, threshold 5.0σ). The scatter over bins is 0.98 to 1.00 of the model
  variance. Redshifted F is 0.3760 to 0.3763 MHz and σ 499.5 to 500.1 kHz. The Galactic F is
  0.01816 to 0.01821 MHz in the coarse fits and 0.01818 to 0.01820 MHz in the fine fits, with
  fine σ 24.17 to 24.21 kHz. The coarse Galactic channels follow from the fine fits within
  2.7σ. The line scale is a = 1 within 0.0012 (errors 0.0006 to 0.0019) for the redshifted,
  Galactic coarse and Galactic fine lines, and a = 0 fails at 530σ or more. This is the first
  check of the U=8 N2 amplitudes; T16 `n2` checked their phases only.
- `gradient`: the offset along the cloud changes by +32.54 and +32.56 mdeg per km/s, before and
  after transit, against the model's +32.53 and +32.57 (errors 0.035). The reversed gradient
  (−30.3) fails at about 1800σ. The fluxes of the cloud and of the offset component are those
  of the model within 0.12 % (errors 0.07 to 0.11 %).
- CHORD: the residuals are within 4.25σ (750 values, threshold 4.62σ). Redshifted F is 0.37592
  to 0.37614 MHz and Galactic coarse F 0.01815 to 0.01820 MHz. The line scale is 0.9991 to
  1.0005.
- CHIME: the residuals are within 3.1σ (829 values, threshold 4.65σ). Redshifted F is 0.37595
  to 0.37609 MHz and σ 499.7 to 500.4 kHz. The line scale is 0.9998 to 1.0002 (errors 0.0003
  to 0.0004).
- On every telescope the 10 % wider line differs from the other one by 490σ to 1300σ at the
  same flux. The continuum-only runs fit no line flux. Conjugated visibilities and swapped
  neighbouring planes (coarse and fine) fail, and a missing channel at the band edge and fine
  bins one frame late are refused.

Problems in the test code, all fixed:
- The Isserlis term E[δs²] in check_sky.statistic_variance used conj(C_a'b) where C_a'b
  belongs. This splits the error between the real and imaginary parts wrongly when the
  products are complex; the total was right.
- One Bonferroni count over all values put the threshold for the per-bin fits at 16.7σ (7 dof).
  Thresholds now count only the values with the same degrees of freedom; T19 uses 16 bins.
  T23 passes again with both changes on all three telescopes, its scatter ratios are 0.91 to
  1.06, and its thresholds for 7 dof are now 5.1σ to 6.2σ instead of 9.7σ to 11.3σ.
- The first fits mapped the source power to the statistic along one quadratic from a power of 0
  to twice that of the line run. For the continuum runs, far from that run, this misfit the line
  flux by −6.4σ and the line scale by +7.8σ (scatter errors). Each fit now starts from its own
  run's model and uses the quadratic only for the change.
- A swap of 3072 and 3073 cannot show with the line on their common edge, so the swapped pair
  is now the neighbouring pair whose models differ most.
- testSkySignal handed out its work items (channels × blocks of 64 dishes) in contiguous chunks,
  so one thread generated every channel in which the sources emit. With dynamic scheduling the
  gradient runs take 0.89 instead of 4.7 s per frame, and the output is bit-identical. T0 (all
  variants), T14 and T16 `n2` and `pulse` pass on the pathfinder with this build.

No problem in kotekan was found. Watch items: in CHIME `place_1` the redshifted line centre is
−0.51 ± 0.14 kHz from the injected one (−3.7σ, threshold 4.9σ), in the line and the
wider-line runs, which share their noise; the other two places give −0.003 and +0.15 kHz. The
Galactic continuum-only fits give a positive
line flux in all three places on the pathfinder (fine +1.3σ to +2.1σ, coarse +0.4σ to +1.7σ)
and on CHORD (+0.4σ to +1.6σ), up to 0.3 % of the 12 km/s line. In CHORD `place_1` the
cross-polarization of the unpolarized line in 3072 is +4.25σ, which the line and the wider-line
runs share. The CHIME scatter ratios are 0.87 to 0.95. The `gradient` check takes about 45
minutes; the sky model of 33 sources costs 1.6 s per channel and bin boundary.

### Coverage

The templates under `config/integration-tests` follow the F-engine examples in
`config/fengine`. The production configs run other sets of stages. On the `chord` branch,
`config/chord/pathfinder.j2` has no upchannelizer and no FRB beamformer. On `develop`,
`config/chime/chime_upgrade_2numa.j2` has no BB beams and no HFB. CHORD has no production
config yet. The table lists the config that runs each path today.

| Science path | Production config | Test |
| --- | --- | --- |
| N2 visibilities | Pathfinder, CHIME | T19, T23 |
| Fine N2 at U=8 | None; [#1980](https://github.com/kotekan/kotekan/pull/1980) adds it to `config/fengine` | T19 |
| Eigenvectors and gains | Pathfinder, CHIME | T22 |
| Tracking BB beams | Pathfinder | T17 |
| Triggered baseband dumps | Pathfinder, CHIME | T18 |
| Incoherent-beam pulse search | Pathfinder | T18 |
| FRB beams | CHIME | T18 |
| HFB | None | T20 |
| Receivers and writers | Pathfinder, CHIME | T19, T21 |

A test of a path on a telescope whose production config does not run it checks the
template only. Level 4 leaves out the DTV detector, packet capture and the FRB packets
of `frbNetworkSend`.

### Shared setup

- Start with [T0](T0-inputs.md) and T16 on the pathfinder. Extend `testSkySignal` in C++
  for time-dependent spectra and polarization. Apply delays, the four-tap sinc-Hamming
  F-engine filter and receiver noise before int4 rounding. Use a fixed seed and
  `noise_period_frames: 0`. Keep the independent RadioTelescopeFEngine.jl input in
  [T12](T12-loading.md).
- Predict the signal independently in Python. In T0 check the input spectrum, covariance,
  pulse times and continuity across overlap-add blocks and FPGA frames. Record the source
  parameters, seed, rendered config and build revisions. Repeat the relevant Level 1 and 2
  checks on the same build before interpreting an astronomy result.
- Use [#1968](https://github.com/kotekan/kotekan/pull/1968) for the shared CHIME U=128 PFB,
  [#1976](https://github.com/kotekan/kotekan/pull/1976) for grouped FRB1 frequencies and
  direct U=1 on CHORD and the pathfinder, and [#1980](https://github.com/kotekan/kotekan/pull/1980)
  for the additional pathfinder U=8 N2 output. Keep the CHIME setup from
  [#2002](https://github.com/kotekan/kotekan/pull/2002), the tracking changes from
  [#2019](https://github.com/kotekan/kotekan/pull/2019) and the 464-channel pathfinder
  BB kernel used for Level 2.
- Merge `develop` for `sumBBBeamPower` ([#2018](https://github.com/kotekan/kotekan/pull/2018))
  and `bufferGains` ([#1849](https://github.com/kotekan/kotekan/pull/1849)). T18 also needs
  the incoherent-beam search ([#1903](https://github.com/kotekan/kotekan/pull/1903)) and the
  beam dumps ([#2022](https://github.com/kotekan/kotekan/pull/2022)).
- Add the second N2 chain to the shared pathfinder template. Select each accumulator by
  output buffer and give both the same time bins and fringe stopping. Extend the common
  N2 reader to handle one file per frame for both streams, including the fine-channel
  metadata in T19. T19 and T21 exercise the production writers.
- Run with first-stage RFI excision off, as in [T14](T14-n2-noise.md), unless a variant
  says otherwise. The spectral kurtosis responds to bright pulsed signals. T17, T18 and
  T20 each add one run with the production excision settings.

### External references

The generator and the Python predictions share one model of the sky and of kotekan's
conventions. An error in both cancels. [T0](T0-inputs.md) notes that this model ignores
DUT1, polar motion and diurnal aberration. Three checks do not rely on it.

- **Catalogue position.** T17 computes the apparent direction of a catalogued source with
  Astropy and Earth orientation data, and gives kotekan the coordinates as an operator would.
- **Independent input.** T18 repeats one burst with voltages from RadioTelescopeFEngine.jl,
  as T12 does for noise.
- **Recorded sky.** On CHIME replay the 20 s voltage dump of B0329+54 from 2026-09-23
  through `hdf5FileRead`. The pulsar must appear in the FRB2 beam predicted from its
  catalogue position, at its catalogue period. The sweep within a coarse channel must have
  the sign of its dispersion measure in the second Nyquist zone. Add a pathfinder dump of
  a known pulsar when one exists.

### Acceptance criteria

Check counts, shapes, channel IDs, order, beam IDs, masks and FPGA intervals exactly
before fitting the data. Apply the existing rounding bounds from T11–T15 where relevant.

For a family of n comparisons use the two-sided tail probability
`erfc(3 / sqrt(2)) / n` for each residual. Require all residuals to pass.
Choose the threshold according to how the uncertainty was obtained.

- For Gaussian residuals with a known standard error, use `kit.sigma_threshold(n)`.
- For the mean of m independent Gaussian measurements with sample standard deviation s,
  compare the mean residual in units of `s / sqrt(m)` with Student's t distribution
  with m − 1 degrees of freedom. Use at least eight independent realizations when
  estimating the error this way. For paired runs each measurement is one difference.
- For a nonlinear fit or search where neither distribution applies, calibrate the
  statistic on independent simulations under the null hypothesis.

A single burst or transit is one realization. Only use disjoint blocks as independent
measurements if they exceed the correlation time and correlations between blocks
are negligible. Include covariance from shared samples, sources and noise in fits.

Choose the injected flux and duration before the validation runs. Require the injected
signal to be detectable at the same threshold and test the corresponding null model on
control data. Record the flux and all residuals, including failed fits.

Agreement within the errors shows nothing if the errors are large. Each test note states
deliberate errors and their sizes. Choose the flux and duration so that each of them fails
at the threshold, and verify that it does.
