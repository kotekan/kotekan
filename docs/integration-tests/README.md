# X-engine integration test validation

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
