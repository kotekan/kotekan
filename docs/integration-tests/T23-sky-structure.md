# T23. Sky structure and foregrounds in N2

**Planned for the pathfinder, CHORD and CHIME.** Resolve an extended source,
then recover weak H I emission in the presence of a bright, smooth continuum.
[T19](T19-hi-emission.md) measures individual line profiles. Here the spectra
are known and the observables are the complex visibilities and their variation
with baseline, frequency and time.

## Errors this test catches

- Station reordering or conjugation that reverses the apparent motion of a source.
- Cross-polarization products that are conjugated or assigned to the wrong pair.
- Incorrect relative phases of different sky components near a visibility null.
- Foreground leakage from an incorrect frequency response or int4 rounding model.

## Input

Use coarse channels 3058, 3068, 3070, 3071, 3072 and 3084 on the pathfinder
and CHORD and 505–520 on CHIME. The pathfinder and CHORD frequency separations
range from 0.1953125 to 5.078125 MHz. Use the same sky on each instrument with its own
beam, channel response and baselines. Keep the other slots filled with receiver
noise. Use [T19](T19-hi-emission.md)'s short integrations.

Generate independent complex Gaussian fields for different point components.
For unpolarized emission use independent fields of equal variance in the two
polarizations. Share each field across feeds and overlapping F-engine channels
as in [T0](T0-inputs.md). The cost per sample scales with the number of components
times the number of inputs. Generate sky only for the selected channels and
their filter support. Measure generation time per frame with 1, 8 and 16
components, including all 2048 inputs on CHIME, to estimate the cost of each run.

## Variants

### Analytic source

Use an unpolarized elliptical Gaussian with a flat spectrum at 600 MHz. Hold it fixed
in grid coordinates and disable fringe stopping. Specify apparent brightness per unit
area in direction cosines, including the primary beam and solid angle factor. Use centre
μ = (0.004, −0.003), FWHM 0.6° by 0.3° and major axis 30° from the x axis. Let Σ be its
covariance and S its integrated power per polarization. For the planar test arrays the
same-polarization sky contribution before filtering and quantization is

    V_ab = S exp(−2π² qᵀΣq) exp(2πi z q·μ),    q = (ν/c) (r_a − r_b) in the grid plane.

Generate this variant only in the common 600 MHz channel, including its filter
support. Choose the Gauss–Hermite quadrature order before generating voltages.
Compare the quadrature sum with the analytic visibility on the baselines under
test and require an error small compared with the statistical error. Record the
number of nodes and cost separately.

Use [T15](T15-fringe-stop.md)'s station order for `E_a conj(E_b)`, with z = −1 on
CHIME and +1 elsewhere. Compare real and imaginary parts on short, long, redundant
and non-parallel baselines, including those that resolve out the source. Fit the flux,
centroid, size and orientation jointly. Include receiver noise in autocorrelations and
check that cross-polarization products have zero mean.

Repeat with a point source that has [T17](T17-pulsars.md)'s polarization ellipse and no
Faraday rotation. Generate both polarizations from the same field with the
specified relative amplitude and phase. Check the complex `X conj(Y)` including
the geometric phase and CHIME's Nyquist-zone convention.

### Multiple sources

Enable fringe stopping. Observe two short intervals centred 60 s before and after
transit by setting the start times independently. Place 16 point components within
2° of transit. Give them distinct fluxes and Gaussian lines of standard deviation
0.5 MHz centred between 597 and 603 MHz. Group nearby components with similar
line centres. Fix their positions and spectra across all seeds. Choose baselines
where two bright components nearly cancel and others where they add.

Predict each baseline by summing the complex fringes weighted by the apparent
brightness of each component at each sky frequency. Integrate over the filter
and add the receiver noise covariance. Apply the int4 model to the sum before
averaging in time as in T14 and T15. Compare real and imaginary residuals even
at nulls, where a phase or fractional error is ill-defined.

### Weak emission against a foreground

Add a bright continuum with a smooth power law at each position. Its visibility
can vary rapidly with frequency as the fringe rotates. Keep the H I template
fixed apart from one overall brightness scale. Run each seed twice, with and
without the lines. Preserve the continuum and receiver noise realization within
each pair. Choose the contrast before validation and check for clipping with
[T12](T12-loading.md).

Let C include the continuum and receiver noise covariance, H the line covariance,
and Q the expected visibility after [T14](T14-n2-noise.md)'s int4 rounding.
For an H I scale a the predicted difference is

    ΔV(a) = Q(C + a H) − Q(C).

Fit a to the measured differences. Apply Q separately to both runs since
rounding does not cancel. Check the individual runs too. Estimate the error
from differences within at least eight independent pairs. Include both the
shared noise within each pair and covariance across baselines and frequencies.

## Checks

1. Recover the Gaussian parameters in the fixed observation. In both transit
   intervals compare the complex visibilities with the multiple-source model.
   Group residuals by baseline length and frequency separation.
   Compare cross products of visibilities at different frequencies with the
   prediction for this sky. Use independent seeds for the two factors to
   avoid a noise bias.
2. Recover a = 1 in the paired runs. Fit the continuum-only data against
   `Q(C + a H)` and require consistency with a = 0. Apply the
   [shared criteria](README.md#acceptance-criteria) to both fits.
3. Require the checks to reject a conjugated cross product, a swap of two
   adjacent frequency planes and a 1 % gain step on one side of 600 MHz.
   Omitting the lines from the prediction must fail even with the foreground.
