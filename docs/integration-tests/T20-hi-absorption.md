# T20. H I absorption in CHIME hyperfine beams

**Planned for CHIME.** Recover an absorption profile from HFB2 as a continuum source
transits the beams. [T13](T13-beam-shape.md) checks HFB beam shape. This test uses
the resulting spectrum to measure line positions, widths and optical depths.

## Errors this test catches

- Reversed fine channels in the second Nyquist zone or a gain change across a coarse edge.
- A beam response or channel response mistaken for absorption.
- A line made shallower by summing HFB channels using the FRB1 grouping.

## Input

Include coarse channels 953–956 in the node's 16 channels. Use the shared U=128 PFB
from [T16](T16-frequency-boundaries.md). The HFB spacing is 3.05176 kHz. Move the
source with the sky as in [T15](T15-fringe-stop.md). At that rate it crosses only a
small part of a beam in a short run. Observe five short intervals instead, with start
times that put the source at the beam centre, at both half-power points and midway to
both neighbouring beams, as [T23](T23-sky-structure.md) does around transit.
Increase the continuum flux to measure the profile in a short run and check for
clipping with [T12](T12-loading.md). `chime_upgrade_2numa.j2` has no HFB, so this
test checks the template's HFB chain.

Use the two Gaussian optical-depth components towards NVSS J164725+375218 from
[Amiri et al., Table 1](https://doi.org/10.3847/1538-4357/ae3de7).

| Centre (MHz) | FWHM (kHz) | Peak optical depth |
| ---: | ---: | ---: |
| 426.859 | 58 | 0.067 |
| 426.915 | 37 | 0.054 |

Sum the optical depths at each sky frequency. Multiply the continuum voltage by
exp(−τ/2) before the F-engine filter. Leave receiver noise unchanged. Use the
same continuum, pointing and noise realization for each comparison.

## Variants

- **Continuum.** Set τ = 0. Use this observation to predict the continuum response
  and check the line fit for spurious absorption.
- **Two components.** Inject both lines and fit their parameters jointly.
- **Narrow line.** Use a single line two HFB channels wide at half maximum
  (6.10 kHz) with peak optical depth 0.067.
  Move it from a fine-channel centre to the edge and into the next channel.
  Repeat across coarse channels 955 and 956 at 426.7578125 MHz. Hold its
  width and peak optical depth fixed throughout.

## Output and checks

1. Save HFB2, its beam IDs and positions, and enough HFB1 samples to check the
   averages and estimate the noise as in T13. Verify the order of the 128 fine
   channels, the averaging of 20 HFB1 samples per HFB2 sample (838.8608 ms)
   and the time and frequency axes in the source beam and its neighbours.
2. Fit the transmitted continuum after subtracting the receiver background.
   Integrate the product of the continuum, exp(−τ), the beam gain and the channel
   power response over each time and frequency bin. Taking the logarithm before
   averaging would bias the recovered depth of an unresolved line.
3. Compare fitted centres, widths, peak optical depths, equivalent width
   (the frequency integral of 1 − exp(−τ)) and SNR with the predictions using
   the [shared criteria](README.md#acceptance-criteria). Check the change in
   centroid and conservation of fitted line area across both edges. Repeat the
   analysis with the two edge channels interchanged and with a gain step of 1 % in
   one coarse channel. Both errors must be detected. The fitted line parameters must
   agree between the five intervals.
4. Repeat the two-component run at the beam centre with the production RFI excision.
   Report the fraction of flagged samples in and next to the line channels, and the
   change in the fitted depths.
