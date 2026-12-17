# T16. Frequency boundaries

**Implemented** in python/integration-tests/check_boundaries.py: `tones` for the boundaries
where both channels pass through an upchannelizer, `pulse` and `pulse_dm` for all boundaries in
FRB2 and FRB3, `pulse_hfb` for HFB1 and HFB2 on CHIME, and `n2` for the baseline phases at
the start of the pathfinder's U=8 N2 chain. FRB3 must reconstruct FRB2 within half a code step
in every sample (a one-sample shift between them must fail), and its noise level and arrival
times pass the FRB2 comparisons; its fluence clips. `pulse_hfb` uses pulses two frames wide,
one in every other HFB2 sample, at zenith (HFB1 beam (0, 0)); HFB2 has no arrival times, and
eight HFB bins must tile each FRB bin. On CHIME, with one FRB band, the boundaries are the adjacent pairs
217/218, 512/513 and 955/956. `tones` compares a boundary with the slot-to-slot variation of
its upchannelizer: it scales the errors by the scatter of all slots' factors (Birge ratio)
when that exceeds 1, and reports the ratio. Every tone has an odd number of cycles per frame,
so that it visits at least 128 phases per upchannelizer output: near the int4 clamp the
rounding gain of a tone at 0 or ±1/4 cycle per output sample depends on its phase.

The pulse variants use eight pulses (independent noise) at the FRB2 beam nearest zenith, 2/D
S/SEFD per input. Per coarse channel they compare the noise mean between the pulses, over Σ W2,
with the rounded power of the samples a bin averages (frb.jl's FRB1 is the mean power); the
fluence over the noise mean with |AF|² / (Σ W2 · cells) times the pulse fluence and the signal
that the int4 roundings keep; and the arrival time with the peak plus the dispersion delay of
each bin. `pulse_dm` emits each boundary's pulses only from the lines c − 3 .. c + 2, so that
the pulses of different boundaries do not cross. Deliberate errors: a 1 % gain step and a shift
by one output sample on the upper side, and swapped labels in the tiling check.
Compare the response on both sides of each change in spectral resolution.
[T11](T11-upchan-response.md) checks adjacent coarse channels within a band. T16 uses the
same predictions to look for a discontinuity between bands. Use one flux scale and one
FPGA time origin across the band. A separate fit in each band could hide the error.

## Errors this test catches

- A missing gain factor when FRB1 changes the number of fine channels it sums.
- A phase or timestamp step at a change of PFB factor or at the direct U=1 path.
- A reversed frequency axis, a missing edge channel or a fine channel assigned to two bins.

## Input

Read the PFB schedule and the FRB output schedule separately from the rendered config.
For each first coarse channel c of a new band, put c−1 and c in the last and first slots
of the two bands. Keep the other slots in their original bands.

| Telescope | Coarse channels | Transition |
| --- | --- | --- |
| CHORD and pathfinder | 1749/1750, 2263/2264, 2911/2912 | FRB1 grouping changes within U=64 |
| CHORD and pathfinder | 3660/3661, 4645/4646, 5984/5985 | PFB factor changes, ending at direct U=1 |
| Pathfinder | 6655/6656 | Additional U=8 N2 coverage starts at 1300 MHz |
| CHIME | Adjacent pairs including 217/218, 512/513 and 955/956 | Descending sky frequencies, eight U=128 channels per FRB1 bin |

With #1980, split the pathfinder U=1 range at 6656 when choosing channels for T11
`adjacent` as well. Keep exactly 96 channels at or above 6656 in local slots 368–463.
Centring all 137 U=1 channels together would put all of them above the cutoff.

## Variants

- **Tones.** Inject weak tones of known phase at a common FPGA tick. Use a source away
  from zenith to give a known geometric delay. Sample both sides of each boundary,
  including the outermost fine channels in each band. Keep BB and upchannelized
  voltages, N2 visibilities, beam positions and the applied gains.
- **Pulse.** Inject a broadband pulse with a smooth spectrum. Start with zero dispersion
  and repeat with [T18](T18-frbs.md)'s dispersed signal. Keep FRB2, FRB3 and the scales
  and offsets. On CHIME also keep HFB1 and HFB2 and use a pulse long enough to sample
  the HFB integrations.

## Checks

1. Order by sky frequency using the configured Nyquist zone. For adjoining bins verify
   that the centre spacing equals half the sum of their widths. On CHIME the eight
   consecutive HFB frequency intervals must cover exactly one FRB interval. Check
   both internal groups and groups on either side of a coarse-channel boundary.
2. Divide the complex tone estimates by the predicted response, including geometric
   delay, T11's window, quantization and beam gain. Compare relative amplitudes and
   phases across each boundary. Fit residual delay from the phase slope and check for
   phase steps relative to the fit. Check N2 baseline phases as well. A phase common
   to all feeds cancels in N2 and intensity products, so the voltage checks matter.
3. Integrate the predicted pulse over each output's spectral and time response.
   Compare arrival-time and spectral-fluence residuals across boundaries using
   [the shared criteria](README.md#acceptance-criteria). Include covariance where
   adjacent filters overlap.
4. Repeat the analysis after changing the data on one side of a boundary, one error
   at a time: a gain step of 1 %, a phase jump of 0.05 rad, a shift by one output
   sample, and the labels of the two bins at the boundary swapped. Each must fail.
   [T5](T5-gains.md) already requires FRB1 ratios within 1 %.

The predicted phase of each PFB includes its own window centre and start (T11), so
a step between bands is an alignment error even though no product carries that phase.
