# T2. Phases

Use a tone at 19.5/64 baseband cycles per sample, or 39.5/128 on CHIME. The
`bb` and `frb2` variants put it on a beam, `offgrid` places it between beams
and `n2` uses a stronger tone with fringe stopping disabled.

Let s be +1 in odd Nyquist zones and −1 in even zones. The sky frequency
changes by s times the baseband offset. A source in direction n has voltage
phase +2π s ν n·r/c. The time dependence still uses the baseband offset.
BB steering has the opposite sign and uses the coarse-channel centre.
The independent quarter-wave controls in `test_Telescope` and `regressions.py`
check both signs and the reversed baseline.

| Quantity | Acceptance |
| --- | --- |
| Input, first 2048 samples of every eighth channel | Absolute mean phase ≤ 1°, 99th percentile absolute phase ≤ 30°, median amplitude ratio 0.95–1.05 |
| PFB | Predicted fine channel, mean within 2°, 99th percentile ≤ 10°, amplitude ratio 0.8–1.25 |
| N2, E_a conj(E_b) | Mean within 2°, 99th percentile ≤ 10°, median amplitude ratio 0.9–1.1 |
| BB | Coherent power peaks in the predicted beam where the prediction separates the two strongest beams by at least 25% and one power unit. Skip peak location if every beam is below 10% of on-source power. |
| FRB1 | Peak within one bin on each periodic axis in the tone slot. Predict p = −2 s M ν n_M d_M/c modulo 2M and similarly q. CHIME swaps the axes. |
| FRB2, on its grid | In every coarse channel the tone slot must hold the strongest excess. After median subtraction the maximum must be positive and the source beam must reach 98% of it. Grating-lobe ties are allowed. |

CHIME uses the same U=128 voltages for FRB and HFB. Reduce the PFB gain
by √2 in this test to limit int4 saturation. FRB1 groups eight adjacent
fine channels. The N2 prediction orders the inputs by cylinder before
forming the upper triangle.
