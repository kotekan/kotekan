# T5. Gains

`gains` runs the same noise and weak tone twice. In the scaled run each
PFB gain receives a distinct multiplier in [1, 2), the BB gain doubles
and the FRB1 weights halve. CHIME changes the default feed gains.

Infer pre-rounding noise from the rounded Gaussian model for int4.
Check PFB and BB ratios within 3%. Sum FRB1 intensity across the spatial
FFT grid. For each band and fine channel the expected ratio is the
squared weight ratio times the ratio of the measured PFB powers summed
over the corresponding coarse channels and group of fine channels.
The direct path has unit input power ratio. Require agreement within 1%.
