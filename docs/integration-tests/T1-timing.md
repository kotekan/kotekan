# T1. Timing

Run `timing` at sample zero and at an aligned FPGA sequence number above 2³³.
A zenith tone lasts 3000 samples, starting 1000 samples into the fourth input
frame. Input and BB power must occupy exactly that interval.

The four-tap PFB starts at T* = 3 Umax / 2, rounded up to the output alignment.
This gives 96 samples on pathfinder and CHORD and 49152 on CHIME. Check each
PFB's support and power centroid to a quarter of its output sample. FRB1 and
FRB2 centroids must agree to a quarter of the FRB integration time. On CHIME,
check which HFB1 samples and HFB2 frames contain signal.

Before reading labels, check the configured frame count, shape, dimension names,
strides and frequency slots. The outer FRB2 time stride is 256 Tds and the inner
stride is Tds. Even a single frame has to carry the correct strides. For
multi-frame files check the per-frame metadata as well.
