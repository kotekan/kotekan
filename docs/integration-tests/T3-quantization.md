# T3. Quantization

`quantization` adds a weak tone to Gaussian noise with rms 2.8 LSB per
component. For int4 voltages, packed BB and 4-bit FRB3, require rms
0.5–3.5 LSB, at most 5% saturation and no −8 code in the used slots.
For int8 BB, exclude −128 and require 0.8–1.25 times the expected rms.

T3, T4, T8 and T9 compare FRB3 with FRB2 in groups of beams. With the
recorded half-precision offset and scale, an interior code must reconstruct
the sample within half a step plus float32 roundoff. At either clipping
limit only the inward error is bounded. Require finite offsets, finite
nonnegative scales and exact agreement between the mask and no-data codes.
A zero scale requires the kernel's constant code and agreement with the
offset to the precision lost on storing the scale. Empty chunks have zero
parameters. Require valid samples in the capture.

* `cudaQuantize4` packs the earlier sample into the low nibble. Codes
  −7…7 share parameters over 256 times. −8 marks no data.
* `cudaQuantize8` uses codes 1…254 and 0 for no data, with parameters per
  16 frequencies by 16 times. CHIME's increasing baseband index already
  follows decreasing sky frequency. Preserve this order in each packet.
