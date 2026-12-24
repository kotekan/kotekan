# T4. Overflow

`overflow` uses a constant 7 + 7i voltage at zenith and an amplitude-7
off-axis tone with period 128 samples. Disable RFI excision so the
correlator sees the full signal.

Compare integer N2 tiles exactly with the accumulated products. Check
the PFB against a four-tap calculation, allowing 0.02 LSB around rounding
ties. Check BB scales against the gain and the norm of the active integer
weights. Predict the complex sum, multiply by the scale in 64 bits, add
2²³, shift by 24 and clamp to ±127 or ±7. Every component must match.

For D active dishes of equal weight w on an M × N grid, the FRB1 bound
is 98 × 2 (D |w|)² / (4 M N) with a 1% rounding allowance. For constant
input also check the zenith intensity against the verified quantized PFB
power averaged over the fine channels feeding each output. The direct
U=1 path accumulates identical terms in half precision. Propagate the
1% bounds through the rounded multiply-adds. Require positive FRB2
response in each coarse channel. For constant input, check every illuminated
fine channel at every time. Check FRB3 reconstruction as in T3.
