# T8. Packet loss

`packetloss` compares a clean reference with sparse (10⁻⁴) and dense
(10⁻²) random loss plus intervals chosen to cross frame, PFB and FRB
boundaries. Random loss covers packets of 16 samples and four frequencies. The mask resolves pairs of samples. CHIME
uses zero lost voltages in both cases. Other telescopes use zero in
the sparse run and the no-data code in the dense run.

Predict the input, expanded, BB, PFB and FRB masks from the loss
schedule. Extend each FRB integration by 3 U_input / 2 samples at
each end for a four-tap PFB. The direct U=1 path needs no extension.
Compare valid output samples to the reference and verify FRB3 codes
against the predicted mask.

For sparse loss check the per-frame N2 counts and first integration.
Require all expected products, good input flags and finite real and
imaginary components and weights in both captures. Subtract the lost
products from the reference sum. The remaining sum must agree to
10⁻⁶ times the sum of the two measured magnitudes.
