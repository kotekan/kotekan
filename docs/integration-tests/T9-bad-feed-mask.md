# T9. Bad feeds

`badfeeds` compares poisoned and clean input for full and half arrays
with identical masks. Each period of three mask lifetimes selects
three to five random bad inputs. The RFI, BB and FRB1 masks last
three frames, and N2 receives a mask every frame. Check both streams
against the schedule. CHIME uses cylinder order for N2 output and
beamformer order for the voltage and mask comparison.

Save one voltage frame per period. Check eight samples of every input
at the first frequency against the clean run and the deterministic
hash for that input and sample. Missing inputs must also be poisoned.
CHIME uses valid nibbles to pass the input transpose.

Check BB phases, FRB1 weights, RFI statistics and N2 flags and counts.
Compare the data for good inputs and unexposed filter windows. Check
FRB3 reconstruction in both runs and exact equality for entire clean
chunks. A nine-frame period leaves a clean 256-sample chunk and a
later transition in the two FRB frames.

## T9r. REST update

`badfeeds_rest` starts clean. Post an asymmetric list of bad inputs
with an effective time one sample after the start of frame 180.
Both mask streams must switch once at the next shared boundary.
Check BB phases, FRB1 weights, RFI counts and N2 flags against the
written masks.
