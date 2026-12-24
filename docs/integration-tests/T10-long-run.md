# T10. Long run

`longrun` runs 8640 input frames with an off-axis tone, Gaussian noise,
random packet loss at 10⁻⁴ and changing poisoned inputs. Exercise ring
buffer wraps and the mask and beam lifetimes together.

Check the frame numbers, first sample and cadence including writer
decimation. Verify the feed and packet-loss masks, beam IDs and
positions, and N2 loss counts. Inspect the first 16 frequencies of
each N2 integration for correct flags and counts and finite products
and weights. Check the source peak at the predicted tone slot in
every saved FRB2 frame.

Sample resident memory every 30 s. Discard the first 60 s and require
at least six further measurements. The median of the last third may
exceed that of the first third by at most 32 MiB. Report GPU memory
separately. `--variant short` runs 216 frames as a smoke test and
can finish with too few samples to measure growth.
