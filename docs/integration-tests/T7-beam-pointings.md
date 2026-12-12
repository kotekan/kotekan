# T7. Beam pointings

`beams` exercises the grid and a shuffled manual list with a source
common to BB and FRB2. Verify every ID, position and lifetime boundary.
Check BB peaks per lifetime and FRB2 peaks per frame using T2's criteria.

Measure complex BB amplitude in 512-sample windows and FRB2 excess
power in 16-sample windows. Estimate noise from residuals within
lifetimes. Check individual windows against six robust standard
deviations with a 0.5% floor. Compare adjacent lifetime medians and
each median with the first, with an additional 5% ceiling. A gain
step or phase jump cannot increase its own tolerance.

`updates` uses a BB tracking beam at azimuth 0° and elevations
60° → 30° → 60°. Wait for a pointing record at each requested position
before sending the next update. Two fixed beams provide simultaneous
references. Check the tracking ID, position and first FPGA sample of
each lifetime. For every voltage frame the tracking beam must match
the selected reference exactly, and the two references must differ.
