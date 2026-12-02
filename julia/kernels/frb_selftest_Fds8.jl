# Self-test driver for the FRB beamformer that sums `Fds` input frequencies into each output
# frequency. See `frb_selftest.jl`.
include("setup_smallfinder.jl")
const U = 64
const Fds = 8
include("frb.jl")
main(; run_selftest=true)
