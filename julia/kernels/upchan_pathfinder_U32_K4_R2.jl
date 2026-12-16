include("setup_pathfinder.jl")
const U = 32
const K = 4
# The N2 correlator reads T/U output samples at a time, so the output ring holds twice that
const Tbar_ring_factor = 2
include("upchan.jl")
