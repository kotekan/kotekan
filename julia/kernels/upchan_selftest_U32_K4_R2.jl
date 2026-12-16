include("setup_selftest.jl")
const U = 32
const K = 4
const Tbar_ring_factor = 2
include("upchan.jl")
# As for `upchan_selftest_U32_K4.jl`, with an output ring of twice the default length
nerrors = main(; run_selftest=true, testcase=:tone)
nerrors += main(; run_selftest=true, testcase=:constant)
nerrors += main(; run_selftest=true, testcase=:impulse)
nerrors += main(; run_selftest=true, testcase=:tone, twrap=true)
nerrors == 0 || error("*** SELF-TEST FAILED: $(nerrors) mismatches ***")
