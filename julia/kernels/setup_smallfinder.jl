# Configuration name
const setup = :smallfinder
# See `setup_charts.jl` for what `compute_capability`, `ptx_compat`, and
# `cuda_arch` mean.
const compute_capability = v"8.6" # A40
const ptx_compat = v"8.0"
const cuda_arch = "sm_86" # A40

# Time between time samples
const sampling_time_μsec = 16384 / 3200

# Number of complex number components
const C = 2

# Number of polarizations
const P = 2

# Number of dishes
const D = 64

# Number of coarse frequencies per GPU
const F = 48                    # same as CHORD, for simplicity

# Number of time samples per frame processed by the GPU, times the Kotekan buffer depth
const T = 4 * 8192

# Maximum number of coarse frequencies per upchannelizer, by upchannelization factor, rounded up
# to a power of 2. An upchannelizer may feed several FRB output bands (see `F_per_band`).
const F_per_U = Dict(1 => 16, 2 => 16, 4 => 16, 8 => 8, 16 => 16, 32 => 16, 64 => 32, 128 => 1)

# Maximum number of coarse frequencies per FRB output band, by the upchannelization factor of the
# band's output frequencies, rounded up to a power of 2. This sets the size of the FRB weights.
const F_per_band = Dict(1 => 16, 2 => 16, 4 => 16, 8 => 8, 16 => 8, 32 => 8, 64 => 4, 128 => 1)

# Maximum number of fine frequencies per GPU, for all upchannelization factors combined
const Fbar_out = 512

# FRB downsampling factor for U=1
const Tds_U1 = 192
