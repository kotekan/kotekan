# CHORD upchannelization kernel
# <CHORD_GPU_upchannelization.pdf>

# TODO: Use Base.remove_linenums!

using CUDA
using CUDASIMDTypes
using IndexSpaces
using Mustache

const Memory = IndexSpaces.Memory

bitsign(b::Bool) = b ? -1 : +1
bitsign(i::Integer) = bitsign(isodd(i))

ilog2(i::Integer) = (@assert i == nextpow(2, i); trailing_zeros(i))

idiv(i::Integer, j::Integer) = (@assert iszero(i % j); i ÷ j)

Base.clamp(x::Complex, a, b) = Complex(clamp(x.re, a, b), clamp(x.im, a, b))
Base.clamp(x::Complex, ab::UnitRange) = clamp(x, ab.start, ab.stop)
Base.round(::Type{T}, x::Complex) where {T} = Complex(round(T, x.re), round(T, x.im))

function shrink(value::Integer)
    typemin(Int32) <= value <= typemax(Int32) && return Int32(value)
    typemin(Int64) <= value <= typemax(Int64) && return Int64(value)
    return value
end
function shrinkmul(x::Integer, y::Symbol, ymax::Integer)
    @assert x >= 0 && ymax >= 0
    # We assume 0 <= y < ymax
    if x * (ymax - 1) <= typemax(Int32)
        # We can use 32-bit arithmetic        
        return :($(Int32(x)) * $y)
    elseif x * (ymax - 1) <= typemax(Int64)
        # We need to use 64-bit arithmetic        
        return :($(Int64(x)) * $y)
    else
        # Something is wrong
        @assert false
    end
end

linterp(x1, y1, x2, y2, x) = (x - x2) * y1 / (x1 - x2) + (x - x1) * y2 / (x2 - x1)
@assert(linterp(1.0f0, 2.0f0, 3.0f0, 4.0f0, 1.0f0) == 2.0f0)
@assert(linterp(1.0f0, 2.0f0, 3.0f0, 4.0f0, 3.0f0) == 4.0f0)
@assert(linterp(1.0f0, 2.0f0, 3.0f0, 4.0f0, 2.0f0) == 3.0f0)

function interp(table, x)
    @assert !isempty(table)
    @assert x ≥ table[begin].first
    @assert x ≤ table[end].first
    for n in 1:(length(table) - 1)
        if x ≤ table[n + 1].first
            return linterp(table[n].first, table[n].second, table[n + 1].first, table[n + 1].second, x)
        end
    end
    @assert false
end
let
    table = [1.0f0 => +1.0f0, 2.0f0 => -1.0f0, 3.0f0 => +3.0f0]
    @assert interp(table, 1.0f0) == +1.0f0
    @assert interp(table, 1.5f0) == +0.0f0
    @assert interp(table, 2.0f0) == -1.0f0
    @assert interp(table, 2.5f0) == +1.0f0
    @assert interp(table, 3.0f0) == +3.0f0
end

# Base.sinc isn't inlined, probably too complex
@fastmath @inline sinc1(x) = iszero(x) ? one(x) : sinpi(x) / (pi * x)

# sinc-Hanning weight function, eqn. (11), with `N = U+1`
@fastmath @inline function Wkernel(s, M, U)
    s′ = (2i32 * s - (M * U - 1i32)) / Float32(2 * (M * U)) # normalized to (-1/2; +1/2)
    return cospi(s′)^2 * sinc1(M * s′)
end

# CHORD Setup

# Compile-time constants

setup::Symbol
F::Integer
T::Integer
U::Integer
K::Integer                      # output bit depth; see sect. 5.1

const F̄ = F_per_U[U] * U

include("upchan_taps.jl")
const M = upchan_number_of_taps
# We support 4-bit and 8-bit output. 4-bit output is offset-encoded (see
# `swap_offset`) with nibbles swapped; 8-bit output is plain two's complement.
@assert K == 4 || K == 8

# Derived constants

const Packed = true
if U == 2
    const W = 2
    const B = 16
elseif U == 4
    const W = 4
    const B = 8
elseif U == 8
    const W = 8
    const B = 4
elseif 16 <= U <= 128
    const W = 16
    const B = 2
else
    @assert false
end
const Touter = 256              # 512 uses too much shared memory

@assert W ≤ U
@assert Touter % U == 0
@assert Touter % (4 * W) == 0

const Ubits = trailing_zeros(U) # k
const Wbits = trailing_zeros(W) # l
@assert U == 1 << Ubits
@assert W == 1 << Wbits

# How many Ē values (i.e. complex dish samples) are packed into one 32-bit
# word, and the resulting number of words per (polr, freq, tbar) dish row.
# Each value takes `2K` bits, `K` for the real and `K` for the imaginary part.
const Ēdishes_per_word = idiv(32, 2 * K) # K=4 => 4, K=8 => 2
const Ēwords_per_row = idiv(D, Ēdishes_per_word)

# Largest representable output magnitude, and the reserved "no data" value
const Ēmax = (1 << (K - 1)) - 1      # K=4 => 7, K=8 => 127
const Ēnovalue = -(1 << (K - 1))     # K=4 => -8, K=8 => -128

# Machine setup

const num_simd_bits = 32
const num_threads = 32
const num_warps = W
const num_blocks_per_frequency = idiv(D * P, 128)
const num_blocks = num_blocks_per_frequency * F
const num_blocks_per_sm = B

# Benchmark results:

# Setup for full CHORD on A40:
#
# benchmark-result:
#   kernel: "upchan"
#   description: "Upchannelizer"
#   design-parameters:
#     number-of-complex-components: 2
#     number-of-dishes: 512
#     number-of-frequencies: 21
#     number-of-polarizations: 2
#     number-of-taps: 4
#     number-of-timesamples: 32768
#     sampling-time-μsec: 1.7066666666666668
#     upchannelization-factor: 16
#   compile-parameters:
#     minthreads: 512
#     blocks_per_sm: 2
#   call-parameters:
#     threads: [32, 16]
#     blocks: [168]
#     shmem_bytes: 69888
#   result-μsec:
#     runtime: 2724.4
#     scaled-runtime: 2075.7
#     scaled-number-of-frequencies: 16
#     dataframe-length: 55924.1
#     dataframe-percent: 3.7

# CHORD indices

@enum CHORDTag begin
    CplxTag
    TimeTag
    DishTag
    PolrTag
    FreqTag
    MTapTag
    ReplTag
    ThreadTag
    WarpTag
    BlockTag
end

const Cplx = Index{Physics,CplxTag}
const Time = Index{Physics,TimeTag}
const Dish = Index{Physics,DishTag}
const Polr = Index{Physics,PolrTag}
const Freq = Index{Physics,FreqTag}
const MTap = Index{Physics,MTapTag}
const Repl = Index{Physics,ReplTag}

# Combine dishes and polarizations
# TODO: Reorder dishes
const dish_polr = [
    [Dish(:dish, 1 << bit, 2) for bit in 0:(ilog2(D) - 1)]..., [Polr(:polr, 1 << bit, 2) for bit in 0:(ilog2(P) - 1)]...
]
const dish_polr_in = [
    [Dish(:dish_in, 1 << bit, 2) for bit in 0:(ilog2(D) - 1)]..., [Polr(:polr_in, 1 << bit, 2) for bit in 0:(ilog2(P) - 1)]...
]

make_register_pair(index::Index{Physics}) = index => Register(index.name, index.offset, index.length)
make_unrolled_loop_pair(index::Index{Physics}) = index => UnrolledLoop(index.name, index.offset, index.length)

# Comine 1 SIMD bit and 5 thread bits. This is useful for tensor core
# multiplications.
const simd_threads = [SIMD(:simd, 1 << 4, 2), [Thread(:thread, 1 << [1, 0, 2, 4, 3][bit], 2) for bit in 1:5]...]

# Layouts

# Global memory layouts

const layout_G_memory = Layout([
    FloatValue(:floatvalue, 1, 16) => SIMD(:simd, 1, 16),
    Freq(:freq, 1, 2) => SIMD(:simd, 16, 2),
    Freq(:freq, 2, idiv(F̄, 2)) => Memory(:memory, 1, idiv(F̄, 2)),
])

const layout_E_memory = Layout([
    IntValue(:intvalue, 1, 4) => SIMD(:simd, 1, 4),
    Cplx(:cplx, 1, C) => SIMD(:simd, 4, 2),
    Dish(:dish, 1, 4) => SIMD(:simd, 8, 4),
    Dish(:dish, 4, idiv(D, 4)) => Memory(:memory, 1, idiv(D, 4)),
    Polr(:polr, 1, P) => Memory(:memory, idiv(D, 4), P),
    Freq(:freq, U, F) => Memory(:memory, idiv(D, 4) * P, F),
    Time(:time, 1, T) => Memory(:memory, idiv(D, 4) * P * F, T),
])

# The intra-word index assignment is eqn. (145) for K=4 and eqn. (149) for
# K=8; a 32-bit word holds `Ēdishes_per_word` complex samples either way.
const layout_Ē_memory = if K == 4
    Layout([
        # eqn. (145): b0 b1 b2 <-> ReIm, d0, d1
        IntValue(:intvalue, 1, 4) => SIMD(:simd, 1, 4),
        Cplx(:cplx, 1, C) => SIMD(:simd, 4, 2),
        Dish(:dish, 1, 4) => SIMD(:simd, 8, 4),
        Dish(:dish, 4, Ēwords_per_row) => Memory(:memory, 1, Ēwords_per_row),
        Polr(:polr, 1, P) => Memory(:memory, Ēwords_per_row, P),
        Freq(:freq, 1, F̄) => Memory(:memory, Ēwords_per_row * P, F̄),
        Time(:time, U, idiv(T, U)) => Memory(:memory, Ēwords_per_row * P * F̄, idiv(T, U)),
    ])
elseif K == 8
    Layout([
        # eqn. (149): b0 b1 <-> ReIm, d0
        IntValue(:intvalue, 1, 8) => SIMD(:simd, 1, 8),
        Cplx(:cplx, 1, C) => SIMD(:simd, 8, 2),
        Dish(:dish, 1, 2) => SIMD(:simd, 16, 2),
        Dish(:dish, 2, Ēwords_per_row) => Memory(:memory, 1, Ēwords_per_row),
        Polr(:polr, 1, P) => Memory(:memory, Ēwords_per_row, P),
        Freq(:freq, 1, F̄) => Memory(:memory, Ēwords_per_row * P, F̄),
        Time(:time, U, idiv(T, U)) => Memory(:memory, Ēwords_per_row * P * F̄, idiv(T, U)),
    ])
else
    @assert false
end

const layout_info_memory = Layout([
    IntValue(:intvalue, 1, 32) => SIMD(:simd, 1, 32),
    Index{Physics,ThreadTag}(:thread, 1, num_threads) => Memory(:memory, 1, num_threads),
    Index{Physics,WarpTag}(:warp, 1, num_warps) => Memory(:memory, num_threads, num_warps),
    Index{Physics,BlockTag}(:block, 1, num_blocks) => Memory(:memory, num_threads * num_warps, num_blocks),
])

# Shared memory layouts

# eqn. (101)
const Σ = U ≤ 64 ? 32 * U + 33 : 65 * idiv(U, 2) + 1
@assert Σ ≥ 65 * idiv(U, 2) && Σ % 32 == 1

# eqn. (99)
@assert Packed
const layout_F_shared = Layout([
    IntValue(:intvalue, 1, 4) => SIMD(:simd, 1, 4),
    Cplx(:cplx, 1, C) => SIMD(:simd, 4, 2),
    Dish(:dish, 1, 2) => SIMD(:simd, 8, 2),
    Time(:time, idiv(U, 2), 2) => SIMD(:simd, 16, 2),
    #Unpacked FloatValue(:floatvalue, 1, 16) => SIMD(:simd, 1, 16),
    #Unpacked Cplx(:cplx, 1, C) => Register(:cplx, 1, C),
    #Unpacked Dish(:dish, 1 << 0, 2) => Register(:dish, 1 << 0, 2),
    #Unpacked UFactor(:ufactor, 1, 2) => SIMD(:simd, 16, 2),
    # eqn. (94)
    [dish_polr[2 + bit + 1] => Shared(:shared, 1 << bit, 2) for bit in 0:4]...,
    Dish(:dish, 2, 2) => Shared(:shared, 32, 2),
    # eqn. (100)
    [Time(:time, 1 << (Ubits - 2 - bit), 2) => Shared(:shared, 65 * (1 << bit), 2) for bit in 0:(Ubits - 2)]...,
    # eqn. (100)
    Time(:time, U, idiv(Touter, U)) => Shared(:shared, Σ, idiv(Touter, U)),
    Time(:time, Touter, idiv(T, Touter)) => Loop(:t_outer, Touter, idiv(T, Touter)),
    # sect. 5.2
    [dish_polr[7 + bit + 1] => Block(:block, 1 << bit, 2) for bit in 0:(ilog2(idiv(D * P, 128)) - 1)]...,
    Freq(:freq, U, F) => Block(:block, idiv(D * P, 128), F),
])
const layout_F_shared_size = Σ * idiv(Touter, U)

# eqn. (99): the F̄-array has a leading length-(K/4) ReIm axis. For K=4 the
# ReIm index lives inside the 32-bit word (eqn. (97)); for K=8 the word is
# already full (eqn. (98)), so ReIm becomes a shared-memory axis instead.
const layout_F̄_shared = if K == 4
    Layout([
        # eqn. (97): b0 b1 b2 <-> ReIm, d'6, u0
        IntValue(:intvalue, 1, 4) => SIMD(:simd, 1, 4),
        Cplx(:cplx, 1, C) => SIMD(:simd, 4, 2),
        Dish(:dish, 1, 2) => SIMD(:simd, 8, 2),
        Freq(:freq, 1, 2) => SIMD(:simd, 16, 2),
        # eqn. (94)
        [dish_polr[2 + bit + 1] => Shared(:shared, 1 << bit, 2) for bit in 0:4]...,
        Dish(:dish, 2, 2) => Shared(:shared, 32, 2),
        # eqn. (102)
        Freq(:freq, 2, idiv(U, 2)) => Shared(:shared, 65, idiv(U, 2)),
        # eqn. (102)
        Time(:time, U, idiv(Touter, U)) => Shared(:shared, Σ, idiv(Touter, U)),
        Time(:time, Touter, idiv(T, Touter)) => Loop(:t_outer, Touter, idiv(T, Touter)),
        # sect. 5.2
        [dish_polr[7 + bit + 1] => Block(:block, 1 << bit, 2) for bit in 0:(ilog2(idiv(D * P, 128)) - 1)]...,
        Freq(:freq, U, F) => Block(:block, idiv(D * P, 128), F),
    ])
elseif K == 8
    Layout([
        # eqn. (98): b0 b1 <-> d'6, u0
        IntValue(:intvalue, 1, 8) => SIMD(:simd, 1, 8),
        Dish(:dish, 1, 2) => SIMD(:simd, 8, 2),
        Freq(:freq, 1, 2) => SIMD(:simd, 16, 2),
        # eqn. (94)
        [dish_polr[2 + bit + 1] => Shared(:shared, 1 << bit, 2) for bit in 0:4]...,
        Dish(:dish, 2, 2) => Shared(:shared, 32, 2),
        # eqn. (102)
        Freq(:freq, 2, idiv(U, 2)) => Shared(:shared, 65, idiv(U, 2)),
        # eqn. (102)
        Time(:time, U, idiv(Touter, U)) => Shared(:shared, Σ, idiv(Touter, U)),
        Time(:time, Touter, idiv(T, Touter)) => Loop(:t_outer, Touter, idiv(T, Touter)),
        # eqn. (102): the leading ReIm axis, at offset (Touter/U) * Σ
        Cplx(:cplx, 1, C) => Shared(:shared, Σ * idiv(Touter, U), 2),
        # sect. 5.2
        [dish_polr[7 + bit + 1] => Block(:block, 1 << bit, 2) for bit in 0:(ilog2(idiv(D * P, 128)) - 1)]...,
        Freq(:freq, U, F) => Block(:block, idiv(D * P, 128), F),
    ])
else
    @assert false
end
# eqn. (103)
const layout_F̄_shared_size = Σ * idiv(Touter, U) * idiv(K, 4)

# Register layouts

function thread2time(thread::Int32)
    time = 0i32
    for bit in 0:min(Ubits - 2, 4)
        threadbit = (1, 0, 2, 4, 3)[bit + 1]
        val = (thread >> threadbit) & 1i32
        timebit = Ubits - 2 - bit
        time |= val << timebit
    end
    return time
end

# const layout_W_registers = if U ≤ 64
#     # eqn. (126)
#     Layout([
#         FloatValue(:floatvalue, 1, 16) => SIMD(:simd, 1, 16),
#         Time(:time, idiv(U, 2), 2) => SIMD(:simd, 16, 2),
#         [Time(:time, 1 << (Ubits - 2 - bit), 2) => Thread(:thread, 1 << [1, 0, 2, 4, 3][bit + 1], 2) for bit in 0:(Ubits - 2)]...,
#         MTap(:mtap, 1, M) => Register(:mtap, 1, M),
#     ])
# else
#     # eqn. (129)
#     Layout([
#         FloatValue(:floatvalue, 1, 16) => SIMD(:simd, 1, 16),
#         Time(:time, idiv(U, 2), 2) => SIMD(:simd, 16, 2),
#         [Time(:time, 1 << (Ubits - 2 - bit), 2) => Thread(:thread, 1 << [1, 0, 2, 4, 3][bit + 1], 2) for bit in 0:4]...,
#         Time(:time, 1, 1 << (Ubits - 6)) => Register(:time, 1, 1 << (Ubits - 6)),
#         MTap(:mtap, 1, M) => Register(:mtap, 1, M),
#     ])
# end

# eqns. (127), (130)
const layout_X_registers = Layout([
    FloatValue(:floatvalue, 1, 16) => SIMD(:simd, 1, 16),
    [Time(:time, 1 << (Ubits - 1 - bit), 2) => simd_threads[bit + 1] for bit in 0:min(5, Ubits - 1)]...,
    [Time(:time, 1 << (Ubits - 1 - bit), 2) => Register(:time, 1 << (Ubits - 1 - bit), 2) for bit in 6:(Ubits - 1)]...,
    Cplx(:cplx, 1, C) => Register(:cplx, 1, C),
])

# eqns. (128), (131)
const layout_G_registers = Layout([
    FloatValue(:floatvalue, 1, 16) => SIMD(:simd, 1, 16),
    [Freq(:freq, 1 << bit, 2) => simd_threads[bit + 1] for bit in 0:min(5, Ubits - 1)]...,
    [Freq(:freq, 1 << bit, 2) => Register(:freq, 1 << bit, 2) for bit in 6:(Ubits - 1)]...,
    Freq(:freq, U, F) => Block(:block, idiv(D * P, 128), F),
])

# eqn. (133)
@assert U ≥ 2
const layout_E_registers = let
    # One input tile: 128 dishes, 4 times
    # Assign input tiles to warps and registers
    @assert Touter % (4 * W) == 0
    (Tlo_n, Thi_n) = U == 2 ? (1, idiv(Touter, 4)) : (idiv(U, 4), idiv(Touter, U))
    @assert Tlo_n * Thi_n == idiv(Touter, 4)
    Tlo_w = min(Tlo_n, W)
    Tlo_r = idiv(Tlo_n, Tlo_w)
    @assert Tlo_w * Tlo_r == Tlo_n
    Thi_w = idiv(W, Tlo_w)
    @assert Thi_n % Thi_w == 0
    Thi_r = idiv(Thi_n, Thi_w)
    @assert Thi_w * Thi_r == Thi_n
    @assert Tlo_w * Thi_w == W
    Layout([
        IntValue(:intvalue, 1, 4) => SIMD(:simd, 1, 4),
        Cplx(:cplx, 1, C) => SIMD(:simd, 4, 2),
        Dish(:dish, 1, 4) => SIMD(:simd, 8, 4),
        Dish(:dish, 4, 4) => Register(:dish, 4, 4),
        [dish_polr[4 + bit + 1] => Thread(:thread, 1 << bit, 2) for bit in 0:2]...,
        # Step 10 assigns output tiles to warps in natural `u` order. Assign the
        # corresponding input tiles (bit-reversed `τ′`, eqn. (100)), so that each
        # warp only overwrites shared memory it has read itself (sect. 5.5).
        [Time(:time, 1 << (Ubits - 3 - bit), 2) => Warp(:warp, 1 << bit, 2) for bit in 0:(trailing_zeros(Tlo_w) - 1)]...,
        Time(:time, 1, Tlo_r) => Register(:time, 1, Tlo_r),
        Time(:time, idiv(U, 2), 2) => Thread(:thread, 8, 2),
        Time(:time, (U == 2 ? U : idiv(U, 4)), 2) => Thread(:thread, 16, 2),
        Time(:time, (U == 2 ? 4 : U), Thi_w) => Warp(:warp, Tlo_w, Thi_w),
        Time(:time, (U == 2 ? 4 : U) * Thi_w, Thi_r) => Register(:time, (U == 2 ? 4 : U) * Thi_w, Thi_r),
        Time(:time, Touter, idiv(T, Touter)) => Loop(:t_outer, Touter, idiv(T, Touter)),
        # sect. 5.2
        [dish_polr[7 + bit + 1] => Block(:block, 1 << bit, 2) for bit in 0:(ilog2(idiv(D * P, 128)) - 1)]...,
        Freq(:freq, U, F) => Block(:block, idiv(D * P, 128), F),
    ])
end

# eqns. (144), (148)
@assert U ≥ 2
# One output tile: 128 dishes, 4 frequencies
# Assign output tiles to warps and registers
const layout_Ē_registers = let
    (Flo_n, Thi_n) = U == 2 ? (1, idiv(Touter, 4)) : (idiv(U, 4), idiv(Touter, U))
    @assert Flo_n * Thi_n == idiv(Touter, 4)
    Flo_w = min(Flo_n, W)
    Flo_r = idiv(Flo_n, Flo_w)
    @assert Flo_w * Flo_r == Flo_n
    Thi_w = idiv(W, Flo_w)
    @assert Thi_n % Thi_w == 0
    Thi_r = idiv(Thi_n, Thi_w)
    @assert Thi_w * Thi_r == Thi_n
    @assert Flo_w * Thi_w == W
    Layout([
        # eqns. (144), (148). For K=8 the ReIm index does not fit into the
        # 32-bit word and becomes a register instead.
        IntValue(:intvalue, 1, K) => SIMD(:simd, 1, K),
        (K == 4 ? Cplx(:cplx, 1, C) => SIMD(:simd, 4, 2) : Cplx(:cplx, 1, C) => Register(:cplx, 1, C)),
        Dish(:dish, 1, 2) => SIMD(:simd, 8, 2),
        # eqns. (142), (146): r <-> d'0 d'5 = d2 d1
        Dish(:dish, 2, 4) => Register(:dish, 2, 4),
        # eqn. (142): t0..t4 <-> d'2 d'3 d'4 d'1 X = d4 d5 d6 d3 X
        # eqn. (146): t0..t4 <-> d'1 d'2 d'3 d'4 X = d3 d4 d5 d6 X
        Dish(:dish, 8, 2) => Thread(:thread, K == 4 ? 8 : 1, 2),
        [dish_polr[4 + bit + 1] => Thread(:thread, 1 << (K == 4 ? bit : bit + 1), 2) for bit in 0:2]...,
        Freq(:freq, 1, 2) => SIMD(:simd, 16, 2),
        # eqns. (143), (147): X
        (U == 2 ? Time(:time, U, 2) : Freq(:freq, 2, 2)) => Thread(:thread, 16, 2),
        Freq(:freq, 4, Flo_w) => Warp(:warp, 1, Flo_w),
        Freq(:freq, 4 * Flo_w, Flo_r) => Register(:freq, 4 * Flo_w, Flo_r),
        Time(:time, (U == 2 ? 4 : U), Thi_w) => Warp(:warp, Flo_w, Thi_w),
        Time(:time, (U == 2 ? 4 : U) * Thi_w, Thi_r) => Register(:time, (U == 2 ? 4 : U) * Thi_w, Thi_r),
        Time(:time, Touter, idiv(T, Touter)) => Loop(:t_outer, Touter, idiv(T, Touter)),
        # sect. 5.2
        [dish_polr[7 + bit + 1] => Block(:block, 1 << bit, 2) for bit in 0:(ilog2(idiv(D * P, 128)) - 1)]...,
        Freq(:freq, U, F) => Block(:block, idiv(D * P, 128), F),
    ])
end

# eqns. (104), (106)
const (Ut, Ur) = U ≤ 32 ? (idiv(U, 2), 1) : (32, idiv(U, 64))
const (Dt, Dr) = U ≤ 32 ? (idiv(64, U), idiv(U, W)) : (1, idiv(64, W))
@assert Ut * Ur == idiv(U, 2)
@assert W * Dt * Dr == 64
const Urbits = trailing_zeros(Ur)
const Utbits = trailing_zeros(Ut)
const Drbits = trailing_zeros(Dr)
const Dtbits = trailing_zeros(Dt)

@assert Packed
const layout_F_registers = Layout([
    # eqn. (110)
    IntValue(:intvalue, 1, 4) => SIMD(:simd, 1, 4),
    Cplx(:cplx, 1, C) => SIMD(:simd, 4, 2),
    Dish(:dish, 1, 2) => SIMD(:simd, 8, 2),
    Dish(:dish, 2, W) => Warp(:warp, 1, W),
    # [make_register_pair(dish_polr[Wbits + bit + 2]) for bit in 0:(Drbits - 1)]...,
    [make_unrolled_loop_pair(dish_polr[Wbits + bit + 2]) for bit in 0:(Drbits - 1)]...,
    [dish_polr[Wbits + Drbits + bit + 2] => simd_threads[Ubits + bit + 1] for bit in 0:(Dtbits - 1)]...,
    # eqn. (111)
    #Unpacked FloatValue(:floatvalue, 1, 16) => SIMD(:simd, 1, 16),
    #Unpacked Cplx(:cplx, 1, C) => Register(:cplx, 1, C),
    #Unpacked Dish(:dish, 1 << 0, 2) => Register(:dish, 1, 2),
    #Unpacked Time(:time, 1 << 3, 2) => SIMD(:simd, 16, 2),
    # eqn. (105), (107)
    [Time(:time, 1 << (Ubits - 1 - bit), 2) => simd_threads[bit + 1] for bit in 0:min(5, Ubits - 1)]...,
    [Time(:time, 1 << (Ubits - 1 - bit), 2) => Register(:time, 1 << (Ubits - 1 - bit), 2) for bit in 6:(Ubits - 1)]...,
    Time(:time, U, idiv(Touter, U)) => Loop(:t_inner, U, idiv(Touter, U)),
    Time(:time, Touter, idiv(T, Touter)) => Loop(:t_outer, Touter, idiv(T, Touter)),
    # sect. 5.2
    [dish_polr[7 + bit + 1] => Block(:block, 1 << bit, 2) for bit in 0:(ilog2(idiv(D * P, 128)) - 1)]...,
    Freq(:freq, U, F) => Block(:block, idiv(D * P, 128), F),
])

@assert Packed
# eqns. (105), (107): for K=8 the F̄-array gains a length-2 ReIm axis, which
# is mapped to a register index bit. Everything else is identical to K=4.
const layout_F̄_registers = Layout([
    # eqns. (97), (98)
    IntValue(:intvalue, 1, K) => SIMD(:simd, 1, K),
    (K == 4 ? Cplx(:cplx, 1, C) => SIMD(:simd, 4, 2) : Cplx(:cplx, 1, C) => Register(:cplx, 1, C)),
    Dish(:dish, 1, 2) => SIMD(:simd, 8, 2),
    Dish(:dish, 2, W) => Warp(:warp, 1, W),
    # [make_register_pair(dish_polr[Wbits + bit + 2]) for bit in 0:(Drbits - 1)]...,
    [make_unrolled_loop_pair(dish_polr[Wbits + bit + 2]) for bit in 0:(Drbits - 1)]...,
    [dish_polr[Wbits + Drbits + bit + 2] => simd_threads[Ubits + bit + 1] for bit in 0:(Dtbits - 1)]...,
    # eqn. (111)
    #Unpacked FloatValue(:floatvalue, 1, 16) => SIMD(:simd, 1, 16),
    #Unpacked Cplx(:cplx, 1, C) => Register(:cplx, 1, C),
    #Unpacked Dish(:dish, 1 << 0, 2) => Register(:dish, 1, 2),
    #Unpacked Freq(:freq, 1 << 0, 2) => SIMD(:simd, 16, 2),
    # eqn. (105)
    [Freq(:freq, 1 << bit, 2) => simd_threads[bit + 1] for bit in 0:min(5, Ubits - 1)]...,
    [Freq(:freq, 1 << bit, 2) => Register(:freq, 1 << bit, 2) for bit in 6:(Ubits - 1)]...,
    Time(:time, U, idiv(Touter, U)) => Loop(:t_inner, U, idiv(Touter, U)),
    Time(:time, Touter, idiv(T, Touter)) => Loop(:t_outer, Touter, idiv(T, Touter)),
    # sect. 5.2
    [dish_polr[7 + bit + 1] => Block(:block, 1 << bit, 2) for bit in 0:(ilog2(idiv(D * P, 128)) - 1)]...,
    Freq(:freq, U, F) => Block(:block, idiv(D * P, 128), F),
])

const layout_F_ringbuf_registers = Layout([
    # eqn. (110)
    IntValue(:intvalue, 1, 4) => SIMD(:simd, 1, 4),
    Cplx(:cplx, 1, C) => SIMD(:simd, 4, 2),
    Dish(:dish, 1, 2) => SIMD(:simd, 8, 2),
    Dish(:dish, 2, W) => Warp(:warp, 1, W),
    [make_register_pair(dish_polr[Wbits + bit + 2]) for bit in 0:(Drbits - 1)]...,
    [dish_polr[Wbits + Drbits + bit + 2] => simd_threads[Ubits + bit + 1] for bit in 0:(Dtbits - 1)]...,
    # eqn. (111)
    #Unpacked FloatValue(:floatvalue, 1, 16) => SIMD(:simd, 1, 16),
    #Unpacked Cplx(:cplx, 1, C) => Register(:cplx, 1, C),
    #Unpacked Dish(:dish, 1 << 0, 2) => Register(:dish, 1, 2),
    #Unpacked Time(:time, 1 << 3, 2) => SIMD(:simd, 16, 2),
    MTap(:mtap, 1, M - 1) => Register(:mtap, 1, M - 1),
    # eqn. (105)
    Time(:time, idiv(U, 2), 2) => SIMD(:simd, 16, 2),
    [Time(:time, 1 << (Ubits - 2 - bit), 2) => simd_threads[1 + bit + 1] for bit in 0:min(4, Ubits - 2)]...,
    [Time(:time, 1 << (Ubits - 2 - bit), 2) => Register(:time, 1 << (Ubits - 2 - bit), 2) for bit in 5:(Ubits - 2)]...,
    # sect. 5.2
    [dish_polr[7 + bit + 1] => Block(:block, 1 << bit, 2) for bit in 0:(ilog2(idiv(D * P, 128)) - 1)]...,
    Freq(:freq, U, F) => Block(:block, idiv(D * P, 128), F),
])

const layout_info_registers = Layout([
    IntValue(:intvalue, 1, 32) => SIMD(:simd, 1, 32),
    Index{Physics,ThreadTag}(:thread, 1, num_threads) => Thread(:thread, 1, num_threads),
    Index{Physics,WarpTag}(:warp, 1, num_warps) => Warp(:warp, 1, num_warps),
    Index{Physics,BlockTag}(:block, 1, num_blocks) => Block(:block, 1, num_blocks),
])

# Kernel setup

const shmem_F_size = cld(layout_F_shared_size, 32) * 32
const shmem_F̄_size = cld(layout_F̄_shared_size, 32) * 32

# const shmem_F_offset = 0
# const shmem_F̄_offset = shmem_F_offset + shmem_F_size
# const shmem_size = shmem_F̄_offset + shmem_F̄_size

const shmem_F_offset = 0
const shmem_F̄_offset = shmem_F_offset
const shmem_size = max(shmem_F_size, shmem_F̄_size)

const shmem_bytes = 4 * shmem_size

const kernel_setup = KernelSetup(num_threads, num_warps, num_blocks, num_blocks_per_sm, shmem_bytes)

# Julia type of one 32-bit word of the F̄/Ē arrays. The E/F input arrays
# are always 4-bit; the output depends on `K`.
const Ētype = K == 4 ? Int4x8 : Int8x4

# Generate Code

# sect. 5.5
function upchan!(emitter)
    # Set info output
    apply!(emitter, :info => layout_info_registers, 1i32)
    store!(emitter, :info_memory => layout_info_memory, :info)

    # Check parameters `Tmin`, `Tmax`, `T̄min`, `T̄max`
    if!(
        emitter,
        :(
            !(
                0i32 ≤ Tmin < $(Int32(T)) &&
                Tmin ≤ Tmax < $(Int32(2 * T)) &&
                (Tmax - Tmin) % $(Int32(Touter)) == 0i32 &&
                0i32 ≤ T̄min < $(Int32(idiv(T, U))) &&
                T̄min ≤ T̄max < $(Int32(2 * idiv(T, U))) &&
                (T̄max - T̄min + $(Int32(M - 1))) % $(Int32(idiv(Touter, U))) == 0i32
            )
        ),
    ) do emitter
        apply!(emitter, :info => layout_info_registers, 2i32)
        store!(emitter, :info_memory => layout_info_memory, :info)
        trap!(emitter)
        return nothing
    end

    # Check parameters `Fmin`, `Fmax`
    if!(emitter, :(!(0i32 ≤ Fmin ≤ Fmax ≤ F))) do emitter
        apply!(emitter, :info => layout_info_registers, 3i32)
        store!(emitter, :info_memory => layout_info_memory, :info)
        trap!(emitter)
        return nothing
    end

    # Initialize ring buffer
    apply!(emitter, :F_ringbuf => layout_F_ringbuf_registers, :(zero(Int4x8)))

    # Load gains
    load!(emitter, :Gain => layout_G_registers, :G_memory => layout_G_memory)

    # Calculate weights
    # sinc-Hanning weight function, eqn. (11), with `N=U`
    layout_Wm_registers = Layout([
        FloatValue(:floatvalue, 1, 16) => SIMD(:simd, 1, 16),
        [Time(:time, 1 << (Ubits - 1 - bit), 2) => simd_threads[bit + 1] for bit in 0:min(5, Ubits - 1)]...,
    ])
    for m in 0:(M - 1), t in 0:((U - 1) ÷ 64)
        push!(
            emitter.statements,
            quote
                (Wpfb0, Wpfb1) = let
                    thread = IndexSpaces.assume_inrange(IndexSpaces.cuda_threadidx(), 0, $num_threads)
                    time0 = $(Int32(t)) + thread2time(thread)
                    time1 = time0 + $(Int32(idiv(U, 2)))
                    s0 = time0 + $(Int32(m * U))
                    s1 = time1 + $(Int32(m * U))
                    # We scale by 1/U to undo the "natural"
                    # upchannelization scaling by U. With this 1/U
                    # scaling amplitudes remain approximately
                    # constant.
                    W0 = Wkernel(s0, $(Int32(M)), $(Int32(U))) / $(Float32(U))
                    W1 = Wkernel(s1, $(Int32(M)), $(Int32(U))) / $(Float32(U))
                    (W0, W1)
                end
            end,
        )
        apply!(emitter, Symbol(:Wpfb_m, m, :_t, t) => layout_Wm_registers, :(Float16x2(Wpfb0, Wpfb1)))
    end
    for m in 0:(M - 1)
        if (U - 1) ÷ 64 + 1 > 1
            merge!(
                emitter,
                Symbol(:Wpfb_m, m),
                [Symbol(:Wpfb_m, m, :_t, t) for t in 0:((U - 1) ÷ 64)],
                Time(:time, 1, (U - 1) ÷ 64 + 1) => Register(:time, 1, (U - 1) ÷ 64 + 1),
            )
        else
            # Special case where only a single time needs to be "merged"
            apply!(emitter, Symbol(:Wpfb_m, m), [Symbol(:Wpfb_m, m, :_t0)], (W,) -> :($W))
        end
    end
    merge!(emitter, :Wpfb, [Symbol(:Wpfb_m, m) for m in 0:(M - 1)], MTap(:mtap, 1, M) => Register(:mtap, 1, M))

    # Calculate extra phases
    # eqn. (88), (125), (139)
    push!(
        emitter.statements,
        quote
            (X0, X1) = let
                thread = IndexSpaces.assume_inrange(IndexSpaces.cuda_threadidx(), 0, $num_threads)
                time0 = thread2time(thread)
                time1 = time0 + $(Int32(idiv(U, 2)))
                X0 = cispi((time0 * $(Int32(U - 1)) % $(Int32(2 * U))) / $(Float32(U)))
                X1 = cispi((time1 * $(Int32(U - 1)) % $(Int32(2 * U))) / $(Float32(U)))
                (X0, X1)
            end
        end,
    )
    layout_Xreim_registers = delete!(copy(layout_X_registers), Cplx(:cplx, 1, C))
    apply!(emitter, :Xre => layout_Xreim_registers, :(Float16x2(real(X0), real(X1))))
    apply!(emitter, :Xim => layout_Xreim_registers, :(Float16x2(imag(X0), imag(X1))))
    merge!(emitter, :X, [:Xre, :Xim], Cplx(:cplx, 1, C) => Register(:cplx, 1, C))

    # Calculate FFT coefficients
    @assert 2 ≤ U ≤ 128
    layout_Γ¹reim_registers = Layout([
        FloatValue(:floatvalue, 1, 16) => SIMD(:simd, 1, 16),
        [Time(:time, 1 << (Ubits - 1 - bit), 2) => simd_threads[bit + 1] for bit in 0:min(2, Ubits - 1)]...,
        [dish_polr_in[1 + bit + 1] => simd_threads[bit + 1] for bit in max(0, Ubits):2]...,
        [Freq(:freq, 1 << bit, 2) => simd_threads[3 + bit + 1] for bit in 0:min(2, Ubits - 1)]...,
        [dish_polr[1 + bit + 1] => simd_threads[3 + bit + 1] for bit in max(0, Ubits):2]...,
    ])
    # eqn. (60)
    push!(
        emitter.statements,
        let
            k = Ubits
            @assert U == 2^k
            m = min(k, 3)
            n = min(k - m, 3)
            @assert 0 ≤ m ≤ 3
            @assert 0 ≤ n ≤ 3
            @assert m + n == min(6, k)
            quote
                # (58):
                #     0 ≤ timelo < 2^n
                #     0 ≤ timehi < 2^m
                #     time = timehi * 2^n + timelo
                # (59):
                #     0 ≤ freqlo < 2^m
                #     0 ≤ freqhi < 2^n
                #     freq = freqhi * 2^m + freqlo
                # Note that m and n change roles for time and freq.
                (Γ¹0, Γ¹1) = let
                    thread = IndexSpaces.assume_inrange(IndexSpaces.cuda_threadidx(), 0, $num_threads)
                    thread0 = (thread ÷ 1i32) % 2i32
                    thread1 = (thread ÷ 2i32) % 2i32
                    thread2 = (thread ÷ 4i32) % 2i32
                    thread3 = (thread ÷ 8i32) % 2i32
                    thread4 = (thread ÷ 16i32) % 2i32
                    $(
                        if U == 2
                            quote
                                timehi0 = 1i32 * 0i32
                                timehi1 = 1i32 * 1i32
                                dish_in0 = 1i32 * thread1 + 2i32 * thread0
                                dish_in1 = 1i32 * thread1 + 2i32 * thread0
                            end
                        elseif U == 4
                            quote
                                timehi0 = 2i32 * 0i32 + 1i32 * thread1
                                timehi1 = 2i32 * 1i32 + 1i32 * thread1
                                dish_in0 = 1i32 * thread0
                                dish_in1 = 1i32 * thread0
                            end
                        elseif U ≥ 8
                            quote
                                timehi0 = 4i32 * 0i32 + 2i32 * thread1 + 1i32 * thread0
                                timehi1 = 4i32 * 1i32 + 2i32 * thread1 + 1i32 * thread0
                                dish_in0 = 0i32
                                dish_in1 = 0i32
                            end
                        else
                            @assert false
                        end
                    )
                    $(
                        if U == 2
                            quote
                                freqlo = 1i32 * thread2
                                dish = 1i32 * thread4 + 2i32 * thread3
                            end
                        elseif U == 4
                            quote
                                freqlo = 1i32 * thread2 + 2i32 * thread4
                                dish = 1i32 * thread3
                            end
                        elseif U ≥ 8
                            quote
                                freqlo = 1i32 * thread2 + 2i32 * thread4 + 4i32 * thread3
                                dish = 0i32
                            end
                        else
                            @assert false
                        end
                    )
                    # Check indexing at build time
                    $(begin
                          if U == 2
                              maxtimehi0 = 1i32 * 0i32
                              maxtimehi1 = 1i32 * 1i32
                              maxfreqlo = 1i32
                          elseif U == 4
                              maxtimehi0 = 2i32 * 0i32 + 1i32
                              maxtimehi1 = 2i32 * 1i32 + 1i32
                              maxfreqlo = 1i32 + 2i32
                          elseif U ≥ 8
                              maxtimehi0 = 4i32 * 0i32 + 2i32 + 1i32
                              maxtimehi1 = 4i32 * 1i32 + 2i32 + 1i32
                              maxfreqlo = 1i32 + 2i32 + 4i32
                          else
                              @assert false
                          end
                          @assert maxtimehi0 < 2^m
                          @assert maxtimehi1 < 2^m
                          @assert maxfreqlo < 2^m
                          quote
                          end
                      end
                    )
                    # Sparsity pattern, a Kronecker δ in the spectator indices
                    delta0 = dish == dish_in0
                    delta1 = dish == dish_in1
                    Γ¹0, Γ¹1 = (
                        delta0 * conj(cispi(2i32 * timehi0 * freqlo % $(Int32(2 * 2^m)) / $(Float32(2^m)))),
                        delta1 * conj(cispi(2i32 * timehi1 * freqlo % $(Int32(2 * 2^m)) / $(Float32(2^m)))),
                    )
                    (Γ¹0, Γ¹1)
                end
            end
        end,
    )
    apply!(emitter, :Γ¹rere => layout_Γ¹reim_registers, :(Float16x2(real(Γ¹0), real(Γ¹1))))
    apply!(emitter, :Γ¹reim => layout_Γ¹reim_registers, :(Float16x2(-imag(Γ¹0), -imag(Γ¹1))))
    apply!(emitter, :Γ¹imre => layout_Γ¹reim_registers, :(Float16x2(imag(Γ¹0), imag(Γ¹1))))
    apply!(emitter, :Γ¹imim => layout_Γ¹reim_registers, :(Float16x2(real(Γ¹0), real(Γ¹1))))
    merge!(emitter, :Γ¹re, [:Γ¹rere, :Γ¹reim], Cplx(:cplx_in, 1, C) => Register(:cplx_in, 1, C))
    merge!(emitter, :Γ¹im, [:Γ¹imre, :Γ¹imim], Cplx(:cplx_in, 1, C) => Register(:cplx_in, 1, C))
    merge!(emitter, :Γ¹, [:Γ¹re, :Γ¹im], Cplx(:cplx, 1, C) => Register(:cplx, 1, C))
    # Why do we need this? `mma_row_col_m16n8k16_f16!` should skip this tag if not present.
    if U < 8
        merge!(emitter, :Γ¹, [:Γ¹, :Γ¹], make_register_pair(dish_polr[1]))
    end
    if U ≥ 128
        merge!(emitter, :Γ¹, [:Γ¹, :Γ¹], Time(:time, 1, 2) => Register(:time, 1, 2))
    end

    if U > 8
        # For U in [2, 4, 8] this step is a multiplication by one, and we thus skip it
        @assert 4 ≤ U ≤ 128
        layout_Γ²reim_registers = Layout([
            FloatValue(:floatvalue, 1, 16) => SIMD(:simd, 1, 16),
            [Time(:time, 1 << (Ubits - 4 - bit), 2) => simd_threads[bit + 1] for bit in 0:min(2, Ubits - 4)]...,
            [Freq(:freq, 1 << bit, 2) => simd_threads[3 + bit + 1] for bit in 0:2]...,
        ])
        # eqn. (61)
        push!(
            emitter.statements,
            let
                k = Ubits
                @assert U == 2^k
                m = min(k, 3)
                n = min(k - m, 3)
                @assert 0 ≤ m ≤ 3
                @assert 0 ≤ n ≤ 3
                @assert m + n == min(6, k)
                quote
                    (Γ²0, Γ²1) = let
                        thread = IndexSpaces.assume_inrange(IndexSpaces.cuda_threadidx(), 0, $num_threads)
                        thread0 = (thread ÷ 1i32) % 2i32
                        thread1 = (thread ÷ 2i32) % 2i32
                        thread2 = (thread ÷ 4i32) % 2i32
                        thread3 = (thread ÷ 8i32) % 2i32
                        thread4 = (thread ÷ 16i32) % 2i32
                        $(
                            if U == 16
                                quote
                                    timelo0 = 1i32 * 0i32
                                    timelo1 = 1i32 * 1i32
                                end
                            elseif U == 32
                                quote
                                    timelo0 = 2i32 * 0i32 + 1i32 * thread1
                                    timelo1 = 2i32 * 1i32 + 1i32 * thread1
                                end
                            elseif U ≥ 64
                                # For U > 64, time0 is a spectator index, and what we call here "time0" is really "time1"
                                quote
                                    timelo0 = 4i32 * 0i32 + 2i32 * thread1 + 1i32 * thread0
                                    timelo1 = 4i32 * 1i32 + 2i32 * thread1 + 1i32 * thread0
                                end
                            else
                                @assert false
                            end
                        )
                        freqlo = 1i32 * thread2 + 2i32 * thread4 + 4i32 * thread3
                        # Check indexing at build time
                        $(begin
                              if U == 16
                                  maxtimelo0 = 1i32 * 0i32
                                  maxtimelo1 = 1i32 * 1i32
                              elseif U == 32
                                  maxtimelo0 = 2i32 * 0i32 + 1i32
                                  maxtimelo1 = 2i32 * 1i32 + 1i32
                              elseif U ≥ 64
                                  maxtimelo0 = 4i32 * 0i32 + 2i32 + 1i32
                                  maxtimelo1 = 4i32 * 1i32 + 2i32 + 1i32
                              else
                                  @assert false
                              end
                              maxfreqlo = 1i32 + 2i32 + 4i32
                              if !(maxtimelo1 < 2^n)
                                  @show U k m n maxtimelo0 maxtimelo1 maxfreqlo
                              end
                              @assert maxtimelo0 < 2^n
                              @assert maxtimelo1 < 2^n
                              @assert maxfreqlo < 2^m
                              quote
                              end
                          end
                          )
                        (Γ²0, Γ²1) = (
                            conj(cispi(2i32 * timelo0 * freqlo % $(Int32(2 * 2^(m + n))) / $(Float32(2^(m + n))))),
                            conj(cispi(2i32 * timelo1 * freqlo % $(Int32(2 * 2^(m + n))) / $(Float32(2^(m + n))))),
                        )
                        (Γ²0, Γ²1)
                    end
                end
            end,
        )
        apply!(emitter, :Γ²re => layout_Γ²reim_registers, :(Float16x2(real(Γ²0), real(Γ²1))))
        apply!(emitter, :Γ²im => layout_Γ²reim_registers, :(Float16x2(imag(Γ²0), imag(Γ²1))))
        merge!(emitter, :Γ², [:Γ²re, :Γ²im], Cplx(:cplx, 1, C) => Register(:cplx, 1, C))
        # Why do we need this? `mma_row_col_m16n8k16_f16!` should skip this tag if not present.
        if U ≥ 128
            merge!(emitter, :Γ², [:Γ², :Γ²], Time(:time, 1, 2) => Register(:time, 1, 2))
        end
    end # if U > 8

    # For U ≤ 8 this step is a multiplication by one, but we need to perform it anyway to permute the values in the registers
    @assert 2 ≤ U ≤ 128
    layout_Γ³reim_registers = Layout([
        FloatValue(:floatvalue, 1, 16) => SIMD(:simd, 1, 16),
        [Time(:time, 1 << (Ubits - 1 - (3 + bit)), 2) => simd_threads[bit + 1] for bit in 0:min(2, Ubits - 4)]...,
        [dish_polr_in[4 + bit + 1] => simd_threads[bit + 1] for bit in max(0, Ubits - 3):2]...,
        [Freq(:freq, 1 << (3 + bit), 2) => simd_threads[3 + bit + 1] for bit in 0:min(2, Ubits - 4)]...,
        [dish_polr[4 + bit + 1] => simd_threads[3 + bit + 1] for bit in max(0, Ubits - 3):2]...,
    ])
    # eqn. (62)
    push!(
        emitter.statements,
        let
            k = Ubits
            @assert U == 2^k
            m = min(k, 3)
            n = min(k - m, 3)
            @assert 0 ≤ m ≤ 3
            @assert 0 ≤ n ≤ 3
            @assert m + n == min(6, k)
            quote
                (Γ³0, Γ³1) = let
                    thread = IndexSpaces.assume_inrange(IndexSpaces.cuda_threadidx(), 0, $num_threads)
                    thread0 = (thread ÷ 1i32) % 2i32
                    thread1 = (thread ÷ 2i32) % 2i32
                    thread2 = (thread ÷ 4i32) % 2i32
                    thread3 = (thread ÷ 8i32) % 2i32
                    thread4 = (thread ÷ 16i32) % 2i32
                    $(
                        if U ≤ 8
                            quote
                                timelo0 = 0i32
                                timelo1 = 0i32
                                dish_in0 = 1i32 * 0i32 + 2i32 * thread1 + 4i32 * thread0
                                dish_in1 = 1i32 * 1i32 + 2i32 * thread1 + 4i32 * thread0
                            end
                        elseif U == 16
                            quote
                                timelo0 = 1i32 * 0i32
                                timelo1 = 1i32 * 1i32
                                dish_in0 = 1i32 * thread1 + 2i32 * thread0
                                dish_in1 = 1i32 * thread1 + 2i32 * thread0
                            end
                        elseif U == 32
                            quote
                                timelo0 = 2i32 * 0i32 + 1i32 * thread1
                                timelo1 = 2i32 * 1i32 + 1i32 * thread1
                                dish_in0 = 1i32 * thread0
                                dish_in1 = 1i32 * thread0
                            end
                        elseif U ≥ 64
                            # For U > 64, time0 is a spectator index, and what we call here "time0" is really "time1"
                            quote
                                timelo0 = 4i32 * 0i32 + 2i32 * thread1 + 1i32 * thread0
                                timelo1 = 4i32 * 1i32 + 2i32 * thread1 + 1i32 * thread0
                                dish_in0 = 0i32
                                dish_in1 = 0i32
                            end
                        else
                            @assert false
                        end
                    )
                    $(
                        if U ≤ 8
                            quote
                                freqhi = 0i32
                                dish = 1i32 * thread2 + 2i32 * thread4 + 4i32 * thread3
                            end
                        elseif U == 16
                            quote
                                freqhi = 1i32 * thread2
                                dish = 1i32 * thread4 + 2i32 * thread3
                            end
                        elseif U == 32
                            quote
                                freqhi = 1i32 * thread2 + 2i32 * thread4
                                dish = 1i32 * thread3
                            end
                        elseif U ≥ 64
                            quote
                                freqhi = 1i32 * thread2 + 2i32 * thread4 + 4i32 * thread3
                                dish = 0i32
                            end
                        else
                            @assert false
                        end
                    )
                    # Check indexing at build time
                    $(begin
                          if U ≤ 8
                              maxtimelo0 = 0i32
                              maxtimelo1 = 0i32
                          elseif U == 16
                              maxtimelo0 = 1i32 * 0i32
                              maxtimelo1 = 1i32 * 1i32
                          elseif U == 32
                              maxtimelo0 = 2i32 * 0i32 + 1i32
                              maxtimelo1 = 2i32 * 1i32 + 1i32
                          elseif U ≥ 64
                              maxtimelo0 = 4i32 * 0i32 + 2i32 + 1i32
                              maxtimelo1 = 4i32 * 1i32 + 2i32 + 1i32
                          else
                              @assert false
                          end
                          if U ≤ 8
                              maxfreqhi = 0i32
                          elseif U == 16
                              maxfreqhi = 1i32
                          elseif U == 32
                              maxfreqhi = 1i32 + 2i32
                          elseif U ≥ 64
                              maxfreqhi = 1i32 + 2i32 + 4i32
                          else
                              @assert false
                          end
                          @assert maxtimelo0 < 2^n
                          @assert maxtimelo1 < 2^n
                          @assert maxfreqhi < 2^n
                          quote
                          end
                      end
                      )
                    # Sparsity pattern, a Kronecker δ in the spectator indices
                    delta0 = dish == dish_in0
                    delta1 = dish == dish_in1
                    Γ³0, Γ³1 = (
                        delta0 * conj(cispi(2i32 * timelo0 * freqhi % $(Int32(2 * 2^n)) / $(Float32(2^n)))),
                        delta1 * conj(cispi(2i32 * timelo1 * freqhi % $(Int32(2 * 2^n)) / $(Float32(2^n)))),
                    )
                    (Γ³0, Γ³1)
                end
            end
        end,
    )
    apply!(emitter, :Γ³rere => layout_Γ³reim_registers, :(Float16x2(real(Γ³0), real(Γ³1))))
    apply!(emitter, :Γ³reim => layout_Γ³reim_registers, :(Float16x2(-imag(Γ³0), -imag(Γ³1))))
    apply!(emitter, :Γ³imre => layout_Γ³reim_registers, :(Float16x2(imag(Γ³0), imag(Γ³1))))
    apply!(emitter, :Γ³imim => layout_Γ³reim_registers, :(Float16x2(real(Γ³0), real(Γ³1))))
    merge!(emitter, :Γ³re, [:Γ³rere, :Γ³reim], Cplx(:cplx_in, 1, C) => Register(:cplx_in, 1, C))
    merge!(emitter, :Γ³im, [:Γ³imre, :Γ³imim], Cplx(:cplx_in, 1, C) => Register(:cplx_in, 1, C))
    merge!(emitter, :Γ³, [:Γ³re, :Γ³im], Cplx(:cplx, 1, C) => Register(:cplx, 1, C))
    # Why do we need this? `mma_row_col_m16n8k16_f16!` should skip this tag if not present.
    merge!(emitter, :Γ³, [:Γ³, :Γ³], Dish(:dish, 1, 2) => Register(:dish, 1, 2))
    if U ≥ 128
        merge!(emitter, :Γ³, [:Γ³, :Γ³], Time(:time, 1, 2) => Register(:time, 1, 2))
    end

    if U ≥ 128
        layout_Γ⁴reim_registers = Layout([
            FloatValue(:floatvalue, 1, 16) => SIMD(:simd, 1, 16),
            [Freq(:freq, 1 << bit, 2) => simd_threads[bit + 1] for bit in 0:5]...,
        ])
        # eqn. (61)
        # TODO: shouldn't this be eqn. (78)?
        push!(
            emitter.statements,
            let
                k = Ubits
                @assert U == 2^k
                m = 6
                n = k - m
                @assert 0 ≤ m
                @assert 0 ≤ n
                quote
                    (Γ⁴0, Γ⁴1) = let
                        thread = IndexSpaces.assume_inrange(IndexSpaces.cuda_threadidx(), 0, $num_threads)
                        thread0 = (thread ÷ 1i32) % 2i32
                        thread1 = (thread ÷ 2i32) % 2i32
                        thread2 = (thread ÷ 4i32) % 2i32
                        thread3 = (thread ÷ 8i32) % 2i32
                        thread4 = (thread ÷ 16i32) % 2i32
                        # We only calculate the coefficient for `timelo = 1` since the coefficient for `timelo = 0` is trivial
                        timelo = 1i32
                        freqlo0 =
                            1i32 * 0i32 + 2i32 * thread1 + 4i32 * thread0 + 8i32 * thread2 + 16i32 * thread4 + 32i32 * thread3
                        freqlo1 =
                            1i32 * 1i32 + 2i32 * thread1 + 4i32 * thread0 + 8i32 * thread2 + 16i32 * thread4 + 32i32 * thread3
                        # `X` leaves out time bit 0, which is a spectator index for U ≥ 128, so the
                        # odd samples miss the factor X(t)/X(t-1) = -exp(-iπ/U). Γ⁴ applies
                        # exp(-iπ/U); step 6.5 applies the sign by swapping sum and difference.
                        (Γ⁴0, Γ⁴1) = (
                            cispi((-(2i32 * freqlo0 + 1i32) * timelo / $(Float32(2^(m + n)))) % 2.0f0),
                            cispi((-(2i32 * freqlo1 + 1i32) * timelo / $(Float32(2^(m + n)))) % 2.0f0),
                        )
                        (Γ⁴0, Γ⁴1)
                    end
                end
            end,
        )
        apply!(emitter, :Γ⁴re => layout_Γ⁴reim_registers, :(Float16x2(real(Γ⁴0), real(Γ⁴1))))
        apply!(emitter, :Γ⁴im => layout_Γ⁴reim_registers, :(Float16x2(imag(Γ⁴0), imag(Γ⁴1))))
        merge!(emitter, :Γ⁴, [:Γ⁴re, :Γ⁴im], Cplx(:cplx, 1, C) => Register(:cplx, 1, C))
    end

    # Outermost loop over outer blocks
    loop!(emitter, Time(:time, Touter, idiv(T, Touter)) => Loop(:t_outer, Touter, idiv(T, Touter))) do emitter
        push!(
            emitter.statements,
            quote
                Tmin + t_outer ≥ Tmax && break
            end,
        )

        # Step1: Copy outer block from global memory to shared memory

        # Load E
        load!(
            emitter,
            :E => layout_E_registers,
            :E_memory => layout_E_memory;
            align=16,
            postprocess=addr -> :(
                let
                    offset = $(shrinkmul(idiv(D, 4) * P * F, :Tmin, T)) + $(shrinkmul(idiv(D, 4) * P, :Fmin, F))
                    length = $(shrink(idiv(D, 4) * P * F * T))
                    mod($addr + offset, length)
                end
            ),
        )
        # eqn. (136)
        # Swap Dish(8,2) and Time(8,2), i.e. Register(:dish,8,2) and Thread(8,2)
        permute!(emitter, :E1, :E, Dish(:dish, 8, 2), Time(:time, idiv(U, 2), 2))
        split!(emitter, [:E1lo, :E1hi], :E1, Register(:dish, 8, 2))
        merge!(emitter, :E1, [:E1lo, :E1hi], Time(:time, idiv(U, 2), 2) => Register(:time, idiv(U, 2), 2))
        # Swap Dish(2,2) and Time(8,2), i.e. Register(:time,8,2) and SIMD(16,2)
        permute!(emitter, :E2, :E1, Dish(:dish, 2, 2), Time(:time, idiv(U, 2), 2))
        split!(emitter, [:E2lo, :E2hi], :E2, Register(:time, idiv(U, 2), 2))
        merge!(emitter, :E2, [:E2lo, :E2hi], Dish(:dish, 2, 2) => Register(:dish, 2, 2))
        apply!(emitter, :F, [:E2], (E2,) -> :($E2))
        # Unpack
        #Unpack widen2!(
        #Unpack     emitter,
        #Unpack     :F,
        #Unpack     :E2,
        #Unpack     SIMD(:simd, 4, 2) => Register(:cplx, 1, C),
        #Unpack     SIMD(:simd, 8, 2) => Register(:dish, 1, 2);
        #Unpack     newtype=FloatValue,
        #Unpack     swapped_withoffset=true,
        #Unpack )
        # Store F
        # For K=8 the step-10 lanes (eqn. (146)) differ from the step-1 lanes (eqn. (137))
        K == 8 && sync_warp!(emitter)
        store!(emitter, :F_shared => layout_F_shared, :F)

        sync_threads!(emitter)

        # Loop over inner blocks
        loop!(emitter, Time(:time, U, idiv(Touter, U)) => Loop(:t_inner, U, idiv(Touter, U))) do emitter
            Doffset = 2 * W
            Dlength = Dr
            Poffset = 1
            Plength = 1
            if Doffset * Dlength > D
                Plength *= idiv(Doffset * Dlength, D)
                Dlength = idiv(D, Doffset)
            end
            @assert 1 <= Doffset <= Doffset * Dlength <= D
            @assert 1 <= Poffset <= Poffset * Plength <= P
            @assert Plength * Dlength == Dr
            unrolled_loop!(emitter, Polr(:polr, Poffset, Plength) => UnrolledLoop(:polr, Poffset, Plength)) do emitter
                select!(
                    emitter, :F_ringbuf_polr, :F_ringbuf, Register(:polr, Poffset, Plength) => UnrolledLoop(:polr, Poffset, Plength)
                )
                unrolled_loop!(emitter, Dish(:dish, Doffset, Dlength) => UnrolledLoop(:dish, Doffset, Dlength)) do emitter
                    select!(
                        emitter,
                        :F_ringbuf_polr_dish,
                        :F_ringbuf_polr,
                        Register(:dish, Doffset, Dlength) => UnrolledLoop(:dish, Doffset, Dlength),
                    )

                    # Step 2: Read F-array miniblock from shared memory

                    load!(emitter, :F_in => layout_F_registers, :F_shared => layout_F_shared)

                    # Loop over unpacked miniblocks:
                    # This is an implicit loop over Dish(:dish, 1, 2)

                    # Step 3: Compute E by unpacking F_in
                    widen2!(
                        emitter,
                        :E,
                        :F_in,
                        SIMD(:simd, 4, 2) => Register(:cplx, 1, C),
                        SIMD(:simd, 8, 2) => Register(:dish, 1, 2);
                        newtype=FloatValue,
                        swapped_withoffset=true,
                    )

                    # Step 4: Compute E2 from E
                    # # m = M-1
                    # split!(emitter, [Symbol(:W_m, m) for m in 0:(M - 1)], :Wpfb, Register(:mtap, 1, M))
                    # apply!(emitter, :E2, [:E, Symbol(:W_m, M - 1)], (E, W) -> :($(isodd(M - 1) ? :(-$W) : :(+$W)) * $E))
                    # # m ∈ 0:M-2
                    # # NOTE: For some reason, this `unrolled_loop!`
                    # # construct calls `widen2!` on all mtaps, not just the
                    # # ones selected in the current unrolled loop
                    # # iteration. This makes `unrolled_loop!` unusable, and
                    # # we have to roll our own.
                    # # unrolled_loop!(emitter, MTap(:mtap, 1, M - 1) => UnrolledLoop(:mtap, 1, M - 1)) do emitter
                    # #     widen2!(
                    # #         emitter,
                    # #         :E_ringbuf,
                    # #         :F_ringbuf,
                    # #         SIMD(:simd, 4, 2) => Register(:cplx, 1, C),
                    # #         SIMD(:simd, 8, 2) => Register(:dish, 1, 2);
                    # #         newtype=FloatValue,
                    # #         swapped_withoffset=true,
                    # #     )
                    # #     delete!(emitter.environment[:E_ringbuf], MTap(:mtap, 1, M - 1))
                    # #     apply!(emitter, :E2, [:E2, :E_ringbuf, :W1], (E2, E, W1) -> :(muladd($W1, $E, $E2)))
                    # #     return nothing
                    # # end
                    # split!(emitter, [Symbol(:F_ringbuf_m, m) for m in 0:(M - 2)], :F_ringbuf, Register(:mtap, 1, M - 1))
                    # for m in 0:(M - 2)
                    #     widen2!(
                    #         emitter,
                    #         Symbol(:E_ringbuf_m, m),
                    #         Symbol(:F_ringbuf_m, m),
                    #         SIMD(:simd, 4, 2) => Register(:cplx, 1, C),
                    #         SIMD(:simd, 8, 2) => Register(:dish, 1, 2);
                    #         newtype=FloatValue,
                    #         newtype=FloatValue,
                    #     )
                    #     apply!(
                    #         emitter,
                    #         :E2,
                    #         [:E2, Symbol(:E_ringbuf_m, m), Symbol(:W_m, m)],
                    #         (E2, E, W) -> :(muladd($(isodd(m) ? :(-$W) : :(+$W)), $E, $E2)),
                    #     )
                    # end
                    apply!(emitter, :E2, [:E], (E,) -> :(zero($E)))
                    unrolled_loop!(emitter, MTap(:mtap, 1, M) => UnrolledLoop(:mtap, 1, M)) do emitter
                        select!(emitter, :W_mtap, :Wpfb, Register(:mtap, 1, M) => UnrolledLoop(:mtap, 1, M))
                        if!(emitter, :(mtap < $(Int32(M - 1)))) do emitter
                            select!(
                                emitter,
                                :F_ringbuf_polr_dish_mtap,
                                :F_ringbuf_polr_dish,
                                Register(:mtap, 1, M - 1) => UnrolledLoop(:mtap, 1, M - 1),
                            )
                            widen2!(
                                emitter,
                                :E_ringbuf_polr_dish_mtap,
                                :F_ringbuf_polr_dish_mtap,
                                SIMD(:simd, 4, 2) => Register(:cplx, 1, C),
                                SIMD(:simd, 8, 2) => Register(:dish, 1, 2);
                                newtype=FloatValue,
                                swapped_withoffset=true,
                            )
                            apply!(
                                emitter,
                                :E2,
                                [:E2, :E_ringbuf_polr_dish_mtap, :W_mtap],
                                (E2, E, W) -> :(muladd(ifelse(isodd(mtap), -$W, +$W), $E, $E2));
                                ignore=[
                                    #??? Dish(:dish, idiv(D, Dr), Dr),
                                    MTap(:mtap, 1, M),
                                ],
                            )
                            nothing
                        end
                        if!(emitter, :(mtap == $(Int32(M - 1)))) do emitter
                            apply!(
                                emitter,
                                :E2,
                                [:E2, :E, :W_mtap],
                                (E2, E, W) -> :(muladd(ifelse(isodd(mtap), -$W, +$W), $E, $E2));
                                ignore=[MTap(:mtap, 1, M)],
                            )
                            nothing
                        end
                        return nothing
                    end

                    # Step 5: Compute E3 by applying phases to E2
                    # TODO: Combine `W` and `X` into a single factor (only for small `M`?)
                    split!(emitter, [:E2re, :E2im], :E2, Cplx(:cplx, 1, C))
                    split!(emitter, [:Xre, :Xim], :X, Cplx(:cplx, 1, C))
                    apply!(
                        emitter, :E3re, [:E2re, :E2im, :Xre, :Xim], (E2re, E2im, Xre, Xim) -> :(muladd($Xre, $E2re, -$Xim * $E2im))
                    )
                    apply!(
                        emitter, :E3im, [:E2re, :E2im, :Xre, :Xim], (E2re, E2im, Xre, Xim) -> :(muladd($Xre, $E2im, $Xim * $E2re))
                    )
                    merge!(emitter, :E3, [:E3re, :E3im], Cplx(:cplx, 1, C) => Register(:cplx, 1, C))

                    # Step 6: Compute E4 by FFTing E3
                    apply!(emitter, :XX, [:E3], (E3,) -> :($E3))

                    # Step 6.1: Length 8 FFT: W = exp(...) X
                    begin
                        # D_ik = A_ij * B_jk + C_ik
                        # output indices
                        freq_dish_polr = [
                            [Freq(:freq, 1 << bit, 2) for bit in 0:min(2, Ubits - 1)]...,
                            [dish_polr[1 + bit + 1] for bit in Ubits:2]...,
                        ]
                        mma_is = [freq_dish_polr[1], freq_dish_polr[3], freq_dish_polr[2], Cplx(:cplx, 1, C)]
                        # input indices
                        time_dish_polr_in = [
                            [Time(:time, 1 << (Ubits - 1 - bit), 2) for bit in 0:min(2, Ubits - 1)]...,
                            [dish_polr_in[1 + bit + 1] for bit in Ubits:2]...,
                        ]
                        mma_js = [time_dish_polr_in[1], time_dish_polr_in[3], time_dish_polr_in[2], Cplx(:cplx_in, 1, 2)]
                        # spectator indices
                        time_dish_polr = [
                            [Time(:time, 1 << (Ubits - 4 - bit), 2) for bit in 0:min(2, Ubits - 4)]...,
                            [dish_polr[4 + bit + 1] for bit in max(0, Ubits - 3):2]...,
                        ]
                        mma_ks = [time_dish_polr[1], time_dish_polr[3], time_dish_polr[2]]
                        layout_WW_registers = Layout([
                            FloatValue(:floatvalue, 1, 16) => SIMD(:simd, 1, 16),
                            [time_dish_polr[bit + 1] => simd_threads[bit + 1] for bit in 0:2]...,
                            [freq_dish_polr[bit + 1] => simd_threads[3 + bit + 1] for bit in 0:2]...,
                            Cplx(:cplx, 1, C) => Register(:cplx, 1, C),
                            Time(:time, U, idiv(Touter, U)) => Loop(:t_inner, U, idiv(Touter, U)),
                            Time(:time, Touter, idiv(T, Touter)) => Loop(:t_outer, Touter, idiv(T, Touter)),
                            Dish(:dish, 1, 2) => Register(:dish, 1, 2),
                            Dish(:dish, 2, W) => Warp(:warp, 1, W),
                            # [make_register_pair(dish_polr[bit + 1]) for bit in 5:min(6, Ubits)]...,
                            [make_unrolled_loop_pair(dish_polr[bit + 1]) for bit in 5:min(6, Ubits)]...,
                            [Time(:time, 1 << bit, 2) => Register(:time, 1 << bit, 2) for bit in 0:(Ubits - 7)]...,
                            # sect. 5.2
                            [dish_polr[7 + bit + 1] => Block(:block, 1 << bit, 2) for bit in 0:(ilog2(idiv(D * P, 128)) - 1)]...,
                            Freq(:freq, U, F) => Block(:block, idiv(D * P, 128), F),
                        ])
                        # `cplx_in` is stored in a register, need to transform manually
                        split!(emitter, [:XXre, :XXim], :XX, Cplx(:cplx, 1, C))
                        merge!(emitter, :XX, [:XXre, :XXim], Cplx(:cplx_in, 1, C) => Register(:cplx_in, 1, C))
                        let
                            layout = copy(emitter.environment[:XX])
                            for phys in mma_js
                                name = phys.name
                                name′ = get(Dict(:dish_in => :dish, :polr_in => :polr), name, nothing)
                                if name′ !== nothing
                                    phys′ = typeof(phys)(name′, phys.offset, phys.length)
                                    mach = layout[phys′]
                                    delete!(layout, phys′)
                                    layout[phys] = mach
                                end
                            end
                            emitter.environment[:XX] = layout
                        end
                        apply!(emitter, :WW => layout_WW_registers, :(zero(Float16x2)))
                        mma_row_col_m16n8k16_f16!(
                            emitter, :WW, :Γ¹ => (mma_is, mma_js), :XX => (mma_js, mma_ks), :WW => (mma_is, mma_ks)
                        )
                    end

                    # Step 6.2: Z = exp(...) W
                    if U ≤ 8
                        # Skip this multiplication for U in [2, 4, 8] because Γ² = 1 there
                        apply!(emitter, :ZZ, [:WW], (WW,) -> :($WW))
                    else
                        split!(emitter, [:Γ²re, :Γ²im], :Γ², Cplx(:cplx, 1, C))
                        split!(emitter, [:WWre, :WWim], :WW, Cplx(:cplx, 1, C))
                        apply!(
                            emitter,
                            :ZZre,
                            [:WWre, :WWim, :Γ²re, :Γ²im],
                            (WWre, WWim, Γ²re, Γ²im) -> :(muladd($Γ²re, $WWre, -$Γ²im * $WWim)),
                        )
                        apply!(
                            emitter,
                            :ZZim,
                            [:WWre, :WWim, :Γ²re, :Γ²im],
                            (WWre, WWim, Γ²re, Γ²im) -> :(muladd($Γ²re, $WWim, $Γ²im * $WWre)),
                        )
                        merge!(emitter, :ZZ, [:ZZre, :ZZim], Cplx(:cplx, 1, C) => Register(:cplx, 1, C))
                    end

                    # Step 6.3: Length 1 FFT: Y = exp(...) Z
                    begin
                        # D_ik = A_ij * B_jk + C_ik
                        # output indices
                        freq_dish_polr = [
                            [Freq(:freq, 1 << (3 + bit), 2) for bit in 0:min(2, Ubits - 4)]...,
                            [dish_polr[4 + bit + 1] for bit in max(0, Ubits - 3):2]...,
                        ]
                        mma_is = [freq_dish_polr[1], freq_dish_polr[3], freq_dish_polr[2], Cplx(:cplx, 1, C)]
                        # input indices
                        time_dish_polr_in = [
                            [Time(:time, 1 << (Ubits - 4 - bit), 2) for bit in 0:min(2, Ubits - 4)]...,
                            [dish_polr_in[4 + bit + 1] for bit in max(0, Ubits - 3):2]...,
                        ]
                        mma_js = [time_dish_polr_in[1], time_dish_polr_in[3], time_dish_polr_in[2], Cplx(:cplx_in, 1, 2)]
                        # spectator indices
                        freq_dish_polr_spec = [
                            [Freq(:freq, 1 << bit, 2) for bit in 0:min(2, Ubits - 1)]...,
                            [dish_polr[1 + bit + 1] for bit in Ubits:2]...,
                        ]
                        mma_ks = [freq_dish_polr_spec[1], freq_dish_polr_spec[3], freq_dish_polr_spec[2]]
                        #
                        # `cplx_in` is stored in a register, need to transform manually
                        split!(emitter, [:ZZre, :ZZim], :ZZ, Cplx(:cplx, 1, C))
                        merge!(emitter, :ZZ, [:ZZre, :ZZim], Cplx(:cplx_in, 1, C) => Register(:cplx_in, 1, C))
                        let
                            layout = copy(emitter.environment[:ZZ])
                            for phys in mma_js
                                name = phys.name
                                name′ = get(Dict(:dish_in => :dish, :polr_in => :polr), name, nothing)
                                if name′ !== nothing
                                    phys′ = typeof(phys)(name′, phys.offset, phys.length)
                                    mach = layout[phys′]
                                    delete!(layout, phys′)
                                    layout[phys] = mach
                                end
                            end
                            emitter.environment[:ZZ] = layout
                        end
                        layout_YY_registers = Layout([
                            FloatValue(:floatvalue, 1, 16) => SIMD(:simd, 1, 16),
                            [Freq(:freq, 1 << bit, 2) => simd_threads[bit + 1] for bit in 0:min(5, Ubits - 1)]...,
                            [dish_polr[1 + bit + 1] => simd_threads[bit + 1] for bit in Ubits:5]...,
                            Cplx(:cplx, 1, C) => Register(:cplx, 1, C),
                            Time(:time, U, idiv(Touter, U)) => Loop(:t_inner, U, idiv(Touter, U)),
                            Time(:time, Touter, idiv(T, Touter)) => Loop(:t_outer, Touter, idiv(T, Touter)),
                            Dish(:dish, 2, W) => Warp(:warp, 1, W),
                            Dish(:dish, 1, 2) => Register(:dish, 1, 2),
                            # [make_register_pair(dish_polr[bit + 1]) for bit in 5:min(6, Ubits)]...,
                            [make_unrolled_loop_pair(dish_polr[bit + 1]) for bit in 5:min(6, Ubits)]...,
                            [Time(:time, 1 << bit, 2) => Register(:time, 1 << bit, 2) for bit in 0:(Ubits - 7)]...,
                            # sect. 5.2
                            [dish_polr[7 + bit + 1] => Block(:block, 1 << bit, 2) for bit in 0:(ilog2(idiv(D * P, 128)) - 1)]...,
                            Freq(:freq, U, F) => Block(:block, idiv(D * P, 128), F),
                        ])
                        apply!(emitter, :YY => layout_YY_registers, :(zero(Float16x2)))
                        mma_row_col_m16n8k16_f16!(
                            emitter, :YY, :Γ³ => (mma_is, mma_js), :ZZ => (mma_js, mma_ks), :YY => (mma_is, mma_ks)
                        )
                    end

                    if U < 128
                        apply!(emitter, :E4, [:YY], (YY,) -> :($YY))

                    elseif U == 128

                        # Step 6.4 (equivalent to 6.2): Z = exp(...) W
                        apply!(emitter, :WWW, [:YY], (YY,) -> :($YY))

                        split!(emitter, [:WWW_t0, :WWW_t1], :WWW, Time(:time, 1, 2))

                        # Only treat the `t1` variable since the `t0` variable would be multiplied by `1`
                        split!(emitter, [:Γ⁴re, :Γ⁴im], :Γ⁴, Cplx(:cplx, 1, C))
                        split!(emitter, [:WWWre, :WWWim], :WWW_t1, Cplx(:cplx, 1, C))
                        apply!(
                            emitter,
                            :ZZZre,
                            [:WWWre, :WWWim, :Γ⁴re, :Γ⁴im],
                            (WWWre, WWWim, Γ⁴re, Γ⁴im) -> :(muladd($Γ⁴re, $WWWre, -$Γ⁴im * $WWWim)),
                        )
                        apply!(
                            emitter,
                            :ZZZim,
                            [:WWWre, :WWWim, :Γ⁴re, :Γ⁴im],
                            (WWWre, WWWim, Γ⁴re, Γ⁴im) -> :(muladd($Γ⁴re, $WWWim, $Γ⁴im * $WWWre)),
                        )
                        apply!(emitter, :ZZZ_t0, [:WWW_t0], (WWW_t0) -> :($WWW_t0))
                        merge!(emitter, :ZZZ_t1, [:ZZZre, :ZZZim], Cplx(:cplx, 1, C) => Register(:cplx, 1, C))

                        # Step 6.5 (equivalent to 6.3, but without mma): Length 2 FFT: Y = exp(...) Z
                        # Note the orientation: eqn. (62) reads `Σ_τlo Z[τlo, ulo]
                        # exp(-2πi τlo uhi / 2^n)`, i.e. the sum for `uhi = 0` and the
                        # difference for `uhi = 1`. Here it is the other way round. This
                        # applies the sign of the factor -exp(-iπ/U) that `X` leaves out
                        # for the odd samples (see Γ⁴). With the sum in `uhi = 0` the two
                        # halves of the fine channels would be swapped, and a constant
                        # input would land in `u = 0` and `u = U-1` instead of the middle two.
                        apply!(emitter, :YYY_u0, [:ZZZ_t0, :ZZZ_t1], (ZZZ_t0, ZZZ_t1) -> :($ZZZ_t0 - $ZZZ_t1))
                        apply!(emitter, :YYY_u1, [:ZZZ_t0, :ZZZ_t1], (ZZZ_t0, ZZZ_t1) -> :($ZZZ_t0 + $ZZZ_t1))
                        merge!(emitter, :YYY, [:YYY_u0, :YYY_u1], Freq(:freq, idiv(U, 2), 2) => Register(:freq, idiv(U, 2), 2))

                        apply!(emitter, :E4, [:YYY], (YYY,) -> :($YYY))

                    else
                        @assert false
                    end

                    # Step 7: Compute E5 by applying gains to E4
                    # TODO: Combine gains and last FFT step
                    apply!(emitter, :E5, [:E4, :Gain], (E4, G) -> :($G * $E4))

                    # Step 8: Compute F̄_out by quantizing E5.
                    # Clamping is mandatory: neither packing primitive saturates.
                    # `Ēnovalue` is reserved as the "no data" value.
                    apply!(
                        emitter,
                        :E5,
                        [:E5],
                        (E5,) -> :(clamp(
                            $E5, Float16x2($(-Ēmax), $(-Ēmax)), Float16x2($(+Ēmax), $(+Ēmax))
                        )),
                    )
                    if K == 4
                        # eqn. (97): pack ReIm and d'6 into the 32-bit word
                        narrow2!(
                            emitter,
                            :F̄_out,
                            :E5,
                            Register(:cplx, 1, C) => SIMD(:simd, 4, 2),
                            Register(:dish, 1, 2) => SIMD(:simd, 8, 2);
                            newtype=IntValue,
                            swapped_withoffset=true,
                        )
                    elseif K == 8
                        # eqn. (98): only d'6 is packed; ReIm stays a register.
                        # Plain two's complement, i.e. no offset encoding.
                        #
                        # No `Cplx` fixup is needed here. Step 3 unpacks with
                        # `swapped_withoffset=true`, which by itself would
                        # exchange the two `Cplx` registers, but the host writes
                        # `E` through `swap_offset`, whose nibble swap cancels it.
                        # The net effect is that `cplx=0` holds the real part, so
                        # it packs straight into the low byte, which is what
                        # Kotekan's `cint8` (i.e. `std::complex<int8_t>`) means.
                        narrow!(emitter, :F̄_out, :E5, Register(:dish, 1, 2) => SIMD(:simd, 8, 2); newtype=IntValue)
                    else
                        @assert false
                    end
                    @assert emitter.environment[:F̄_out] == layout_F̄_registers

                    # Step 9: Write F̄_out to shared memory
                    store!(emitter, :F̄_shared => layout_F̄_shared, :F̄_out)

                    # Advance ring buffer
                    split!(
                        emitter,
                        [Symbol(:F_ringbuf_polr_dish_m, m) for m in 0:(M - 2)],
                        :F_ringbuf_polr_dish,
                        Register(:mtap, 1, M - 1),
                    )
                    for m in 0:(M - 3)
                        apply!(emitter, Symbol(:F_ringbuf_polr_dish_m, m), [Symbol(:F_ringbuf_polr_dish_m, m + 1)], (F,) -> :($F))
                    end
                    # Ignore the higher time bits for the ring buffer
                    apply!(
                        emitter,
                        Symbol(:F_ringbuf_polr_dish_m, M - 2),
                        [Symbol(:F_ringbuf_polr_dish_m, M - 2), :F_in],
                        (F_ringbuf, F) -> :($F);
                        ignore=[Time(:time, U, idiv(T, U))],
                    )
                    merge!(
                        emitter,
                        :F_ringbuf_polr_dish,
                        [Symbol(:F_ringbuf_polr_dish_m, m) for m in 0:(M - 2)],
                        MTap(:mtap, 1, M - 1) => Register(:mtap, 1, M - 1),
                    )

                    unselect!(
                        emitter,
                        :F_ringbuf_polr,
                        :F_ringbuf_polr_dish,
                        UnrolledLoop(:dish, Doffset, Dlength) => Register(:dish, Doffset, Dlength),
                    )
                    return nothing
                end # unrolled_loop!(Dish(:dish, Doffset, Dlength) => UnrolledLoop(:dish, Doffset, Dlength))

                unselect!(
                    emitter, :F_ringbuf, :F_ringbuf_polr, UnrolledLoop(:polr, Poffset, Plength) => Register(:polr, Poffset, Plength)
                )
                return nothing
            end # unrolled_loop!(Dish(:polr, Poffset, Plength) => UnrolledLoop(:polr, Poffset, Plength))

            return nothing
        end # loop!(Time(:time, U, idiv(Touter, U)) => Loop(:t_inner, U, idiv(Touter, U)))

        sync_threads!(emitter)

        # Step 10: Copy outer block from shared memory to global memory
        # For K=8 the F̄-array is twice as large as the F-array, but the extra
        # (ReIm=1) half lives at shared offsets >= (Touter/U)*Σ, beyond anything
        # step 1 wrote, and is written only by this same warp in step 9. The
        # "no __syncthreads() needed" argument of sect. 5.5 therefore still holds.
        load!(emitter, :Ē => layout_Ē_registers, :F̄_shared => layout_F̄_shared)
        if K == 4
            # eqn. (144) -> (145); needs one warp transpose
            # Swap Dish(2,2) and Freq(2,2), i.e. Register(:dish,2,2) and SIMD(16,2)
            permute!(emitter, :Ē1, :Ē, Dish(:dish, 2, 2), Freq(:freq, 1, 2))
            split!(emitter, [:Ē1lo, :Ē1hi], :Ē1, Register(:dish, 2, 2))
            merge!(emitter, :Ē1, [:Ē1lo, :Ē1hi], Freq(:freq, 1, 2) => Register(:freq, 1, 2))
            # Swap Dish(8,2) and Freq(1,2), i.e. Register(:freq,1,2) and Thread(8,2)
            permute!(emitter, :Ē2, :Ē1, Dish(:dish, 8, 2), Freq(:freq, 1, 2))
            split!(emitter, [:Ē2lo, :Ē2hi], :Ē2, Register(:freq, 1, 2))
            merge!(emitter, :Ē3, [:Ē2lo, :Ē2hi], Dish(:dish, 8, 2) => Register(:dish, 8, 2))
        elseif K == 8
            # eqn. (148) -> (149); thread-local transposes only.
            # Both permutations route through the same `:cplx` register slot,
            # so only one rename is needed at the end.
            # Swap Cplx and Dish(1,2), i.e. Register(:cplx,1,2) and SIMD(8,2)
            permute!(emitter, :Ē1, :Ē, Cplx(:cplx, 1, C), Dish(:dish, 1, 2))
            # Swap Dish(1,2) and Freq(1,2), i.e. Register(:cplx,1,2) and SIMD(16,2)
            permute!(emitter, :Ē2, :Ē1, Dish(:dish, 1, 2), Freq(:freq, 1, 2))
            split!(emitter, [:Ē2lo, :Ē2hi], :Ē2, Register(:cplx, 1, C))
            merge!(emitter, :Ē3, [:Ē2lo, :Ē2hi], Freq(:freq, 1, 2) => Register(:freq, 1, 2))
        else
            @assert false
        end

        # Skip the first MTap-1 outputs when writing to memory.
        tbarstride = Ēwords_per_row * P * F̄
        t_min = U * (M - 1)
        layout_Ē3 = emitter.environment[:Ē3]
        store!(
            emitter,
            :Ē_memory => layout_Ē_memory,
            :Ē3;
            align=16,
            condition=state -> let
                t_exprs = []
                for (phys, mach) in layout_Ē3.dict
                    mach isa SIMD && continue
                    if phys isa Time
                        machval = :($(IndexSpaces.indexvalue(state, mach)) ÷ $(Int32(mach.offset)) % $(Int32(mach.length)))
                        physval = :($machval * $(Int32(phys.offset)))
                        t_expr = physval
                        push!(t_exprs, t_expr)
                    end
                end
                t_expr = :(+($(t_exprs...)))
                :($t_expr ≥ $(Int32(t_min)))
            end,
            postprocess=addr -> quote
                let
                    offset = $(shrinkmul(tbarstride, :T̄min, idiv(T, U))) - $(shrink(tbarstride * (M - 1)))
                    length = $(shrink(tbarstride * idiv(T, U)))
                    mod($addr + offset, length)
                end
            end,
        )

        return nothing
    end # loop!(Time(:time, Touter, idiv(T, Touter)) => Loop(:t_outer, Touter, idiv(T, Touter)))

    # Set info output
    apply!(emitter, :info => layout_info_registers, 0i32)
    store!(emitter, :info_memory => layout_info_memory, :info)

    return nothing
end

function make_upchan_kernel()
    emitter = Emitter(kernel_setup)

    # Generate kernel
    upchan!(emitter)

    # Emit code
    stmts = clean_code(
        quote
            @fastmath @inbounds begin
                $(emitter.init_statements...)
                $(emitter.statements...)
            end
        end,
    )

    return stmts
end

println("[Creating upchan kernel...]")
const upchan_kernel = make_upchan_kernel()
println("[Done creating upchan kernel]")

open("output/upchan_$(setup)_U$(U)_K$(K).jl", "w") do fh
    println(fh, "# Julia source code for the CUDA upchannelizer")
    println(fh, "# This file has been generated automatically by `upchan.jl`.")
    println(fh, "# Do not modify this file, your changes will be lost.")
    println(fh)
    println(fh, upchan_kernel)
    return nothing
end

@eval function $(Symbol(:upchan, U))(
    Tmin::Int32, Tmax::Int32, T̄min::Int32, T̄max::Int32, Fmin::Int32, Fmax::Int32, G_memory, E_memory, Ē_memory, info_memory
)
    # shmem = @cuDynamicSharedMem(UInt8, shmem_bytes, 0)
    # F_shared = reinterpret(Int4x8, shmem)
    # F̄_shared = reinterpret(Int4x8, shmem)
    F_shared = @cuDynamicSharedMem(Int4x8, $shmem_F_size, $(shmem_F_offset * sizeof(Int4x8)))
    F̄_shared = @cuDynamicSharedMem($(Ētype), $shmem_F̄_size, $(shmem_F̄_offset * sizeof(Int32)))
    $upchan_kernel
    return nothing
end
@eval const upchan = $(Symbol(:upchan, U))

function main(;
              compile_only::Bool=false,
              nruns::Int=0,
              run_selftest::Bool=false,
              silent::Bool=false,
              # Self-test: which input to inject, see below
              testcase::Symbol=:tone,
              # Self-test: start the time window part way into the ring buffer,
              # so that it wraps around the end
              twrap::Bool=false,
              # Self-test: fine frequency bin and sub-bin offset of the test tone
              bin::Int=0,
              delta::Float32=0.0f0)
    # Returns the number of self-test mismatches, or 0 when no self-test ran.
    @assert testcase ∈ (:tone, :constant, :impulse)
    !silent && println("CHORD upchannelizer")

    !silent && println("Compiling kernel...")
    num_threads = kernel_setup.num_threads
    num_warps = kernel_setup.num_warps
    num_blocks = kernel_setup.num_blocks
    num_blocks_per_sm = kernel_setup.num_blocks_per_sm
    shmem_bytes = kernel_setup.shmem_bytes
    shmem_size = idiv(shmem_bytes, 4)
    @assert num_warps * num_blocks_per_sm ≤ 32 # (???)
    @assert shmem_bytes ≤ 100 * 1024 # NVIDIA A10/A40 have 100 kB shared memory
    kernel = @cuda launch = false cap = compute_capability ptx = ptx_compat minthreads = (num_threads, num_warps) blocks_per_sm = num_blocks_per_sm upchan(
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        CUDA.zeros(Float16x2, 0),
        CUDA.zeros(Int4x8, 0),
        CUDA.zeros(Ētype, 0),
        CUDA.zeros(Int32, 0),
    )
    attributes(kernel.fun)[CUDA.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] = shmem_bytes

    if compile_only
        return 0
    end

    !silent && println("Allocating input data...")
    G_memory = Array{Float16}(undef, F̄)
    E_memory = Array{Int4x2}(undef, D * P * F * T)
    Ē_wanted = Array{Complex{Float32}}(undef, D * P * (F̄) * idiv(T, U))
    info_wanted = Array{Int32}(undef, num_threads * num_warps * num_blocks)

    !silent && println("Setting up input data...")

    # Give every fine frequency its own gain. With a constant gain a transposed
    # or otherwise misindexed gain array would be invisible. The gains are exact
    # in `Float16` so that they contribute no rounding error of their own, and
    # are scaled so that the expected output fills, but does not leave, the
    # 4-bit output range. A single impulse carries `1/U` of full scale, so the
    # impulse probe has to undo that or it would quantize to zero for large `U`.
    # These gains are deliberately not scaled up for K=8: that would scale the
    # input quantization error with them and force a looser tolerance.
    gain_scale = testcase ≡ :impulse ? Float32(U) : 1.0f0
    gain(fbar) = Float16(gain_scale * (1 - (fbar % 4) / 8))
    for fbar in 0:(F̄ - 1)
        G_memory[fbar + 1] = gain(fbar)
    end

    # `E` and `Ē` are ring buffers, of `T` and `T̄ring = T/U` time samples. The
    # kernel processes input times `Tmin:Tmax` and writes output times
    # `T̄min:T̄max`, both modulo the respective buffer length -- `Tmax` may exceed
    # `T`, which is what makes the window wrap. With `twrap` the window is
    # placed so that it does run off the end; that `mod(addr + offset, length)`
    # in `load!`/`store!` is otherwise never exercised with a nonzero offset,
    # and it is what turns an out-of-range write into silent corruption rather
    # than a crash.
    T̄ring = idiv(T, U)
    chunk = idiv(T, 4)
    # `Tmin` is aligned to `Touter` because the kernel reads one `Touter` block
    # per loop iteration, and the kernel itself requires `(Tmax - Tmin)` to be a
    # multiple of `Touter`.
    tmin = twrap ? T - Touter * idiv(idiv(chunk, 2), Touter) : 0
    @show Tmin = Int32(tmin)
    @show Tmax = Int32(Tmin + chunk)
    @show T̄min = Int32(idiv(Tmin, U))
    @show T̄max = Int32(T̄min + idiv(chunk, U) - (M - 1))
    # These are the kernel's own preconditions; see the parameter check in
    # `make_upchan_kernel`.
    @assert 0 ≤ Tmin < T && Tmin ≤ Tmax < 2 * T && (Tmax - Tmin) % Touter == 0
    @assert 0 ≤ T̄min < T̄ring && T̄min ≤ T̄max < 2 * T̄ring
    @assert (T̄max - T̄min + (M - 1)) % idiv(Touter, U) == 0
    # Each output time must land in a distinct ring slot, or the reference
    # would overwrite itself.
    @assert T̄max - T̄min ≤ T̄ring
    @show Fmin = Int32(0)
    # `Ē` only holds `F̄ = F_per_U[U] * U` fine frequencies, i.e. `F_per_U[U]`
    # coarse frequencies. Writing more would run past the end of `Ē`.
    @show Fmax = Int32(min(F, F_per_U[U]))
    # Launch one set of blocks per coarse frequency in `Fmin:Fmax`, as kotekan
    # does. Blocks for the remaining coarse frequencies would write past the
    # end of `Ē`, and the ring buffer would wrap them over the actual output.
    blocks = num_blocks_per_frequency * (Fmax - Fmin)

    # The kernel computes (compare the `X` and `Γ` factors above, and eqn.
    # (83), (84) of <CHORD_GPU_upchannelization.pdf>)
    #
    #     Ē[u, t̄] = G[u]/U Σ_s W(s) exp(-2πi (u - (U-1)/2) s/U) E[U t̄ + s]
    #
    # with `0 ≤ s < M U`.
    #
    # The kernel treats every Nyquist zone alike. In an even zone (CHIME) the
    # frequency in MHz falls with the coarse frequency index, and it then also
    # falls with `u`, so the fine frequencies come out in the same order as
    # the coarse frequencies without any reordering. Code that needs the
    # frequency in MHz of a fine frequency takes the sign from
    # `Telescope::nyquist_zone()`, as `calcFRB2Weights` and `HFBTranspose` do.
    #
    # The sign of the exponent is *measured*, not read off the PDF: a tone
    # swept across all fine frequencies on an A40 lands in
    # `u = (U-1)/2 + ν U`, for every `U` in {2, 8, 16, 32, 64}. It agrees with
    # the CPU simulator, which uses the same minus sign (`phase` in
    # `lib/testing/gpuSimulateCudaUpchannelize.cpp`).
    #
    # An earlier version of this self-test recorded the opposite sign. It was
    # calibrated against a host side encoder that failed to swap the real and
    # imaginary parts, which conjugates the whole transfer function, so the
    # self-test was the only thing in the tree using the `+` convention.
    #
    # `response(u, ν)` is that sum for a unit input at frequency `ν`, i.e. the
    # response of the PFB window in fine frequency `u`:
    response(u, ν) = sum(s -> Wkernel(s, M, U) * cispi(2 * (ν - (u - (U - 1) / 2) / U) * s), 0:(M * U - 1)) / Float32(U)

    amp = 6.0f0                 # amplitude (stays below 7 after quantization)

    # Every coarse frequency carries its own signal, each in a different fine
    # frequency bin, so that the frequency blocking and the per-fine-frequency
    # gain are exercised instead of a single coarse frequency. Coarse frequency
    # `freq` occupies fine frequencies `freq * U` to `freq * U + U - 1`.
    @assert 0 ≤ bin < U
    testbin(freq) = (bin + freq) % U
    # `Evalue` and `Ēvalue` must be anonymous functions, not `f(x) = ...`
    # definitions: a local function definition is hoisted out of the branch it
    # appears in, so the branches would define colliding methods on one closure
    # and the last one would silently win at runtime.
    if testcase ≡ :tone
        # A single complex tone per coarse frequency, injected into dish 0 and
        # polarization 0. We choose
        #
        #     ν U = test_freq = (bin + delta) - (U-1)/2
        #
        # so that the tone lands in fine frequency `bin`, offset by `delta`
        # bins. Note that `test_freq` is a half-integer for `delta = 0`: the
        # fine frequency channels are offset by half a channel from the DFT
        # bins.
        test_freq = freq -> (testbin(freq) + delta) - (U - 1) / 2.0f0
        Evalue =
            (dish, polr, freq, time) -> begin
                dish == 0 && polr == 0 || return 0.0f0 + 0.0f0im
                return amp * cispi(Float32(mod(2 * time * Float64(test_freq(freq)) / U, 2.0)))
            end
        # Substituting the tone into the kernel formula leaves
        #
        #     Ē[bin, t̄] = G[bin] amp att exp(2πi t̄ test_freq)
        #
        # where `att = response(bin, test_freq/U)` is the response of the PFB
        # window to the sub-bin offset `delta`. It is real and ≈ 1 for
        # `delta = 0`, and acquires a phase for `delta ≠ 0` because `W` is
        # symmetric about `s = (M U - 1) / 2`. Every other fine frequency is
        # predicted to be zero, which holds only for `delta = 0`; a nonzero
        # `delta` leaks into the neighbouring bins.
        Ēvalue =
            (dish, polr, freq, u, tbar) -> begin
                dish == 0 && polr == 0 && u == testbin(freq) || return 0.0f0 + 0.0f0im
                att = response(testbin(freq), test_freq(freq) / Float32(U))
                return amp * att * cispi(Float32(mod(2 * tbar * Float64(test_freq(freq)), 2.0)))
            end
    elseif testcase ≡ :constant
        # A constant (DC) input. This needs no reasoning about where a tone
        # lands: it is exactly representable, so quantization contributes no
        # error of its own, the output must be constant in `t̄`, and the
        # expected spectrum is `response(u, 0)` for every `u`, with the same
        # shape for every `U`. A DC input sits at `ν = 0`, i.e. half way
        # between fine frequencies `U/2 - 1` and `U/2`, so its power splits
        # evenly between those two. This is the check that exposed the `U = 4`
        # kernel bug, where a constant input produces a time dependent output
        # with power in three of the four fine frequencies.
        cvalue = 6.0f0 - 3.0f0im
        Evalue = (dish, polr, freq, time) -> (dish == 0 && polr == 0 ? cvalue : 0.0f0 + 0.0f0im)
        Ēvalue =
            (dish, polr, freq, u, tbar) ->
                (dish == 0 && polr == 0 ? cvalue * response(u, 0.0f0) : 0.0f0 + 0.0f0im)
    else
        # Impulse response. The kernel is linear, so one impulse recovers a
        # whole column of the transfer matrix at once: substituting
        # `E[t] = A δ(t, t_imp)` into the kernel formula leaves
        #
        #     Ē[u, t̄] = G[u] A W(s)/U exp(-2πi (u - (U-1)/2) s/U),  s = t_imp - U t̄
        #
        # for the `M` output samples whose window covers the impulse
        # (`0 ≤ s < M U`), and exactly zero everywhere else. That is the full
        # `u` dependence for `M` window positions, with no reasoning about
        # where a tone lands and no leakage caveat.
        #
        # `D * P * Fmax` signal paths are independent, so they can carry
        # `D * P * Fmax` impulses in a single kernel run. Probe
        # `p = dish + D polr + D P freq` puts its impulse at `t_imp = p`, so the
        # probes cover every residue `s mod U`, and the `M` windows covering
        # each probe supply the rest: together they sweep all `M U` values of
        # `s`. This is the check that catches a wrong twiddle factor directly.
        @assert D * P * Fmax ≤ Tmax - Tmin
        avalue = 5.0f0 - 3.0f0im
        timpulse(dish, polr, freq) = Tmin + dish + D * polr + D * P * freq
        Evalue =
            (dish, polr, freq, time) ->
                (time == timpulse(dish, polr, freq) ? avalue : 0.0f0 + 0.0f0im)
        Ēvalue =
            (dish, polr, freq, u, tbar) -> begin
                s = timpulse(dish, polr, freq) - U * tbar
                0 ≤ s < M * U || return 0.0f0 + 0.0f0im
                return avalue * Wkernel(s, M, U) / Float32(U) *
                       cispi(-2 * (u - (U - 1) / 2) * s / Float32(U))
            end
    end

    # Zero the whole buffer first: the kernel only reads `Tmin:Tmax`, but the
    # rest would otherwise be uploaded uninitialized and the run would not be
    # reproducible.
    map!(i -> zero(Int4x2), E_memory, E_memory)
    for time in Tmin:(Tmax - 1), freq in 0:(F - 1), polr in 0:(P - 1), dish in 0:(D - 1)
        Eidx = dish + D * polr + D * P * freq + D * P * F * mod(time, T)
        if freq < Fmax
            E1 = Evalue(dish, polr, freq, time)
        else
            E1 = 0.0f0 + 0im
        end
        E1 = clamp(round(Int, E1), -7, +7)
        E_memory[Eidx + 1] = Int4x2(E1.re, E1.im)
    end

    for tbar in T̄min:(T̄max - 1), fbar in 0:(F̄ - 1), polr in 0:(P - 1), dish in 0:(D - 1)
        Ēidx = dish + D * polr + D * P * fbar + D * P * (F̄) * mod(tbar, T̄ring)
        freq, u = divrem(fbar, U)
        if freq < Fmax
            Ē1 = gain(fbar) * Ēvalue(dish, polr, freq, u, tbar)
        else
            Ē1 = 0.0f0 + 0im
        end
        Ē_wanted[Ēidx + 1] = Ē1
    end

    map!(i -> zero(Int32), info_wanted, info_wanted)

    G_memory = reinterpret(Float16x2, G_memory)
    E_memory = reinterpret(Int4x8, E_memory)

    !silent && println("Copying data from CPU to GPU...")
    G_cuda = CuArray(G_memory)
    E_cuda = CuArray(swap_offset.(E_memory))
    # Fill with the "no data" value: -8 for K=4 (offset-encoded), -128 for K=8
    Ē_poison =
        K == 4 ? swap_offset(Int4x8(ntuple(i -> Ēnovalue, 8)...)) : Int8x4(ntuple(i -> Ēnovalue, 4)...)
    Ē_cuda = CUDA.fill(Ē_poison, idiv(C, 2) * Ēwords_per_row * P * (F̄) * idiv(T, U))
    info_cuda = CUDA.fill(-1i32, length(info_wanted))

    @assert sizeof(G_cuda) < 2^32
    @assert sizeof(E_cuda) < 2^32
    # The kernel addresses `Ē` in 32-bit words with `Int32` arithmetic, so it
    # is the element count (not the byte count) that must stay below 2^31.
    @assert length(Ē_cuda) < 2^31

    !silent && println("Running kernel...")
    kernel(
        Tmin,
        Tmax,
        T̄min,
        T̄max,
        Fmin,
        Fmax,
        G_cuda,
        E_cuda,
        Ē_cuda,
        info_cuda;
        threads=(num_threads, num_warps),
        blocks=blocks,
        shmem=shmem_bytes,
    )
    synchronize()

    if nruns > 0
        !silent && println("Benchmarking...")
        stats = @timed begin
            for run in 1:nruns
                kernel(
                    Tmin,
                    Tmax,
                    T̄min,
                    T̄max,
                    Fmin,
                    Fmax,
                    G_cuda,
                    E_cuda,
                    Ē_cuda,
                    info_cuda;
                    threads=(num_threads, num_warps),
                    blocks=blocks,
                    shmem=shmem_bytes,
                )
            end
            synchronize()
        end
        # All times in μsec
        runtime = stats.time / nruns * 1.0e+6
        num_frequencies_scaled = F₀
        runtime_scaled = runtime / (Fmax - Fmin) * num_frequencies_scaled
        dataframe_length = T * sampling_time_μsec
        fraction = runtime_scaled / dataframe_length
        round1(x) = round(x; digits=1)
        println("""
        benchmark-result:
          kernel: "upchan"
          description: "Upchannelizer"
          design-parameters:
            number-of-complex-components: $C
            number-of-dishes: $D
            number-of-frequencies: $(Fmax - Fmin)
            number-of-polarizations: $P
            number-of-taps: $M
            number-of-timesamples: $T
            sampling-time-μsec: $sampling_time_μsec
            upchannelization-factor: $U
          compile-parameters:
            minthreads: [$num_threads, $num_warps]
            blocks_per_sm: $num_blocks_per_sm
            blocks_per_frequency: $num_blocks_per_frequency
          call-parameters:
            threads: [$num_threads, $num_warps]
            blocks: [$blocks]
            shmem_bytes: $shmem_bytes
          result-μsec:
            runtime: $(round1(runtime))
            scaled-runtime: $(round1(runtime_scaled))
            scaled-number-of-frequencies: $num_frequencies_scaled
            dataframe-length: $(round1(dataframe_length))
            dataframe-percent: $(round1(fraction * 100))
        """)
    end

    !silent && println("Copying data back from GPU to CPU...")
    Ē_memory = Array(Ē_cuda)
    K == 4 && (Ē_memory = swap_offset.(Ē_memory))
    info_memory = Array(info_cuda)
    @assert all(info_memory[1:(num_threads * num_warps * blocks)] .== 0)

    # One element per complex sample: `Int4x2` (1 byte) or `Complex{Int8}` (2 bytes)
    Ē_memory = K == 4 ? reinterpret(Int4x2, Ē_memory) : reinterpret(Complex{Int8}, Ē_memory)
    # Decode one output element to a complex integer. `Int4x2` packs both
    # components into one byte; `Complex{Int8}` already is a complex number.
    Ēdecode(x) = K == 4 ? Complex(convert(NTuple{2,Int32}, x)...) : Complex{Int32}(x)

    num_errors = 0
    if run_selftest
        println("Checking results...")
        num_samples = 0
        max_error = 0.0f0
        # `Ē` is quantized to 4 bits *per component*, so the real and the
        # imaginary part can each be off by 0.5; the error is therefore
        # measured per component, not as a complex magnitude. (Comparing
        # `abs(err)` bounds a correctly rounded result by `0.5 sqrt(2) = 0.707`
        # instead, which left almost no room below the tolerance.) The
        # remainder is the quantization of the input `E` (also 4 bits) and the
        # kernel's Float16 arithmetic.
        tolerance = 0.8f0
        println("    Ē:")
        did_test_Ē_memory = falses(length(Ē_memory))
        # for tbar in 0:(idiv(T, U) - 1), fbar in 0:(F̄ - 1), polr in 0:(P - 1), dish in 0:(D - 1)
        for polr in 0:(P - 1), dish in 0:(D - 1), fbar in 0:(F̄ - 1), tbar in T̄min:(T̄max - 1)
            Ēidx = dish + D * polr + D * P * fbar + D * (F̄) * P * mod(tbar, T̄ring)
            @assert !did_test_Ē_memory[Ēidx + 1]
            did_test_Ē_memory[Ēidx + 1] = true
            have_value = Ēdecode(Ē_memory[Ēidx + 1])
            want_value = Ē_wanted[Ēidx + 1]
            err = have_value - want_value
            err = max(abs(real(err)), abs(imag(err)))
            num_samples += 1
            max_error = max(max_error, err)
            if err > tolerance
                num_errors += 1
                if num_errors ≤ 100
                    println("        dish=$dish polr=$polr fbar=$fbar tbar=$tbar Ē=$have_value Ē₀=$want_value ΔĒ=$err")
                elseif num_errors == 101
                    println("        [skipping further error output]")
                end
            end
        end
        # Everything outside `T̄min:T̄max` must still hold the fill value that
        # `Ē_cuda` was initialized with: the kernel must not write past the
        # range it was given. (This is what the `Fmax` overrun fixed in #1684
        # used to violate silently -- the ring buffer wrapped the stray writes
        # back over earlier output instead of running off the end.)
        for Ēidx in 0:(length(Ē_memory) - 1)
            did_test_Ē_memory[Ēidx + 1] && continue
            @assert Ēdecode(Ē_memory[Ēidx + 1]) == Complex(Ēnovalue, Ēnovalue)
        end
        if num_errors > 0
            # Summarize which fine frequencies are wrong; a tone that lands in
            # the wrong channel shows up as exactly two bad channels.
            println("    measured spectrum (dish=0, polr=0, max over t̄):")
            for fbar in 0:(F̄ - 1)
                m = 0.0f0
                for tbar in T̄min:(T̄max - 1)
                    idx = 0 + D * 0 + D * P * fbar + D * (F̄) * P * mod(tbar, T̄ring)
                    m = max(m, abs(Ēdecode(Ē_memory[idx + 1])))
                end
                m > 0 && println("        fbar=$fbar max|Ē|=$m")
            end
        end
        println("Found $num_errors errors in $num_samples samples (max error $max_error, tolerance $tolerance)")
    end

    !silent && println("Done.")
    # The caller decides how to react; the drivers turn a nonzero count into an
    # `error`. Asserting here would abort the process before the remaining test
    # cases had a chance to run.
    return num_errors
end

function fix_ptx_kernel()
    ptx = read("output/upchan_$(setup)_U$(U)_K$(K).ptx", String)
    ptx = replace(ptx, r".extern .func gpu_([^;]*);"s => s".func gpu_\1.noreturn\n{\n\ttrap;\n}")
    open("output/upchan_$(setup)_U$(U)_K$(K).ptx", "w") do fh
        println(fh, "// PTX kernel code for the CUDA upchannelizer")
        println(fh, "// This file has been generated automatically by `upchan.jl`.")
        println(fh, "// Do not modify this file, your changes will be lost.")
        println(fh)
        write(fh, ptx)
        return nothing
    end
    open("output/upchan_$(setup)_U$(U)_K$(K).sass", "w") do fh
        println(fh, "// SASS kernel code for the CUDA upchannelizer")
        println(fh, "// This file has been generated automatically by `upchan.jl`.")
        println(fh, "// Do not modify this file, your changes will be lost.")
        println(fh)
        CUDA.code_sass(fh, upchan, Tuple{Int32, Int32, Int32, Int32, Int32, Int32,
                                         CuDeviceVector{Float16x2,1},
                                         CuDeviceVector{Int4x8,1},
                                         CuDeviceVector{Ētype,1},
                                         CuDeviceVector{Int32,1}};
                       cap=compute_capability, ptx=ptx_compat,
                       minthreads=(num_threads, num_warps),
                       blocks_per_sm=num_blocks_per_sm)
        return nothing
    end
    kernel_symbol = match(r"\s\.globl\s+(\S+)"m, ptx).captures[1]
    open("output/upchan_$(setup)_U$(U)_K$(K).yaml", "w") do fh
        println(fh, "# Metadata for the CUDA upchannelizer")
        println(fh, "# This file has been generated automatically by `upchan.jl`.")
        println(fh, "# Do not modify this file, your changes will be lost.")
        println(fh)
        print(
            fh,
            """
    --- !<tag:chord-observatory.ca/x-engine/kernel-description-1.0.0>
    kernel-description:
      name: "upchan"
      description: "Upchannelizer"
      design-parameters:
        number-of-complex-components: $C
        number-of-dishes: $D
        number-of-frequencies: $F
        number-of-polarizations: $P
        number-of-taps: $M
        number-of-timesamples: $T
        sampling-time-μsec: $sampling_time_μsec
        upchannelization-factor: $U
      compile-parameters:
        minthreads: [$num_threads, $num_warps]
        blocks_per_sm: $num_blocks_per_sm
        blocks_per_frequency: $num_blocks_per_frequency
      call-parameters:
        threads: [$num_threads, $num_warps]
        blocks: [$num_blocks]
        shmem_bytes: $shmem_bytes
      kernel-symbol: "$kernel_symbol"
      kernel-arguments:
        - name: "Tmin"
          intent: in
          type: Int32
        - name: "Tmax"
          intent: in
          type: Int32
        - name: "T̄min"
          intent: in
          type: Int32
        - name: "T̄max"
          intent: in
          type: Int32
        - name: "Fmin"
          intent: in
          type: Int32
        - name: "Fmax"
          intent: in
          type: Int32
        - name: "G"
          intent: in
          type: Float16
          indices: [F̄]
          shape: [$(F*U)]
          strides: [1]
        - name: "E"
          intent: in
          type: Int4
          indices: [C, D, P, F, T]
          shape: [$C, $D, $P, $F, $T]
          strides: [1, $C, $(C*D), $(C*D*P), $(C*D*P*F)]
        - name: "Ē"
          intent: out
          type: Int$K
          indices: [C, D, P, F̄, T̄]
          shape: [$C, $D, $P, $(F*U), $(idiv(T, U))]
          strides: [1, $C, $(C*D), $(C*D*P), $(C*D*P*F*U)]
        - name: "info"
          intent: out
          type: Int32
          indices: [thread, warp, block]
          shapes: [$num_threads, $num_warps, $num_blocks]
          strides: [1, $num_threads, $(num_threads*num_warps)]
    ...
    """,
        )
        return nothing
    end
    cxx = read("kernels/upchan_template.cxx", String)
    cxx = Mustache.render(
        cxx,
        Dict(
            "kernel_name" => "Upchannelizer_$(setup)_U$(U)_K$(K)",
            "cuda_arch" => cuda_arch,
            "upchannelization_factor" => "$U",
            "kernel_design_parameters" => [
                Dict("type" => "int", "name" => "cuda_number_of_complex_components", "value" => "$C"),
                Dict("type" => "int", "name" => "cuda_number_of_dishes", "value" => "$D"),
                Dict("type" => "int", "name" => "cuda_number_of_frequencies", "value" => "$F"),
                Dict("type" => "int", "name" => "cuda_number_of_polarizations", "value" => "$P"),
                Dict("type" => "int", "name" => "cuda_number_of_taps", "value" => "$M"),
                Dict("type" => "int", "name" => "cuda_max_number_of_timesamples", "value" => "$T"),
                Dict("type" => "int", "name" => "cuda_granularity_number_of_timesamples", "value" => "$Touter"),
                Dict("type" => "int", "name" => "cuda_algorithm_overlap", "value" => "$(U * (M - 1))"),
                Dict("type" => "int", "name" => "cuda_upchannelization_factor", "value" => "$U"),
                Dict("type" => "int", "name" => "cuda_output_bits", "value" => "$K"),
            ],
            "minthreads" => num_threads * num_warps,
            "num_blocks_per_sm" => num_blocks_per_sm,
            "num_blocks_per_frequency" => num_blocks_per_frequency,
            "num_threads" => num_threads,
            "num_warps" => num_warps,
            "num_blocks" => num_blocks,
            "shmem_bytes" => shmem_bytes,
            "kernel_symbol" => kernel_symbol,
            # Byte pattern of the "no data" value in the output encoding:
            # 0x00 is (-8, -8) offset-encoded, 0x80 is (-128, -128) two's complement
            "ebar_poison_byte" => K == 4 ? "0x00" : "0x80",
            "kernel_arguments" => [
                Dict(
                    "name" => "T_min",
                    "kotekan_name" => "T_min",
                    "type" => "int32",
                    "isoutput" => false,
                    "hasbuffer" => false,
                    "isscalar" => true,
                ),
                Dict(
                    "name" => "T_max",
                    "kotekan_name" => "T_max",
                    "type" => "int32",
                    "isoutput" => false,
                    "hasbuffer" => false,
                    "isscalar" => true,
                ),
                Dict(
                    "name" => "Tbar_min",
                    "kotekan_name" => "Tbar_min",
                    "type" => "int32",
                    "isoutput" => false,
                    "hasbuffer" => false,
                    "isscalar" => true,
                ),
                Dict(
                    "name" => "Tbar_max",
                    "kotekan_name" => "Tbar_max",
                    "type" => "int32",
                    "isoutput" => false,
                    "hasbuffer" => false,
                    "isscalar" => true,
                ),
                Dict(
                    "name" => "Fmin",
                    "kotekan_name" => "Fmin",
                    "type" => "int32",
                    "isoutput" => false,
                    "hasbuffer" => false,
                    "isscalar" => true,
                ),
                Dict(
                    "name" => "Fmax",
                    "kotekan_name" => "Fmax",
                    "type" => "int32",
                    "isoutput" => false,
                    "hasbuffer" => false,
                    "isscalar" => true,
                ),
                Dict(
                    "name" => "G",
                    "kotekan_name" => "upchan_U$(U)_gain_name",
                    "type" => "float16",
                    "axes" => [Dict("label" => "Fbar", "length" => F̄, "dimscaling" => 1)],
                    "isoutput" => false,
                    "hasbuffer" => true,
                    "isscalar" => false,
                    "do_once" => true,
                ),
                Dict(
                    "name" => "E",
                    "kotekan_name" => "voltage_name",
                    "type" => "int4x2_swapped_withoffset",
                    "axes" => [
                        Dict("label" => "D", "length" => D, "dimscaling" => 1),
                        Dict("label" => "P", "length" => P, "dimscaling" => 1),
                        Dict("label" => "F", "length" => F, "dimscaling" => 1),
                        Dict("label" => "T", "length" => T, "dimscaling" => 1),
                    ],
                    "isoutput" => false,
                    "hasbuffer" => true,
                    "hasringbuffer" => true,
                    "isscalar" => false,
                ),
                Dict(
                    "name" => "Ebar",
                    "kotekan_name" => "upchan_U$(U)_voltage_name",
                    # K=4: offset-encoded, nibble-swapped, 1 byte per complex sample.
                    # K=8: plain two's complement, 2 bytes per complex sample.
                    "type" => K == 4 ? "int4x2_swapped_withoffset" : "cint8",
                    "axes" => [
                        Dict("label" => "D", "length" => D, "dimscaling" => 1),
                        Dict("label" => "P", "length" => P, "dimscaling" => 1),
                        Dict("label" => "Fbar", "length" => F̄, "dimscaling" => 1),
                        Dict("label" => "Tbar", "length" => idiv(T, U), "dimscaling" => U),
                    ],
                    "isoutput" => true,
                    "hasbuffer" => true,
                    "hasringbuffer" => true,
                    "isscalar" => false,
                ),
                Dict(
                    "name" => "info",
                    "kotekan_name" => "gpu_mem_info",
                    "type" => "int32",
                    "axes" => [
                        Dict("label" => "thread", "length" => num_threads, "dimscaling" => 1),
                        Dict("label" => "warp", "length" => num_warps, "dimscaling" => 1),
                        Dict("label" => "block", "length" => num_blocks, "dimscaling" => 1),
                    ],
                    "isoutput" => true,
                    "hasbuffer" => false,
                    "isscalar" => false,
                ),
            ],
        ),
    )
    write("output/upchan_$(setup)_U$(U)_K$(K).cxx", cxx)
    return nothing
end

if CUDA.functional()
    # Output kernel
    println("Writing PTX code...")
    open("output/upchan_$(setup)_U$(U)_K$(K).ptx", "w") do fh
        redirect_stdout(fh) do
            println("R\"===(")
            @device_code_ptx main(; compile_only=true, silent=true)
            println(")===\"")
        end
    end
    fix_ptx_kernel()

    # # Run test
    # # (`./julia/bin/upchan_selftest.sh` runs this for all upchannelization
    # # factors, using the dedicated `selftest` setup. The production setups
    # # have `F > F_per_U[U]`, so the self-test only covers the first
    # # `F_per_U[U]` coarse frequencies there.)
    # main(; run_selftest=true, testcase=:tone)
    # main(; run_selftest=true, testcase=:constant)
    # # To reproduce the sub-bin response, which leaks into the neighbouring
    # # fine frequencies and is therefore not part of the automated run:
    # main(; run_selftest=true, bin=1, delta=0.5f0)

    # # Run benchmark
    # main(; nruns=100)

    # # Regular run, also for profiling
    # main()
end
