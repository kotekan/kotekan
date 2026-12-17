# CHORD transpose kernel
#
# The driver defines `Fin`, the number of frequencies per input frame. Each
# input frame holds `Fin` consecutive output frequencies. The kernel treats the
# `D * P * Fin = 2048` elements of an input frame at one time as a single
# index, the same as CHIME's 2048 elements with `Fin = 1`, and scatters the
# `D * P` elements within each frequency.

using CUDA
using CUDASIMDTypes
using IndexSpaces
using Mustache
using Random

const Memory = IndexSpaces.Memory

idiv(i::Integer, j::Integer) = (@assert iszero(i % j); i ÷ j)
ilog2(i::Integer) = (j = round(Int, log2(i)); @assert 2^j == i; j)

function shrink(value::Integer)
    typemin(Int32) <= value <= typemax(Int32) && return Int32(value)
    typemin(Int64) <= value <= typemax(Int64) && return Int64(value)
    return value
end
function shrinkmul(x::Integer, y::Symbol, ymax::Integer)
    @assert x >= 0 && ymax >= 1
    # We assume 0 <= y < ymax
    if x * (ymax - 1) <= typemax(Int32)
        # We can use 32-bit arithmetic
        return :(IndexSpaces.mul($(Int32(x)), $y))
    elseif x * (ymax - 1) <= typemax(Int64)
        # We need to use 64-bit arithmetic
        return :(IndexSpaces.mul($(Int64(x)), $y))
    else
        # Something is wrong
        @assert false
    end
end

Base.isnan(i::Int4x8) = any(==(-8), convert(NTuple{8,Int8}, i))

# `-8` is the NaN sentinel for `Int4x8` (see `isnan` above), so random test
# data must avoid it. Clamping to `-7:+7` maps `-8` to `-7` and leaves the
# other 15 values alone.
avoid_nan(x::Int4x8) = clamp(x, Int4x8(-7, -7, -7, -7, -7, -7, -7, -7), Int4x8(+7, +7, +7, +7, +7, +7, +7, +7))

################################################################################

@enum CHORDTag CplxTag DishTag PolrTag FreqTag TimeTag ThreadTag WarpTag BlockTag

const Cplx = Index{Physics,CplxTag} # complex numbers
const Dish = Index{Physics,DishTag} # dish
const Polr = Index{Physics,PolrTag} # polarization
const Freq = Index{Physics,FreqTag} # frequency
const Time = Index{Physics,TimeTag} # time

# Setup

@assert D * P * Fin == 2048
# The unrolled register loop below runs over dish bits 2 to 6
@assert D >= 128

# Kernel name, e.g. `xpose2048` for CHIME
const name = "xpose$(D * P)"
const Name = "Transpose$(D * P)"

const T16384 = 16384
const Tin = idiv(T, T16384)

const T1 = 32
const Tblocks = 8
const Tloop = idiv(T16384, T1 * Tblocks)

const W = 16                    # warps
const B = (F ÷ Fin) * Tblocks   # blocks

const num_simd_bits = 32
const num_threads = 32
const num_warps = W
const num_blocks = B
const num_blocks_per_sm = 1

const cacheline_length = 32     # counting in UInt32
const shmem_bytes = 65536

const kernel_setup = KernelSetup(num_threads, num_warps, num_blocks, num_blocks_per_sm, shmem_bytes)

################################################################################

function expand_indices(indices::AbstractVector{<:Index})
    new_indices = eltype(indices)[]
    for index in indices
        @assert ispow2(index.length)
        for bit in 0:(ilog2(index.length) - 1)
            push!(new_indices, typeof(index)(index.name, index.offset * 2^bit, 2))
        end
    end
    return new_indices
end

function match_indices(
    physics_indices::AbstractVector{<:Index{Tag1}},
    machine_indices::AbstractVector{<:Index{Tag2}},
    dict::Dict{Index{Tag1},Index{Tag2}}=Dict{Index{Tag1},Index{Tag2}}(),
) where {Tag1,Tag2}
    physics_indices = expand_indices(physics_indices)
    machine_indices = expand_indices(machine_indices)
    @assert length(physics_indices) <= length(machine_indices)
    dict = copy(dict)
    for (phys_ind, mach_ind) in zip(physics_indices, machine_indices)
        dict[phys_ind] = mach_ind
    end
    return Layout(dict)
end

################################################################################

# Here "dish" means "dish, polr, or frequency within an input frame". "time"
# means "time or input frame"

# Phys     Glob    Reg       |   Reg       Shared   Phys
#                            |
# dish0    mbyte0  simd0     |   simd0     sbyte0    time0
# dish1    mbyte1  simd1     |   simd1     sbyte1    time1
# dish2    mbyte2  reg0      |   thread2   bank0     time2
# dish3    mbyte3  reg1      |   thread3   bank1     time3
# dish4    mbyte4  thread0   |   thread4   bank2     time4
# dish5    mbyte5  thread1   |   thread0   bank3     dish0
# dish6    mbyte6  thread2   |   thread1   bank4     dish1
# dish7    line0   warp0     |   reg0      shared0   dish2
# dish8    line1   warp1     |   reg1      shared1   dish3
# dish9    line2   warp2     |   reg2      shared2   dish4
# dish10   line3   warp3     |   reg3      shared3   dish5
# time0    line4   reg2      |   reg4      shared4   dish6
# time1    line5   reg3      |   warp0     shared5   dish7
# time2    line6   reg4      |   warp1     shared6   dish8
# time3    line7   thread3   |   warp2     shared7   dish9
# time4    line8   thread4   |   warp3     shared8   dish10
#
# Swaps necessary:
#     dish0/simd0   <-> time0/reg2
#     dish1/simd1   <-> time1/reg3
#     dish4/thread0 <-> dish0/reg2
#     dish5/thread1 <-> dish1/reg3
#     dish6/thread2 <-> dish1/reg4

################################################################################

const layout_Ein_memory = let
    physics_indices = Index{Physics}[
        IntValue(:intvalue, 1, 4),
        Cplx(:cplx, 1, C),
        Dish(:dish, 1, D),
        Polr(:polr, 1, P),
        Freq(:freq, 1, Fin),
        Time(:time, 1, T16384),
        Freq(:freq, Fin, F ÷ Fin),
        Time(:time, T16384, T ÷ T16384),
    ]
    machine_indices = Index{Machine}[SIMD(:simd, 1, 32), Memory(:memory, 1, 2^55)]
    match_indices(physics_indices, machine_indices)
end

const layout_E_memory = let
    physics_indices = Index{Physics}[
        IntValue(:intvalue, 1, 4), Cplx(:cplx, 1, C), Dish(:dish, 1, D), Polr(:polr, 1, P), Freq(:freq, 1, F), Time(:time, 1, T)
    ]
    machine_indices = Index{Machine}[SIMD(:simd, 1, 32), Memory(:memory, 1, 2^55)]
    match_indices(physics_indices, machine_indices)
end

const layout_E_registers = let
    physics_indices = Index{Physics}[
        IntValue(:intvalue, 1, 4),
        Cplx(:cplx, 1, C),
        Dish(:dish, 1, D),
        Polr(:polr, 1, P),
        Freq(:freq, 1, Fin),
        Time(:time, 1, T16384),
        Freq(:freq, Fin, F ÷ Fin),
    ]
    machine_indices = Index{Machine}[
        SIMD(:simd, 1, 32),
        Register(:register, 1, 4),
        Thread(:thread, 1, 8),
        Warp(:warp, 1, 16),
        Register(:register, 4, 8),
        Thread(:thread, 8, 4),
        Loop(:time_loop, T1, Tloop),
        Block(:block, 1, B),
    ]
    match_indices(physics_indices, machine_indices)
end

const layout_E_shared = let
    physics_indices = Index{Physics}[
        IntValue(:intvalue, 1, 4),
        Cplx(:cplx, 1, C),
        Time(:time, 1, T1),
        Dish(:dish, 1, D),
        Polr(:polr, 1, P),
        Freq(:freq, 1, Fin),
        Time(:time, T1, Tloop),
        Freq(:freq, Fin, F ÷ Fin),
    ]
    machine_indices = Index{Machine}[
        SIMD(:simd, 1, 32), Shared(:shared, 1, T16384), Loop(:time_loop, T1, Tloop), Block(:block, 1, B)
    ]
    match_indices(physics_indices, machine_indices)
end

const layout_scatter_indices_memory = let
    physics_indices = Index{Physics}[IntValue(:intvalue, 1, 32), Dish(:dish, 1, D), Polr(:polr, 1, P)]
    machine_indices = Index{Machine}[SIMD(:simd, 1, 32), Memory(:memory, 1, 2^55)]
    match_indices(physics_indices, machine_indices)
end

const layout_scatter_indices_registers = let
    physics_indices = Index{Physics}[IntValue(:intvalue, 1, 32), Dish(:dish, 1, D), Polr(:polr, 1, P)]
    # This must match the E register mapping when writing to shared memory. With
    # `Fin > 1` the upper warp bits hold the frequency, and all frequencies use
    # the same scatter indices.
    machine_indices = Index{Machine}[SIMD(:simd, 1, 32), Thread(:thread, 1, 4), Register(:register, 1, 32), Warp(:warp, 1, 16)]
    match_indices(physics_indices, machine_indices)
end

const layout_info_memory = let
    physics_indices = Index{Physics}[
        IntValue(:intvalue, 1, 32),
        Index{Physics,ThreadTag}(:thread, 1, num_threads),
        Index{Physics,WarpTag}(:warp, 1, num_warps),
        Index{Physics,BlockTag}(:block, 1, num_blocks),
    ]
    machine_indices = Index{Machine}[SIMD(:simd, 1, 32), Memory(:memory, 1, 2^55)]
    match_indices(physics_indices, machine_indices)
end

const layout_info_registers = Layout(
    Dict(
        IntValue(:intvalue, 1, 32) => SIMD(:simd, 1, 32),
        Index{Physics,ThreadTag}(:thread, 1, num_threads) => Thread(:thread, 1, num_threads),
        Index{Physics,WarpTag}(:warp, 1, num_warps) => Warp(:warp, 1, num_warps),
        Index{Physics,BlockTag}(:block, 1, num_blocks) => Block(:block, 1, num_blocks),
    ),
)

function make_xpose_kernel()
    # Prepare code generator
    emitter = Emitter(kernel_setup)

    # info: the kernel is starting
    apply!(emitter, :info => layout_info_registers, 1i32)
    store!(emitter, :info_memory => layout_info_memory, :info)

    if!(emitter, :(!(Tinmax == Tinmin + 1i32 && Tmin == Int32(T16384) * Tinmin && Tmax == Int32(T16384) * Tinmax))) do emitter
        apply!(emitter, :info => layout_info_registers, 2i32)
        store!(emitter, :info_memory => layout_info_memory, :info)
        trap!(emitter)
        return nothing
    end

    load!(emitter, :scatter_indices => layout_scatter_indices_registers, :scatter_indices_memory => layout_scatter_indices_memory)

    loop!(emitter, Time(:time, T1, Tloop) => Loop(:time_loop, T1, Tloop)) do emitter
        load!(
            emitter,
            :E0 => layout_E_registers,
            :Ein_memory => layout_Ein_memory;
            align=16,
            postprocess=addr -> :(
                let
                    addr = $addr
                    offset = $(shrinkmul(idiv(D, 4) * P * T16384 * F, :Tinmin, Tin))
                    length = $(shrink(idiv(D, 4) * P * T16384 * F * Tin))
                    IndexSpaces.imod(IndexSpaces.add(addr, offset), length)
                end
            ),
        )

        # There are 32 registers. (We should confirm that.)
        push!(emitter.statements, :(anyzero = false))
        for reg in 0:31
            push!(emitter.statements, :(anyzero |= any_zero($(Symbol(:E0_register, "$reg")))))
        end
        if!(emitter, :anyzero) do emitter
            apply!(emitter, :info => layout_info_registers, 3i32)
            store!(emitter, :info_memory => layout_info_memory, :info)
            trap!(emitter)
            return nothing
        end

        # dish0/simd0   <-> time0/reg2
        permute!(emitter, :E1, :E0, Register(:register, 4, 2), SIMD(:simd, 8, 2))
        # dish1/simd1   <-> time1/reg3
        permute!(emitter, :E2, :E1, Register(:register, 8, 2), SIMD(:simd, 16, 2))
        # dish4/thread0 <-> dish0/reg2
        permute!(emitter, :E3, :E2, Register(:register, 4, 2), Thread(:thread, 1, 2))
        # dish5/thread1 <-> dish1/reg3
        permute!(emitter, :E4, :E3, Register(:register, 8, 2), Thread(:thread, 2, 2))
        # dish6/thread2 <-> dish1/reg4
        permute!(emitter, :E5, :E4, Register(:register, 16, 2), Thread(:thread, 4, 2))

        # Avoid syncing on the first iteration
        if!(emitter, :(time_loop > 0i32)) do emitter
            sync_threads!(emitter)
            return nothing
        end

        layout_E5 = emitter.environment[:E5]
        isdish(kv::Pair) = ((k, v) = kv; k isa Dish || k isa Polr)
        filter_dishes(l::Layout) = Layout(filter(isdish, l.dict))
        @assert filter_dishes(layout_scatter_indices_registers) ⊆ filter_dishes(layout_E5)

        # store!(
        #     emitter, :E_shared => layout_E_shared, :E5; postprocess=addr -> quote
        #         let
        #             addr = $addr
        #             time = addr % 8i32
        #             src_dish = addr ÷ 8i32
        #             dst_dish = scatter_indices_memory[src_dish + 0x1]
        #             time + 8i32 * dst_dish
        #         end
        #     end
        # )
        unrolled_loop!(emitter, Dish(:dish, 4, 32) => UnrolledLoop(:register_loop, 1, 32)) do emitter
            select!(emitter, :E5reg, :E5, Register(:register, 1, 32) => UnrolledLoop(:register_loop, 1, 32))
            select!(
                emitter, :scatter_indices_reg, :scatter_indices, Register(:register, 1, 32) => UnrolledLoop(:register_loop, 1, 32)
            )
            store!(emitter, :E_shared => layout_E_shared, :E5reg; postprocess=addr -> quote
                let
                    addr = $addr
                    time = addr % 8i32
                    # The frequency within the input frame is kept
                    freq = $(Fin == 1 ? 0i32 : :(addr ÷ $(Int32(8 * D * P))))
                    dish = scatter_indices_reg + $(Int32(D * P)) * freq
                    time + 8i32 * dish
                end
            end)
            return nothing
        end

        sync_threads!(emitter)

        load!(emitter, :E6 => layout_E5, :E_shared => layout_E_shared)

        # Swap in the opposite order from above
        # dish6/thread2 <-> dish1/reg4
        permute!(emitter, :E7, :E6, Register(:register, 16, 2), Thread(:thread, 4, 2))
        # dish5/thread1 <-> dish1/reg3
        permute!(emitter, :E8, :E7, Register(:register, 8, 2), Thread(:thread, 2, 2))
        # dish4/thread0 <-> dish0/reg2
        permute!(emitter, :E9, :E8, Register(:register, 4, 2), Thread(:thread, 1, 2))
        # dish1/simd1   <-> time1/reg3
        permute!(emitter, :E10, :E9, Register(:register, 8, 2), SIMD(:simd, 16, 2))
        # dish0/simd0   <-> time0/reg2
        permute!(emitter, :E11, :E10, Register(:register, 4, 2), SIMD(:simd, 8, 2))

        layout_E11 = emitter.environment[:E11]
        @assert layout_E11 == layout_E_registers

        store!(
            emitter,
            :E_memory => layout_E_memory,
            :E11;
            align=16,
            postprocess=addr -> :(
                let
                    offset = $(shrinkmul(idiv(D, 4) * P * F, :Tmin, T))
                    length = $(shrink(idiv(D, 4) * P * F * T))
                    mod($addr + offset, length)
                end
            ),
        )

        return nothing
    end

    # info: there were no errors
    apply!(emitter, :info => layout_info_registers, 0i32)
    store!(emitter, :info_memory => layout_info_memory, :info)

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

println("[Creating $name kernel...]")
const xpose_stmts = make_xpose_kernel()
println("[Done creating $name kernel]")

@eval function $(Symbol(name, :_kernel))(
    Tinmin::Int32, Tinmax::Int32, Tmin::Int32, Tmax::Int32, Ein_memory, E_memory, scatter_indices_memory, info_memory
)
    E_shared = @cuDynamicSharedMem(Int4x8, idiv(shmem_bytes, sizeof(Int8x4)))
    $xpose_stmts
    return nothing
end
const xpose_kernel = eval(Symbol(name, :_kernel))

function main(; compile_only::Bool=false, output_kernel::Bool=false, run_selftest::Bool=false)
    if !compile_only
        println("CHORD $(D * P) transpose kernel")
    end

    if output_kernel
        open("output/$(name)_$setup.jl", "w") do fh
            return println(fh, xpose_stmts)
        end
    end

    if !compile_only
        println("Compiling kernel...")
    end

    num_threads = kernel_setup.num_threads
    num_warps = kernel_setup.num_warps
    num_blocks = kernel_setup.num_blocks
    num_blocks_per_sm = kernel_setup.num_blocks_per_sm
    shmem_bytes = kernel_setup.shmem_bytes
    @assert num_warps * num_blocks_per_sm ≤ 32 # (???)
    @assert shmem_bytes ≤ 100 * 1024 # NVIDIA A10/A40 have 100 kB shared memory
    kernel = @cuda launch = false cap = compute_capability ptx = ptx_compat minthreads = (num_threads, num_warps) blocks_per_sm = num_blocks_per_sm xpose_kernel(
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        CUDA.zeros(Int4x8, 0),
        CUDA.zeros(Int4x8, 0),
        CUDA.zeros(Int32, 0),
        CUDA.zeros(Int32, 0),
    )
    attributes(kernel.fun)[CUDA.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] = shmem_bytes

    if compile_only
        return nothing
    end

    println("Allocating input data...")
    Ein_memory = Array{Int4x8}(undef, idiv(D, 4) * P * F * T)
    E_memory = Array{Int4x8}(undef, idiv(D, 4) * P * F * T)
    scatter_indices_memory = Array{Int32}(undef, D * P)
    info_memory = Array{Int32}(undef, num_threads * num_warps * num_blocks)

    println("Setting up input data...")
    if run_selftest
        # A transpose is a pure permutation, so the reference needs no
        # arithmetic and the comparison needs no tolerance: every output
        # element must equal exactly one input element, and every output
        # element is checked.
        #
        # That is not quite a proof that the permutation is right. An `Int4x2`
        # takes only 15*15 = 225 distinct values here, far fewer than the
        # `D * P` elements of a single (frequency, time) column, so
        # equal values are common and a misrouted element can happen to carry
        # the value that belongs in its place -- with probability about 1/225.
        # A real permutation bug misroutes a large fraction of the elements at
        # once and every one of them would have to coincide, so in practice it
        # is caught.
        Random.seed!(0)
        rand!(reinterpret(UInt32, Ein_memory))
        map!(avoid_nan, Ein_memory, Ein_memory)
        # A nontrivial scatter. The identity permutation, which `main` used to
        # pass, would hide any mistake in applying `scatter_indices` at all.
        scatter_indices_memory .= Int32.(randperm(D * P) .- 1)
    else
        map!(i -> Int4x8(-4, -3, -2, -1, 0, 1, 2, 3), Ein_memory, Ein_memory)
        for i in (D * P - 1):-1:0
            scatter_indices_memory[i + 1] = i
        end
    end

    Tinmin = Int32(0 ÷ T16384)
    Tinmax = Int32(fld(T, 4) ÷ T16384)

    Tmin = Int32(T16384 * Tinmin)
    Tmax = Int32(T16384 * Tinmax)

    println("Copying data from CPU to GPU...")
    Ein_cuda = CuArray(swap_offset.(Ein_memory))
    E_cuda = CUDA.fill(swap_offset(Int4x8(-8, -8, -8, -8, -8, -8, -8, -8)), length(E_memory))
    scatter_indices_cuda = CuArray(scatter_indices_memory)
    info_cuda = CUDA.fill(-1i32, length(info_memory))

    println("Running kernel...")
    kernel(
        Tinmin,
        Tinmax,
        Tmin,
        Tmax,
        Ein_cuda,
        E_cuda,
        scatter_indices_cuda,
        info_cuda;
        threads=(num_threads, num_warps),
        blocks=num_blocks,
        shmem=shmem_bytes,
    )
    synchronize()

    println("Copying data back from GPU to CPU...")
    E_memory = swap_offset.(Array(E_cuda))
    @assert all(!isnan, (@view E_memory[1:(idiv(D, 4) * P * F * Tmax)]))
    @assert all(isnan, (@view E_memory[(idiv(D, 4) * P * F * Tmax + 1):end]))
    info_memory = Array(info_cuda)
    @assert all(info_memory .== 0)

    if run_selftest
        println("Checking results...")
        # `Ein` is indexed `[dish + D polr, freq % Fin, time % T16384, freq ÷ Fin,
        # time ÷ T16384]` and `E` is indexed `[dish + D polr, freq, time]` (see
        # `layout_Ein_memory` and `layout_E_memory`); the kernel moves `freq ÷ Fin`
        # from above the fast time index to below it. It also scatters the
        # combined `(dish, polr)` index: the element with combined index `i`
        # ends up at `scatter_indices[i]`.
        Ein = reshape(reinterpret(Int4x2, Ein_memory), D * P, Fin, T16384, F ÷ Fin, Tin)
        Eout = reshape(reinterpret(Int4x2, E_memory), D * P, F, T)
        error_count = 0
        for tin in Tinmin:(Tinmax - 1), f in 0:(F - 1), t in 0:(T16384 - 1)
            src = @view Ein[:, f % Fin + 1, t + 1, f ÷ Fin + 1, tin + 1]
            dst = @view Eout[:, f + 1, T16384 * tin + t + 1]
            @inbounds for i in 1:(D * P)
                if dst[scatter_indices_memory[i] + 1] ≠ src[i]
                    if error_count < 20
                        println("    ERROR: dishpolr=$(i - 1) freq=$f time=$(T16384 * tin + t) " *
                                "E=$(dst[scatter_indices_memory[i] + 1]) Ein=$(src[i])")
                    end
                    error_count += 1
                end
            end
        end
        println("    E: $error_count errors found in $(Int(Tinmax - Tinmin) * F * T16384 * D * P) samples")
        error_count == 0 || error("*** SELF-TEST FAILED: $(error_count) mismatches ***")
        println("Self-test passed.")
    end

    if output_kernel
        ptx = read("output/$(name)_$setup.ptx", String)
        ptx = replace(ptx, r".extern .func gpu_([^;]*);"s => s".func gpu_\1.noreturn\n{\n\ttrap;\n}")
        ptx = replace(ptx, r".extern .func julia_AssertionError_([^;]*);"s => s".func julia_AssertionError_\1.noreturn\n{\n\ttrap;\n}")
        open("output/$(name)_$setup.ptx", "w") do fh
            return write(fh, ptx)
        end
        open("output/$(name)_$setup.sass", "w") do fh
            CUDA.code_sass(fh, xpose_kernel, Tuple{Int32, Int32, Int32, Int32,
                                                       CuDeviceVector{Int4x8,1},
                                                       CuDeviceVector{Int4x8,1},
                                                       CuDeviceVector{Int32,1},
                                                       CuDeviceVector{Int32,1}};
                           cap=compute_capability, ptx=ptx_compat,
                           minthreads=(num_threads, num_warps),
                           blocks_per_sm=num_blocks_per_sm)
        end
        kernel_symbol = match(r"\s\.globl\s+(\S+)"m, ptx).captures[1]
        if Fin == 1
            Ein_indices = "C, E, Tlo16384, F, Thi16384"
            Ein_shape = "$C, $(D*P), T16384, F, T ÷ T16384"
            Ein_strides = "1, $C, $(C*D*P), $(C*D*P*T16384), $(C*D*P*T16384*F)"
        else
            Ein_indices = "C, E, Flo$Fin, Tlo16384, Fhi$Fin, Thi16384"
            Ein_shape = "$C, $(D*P), $Fin, $T16384, $(F ÷ Fin), $(T ÷ T16384)"
            Ein_strides = "1, $C, $(C*D*P), $(C*D*P*Fin), $(C*D*P*Fin*T16384), $(C*D*P*F*T16384)"
        end
        open("output/$(name)_$setup.yaml", "w") do fh
            return print(
                fh,
                """
        --- !<tag:chord-observatory.ca/x-engine/kernel-description-1.0.0>
        kernel-description:
          name: "$name"
          description: "transpose kernel"
          design-parameters:
            number-of-complex-components: $C
            number-of-dishes: $D
            number-of-frequencies: $F
            number-of-polarizations: $P
            number-of-timesamples: $T
          compile-parameters:
            minthreads: [$num_threads, $num_warps]
            blocks_per_sm: $num_blocks_per_sm
          call-parameters:
            threads: [$num_threads, $num_warps]
            blocks: [$num_blocks]
            shmem_bytes: $shmem_bytes
          kernel-symbol: "$kernel_symbol"
          kernel-arguments:
            - name: "Tinmin"
              intent: in
              type: Int32
            - name: "Tinmax"
              intent: in
              type: Int32
            - name: "Tmin"
              intent: in
              type: Int32
            - name: "Tmax"
              intent: in
              type: Int32
            - name: "Ein"
              intent: in
              type: Int4
              indices: [$Ein_indices]
              shape: [$Ein_shape]
              strides: [$Ein_strides]
            - name: "E"
              intent: out
              type: Int4
              indices: [C, D, P, F, T]
              shape: [$C, $D, $P, $F, $T]
              strides: [1, $C, $(C*D), $(C*D*P), $(C*D*P*F)]
            - name: "scatter_indices"
              intent: in
              type: Int32
              indices: [D, P]
              shape: [$D, $P]
              strides: [1, $D]
            - name: "info"
              intent: out
              type: Int32
              indices: [thread, warp, block]
              shapes: [$num_threads, $num_warps, $num_blocks]
              strides: [1, $num_threads, $(num_threads*num_warps)]
        ...
        """,
            )
        end
        cxx = read("kernels/xpose2048_template.cxx", String)
        cxx = Mustache.render(
            cxx,
            Dict(
                "kernel_name" => "$(Name)_$setup",
                "cuda_arch" => cuda_arch,
                "kernel_design_parameters" => [
                    Dict("type" => "int", "name" => "cuda_number_of_complex_components", "value" => "$C"),
                    Dict("type" => "int", "name" => "cuda_number_of_dishes", "value" => "$D"),
                    Dict("type" => "int", "name" => "cuda_number_of_frequencies", "value" => "$F"),
                    Dict("type" => "int", "name" => "cuda_number_of_polarizations", "value" => "$P"),
                    Dict("type" => "int", "name" => "cuda_max_number_of_timesamples", "value" => "$T"),
                    Dict("type" => "int", "name" => "cuda_granularity_number_of_timesamples", "value" => "$T16384"),
                ],
                "minthreads" => num_threads * num_warps,
                "num_blocks_per_sm" => num_blocks_per_sm,
                "num_threads" => num_threads,
                "num_warps" => num_warps,
                "num_blocks" => num_blocks,
                "shmem_bytes" => shmem_bytes,
                "kernel_symbol" => kernel_symbol,
                "kernel_arguments" => [
                    Dict(
                        "name" => "Tin_min",
                        "quantity_name" => "Tin_min",
                        "kotekan_name" => "Tin_min",
                        "type" => "int32",
                        "isoutput" => false,
                        "hasbuffer" => false,
                        "hasringbuffer" => false,
                        "isscalar" => true,
                    ),
                    Dict(
                        "name" => "Tin_max",
                        "quantity_name" => "Tin_max",
                        "kotekan_name" => "Tin_max",
                        "type" => "int32",
                        "isoutput" => false,
                        "hasbuffer" => false,
                        "hasringbuffer" => false,
                        "isscalar" => true,
                    ),
                    Dict(
                        "name" => "T_min",
                        "quantity_name" => "T_min",
                        "kotekan_name" => "T_min",
                        "type" => "int32",
                        "isoutput" => false,
                        "hasbuffer" => false,
                        "hasringbuffer" => false,
                        "isscalar" => true,
                    ),
                    Dict(
                        "name" => "T_max",
                        "quantity_name" => "T_max",
                        "kotekan_name" => "T_max",
                        "type" => "int32",
                        "isoutput" => false,
                        "hasbuffer" => false,
                        "hasringbuffer" => false,
                        "isscalar" => true,
                    ),
                    Dict(
                        "name" => "Ein",
                        "quantity_name" => "E",
                        "kotekan_name" => "input_voltage_name",
                        "type" => "int4x2_swapped_withoffset",
                        "axes" => if Fin == 1
                            [
                                Dict("label" => "E", "length" => D * P, "dimscalings" => 1),
                                Dict("label" => "Tlo16384", "length" => T16384, "dimscalings" => 1),
                                Dict("label" => "F", "length" => F, "dimscalings" => 1),
                                Dict("label" => "Thi16384", "length" => T ÷ T16384, "dimscalings" => 16384),
                            ]
                        else
                            # Must match the ring buffer metadata set by `cudaCopyNToRingbuffer`
                            [
                                Dict("label" => "E", "length" => D * P, "dimscalings" => 1),
                                Dict("label" => "Flo$Fin", "length" => Fin, "dimscalings" => 1),
                                Dict("label" => "Tlo16384", "length" => T16384, "dimscalings" => 1),
                                Dict("label" => "Fhi$Fin", "length" => F ÷ Fin, "dimscalings" => 1),
                                Dict("label" => "Thi16384", "length" => T ÷ T16384, "dimscalings" => 16384),
                            ]
                        end,
                        "isoutput" => false,
                        "hasbuffer" => true,
                        "hasringbuffer" => true,
                    ),
                    Dict(
                        "name" => "E",
                        "quantity_name" => "E",
                        "kotekan_name" => "output_voltage_name",
                        "type" => "int4x2_swapped_withoffset",
                        "axes" => [
                            Dict("label" => "D", "length" => D, "dimscalings" => 1),
                            Dict("label" => "P", "length" => P, "dimscalings" => 1),
                            Dict("label" => "F", "length" => F, "dimscalings" => 1),
                            Dict("label" => "T", "length" => T, "dimscalings" => 1),
                        ],
                        "isoutput" => true,
                        "hasbuffer" => true,
                        "hasringbuffer" => true,
                    ),
                    Dict(
                        "name" => "scatter_indices",
                        "quantity_name" => "scatter_indices",
                        "kotekan_name" => "scatter_indices_name",
                        "type" => "int32",
                        "axes" => [
                            Dict("label" => "D", "length" => D, "dimscalings" => 1),
                            Dict("label" => "P", "length" => P, "dimscalings" => 1),
                        ],
                        "isoutput" => false,
                        "hasbuffer" => true,
                        "do_once" => true,
                    ),
                    Dict(
                        "name" => "info",
                        "kotekan_name" => "gpu_mem_info",
                        "type" => "int32",
                        "axes" => [
                            Dict("label" => "thread", "length" => num_threads, "dimscalings" => 1),
                            Dict("label" => "warp", "length" => num_warps, "dimscalings" => 1),
                            Dict("label" => "block", "length" => num_blocks, "dimscalings" => 1),
                        ],
                        "isoutput" => true,
                        "hasbuffer" => false,
                    ),
                ],
            ),
        )
        write("output/$(name)_$setup.cxx", cxx)
    end

    println("Done.")
    return nothing
end

if CUDA.functional()
    # Output kernel
    open("output/$(name)_$setup.ptx", "w") do fh
        redirect_stdout(fh) do
            println("R\"===(")
            @device_code_ptx main(; compile_only=true)
            println(")===\"")
        end
    end
    # This call needs to happen after generating PTX code since it
    # modifies the generated PTX code
    main(; output_kernel=true)

    # Self-test (checks the transpose against a CPU reference permutation)
    main(; run_selftest=true)

    # # Run benchmark
    # main(; nruns=10000)

    # # Regular run, also for profiling
    # main()
end
