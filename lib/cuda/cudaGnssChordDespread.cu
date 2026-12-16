#include "cudaGnssChordDespread.hpp"
#include "cudaGnssReplicaDevice.cuh"

#include <cuda_runtime.h>
#include <math.h>

// The synthesis kernel is the fused kernel's replica path (cudaGnssDespreadKernel.cu) without the
// data load and MAC, and the correlation kernel is that MAC with an element axis added and a
// float accumulator. cudaGnssDespreadTest requires the split's replicas and energies to match
// the fused kernel's exactly, so keep the synthesis arithmetic textually the same.

namespace {

using gnss_cuda::cmulf;

/// grid.x = job (PRN), grid.y = covering channel, block.x = hop lane (grid-stride), as in
/// gnss_despread_kernel, so the per-hop arithmetic is identical.
///
/// MAXT is the block width this instantiation is compiled for, via __launch_bounds__. Registers
/// cap the width (without the bound the gather's register use rules out a 1024-thread block),
/// and the width sets the DRAM traffic (see WAVE_THREADS), so the bound lets ptxas trade
/// registers for width. The 512 and 1024 instantiations both exist; launch_waveform takes the
/// wider one when the driver reports that it can launch.
/// PHI = __half2 reads fp16 tables.
/// ROT: the E and L rows are the prompt rotated by -+rot[b][ci] radians per channel instead of
/// their own chip walks (see launch_waveform), and their energy rows equal the prompt's. With
/// p.rot_prompt_only the E and L rows are not written.
/// IMAGE_A false skips the zero phiA of I/Q input (DespreadParams::complex_input).
/// DATA (with ROT): also the data component's prompt, from @p code2 at @p jobs2's code offset
/// and length, gathered in the same chip walk (chip_gather3); @p wave2 and @p energy2 are laid
/// out as @p wave and @p energy, and only their prompt rows are synthesised.
/// A job's streamed data signs (DespreadJob::nav) multiply each hop's carrier phasor, a masked
/// symbol's (0) zeroing it; not with DATA, whose pair carries no data signs.
template<int MAXT, class PHI = float2, bool ROT = false, bool IMAGE_A = true, bool DATA = false>
__global__ __launch_bounds__(MAXT) void gnss_waveform_kernel(
    const int8_t* __restrict__ code, const gnss_cuda::DespreadJob* __restrict__ jobs,
    gnss_cuda::DespreadParams p,
    const float* __restrict__ rot, // ROT only: [n_job][nchan]
    float2* __restrict__ wave,     // [3*n_job][nchan][n_hops]
    double* __restrict__ energy,   // [4*n_job][nchan]
    const int8_t* __restrict__ code2, const gnss_cuda::DespreadJob* __restrict__ jobs2,
    float2* __restrict__ wave2, double* __restrict__ energy2) {
    static_assert(!DATA || ROT, "the data prompt rides the prompt-only walk");
    const int b = blockIdx.x;
    const int ci = blockIdx.y;
    const int m = threadIdx.x;
    const int n_chan = gridDim.y;
    const gnss_cuda::DespreadJob job = jobs[b];

    double e[4] = {0.0, 0.0, 0.0, 0.0}; // E, P, L, P_HEAD
    const bool covered = (job.chan_mask >> ci) & 1ULL;
    double e2[2] = {0.0, 0.0}; // DATA: P, P_HEAD
    const int off2 = DATA ? jobs2[b].code_offset : 0;
    const int len2 = DATA ? jobs2[b].code_len : 1;
    const int m_head2 = DATA ? jobs2[b].m_head : 0;

    // Hoisted as in the fused kernel: invariant across hops and trials.
    const int ks = (int)job.inv_cps;
    const float kf = (float)(job.inv_cps - ks);
    const float inv_cps = (float)job.inv_cps;
    const PHI* phiA = (const PHI*)job.phiA + (size_t)ci * (p.Lf + 1);
    const PHI* phiB = (const PHI*)job.phiB + (size_t)ci * (p.Lf + 1);
    __shared__ gnss_cuda::HopPhase sh_hp;
    if (m == 0)
        sh_hp = gnss_cuda::hop_phase_setup(job, p.fft_len, p.n_hops);
    __syncthreads();
    const gnss_cuda::HopPhase hp = sh_hp;
    float2 rotE = make_float2(1.f, 0.f), rotL = rotE;
    if (ROT) {
        float sr, cr;
        sincosf(rot[(size_t)b * n_chan + ci], &sr, &cr);
        rotE = make_float2(cr, sr);
        rotL = make_float2(cr, -sr);
    }
    const size_t row_stride = (size_t)n_chan * p.n_hops; // wave rows E, P, L

    for (int mh = m; mh < p.n_hops; mh += blockDim.x) {
        // An uncovered channel still writes zero replica rows: launch_correlate_nm reads every
        // channel's rows, and zero is the correct replica for a channel this PRN does not occupy.
        if (!covered) {
#pragma unroll
            for (int t = 0; t < 3; ++t) {
                wave[((size_t)(3 * b + t) * n_chan + ci) * p.n_hops + mh] = make_float2(0.f, 0.f);
                if (DATA)
                    wave2[((size_t)(3 * b + t) * n_chan + ci) * p.n_hops + mh] =
                        make_float2(0.f, 0.f);
            }
            continue;
        }

        // Code and carrier phase both come from host references at p.n0 (job.cp_ref and
        // job.ang0, reduced in long double), so the per-sample rates multiply only the
        // intra-record hop count. Taken from the absolute sample instead (n ~ 2e15 after days of
        // uptime), n*cps reaches ~6e12 chips, where a double's ULP is ~1e-3 chips, and wc*n lands
        // where the ULP is ~1 rad. The carrier error is constant within a record but changes
        // whenever the Doppler is re-propagated, and per-record constants are what the
        // cross-record estimators (deep fold, ADR, spectrum window sum) integrate.
        int chip0[3];
        float phi[3];
        float2 pa = gnss_cuda::hop_phase < ROT ? 1 : 3 > (hp, mh, chip0, phi);
        if (!DATA && job.nav_n > 0) {
            int k = 0;
            while (k < job.nav_n - 1 && mh >= job.nav_edge[k])
                ++k;
            // A masked symbol (0) zeroes the hop's replica: no trial correlates it and it adds
            // no replica energy.
            if (job.nav[k] < 0)
                pa = make_float2(-pa.x, -pa.y);
            else if (job.nav[k] == 0)
                pa = make_float2(0.f, 0.f);
            if (job.csk[k] != 0) {
#pragma unroll
                for (int u = 0; u < (ROT ? 1 : 3); ++u) {
                    chip0[u] += job.csk[k];
                    chip0[u] -= chip0[u] >= job.code_len ? job.code_len : 0;
                }
            }
        }
        const float2 pb = make_float2(pa.x, -pa.y);
        const bool in_head = (mh < job.m_head);

        if (ROT) {
            // The prompt's walk alone, the same arithmetic as trial 0 below; E and L are its
            // per-channel rotations.
            float2 sA[1], sB[1], sA2, sB2;
            gnss_cuda::chip_gather3<PHI, 1, IMAGE_A, DATA>(
                inv_cps, job.code_offset, job.code_len, job.n_chips, job.d_first, p.Lf, code, phiA,
                phiB, ks, kf, chip0, phi, sA, sB, code2, off2, len2, &sA2, &sB2);
            const float2 t1 = cmulf(pa, sA[0]);
            const float2 t2 = cmulf(pb, sB[0]);
            const float2 r = make_float2(0.5f * (t1.x + t2.x), 0.5f * (t1.y + t2.y));
            const size_t o = ((size_t)(3 * b) * n_chan + ci) * p.n_hops + mh;
            wave[o + row_stride] = r;
            if (!p.rot_prompt_only) {
                wave[o] = cmulf(r, rotE);
                wave[o + 2 * row_stride] = cmulf(r, rotL);
            }
            const double ee = (double)(r.x * r.x + r.y * r.y);
            e[1] += ee;
            if (in_head)
                e[3] += ee;
            if (DATA) {
                const float2 u1 = cmulf(pa, sA2);
                const float2 u2 = cmulf(pb, sB2);
                const float2 r2 = make_float2(0.5f * (u1.x + u2.x), 0.5f * (u1.y + u2.y));
                wave2[o + row_stride] = r2;
                const double ee2 = (double)(r2.x * r2.x + r2.y * r2.y);
                e2[0] += ee2;
                if (mh < m_head2)
                    e2[1] += ee2;
            }
            continue;
        }

        // Trial order {P, E, L}, as in the fused kernel, so the arithmetic matches: the same
        // three code phases in the same order, one walk of the chip loop.
        float2 sA[3], sB[3];
        gnss_cuda::chip_gather3<PHI, 3, IMAGE_A>(inv_cps, job.code_offset, job.code_len,
                                                 job.n_chips, job.d_first, p.Lf, code, phiA, phiB,
                                                 ks, kf, chip0, phi, sA, sB);
#pragma unroll
        for (int tt = 0; tt < 3; ++tt) {
            const int t = (tt == 0) ? 1 : (tt == 1) ? 0 : 2;
            const float2 t1 = cmulf(pa, sA[tt]);
            const float2 t2 = cmulf(pb, sB[tt]);
            const float2 r = make_float2(0.5f * (t1.x + t2.x), 0.5f * (t1.y + t2.y));
            wave[((size_t)(3 * b + t) * n_chan + ci) * p.n_hops + mh] = r;

            const double ee = (double)(r.x * r.x + r.y * r.y);
            e[t] += ee;
            if (t == 1 && in_head)
                e[3] += ee;
        }
    }

    // Block reduction over hop lanes, one row at a time, as in the fused kernel. The tree halves
    // blockDim.x, so the width must be a power of two. sh_e is 8 KB at MAXT = 1024; registers,
    // not shared memory, limit occupancy.
    if (ROT) { // a rotation keeps the energy: the E and L rows reduce to the prompt's sum
        e[0] = e[1];
        e[2] = e[1];
    }
    __shared__ double sh_e[MAXT];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j == 3 && job.m_head == 0) {
            if (m == 0)
                energy[(size_t)(4 * b + 3) * n_chan + ci] = 0.0;
            break;
        }
        __syncthreads();
        sh_e[m] = e[j];
        __syncthreads();
        for (int off = blockDim.x / 2; off > 0; off >>= 1) {
            if (m < off)
                sh_e[m] += sh_e[m + off];
            __syncthreads();
        }
        if (m == 0)
            energy[(size_t)(4 * b + j) * n_chan + ci] = sh_e[0];
    }
    if (!DATA)
        return;
    // The data prompt's energy, as the prompt's above: E and L rows equal P's.
    for (int j = 0; j < 2; ++j) {
        if (j == 1 && m_head2 == 0) {
            if (m == 0)
                energy2[(size_t)(4 * b + 3) * n_chan + ci] = 0.0;
            break;
        }
        __syncthreads();
        sh_e[m] = e2[j];
        __syncthreads();
        for (int off = blockDim.x / 2; off > 0; off >>= 1) {
            if (m < off)
                sh_e[m] += sh_e[m + off];
            __syncthreads();
        }
        if (m == 0) {
            if (j == 1)
                energy2[(size_t)(4 * b + 3) * n_chan + ci] = sh_e[0];
            else
                for (int t = 0; t < 3; ++t)
                    energy2[(size_t)(4 * b + t) * n_chan + ci] = sh_e[0];
        }
    }
}

/// grid.x = job (PRN), grid.y = covering channel.
/// block.x = element lane (coalesced over the frame's fastest axis),
/// block.y = hop lane (reduced in shared memory at the end).
/// Accumulates in float: double runs at 1/64 of the float rate on some GPUs (GB10), and the
/// sums here are of 4+4b data over one record.
/// ROT: only P and P_HEAD are correlated; E and L are the prompt's sum rotated by
/// exp(-+i rot[b][ci]) (see launch_correlate_nm), and the wave's E and L rows are not read.
template<bool ROT>
__global__ void gnss_correlate_nm_kernel(const unsigned char* __restrict__ data,
                                         const float* __restrict__ chan_scale,
                                         const int* __restrict__ chan_ids,
                                         const float2* __restrict__ wave, // [3*n_job][nchan][hops]
                                         const gnss_cuda::DespreadJob* __restrict__ jobs,
                                         const float* __restrict__ rot, // ROT only: [n_job][nchan]
                                         gnss_cuda::DespreadParams p, int n_elem, int elem_stride,
                                         int frame_chan_stride,
                                         double2* __restrict__ corr) { // [4*n_job][nchan][n_elem]
    const int b = blockIdx.x;
    const int ci = blockIdx.y;
    const int n_chan = gridDim.y;
    const int fc = chan_ids[ci];
    const float scale = chan_scale[ci];
    // The only job field needed; everything else is already in `wave`.
    const int m_head = jobs[b].m_head;
    float sr = 0.f, cr = 1.f;
    if (ROT)
        sincosf(rot[(size_t)b * n_chan + ci], &sr, &cr);

    extern __shared__ float2 sh[]; // [blockDim.x * blockDim.y]

    // Round the element loop up to whole blockDim.x passes and predicate the memory accesses:
    // the reduction below calls __syncthreads(), so every thread must run the same number of
    // iterations, and n_elem is not a multiple of the block width in general.
    const int e_end = ((n_elem + blockDim.x - 1) / blockDim.x) * blockDim.x;

    for (int e0 = threadIdx.x; e0 < e_end; e0 += blockDim.x) {
        const bool active = (e0 < n_elem);
        float2 acc[4] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};

        for (int mh = threadIdx.y; mh < p.n_hops; mh += blockDim.y) {
            // Coalesced across threadIdx.x: consecutive elements are adjacent bytes.
            float2 dd =
                active ? gnss_cuda::unpack_44(
                             data[((size_t)mh * frame_chan_stride + fc) * elem_stride + e0], scale)
                       : make_float2(0.f, 0.f);
            // F-engine conjugation, except on a second-zone channel, whose data are already
            // the conjugate -- see DespreadParams::conj_data and conj_flip.
            if (p.conj_data ^ (int)((p.conj_flip >> ci) & 1ULL))
                dd.y = -dd.y;
            const bool in_head = (mh < m_head);

#pragma unroll
            for (int t = ROT ? 1 : 0; t < (ROT ? 2 : 3); ++t) {
                // Uniform across threadIdx.x, so a broadcast rather than a per-element load.
                const float2 r = wave[((size_t)(3 * b + t) * n_chan + ci) * p.n_hops + mh];
                const float re = dd.x * r.x + dd.y * r.y; // Re(d * conj(r))
                const float im = dd.y * r.x - dd.x * r.y; // Im(d * conj(r))
                acc[t].x += re;
                acc[t].y += im;
                if (t == 1 && in_head) {
                    acc[3].x += re;
                    acc[3].y += im;
                }
            }
        }

        // Reduce the hop lanes (threadIdx.y) for this element, one row at a time.
        const int slot = threadIdx.y * blockDim.x + threadIdx.x;
#pragma unroll
        for (int j = ROT ? 1 : 0; j < 4; j += ROT ? 2 : 1) {
            __syncthreads();
            sh[slot] = acc[j];
            __syncthreads();
            for (int off = blockDim.y / 2; off > 0; off >>= 1) {
                if (threadIdx.y < off) {
                    sh[slot].x += sh[slot + off * blockDim.x].x;
                    sh[slot].y += sh[slot + off * blockDim.x].y;
                }
                __syncthreads();
            }
            if (threadIdx.y == 0 && active) {
                const float2 s = sh[threadIdx.x];
                const size_t o = ((size_t)(4 * b + j) * n_chan + ci) * n_elem + e0;
                corr[o] = make_double2(s.x, s.y);
                if (ROT && j == 1) { // E = P exp(-i rot), L = P exp(+i rot)
                    const size_t row = (size_t)n_chan * n_elem;
                    corr[o - row] = make_double2(s.x * cr + s.y * sr, s.y * cr - s.x * sr);
                    corr[o + row] = make_double2(s.x * cr - s.y * sr, s.y * cr + s.x * sr);
                }
            }
        }
    }
}

// Clamp to each instantiation's maxThreadsPerBlock as the driver reports it: the ceiling
// depends on the architecture and on ptxas's register allocation, and exceeding it fails the
// launch ("too many resources requested") rather than degrading.
int block_ceiling(const void* fn) {
    cudaFuncAttributes at{};
    return cudaFuncGetAttributes(&at, fn) == cudaSuccess ? at.maxThreadsPerBlock : 256;
}

/// The data component's side of a paired launch (launch_waveform_pair); null pointers for one
/// chain.
struct WaveData {
    const int8_t* code = nullptr;
    const gnss_cuda::DespreadJob* jobs = nullptr;
    float2* wave = nullptr;
    double* energy = nullptr;
};

template<class PHI, bool ROT, bool IMAGE_A, bool DATA>
cudaError_t launch_waveform_t(const int8_t* code, const gnss_cuda::DespreadJob* jobs, dim3 grid,
                              int threads, const gnss_cuda::DespreadParams& p, const float* rot,
                              float2* wave, double* energy, const WaveData& w2,
                              cudaStream_t stream) {
    if (threads > 512) {
        static const int k10 =
            block_ceiling((const void*)gnss_waveform_kernel<1024, PHI, ROT, IMAGE_A, DATA>);
        if (threads <= k10) {
            gnss_waveform_kernel<1024, PHI, ROT, IMAGE_A, DATA><<<grid, threads, 0, stream>>>(
                code, jobs, p, rot, wave, energy, w2.code, w2.jobs, w2.wave, w2.energy);
            return cudaGetLastError();
        }
        threads = 512;
    }
    static const int k5 =
        block_ceiling((const void*)gnss_waveform_kernel<512, PHI, ROT, IMAGE_A, DATA>);
    if (threads > k5)
        threads = k5;
    gnss_waveform_kernel<512, PHI, ROT, IMAGE_A, DATA><<<grid, threads, 0, stream>>>(
        code, jobs, p, rot, wave, energy, w2.code, w2.jobs, w2.wave, w2.energy);
    return cudaGetLastError();
}

template<class PHI, bool IMAGE_A>
cudaError_t launch_waveform_r(const int8_t* code, const gnss_cuda::DespreadJob* jobs, dim3 grid,
                              int threads, const gnss_cuda::DespreadParams& p, const float* rot,
                              float2* wave, double* energy, const WaveData& w2,
                              cudaStream_t stream) {
    if (w2.code)
        return launch_waveform_t<PHI, true, IMAGE_A, true>(code, jobs, grid, threads, p, rot, wave,
                                                           energy, w2, stream);
    return rot ? launch_waveform_t<PHI, true, IMAGE_A, false>(code, jobs, grid, threads, p, rot,
                                                              wave, energy, w2, stream)
               : launch_waveform_t<PHI, false, IMAGE_A, false>(code, jobs, grid, threads, p, rot,
                                                               wave, energy, w2, stream);
}

template<bool IMAGE_A>
cudaError_t launch_waveform_a(const int8_t* code, const gnss_cuda::DespreadJob* jobs, dim3 grid,
                              int threads, const gnss_cuda::DespreadParams& p, const float* rot,
                              float2* wave, double* energy, const WaveData& w2,
                              cudaStream_t stream) {
    // p.phi_half selects the __half2 gather (despite job.phiA/phiB's float2 type); the tables
    // the jobs point at must already be half storage, which GnssCudaDespread::ensure_phi
    // guarantees.
    if (p.phi_half)
        return launch_waveform_r<__half2, IMAGE_A>(code, jobs, grid, threads, p, rot, wave, energy,
                                                   w2, stream);
    return launch_waveform_r<float2, IMAGE_A>(code, jobs, grid, threads, p, rot, wave, energy, w2,
                                              stream);
}

} // namespace

namespace gnss_cuda {

namespace {
cudaError_t launch_waveform_w(const int8_t* code, const DespreadJob* jobs, int n_job, int n_chan,
                              const DespreadParams& p, const float* rot, float2* wave,
                              double* energy, const WaveData& w2, cudaStream_t stream) {
    int threads = p.n_hops < WAVE_THREADS ? p.n_hops : WAVE_THREADS;
    // The shared reduction tree halves blockDim.x, so it must be a power of two.
    int pow2 = 1;
    while (pow2 * 2 <= threads)
        pow2 *= 2;
    threads = pow2;
    const dim3 grid(n_job, n_chan);
    return p.complex_input ? launch_waveform_a<false>(code, jobs, grid, threads, p, rot, wave,
                                                      energy, w2, stream)
                           : launch_waveform_a<true>(code, jobs, grid, threads, p, rot, wave,
                                                     energy, w2, stream);
}
} // namespace

cudaError_t launch_waveform(const int8_t* code, const DespreadJob* jobs, int n_job, int n_chan,
                            const DespreadParams& p, const float* rot, float2* wave, double* energy,
                            cudaStream_t stream) {
    return launch_waveform_w(code, jobs, n_job, n_chan, p, rot, wave, energy, WaveData{}, stream);
}

cudaError_t launch_waveform_pair(const int8_t* code, const DespreadJob* jobs, const int8_t* code2,
                                 const DespreadJob* jobs2, int n_job, int n_chan,
                                 const DespreadParams& p, const float* rot, float2* wave,
                                 double* energy, float2* wave2, double* energy2,
                                 cudaStream_t stream) {
    if (!rot || !p.rot_prompt_only || !code2 || !jobs2)
        return cudaErrorInvalidValue;
    return launch_waveform_w(code, jobs, n_job, n_chan, p, rot, wave, energy,
                             WaveData{code2, jobs2, wave2, energy2}, stream);
}

void phi_to_half(const float2* src, void* dst, size_t n) {
    // Here rather than in GnssCudaDespread.cpp so __half2 stays out of g++-compiled code.
    __half2* d = (__half2*)dst;
    for (size_t i = 0; i < n; ++i)
        d[i] = __floats2half2_rn(src[i].x, src[i].y);
}

cudaError_t launch_correlate_nm(const unsigned char* data, const float* chan_scale,
                                const int* chan_ids, const float2* wave, const DespreadJob* jobs,
                                const float* rot, int n_job, int n_chan, int n_elem,
                                int elem_stride, int frame_chan_stride, const DespreadParams& p,
                                double2* corr, cudaStream_t stream) {
    // Elements across x (coalescing), hops across y (parallelism): n_elem is small, so without
    // the hop lanes the launch would have too few threads to fill the device. blockDim.y is a
    // power of two for the reduction.
    int ex = n_elem < 32 ? n_elem : 32;
    int hy = 256 / ex;
    if (hy > p.n_hops)
        hy = p.n_hops;
    int pow2 = 1;
    while (pow2 * 2 <= hy)
        pow2 *= 2;
    hy = pow2 < 1 ? 1 : pow2;

    const dim3 block(ex, hy);
    const dim3 grid(n_job, n_chan);
    const size_t shmem = (size_t)ex * hy * sizeof(float2);
    if (rot)
        gnss_correlate_nm_kernel<true>
            <<<grid, block, shmem, stream>>>(data, chan_scale, chan_ids, wave, jobs, rot, p, n_elem,
                                             elem_stride, frame_chan_stride, corr);
    else
        gnss_correlate_nm_kernel<false>
            <<<grid, block, shmem, stream>>>(data, chan_scale, chan_ids, wave, jobs, rot, p, n_elem,
                                             elem_stride, frame_chan_stride, corr);
    return cudaGetLastError();
}

// ---------------------------------------------------------------------------------------------
// Path B: quantize the replicas into synthetic 4+4b N^2 stations.
// ---------------------------------------------------------------------------------------------

namespace {

/// One thread per (hop, covering channel, lane); consecutive threads take consecutive lanes, so
/// each (hop, channel) row of lanes is one coalesced store. lane = 4*prn_slot + trial
/// (E/P/L/P_HEAD) is fixed per slot, so the consumer's lane -> PRN map does not change as
/// satellites rise and set; slots without a live spec this record write 0x88 (0+0j). The
/// P_HEAD lane is the prompt gated to hops [0, m_head): the N^2 integrates over its whole time
/// axis, so a time-gated replica needs its own lane.
///
/// Scale: s = 7 / (3 * rms) per (lane, channel), rms = sqrt(energy row / n_hops). The P_HEAD
/// lane takes the P lane's scale (row 1): its samples are the prompt's, gated to the head hops,
/// so the path-B consumer's division by the prompt's scale returns the head itself, and the lane
/// clips no more often than the prompt's. The row is the slot's energy_scale row when that is
/// set, else this record's energy row, which hop 0's thread then sets it to (a thread reading it
/// meanwhile gets that value either way).
/// Values clamp to [-7,7]: -8 corrupts the whole N^2 launch (n2k's negate_4bit).
__global__ void gnss_pack44_kernel(
    const float2* __restrict__ wave, const double* __restrict__ energy,
    double* __restrict__ energy_scale, const gnss_cuda::DespreadJob* __restrict__ jobs,
    const int* __restrict__ slot2spec, int n_slot, int lanes_per_slot, int n_chan, int n_hops,
    const int* __restrict__ chan_map, int frame_chan_stride, int n_lanes, int lane_base,
    int lane_pitch, unsigned char* __restrict__ synth, unsigned long long conj_flip) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = idx % n_lanes;
    const int c = (idx / n_lanes) % n_chan;
    const int m = idx / (n_lanes * n_chan);
    if (m >= n_hops)
        return;

    unsigned char out = 0x88; // offset-encoded 0+0j
    const int slot = lane / lanes_per_slot, tl = lane - slot * lanes_per_slot;
    // The trial this lane carries: four lanes per slot are E/P/L/P_HEAD in lane order; two are
    // P/P_HEAD, the host forming E and L from P (gnss_gpu::lane_of_row is the inverse map).
    const int t = (lanes_per_slot == 4) ? tl : (tl == 0 ? 1 : 3);
    const int spec = (slot < n_slot) ? slot2spec[slot] : -1;
    if (spec >= 0) {
        double E = energy[(size_t)(4 * spec + t) * n_chan + c];
        if (energy_scale) {
            double* srow = energy_scale + (size_t)(4 * slot + t) * n_chan + c;
            if (!isnan(*srow))
                E = *srow;
            else if (m == 0)
                *srow = E;
        }
        if (t == 3) {
            // P_HEAD is quantised on P's scale: its samples are the prompt's.
            E = energy[(size_t)(4 * spec + 1) * n_chan + c];
            if (energy_scale) {
                const double eP = energy_scale[(size_t)(4 * slot + 1) * n_chan + c];
                if (!isnan(eP))
                    E = eP;
            }
        }
        const gnss_cuda::DespreadJob j = jobs[spec];
        const bool covered = (j.chan_mask >> c) & 1ULL;
        const bool live = (t != 3) || (m < j.m_head);
        if (covered && live) {
            const int wrow = (t == 3) ? 1 : t; // P_HEAD packs the prompt
            const float2 w = wave[((size_t)(3 * spec + wrow) * n_chan + c) * n_hops + m];
            const float rms = sqrtf((float)(E / n_hops));
            if (rms > 0.0f) {
                const float s = 7.0f / (3.0f * rms);
                int qr = __float2int_rn(s * w.x);
                // Conjugate the replica, not the data (see launch_pack44): the mixed tile
                // then equals the tracker's sum_t conj(D) conj(R) directly.
                // Except on a second-zone channel (bit c of conj_flip), whose data are already
                // the conjugate: its replica is packed as is, the tile is then the conjugate of
                // the tracker's sum, and assemble_epl conjugates it back (EplShape::conj_mask).
                int qi = __float2int_rn(((conj_flip >> c) & 1ULL) ? s * w.y : -s * w.y);
                qr = qr < -7 ? -7 : (qr > 7 ? 7 : qr);
                qi = qi < -7 ? -7 : (qi > 7 ? 7 : qi);
                out = (unsigned char)(((qr + 8) << 4) | ((qi + 8) & 0xf));
            }
        }
    }
    synth[((size_t)m * frame_chan_stride + chan_map[c]) * lane_pitch + lane_base + lane] = out;
}

} // namespace

cudaError_t launch_pack44(const float2* wave, const double* energy, double* energy_scale,
                          const DespreadJob* jobs, const int* slot2spec, int n_slot,
                          int lanes_per_slot, int n_chan, int n_hops, const int* chan_map,
                          int frame_chan_stride, int n_lanes, int lane_base, int lane_pitch,
                          unsigned char* synth, cudaStream_t stream, unsigned long long conj_flip) {
    if (lanes_per_slot != 4 && lanes_per_slot != 2)
        return cudaErrorInvalidValue;
    const long total = (long)n_hops * n_chan * n_lanes;
    const int threads = 256;
    const long blocks = (total + threads - 1) / threads;
    gnss_pack44_kernel<<<(unsigned)blocks, threads, 0, stream>>>(
        wave, energy, energy_scale, jobs, slot2spec, n_slot, lanes_per_slot, n_chan, n_hops,
        chan_map, frame_chan_stride, n_lanes, lane_base, lane_pitch, synth, conj_flip);
    return cudaGetLastError();
}

} // namespace gnss_cuda
