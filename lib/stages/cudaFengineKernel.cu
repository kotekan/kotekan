// CUDA F-engine kernels (Jetson Orin Nano), see cudaFengineKernel.hpp. Ported from robot_arms test8/cuda_fengine.cu
// (J1: 2100-2566 MS/s per pol at N = 256..16384, int4 within 1 of round(gain x float64)), plus the PFB history
// across frames.
#include "cudaFengineKernel.hpp"

#include <cuda_runtime.h>
#include <cufft.h>

#include <algorithm> // for min
#include <cstdio>    // for snprintf
#include <stdexcept> // for runtime_error
#include <string>    // for string, to_string
#include <vector>    // for vector

namespace cudaFengineKernel {

#define CUCHK(x)                                                                                   \
    do {                                                                                           \
        cudaError_t e_ = (x);                                                                      \
        if (e_ != cudaSuccess)                                                                     \
            throw std::runtime_error(std::string("cudaFengine: ") + cudaGetErrorString(e_) + " in " #x); \
    } while (0)
#define CFCHK(x)                                                                                   \
    do {                                                                                           \
        cufftResult e_ = (x);                                                                      \
        if (e_ != CUFFT_SUCCESS)                                                                   \
            throw std::runtime_error("cudaFengine: cuFFT error " + std::to_string((int)e_) + " in " #x); \
    } while (0)

constexpr int FM = 4; // output blocks per fold thread (register blocking)

// Byte offset of payload byte o of a frame in the line layout (LSH = log2(LP); 0 = contiguous).
__device__ __forceinline__ size_t line_offset(size_t o, int LSH, int S) {
    return LSH ? (o >> LSH) * S + 8 + (o & ((size_t(1) << LSH) - 1)) : o;
}

// 4 consecutive time samples x 2 polarizations = 8 bytes (x0 y0 x1 y1 x2 y2 x3 y3) of block blk as floats. Blocks
// -(P-1)..-1 come from the history (contiguous [P-1][N][2]) or are zero; blocks >= B are zero.
// 8 bytes at an 8-byte-aligned payload offset never straddle a line (LP is a power of two >= 8).
__device__ __forceinline__ void ld2(const uint8_t* __restrict__ x, const uint8_t* __restrict__ hist, int P,
                                    int blk, int B, int n, int N, int LSH, int S, float v[8]) {
    const uint8_t* src = nullptr;
    size_t o = 0;
    if (blk >= 0 && blk < B) {
        src = x;
        o = line_offset(((size_t)blk * N + n) * 2, LSH, S);
    } else if (blk < 0 && hist) {
        src = hist;
        o = ((size_t)(blk + P - 1) * N + n) * 2;
    }
    if (!src) {
#pragma unroll
        for (int i = 0; i < 8; i++)
            v[i] = 0.f;
        return;
    }
    uint2 u = *(const uint2*)(src + o);
    u.x ^= 0x80808080u; // offset binary -> two's complement
    u.y ^= 0x80808080u;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        v[i] = (float)(int8_t)(u.x >> (8 * i));
        v[4 + i] = (float)(int8_t)(u.y >> (8 * i));
    }
}

// 4 consecutive p per thread, both polarizations, FM consecutive output blocks per thread; grid-stride over block
// groups in y. out [B][2][N] float.
__global__ void fold(const uint8_t* __restrict__ x, const uint8_t* __restrict__ hist, const float* __restrict__ h,
                     float* __restrict__ out, int N, int P, float scale, int B, int LSH, int S) {
    const int p = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (p >= N)
        return;
    for (int b0 = blockIdx.y * FM; b0 < B; b0 += gridDim.y * FM) {
        const int base = b0 - P + 1;
        float acc[FM][8], win[FM][8];
#pragma unroll
        for (int m = 0; m < FM; m++) {
#pragma unroll
            for (int i = 0; i < 8; i++)
                acc[m][i] = 0.f;
            ld2(x, hist, P, base + m, B, p, N, LSH, S, win[m]);
        }
        for (int q = 0; q < P; q++) {
            const float4 w4 = *(const float4*)(h + (size_t)q * N + p);
            const float w[8] = {w4.x, w4.x, w4.y, w4.y, w4.z, w4.z, w4.w, w4.w};
#pragma unroll
            for (int m = 0; m < FM; m++) {
#pragma unroll
                for (int i = 0; i < 8; i++)
                    acc[m][i] += w[i] * win[m][i];
            }
#pragma unroll
            for (int m = 0; m < FM - 1; m++) {
#pragma unroll
                for (int i = 0; i < 8; i++)
                    win[m][i] = win[m + 1][i];
            }
            ld2(x, hist, P, base + q + FM, B, p, N, LSH, S, win[FM - 1]);
        }
#pragma unroll
        for (int m = 0; m < FM; m++)
            if (b0 + m < B) {
                const float* a = acc[m];
                *(float4*)(out + (size_t)(b0 + m) * 2 * N + p) =
                    make_float4(a[0] * scale, a[2] * scale, a[4] * scale, a[6] * scale);
                *(float4*)(out + ((size_t)(b0 + m) * 2 + 1) * N + p) =
                    make_float4(a[1] * scale, a[3] * scale, a[5] * scale, a[7] * scale);
            }
    }
}

// spec cfloat [B][2][N/2+1] -> out [B][N/2][2] bytes; grid-stride over blocks in y.
__global__ void quant(const float2* __restrict__ spec, const float* __restrict__ gain, uint8_t* __restrict__ out,
                      int M, int B, int KOFF) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= M)
        return;
    const int k = j + KOFF;
    const float g0 = gain[j * 2], g1 = gain[j * 2 + 1];
    for (int b = blockIdx.y; b < B; b += gridDim.y) {
        uint8_t o[2];
#pragma unroll
        for (int pol = 0; pol < 2; pol++) {
            const float2 v = spec[((size_t)b * 2 + pol) * (M + 1) + k];
            const float g = pol ? g1 : g0;
            const float r = fminf(fmaxf(rintf(v.x * g), -7.f), 7.f), i = fminf(fmaxf(rintf(v.y * g), -7.f), 7.f);
            o[pol] = (uint8_t)((((int)r + 8) << 4) | ((int)i + 8));
        }
        *(uchar2*)(out + ((size_t)b * M + j) * 2) = make_uchar2(o[0], o[1]);
    }
}

// Payload bytes [a, a + 8n) of a frame (line layout) -> dst, contiguous; 8 bytes per thread.
__global__ void gather_payload(const uint8_t* __restrict__ x, size_t a, size_t n, uint8_t* __restrict__ dst,
                               int LSH, int S) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        *(uint2*)(dst + 8 * i) = *(const uint2*)(x + line_offset(a + 8 * i, LSH, S));
}

struct Engine {
    EngineParams p;
    int M, LSH, KOFF;
    cudaStream_t st;
    float *proto = nullptr, *gain = nullptr, *fold = nullptr;
    cufftComplex* spec = nullptr;
    uint8_t* hist = nullptr; ///< previous frame's last P-1 blocks, contiguous [P-1][N][2]
    cufftHandle plan = 0;
    bool have_plan = false;
    dim3 gf, gq, gh;
    int tf, tq, th;
    std::string desc;
};

void* engine_init(const EngineParams& p) {
    Engine* e = new Engine();
    try {
        e->p = p;
        e->st = (cudaStream_t)p.stream;
        const int N = p.N, M = N / 2;
        e->M = M;
        e->KOFF = p.zone % 2; // odd zone: drop r2c bin 0 (ADC DC); even zone: drop modulated bin N/2 (ADC DC)
        e->LSH = 0;
        if (p.LP) {
            while ((1 << e->LSH) < p.LP)
                e->LSH++;
            if ((1 << e->LSH) != p.LP || p.LP < 8 || p.S < p.LP + 8 || p.S % 8)
                throw std::runtime_error("cudaFengine: bad line layout");
        }
        std::vector<float> h(p.proto, p.proto + (size_t)N * p.P);
        if (p.zone % 2 == 0) // (-1)^n folded into the prototype: un-inverted spectrum in even zones
            for (size_t i = 1; i < h.size(); i += 2)
                h[i] = -h[i];
        CUCHK(cudaMalloc(&e->proto, h.size() * sizeof(float)));
        CUCHK(cudaMemcpy(e->proto, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUCHK(cudaMalloc(&e->gain, (size_t)M * 2 * sizeof(float)));
        CUCHK(cudaMemcpy(e->gain, p.gain, (size_t)M * 2 * sizeof(float), cudaMemcpyHostToDevice));
        CUCHK(cudaMalloc(&e->fold, (size_t)p.B * 2 * N * sizeof(float)));
        CUCHK(cudaMalloc(&e->spec, (size_t)p.B * 2 * (M + 1) * sizeof(cufftComplex)));
        if (p.P > 1)
            CUCHK(cudaMalloc(&e->hist, (size_t)(p.P - 1) * N * 2));
        int n[1] = {N};
        CFCHK(cufftPlanMany(&e->plan, 1, n, nullptr, 1, N, nullptr, 1, M + 1, CUFFT_R2C, 2 * p.B));
        e->have_plan = true;
        CFCHK(cufftSetStream(e->plan, e->st));
        e->tf = std::min(256, N / 4);
        e->gf = dim3((N / 4 + e->tf - 1) / e->tf, std::min((p.B + FM - 1) / FM, 65535));
        e->tq = std::min(256, M);
        e->gq = dim3((M + e->tq - 1) / e->tq, std::min(p.B, 65535));
        e->th = 256;
        e->gh = dim3(std::max(1, std::min(1024, (int)(((size_t)(p.P - 1) * N * 2 / 8 + 255) / 256))));
        char buf[256];
        snprintf(buf, sizeof buf,
                 "fold %d threads x %d blocks per thread, cuFFT R2C batch %d, quantize %d threads, history %s",
                 e->tf, FM, 2 * p.B, e->tq, p.P > 1 ? "on the GPU" : "none (1 tap)");
        e->desc = buf;
    } catch (...) {
        engine_free(e);
        throw;
    }
    return e;
}

void engine_run(void* ev, const uint8_t* x, uint8_t* out, bool use_hist) {
    Engine* e = (Engine*)ev;
    const EngineParams& p = e->p;
    const float scale = 1.0f / e->M;
    fold<<<e->gf, e->tf, 0, e->st>>>(x, use_hist ? e->hist : nullptr, e->proto, e->fold, p.N, p.P, scale, p.B,
                                      e->LSH, p.S);
    CUCHK(cudaGetLastError());
    CFCHK(cufftExecR2C(e->plan, e->fold, e->spec));
    quant<<<e->gq, e->tq, 0, e->st>>>((const float2*)e->spec, e->gain, out, e->M, p.B, e->KOFF);
    CUCHK(cudaGetLastError());
    if (p.P > 1) { // this frame's last P-1 blocks become the next frame's history (after the fold read the old)
        const size_t hb = (size_t)(p.P - 1) * p.N * 2, fb = (size_t)p.B * p.N * 2;
        gather_payload<<<e->gh, e->th, 0, e->st>>>(x, fb - hb, hb / 8, e->hist, e->LSH, p.S);
        CUCHK(cudaGetLastError());
    }
}

const char* engine_describe(void* ev) {
    return ((Engine*)ev)->desc.c_str();
}

void engine_free(void* ev) {
    Engine* e = (Engine*)ev;
    if (!e)
        return;
    if (e->have_plan)
        cufftDestroy(e->plan);
    for (void* m : {(void*)e->proto, (void*)e->gain, (void*)e->fold, (void*)e->spec, (void*)e->hist})
        if (m)
            cudaFree(m);
    delete e;
}

} // namespace cudaFengineKernel
