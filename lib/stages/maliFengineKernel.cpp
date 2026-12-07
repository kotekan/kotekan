/**
 * @file
 * @brief The Mali-G610 F-engine kernel behind @ref maliFengine (OpenCL). See maliFengineKernel.hpp.
 *
 * Ported from the Test 9 (AKO4ALL) winner, robot_arms test5/fengine_engine.cpp = ~/ako/mali_fengine
 * solution/engine.cpp at 07609cb. The OpenCL source (SRC) and the fused path's host setup are unchanged; the
 * VkFFT fallback path is removed (the fused kernel covers N = 256..16384), errors throw instead of exiting, and
 * the API sits in a namespace. Even and odd Nyquist zones verified against float64 numpy (2026-12-07).
 */
#include "maliFengineKernel.hpp"

#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <cstring>

#ifndef FMB
#define FMB 4
#endif
#define CK(x) do { cl_int e_ = (x); if (e_ != CL_SUCCESS) throw std::runtime_error("maliFengineKernel: OpenCL error " + std::to_string(e_) + " in " #x); } while (0)

namespace maliFengineKernel {

static const char* SRC = R"CL(
#ifdef cl_khr_subgroup_shuffle
#pragma OPENCL EXTENSION cl_khr_subgroup_shuffle : enable
#endif
#ifndef SGNXOR
#define SGNXOR 1
#endif
// 4 consecutive time samples x 2 polarizations = 8 bytes, as float8 (x0 y0 x1 y1 x2 y2 x3 y3), zero outside [0, B).
// 8 bytes at an 8-byte-aligned offset never straddle a line (LP is a power of two >= 8).
inline float8 ld2(__global const uchar* x, int blk, int B, int n) {
    if (blk < 0 || blk >= B) return (float8)(0.f);
    size_t o = ((size_t)blk * NN + n) * 2;               // payload byte offset of (time blk*N+n, pol 0)
#if LSH
    o = (o >> LSH) * STRIDE + 8 + (o & ((1 << LSH) - 1));
#endif
    uchar8 u = vload8(0, x + o);
#if SGNXOR
    return convert_float8(as_char8(as_uint2(u) ^ (uint2)(0x80808080u)));   // offset binary -> two's complement
#else
    return convert_float8(u) - 128.0f;
#endif
}
// 2 consecutive time samples x 2 polarizations = 4 bytes, as float4 (x0 y0 x1 y1), zero outside [0, B).
inline float4 ld1(__global const uchar* x, int blk, int B, int n) {
    if (blk < 0 || blk >= B) return (float4)(0.f);
    size_t o = ((size_t)blk * NN + n) * 2;
#if LSH
    o = (o >> LSH) * STRIDE + 8 + (o & ((1 << LSH) - 1));
#endif
    uchar4 u = vload4(0, x + o);
#if SGNXOR
    return convert_float4(as_char4(as_uint(u) ^ 0x80808080u));
#else
    return convert_float4(u) - 128.0f;
#endif
}
// Same 4 bytes from a 32-bit payload byte offset (caller checks the block range; o is a multiple of 4).
inline float4 ld1o(__global const uchar* x, uint o) {
#if LSH
    o = (o >> LSH) * STRIDE + 8 + (o & ((1u << LSH) - 1));
#endif
#if ALIGN4
    uint u = *(__global const uint*)(x + o);
#else
    uint u = as_uint(vload4(0, x + o));
#endif
#if SGNXOR
    return convert_float4(as_char4(u ^ 0x80808080u));
#else
    return convert_float4(as_uchar4(u)) - 128.0f;
#endif
}
#define WDUP(v4) ((float8)((v4).x, (v4).x, (v4).y, (v4).y, (v4).z, (v4).z, (v4).w, (v4).w))
// 4 consecutive p per work item, both polarizations, FM consecutive output blocks per work item (register blocking).
// global = (N/4, ceil(B/FM)); out [B][2][N]
__kernel void fold(__global const uchar* x, __global const float* h, __global float* out, int P, float scale, int B) {
    int p = get_global_id(0) * 4; int b0 = get_global_id(1) * FM;
    int base = b0 - P + 1;
    float8 acc[FM], win[FM];
    #pragma unroll
    for (int m = 0; m < FM; m++) { acc[m] = (float8)(0.f); win[m] = ld2(x, base + m, B, p); }
    for (int q = 0; q < P; q++) {
        float8 w = WDUP(vload4(0, h + q * NN + p));
        #pragma unroll
        for (int m = 0; m < FM; m++) acc[m] += w * win[m];
        #pragma unroll
        for (int m = 0; m < FM - 1; m++) win[m] = win[m + 1];
        win[FM - 1] = ld2(x, base + q + FM, B, p);
    }
    #pragma unroll
    for (int m = 0; m < FM; m++) if (b0 + m < B) {
        float8 a = acc[m] * scale;
        vstore4(a.even, 0, out + (size_t)(b0 + m) * 2 * NN + p); vstore4(a.odd, 0, out + ((size_t)(b0 + m) * 2 + 1) * NN + p);
    }
}
// input cfloat [B][2][N/2+1]; output [B][N/2][2] bytes. global = (N/2, B)
__kernel void quant(__global const float2* spec, __global const float* gain, __global uchar* out) {
    int j = get_global_id(0); int b = get_global_id(1), k = j + KOFF;
    uchar o[2];
    #pragma unroll
    for (int pol = 0; pol < 2; pol++) {
        float2 v = spec[((size_t)b * 2 + pol) * (MM + 1) + k] * gain[j * 2 + pol];
        float r = clamp(rint(v.x), -7.0f, 7.0f), i = clamp(rint(v.y), -7.0f, 7.0f);
        o[pol] = (uchar)((((int)r + 8) << 4) | ((int)i + 8));
    }
    vstore2((uchar2)(o[0], o[1]), 0, out + ((size_t)b * MM + j) * 2);
}
#ifdef FUSED
// Fused F-engine: one work-group computes TB consecutive time blocks x PW polarizations = FB transforms (PW = 2: both
// polarizations, sharing every input load; PW = 1 when local memory holds only one transform: the group's
// polarization alternates with the group id). Fold (P taps, sliding window over the TB blocks, samples read straight
// out of the line layout) -> pack N reals as M = N/2 complex in local memory -> Stockham FFT in local memory: one
// radix-2 or radix-4 stage if needed, then radix-8 stages, each butterfly in registers -> real-FFT post-processing ->
// gain, round, clip, int4+4. Only uint8 in and int4 out touch DRAM.
// Work-group size WG = FB*M/8 (capped at 256); per-thread item counts I8 = FB*M/8/WG.
inline float2 cmul(float2 a, float2 b) { return (float2)(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
inline float2 mi(float2 a) { return (float2)(a.y, -a.x); }   // multiply by -i
// Radix-8 twiddles w^1..w^7 for one butterfly from a per-stage table row block t[(r-1)*S + k]: with TW3 only w, w^2, w^4
// are loaded and the rest derived (4 complex multiplies instead of 4 loads).
inline void tw7(__global const float2* t, int S, int k, float2* w) {
#if TW3
    float2 w1 = t[k], w2 = t[S + k], w4 = t[3 * S + k], w3 = cmul(w1, w2);
    w[1] = w1; w[2] = w2; w[3] = w3; w[4] = w4; w[5] = cmul(w1, w4); w[6] = cmul(w2, w4); w[7] = cmul(w3, w4);
#else
    #pragma unroll
    for (int r = 1; r < 8; r++) w[r] = t[(r - 1) * S + k];
#endif
}
#define DFT4(x0, x1, x2, x3, y0, y1, y2, y3) { float2 t0 = x0 + x2, t1 = x0 - x2, t2 = x1 + x3, t3 = mi(x1 - x3); y0 = t0 + t2; y1 = t1 + t3; y2 = t0 - t2; y3 = t1 - t3; }
#define R8 0.70710678118654752f
#define C16 0.92387953251128674f
#define S16 0.38268343236508977f
// 16-point DFT y[c + 4d] = sum_r v[r] W16^(r(c+4d)): DFT4 over a of v[4a+b], twiddle W16^(bc), DFT4 over b.
inline void dft16(const float2* v, float2* y) {
    float2 T[4][4];
    #pragma unroll
    for (int b = 0; b < 4; b++) DFT4(v[b], v[4 + b], v[8 + b], v[12 + b], T[b][0], T[b][1], T[b][2], T[b][3]);
    T[1][1] = cmul(T[1][1], (float2)(C16, -S16)); T[1][2] = cmul(T[1][2], (float2)(R8, -R8)); T[1][3] = cmul(T[1][3], (float2)(S16, -C16));
    T[2][1] = cmul(T[2][1], (float2)(R8, -R8));   T[2][2] = mi(T[2][2]);                       T[2][3] = cmul(T[2][3], (float2)(-R8, -R8));
    T[3][1] = cmul(T[3][1], (float2)(S16, -C16)); T[3][2] = cmul(T[3][2], (float2)(-R8, -R8)); T[3][3] = cmul(T[3][3], (float2)(-C16, S16));
    #pragma unroll
    for (int c = 0; c < 4; c++) DFT4(T[0][c], T[1][c], T[2][c], T[3][c], y[c], y[c + 4], y[c + 8], y[c + 12]);
}
// 8-point DFT, natural order in and out.
inline void dft8(const float2* v, float2* y) {
    float2 e0, e1, e2, e3, o0, o1, o2, o3;
    DFT4(v[0], v[2], v[4], v[6], e0, e1, e2, e3);
    DFT4(v[1], v[3], v[5], v[7], o0, o1, o2, o3);
    o1 = (float2)(R8 * (o1.x + o1.y), R8 * (o1.y - o1.x)); o2 = mi(o2); o3 = (float2)(R8 * (o3.y - o3.x), -R8 * (o3.x + o3.y));
    y[0] = e0 + o0; y[4] = e0 - o0; y[1] = e1 + o1; y[5] = e1 - o1; y[2] = e2 + o2; y[6] = e2 - o2; y[3] = e3 + o3; y[7] = e3 - o3;
}
// Real-FFT post-processing of one bin b (X[b] = a, X[MM-b] = c), gain, int4+4, one byte for one polarization.
inline void post1(float2 a, float2 c, int b, int pol, __global const float2* tw, __global const float* gain, __global uchar* ob,
                  __global const float4* pc) {
    int bin = b < KOFF ? b + MM : b, j = bin - KOFF;   // bin 0 with KOFF = 1 is output as the Nyquist bin MM
    float2 cc = (float2)(c.x, -c.y);
    float2 e = 0.5f * (a + cc), od = mi(0.5f * (a - cc));
#if PCON
    float4 C4 = pc[j];   // (gain pol 0, gain pol 1, tw[bin]): one load
    float2 X = (e + cmul(C4.zw, od)) * (pol ? C4.y : C4.x);
#else
    float2 X = (e + cmul(tw[bin], od)) * gain[j * 2 + pol];
#endif
    float re = clamp(rint(X.x), -7.0f, 7.0f), im = clamp(rint(X.y), -7.0f, 7.0f);
    ob[j * 2] = (uchar)((((int)re + 8) << 4) | ((int)im + 8));
}
// Scratch for the FB transforms: __local (FB*MM*8 <= 32 KB) or, with GSCR, a slot of a __global buffer per launched
// work-group (on the Mali, local memory is itself cached global memory, so this lifts the 32 KB limit). Work-groups are
// persistent: each loops over groups grp = group_id, group_id + num_groups, ... < NGRP, reusing its scratch slot.
#ifdef GSCR
#define ZQ __global
#define ZFENCE CLK_GLOBAL_MEM_FENCE
#else
#define ZQ __local
#define ZFENCE CLK_LOCAL_MEM_FENCE
#endif
// One radix-8 Stockham butterfly (stage Ns, per-stage twiddle rows tt[(r-1)*Ns + k]): read+compute, and write.
inline void bf8_read(ZQ const float2* zz, int j, int Ns, __global const float2* tt, float2* y) {
    int k = j & (Ns - 1);
    float2 v[8];
    v[0] = zz[j];
    #pragma unroll
    for (int r = 1; r < 8; r++) v[r] = cmul(zz[j + r * (MM / 8)], tt[(r - 1) * Ns + k]);
    dft8(v, y);
}
inline void bf8_write(ZQ float2* zz, int j, int Ns, const float2* y) {
    int k = j & (Ns - 1), o = (j - k) * 8 + k;
    #pragma unroll
    for (int r = 0; r < 8; r++) zz[o + r * Ns] = y[r];
}
__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void fused(__global const uchar* x, __global const float* h, __global const float2* tw, __global const float* gain,
           __global uchar* out, int P, float scale, int B, __global float2* zg, __global const float2* tws, __global const float4* pc) {
#ifdef GSCR
#ifdef PP
    ZQ float2* z = zg + (size_t)get_group_id(0) * (2 * FB * MM);
#else
    ZQ float2* z = zg + (size_t)get_group_id(0) * (FB * MM);
#endif
#else
    __local float2 z[FB * MM];
#endif
    int lid = get_local_id(0);
    for (int grp = get_group_id(0); grp < NGRP; grp += get_num_groups(0)) {
    int t0 = (grp / (2 / PW)) * TB, pol0 = (grp % (2 / PW)) * PW;
#ifndef NOFOLD   // probe-only switch
#if defined(FOLDLEAD) && FOLDLEAD == 16 && PW == 2 && TB == 1 && (NN / 16) % WG == 0
    // Radix-16 lead: a lane pair shares one complex element m (= samples n, n+1) of both polarizations: lane h = g & 1
    // folds positions n + (8h + i)*NN/16, i < 8, for both polarizations (no duplicate loads), then the pair swaps halves
    // with one subgroup shuffle so lane h holds all 16 positions of polarization h; dft16 in registers, outputs d[16m + s].
    for (int g = lid; g < NN / 16; g += WG) {
        int hf = g & 1, pg = g >> 1, n = pg * 2, base = t0 - P + 1;
        float4 acc[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) acc[i] = (float4)(0.f);
        for (int q = 0; q < P; q++) {
            int blk = base + q;
            if (blk < 0 || blk >= B) continue;   // uniform across the work-group
            uint ob = (uint)blk * NN * 2;
            __global const float* hq = h + q * NN;
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                int nl = n + (8 * hf + i) * (NN / 16);
                float2 w = vload2(0, hq + nl);
                acc[i] += (float4)(w.x, w.x, w.y, w.y) * ld1o(x, ob + nl * 2);
            }
        }
        float2 a16[16];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            float4 a = acc[i] * scale;
            float2 mine = hf ? a.odd : a.even, other = hf ? a.even : a.odd;
            float2 recv = (float2)(sub_group_shuffle_xor(other.x, 1u), sub_group_shuffle_xor(other.y, 1u));
            a16[i] = hf ? recv : mine; a16[8 + i] = hf ? mine : recv;
        }
        float2 y[16];
        dft16(a16, y);
        ZQ float2* zz = z + hf * MM + 16 * pg;
        #pragma unroll
        for (int r = 0; r < 16; r++) zz[r] = y[r];
    }
#elif defined(FOLDLEAD) && (FOLDLEAD >= 8 || FL2S) && PW == 2
    // Fold fused with a leading radix-8 or radix-16 stage: each thread folds 2 samples (one complex element m per pol) at
    // the FOLDLEAD positions n + l*NN/FOLDLEAD (elements m + l*MM/FOLDLEAD), does the DFT in registers and writes
    // d[FOLDLEAD*m + s]. Sliding window not used: TB is 1 on this path in practice.
#if (NN / (2 * FOLDLEAD)) % WG == 0 && !defined(FOLD_LOOP)
    // FIT position groups per thread, all issued together (tap outer): their loads overlap instead of running as FIT
    // sequential round trips (N = 16384 with a radix-2 lead: FIT = 4).
#define FIT (NN / (2 * FOLDLEAD) / WG)
#define NPG (NN / (2 * FOLDLEAD))
    {   int base = t0 - P + 1;
        #pragma unroll
        for (int t = 0; t < TB; t++) {
            float4 acc[FIT][FOLDLEAD];
            #pragma unroll
            for (int it = 0; it < FIT; it++)
                #pragma unroll
                for (int l = 0; l < FOLDLEAD; l++) acc[it][l] = (float4)(0.f);
#if HPACK   // h is hp[e][q][2] (P = 4): one float8 per element = all taps; tap q outermost no longer needed
            uint obq[4]; bool okq[4];
            #pragma unroll
            for (int q = 0; q < 4; q++) { int blk = base + t + q; okq[q] = blk >= 0 && blk < B; obq[q] = (uint)blk * NN * 2; }   // uniform
#if PSYM && FIT % 2 == 0
            #pragma unroll
            for (int it = 0; it < FIT / 2; it++) {
                int pg = lid + it * WG, n = pg * 2, nm = (NPG - 1 - pg) * 2;
                #pragma unroll
                for (int l = 0; l < FOLDLEAD; l++) {
                    int nl = n + l * (NN / FOLDLEAD), nml = nm + (FOLDLEAD - 1 - l) * (NN / FOLDLEAD);
                    float8 H = vload8(nl / 2, h);
                    float2 w[4] = {H.s01, H.s23, H.s45, H.s67};
                    #pragma unroll
                    for (int q = 0; q < 4; q++) if (okq[q]) {
                        acc[it][l] += (float4)(w[q].x, w[q].x, w[q].y, w[q].y) * ld1o(x, obq[q] + nl * 2);
                        acc[FIT / 2 + it][FOLDLEAD - 1 - l] += (float4)(w[3 - q].y, w[3 - q].y, w[3 - q].x, w[3 - q].x) * ld1o(x, obq[q] + nml * 2);
                    }
                }
            }
#else
            #pragma unroll
            for (int it = 0; it < FIT; it++) {
                int n = (lid + it * WG) * 2;
                #pragma unroll
                for (int l = 0; l < FOLDLEAD; l++) {
                    int nl = n + l * (NN / FOLDLEAD);
                    float8 H = vload8(nl / 2, h);
                    float2 w[4] = {H.s01, H.s23, H.s45, H.s67};
                    #pragma unroll
                    for (int q = 0; q < 4; q++) if (okq[q]) acc[it][l] += (float4)(w[q].x, w[q].x, w[q].y, w[q].y) * ld1o(x, obq[q] + nl * 2);
                }
            }
#endif
#elif PSYM && FIT % 2 == 0
            // Symmetric prototype (h[i] == h[NP-1-i], checked on the host): groups it >= FIT/2 are the mirrors
            // NPG-1-pg of groups it < FIT/2; the mirror's coefficient at tap P-1-q, lead index F-1-l is the swapped
            // coefficient of tap q, index l, so one prototype load serves both.
            for (int q = 0; q < P; q++) {
                int blk = base + t + q, blkm = base + t + (P - 1 - q);
                bool ok = blk >= 0 && blk < B, okm = blkm >= 0 && blkm < B;   // uniform across the work-group
                if (!ok && !okm) continue;
                uint ob = (uint)blk * NN * 2, obm = (uint)blkm * NN * 2;
                __global const float* hq = h + q * NN;
                #pragma unroll
                for (int it = 0; it < FIT / 2; it++) {
                    int pg = lid + it * WG, n = pg * 2, nm = (NPG - 1 - pg) * 2;
                    #pragma unroll
                    for (int l = 0; l < FOLDLEAD; l++) {
                        int nl = n + l * (NN / FOLDLEAD), nml = nm + (FOLDLEAD - 1 - l) * (NN / FOLDLEAD);
                        float2 w = vload2(0, hq + nl);
                        if (ok) acc[it][l] += (float4)(w.x, w.x, w.y, w.y) * ld1o(x, ob + nl * 2);
                        if (okm) acc[FIT / 2 + it][FOLDLEAD - 1 - l] += (float4)(w.y, w.y, w.x, w.x) * ld1o(x, obm + nml * 2);
                    }
                }
            }
#else
            for (int q = 0; q < P; q++) {
                int blk = base + t + q;
                if (blk < 0 || blk >= B) continue;   // uniform across the work-group
                uint ob = (uint)blk * NN * 2;
                __global const float* hq = h + q * NN;
                #pragma unroll
                for (int it = 0; it < FIT; it++) {
                    int n = (lid + it * WG) * 2;
                    #pragma unroll
                    for (int l = 0; l < FOLDLEAD; l++) {
                        int nl = n + l * (NN / FOLDLEAD);
#ifdef NOPROTO   // probe-only
                        float2 w = (float2)(0.5f + q, 0.25f);
#else
                        float2 w = vload2(0, hq + nl);
#endif
#ifdef NOINPUT   // probe-only
                        acc[it][l] += (float4)(w.x, w.x, w.y, w.y) * (float4)(nl, q, 1.f, 2.f);
#else
                        acc[it][l] += (float4)(w.x, w.x, w.y, w.y) * ld1o(x, ob + nl * 2);
#endif
                    }
                }
            }
#endif
            #pragma unroll
            for (int it = 0; it < FIT; it++) {
#if PSYM && FIT % 2 == 0
                int pg = it < FIT / 2 ? lid + it * WG : NPG - 1 - (lid + (it - FIT / 2) * WG);
#else
                int pg = lid + it * WG;
#endif
                float2 E[2][FOLDLEAD];
                #pragma unroll
                for (int l = 0; l < FOLDLEAD; l++) { float4 a = acc[it][l] * scale; E[0][l] = a.even; E[1][l] = a.odd; }
                #pragma unroll
                for (int pol = 0; pol < 2; pol++) {
                    ZQ float2* zz = z + (2 * t + pol) * MM + FOLDLEAD * pg;
                    float2 y[FOLDLEAD];
#if FOLDLEAD == 2
                    y[0] = E[pol][0] + E[pol][1]; y[1] = E[pol][0] - E[pol][1];
#elif FOLDLEAD == 4
                    DFT4(E[pol][0], E[pol][1], E[pol][2], E[pol][3], y[0], y[1], y[2], y[3]);
#elif FOLDLEAD == 8
                    dft8(E[pol], y);
#else
                    dft16(E[pol], y);
#endif
                    #pragma unroll
                    for (int r = 0; r < FOLDLEAD; r++) zz[r] = y[r];
                }
            }
        }
    }
#else
    for (int pg = lid; pg < NN / (2 * FOLDLEAD); pg += WG) {
        int n = pg * 2, base = t0 - P + 1;
        #pragma unroll
        for (int t = 0; t < TB; t++) {
            float2 E[2][FOLDLEAD];
            float4 acc[FOLDLEAD];
            #pragma unroll
            for (int l = 0; l < FOLDLEAD; l++) acc[l] = (float4)(0.f);
            for (int q = 0; q < P; q++) {
                int blk = base + t + q;
                if (blk < 0 || blk >= B) continue;   // uniform across the work-group
                uint o0 = ((uint)blk * NN + n) * 2;
                __global const float* hq = h + q * NN + n;
                #pragma unroll
                for (int l = 0; l < FOLDLEAD; l++) {
#ifdef NOPROTO   // probe-only
                    float2 w = (float2)(0.5f + q, 0.25f);
#else
                    float2 w = vload2(0, hq + l * (NN / FOLDLEAD));
#endif
#ifdef NOINPUT   // probe-only
                    acc[l] += (float4)(w.x, w.x, w.y, w.y) * (float4)(n, q, 1.f, 2.f);
#else
                    acc[l] += (float4)(w.x, w.x, w.y, w.y) * ld1o(x, o0 + l * (NN / FOLDLEAD) * 2);
#endif
                }
            }
            #pragma unroll
            for (int l = 0; l < FOLDLEAD; l++) { float4 a = acc[l] * scale; E[0][l] = a.even; E[1][l] = a.odd; }
            #pragma unroll
            for (int pol = 0; pol < 2; pol++) {
                ZQ float2* zz = z + (2 * t + pol) * MM + FOLDLEAD * pg;
                float2 y[FOLDLEAD];
#if FOLDLEAD == 2
                y[0] = E[pol][0] + E[pol][1]; y[1] = E[pol][0] - E[pol][1];
#elif FOLDLEAD == 4
                DFT4(E[pol][0], E[pol][1], E[pol][2], E[pol][3], y[0], y[1], y[2], y[3]);
#elif FOLDLEAD == 8
                dft8(E[pol], y);
#else
                dft16(E[pol], y);
#endif
                #pragma unroll
                for (int r = 0; r < FOLDLEAD; r++) zz[r] = y[r];
            }
        }
    }
#endif
#elif defined(FOLDLEAD) && PW == 2
    // Fold fused with the leading radix-FOLDLEAD Stockham stage (no twiddles at Ns = 1): each thread folds 4 samples at
    // the FOLDLEAD positions n + l*NN/FOLDLEAD, i.e. complex elements m, m+1 (m = n/2) + l*MM/FOLDLEAD, and writes the
    // stage outputs d[FOLDLEAD*m + s] directly, saving one full pass over the scratch.
    for (int pg = lid; pg < NN / (4 * FOLDLEAD); pg += WG) {
        int n = pg * 4, base = t0 - P + 1, m = n / 2;
        float4 E[FOLDLEAD][TB][2];
        #pragma unroll
        for (int l = 0; l < FOLDLEAD; l++) {
            int nl = n + l * (NN / FOLDLEAD);
            float8 acc[TB], win[TB];
            #pragma unroll
            for (int t = 0; t < TB; t++) { acc[t] = (float8)(0.f); win[t] = ld2(x, base + t, B, nl); }
            for (int q = 0; q < P; q++) {
                float8 w = WDUP(vload4(0, h + q * NN + nl));
                #pragma unroll
                for (int t = 0; t < TB; t++) acc[t] += w * win[t];
                #pragma unroll
                for (int t = 0; t < TB - 1; t++) win[t] = win[t + 1];
                win[TB - 1] = ld2(x, base + q + TB, B, nl);
            }
            #pragma unroll
            for (int t = 0; t < TB; t++) { float8 a = acc[t] * scale; E[l][t][0] = a.even; E[l][t][1] = a.odd; }
        }
        #pragma unroll
        for (int t = 0; t < TB; t++) {
            #pragma unroll
            for (int pol = 0; pol < 2; pol++) {
                ZQ float2* zz = z + (2 * t + pol) * MM;
#if FOLDLEAD == 2
                float2 a0 = E[0][t][pol].xy, a1 = E[1][t][pol].xy, b0 = E[0][t][pol].zw, b1 = E[1][t][pol].zw;
                zz[2 * m] = a0 + a1; zz[2 * m + 1] = a0 - a1; zz[2 * m + 2] = b0 + b1; zz[2 * m + 3] = b0 - b1;
#else
                float2 y0, y1, y2, y3;
                DFT4(E[0][t][pol].xy, E[1][t][pol].xy, E[2][t][pol].xy, E[3][t][pol].xy, y0, y1, y2, y3);
                zz[4 * m] = y0; zz[4 * m + 1] = y1; zz[4 * m + 2] = y2; zz[4 * m + 3] = y3;
                DFT4(E[0][t][pol].zw, E[1][t][pol].zw, E[2][t][pol].zw, E[3][t][pol].zw, y0, y1, y2, y3);
                zz[4 * m + 4] = y0; zz[4 * m + 5] = y1; zz[4 * m + 6] = y2; zz[4 * m + 7] = y3;
#endif
            }
        }
    }
#else
    for (int pg = lid; pg < NN / 4; pg += WG) {
        int n = pg * 4, base = t0 - P + 1;
#if PW == 2
        float8 acc[TB], win[TB];
        #pragma unroll
        for (int t = 0; t < TB; t++) { acc[t] = (float8)(0.f); win[t] = ld2(x, base + t, B, n); }
        for (int q = 0; q < P; q++) {
            float8 w = WDUP(vload4(0, h + q * NN + n));
            #pragma unroll
            for (int t = 0; t < TB; t++) acc[t] += w * win[t];
            #pragma unroll
            for (int t = 0; t < TB - 1; t++) win[t] = win[t + 1];
            win[TB - 1] = ld2(x, base + q + TB, B, n);
        }
        #pragma unroll
        for (int t = 0; t < TB; t++) {
            float8 a = acc[t] * scale; float4 e = a.even, o = a.odd;
            z[2 * t * MM + n / 2] = e.xy; z[2 * t * MM + n / 2 + 1] = e.zw;
            z[(2 * t + 1) * MM + n / 2] = o.xy; z[(2 * t + 1) * MM + n / 2 + 1] = o.zw;
        }
#else
        float4 acc[TB], win[TB];
        #pragma unroll
        for (int t = 0; t < TB; t++) { float8 v = ld2(x, base + t, B, n); acc[t] = (float4)(0.f); win[t] = pol0 ? v.odd : v.even; }
        for (int q = 0; q < P; q++) {
            float4 w = vload4(0, h + q * NN + n);
            #pragma unroll
            for (int t = 0; t < TB; t++) acc[t] += w * win[t];
            #pragma unroll
            for (int t = 0; t < TB - 1; t++) win[t] = win[t + 1];
            float8 v = ld2(x, base + q + TB, B, n); win[TB - 1] = pol0 ? v.odd : v.even;
        }
        #pragma unroll
        for (int t = 0; t < TB; t++) { acc[t] *= scale; z[t * MM + n / 2] = acc[t].xy; z[t * MM + n / 2 + 1] = acc[t].zw; }
#endif
    }
#endif
#endif
    barrier(ZFENCE);
    ZQ float2* zr = z;   // where the finished spectra are
#ifndef NOFFT
#ifdef PP
    // Ping-pong Stockham: each stage reads src and writes dst (the scratch slot holds 2 x FB x MM float2), one barrier
    // per stage, no register arrays. Radix-8 twiddles from 3 table loads (w, w^2, w^4) and 4 complex multiplies.
    {   ZQ float2* src = z; ZQ float2* dst = z + FB * MM;
        int Ns = 1;
#ifdef FOLDLEAD
        Ns = FOLDLEAD;
#elif (LOG2M % 3) == 1
        for (int g = lid; g < FB * MM / 2; g += WG) { int f = g / (MM / 2), j = g % (MM / 2); ZQ float2* s = src + f * MM; ZQ float2* d = dst + f * MM;
            float2 a0 = s[j], a1 = s[j + MM / 2]; d[2 * j] = a0 + a1; d[2 * j + 1] = a0 - a1; }
        barrier(ZFENCE); { ZQ float2* t = src; src = dst; dst = t; } Ns = 2;
#elif (LOG2M % 3) == 2
        for (int g = lid; g < FB * MM / 4; g += WG) { int f = g / (MM / 4), j = g % (MM / 4); ZQ float2* s = src + f * MM; ZQ float2* d = dst + f * MM;
            float2 y0, y1, y2, y3; DFT4(s[j], s[j + MM / 4], s[j + MM / 2], s[j + 3 * MM / 4], y0, y1, y2, y3);
            d[4 * j] = y0; d[4 * j + 1] = y1; d[4 * j + 2] = y2; d[4 * j + 3] = y3; }
        barrier(ZFENCE); { ZQ float2* t = src; src = dst; dst = t; } Ns = 4;
#endif
        int toff = 0;
#ifdef LASTPOST
        for (; Ns < MM / LASTR; toff += 7 * Ns, Ns *= 8) {
#else
        for (; Ns < MM; toff += 7 * Ns, Ns *= 8) {
#endif
#ifdef PP_ROLL   // probe
            #pragma unroll 1
#else
            #pragma unroll
#endif
            for (int i = 0; i < FB * MM / 8 / WG; i++) {
                int g = lid + i * WG, f = g / (MM / 8), j = g % (MM / 8), k = j & (Ns - 1), o = (j - k) * 8 + k;
                ZQ float2* s = src + f * MM; ZQ float2* d = dst + f * MM;
                float2 v[8], y[8];
                v[0] = s[j];
                #pragma unroll
                for (int r = 1; r < 8; r++) v[r] = cmul(s[j + r * (MM / 8)], tws[toff + (r - 1) * Ns + k]);
                dft8(v, y);
                #pragma unroll
                for (int r = 0; r < 8; r++) d[o + r * Ns] = y[r];
            }
            barrier(ZFENCE); { ZQ float2* t = src; src = dst; dst = t; }
        }
        zr = src;
    }
#else
#ifdef STAG
    // Staggered schedule for two transforms (A = pol 0, B = pol 1), one radix-8 butterfly per thread each (MM/8 == WG):
    // phases R_A(1) | W_A(s) R_B(s) | W_B(s) R_A(s+1) | ...; each barrier separates a transform's read and write, and
    // only one butterfly (8 complex) is live across it instead of two.
    {   int Ns = FOLDLEAD, toff = 0;
        ZQ float2* zA = z; ZQ float2* zB = z + MM;
        float2 yA[8], yB[8];
        bf8_read(zA, lid, Ns, tws, yA);
        barrier(ZFENCE);
        for (;;) {
            bf8_write(zA, lid, Ns, yA);
            bf8_read(zB, lid, Ns, tws + toff, yB);
            barrier(ZFENCE);
            bf8_write(zB, lid, Ns, yB);
            toff += 7 * Ns; Ns *= 8;
            if (Ns < MM / LASTR) bf8_read(zA, lid, Ns, tws + toff, yA);
            barrier(ZFENCE);
            if (Ns >= MM / LASTR) break;
        }
    }
#else
#ifdef CHUNK_NOUNROLL   // probe
    #pragma unroll 1
#endif
    for (int c = 0; c < FB / FC; c++) {   // FFTs in chunks of FC transforms (keeps I8 = FC*MM/8/WG within the registers)
    ZQ float2* zc = z + c * FC * MM;
    int Ns = 1;
    int toff = 0;   // per-stage twiddle table: tws[toff + (r-1)*Ns + k] = exp(-2 pi i r k / (R Ns)), coalesced in k
#if R16N > 0
    for (int st = 0; st < R16N; st++, toff += 15 * Ns, Ns *= 16) {   // radix-16 stages first
        float2 y[I16][16];
        #pragma unroll
        for (int i = 0; i < I16; i++) {
            int g = lid + i * WG, f = g / (MM / 16), j = g % (MM / 16), k = j & (Ns - 1);
            ZQ float2* zz = zc + f * MM;
            float2 v[16];
            v[0] = zz[j];
            #pragma unroll
            for (int r = 1; r < 16; r++) v[r] = cmul(zz[j + r * (MM / 16)], tws[toff + (r - 1) * Ns + k]);
            dft16(v, y[i]);
        }
        barrier(ZFENCE);
        #pragma unroll
        for (int i = 0; i < I16; i++) {
            int g = lid + i * WG, f = g / (MM / 16), j = g % (MM / 16), k = j & (Ns - 1), o = (j - k) * 16 + k;
            ZQ float2* zz = zc + f * MM;
            #pragma unroll
            for (int r = 0; r < 16; r++) zz[o + r * Ns] = y[i][r];
        }
        barrier(ZFENCE);
    }
#else
#ifdef FOLDLEAD
    Ns = FOLDLEAD;   // the lead stage was done in the fold
#elif (LOG2M % 3) == 1
    {   float2 a[4 * I8][2];
        #pragma unroll
        for (int i = 0; i < 4 * I8; i++) { int g = lid + i * WG, f = g / (MM / 2), j = g % (MM / 2); ZQ float2* zz = zc + f * MM; a[i][0] = zz[j]; a[i][1] = zz[j + MM / 2]; }
        barrier(ZFENCE);
        #pragma unroll
        for (int i = 0; i < 4 * I8; i++) { int g = lid + i * WG, f = g / (MM / 2), j = g % (MM / 2); ZQ float2* zz = zc + f * MM; zz[2 * j] = a[i][0] + a[i][1]; zz[2 * j + 1] = a[i][0] - a[i][1]; }
        barrier(ZFENCE);
        Ns = 2;
    }
#elif (LOG2M % 3) == 2
    {   float2 a[2 * I8][4];
        #pragma unroll
        for (int i = 0; i < 2 * I8; i++) { int g = lid + i * WG, f = g / (MM / 4), j = g % (MM / 4); ZQ float2* zz = zc + f * MM;
            float2 x0 = zz[j], x1 = zz[j + MM / 4], x2 = zz[j + MM / 2], x3 = zz[j + 3 * MM / 4]; DFT4(x0, x1, x2, x3, a[i][0], a[i][1], a[i][2], a[i][3]); }
        barrier(ZFENCE);
        #pragma unroll
        for (int i = 0; i < 2 * I8; i++) { int g = lid + i * WG, f = g / (MM / 4), j = g % (MM / 4); ZQ float2* zz = zc + f * MM;
            zz[4 * j] = a[i][0]; zz[4 * j + 1] = a[i][1]; zz[4 * j + 2] = a[i][2]; zz[4 * j + 3] = a[i][3]; }
        barrier(ZFENCE);
        Ns = 4;
    }
#endif
#endif
#ifdef STAGE_UNROLL   // probe-only: full unroll spills (144-160 B private) and doubles the time
    #pragma unroll
#endif
#ifdef LASTPOST
    for (; Ns < MM / LASTR; toff += 7 * Ns, Ns *= 8) {   // the last stage (Ns = MM/LASTR) runs fused with the post-processing
#else
    for (; Ns < MM; toff += 7 * Ns, Ns *= 8) {
#endif
        float2 y[I8][8];
        #pragma unroll
        for (int i = 0; i < I8; i++) {
            int g = lid + i * WG, f = g / (MM / 8), j = g % (MM / 8), k = j & (Ns - 1), st = k * (NN / (8 * Ns));
            ZQ float2* zz = zc + f * MM;
            float2 v[8];
            v[0] = zz[j];
            float2 w[8]; tw7(tws + toff, Ns, k, w);
            #pragma unroll
            for (int r = 1; r < 8; r++) v[r] = cmul(zz[j + r * (MM / 8)], w[r]);
            float2 e0, e1, e2, e3, o0, o1, o2, o3;
            DFT4(v[0], v[2], v[4], v[6], e0, e1, e2, e3);
            DFT4(v[1], v[3], v[5], v[7], o0, o1, o2, o3);
            o1 = (float2)(R8 * (o1.x + o1.y), R8 * (o1.y - o1.x));
            o2 = mi(o2);
            o3 = (float2)(R8 * (o3.y - o3.x), -R8 * (o3.x + o3.y));
            y[i][0] = e0 + o0; y[i][4] = e0 - o0; y[i][1] = e1 + o1; y[i][5] = e1 - o1;
            y[i][2] = e2 + o2; y[i][6] = e2 - o2; y[i][3] = e3 + o3; y[i][7] = e3 - o3;
        }
        barrier(ZFENCE);
        #pragma unroll
        for (int i = 0; i < I8; i++) {
            int g = lid + i * WG, f = g / (MM / 8), j = g % (MM / 8), k = j & (Ns - 1), o = (j - k) * 8 + k;
            ZQ float2* zz = zc + f * MM;
#ifdef VS16   // probe-only: one 64-byte store per thread in the Ns = 1 stage (measured slower: 22.5 vs 17.2 us at N = 8192)
            if (Ns == 1) vstore16((float16)(y[i][0], y[i][1], y[i][2], y[i][3], y[i][4], y[i][5], y[i][6], y[i][7]), 0, (ZQ float*)(zz + o));
            else
#endif
            {
            #pragma unroll
            for (int r = 0; r < 8; r++) zz[o + r * Ns] = y[i][r];
            }
        }
        barrier(ZFENCE);
    }
    }
#endif   // STAG
#endif
#endif
    // real-FFT post-processing: 4 consecutive channels x PW polarizations per thread; channel j is r2c bin k = j + KOFF
    // (k = N/2 is the Nyquist bin, built from z[0] like bin 0). Output [B][N/2][2].
#if defined(LASTPOST) && !defined(NOPOST) && LASTR == 2
    // Closing radix-2 stage (Ns = MM/2, k = j, twiddle exp(-2 pi i k/MM)) fused with the post-processing: butterfly k
    // gives X[k], X[k + MM/2]; their mirrors X[MM-k], X[MM/2-k] are the outputs of butterfly MM/2 - k. Lane layout as
    // in the radix-8 version (partner lane l ^ 15); k = 0 and k = MM/4 are their own mirrors.
    for (int g = lid; g < MM; g += WG) {
        int pol = g / (MM / 2), gg = g % (MM / 2), s = gg >> 4, l = gg & 15;
        bool self0 = s == 0 && l == 0, self1 = s == 0 && l == 15;
        int k = self1 ? MM / 4 : l < 8 ? 8 * s + l : MM / 2 - (8 * s + 15 - l);
        ZQ const float2* zz = zr + pol * MM;
        float2 a0 = zz[k], a1 = cmul(zz[k + MM / 2], tws[LTOFF + k]);
        float2 Y0 = a0 + a1, Y1 = a0 - a1;
        float2 m0 = (float2)(sub_group_shuffle_xor(Y0.x, 15u), sub_group_shuffle_xor(Y0.y, 15u));
        float2 m1 = (float2)(sub_group_shuffle_xor(Y1.x, 15u), sub_group_shuffle_xor(Y1.y, 15u));
        __global uchar* ob = out + (size_t)t0 * MM * 2 + pol;
        post1(Y0, self0 ? Y0 : self1 ? Y1 : m1, k, pol, tw, gain, ob, pc);
        post1(Y1, self0 ? Y1 : self1 ? Y0 : m0, k + MM / 2, pol, tw, gain, ob, pc);
    }
#elif defined(LASTPOST) && !defined(NOPOST)
    // Last radix-8 stage (Ns = MM/8, so k = j) fused with the real-FFT post-processing (TB = 1, PW = 2). The butterfly
    // for k gives X[k + r MM/8]; the mirror bins MM - k - r MM/8 = (MM/8 - k) + (7-r) MM/8 come from butterfly MM/8 - k.
    // One butterfly per lane; in each 16-lane subgroup lanes 0-7 take k = 8s + l and lanes 8-15 the mirrors
    // MM/8 - (8s + 15 - l), so the partner is lane l ^ 15 and X[MM - b] is the partner's Y[7 - r] (subgroup shuffle).
    // Lane (s 0, l 15) takes k = MM/16 instead of MM/8; k = 0 and k = MM/16 are their own mirrors.
    for (int g = lid; g < MM / 4; g += WG) {
#ifndef LP_INTERLEAVE   // polarizations in separate halves, partner lane l ^ 15 (interleaved: opt-in, spills, slower)
        int pol = g / (MM / 8), gg = g % (MM / 8), s = gg >> 4, l = gg & 15;
        bool self0 = s == 0 && l == 0, self1 = s == 0 && l == 15;
        int k = self1 ? MM / 16 : l < 8 ? 8 * s + l : MM / 8 - (8 * s + 15 - l);
#define LPX 15u
#else   // adjacent lanes = the two polarizations of one k (contiguous output bytes and gains); lane l = 2i + pol,
        // i < 4: k = 4s + i, i >= 4: the mirrors MM/8 - (4s + 7 - i); partner lane l ^ 14 (i <-> 7 - i, same pol)
        int pol = g & 1, s = g >> 4, i = (g >> 1) & 7, l = g & 15;
        bool self0 = s == 0 && i == 0, self1 = s == 0 && i == 7;
        int k = self1 ? MM / 16 : i < 4 ? 4 * s + i : MM / 8 - (4 * s + 7 - i);
#define LPX 14u
#endif
        ZQ const float2* zz = zr + pol * MM;   // zr: the last stage's input (z, or the ping-pong buffer)
        float2 Y[8], v[8];
        v[0] = zz[k];
        float2 w[8]; tw7(tws + LTOFF, MM / 8, k, w);
        #pragma unroll
        for (int r = 1; r < 8; r++) v[r] = cmul(zz[k + r * (MM / 8)], w[r]);
        dft8(v, Y);
        __global uchar* ob = out + (size_t)t0 * MM * 2 + pol;
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            float2 m = (float2)(sub_group_shuffle_xor(Y[7 - r].x, LPX), sub_group_shuffle_xor(Y[7 - r].y, LPX));
            float2 c = self0 ? Y[(8 - r) & 7] : self1 ? Y[7 - r] : m;
            post1(Y[r], c, k + r * (MM / 8), pol, tw, gain, ob, pc);
        }
    }
#elif !defined(NOPOST)   // NOPOST: probe-only switch
    for (int g = lid; g < TB * MM / 4; g += WG) {
        int t = g / (MM / 4), j0 = (g % (MM / 4)) * 4;
        if (t0 + t >= B) break;
        uchar o[4][PW];
        // twiddles tw[k], k = j0+KOFF .. +3, and gains [j][pol] for the 4 channels: one vector load each, shared by the pols
        float8 T8 = vload8(0, (__global const float*)(tw + j0 + KOFF)), G8 = vload8(0, gain + j0 * 2);
        float2 twk[4] = {T8.s01, T8.s23, T8.s45, T8.s67};
        bool inner = j0 > 0 && j0 < MM - 4;   // k and MM-k all inside [1, MM-1]: contiguous vector loads
        #pragma unroll
        for (int pp = 0; pp < PW; pp++) {
            ZQ float2* zz = zr + (t * PW + pp) * MM;
            float4 gp = ((pol0 + pp) & 1) ? G8.odd : G8.even;
            float gk[4] = {gp.s0, gp.s1, gp.s2, gp.s3};
            float2 a[4], c[4];
            if (inner) {
                float8 A = vload8(0, (ZQ const float*)(zz + j0 + KOFF)), C = vload8(0, (ZQ const float*)(zz + MM - j0 - KOFF - 3));
                a[0] = A.s01; a[1] = A.s23; a[2] = A.s45; a[3] = A.s67; c[0] = C.s67; c[1] = C.s45; c[2] = C.s23; c[3] = C.s01;
            } else {
                #pragma unroll
                for (int u = 0; u < 4; u++) { int k = j0 + u + KOFF; a[u] = zz[k & (MM - 1)]; c[u] = zz[(MM - k) & (MM - 1)]; }
            }
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                float2 cc = (float2)(c[u].x, -c[u].y);
                float2 e = 0.5f * (a[u] + cc), od = mi(0.5f * (a[u] - cc));
                float2 X = (e + cmul(twk[u], od)) * gk[u];
                float r = clamp(rint(X.x), -7.0f, 7.0f), i = clamp(rint(X.y), -7.0f, 7.0f);
                o[u][pp] = (uchar)((((int)r + 8) << 4) | ((int)i + 8));
            }
        }
        __global uchar* dst = out + ((size_t)(t0 + t) * MM + j0) * 2;
#if PW == 2
        vstore8((uchar8)(o[0][0], o[0][1], o[1][0], o[1][1], o[2][0], o[2][1], o[3][0], o[3][1]), 0, dst);
#else
        #pragma unroll
        for (int u = 0; u < 4; u++) dst[u * 2 + pol0] = o[u][0];
#endif
    }
#endif
    barrier(ZFENCE);   // the next group's fold overwrites the scratch
    }
}
#endif
)CL";

struct Engine {
    EngineParams p;
    bool fused = false;
    cl_program prog = 0;
    cl_kernel kfold = 0, kquant = 0, kfu = 0;
    cl_mem dh = 0, dg = 0, dtw = 0, df = 0, ds = 0, dz = 0, dtws = 0, dpc = 0, dhp = 0;
    uint64_t fbytes = 0, sbytes = 0;
    size_t gf[2], gq[2], gfu = 0, lfu = 0;
    std::string desc;
};

void* engine_init(const EngineParams& p) {
    Engine* e = new Engine; e->p = p;
    int N = p.N, P = p.P, L = N / 2, M = N / 2, B = p.B, KOFF = p.zone % 2;
    int LSH = 0; while ((1 << LSH) < p.LP) LSH++;
    int LOG2M = 0; while ((1 << LOG2M) < M) LOG2M++;
    std::vector<float> h(p.proto, p.proto + (size_t)N * P);
    if (p.zone % 2 == 0) for (int i = 1; i < N * P; i += 2) h[i] = -h[i];   // (-1)^n, N even

    cl_ulong lmem = 0; CK(clGetDeviceInfo(p.dev, CL_DEVICE_LOCAL_MEM_SIZE, sizeof lmem, &lmem, 0));
    auto envi = [](const char* k, int d) { const char* v = getenv(k); return v ? atoi(v) : d; };   // probe overrides
    // Fused configuration: FB = TB time blocks x PW polarizations per work-group, FB*M*8 bytes of float2 scratch.
    // Local memory when it fits (N <= 4096: unchanged from test5); otherwise GSCR: a global scratch buffer with one slot per
    // launched (persistent) work-group. WG threads, I8 radix-8 butterflies per thread per stage.
    int PW = envi("ENGINE_PW", 2), TB = envi("ENGINE_TB", 0);
    if (!TB) TB = (cl_ulong)2 * M * 8 > lmem ? 1 : (int)std::max<cl_ulong>(1, std::min<cl_ulong>(4, lmem / (8 * (cl_ulong)M)) / PW);   // global scratch: TB 1 (TB 2 won at iter 3, lost after iter 4/6: fewer registers with the fold-lead fusion)
    int FB = TB * PW;
    int GSCR = envi("ENGINE_GSCR", (cl_ulong)FB * M * 8 > lmem);
    int FC = GSCR ? std::min(FB, envi("ENGINE_FC", PW)) : FB;   // transforms per FFT chunk
    int WG = envi("ENGINE_WG", GSCR ? std::min(1024, FC * M / 16) : std::min(256, FB * M / 8)), I8 = FC * M / 8 / WG;
    int R16N = envi("ENGINE_R16", 0);  // default 0: radix-16 measured slower (iter 5); -1 = auto plan   // leading radix-16 stages: as many as leave a multiple of 3 radix-8 levels
    if (R16N < 0) { R16N = 0; for (int r = LOG2M / 4; r >= 1; r--) if ((LOG2M - 4 * r) % 3 == 0) { R16N = r; break; } }
    int I16 = std::max(1, FC * M / 16 / WG);
    int FLM = envi("ENGINE_FOLDLEAD", 1), FOLDLEAD = 0, LASTPOST = 0, LTOFF = 0;   // 0 off, 1 auto (2, 4 or 8 by log2 M % 3), or 2/4/8/16
    bool lpok = envi("ENGINE_LASTPOST", 1) && TB == 1 && PW == 2 && R16N == 0 && M >= 64;
    // LASTR: radix of the last stage (fused with the post-processing). 2 when log2 M % 3 == 1: radix-8 lead in the fold,
    // radix-8 stages, a closing radix-2 (rather than a radix-2 lead, whose stage has badly coalesced stores).
    int LASTR = (lpok && FLM && envi("ENGINE_TAIL2", 0) && LOG2M % 3 == 1 && LOG2M >= 7) ? 2 : 8;
    if (PW == 2 && R16N == 0 && FLM) {
        FOLDLEAD = FLM == 1 ? (LASTR == 2 ? 8 : LOG2M % 3 == 1 ? 2 : LOG2M % 3 == 2 ? 4 : 8) : FLM;
        int lg = 0; while ((1 << lg) < FOLDLEAD) lg++;
        if ((LOG2M - lg - (LASTR == 2)) % 3 != 0) FOLDLEAD = 0;   // the rest must be radix-8 stages
    }
    if (!FOLDLEAD) LASTR = 8;
    int NGRP = (B + TB - 1) / TB * (2 / PW), NSLOT = envi("ENGINE_SLOTS", 0), PPON = envi("ENGINE_PP", 0);
    if (!NSLOT) {   // persistent work-groups: as many as can be resident (1024 threads per core, measured), so the groups
        cl_uint cu = 4;  // in flight work on neighbouring blocks and share their input taps in L2
        clGetDeviceInfo(p.dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof cu, &cu, 0);
        NSLOT = (int)cu * std::max(1, 1024 / WG);
    }
    if (lpok) {
        LASTPOST = 1;   // last stage fused with the post-processing; LTOFF = its offset in the twiddle table
        int ns = FOLDLEAD ? FOLDLEAD : LOG2M % 3 == 1 ? 2 : LOG2M % 3 == 2 ? 4 : 1;
        for (; ns < M / LASTR; ns *= 8) LTOFF += 7 * ns;
    }
    e->fused = true;   // the VkFFT path of the Test 9 bench is not ported
    if (!GSCR && (cl_ulong)FB * M * 8 > lmem) throw std::runtime_error("maliFengineKernel: fused path does not fit in local memory at N=" + std::to_string(N));

    // staggered A/B stage schedule: two transforms (both pols), one butterfly per thread each, radix-8 lead in the fold,
    // at least one middle stage before the fused last stage
    int stag = envi("ENGINE_STAG", 0) && e->fused && LASTPOST && FOLDLEAD && FOLDLEAD <= 8 && FB == 2 && FC == 2 && M / 8 == WG && !(GSCR && PPON) && FOLDLEAD < M / LASTR;
    int psym = envi("ENGINE_PSYM", 1);   // prototype exactly symmetric, h[i] == h[NP-1-i] (any windowed-sinc PFB prototype)
    for (size_t i = 0; psym && i < h.size() / 2; i++) if (h[i] != h[h.size() - 1 - i]) psym = 0;   // the uploaded h (zone sign included)
    // HPACK: fused FIT fold path with P = 4 reads the prototype re-laid as hp[e][q][2] (e = complex element n/2): one
    // float8 per element holds all four taps' coefficients, contiguous across lanes
    int hpack = envi("ENGINE_HPACK", 0) && e->fused && P == 4 && PW == 2 && TB == 1 && FOLDLEAD && FOLDLEAD != 16 &&
                (FOLDLEAD >= 8 || envi("ENGINE_FL2S", 1)) && (N / (2 * FOLDLEAD)) % WG == 0;
    std::string opts = " -DFM=" + std::to_string(FMB) + " -DLSH=" + std::to_string(LSH) + " -DSTRIDE=" + std::to_string(p.S) + " -DALIGN4=" + std::to_string(envi("ENGINE_ALIGN", 1) && (LSH == 0 || p.S % 4 == 0)) +
                       " -DNN=" + std::to_string(N) + " -DMM=" + std::to_string(M) + " -DLOG2M=" + std::to_string(LOG2M) + " -DKOFF=" + std::to_string(KOFF);
    if (e->fused) opts += " -DFUSED -DWG=" + std::to_string(WG) + " -DI8=" + std::to_string(I8) + " -DI16=" + std::to_string(I16) + " -DR16N=" + std::to_string(R16N) + " -DFC=" + std::to_string(FC) + " -DFB=" + std::to_string(FB) + " -DTB=" + std::to_string(TB) + " -DPW=" + std::to_string(PW) + " -DNGRP=" + std::to_string(NGRP) + (GSCR ? " -DGSCR" : "") + (GSCR && PPON ? " -DPP" : "") + (LASTPOST || FOLDLEAD == 16 ? " -cl-std=CL3.0" : "") + (LASTPOST ? " -DLASTPOST -DLASTR=" + std::to_string(LASTR) + " -DLTOFF=" + std::to_string(LTOFF) : "") + (FOLDLEAD ? " -DFOLDLEAD=" + std::to_string(FOLDLEAD) : "") + " -DFL2S=" + std::to_string(envi("ENGINE_FL2S", 1)) + " -DTW3=" + std::to_string(envi("ENGINE_TW3", 0)) + " -DPSYM=" + std::to_string(psym) + (stag ? " -DSTAG" : "") + " -DHPACK=" + std::to_string(hpack) + " -DPCON=" + std::to_string(envi("ENGINE_PCON", 1));
    if (getenv("ENGINE_XOPT")) opts += std::string(" ") + getenv("ENGINE_XOPT");   // probe-only extra build options
    cl_int err; e->prog = clCreateProgramWithSource(p.ctx, 1, &SRC, 0, &err); CK(err);
    if (clBuildProgram(e->prog, 1, &p.dev, opts.c_str(), 0, 0) != CL_SUCCESS) {
        std::vector<char> log(65536); clGetProgramBuildInfo(e->prog, p.dev, CL_PROGRAM_BUILD_LOG, log.size() - 1, log.data(), 0);
        throw std::runtime_error(std::string("maliFengineKernel: OpenCL build failed (options") + opts + "):\n" + log.data());
    }
    auto mk = [&](cl_mem_flags f, size_t n) { cl_int x; cl_mem m = clCreateBuffer(p.ctx, f, n, 0, &x); CK(x); return m; };
    e->dh = mk(CL_MEM_READ_ONLY, h.size() * 4); CK(clEnqueueWriteBuffer(p.q, e->dh, CL_TRUE, 0, h.size() * 4, h.data(), 0, 0, 0));
    e->dg = mk(CL_MEM_READ_ONLY, (size_t)L * 2 * 4); CK(clEnqueueWriteBuffer(p.q, e->dg, CL_TRUE, 0, (size_t)L * 2 * 4, p.gain, 0, 0, 0));
    float scale = 1.0f / L;
    char buf[256];

    if (e->fused) {
        e->kfu = clCreateKernel(e->prog, "fused", &err); CK(err);
        std::vector<float> tw(2 * N); for (int t = 0; t < N; t++) { tw[2 * t] = (float)cos(-2 * M_PI * t / N); tw[2 * t + 1] = (float)sin(-2 * M_PI * t / N); }
        e->dtw = mk(CL_MEM_READ_ONLY, (size_t)N * 8); CK(clEnqueueWriteBuffer(p.q, e->dtw, CL_TRUE, 0, (size_t)N * 8, tw.data(), 0, 0, 0));
        if (hpack) {   // hp[e][q][2] = h[q*N + 2e + c]
            std::vector<float> hp(h.size());
            for (int el = 0; el < N / 2; el++) for (int q = 0; q < 4; q++) for (int c = 0; c < 2; c++) hp[((size_t)el * 4 + q) * 2 + c] = h[(size_t)q * N + 2 * el + c];
            e->dhp = mk(CL_MEM_READ_ONLY, hp.size() * 4); CK(clEnqueueWriteBuffer(p.q, e->dhp, CL_TRUE, 0, hp.size() * 4, hp.data(), 0, 0, 0));
        }
        CK(clSetKernelArg(e->kfu, 1, sizeof(cl_mem), hpack ? &e->dhp : &e->dh)); CK(clSetKernelArg(e->kfu, 2, sizeof(cl_mem), &e->dtw));
        CK(clSetKernelArg(e->kfu, 3, sizeof(cl_mem), &e->dg)); CK(clSetKernelArg(e->kfu, 5, 4, &P));
        CK(clSetKernelArg(e->kfu, 6, 4, &scale)); CK(clSetKernelArg(e->kfu, 7, 4, &B));
        e->dz = mk(CL_MEM_READ_WRITE, GSCR ? (size_t)NSLOT * FB * M * 8 * (PPON ? 2 : 1) : 64);
        CK(clSetKernelArg(e->kfu, 8, sizeof(cl_mem), &e->dz));
        {   // per-stage radix-8 twiddles, [stage][r-1][k], k < Ns, in the order the kernel's stages run
            std::vector<float> t2; int ns = 1;
            auto rows = [&](int R) { for (int r = 1; r < R; r++) for (int k = 0; k < ns; k++) {
                double a = -2 * M_PI * r * k / ((double)R * ns); t2.push_back((float)cos(a)); t2.push_back((float)sin(a)); } ns *= R; };
            for (int st = 0; st < R16N; st++) rows(16);
            if (!R16N) ns = FOLDLEAD ? FOLDLEAD : LOG2M % 3 == 1 ? 2 : LOG2M % 3 == 2 ? 4 : 1;
            while (ns < M / (LASTPOST && LASTR == 2 ? 2 : 1)) rows(8);   // every radix-8 stage, the fused last one included
            if (LASTPOST && LASTR == 2) rows(2);
            if (t2.empty()) t2.resize(2);
            e->dtws = mk(CL_MEM_READ_ONLY, t2.size() * 4); CK(clEnqueueWriteBuffer(p.q, e->dtws, CL_TRUE, 0, t2.size() * 4, t2.data(), 0, 0, 0));
            CK(clSetKernelArg(e->kfu, 9, sizeof(cl_mem), &e->dtws));
        }
        {   // post constants per channel j: (gain[j][0], gain[j][1], tw[j + KOFF]) for the fused last stage
            std::vector<float> pcv((size_t)M * 4);
            for (int j = 0; j < M; j++) { pcv[4 * j] = p.gain[2 * j]; pcv[4 * j + 1] = p.gain[2 * j + 1];
                pcv[4 * j + 2] = tw[2 * (j + KOFF)]; pcv[4 * j + 3] = tw[2 * (j + KOFF) + 1]; }
            e->dpc = mk(CL_MEM_READ_ONLY, pcv.size() * 4); CK(clEnqueueWriteBuffer(p.q, e->dpc, CL_TRUE, 0, pcv.size() * 4, pcv.data(), 0, 0, 0));
            CK(clSetKernelArg(e->kfu, 10, sizeof(cl_mem), &e->dpc));
        }
        e->gfu = (size_t)(GSCR ? std::min(NSLOT, NGRP) : NGRP) * WG; e->lfu = WG;
        snprintf(buf, sizeof buf, "fused (TB %d x PW %d pols, WG %d, %d radix-16 + radix-8 stages, I8 %d, %d B %s scratch%s)", TB, PW, WG, R16N, I8, FB * M * 8,
                 GSCR ? "global" : "local", GSCR ? (", " + std::to_string(std::min(NSLOT, NGRP)) + " persistent work-groups").c_str() : "");
        cl_ulong pm = 0; size_t kwg = 0;   // private memory per work-item (> 0 means register spills) and the kernel's max WG
        clGetKernelWorkGroupInfo(e->kfu, p.dev, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof pm, &pm, 0);
        clGetKernelWorkGroupInfo(e->kfu, p.dev, CL_KERNEL_WORK_GROUP_SIZE, sizeof kwg, &kwg, 0);
        snprintf(buf + strlen(buf), sizeof buf - strlen(buf), " [private %llu B, kernel max WG %zu]", (unsigned long long)pm, kwg);
    }
    e->desc = buf;
    return e;
}

void engine_run(void* v, cl_mem x, cl_mem out, cl_uint nwait, const cl_event* wait, cl_event* done) {
    Engine* e = (Engine*)v;
    CK(clSetKernelArg(e->kfu, 0, sizeof(cl_mem), &x)); CK(clSetKernelArg(e->kfu, 4, sizeof(cl_mem), &out));
    CK(clEnqueueNDRangeKernel(e->p.q, e->kfu, 1, 0, &e->gfu, &e->lfu, nwait, wait, done));
}

const char* engine_describe(void* v) { return ((Engine*)v)->desc.c_str(); }

void engine_free(void* v) {
    Engine* e = (Engine*)v;
    if (!e) return;
    for (cl_mem m : {e->dh, e->dg, e->dtw, e->df, e->ds, e->dz, e->dtws, e->dpc, e->dhp}) if (m) clReleaseMemObject(m);
    for (cl_kernel k : {e->kfold, e->kquant, e->kfu}) if (k) clReleaseKernel(k);
    if (e->prog) clReleaseProgram(e->prog);
    delete e;
}

} // namespace maliFengineKernel
