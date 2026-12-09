// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/kernels/cuda/rdna_mmvq.cu - RDNA3/RDNA3.5 (gfx1100..gfx1151) Wave32 multi-column decode GEMV & T=8..16 WMMA verify:
//   - rdna_q6k_kernel<NC>: Q6_K x q8_1 decode GEMV (one Wave32 per row, DPP reduction, NC=1..8, sliced for 9..16)
//   - rdna_kq_kernel<FMT, NC>: Q4_K (12), Q5_K (13), IQ4_XS (23), IQ3_S (21) using strata-quant-common.h iq3s_grid
//   - rdna_q80_wmma_t8_kernel: T=8..16 Q8_0 x q8_1 direct Wave32 INT8 WMMA (__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32)
// Enabled via STRATA_RDNA_Q6K=1 or STRATA_HIP_FAST_DEC=1 on gfx1100..gfx1151 (zero rocWMMA dependency).
#include "strata/kernels/gfx_arch.hpp"
#include "strata/core/rdna23_opt.hpp"
#include "strata/core/halo_q4.hpp"
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
#include "strata/kernels/hip_unsloth_wmma.hpp"
#include "strata/kernels/hip_unsloth_dp4a.hpp"
#endif

namespace strata::kernels {

bool rdna_q6k_enabled();
bool rdna_q6k_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_q6k_mmvq2(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                    const void* w2, float* y2, int n_out2);
bool rdna_kq_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_kq_mmvq2(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                   const void* w2, float* y2, int n_out2);
bool rdna_q80_wmma_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_seg_mix(const uint16_t* const* bw, float* const* by, const int* bn, int nbf, const void* const* w, float* const* y, const int* n_out,
                  int nq8, const float* x, const void* xq, int n_in, int ncols, const float* dt, const float* ssm_a, void* stream);
bool rdna_route_shared(const float* x, int n_in, const uint16_t* w_router, float* logits, int n_expert, const uint16_t* w_gate_inp,
                       float* sg, const void* xq, const void* w_gate, const void* w_up, float* gate, float* up, int n_ff, int ncols,
                       void* stream);
bool rdna_q80_dpp_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_q80_seg_mmvq(const void* const* w, float* const* y, const int* n_out, int nseg, const void* xq, int n_in, int ncols,
                       void* stream);

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
namespace {

struct Q81 {
    half2 ds;
    int8_t qs[32];
};
struct Q80 {
    half d;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36 && sizeof(Q80) == 34);

constexpr int QK = 256;
constexpr int BB_Q6K = 210;

__device__ __forceinline__ float wsum32(float v) {
#define STRATA_DPP6(val, c) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), c, 0xf, 0xf, false))
    v += STRATA_DPP6(v, 0x161);
    v += STRATA_DPP6(v, 0x162);
    v += STRATA_DPP6(v, 0x164);
    v += STRATA_DPP6(v, 0x168);
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
#undef STRATA_DPP6
    return v;
}

__device__ __forceinline__ uint32_t ld32u(const uint8_t* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ int dot4_s8(int w, int a, int acc) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, w, true, a, acc, false);
#else
    return __builtin_amdgcn_sdot4(w, a, acc, false);
#endif
}

__device__ __forceinline__ int dot2(int w0, int w1, const int* q, int acc) {
    acc = dot4_s8(w0, q[0], acc);
    return dot4_s8(w1, q[1], acc);
}

template <int NC, int UNR = (NC <= 2 ? 5 : NC <= 4 ? 3 : 2)>
__global__ void __launch_bounds__(256) rdna_q6k_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                       float* __restrict__ y, int n_in, int n_out,
                                                       const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) {
    const int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (w2 != nullptr && row >= n_out) {
        row -= n_out;
        w = w2;
        y = y2;
        n_out = n_out2;
    }
    if (row >= n_out) return;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int n = lane >> 4, qd = (lane >> 2) & 3, l = (lane & 3) * 8;
    const int ql_off = n * 64 + (qd & 1) * 32 + l;
    const int qh_off = 128 + n * 32 + l;
    const int sc_off = 192 + n * 8 + (l >> 4) + 2 * qd;
    const int xb = n * 4 + qd, xi = l >> 2;
    const int hs = 2 * qd, ns = (qd >= 2) ? 4 : 0;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* wr = w + (size_t) row * nsb * BB_Q6K;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB_Q6K;
        const uint32_t l0 = ld32u(b + ql_off), l1 = ld32u(b + ql_off + 4);
        const uint32_t h0 = ld32u(b + qh_off), h1 = ld32u(b + qh_off + 4);
        const int sc = (int) (int8_t) b[sc_off];
        const float d = __half2float(*reinterpret_cast<const __half*>(b + 208));
        const uint32_t lo0 = (l0 >> ns) & 0x0f0f0f0fu, lo1 = (l1 >> ns) & 0x0f0f0f0fu;
        const uint32_t hi0 = ((h0 >> hs) & 0x03030303u) << 4, hi1 = ((h1 >> hs) & 0x03030303u) << 4;
        const int w0 = (int) ((((lo0 | hi0) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const int w1 = (int) ((((lo1 | hi1) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const float ds = d * (float) sc;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8 = x + (size_t) c * xs + sb * 8 + xb;
            const int* q = reinterpret_cast<const int*>(xb8->qs) + xi;
            int s = dot4_s8(w0, q[0], 0);
            s = dot4_s8(w1, q[1], s);
            acc[c] = fmaf(ds * __low2float(xb8->ds), (float) s, acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

__device__ __forceinline__ uint32_t iq4_lut4(uint32_t idx) {
    const uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
    const uint32_t sel = idx & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(t1, t0, sel), hi = __builtin_amdgcn_perm(t3, t2, sel);
    const uint32_t msk = ((idx >> 3) & 0x01010101u) * 0xFFu;
    return (lo & ~msk) | (hi & msk);
}

__device__ __forceinline__ int neg_by_signbits4(uint32_t g, uint32_t mask4) {
    // mask4 bits 0..3 negate bytes 0..3 of g (each byte in g is small positive magnitude 1..15)
    const uint32_t m0 = (mask4 & 1u) ? 0x000000FFu : 0u;
    const uint32_t m1 = (mask4 & 2u) ? 0x0000FF00u : 0u;
    const uint32_t m2 = (mask4 & 4u) ? 0x00FF0000u : 0u;
    const uint32_t m3 = (mask4 & 8u) ? 0xFF000000u : 0u;
    const uint32_t sg = m0 | m1 | m2 | m3;
    // two's complement per byte without cross-byte borrow (no byte is 0x80)
    const uint32_t a = g ^ sg;
    const uint32_t b = (sg & 0x01010101u);
    return (int) (a + b);
}

template <int FMT> struct KFmt;
template <> struct KFmt<12> { static constexpr int B = 144; };
template <> struct KFmt<13> { static constexpr int B = 176; };
template <> struct KFmt<23> { static constexpr int B = 136; };
template <> struct KFmt<21> { static constexpr int B = 110; };

template <int FMT, int NC, int UNR = (FMT == 21 ? 2 : (NC <= 2 ? 5 : NC <= 4 ? 3 : 2))>
__global__ void __launch_bounds__(256) rdna_kq_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                      float* __restrict__ y, int n_in, int n_out,
                                                      const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) {
    constexpr int BB_ = KFmt<FMT>::B;
    const int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    __shared__ uint32_t s_grid[FMT == 21 ? 512 : 1];
    if constexpr (FMT == 21) {
        for (int i = threadIdx.x; i < 512; i += blockDim.x) s_grid[i] = iq3s_grid[i];
        __syncthreads();
    }
    if (w2 != nullptr && row >= n_out) {
        row -= n_out;
        w = w2;
        y = y2;
        n_out = n_out2;
    }
    if (row >= n_out) return;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int j = lane >> 2, l0 = (lane & 3) * 8;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* wr = w + (size_t) row * nsb * BB_;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB_;
        int w0, w1;
        float f1, f2 = 0.0f;
        if constexpr (FMT == 21) {
            const int l = lane & 3;
            const uint8_t* qs = b + 2 + 8 * j + 2 * l;
            const int qh = b[66 + j];
            const uint32_t sg = b[74 + 4 * j + l];
            const uint32_t g1 = s_grid[qs[0] | ((qh << (8 - 2 * l)) & 0x100)];
            const uint32_t g2 = s_grid[qs[1] | ((qh << (7 - 2 * l)) & 0x100)];
            w0 = neg_by_signbits4(g1, sg & 0x0Fu);
            w1 = neg_by_signbits4(g2, (sg >> 4) & 0x0Fu);
            const int sc = (b[106 + j / 2] >> (4 * (j & 1))) & 0x0f;
            f1 = __half2float(*reinterpret_cast<const __half*>(b)) * (float) (1 + 2 * sc);
        } else if constexpr (FMT == 23) {
            const int hl = l0 >= 16 ? 4 : 0;
            const uint32_t q0 = ld32u(b + 8 + 16 * j + (l0 & 15)), q1 = ld32u(b + 8 + 16 * j + (l0 & 15) + 4);
            w0 = (int) iq4_lut4((q0 >> hl) & 0x0f0f0f0fu);
            w1 = (int) iq4_lut4((q1 >> hl) & 0x0f0f0f0fu);
            const uint16_t sh = *reinterpret_cast<const uint16_t*>(b + 2);
            const int ls = ((b[4 + j / 2] >> (4 * (j & 1))) & 0xf) | (((sh >> (2 * j)) & 3) << 4);
            f1 = __half2float(*reinterpret_cast<const __half*>(b)) * (float) (ls - 32);
        } else {
            const int qo = (FMT == 12 ? 16 : 48) + (j >> 1) * 32 + l0, ns = 4 * (j & 1);
            uint32_t v0 = (ld32u(b + qo) >> ns) & 0x0f0f0f0fu, v1 = (ld32u(b + qo + 4) >> ns) & 0x0f0f0f0fu;
            if constexpr (FMT == 13) {
                v0 |= ((ld32u(b + 16 + l0) >> j) & 0x01010101u) << 4;
                v1 |= ((ld32u(b + 16 + l0 + 4) >> j) & 0x01010101u) << 4;
            }
            w0 = (int) v0;
            w1 = (int) v1;
            const uint32_t s0 = ld32u(b + 4), s1 = ld32u(b + 8), s2 = ld32u(b + 12);
            auto sb8 = [&](int k) -> int {
                const uint32_t wd = k < 4 ? s0 : (k < 8 ? s1 : s2);
                return (int) ((wd >> (8 * (k & 3))) & 0xffu);
            };
            int sc, m;
            if (j < 4) { sc = sb8(j) & 63; m = sb8(j + 4) & 63; }
            else { sc = (sb8(j + 4) & 0xF) | ((sb8(j - 4) >> 6) << 4); m = (sb8(j + 4) >> 4) | ((sb8(j) >> 6) << 4); }
            const float2 dm = __half22float2(*reinterpret_cast<const half2*>(b));
            f1 = dm.x * (float) sc;
            f2 = dm.y * (float) m;
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8 = x + (size_t) c * xs + sb * 8 + j;
            const int* q = reinterpret_cast<const int*>(xb8->qs) + (l0 >> 2);
            const float d8 = __low2float(xb8->ds);
            const int s1 = dot2(w0, w1, q, 0);
            if constexpr (FMT == 23 || FMT == 21) {
                acc[c] = fmaf(d8 * f1, (float) s1, acc[c]);
            } else {
                const int s2 = dot2(0x01010101, 0x01010101, q, 0);
                acc[c] = fmaf(d8, f1 * (float) s1 - f2 * (float) s2, acc[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

template <int FMT>
void kq_launch_slice(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s,
                     const uint8_t* w2, float* y2, int n_out2) {
    const unsigned blocks = (unsigned) ((n_out + 7) / 8 + (w2 ? (n_out2 + 7) / 8 : 0));
    switch (ncols) {
        case 1: rdna_kq_kernel<FMT, 1><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 2: rdna_kq_kernel<FMT, 2><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 3: rdna_kq_kernel<FMT, 3><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 4: rdna_kq_kernel<FMT, 4><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 5: rdna_kq_kernel<FMT, 5><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 6: rdna_kq_kernel<FMT, 6><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 7: rdna_kq_kernel<FMT, 7><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        default: rdna_kq_kernel<FMT, 8><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
    }
}

// ---- T=8..16 Wave32 INT8 WMMA target-verify GEMM for Q8_0 x Q8_1 (direct __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32) ----
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#define STRATA_RDNA_WMMA_I8 1
#else
#define STRATA_RDNA_WMMA_I8 0
#endif

using v4i = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using v8i = __attribute__((__vector_size__(8 * sizeof(int)))) int;

// 1 block = 4 waves (128 threads), 64 output rows (16 per wave) x up to 16 token columns.
// Each K step processes one 32-element Q8_0/Q8_1 block via two 16x16x16 INT8 WMMA ops, scaling per-block in FP32.
__global__ void __launch_bounds__(128) rdna_q80_wmma_t8_kernel(const Q80* __restrict__ w, const Q81* __restrict__ x,
                                                               float* __restrict__ y, int n_in, int n_out, int ncols) {
#if STRATA_RDNA_WMMA_I8
    const int tid = threadIdx.x;
    const int wv = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    const int row0 = (blockIdx.x * 4 + wv) * 16;
    const int nb = n_in / 32;

    __shared__ int s_x[16][8];      // [col 0..15][8 int32 = 32 int8]
    __shared__ float s_xd[16];      // [col 0..15] q8_1 scale

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int blk = 0; blk < nb; ++blk) {
        // Cooperatively stage ncols x 32 int8 activations + scales into LDS (128 threads = 16 cols x 8 int32)
        const int sc = tid >> 3;
        const int si = tid & 7;
        if (sc < ncols) {
            const Q81* xb = x + (size_t) sc * nb + blk;
            s_x[sc][si] = reinterpret_cast<const int*>(xb->qs)[si];
            if (si == 0) s_xd[sc] = __low2float(xb->ds);
        } else {
            s_x[sc][si] = 0;
            if (si == 0) s_xd[sc] = 0.0f;
        }
        __syncthreads();

        // Load 16 rows x 32 int8 weights for this wave: lane (half, r16) loads row (row0 + r16)
        const int row = row0 + r16;
        v4i a0 = {0, 0, 0, 0}, a1 = {0, 0, 0, 0};
        float wd = 0.0f;
        if (row < n_out) {
            const Q80* wb = w + (size_t) row * nb + blk;
            wd = __half2float(wb->d);
            const auto* q16 = reinterpret_cast<const uint16_t*>(wb->qs);
            auto ld32 = [&](int idx) -> int {
                return (int) q16[2 * idx] | ((int) q16[2 * idx + 1] << 16);
            };
            a0[0] = ld32(0); a0[1] = ld32(1); a0[2] = ld32(2); a0[3] = ld32(3);
            a1[0] = ld32(4); a1[1] = ld32(5); a1[2] = ld32(6); a1[3] = ld32(7);
        }
        v4i b0 = {s_x[r16][0], s_x[r16][1], s_x[r16][2], s_x[r16][3]};
        v4i b1 = {s_x[r16][4], s_x[r16][5], s_x[r16][6], s_x[r16][7]};
        v8i ci = {0, 0, 0, 0, 0, 0, 0, 0};
        ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, ci, false);
        ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, ci, false);
        // Output layout on Wave32 WMMA: lane (half, col=r16) holds rows (2*k + half) for k=0..7 at column r16!
        // Fetch wd for row (row0 + 2*k + half) via lane shuffle from lane (2*k + half)
        const float xd = s_xd[r16];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float wdk = __shfl_sync(0xffffffffu, wd, 2 * k + half);
            acc[k] = fmaf(wdk * xd, (float) ci[k], acc[k]);
        }
        __syncthreads();
    }

    if (r16 < ncols) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int out_row = row0 + 2 * k + half;
            if (out_row < n_out) y[(size_t) r16 * n_out + out_row] = acc[k];
        }
    }
#else
    (void) w; (void) x; (void) y; (void) n_in; (void) n_out; (void) ncols;
#endif
}

typedef uint32_t u32_a2_t __attribute__((aligned(2), may_alias));

__device__ __forceinline__ uint32_t ld32_a2(const void* p) {
    return *reinterpret_cast<const u32_a2_t*>(p);
}

// Strix Halo (gfx1151, STRATA_HALO_Q4=1 fast mode): Wave32 DPP Q8_0 x Q8_1 decode GEMV (8 rows/CTA, 0 LDS, 0 extra VRAM).
// Replaces 248,320 separate 4-warp LDS CTAs on UD-Q8_K_XL lm_head with 31,040 single-wave-per-row CTAs.
template <int NC>
__global__ void __launch_bounds__(256) rdna_q80_dpp_kernel(const Q80* __restrict__ w, const Q81* __restrict__ x,
                                                           float* __restrict__ y, int n_in, int n_out) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= n_out) return;
    const int nb = n_in / 32;
    const int b_lane = lane >> 2;      // 0..7 blocks processed in parallel per wave step
    const int q_off = (lane & 3) * 8;  // 8 int8s (2 int32 words) per lane within a 32-element block
    const Q80* wr = w + (size_t) row * nb;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int blk = b0 + b_lane;
        if (blk < nb) {
            const Q80* wb = wr + blk;
            const float wd = __half2float(wb->d);
            const int w0 = (int) ld32_a2(wb->qs + q_off);
            const int w1 = (int) ld32_a2(wb->qs + q_off + 4);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const Q81* xb = x + (size_t) c * nb + blk;
                const int* qp = reinterpret_cast<const int*>(xb->qs + q_off);
                int s = dot4_s8(w0, qp[0], 0);
                s = dot4_s8(w1, qp[1], s);
                acc[c] = fmaf(wd * __low2float(xb->ds), (float) s, acc[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

// STRATA_XTX_FUSE: up to three Q8_0 matrices on one q8_1 input in ONE launch (rows of segment 0, then 1, then 2).
// One wave32 per row, no LDS, no barrier. A row's arithmetic (lane partition, block order, DPP reduction) does not depend
// on NC or on which segment it is in, so a verify window's row equals the one-token row bit for bit.
// Independent projections that would each be too short to fill the card share one dispatch.
template <int NC, int UNR = (NC <= 2 ? 4 : 2)>
__global__ void __launch_bounds__(256) rdna_q80_seg_kernel(const Q80* __restrict__ w0, float* __restrict__ y0, int n0,
                                                           const Q80* __restrict__ w1, float* __restrict__ y1, int n1,
                                                           const Q80* __restrict__ w2, float* __restrict__ y2, int n2,
                                                           const Q81* __restrict__ x, int n_in) {
    const int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const Q80* w = w0;
    float* y = y0;
    int n_out = n0;
    if (row >= n_out) {
        row -= n_out; w = w1; y = y1; n_out = n1;
        if (row >= n_out) {
            row -= n_out; w = w2; y = y2; n_out = n2;
            if (row >= n_out) return;
        }
    }
    const int nb = n_in / 32;
    const int b_lane = lane >> 2, q_off = (lane & 3) * 8;
    const Q80* __restrict__ wr = w + (size_t) row * nb + b_lane;
    const Q81* __restrict__ xr = x + b_lane;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const int steps = nb / 8;   // the launcher takes nb % 8 == 0 only
#pragma unroll UNR
    for (int st = 0; st < steps; ++st) {
        const Q80* wb = wr + st * 8;
        const float wd = __half2float(wb->d);
        const int q0 = (int) ld32_a2(wb->qs + q_off);
        const int q1 = (int) ld32_a2(wb->qs + q_off + 4);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb = xr + (size_t) c * nb + st * 8;
            const int* qp = reinterpret_cast<const int*>(xb->qs + q_off);
            int s = dot4_s8(q0, qp[0], 0);
            s = dot4_s8(q1, qp[1], s);
            acc[c] = fmaf(wd * __low2float(xb->ds), (float) s, acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

// STRATA_XTX_FUSE & 256: the MoE router (NE BF16 rows on the f32 activations), the shared expert's gate row (one more BF16 row)
// and its gate / up projections (Q8_0 rows on the q8_1 image of the same activations) in one launch: one wave per row, a row's
// arithmetic independent of NC.
template <int NC>
__global__ void __launch_bounds__(256) rdna_route_shared_kernel(const float* __restrict__ x, int n_in, const uint16_t* __restrict__ wr,
                                                                float* __restrict__ logits, int ne, const uint16_t* __restrict__ wg,
                                                                float* __restrict__ sg, const Q81* __restrict__ xq,
                                                                const Q80* __restrict__ w_gate, const Q80* __restrict__ w_up,
                                                                float* __restrict__ gate, float* __restrict__ up, int n_ff) {
    const int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    if (row <= ne) {
        const uint2* __restrict__ w = reinterpret_cast<const uint2*>(row < ne ? wr + (size_t) row * n_in : wg) + lane;
        const int steps = n_in / 128;
#pragma unroll 4
        for (int st = 0; st < steps; ++st) {
            const uint2 q = w[st * 32];
            const float w0 = __int_as_float((int) (q.x << 16)), w1 = __int_as_float((int) (q.x & 0xffff0000u));
            const float w2 = __int_as_float((int) (q.y << 16)), w3 = __int_as_float((int) (q.y & 0xffff0000u));
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float4 v = reinterpret_cast<const float4*>(x + (size_t) c * n_in)[st * 32 + lane];
                acc[c] = fmaf(w3, v.w, fmaf(w2, v.z, fmaf(w1, v.y, fmaf(w0, v.x, acc[c]))));
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = wsum32(acc[c]);
            if (lane == 0) { if (row < ne) logits[(size_t) c * ne + row] = v; else sg[c] = v; }
        }
        return;
    }
    row -= ne + 1;
    const Q80* w = w_gate;
    float* y = gate;
    if (row >= n_ff) {
        row -= n_ff; w = w_up; y = up;
        if (row >= n_ff) return;
    }
    const int nb = n_in / 32, b_lane = lane >> 2, q_off = (lane & 3) * 8, steps = nb / 8;
    const Q80* __restrict__ rw = w + (size_t) row * nb + b_lane;
    const Q81* __restrict__ xr = xq + b_lane;
#pragma unroll 2
    for (int st = 0; st < steps; ++st) {
        const Q80* wb = rw + st * 8;
        const float wd = __half2float(wb->d);
        const int q0 = (int) ld32_a2(wb->qs + q_off), q1 = (int) ld32_a2(wb->qs + q_off + 4);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb = xr + (size_t) c * nb + st * 8;
            const int* qp = reinterpret_cast<const int*>(xb->qs + q_off);
            int s = dot4_s8(q0, qp[0], 0);
            s = dot4_s8(q1, qp[1], s);
            acc[c] = fmaf(wd * __low2float(xb->ds), (float) s, acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_ff + row] = v;
    }
}

// STRATA_XTX_FUSE & 1024 / 2048: up to two small BF16 matrices on the f32 activations and up to three Q8_0 matrices on their q8_1
// image in one launch (the BF16 rows first: their chain is the longest).  epi 1: the GDN gates (gdn_ab_multi): segment 0 ->
// softplus(a + dt) * ssm_a, segment 1 -> sigmoid(a).  A row's arithmetic does not depend on NC.
struct SegMix {
    const uint16_t* b[2]; float* yb[2]; int nb[2];
    const Q80* w[3]; float* y[3]; int n[3];
    const float* x; const Q81* xq; const float *dt, *sa;
    int n_in, epi;
};
template <int NC>
__global__ void __launch_bounds__(256) rdna_seg_mix_kernel(SegMix m) {
    const int lane = threadIdx.x & 31, n_in = m.n_in;
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    if (row < m.nb[0] + m.nb[1]) {
        const int sg = row >= m.nb[0] ? 1 : 0;
        if (sg) row -= m.nb[0];
        const uint2* __restrict__ w = reinterpret_cast<const uint2*>(m.b[sg] + (size_t) row * n_in) + lane;
        const float4* __restrict__ x4 = reinterpret_cast<const float4*>(m.x) + lane;
        const int steps = n_in / 128;
#pragma unroll 4
        for (int st = 0; st < steps; ++st) {
            const uint2 q = w[st * 32];
            const float w0 = __int_as_float((int) (q.x << 16)), w1 = __int_as_float((int) (q.x & 0xffff0000u));
            const float w2 = __int_as_float((int) (q.y << 16)), w3 = __int_as_float((int) (q.y & 0xffff0000u));
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float4 v = x4[(size_t) c * (n_in / 4) + st * 32];
                acc[c] = fmaf(w3, v.w, fmaf(w2, v.z, fmaf(w1, v.y, fmaf(w0, v.x, acc[c]))));
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float a = wsum32(acc[c]);
            if (lane != 0) continue;
            if (m.epi == 1) {
                if (sg) a = 1.0f / (1.0f + __expf(-a));
                else {
                    const float v = a + m.dt[row];
                    a = (v > 20.0f ? v : log1pf(__expf(v))) * m.sa[row];
                }
            }
            m.yb[sg][(size_t) c * m.nb[sg] + row] = a;
        }
        return;
    }
    row -= m.nb[0] + m.nb[1];
    int sg = 0;
    while (sg < 3 && row >= m.n[sg]) row -= m.n[sg++];
    if (sg == 3) return;
    const int nb = n_in / 32, b_lane = lane >> 2, q_off = (lane & 3) * 8, steps = nb / 8;
    const Q80* __restrict__ wr = m.w[sg] + (size_t) row * nb + b_lane;
    const Q81* __restrict__ xr = m.xq + b_lane;
#pragma unroll 2
    for (int st = 0; st < steps; ++st) {
        const Q80* wb = wr + st * 8;
        const float wd = __half2float(wb->d);
        const int q0 = (int) ld32_a2(wb->qs + q_off), q1 = (int) ld32_a2(wb->qs + q_off + 4);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb = xr + (size_t) c * nb + st * 8;
            const int* qp = reinterpret_cast<const int*>(xb->qs + q_off);
            int d = dot4_s8(q0, qp[0], 0);
            d = dot4_s8(q1, qp[1], d);
            acc[c] = fmaf(wd * __low2float(xb->ds), (float) d, acc[c]);
        }
    }
    float* __restrict__ y = m.y[sg];
    const int n_out = m.n[sg];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

bool arch_is_rdna3_or_4() {
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (ok[dev] == 0) {
        cudaDeviceProp p{};
        ok[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                   (gfx_arch_is_gfx11_wmma(p.gcnArchName) || gfx_arch_is_gfx12(p.gcnArchName))) ? 2 : 1;
    }
    return ok[dev] == 2;
}

bool arch_is_gfx11_wmma() {
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (ok[dev] == 0) {
        cudaDeviceProp p{};
        ok[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess && gfx_arch_is_gfx11_wmma(p.gcnArchName)) ? 2 : 1;
    }
    return ok[dev] == 2;
}


// STRATA_XTX_FUSE & 33554432: the draft layer's two input projections (Q8_0: the embedding on its one row, the hidden state on its HC
// rows) and their sum R = hidden + embedding, one wave a row
template <int T, int HC>
__global__ void __launch_bounds__(256) rdna_mtp_fc_kernel(const Q80* __restrict__ we, const Q80* __restrict__ wh, const Q81* __restrict__ xe,
                                                          const Q81* __restrict__ xh, float* __restrict__ out, int n) {
    const int lane = threadIdx.x & 31, row = blockIdx.x * 8 + (threadIdx.x >> 5), nb = n / 32, b_lane = lane >> 2, q_off = (lane & 3) * 8;
    if (row >= n) return;
    float ae[T], ah[T * HC];
#pragma unroll
    for (int c = 0; c < T; ++c) ae[c] = 0.0f;
#pragma unroll
    for (int c = 0; c < T * HC; ++c) ah[c] = 0.0f;
    const Q80 *re = we + (size_t) row * nb + b_lane, *rh = wh + (size_t) row * nb + b_lane;
    for (int st = 0; st < nb / 8; ++st) {
        const Q80 *be = re + st * 8, *bh = rh + st * 8;
        const float de = __half2float(be->d), dh = __half2float(bh->d);
        const int e0 = (int) ld32_a2(be->qs + q_off), e1 = (int) ld32_a2(be->qs + q_off + 4);
        const int h0 = (int) ld32_a2(bh->qs + q_off), h1 = (int) ld32_a2(bh->qs + q_off + 4);
        const int at = b_lane + st * 8;
#pragma unroll
        for (int c = 0; c < T; ++c) {
            const Q81* xb = xe + (size_t) c * nb + at;
            const int* qp = reinterpret_cast<const int*>(xb->qs + q_off);
            ae[c] = fmaf(de * __low2float(xb->ds), (float) dot4_s8(e1, qp[1], dot4_s8(e0, qp[0], 0)), ae[c]);
        }
#pragma unroll
        for (int c = 0; c < T * HC; ++c) {
            const Q81* xb = xh + (size_t) c * nb + at;
            const int* qp = reinterpret_cast<const int*>(xb->qs + q_off);
            ah[c] = fmaf(dh * __low2float(xb->ds), (float) dot4_s8(h1, qp[1], dot4_s8(h0, qp[0], 0)), ah[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < T; ++c) {
        const float e = wsum32(ae[c]);
#pragma unroll
        for (int k = 0; k < HC; ++k) {
            const float h = wsum32(ah[c * HC + k]);
            if (lane == 0) out[((size_t) c * HC + k) * n + row] = h + e;
        }
    }
}
// ... and its Q4_0 draft head on one row: one wave reads four rows, a lane two 32-value blocks of each
__global__ void __launch_bounds__(256) rdna_q40_head_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y,
                                                            int n_out) {
    constexpr int RW = 4;
    const int lane = threadIdx.x & 31, row0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * RW;
    float acc[RW];
    bool on[RW];
    uint32_t q[2][RW][4];
    float d[2][RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) { acc[r] = 0.0f; on[r] = row0 + r < n_out; }
#pragma unroll
    for (int it = 0; it < 2; ++it)
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const uint8_t* b = w + ((size_t) (on[r] ? row0 + r : 0) * 64 + lane + 32 * it) * 18;
            d[it][r] = __half2float(*reinterpret_cast<const __half*>(b));
#pragma unroll
            for (int i = 0; i < 4; ++i) q[it][r][i] = ld32_a2(b + 2 + 4 * i);
        }
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const Q81* xb = x + lane + 32 * it;
        const int* xw = reinterpret_cast<const int*>(xb->qs);
        const float2 ds = __half22float2(xb->ds);
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            int sum = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sum = dot4_s8((int) (q[it][r][i] & 0x0f0f0f0fu), xw[i], sum);
                sum = dot4_s8((int) ((q[it][r][i] >> 4) & 0x0f0f0f0fu), xw[i + 4], sum);
            }
            acc[r] += d[it][r] * ((float) sum * ds.x - 8.0f * ds.y);
        }
    }
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        const float v = wsum32(acc[r]);
        if (lane == 0 && on[r]) y[row0 + r] = v;
    }
}
}  // namespace

bool rdna_q6k_enabled() {
    static const int env = [] {
        if (const char* v = std::getenv("STRATA_RDNA_Q6K"); v != nullptr && v[0] != '\0') return v[0] == '1' ? 1 : 0;
        if (const char* f = std::getenv("STRATA_HIP_FAST_DEC"); f != nullptr && f[0] != '\0') return f[0] == '1' ? 2 : 0;
        return -1;
    }();
    if (env == 0) return false;
    if (env == 1) return true;
    if (env == 2) return arch_is_rdna3_or_4();
    return strata::core::rdna23_active() && !strata::core::rdna23_exact();
}

bool rdna_kq_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    return rdna_kq_mmvq2(type, w, xq, y, n_in, n_out, ncols, stream, nullptr, nullptr, 0);
}

bool rdna_kq_mmvq2(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                   const void* w2v, float* y2, int n_out2) {
    if (!rdna_q6k_enabled() || n_in % QK != 0 || ncols < 1 || ncols > 16) return false;
    if (w2v != nullptr && n_out % 8 != 0) return false;
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* w2 = static_cast<const uint8_t*>(w2v);
    const auto* x = static_cast<const Q81*>(xq);
    cudaStream_t s = (cudaStream_t) stream;
    const int xs = n_in / 32;
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = (ncols - c0) < 8 ? (ncols - c0) : 8;
        const Q81* xc = x + (size_t) c0 * xs;
        float* yc = y + (size_t) c0 * n_out;
        float* y2c = y2 ? (y2 + (size_t) c0 * n_out2) : nullptr;
        switch (type) {
            case 12:
                if (ncols < 4 && std::getenv("STRATA_RDNA_KQ_ALL") == nullptr &&
                    !(strata::core::rdna23_active() && !strata::core::rdna23_exact()) && !strata::core::halo_q4_fast()) return false;   // RDNA23 (not exact) or the Strix Halo fast form
                kq_launch_slice<12>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 13:
                if (ncols < 4 && std::getenv("STRATA_RDNA_KQ_ALL") == nullptr &&
                    !(strata::core::rdna23_active() && !strata::core::rdna23_exact()) && !strata::core::halo_q4_fast()) return false;
                kq_launch_slice<13>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 23:
                kq_launch_slice<23>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 21:
                kq_launch_slice<21>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 8:
            case 18:
                if (w2 != nullptr) return false;
                if (!strata::kernels::hip_unsloth::hip_unsloth_dp4a_mmvq(type, wb, xc, yc, n_in, n_out, nc, 1.0f, s)) {
                    return false;
                }
                break;
            default:
                return false;
        }
    }
    return true;
}

bool rdna_q6k_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    return rdna_q6k_mmvq2(w, xq, y, n_in, n_out, ncols, stream, nullptr, nullptr, 0);
}

bool rdna_q6k_mmvq2(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                    const void* w2v, float* y2, int n_out2) {
    if (!rdna_q6k_enabled() || n_in % QK != 0 || ncols < 1 || ncols > 16) return false;
    if (w2v != nullptr && n_out % 8 != 0) return false;
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* w2 = static_cast<const uint8_t*>(w2v);
    const auto* x = static_cast<const Q81*>(xq);
    const unsigned blocks = (unsigned) ((n_out + 7) / 8 + (w2 ? (n_out2 + 7) / 8 : 0));
    cudaStream_t s = (cudaStream_t) stream;
    const int xs = n_in / 32;
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = (ncols - c0) < 8 ? (ncols - c0) : 8;
        const Q81* xc = x + (size_t) c0 * xs;
        float* yc = y + (size_t) c0 * n_out;
        float* y2c = y2 ? (y2 + (size_t) c0 * n_out2) : nullptr;
        switch (nc) {
            case 1: rdna_q6k_kernel<1><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 2: rdna_q6k_kernel<2><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 3: rdna_q6k_kernel<3><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 4: rdna_q6k_kernel<4><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 5: rdna_q6k_kernel<5><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 6: rdna_q6k_kernel<6><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 7: rdna_q6k_kernel<7><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            default: rdna_q6k_kernel<8><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
        }
    }
    return true;
}

bool rdna_q80_wmma_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!rdna_q6k_enabled()) return false;
    static const bool wmma_dec_off = [] {
        const char* v = std::getenv("STRATA_RDNA_Q80_WMMA");
        return v != nullptr && v[0] == '0';
    }();
    if (wmma_dec_off) return false;
    if (ncols < 8 || ncols > 16 || (n_in % 32) != 0 || n_out < 64) return false;
    if (!arch_is_gfx11_wmma()) {
        return strata::kernels::hip_unsloth::hip_unsloth_wmma_q80_mmvq(w, xq, y, n_in, n_out, ncols, stream);
    }
    const unsigned blocks = (unsigned) ((n_out + 63) / 64);
    rdna_q80_wmma_t8_kernel<<<blocks, 128, 0, (cudaStream_t) stream>>>(
        static_cast<const Q80*>(w), static_cast<const Q81*>(xq), y, n_in, n_out, ncols);
    return true;
}

bool rdna_mtp_fc(const void* we, const void* wh, const void* xe, const void* xh, float* out, int n, int hc, int n_tok, void* stream) {
    if (!rdna_q6k_enabled() || hc != 4 || n % 256 != 0 || n_tok < 1 || n_tok > 8) return false;
    const auto *e = static_cast<const Q80*>(we), *h = static_cast<const Q80*>(wh);
    const auto *qe = static_cast<const Q81*>(xe), *qh = static_cast<const Q81*>(xh);
    cudaStream_t s = (cudaStream_t) stream;
#define STRATA_FC_CASE(T) case T: rdna_mtp_fc_kernel<T, 4><<<(unsigned) ((n + 7) / 8), 256, 0, s>>>(e, h, qe, qh, out, n); break
    switch (n_tok) {
        STRATA_FC_CASE(1); STRATA_FC_CASE(2); STRATA_FC_CASE(3); STRATA_FC_CASE(4);
        STRATA_FC_CASE(5); STRATA_FC_CASE(6); STRATA_FC_CASE(7); STRATA_FC_CASE(8);
    }
#undef STRATA_FC_CASE
    return true;
}
bool rdna_q40_head(const void* w, const void* xq, float* y, int n_in, int n_out, void* stream) {
    if (!rdna_q6k_enabled() || n_in != 2048 || n_out < 1) return false;
    rdna_q40_head_kernel<<<(unsigned) ((n_out + 31) / 32), 256, 0, (cudaStream_t) stream>>>(static_cast<const uint8_t*>(w),
                                                                                             static_cast<const Q81*>(xq), y, n_out);
    return true;
}

bool rdna_q80_seg_mmvq(const void* const* w, float* const* y, const int* n_out, int nseg, const void* xq, int n_in, int ncols,
                       void* stream) {
    if (!rdna_q6k_enabled() || nseg < 1 || nseg > 3 || ncols < 1 || ncols > 8 || n_in <= 0 || (n_in % 256) != 0) return false;
    const Q80* wb[3] = {nullptr, nullptr, nullptr};
    float* yb[3] = {nullptr, nullptr, nullptr};
    int n[3] = {0, 0, 0};
    long long total = 0;
    for (int i = 0; i < nseg; ++i) {
        if (w[i] == nullptr || y[i] == nullptr || n_out[i] <= 0) return false;
        wb[i] = static_cast<const Q80*>(w[i]); yb[i] = y[i]; n[i] = n_out[i];
        total += n_out[i];
    }
    const auto* x = static_cast<const Q81*>(xq);
    const unsigned blocks = (unsigned) ((total + 7) / 8);
    cudaStream_t s = (cudaStream_t) stream;
#define STRATA_SEG_CASE(NC) \
    case NC: rdna_q80_seg_kernel<NC><<<blocks, 256, 0, s>>>(wb[0], yb[0], n[0], wb[1], yb[1], n[1], wb[2], yb[2], n[2], x, n_in); break
    switch (ncols) {
        STRATA_SEG_CASE(1); STRATA_SEG_CASE(2); STRATA_SEG_CASE(3); STRATA_SEG_CASE(4);
        STRATA_SEG_CASE(5); STRATA_SEG_CASE(6); STRATA_SEG_CASE(7); STRATA_SEG_CASE(8);
    }
#undef STRATA_SEG_CASE
    return true;
}

bool rdna_route_shared(const float* x, int n_in, const uint16_t* w_router, float* logits, int n_expert, const uint16_t* w_gate_inp,
                       float* sg, const void* xq, const void* w_gate, const void* w_up, float* gate, float* up, int n_ff, int ncols,
                       void* stream) {
    if (!rdna_q6k_enabled() || ncols < 1 || ncols > 8 || n_in <= 0 || (n_in % 256) != 0 || n_expert < 1 || n_ff < 1 ||
        (((uintptr_t) x & 15u) | ((uintptr_t) w_router & 7u) | ((uintptr_t) w_gate_inp & 7u)) != 0)
        return false;
    const unsigned blocks = (unsigned) ((n_expert + 1 + 2 * n_ff + 7) / 8);
    cudaStream_t s = (cudaStream_t) stream;
#define STRATA_RS_CASE(NC) \
    case NC: rdna_route_shared_kernel<NC><<<blocks, 256, 0, s>>>(x, n_in, w_router, logits, n_expert, w_gate_inp, sg, (const Q81*) xq, \
                                                                 (const Q80*) w_gate, (const Q80*) w_up, gate, up, n_ff); break
    switch (ncols) {
        STRATA_RS_CASE(1); STRATA_RS_CASE(2); STRATA_RS_CASE(3); STRATA_RS_CASE(4);
        STRATA_RS_CASE(5); STRATA_RS_CASE(6); STRATA_RS_CASE(7); STRATA_RS_CASE(8);
    }
#undef STRATA_RS_CASE
    return true;
}

bool rdna_seg_mix(const uint16_t* const* bw, float* const* by, const int* bn, int nbf, const void* const* w, float* const* y, const int* n_out,
                  int nq8, const float* x, const void* xq, int n_in, int ncols, const float* dt, const float* ssm_a, void* stream) {
    if (!rdna_q6k_enabled() || nbf < 1 || nbf > 2 || nq8 < 1 || nq8 > 3 || ncols < 1 || ncols > 8 || n_in <= 0 || (n_in % 256) != 0 ||
        ((uintptr_t) x & 15u) != 0 || (dt == nullptr) != (ssm_a == nullptr) || (dt != nullptr && nbf != 2))
        return false;
    SegMix m{};
    long long total = 0;
    for (int i = 0; i < nbf; ++i) {
        if (bw[i] == nullptr || by[i] == nullptr || bn[i] <= 0 || ((uintptr_t) bw[i] & 7u) != 0) return false;
        m.b[i] = bw[i]; m.yb[i] = by[i]; m.nb[i] = bn[i]; total += bn[i];
    }
    for (int i = 0; i < nq8; ++i) {
        if (w[i] == nullptr || y[i] == nullptr || n_out[i] <= 0) return false;
        m.w[i] = static_cast<const Q80*>(w[i]); m.y[i] = y[i]; m.n[i] = n_out[i]; total += n_out[i];
    }
    m.x = x; m.xq = static_cast<const Q81*>(xq); m.dt = dt; m.sa = ssm_a; m.n_in = n_in; m.epi = dt != nullptr ? 1 : 0;
    const unsigned blocks = (unsigned) ((total + 7) / 8);
    cudaStream_t s = (cudaStream_t) stream;
#define STRATA_SM_CASE(NC) case NC: rdna_seg_mix_kernel<NC><<<blocks, 256, 0, s>>>(m); break
    switch (ncols) {
        STRATA_SM_CASE(1); STRATA_SM_CASE(2); STRATA_SM_CASE(3); STRATA_SM_CASE(4);
        STRATA_SM_CASE(5); STRATA_SM_CASE(6); STRATA_SM_CASE(7); STRATA_SM_CASE(8);
    }
#undef STRATA_SM_CASE
    return true;
}

bool rdna_q80_dpp_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!rdna_q6k_enabled() || ncols < 1 || ncols > 7 || (n_in % 32) != 0 || n_out <= 0) return false;
    const auto* wb = static_cast<const Q80*>(w);
    const auto* x = static_cast<const Q81*>(xq);
    const unsigned blocks = (unsigned) ((n_out + 7) / 8);
    cudaStream_t s = (cudaStream_t) stream;
    switch (ncols) {
        case 1: rdna_q80_dpp_kernel<1><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 2: rdna_q80_dpp_kernel<2><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 3: rdna_q80_dpp_kernel<3><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 4: rdna_q80_dpp_kernel<4><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 5: rdna_q80_dpp_kernel<5><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 6: rdna_q80_dpp_kernel<6><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        default: rdna_q80_dpp_kernel<7><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
    }
    return true;
}

#else

bool rdna_q6k_enabled() { return false; }
bool rdna_q6k_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_q6k_mmvq2(const void*, const void*, float*, int, int, int, void*, const void*, float*, int) { return false; }
bool rdna_kq_mmvq(int, const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_kq_mmvq2(int, const void*, const void*, float*, int, int, int, void*, const void*, float*, int) { return false; }
bool rdna_q80_wmma_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_q80_dpp_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_q80_seg_mmvq(const void* const*, float* const*, const int*, int, const void*, int, int, void*) { return false; }
bool rdna_mtp_fc(const void*, const void*, const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_q40_head(const void*, const void*, float*, int, int, void*) { return false; }
bool rdna_seg_mix(const uint16_t* const*, float* const*, const int*, int, const void* const*, float* const*, const int*, int, const float*,
                  const void*, int, int, const float*, const float*, void*) { return false; }
bool rdna_route_shared(const float*, int, const uint16_t*, float*, int, const uint16_t*, float*, const void*, const void*, const void*,
                       float*, float*, int, int, void*) { return false; }

#endif

}  // namespace strata::kernels
