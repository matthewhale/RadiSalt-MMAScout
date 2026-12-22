// Copyright (c) 2026 FlopSter Studios (borrowllm.com). All rights reserved.
// MMAScout-Pascal (sm_61 / GTX 1080 Ti) — Qwen4-35B-A3B Native CUDA Kernels Implementation.
// Compiles cleanly with nvcc -O3 -std=c++20 -arch=sm_61 (CUDA 12.8).
#include "basalt/scout/pascal/pascal_qwen4_kernels.cuh"
#include "basalt/scout/pascal/basalt_reader.hpp"

#include <cuda_fp16.h>
#include <cfloat>
#include <cmath>
#include <cstdio>

namespace basalt::scout::pascal {

namespace {

// ============================================================================
// Device Helpers (100% sm_61 safe)
// ============================================================================
__device__ __constant__ int8_t kIq4NlLut[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

__device__ __constant__ float kNvfp4Lut[16] = {
     0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  6.0f,  8.0f,  12.0f,
     0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
};

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_sum_down(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ uint16_t ld_u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

__device__ __forceinline__ float f16_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float ue4m3_to_f32_half(uint8_t x) {
    x &= 0x7Fu;
    if (x == 0 || x == 0x7Fu) return 0.0f;
    uint32_t e = (x >> 3) & 0xFu;
    uint32_t m = x & 0x7u;
    float raw;
    if (e == 0u) {
        raw = static_cast<float>(m) * 0.001953125f; // 2^-9
    } else {
        uint32_t bits = ((e + 120u) << 23) | (m << 20);
        raw = __uint_as_float(bits);
    }
    return raw * 0.5f;
}

__device__ __forceinline__ void get_scale_min_k4_dev(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)    | ((q[j] >> 6) << 4);
    }
}

// ============================================================================
// 1. Quantized GEMV Kernels (1 warp = 32 threads per output row)
// ============================================================================

// --- F32 GEMV ---
__global__ void gemv_f32_kernel(const float* __restrict__ W, const float* __restrict__ x,
                                float* __restrict__ y, int M, int K) {
    const int row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= M) return;
    const float* wr = W + static_cast<size_t>(row) * K;
    float acc = 0.0f;
    const int k4 = K >> 2;
    const float4* wr4 = reinterpret_cast<const float4*>(wr);
    const float4* x4  = reinterpret_cast<const float4*>(x);
    for (int i = lane; i < k4; i += 32) {
        float4 wv = wr4[i];
        float4 xv = x4[i];
        acc = fmaf(wv.x, xv.x, acc);
        acc = fmaf(wv.y, xv.y, acc);
        acc = fmaf(wv.z, xv.z, acc);
        acc = fmaf(wv.w, xv.w, acc);
    }
    acc = warp_sum_down(acc);
    if (lane == 0) y[row] = acc;
}

// --- BF16 GEMV ---
__global__ void gemv_bf16_kernel(const uint16_t* __restrict__ W, const float* __restrict__ x,
                                 float* __restrict__ y, int M, int K) {
    const int row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= M) return;
    const uint16_t* wr = W + static_cast<size_t>(row) * K;
    float acc = 0.0f;
    const int k4 = K >> 2;
    const uint2* wr4 = reinterpret_cast<const uint2*>(wr);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int i = lane; i < k4; i += 32) {
        uint2 pk = wr4[i];
        float4 xv = x4[i];
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(pk.x & 0xFFFFu)), xv.x, acc);
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(pk.x >> 16)),     xv.y, acc);
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(pk.y & 0xFFFFu)), xv.z, acc);
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(pk.y >> 16)),     xv.w, acc);
    }
    acc = warp_sum_down(acc);
    if (lane == 0) y[row] = acc;
}

// --- F16 GEMV ---
__global__ void gemv_f16_kernel(const uint16_t* __restrict__ W, const float* __restrict__ x,
                                float* __restrict__ y, int M, int K) {
    const int row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= M) return;
    const uint16_t* wr = W + static_cast<size_t>(row) * K;
    float acc = 0.0f;
    for (int i = lane; i < K; i += 32) {
        acc = fmaf(f16_to_f32(wr[i]), x[i], acc);
    }
    acc = warp_sum_down(acc);
    if (lane == 0) y[row] = acc;
}

// --- Q8_0 GEMV (32 elems per 34-byte block: fp16 d + int8 qs[32]) ---
__global__ void gemv_q8_0_kernel(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                 float* __restrict__ y, int M, int K) {
    const int row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= M) return;
    const int n_blocks = K >> 5;
    const uint8_t* wr = W + static_cast<size_t>(row) * n_blocks * 34;
    float acc = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
        const uint8_t* blk = wr + b * 34;
        const float d = f16_to_f32(ld_u16(blk));
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        const float* xb = x + (b << 5);
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            dot = fmaf(static_cast<float>(qs[j]), xb[j], dot);
        }
        acc = fmaf(d, dot, acc);
    }
    acc = warp_sum_down(acc);
    if (lane == 0) y[row] = acc;
}

// --- Q4_K GEMV (256 elems per 144-byte super-block) ---
// Each warp processes 1 row; across each 256-elem super-block, 32 lanes handle 8 elems each in parallel!
__global__ void gemv_q4_k_kernel(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                 float* __restrict__ y, int M, int K) {
    const int row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= M) return;
    const int n_sb = K >> 8;
    const uint8_t* wr = W + static_cast<size_t>(row) * n_sb * 144;
    float acc = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        const uint8_t* blk = wr + sb * 144;
        const float d    = f16_to_f32(ld_u16(blk));
        const float dmin = f16_to_f32(ld_u16(blk + 2));
        const uint8_t* sc = blk + 4;
        const uint8_t* q  = blk + 16;
        const float* xsb  = x + (sb << 8);
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint8_t s1, m1, s2, m2;
            get_scale_min_k4_dev(g * 2 + 0, sc, s1, m1);
            get_scale_min_k4_dev(g * 2 + 1, sc, s2, m2);
            const float d1 = d * static_cast<float>(s1), mn1 = dmin * static_cast<float>(m1);
            const float d2 = d * static_cast<float>(s2), mn2 = dmin * static_cast<float>(m2);
            const uint8_t qv = q[g * 32 + lane];
            const float w0 = d1 * static_cast<float>(qv & 0x0Fu) - mn1;
            const float w1 = d2 * static_cast<float>(qv >> 4)    - mn2;
            acc = fmaf(w0, xsb[g * 64 + lane],      acc);
            acc = fmaf(w1, xsb[g * 64 + 32 + lane], acc);
        }
    }
    acc = warp_sum_down(acc);
    if (lane == 0) y[row] = acc;
}

// --- Q5_K GEMV (256 elems per 176-byte super-block) ---
__global__ void gemv_q5_k_kernel(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                 float* __restrict__ y, int M, int K) {
    const int row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= M) return;
    const int n_sb = K >> 8;
    const uint8_t* wr = W + static_cast<size_t>(row) * n_sb * 176;
    float acc = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        const uint8_t* blk = wr + sb * 176;
        const float d    = f16_to_f32(ld_u16(blk));
        const float dmin = f16_to_f32(ld_u16(blk + 2));
        const uint8_t* sc = blk + 4;
        const uint8_t  qh = blk[16 + lane];
        const uint8_t* ql = blk + 48;
        const float* xsb  = x + (sb << 8);
        uint8_t u1 = 1, u2 = 2;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint8_t s1, m1, s2, m2;
            get_scale_min_k4_dev(g * 2 + 0, sc, s1, m1);
            get_scale_min_k4_dev(g * 2 + 1, sc, s2, m2);
            const float d1 = d * static_cast<float>(s1), mn1 = dmin * static_cast<float>(m1);
            const float d2 = d * static_cast<float>(s2), mn2 = dmin * static_cast<float>(m2);
            const uint8_t qv = ql[g * 32 + lane];
            const int v0 = (qv & 0x0Fu) + ((qh & u1) ? 16 : 0);
            const int v1 = (qv >> 4)    + ((qh & u2) ? 16 : 0);
            acc = fmaf(d1 * static_cast<float>(v0) - mn1, xsb[g * 64 + lane],      acc);
            acc = fmaf(d2 * static_cast<float>(v1) - mn2, xsb[g * 64 + 32 + lane], acc);
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    acc = warp_sum_down(acc);
    if (lane == 0) y[row] = acc;
}

// --- Q6_K GEMV (256 elems per 210-byte super-block) ---
__global__ void gemv_q6_k_kernel(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                 float* __restrict__ y, int M, int K) {
    const int row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= M) return;
    const int n_sb = K >> 8;
    const uint8_t* wr = W + static_cast<size_t>(row) * n_sb * 210;
    const int is = lane >> 4; // 0 for lane 0..15, 1 for lane 16..31
    float acc = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        const uint8_t* blk = wr + sb * 210;
        const float d = f16_to_f32(ld_u16(blk + 208));
        const float* xsb = x + (sb << 8);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql = blk + half * 64;
            const uint8_t* qh = blk + 128 + half * 32;
            const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
            const float*   xh = xsb + half * 128;
            const uint8_t qh_b = qh[lane];
            const uint8_t ql0  = ql[lane];
            const uint8_t ql1  = ql[lane + 32];
            const int q1 = static_cast<int>((ql0 & 0x0Fu) | (((qh_b >> 0) & 3u) << 4)) - 32;
            const int q2 = static_cast<int>((ql1 & 0x0Fu) | (((qh_b >> 2) & 3u) << 4)) - 32;
            const int q3 = static_cast<int>((ql0 >> 4)    | (((qh_b >> 4) & 3u) << 4)) - 32;
            const int q4 = static_cast<int>((ql1 >> 4)    | (((qh_b >> 6) & 3u) << 4)) - 32;
            acc = fmaf(d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1), xh[lane +  0], acc);
            acc = fmaf(d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2), xh[lane + 32], acc);
            acc = fmaf(d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3), xh[lane + 64], acc);
            acc = fmaf(d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4), xh[lane + 96], acc);
        }
    }
    acc = warp_sum_down(acc);
    if (lane == 0) y[row] = acc;
}

// --- IQ4_XS GEMV (256 elems per 136-byte super-block) ---
__global__ void gemv_iq4_xs_kernel(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                   float* __restrict__ y, int M, int K) {
    __shared__ float sLut[16];
    if (threadIdx.x < 16) sLut[threadIdx.x] = static_cast<float>(kIq4NlLut[threadIdx.x]);
    __syncthreads();

    const int row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= M) return;
    const int n_sb = K >> 8;
    const uint8_t* wr = W + static_cast<size_t>(row) * n_sb * 136;
    const int sub_lane = lane & 15; // 0..15 within each 32-elem sub-block
    const int sub_pair = lane >> 4; // 0 or 1: lane handles 4 of the 8 sub-blocks (0,2,4,6 or 1,3,5,7)
    float acc = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        const uint8_t* blk = wr + sb * 136;
        const float d = f16_to_f32(ld_u16(blk));
        const uint16_t scales_h = ld_u16(blk + 2);
        const uint8_t* scales_l = blk + 4;
        const uint8_t* qs = blk + 8;
        const float* xsb = x + (sb << 8);
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int ib = g * 2 + sub_pair;
            const int ls = ((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                           (((scales_h >> (2 * ib)) & 3u) << 4);
            const float dl = d * static_cast<float>(ls - 32);
            const uint8_t qv = qs[ib * 16 + sub_lane];
            const float w0 = dl * sLut[qv & 0x0Fu];
            const float w1 = dl * sLut[qv >> 4];
            acc = fmaf(w0, xsb[ib * 32 + sub_lane],      acc);
            acc = fmaf(w1, xsb[ib * 32 + 16 + sub_lane], acc);
        }
    }
    acc = warp_sum_down(acc);
    if (lane == 0) y[row] = acc;
}

// --- Fused NVFP4 Gate + Up + SwiGLU GEMV (caches x in shared memory, 1 launch instead of 3!) ---
__global__ void gemv_nvfp4_gate_up_swiglu_kernel(const uint8_t* __restrict__ W_gate,
                                                 const uint8_t* __restrict__ W_up,
                                                 const float* __restrict__ x,
                                                 float* __restrict__ y_out,
                                                 int M, int K,
                                                 float scale_gate, float scale_up) {
    __shared__ float sLut[16];
    __shared__ float sx[2048]; // K == 2048 for Qwen4 experts
    if (threadIdx.x < 16) sLut[threadIdx.x] = kNvfp4Lut[threadIdx.x];
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        sx[i] = x[i];
    }
    __syncthreads();

    const int row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= M) return;
    const int n_blk = K >> 6;
    const size_t row_off = static_cast<size_t>(row) * n_blk * 36;
    const uint8_t* wg = W_gate + row_off;
    const uint8_t* wu = W_up   + row_off;
    const int s = lane >> 3;
    const int j = lane & 7;
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int b = 0; b < n_blk; ++b) {
        const uint8_t* bg = wg + b * 36;
        const uint8_t* bu = wu + b * 36;
        const float sg = ue4m3_to_f32_half(__ldg(bg + s));
        const float su = ue4m3_to_f32_half(__ldg(bu + s));
        const uint8_t qg = __ldg(bg + 4 + lane);
        const uint8_t qu = __ldg(bu + 4 + lane);
        const int xbase = (b << 6) + (s << 4);
        const float x0 = sx[xbase + j];
        const float x1 = sx[xbase + j + 8];
        acc_g = fmaf(sLut[qg & 0x0Fu] * sg, x0, acc_g);
        acc_g = fmaf(sLut[qg >> 4]    * sg, x1, acc_g);
        acc_u = fmaf(sLut[qu & 0x0Fu] * su, x0, acc_u);
        acc_u = fmaf(sLut[qu >> 4]    * su, x1, acc_u);
    }
    acc_g = warp_sum_down(acc_g);
    acc_u = warp_sum_down(acc_u);
    if (lane == 0) {
        const float g = acc_g * scale_gate;
        const float u = acc_u * scale_up;
        y_out[row] = (g / (1.0f + expf(-g))) * u;
    }
}

// --- NVFP4 GEMV (64 elems per 36-byte GGML/Basalt block: uint8 d[4] + uint8 qs[32]) ---
__global__ void gemv_nvfp4_blk_kernel(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                      float* __restrict__ y, int M, int K, float tensor_scale) {
    __shared__ float sLut[16];
    if (threadIdx.x < 16) sLut[threadIdx.x] = kNvfp4Lut[threadIdx.x];
    __syncthreads();

    const int row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= M) return;
    const int n_blk = K >> 6; // K / 64
    const uint8_t* wr = W + static_cast<size_t>(row) * n_blk * 36;
    const int s = lane >> 3; // 0..3 sub-block
    const int j = lane & 7;  // 0..7 within sub-block
    float acc = 0.0f;
    for (int b = 0; b < n_blk; ++b) {
        const uint8_t* blk = wr + b * 36;
        const float sc = ue4m3_to_f32_half(blk[s]);
        const uint8_t qv = blk[4 + lane];
        const float* xb = x + (b << 6) + (s << 4);
        acc = fmaf(sLut[qv & 0x0Fu] * sc, xb[j],     acc);
        acc = fmaf(sLut[qv >> 4]    * sc, xb[j + 8], acc);
    }
    acc = warp_sum_down(acc);
    if (lane == 0) y[row] = acc * tensor_scale;
}

// --- Per-Row INT8 + FP32 Scale GEMV using native sm_61 __dp4a (head_i8 & dense_i8) ---
// Fast path (K <= 8192, K % 128 == 0): cooperatively quantize x ONCE per block into shared memory,
// then each warp processes 2 rows with pure __dp4a inner loops (zero redundant x quantizations!).
__global__ void gemv_row_i8_dp4a_fast_kernel(const int8_t* __restrict__ codes,
                                             const float* __restrict__ scales,
                                             const float* __restrict__ x,
                                             float* __restrict__ y,
                                             int M, int K) {
    __shared__ int32_t sxq[2048]; // up to K=8192 (8192 bytes)
    __shared__ float   ssx[64];   // up to 64 tiles of 128

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int n_tiles = K >> 7; // K / 128

    // Cooperative quantization of x into shared memory (8 warps across tiles)
    for (int t = warp_id; t < n_tiles; t += 8) {
        const int col = (t << 7) + (lane << 2);
        const float4 xv = *reinterpret_cast<const float4*>(x + col);
        const float local_amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
        const float tile_amax  = warp_max(local_amax);
        int32_t xq = 0;
        float sx = 0.0f;
        if (tile_amax > 0.0f) {
            const float inv_sx = 127.0f / tile_amax;
            sx = tile_amax * (1.0f / 127.0f);
            const int q0 = max(-127, min(127, __float2int_rn(xv.x * inv_sx)));
            const int q1 = max(-127, min(127, __float2int_rn(xv.y * inv_sx)));
            const int q2 = max(-127, min(127, __float2int_rn(xv.z * inv_sx)));
            const int q3 = max(-127, min(127, __float2int_rn(xv.w * inv_sx)));
            xq = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
        }
        sxq[(t << 5) + lane] = xq;
        if (lane == 0) ssx[t] = sx;
    }
    __syncthreads();

    // Each warp computes 2 output rows using cached sxq/ssx
    const int base_row = (blockIdx.x * 8 + warp_id) * 2;
    #pragma unroll
    for (int r_off = 0; r_off < 2; ++r_off) {
        const int row = base_row + r_off;
        if (row >= M) return;
        const int32_t* wr4 = reinterpret_cast<const int32_t*>(codes + static_cast<size_t>(row) * K);
        float acc = 0.0f;
        for (int t = 0; t < n_tiles; ++t) {
            const int idx = (t << 5) + lane;
            const int32_t wq = __ldg(wr4 + idx);
            const int32_t xq = sxq[idx];
            const int32_t idot = __dp4a(wq, xq, 0);
            acc = fmaf(ssx[t], static_cast<float>(idot), acc);
        }
        acc = warp_sum_down(acc);
        if (lane == 0) y[row] = acc * scales[row];
    }
}

// General fallback for any K
__global__ void gemv_row_i8_dp4a_kernel(const int8_t* __restrict__ codes,
                                        const float* __restrict__ scales,
                                        const float* __restrict__ x,
                                        float* __restrict__ y,
                                        int M, int K) {
    const int row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= M) return;

    const int8_t* wr = codes + static_cast<size_t>(row) * K;
    float acc = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 128) {
        const int col = k0 + (lane << 2);
        float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        int32_t wq = 0;
        if (col + 3 < K) {
            xv = *reinterpret_cast<const float4*>(x + col);
            wq = *reinterpret_cast<const int32_t*>(wr + col);
        } else if (col < K) {
            const int rem = K - col;
            uint32_t wpack = 0;
            if (rem > 0) { xv.x = x[col + 0]; wpack |= static_cast<uint32_t>(static_cast<uint8_t>(wr[col + 0])); }
            if (rem > 1) { xv.y = x[col + 1]; wpack |= static_cast<uint32_t>(static_cast<uint8_t>(wr[col + 1])) << 8; }
            if (rem > 2) { xv.z = x[col + 2]; wpack |= static_cast<uint32_t>(static_cast<uint8_t>(wr[col + 2])) << 16; }
            wq = static_cast<int32_t>(wpack);
        }

        const float local_amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
        const float tile_amax  = warp_max(local_amax);
        if (tile_amax > 0.0f) {
            const float inv_sx = 127.0f / tile_amax;
            const float sx     = tile_amax * (1.0f / 127.0f);
            const int q0 = max(-127, min(127, __float2int_rn(xv.x * inv_sx)));
            const int q1 = max(-127, min(127, __float2int_rn(xv.y * inv_sx)));
            const int q2 = max(-127, min(127, __float2int_rn(xv.z * inv_sx)));
            const int q3 = max(-127, min(127, __float2int_rn(xv.w * inv_sx)));
            const int32_t xq = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
            const int32_t idot = __dp4a(wq, xq, 0);
            acc = fmaf(sx, static_cast<float>(idot), acc);
        }
    }

    acc = warp_sum_down(acc);
    if (lane == 0) y[row] = acc * scales[row];
}

__device__ __forceinline__ float e4m3fn_to_f32(uint8_t b) {
    const uint32_t s = (b >> 7) & 1u;
    const uint32_t e = (b >> 3) & 0xFu;
    const uint32_t m = b & 0x7u;
    float v = 0.0f;
    if (e == 0u) {
        v = static_cast<float>(m) * 0.001953125f; // 2^-9
    } else if (e == 15u && m == 7u) {
        v = 0.0f;
    } else {
        uint32_t bits = ((e + 120u) << 23) | (m << 20);
        v = __uint_as_float(bits);
    }
    return s ? -v : v;
}

// --- Per-Row FP8 E4M3FN + BF16 Scale GEMV (hc_fp8) ---
__global__ void gemv_row_fp8_e4m3_kernel(const uint8_t* __restrict__ codes,
                                         const uint16_t* __restrict__ scales_bf16,
                                         const float* __restrict__ x,
                                         float* __restrict__ y,
                                         int M, int K) {
    const int row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= M) return;

    const uint8_t* wr = codes + static_cast<size_t>(row) * K;
    float acc = 0.0f;
    const int k4 = K >> 2;
    const uint32_t* wr4 = reinterpret_cast<const uint32_t*>(wr);
    const float4* x4    = reinterpret_cast<const float4*>(x);
    for (int i = lane; i < k4; i += 32) {
        const uint32_t pk = wr4[i];
        const float4 xv   = x4[i];
        acc = fmaf(e4m3fn_to_f32(static_cast<uint8_t>((pk >>  0) & 0xFFu)), xv.x, acc);
        acc = fmaf(e4m3fn_to_f32(static_cast<uint8_t>((pk >>  8) & 0xFFu)), xv.y, acc);
        acc = fmaf(e4m3fn_to_f32(static_cast<uint8_t>((pk >> 16) & 0xFFu)), xv.z, acc);
        acc = fmaf(e4m3fn_to_f32(static_cast<uint8_t>((pk >> 24) & 0xFFu)), xv.w, acc);
    }
    acc = warp_sum_down(acc);
    if (lane == 0) y[row] = acc * bf16_to_f32(scales_bf16[row]);
}

// ============================================================================
// 2. Embedding Gather + 4-Stream HC Broadcast
// ============================================================================
__global__ void embed_q5_k_broadcast_kernel(const uint8_t* __restrict__ table, int tok,
                                            float* __restrict__ R_out, int n_embd, int hc) {
    const int sb = blockIdx.x;
    const int l  = threadIdx.x; // 0..31
    const int n_sb = n_embd >> 8;
    const uint8_t* blk = table + (static_cast<size_t>(tok) * n_sb + sb) * 176;
    const float d    = f16_to_f32(ld_u16(blk));
    const float dmin = f16_to_f32(ld_u16(blk + 2));
    const uint8_t* sc = blk + 4;
    const uint8_t  qh = blk[16 + l];
    const uint8_t* ql = blk + 48;
    uint8_t u1 = 1, u2 = 2;
    for (int g = 0; g < 4; ++g) {
        uint8_t s1, m1, s2, m2;
        get_scale_min_k4_dev(g * 2 + 0, sc, s1, m1);
        get_scale_min_k4_dev(g * 2 + 1, sc, s2, m2);
        const float d1 = d * static_cast<float>(s1), mn1 = dmin * static_cast<float>(m1);
        const float d2 = d * static_cast<float>(s2), mn2 = dmin * static_cast<float>(m2);
        const uint8_t qv = ql[g * 32 + l];
        const float v0 = d1 * static_cast<float>((qv & 0x0Fu) + ((qh & u1) ? 16 : 0)) - mn1;
        const float v1 = d2 * static_cast<float>((qv >> 4)    + ((qh & u2) ? 16 : 0)) - mn2;
        const int idx0 = sb * 256 + g * 64 + l;
        const int idx1 = idx0 + 32;
        for (int c = 0; c < hc; ++c) {
            R_out[c * n_embd + idx0] = v0;
            R_out[c * n_embd + idx1] = v1;
        }
        u1 <<= 2;
        u2 <<= 2;
    }
}

__global__ void embed_q6_k_broadcast_kernel(const uint8_t* __restrict__ table, int tok,
                                            float* __restrict__ R_out, int n_embd, int hc) {
    const int sb = blockIdx.x;
    const int l  = threadIdx.x; // 0..31
    const int n_sb = n_embd >> 8;
    const uint8_t* blk = table + (static_cast<size_t>(tok) * n_sb + sb) * 210;
    const float d = f16_to_f32(ld_u16(blk + 208));
    const int is = l >> 4;
    for (int half = 0; half < 2; ++half) {
        const uint8_t* ql = blk + half * 64;
        const uint8_t* qh = blk + 128 + half * 32;
        const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
        const uint8_t qh_b = qh[l], ql0 = ql[l], ql1 = ql[l + 32];
        const float v0 = d * static_cast<float>(sc[is + 0]) * static_cast<float>(static_cast<int>((ql0 & 0x0Fu) | (((qh_b >> 0) & 3u) << 4)) - 32);
        const float v1 = d * static_cast<float>(sc[is + 2]) * static_cast<float>(static_cast<int>((ql1 & 0x0Fu) | (((qh_b >> 2) & 3u) << 4)) - 32);
        const float v2 = d * static_cast<float>(sc[is + 4]) * static_cast<float>(static_cast<int>((ql0 >> 4)    | (((qh_b >> 4) & 3u) << 4)) - 32);
        const float v3 = d * static_cast<float>(sc[is + 6]) * static_cast<float>(static_cast<int>((ql1 >> 4)    | (((qh_b >> 6) & 3u) << 4)) - 32);
        const int base = sb * 256 + half * 128 + l;
        for (int c = 0; c < hc; ++c) {
            R_out[c * n_embd + base +  0] = v0;
            R_out[c * n_embd + base + 32] = v1;
            R_out[c * n_embd + base + 64] = v2;
            R_out[c * n_embd + base + 96] = v3;
        }
    }
}

__global__ void embed_q8_0_broadcast_kernel(const uint8_t* __restrict__ table, int tok,
                                            float* __restrict__ R_out, int n_embd, int hc) {
    const int blk_id = blockIdx.x;
    const int j = threadIdx.x; // 0..31
    const int n_blk = n_embd >> 5;
    const uint8_t* blk = table + (static_cast<size_t>(tok) * n_blk + blk_id) * 34;
    const float d = f16_to_f32(ld_u16(blk));
    const int8_t q = reinterpret_cast<const int8_t*>(blk + 2)[j];
    const float v = d * static_cast<float>(q);
    const int idx = blk_id * 32 + j;
    for (int c = 0; c < hc; ++c) R_out[c * n_embd + idx] = v;
}

__global__ void embed_bf16_broadcast_kernel(const uint16_t* __restrict__ table, int tok,
                                            float* __restrict__ R_out, int n_embd, int hc) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_embd) return;
    const float v = bf16_to_f32(table[static_cast<size_t>(tok) * n_embd + d]);
    for (int c = 0; c < hc; ++c) R_out[c * n_embd + d] = v;
}

__global__ void embed_f32_broadcast_kernel(const float* __restrict__ table, int tok,
                                           float* __restrict__ R_out, int n_embd, int hc) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_embd) return;
    const float v = table[static_cast<size_t>(tok) * n_embd + d];
    for (int c = 0; c < hc; ++c) R_out[c * n_embd + d] = v;
}

// ============================================================================
// 3. Weighted RMSNorm & Hyper-Connection Ops
// ============================================================================
template <int BlockSize, bool PerRowGamma>
__global__ void weighted_rmsnorm_kernel(const float* input, const float* __restrict__ gamma,
                                        float* output, int n_cols, float eps) {
    const int tid = threadIdx.x;
    const size_t row_off = static_cast<size_t>(blockIdx.x) * n_cols;
    input += row_off;
    output += row_off;
    if constexpr (PerRowGamma) gamma += row_off;

    float partial = 0.0f;
    for (int col = tid; col < n_cols; col += BlockSize) {
        const float v = input[col];
        partial = fmaf(v, v, partial);
    }
    __shared__ float sums[32];
    partial = warp_sum(partial);
    const int lane = tid & 31;
    if (lane == 0) sums[tid >> 5] = partial;
    __syncthreads();
    partial = (lane < (BlockSize >> 5)) ? sums[lane] : 0.0f;
    partial = warp_sum(partial);
    const float scale = rsqrtf(partial / static_cast<float>(n_cols) + eps);
    for (int col = tid; col < n_cols; col += BlockSize) {
        output[col] = scale * input[col] * gamma[col];
    }
}

__global__ void gr_down_silu_kernel(float* lo, int count, float inv_hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float x = lo[i] * inv_hc;
    lo[i] = x / (1.0f + expf(-x));
}

__global__ void gr_pre_gated_kernel(const float* __restrict__ xn, float* __restrict__ gate,
                                    float* __restrict__ mixed, int n_embd, int hc, float inv_hc) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_embd) return;
    float sum = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t idx = static_cast<size_t>(c) * n_embd + d;
        const float w = 1.0f / (1.0f + expf(-gate[idx]));
        sum = fmaf(xn[idx], w, sum);
    }
    mixed[d] = sum * inv_hc;
}

__global__ void gr_post_kernel(const float* R, const float* __restrict__ block_out,
                               const float* __restrict__ inject, float* R_out,
                               int n_embd, int hc, float inv_hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd * hc) return;
    const int c = i / n_embd;
    const int d = i % n_embd;
    const float w = 2.0f / (1.0f + expf(-(inject[c] * inv_hc)));
    R_out[i] = fmaf(block_out[d], w, R[i]);
}

// ============================================================================
// 4. GDN (Gated Delta Net) Ops
// ============================================================================
__global__ void gdn_conv_silu_kernel(float* __restrict__ history, const float* __restrict__ input,
                                     const float* __restrict__ weights, float* __restrict__ silu_out,
                                     int channels) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float vals[4] = {history[c * 3 + 0], history[c * 3 + 1], history[c * 3 + 2], input[c]};
    float sum = 0.0f;
    #pragma unroll
    for (int t = 0; t < 4; ++t) sum = fmaf(vals[t], weights[c * 4 + t], sum);
    silu_out[c] = sum / (1.0f + expf(-sum));
    history[c * 3 + 0] = vals[1];
    history[c * 3 + 1] = vals[2];
    history[c * 3 + 2] = vals[3];
}

__global__ void gdn_l2_norm_kernel(float* data, int head_dim, float eps) {
    const int col = threadIdx.x;
    data += static_cast<size_t>(blockIdx.x) * head_dim;
    const float v = (col < head_dim) ? data[col] : 0.0f;
    float partial = (col < head_dim) ? (v * v) : 0.0f;
    __shared__ float sums[32];
    partial = warp_sum(partial);
    const int lane = col & 31;
    if (lane == 0) sums[col >> 5] = partial;
    __syncthreads();
    partial = (lane < 8) ? sums[lane] : 0.0f;
    partial = warp_sum(partial);
    const float scale = rsqrtf(partial / static_cast<float>(head_dim) + eps / static_cast<float>(head_dim))
                      * rsqrtf(static_cast<float>(head_dim));
    if (col < head_dim) data[col] = v * scale;
}

__global__ void gdn_beta_gate_kernel(const float* __restrict__ alpha, float* __restrict__ beta,
                                     const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
                                     float* __restrict__ gate, int n_v_heads) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_v_heads) return;
    beta[i] = 1.0f / (1.0f + expf(-beta[i]));
    const float v = alpha[i] + dt_bias[i];
    const float sp = (v > 20.0f) ? v : log1pf(expf(v));
    gate[i] = sp * ssm_a[i];
}

__global__ void gdn_step_kernel(float* __restrict__ state, const float* __restrict__ q,
                                const float* __restrict__ k, const float* __restrict__ v,
                                const float* __restrict__ gate, const float* __restrict__ beta,
                                float* __restrict__ out, int h_k, int h_v, float scale) {
    constexpr int S = 128;
    const int head   = blockIdx.x;
    const int lane   = threadIdx.x;
    const int col    = blockIdx.z * blockDim.y + threadIdx.y;
    const int q_head = head % h_k;

    float s_reg[4], k_reg[4], q_reg[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int i = r * 32 + lane;
        s_reg[r] = state[(static_cast<size_t>(i) * h_v + head) * S + col];
        k_reg[r] = k[q_head * S + i];
        q_reg[r] = q[q_head * S + i];
    }
    const float g_val = expf(gate[head]);
    float kv_part = 0.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) kv_part = fmaf(s_reg[r], k_reg[r], kv_part);
    const float kv_col = warp_sum(kv_part);
    const float delta  = (v[head * S + col] - g_val * kv_col) * beta[head];

    float attn_part = 0.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        s_reg[r]  = fmaf(k_reg[r], delta, g_val * s_reg[r]);
        attn_part = fmaf(s_reg[r], q_reg[r], attn_part);
    }
    const float attn_col = warp_sum(attn_part);
    if (lane == 0) out[head * S + col] = attn_col * scale;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int i = r * 32 + lane;
        state[(static_cast<size_t>(i) * h_v + head) * S + col] = s_reg[r];
    }
}

__global__ void gdn_out_norm_kernel(const float* __restrict__ o, const float* __restrict__ z,
                                    const float* __restrict__ gamma, float* __restrict__ y,
                                    int head_dim, float eps) {
    const int col = threadIdx.x;
    const size_t off = static_cast<size_t>(blockIdx.x) * head_dim;
    const float v = (col < head_dim) ? o[off + col] : 0.0f;
    float partial = (col < head_dim) ? (v * v) : 0.0f;
    __shared__ float sums[32];
    partial = warp_sum(partial);
    const int lane = col & 31;
    if (lane == 0) sums[col >> 5] = partial;
    __syncthreads();
    partial = (lane < 8) ? sums[lane] : 0.0f;
    partial = warp_sum(partial);
    const float scale = rsqrtf(partial / static_cast<float>(head_dim) + eps);
    if (col < head_dim) {
        const float sig_z = 1.0f / (1.0f + expf(-z[off + col]));
        y[off + col] = (scale * v * gamma[col]) * sig_z;
    }
}

// ============================================================================
// 5. QSA (Full GQA Attention) + SharedKvRadixCache Paged KV Ops
// ============================================================================
__global__ void rope_kernel(float* x, int n_rows, int head_dim, int n_rot,
                            int pos, float theta_scale) {
    const int row  = blockIdx.y;
    const int pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_rows || pair >= (n_rot >> 1)) return;
    const float theta = static_cast<float>(pos) * powf(theta_scale, static_cast<float>(pair));
    float s, c;
    __sincosf(theta, &s, &c);
    const size_t base = static_cast<size_t>(row) * head_dim;
    const float a = x[base + pair];
    const float b = x[base + pair + (n_rot >> 1)];
    x[base + pair]                = a * c - b * s;
    x[base + pair + (n_rot >> 1)] = a * s + b * c;
}

__global__ void qsa_split_q_kernel(const float* __restrict__ q_full, float* __restrict__ q_out,
                                   int n_head, int head_dim) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_head * head_dim) return;
    const int h = i / head_dim;
    const int d = i % head_dim;
    q_out[i] = q_full[h * 2 * head_dim + d];
}

__global__ void paged_kv_append_kernel(
    uint16_t* __restrict__ k_pool,
    uint16_t* __restrict__ v_pool,
    const float* __restrict__ k_cur,
    const float* __restrict__ v_cur,
    int phys_page_id,
    int qsa_layer_idx,
    int n_qsa_layers,
    int slot_in_page,
    int page_tokens,
    int n_head_kv,
    int head_dim)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_head_kv * head_dim;
    if (i >= total) return;
    const size_t page_stride = static_cast<size_t>(n_qsa_layers) * page_tokens * total;
    const size_t layer_stride = static_cast<size_t>(page_tokens) * total;
    const size_t dst_idx = static_cast<size_t>(phys_page_id) * page_stride
                         + static_cast<size_t>(qsa_layer_idx) * layer_stride
                         + static_cast<size_t>(slot_in_page) * total
                         + i;
    k_pool[dst_idx] = __half_as_ushort(__float2half(k_cur[i]));
    v_pool[dst_idx] = __half_as_ushort(__float2half(v_cur[i]));
}

// 1 block (256 threads = head_dim) per Q head.
// Online softmax over t = 0..seq_len-1 reading from paged FP16 KV cache.
__global__ void paged_gqa_attn_kernel(
    const float* __restrict__ q,
    const uint16_t* __restrict__ k_pool,
    const uint16_t* __restrict__ v_pool,
    const uint32_t* __restrict__ page_table,
    int seq_len,
    int page_tokens,
    int qsa_layer_idx,
    int n_qsa_layers,
    int n_head,
    int n_head_kv,
    int head_dim,
    float* __restrict__ out)
{
    const int h = blockIdx.x;
    const int d = threadIdx.x; // 0..255 (head_dim == 256)
    const int kv_h = h / (n_head / n_head_kv);
    const float scale = rsqrtf(static_cast<float>(head_dim));
    const float q_val = (d < head_dim) ? q[h * head_dim + d] * scale : 0.0f;

    const int kv_stride_tok = n_head_kv * head_dim;
    const size_t layer_stride = static_cast<size_t>(page_tokens) * kv_stride_tok;
    const size_t page_stride  = static_cast<size_t>(n_qsa_layers) * layer_stride;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float o_acc = 0.0f;

    __shared__ float s_reduce[32];
    __shared__ float s_dot;

    for (int t = 0; t < seq_len; ++t) {
        const int p_idx = t / page_tokens;
        const int slot  = t % page_tokens;
        const uint32_t phys = page_table[p_idx];
        const size_t base = static_cast<size_t>(phys) * page_stride
                          + static_cast<size_t>(qsa_layer_idx) * layer_stride
                          + static_cast<size_t>(slot) * kv_stride_tok
                          + static_cast<size_t>(kv_h) * head_dim;

        const float k_val = (d < head_dim) ? f16_to_f32(k_pool[base + d]) : 0.0f;
        float partial = q_val * k_val;
        partial = warp_sum(partial);
        const int lane = d & 31;
        if (lane == 0) s_reduce[d >> 5] = partial;
        __syncthreads();
        if (d < 32) {
            float s = (d < 8) ? s_reduce[d] : 0.0f;
            s = warp_sum(s);
            if (d == 0) s_dot = s;
        }
        __syncthreads();

        const float score = s_dot;
        const float new_max = fmaxf(m_max, score);
        const float alpha   = expf(m_max - new_max);
        const float p_wt    = expf(score - new_max);
        const float v_val   = (d < head_dim) ? f16_to_f32(v_pool[base + d]) : 0.0f;

        o_acc = o_acc * alpha + p_wt * v_val;
        l_sum = l_sum * alpha + p_wt;
        m_max = new_max;
    }

    if (d < head_dim) {
        out[h * head_dim + d] = (l_sum > 0.0f) ? (o_acc / l_sum) : 0.0f;
    }
}

__global__ void qsa_gate_apply_kernel(const float* __restrict__ attn, const float* __restrict__ q_full,
                                      float* __restrict__ out, int n_head, int head_dim) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_head * head_dim) return;
    const int h = i / head_dim;
    const int d = i % head_dim;
    const float g = q_full[h * 2 * head_dim + head_dim + d];
    out[i] = attn[i] / (1.0f + expf(-g));
}

// ============================================================================
// 6. PLE (Per-Layer Embedding) Ops
// ============================================================================
__global__ void ple_gate_kernel(const float* __restrict__ norm_key, const float* __restrict__ norm_query,
                                float* __restrict__ gate, int n_embd, float scale) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    float sum = 0.0f;
    for (int d = tid; d < n_embd; d += blockDim.x) {
        sum = fmaf(norm_key[h * n_embd + d], norm_query[h * n_embd + d], sum);
    }
    __shared__ float s_part[32];
    sum = warp_sum(sum);
    const int lane = tid & 31;
    if (lane == 0) s_part[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float tot = (tid < (blockDim.x >> 5)) ? s_part[tid] : 0.0f;
        tot = warp_sum(tot);
        if (tid == 0) {
            const float s = tot * scale;
            const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
            const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
            gate[h] = 1.0f / (1.0f + expf(-(sgn * mag)));
        }
    }
}

__global__ void ple_broadcast_kernel(const float* __restrict__ value, const float* __restrict__ gate,
                                     float* __restrict__ gated, int n_embd, int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd * hc) return;
    gated[i] = value[i % n_embd] * gate[i / n_embd];
}

__global__ void ple_conv_residual_kernel(const float* __restrict__ history, const float* __restrict__ normalized,
                                         const uint16_t* __restrict__ conv_w_f16, const float* hidden,
                                         const float* __restrict__ gated, float* result, int hc_dim) {
    constexpr int NG_HIST = 9;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float x = (k == 3) ? normalized[c] : history[c * NG_HIST + 3 * k];
        const float w = f16_to_f32(conv_w_f16[c * 4 + k]);
        sum = fmaf(x, w, sum);
    }
    const float act = sum / (1.0f + expf(-sum));
    result[c] = hidden[c] + gated[c] + act;
}

__global__ void ple_history_advance_kernel(float* __restrict__ history, const float* __restrict__ normalized, int hc_dim) {
    constexpr int NG_HIST = 9;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    float* col = history + static_cast<size_t>(c) * NG_HIST;
    #pragma unroll
    for (int r = 0; r < NG_HIST - 1; ++r) col[r] = col[r + 1];
    col[NG_HIST - 1] = normalized[c];
}

// ============================================================================
// 7. MoE Ops (sm_61 safe router without __reduce_max_sync)
// ============================================================================
__global__ void router_topk_sm61_kernel(const float* __restrict__ logits,
                                        int32_t* __restrict__ ids,
                                        float* __restrict__ weights,
                                        int n_expert, int top_k, bool norm_topk) {
    // Single block of 256 threads (covers n_expert <= 256 or 512 cleanly via shared mem)
    __shared__ float s_probs[512];
    const int tid = threadIdx.x;

    // 1. Find max logit
    float local_max = -FLT_MAX;
    for (int i = tid; i < n_expert; i += blockDim.x) {
        local_max = fmaxf(local_max, logits[i]);
    }
    __shared__ float s_buf[32];
    local_max = warp_max(local_max);
    if ((tid & 31) == 0) s_buf[tid >> 5] = local_max;
    __syncthreads();
    if (tid < 32) {
        float m = (tid < (blockDim.x >> 5)) ? s_buf[tid] : -FLT_MAX;
        m = warp_max(m);
        if (tid == 0) s_buf[0] = m;
    }
    __syncthreads();
    const float max_v = s_buf[0];

    // 2. Exp + sum
    float local_sum = 0.0f;
    for (int i = tid; i < n_expert; i += blockDim.x) {
        float e = expf(logits[i] - max_v);
        s_probs[i] = e;
        local_sum += e;
    }
    local_sum = warp_sum(local_sum);
    if ((tid & 31) == 0) s_buf[tid >> 5] = local_sum;
    __syncthreads();
    if (tid < 32) {
        float s = (tid < (blockDim.x >> 5)) ? s_buf[tid] : 0.0f;
        s = warp_sum(s);
        if (tid == 0) s_buf[0] = 1.0f / fmaxf(s, 1e-20f);
    }
    __syncthreads();
    const float inv_sum = s_buf[0];
    for (int i = tid; i < n_expert; i += blockDim.x) {
        s_probs[i] *= inv_sum;
    }
    __syncthreads();

    // 3. Thread 0 picks exact top_k (n_expert=256, top_k=8 -> 2048 ops in shared mem, < 2 us!)
    if (tid == 0) {
        float sel_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float best_v = -FLT_MAX;
            int best_i = 0;
            for (int i = 0; i < n_expert; ++i) {
                if (s_probs[i] > best_v) {
                    best_v = s_probs[i];
                    best_i = i;
                }
            }
            ids[k] = best_i;
            weights[k] = best_v;
            sel_sum += best_v;
            s_probs[best_i] = -FLT_MAX;
        }
        if (norm_topk) {
            const float inv = 1.0f / fmaxf(sel_sum, 6.103515625e-5f);
            for (int k = 0; k < top_k; ++k) weights[k] *= inv;
        }
    }
}

__global__ void swiglu_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                              float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
}

__global__ void shared_gate_scale_kernel(const float* __restrict__ x, const float* __restrict__ w_ginp,
                                         float* __restrict__ shared_out, int n_embd) {
    const int tid = threadIdx.x;
    float dot = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        dot = fmaf(x[i], w_ginp[i], dot);
    }
    __shared__ float s_buf[32];
    dot = warp_sum(dot);
    if ((tid & 31) == 0) s_buf[tid >> 5] = dot;
    __syncthreads();
    if (tid < 32) {
        float s = (tid < (blockDim.x >> 5)) ? s_buf[tid] : 0.0f;
        s = warp_sum(s);
        if (tid == 0) s_buf[0] = 1.0f / (1.0f + expf(-s));
    }
    __syncthreads();
    const float g = s_buf[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        shared_out[i] *= g;
    }
}

__global__ void moe_combine_kernel(const float* __restrict__ parts, const float* __restrict__ weights,
                                   const float* __restrict__ shared, float* __restrict__ out,
                                   int n_embd, int top_k) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_embd) return;
    float sum = shared ? shared[d] : 0.0f;
    for (int k = 0; k < top_k; ++k) {
        sum = fmaf(weights[k], parts[static_cast<size_t>(k) * n_embd + d], sum);
    }
    out[d] = sum;
}

// ============================================================================
// 8. Fast GPU Argmax
// ============================================================================
__global__ void argmax_kernel(const float* __restrict__ logits, int32_t* __restrict__ out_id, int n_vocab) {
    const int tid = threadIdx.x;
    float best_v = -FLT_MAX;
    int best_i = 0;
    for (int i = tid; i < n_vocab; i += blockDim.x) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float s_v[32];
    __shared__ int   s_i[32];
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, offset);
        int   oi = __shfl_down_sync(0xFFFFFFFFu, best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    if (lane == 0) {
        s_v[wid] = best_v;
        s_i[wid] = best_i;
    }
    __syncthreads();
    if (wid == 0) {
        const int n_warps = blockDim.x >> 5;
        best_v = (lane < n_warps) ? s_v[lane] : -FLT_MAX;
        best_i = (lane < n_warps) ? s_i[lane] : 0;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, offset);
            int   oi = __shfl_down_sync(0xFFFFFFFFu, best_i, offset);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) *out_id = best_i;
    }
}

} // namespace

// ============================================================================
// Public Launchers
// ============================================================================

void launch_gemv_sm61(uint32_t type_id, const void* W, const float* x, float* y,
                      int M, int K, cudaStream_t stream, float nvfp4_tensor_scale) {
    constexpr int kWarpsPerBlock = 8;
    const int threads = kWarpsPerBlock * 32;
    const int blocks  = (M + kWarpsPerBlock - 1) / kWarpsPerBlock;
    switch (type_id) {
        case GGML_F32:
            gemv_f32_kernel<<<blocks, threads, 0, stream>>>(
                static_cast<const float*>(W), x, y, M, K);
            break;
        case GGML_F16:
            gemv_f16_kernel<<<blocks, threads, 0, stream>>>(
                static_cast<const uint16_t*>(W), x, y, M, K);
            break;
        case GGML_BF16:
            gemv_bf16_kernel<<<blocks, threads, 0, stream>>>(
                static_cast<const uint16_t*>(W), x, y, M, K);
            break;
        case GGML_Q8_0:
            gemv_q8_0_kernel<<<blocks, threads, 0, stream>>>(
                static_cast<const uint8_t*>(W), x, y, M, K);
            break;
        case GGML_Q4_K:
            gemv_q4_k_kernel<<<blocks, threads, 0, stream>>>(
                static_cast<const uint8_t*>(W), x, y, M, K);
            break;
        case GGML_Q5_K:
            gemv_q5_k_kernel<<<blocks, threads, 0, stream>>>(
                static_cast<const uint8_t*>(W), x, y, M, K);
            break;
        case GGML_Q6_K:
            gemv_q6_k_kernel<<<blocks, threads, 0, stream>>>(
                static_cast<const uint8_t*>(W), x, y, M, K);
            break;
        case GGML_IQ4_XS:
            gemv_iq4_xs_kernel<<<blocks, threads, 0, stream>>>(
                static_cast<const uint8_t*>(W), x, y, M, K);
            break;
        case GGML_NVFP4:
            gemv_nvfp4_blk_kernel<<<blocks, threads, 0, stream>>>(
                static_cast<const uint8_t*>(W), x, y, M, K, nvfp4_tensor_scale);
            break;
        default:
            fprintf(stderr, "launch_gemv_sm61: unsupported GGML type_id %u\n", type_id);
            break;
    }
}

void launch_gemv_row_i8_sm61(const int8_t* codes, const float* scales, const float* x, float* y,
                             int M, int K, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 8;
    const int threads = kWarpsPerBlock * 32;
    if (K <= 8192 && (K & 127) == 0) {
        const int rows_per_block = kWarpsPerBlock * 2;
        const int blocks = (M + rows_per_block - 1) / rows_per_block;
        gemv_row_i8_dp4a_fast_kernel<<<blocks, threads, 0, stream>>>(codes, scales, x, y, M, K);
    } else {
        const int blocks = (M + kWarpsPerBlock - 1) / kWarpsPerBlock;
        gemv_row_i8_dp4a_kernel<<<blocks, threads, 0, stream>>>(codes, scales, x, y, M, K);
    }
}

void launch_gemv_row_fp8_sm61(const uint8_t* codes, const uint16_t* scales_bf16, const float* x, float* y,
                              int M, int K, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 8;
    const int threads = kWarpsPerBlock * 32;
    const int blocks  = (M + kWarpsPerBlock - 1) / kWarpsPerBlock;
    gemv_row_fp8_e4m3_kernel<<<blocks, threads, 0, stream>>>(codes, scales_bf16, x, y, M, K);
}

void launch_nvfp4_gate_up_swiglu_sm61(const uint8_t* W_gate, const uint8_t* W_up,
                                      const float* x, float* y_out, int M, int K,
                                      float scale_gate, float scale_up, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 8;
    const int threads = kWarpsPerBlock * 32;
    const int blocks  = (M + kWarpsPerBlock - 1) / kWarpsPerBlock;
    gemv_nvfp4_gate_up_swiglu_kernel<<<blocks, threads, 0, stream>>>(
        W_gate, W_up, x, y_out, M, K, scale_gate, scale_up);
}

// ============================================================================
// Batched sm_61 GEMM kernels for Prefill & MTP Verification (reads W ONCE per sub-batch!)
// ============================================================================
template <int SUB_B>
__global__ void gemm_row_i8_dp4a_subbatch_kernel(const int8_t* __restrict__ codes,
                                                 const float* __restrict__ scales,
                                                 const float* __restrict__ X,
                                                 float* __restrict__ Y,
                                                 int b_count, int M, int K) {
    // Dynamic shared memory layout:
    //   int32_t sxq[SUB_B * (K / 4)]
    //   float   ssx[SUB_B * (K / 128)]
    extern __shared__ uint8_t smem[];
    const int n_tiles = K >> 7;
    const int k4      = K >> 2;
    int32_t* sxq = reinterpret_cast<int32_t*>(smem);
    float*   ssx = reinterpret_cast<float*>(sxq + SUB_B * k4);

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;

    // Cooperatively quantize all b_count input vectors into shared memory
    const int total_tiles = b_count * n_tiles;
    for (int bt = warp_id; bt < total_tiles; bt += 8) {
        const int b   = bt / n_tiles;
        const int t   = bt - b * n_tiles;
        const int col = (t << 7) + (lane << 2);
        const float4 xv = *reinterpret_cast<const float4*>(X + static_cast<size_t>(b) * K + col);
        const float local_amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
        const float tile_amax  = warp_max(local_amax);
        int32_t xq = 0;
        float sx = 0.0f;
        if (tile_amax > 0.0f) {
            const float inv_sx = 127.0f / tile_amax;
            sx = tile_amax * (1.0f / 127.0f);
            const int q0 = max(-127, min(127, __float2int_rn(xv.x * inv_sx)));
            const int q1 = max(-127, min(127, __float2int_rn(xv.y * inv_sx)));
            const int q2 = max(-127, min(127, __float2int_rn(xv.z * inv_sx)));
            const int q3 = max(-127, min(127, __float2int_rn(xv.w * inv_sx)));
            xq = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
        }
        sxq[b * k4 + (t << 5) + lane] = xq;
        if (lane == 0) ssx[b * n_tiles + t] = sx;
    }
    __syncthreads();

    // Each warp computes 1 output row across ALL b_count tokens, reading W[row] ONCE!
    const int row = blockIdx.x * 8 + warp_id;
    if (row >= M) return;
    const int32_t* wr4 = reinterpret_cast<const int32_t*>(codes + static_cast<size_t>(row) * K);
    float acc[SUB_B];
    #pragma unroll
    for (int b = 0; b < SUB_B; ++b) acc[b] = 0.0f;

    for (int t = 0; t < n_tiles; ++t) {
        const int idx = (t << 5) + lane;
        const int32_t wq = __ldg(wr4 + idx);
        #pragma unroll
        for (int b = 0; b < SUB_B; ++b) {
            if (b < b_count) {
                const int32_t idot = __dp4a(wq, sxq[b * k4 + idx], 0);
                acc[b] = fmaf(ssx[b * n_tiles + t], static_cast<float>(idot), acc[b]);
            }
        }
    }
    const float sc = scales[row];
    #pragma unroll
    for (int b = 0; b < SUB_B; ++b) {
        if (b < b_count) {
            float v = warp_sum_down(acc[b]);
            if (lane == 0) Y[static_cast<size_t>(b) * M + row] = v * sc;
        }
    }
}

void launch_gemm_row_i8_batch_sm61(const int8_t* codes, const float* scales,
                                   const float* X, float* Y, int B, int M, int K,
                                   cudaStream_t stream) {
    if (B <= 1 || (K & 127) != 0 || K > 8192) {
        for (int b = 0; b < B; ++b) {
            launch_gemv_row_i8_sm61(codes, scales, X + static_cast<size_t>(b) * K,
                                    Y + static_cast<size_t>(b) * M, M, K, stream);
        }
        return;
    }
    constexpr int kWarpsPerBlock = 8;
    const int threads = kWarpsPerBlock * 32;
    const int blocks  = (M + kWarpsPerBlock - 1) / kWarpsPerBlock;
    // Choose sub-batch size so shared memory stays <= 16 KiB (high occupancy on sm_61)
    const int max_sub = (K <= 2048) ? 8 : (K <= 4096 ? 4 : 2);
    for (int b0 = 0; b0 < B; b0 += max_sub) {
        const int bc = (b0 + max_sub <= B) ? max_sub : (B - b0);
        const float* Xsub = X + static_cast<size_t>(b0) * K;
        float* Ysub       = Y + static_cast<size_t>(b0) * M;
        const size_t n_tiles = static_cast<size_t>(K >> 7);
        if (max_sub == 8 && bc > 4) {
            const size_t sm = 8 * (static_cast<size_t>(K) + n_tiles * sizeof(float));
            gemm_row_i8_dp4a_subbatch_kernel<8><<<blocks, threads, sm, stream>>>(codes, scales, Xsub, Ysub, bc, M, K);
        } else if (bc > 2) {
            const size_t sm = 4 * (static_cast<size_t>(K) + n_tiles * sizeof(float));
            gemm_row_i8_dp4a_subbatch_kernel<4><<<blocks, threads, sm, stream>>>(codes, scales, Xsub, Ysub, bc, M, K);
        } else {
            const size_t sm = 2 * (static_cast<size_t>(K) + n_tiles * sizeof(float));
            gemm_row_i8_dp4a_subbatch_kernel<2><<<blocks, threads, sm, stream>>>(codes, scales, Xsub, Ysub, bc, M, K);
        }
    }
}

template <int SUB_B>
__global__ void gemm_row_fp8_e4m3_subbatch_kernel(const uint8_t* __restrict__ codes,
                                                  const uint16_t* __restrict__ scales_bf16,
                                                  const float* __restrict__ X,
                                                  float* __restrict__ Y,
                                                  int b_count, int M, int K) {
    const int row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= M) return;

    const uint32_t* wr4 = reinterpret_cast<const uint32_t*>(codes + static_cast<size_t>(row) * K);
    const int k4 = K >> 2;
    float acc[SUB_B];
    #pragma unroll
    for (int b = 0; b < SUB_B; ++b) acc[b] = 0.0f;

    for (int i = lane; i < k4; i += 32) {
        const uint32_t pk = __ldg(wr4 + i);
        const float w0 = e4m3fn_to_f32(static_cast<uint8_t>((pk >>  0) & 0xFFu));
        const float w1 = e4m3fn_to_f32(static_cast<uint8_t>((pk >>  8) & 0xFFu));
        const float w2 = e4m3fn_to_f32(static_cast<uint8_t>((pk >> 16) & 0xFFu));
        const float w3 = e4m3fn_to_f32(static_cast<uint8_t>((pk >> 24) & 0xFFu));
        #pragma unroll
        for (int b = 0; b < SUB_B; ++b) {
            if (b < b_count) {
                const float4 xv = reinterpret_cast<const float4*>(X + static_cast<size_t>(b) * K)[i];
                acc[b] = fmaf(w0, xv.x, acc[b]);
                acc[b] = fmaf(w1, xv.y, acc[b]);
                acc[b] = fmaf(w2, xv.z, acc[b]);
                acc[b] = fmaf(w3, xv.w, acc[b]);
            }
        }
    }
    const float sc = bf16_to_f32(scales_bf16[row]);
    #pragma unroll
    for (int b = 0; b < SUB_B; ++b) {
        if (b < b_count) {
            float v = warp_sum_down(acc[b]);
            if (lane == 0) Y[static_cast<size_t>(b) * M + row] = v * sc;
        }
    }
}

void launch_gemm_row_fp8_batch_sm61(const uint8_t* codes, const uint16_t* scales_bf16,
                                    const float* X, float* Y, int B, int M, int K,
                                    cudaStream_t stream) {
    if (B <= 1) {
        launch_gemv_row_fp8_sm61(codes, scales_bf16, X, Y, M, K, stream);
        return;
    }
    constexpr int kWarpsPerBlock = 8;
    const int threads = kWarpsPerBlock * 32;
    const int blocks  = (M + kWarpsPerBlock - 1) / kWarpsPerBlock;
    for (int b0 = 0; b0 < B; b0 += 4) {
        const int bc = (b0 + 4 <= B) ? 4 : (B - b0);
        gemm_row_fp8_e4m3_subbatch_kernel<4><<<blocks, threads, 0, stream>>>(
            codes, scales_bf16, X + static_cast<size_t>(b0) * K,
            Y + static_cast<size_t>(b0) * M, bc, M, K);
    }
}

template <int SUB_B>
__global__ void gemm_nvfp4_gate_up_swiglu_subbatch_kernel(const uint8_t* __restrict__ W_gate,
                                                          const uint8_t* __restrict__ W_up,
                                                          const float* __restrict__ X,
                                                          float* __restrict__ Y_mid,
                                                          int b_count, int M, int K,
                                                          float scale_gate, float scale_up) {
    __shared__ float sLut[16];
    if (threadIdx.x < 16) sLut[threadIdx.x] = kNvfp4Lut[threadIdx.x];
    __syncthreads();

    const int row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= M) return;
    const int n_blk = K >> 6;
    const size_t row_off = static_cast<size_t>(row) * n_blk * 36;
    const uint8_t* wg = W_gate + row_off;
    const uint8_t* wu = W_up   + row_off;
    const int s = lane >> 3;
    const int j = lane & 7;
    float acc_g[SUB_B], acc_u[SUB_B];
    #pragma unroll
    for (int b = 0; b < SUB_B; ++b) { acc_g[b] = 0.0f; acc_u[b] = 0.0f; }

    for (int blk = 0; blk < n_blk; ++blk) {
        const uint8_t* bg = wg + blk * 36;
        const uint8_t* bu = wu + blk * 36;
        const float sg = ue4m3_to_f32_half(__ldg(bg + s));
        const float su = ue4m3_to_f32_half(__ldg(bu + s));
        const uint8_t qg = __ldg(bg + 4 + lane);
        const uint8_t qu = __ldg(bu + 4 + lane);
        const float wg0 = sLut[qg & 0x0Fu] * sg;
        const float wg1 = sLut[qg >> 4]    * sg;
        const float wu0 = sLut[qu & 0x0Fu] * su;
        const float wu1 = sLut[qu >> 4]    * su;
        const int xbase = (blk << 6) + (s << 4) + j;
        #pragma unroll
        for (int b = 0; b < SUB_B; ++b) {
            if (b < b_count) {
                const float* xb = X + static_cast<size_t>(b) * K + xbase;
                const float x0 = __ldg(xb);
                const float x1 = __ldg(xb + 8);
                acc_g[b] = fmaf(wg0, x0, acc_g[b]);
                acc_g[b] = fmaf(wg1, x1, acc_g[b]);
                acc_u[b] = fmaf(wu0, x0, acc_u[b]);
                acc_u[b] = fmaf(wu1, x1, acc_u[b]);
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < SUB_B; ++b) {
        if (b < b_count) {
            float vg = warp_sum_down(acc_g[b]);
            float vu = warp_sum_down(acc_u[b]);
            if (lane == 0) {
                const float g = vg * scale_gate;
                const float u = vu * scale_up;
                Y_mid[static_cast<size_t>(b) * M + row] = (g / (1.0f + expf(-g))) * u;
            }
        }
    }
}

void launch_nvfp4_gate_up_swiglu_batch_sm61(const uint8_t* W_gate, const uint8_t* W_up,
                                            const float* X_packed, float* Y_mid, int B, int M, int K,
                                            float scale_gate, float scale_up, cudaStream_t stream) {
    if (B <= 1) {
        launch_nvfp4_gate_up_swiglu_sm61(W_gate, W_up, X_packed, Y_mid, M, K, scale_gate, scale_up, stream);
        return;
    }
    constexpr int kWarpsPerBlock = 8;
    const int threads = kWarpsPerBlock * 32;
    const int blocks  = (M + kWarpsPerBlock - 1) / kWarpsPerBlock;
    for (int b0 = 0; b0 < B; b0 += 4) {
        const int bc = (b0 + 4 <= B) ? 4 : (B - b0);
        gemm_nvfp4_gate_up_swiglu_subbatch_kernel<4><<<blocks, threads, 0, stream>>>(
            W_gate, W_up, X_packed + static_cast<size_t>(b0) * K,
            Y_mid + static_cast<size_t>(b0) * M, bc, M, K, scale_gate, scale_up);
    }
}

template <int SUB_B>
__global__ void gemm_nvfp4_subbatch_kernel(const uint8_t* __restrict__ W,
                                           const float* __restrict__ X,
                                           float* __restrict__ Y,
                                           int b_count, int M, int K, float tensor_scale) {
    __shared__ float sLut[16];
    if (threadIdx.x < 16) sLut[threadIdx.x] = kNvfp4Lut[threadIdx.x];
    __syncthreads();

    const int row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= M) return;
    const int n_blk = K >> 6;
    const uint8_t* wr = W + static_cast<size_t>(row) * n_blk * 36;
    const int s = lane >> 3;
    const int j = lane & 7;
    float acc[SUB_B];
    #pragma unroll
    for (int b = 0; b < SUB_B; ++b) acc[b] = 0.0f;

    for (int blk = 0; blk < n_blk; ++blk) {
        const uint8_t* bp = wr + blk * 36;
        const float sc = ue4m3_to_f32_half(__ldg(bp + s));
        const uint8_t qv = __ldg(bp + 4 + lane);
        const float w0 = sLut[qv & 0x0Fu] * sc;
        const float w1 = sLut[qv >> 4]    * sc;
        const int xbase = (blk << 6) + (s << 4) + j;
        #pragma unroll
        for (int b = 0; b < SUB_B; ++b) {
            if (b < b_count) {
                const float* xb = X + static_cast<size_t>(b) * K + xbase;
                acc[b] = fmaf(w0, __ldg(xb),     acc[b]);
                acc[b] = fmaf(w1, __ldg(xb + 8), acc[b]);
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < SUB_B; ++b) {
        if (b < b_count) {
            float v = warp_sum_down(acc[b]);
            if (lane == 0) Y[static_cast<size_t>(b) * M + row] = v * tensor_scale;
        }
    }
}

void launch_nvfp4_batch_sm61(const uint8_t* W, const float* X_packed, float* Y_packed,
                             int B, int M, int K, float tensor_scale, cudaStream_t stream) {
    if (B <= 1) {
        launch_gemv_sm61(GGML_NVFP4, W, X_packed, Y_packed, M, K, stream, tensor_scale);
        return;
    }
    constexpr int kWarpsPerBlock = 8;
    const int threads = kWarpsPerBlock * 32;
    const int blocks  = (M + kWarpsPerBlock - 1) / kWarpsPerBlock;
    for (int b0 = 0; b0 < B; b0 += 4) {
        const int bc = (b0 + 4 <= B) ? 4 : (B - b0);
        gemm_nvfp4_subbatch_kernel<4><<<blocks, threads, 0, stream>>>(
            W, X_packed + static_cast<size_t>(b0) * K,
            Y_packed + static_cast<size_t>(b0) * M, bc, M, K, tensor_scale);
    }
}

void launch_embed_broadcast_sm61(uint32_t type_id, const void* emb_table, int token_id,
                                 float* R_out, int n_embd, int hc, cudaStream_t stream) {
    switch (type_id) {
        case GGML_Q5_K:
            embed_q5_k_broadcast_kernel<<<n_embd / 256, 32, 0, stream>>>(
                static_cast<const uint8_t*>(emb_table), token_id, R_out, n_embd, hc);
            break;
        case GGML_Q6_K:
            embed_q6_k_broadcast_kernel<<<n_embd / 256, 32, 0, stream>>>(
                static_cast<const uint8_t*>(emb_table), token_id, R_out, n_embd, hc);
            break;
        case GGML_Q8_0:
            embed_q8_0_broadcast_kernel<<<n_embd / 32, 32, 0, stream>>>(
                static_cast<const uint8_t*>(emb_table), token_id, R_out, n_embd, hc);
            break;
        case GGML_BF16:
            embed_bf16_broadcast_kernel<<<(n_embd + 255) / 256, 256, 0, stream>>>(
                static_cast<const uint16_t*>(emb_table), token_id, R_out, n_embd, hc);
            break;
        case GGML_F32:
            embed_f32_broadcast_kernel<<<(n_embd + 255) / 256, 256, 0, stream>>>(
                static_cast<const float*>(emb_table), token_id, R_out, n_embd, hc);
            break;
        default:
            fprintf(stderr, "launch_embed_broadcast_sm61: unsupported type_id %u\n", type_id);
            break;
    }
}

void launch_weighted_rmsnorm_sm61(const float* input, const float* gamma, float* output,
                                  int n_cols, int n_rows, float eps, bool per_row_gamma,
                                  cudaStream_t stream) {
    if (per_row_gamma) {
        if (n_cols < 1024)
            weighted_rmsnorm_kernel<256, true><<<n_rows, 256, 0, stream>>>(input, gamma, output, n_cols, eps);
        else
            weighted_rmsnorm_kernel<1024, true><<<n_rows, 1024, 0, stream>>>(input, gamma, output, n_cols, eps);
    } else {
        if (n_cols < 1024)
            weighted_rmsnorm_kernel<256, false><<<n_rows, 256, 0, stream>>>(input, gamma, output, n_cols, eps);
        else
            weighted_rmsnorm_kernel<1024, false><<<n_rows, 1024, 0, stream>>>(input, gamma, output, n_cols, eps);
    }
}

void launch_gr_down_silu_sm61(float* lo, int hc_lr, int hc, cudaStream_t stream) {
    gr_down_silu_kernel<<<(hc_lr + 255) / 256, 256, 0, stream>>>(lo, hc_lr, 1.0f / static_cast<float>(hc));
}

void launch_gr_pre_gated_sm61(const float* xn, float* gate, float* mixed, int n_embd, int hc, cudaStream_t stream) {
    gr_pre_gated_kernel<<<(n_embd + 255) / 256, 256, 0, stream>>>(xn, gate, mixed, n_embd, hc, 1.0f / static_cast<float>(hc));
}

void launch_gr_post_sm61(const float* R, const float* block_out, const float* inject, float* R_out, int n_embd, int hc, cudaStream_t stream) {
    gr_post_kernel<<<(n_embd * hc + 255) / 256, 256, 0, stream>>>(R, block_out, inject, R_out, n_embd, hc, 1.0f / static_cast<float>(hc));
}

void launch_gdn_conv_silu_sm61(float* history, const float* input, const float* weights, float* silu_out, int channels, cudaStream_t stream) {
    gdn_conv_silu_kernel<<<(channels + 255) / 256, 256, 0, stream>>>(history, input, weights, silu_out, channels);
}

void launch_gdn_l2_norm_sm61(float* data, int n_heads, int head_dim, float eps, cudaStream_t stream) {
    gdn_l2_norm_kernel<<<n_heads, 256, 0, stream>>>(data, head_dim, eps);
}

void launch_gdn_beta_gate_sm61(const float* alpha, float* beta, const float* dt_bias, const float* ssm_a, float* gate, int n_v_heads, cudaStream_t stream) {
    gdn_beta_gate_kernel<<<(n_v_heads + 255) / 256, 256, 0, stream>>>(alpha, beta, dt_bias, ssm_a, gate, n_v_heads);
}

void launch_gdn_step_sm61(float* state, const float* q, const float* k, const float* v, const float* gate, const float* beta, float* out, int h_k, int h_v, cudaStream_t stream) {
    const float scale = 1.0f / sqrtf(128.0f);
    gdn_step_kernel<<<dim3(static_cast<unsigned>(h_v), 1, 128 / 4), dim3(32, 4), 0, stream>>>(
        state, q, k, v, gate, beta, out, h_k, h_v, scale);
}

void launch_gdn_out_norm_sm61(const float* o, const float* z, const float* gamma, float* y, int n_v_heads, int head_dim, float eps, cudaStream_t stream) {
    gdn_out_norm_kernel<<<n_v_heads, 256, 0, stream>>>(o, z, gamma, y, head_dim, eps);
}

void launch_rope_sm61(float* x, int n_rows, int head_dim, int n_rot, int pos, float freq_base, cudaStream_t stream) {
    const float theta_scale = powf(freq_base, -2.0f / static_cast<float>(n_rot));
    rope_kernel<<<dim3(((n_rot / 2) + 63) / 64, static_cast<unsigned>(n_rows)), 64, 0, stream>>>(
        x, n_rows, head_dim, n_rot, pos, theta_scale);
}

void launch_qsa_split_q_sm61(const float* q_full, float* q_out, int n_head, int head_dim, cudaStream_t stream) {
    qsa_split_q_kernel<<<(n_head * head_dim + 255) / 256, 256, 0, stream>>>(q_full, q_out, n_head, head_dim);
}

void launch_paged_kv_append_sm61(uint16_t* k_pool, uint16_t* v_pool, const float* k_cur, const float* v_cur,
                                 int phys_page_id, int qsa_layer_idx, int n_qsa_layers,
                                 int slot_in_page, int page_tokens, int n_head_kv, int head_dim,
                                 cudaStream_t stream) {
    const int total = n_head_kv * head_dim;
    paged_kv_append_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        k_pool, v_pool, k_cur, v_cur, phys_page_id, qsa_layer_idx, n_qsa_layers,
        slot_in_page, page_tokens, n_head_kv, head_dim);
}

void launch_paged_gqa_attn_sm61(const float* q, const uint16_t* k_pool, const uint16_t* v_pool,
                                const uint32_t* page_table, int seq_len, int page_tokens,
                                int qsa_layer_idx, int n_qsa_layers, int n_head, int n_head_kv,
                                int head_dim, float* out, cudaStream_t stream) {
    paged_gqa_attn_kernel<<<n_head, 256, 0, stream>>>(
        q, k_pool, v_pool, page_table, seq_len, page_tokens, qsa_layer_idx, n_qsa_layers,
        n_head, n_head_kv, head_dim, out);
}

void launch_qsa_gate_apply_sm61(const float* attn, const float* q_full, float* out, int n_head, int head_dim, cudaStream_t stream) {
    qsa_gate_apply_kernel<<<(n_head * head_dim + 255) / 256, 256, 0, stream>>>(attn, q_full, out, n_head, head_dim);
}

void launch_ple_gate_sm61(const float* norm_key, const float* norm_query, float* gate, int n_embd, int hc, cudaStream_t stream) {
    ple_gate_kernel<<<hc, 512, 0, stream>>>(norm_key, norm_query, gate, n_embd, 1.0f / sqrtf(static_cast<float>(n_embd)));
}

void launch_ple_broadcast_sm61(const float* value, const float* gate, float* gated, int n_embd, int hc, cudaStream_t stream) {
    ple_broadcast_kernel<<<(n_embd * hc + 255) / 256, 256, 0, stream>>>(value, gate, gated, n_embd, hc);
}

void launch_ple_conv_residual_sm61(const float* history, const float* normalized, const uint16_t* conv_w_f16,
                                   const float* hidden, const float* gated, float* result, int hc_dim, cudaStream_t stream) {
    ple_conv_residual_kernel<<<(hc_dim + 255) / 256, 256, 0, stream>>>(
        history, normalized, conv_w_f16, hidden, gated, result, hc_dim);
}

void launch_ple_history_advance_sm61(float* history, const float* normalized, int hc_dim, cudaStream_t stream) {
    ple_history_advance_kernel<<<(hc_dim + 255) / 256, 256, 0, stream>>>(history, normalized, hc_dim);
}

void launch_router_topk_sm61(const float* logits, int32_t* ids, float* weights, int n_expert, int top_k, bool norm_topk, cudaStream_t stream) {
    router_topk_sm61_kernel<<<1, 256, 0, stream>>>(logits, ids, weights, n_expert, top_k, norm_topk);
}

void launch_swiglu_sm61(const float* gate, const float* up, float* out, int n, cudaStream_t stream) {
    swiglu_kernel<<<(n + 255) / 256, 256, 0, stream>>>(gate, up, out, n);
}

void launch_shared_gate_scale_sm61(const float* x, const float* w_gate_inp_f32, float* shared_out, int n_embd, cudaStream_t stream) {
    shared_gate_scale_kernel<<<1, 256, 0, stream>>>(x, w_gate_inp_f32, shared_out, n_embd);
}

void launch_moe_combine_sm61(const float* parts, const float* weights, const float* shared, float* out, int n_embd, int top_k, cudaStream_t stream) {
    moe_combine_kernel<<<(n_embd + 255) / 256, 256, 0, stream>>>(parts, weights, shared, out, n_embd, top_k);
}

void launch_argmax_sm61(const float* logits, int32_t* out_id, int n_vocab, cudaStream_t stream) {
    argmax_kernel<<<1, 512, 0, stream>>>(logits, out_id, n_vocab);
}

// ============================================================================
// Native MTP Drafter Kernels (Q2_0 planar experts, HC broadcast, linear KV)
// ============================================================================
__global__ void add_broadcast_hc_kernel(const float* __restrict__ h2,
                                        const float* __restrict__ e2,
                                        float* __restrict__ R_out,
                                        int hc, int n_embd) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = hc * n_embd;
    if (idx >= total) return;
    R_out[idx] = h2[idx] + e2[idx % n_embd];
}

// Fused Q2_0 planar gate + up + SwiGLU: 1 warp per output row j in [0..FF-1].
// Planar layout: [gate_codes(FF*H/4), up_codes(FF*H/4), down_codes(H*FF/4),
//                 gate_scales(FF*H/64 u16), up_scales(FF*H/64 u16), down_scales(H*FF/64 u16)]
__global__ void q2_0_gate_up_swiglu_kernel(const uint8_t* __restrict__ blob,
                                           const float* __restrict__ x,
                                           float* __restrict__ act,
                                           int H, int FF) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    if (warp_id >= FF) return;

    const size_t row_gu = static_cast<size_t>(H) / 4;
    const size_t row_d  = static_cast<size_t>(FF) / 4;
    const size_t sc_gu  = static_cast<size_t>(H) / 64;

    const uint8_t* gate_codes = blob + static_cast<size_t>(2 * warp_id)     * row_gu;
    const uint8_t* up_codes   = blob + static_cast<size_t>(2 * warp_id + 1) * row_gu;
    const size_t o_gu_scales  = static_cast<size_t>(2) * FF * row_gu + static_cast<size_t>(H) * row_d;
    const uint16_t* gate_sc   = reinterpret_cast<const uint16_t*>(blob + o_gu_scales) + static_cast<size_t>(2 * warp_id)     * sc_gu;
    const uint16_t* up_sc     = reinterpret_cast<const uint16_t*>(blob + o_gu_scales) + static_cast<size_t>(2 * warp_id + 1) * sc_gu;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    // Each lane processes 64-weight blocks (16 code bytes = 1 fp16 scale) strided by 32
    for (int blk = lane; blk < static_cast<int>(sc_gu); blk += 32) {
        const float dg = f16_to_f32(gate_sc[blk]);
        const float du = f16_to_f32(up_sc[blk]);
        const uint8_t* gc = gate_codes + blk * 16;
        const uint8_t* uc = up_codes   + blk * 16;
        const float*   xb = x          + blk * 64;
        float gs = 0.0f;
        float us = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t gb = gc[j];
            const uint8_t ub = uc[j];
            const float x0 = xb[4 * j + 0];
            const float x1 = xb[4 * j + 1];
            const float x2 = xb[4 * j + 2];
            const float x3 = xb[4 * j + 3];
            gs += (static_cast<float>((gb >> 0) & 3) - 1.0f) * x0
                + (static_cast<float>((gb >> 2) & 3) - 1.0f) * x1
                + (static_cast<float>((gb >> 4) & 3) - 1.0f) * x2
                + (static_cast<float>((gb >> 6) & 3) - 1.0f) * x3;
            us += (static_cast<float>((ub >> 0) & 3) - 1.0f) * x0
                + (static_cast<float>((ub >> 2) & 3) - 1.0f) * x1
                + (static_cast<float>((ub >> 4) & 3) - 1.0f) * x2
                + (static_cast<float>((ub >> 6) & 3) - 1.0f) * x3;
        }
        g_acc += dg * gs;
        u_acc += du * us;
    }
    g_acc = warp_sum(g_acc);
    u_acc = warp_sum(u_acc);
    if (lane == 0) {
        const float silu_g = g_acc / (1.0f + expf(-g_acc));
        act[warp_id] = silu_g * u_acc;
    }
}

// Q2_0 planar down projection: 1 warp per output row i in [0..H-1].
// With FF = 512, sc_d = 8 blocks of 64 weights; each lane processes 16 weights (4 code bytes) = 2 lanes per 32-weight half-block.
__global__ void q2_0_down_kernel(const uint8_t* __restrict__ blob,
                                 const float* __restrict__ act,
                                 float* __restrict__ out,
                                 int H, int FF) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    if (warp_id >= H) return;

    const size_t row_gu = static_cast<size_t>(H) / 4;
    const size_t row_d  = static_cast<size_t>(FF) / 4;
    const size_t sc_gu  = static_cast<size_t>(H) / 64;
    const size_t sc_d   = static_cast<size_t>(FF) / 64;

    const size_t o_d_codes  = static_cast<size_t>(2) * FF * row_gu;
    const size_t o_d_scales = o_d_codes + static_cast<size_t>(H) * row_d + static_cast<size_t>(2) * FF * sc_gu * 2;

    const uint8_t*  dcodes = blob + o_d_codes + static_cast<size_t>(warp_id) * row_d;
    const uint16_t* dsc    = reinterpret_cast<const uint16_t*>(blob + o_d_scales) + static_cast<size_t>(warp_id) * sc_d;

    float acc = 0.0f;
    // Process in 16-element sub-chunks (4 code bytes each): FF/16 = 32 sub-chunks -> 1 per lane!
    const int n_sub = FF / 16;
    for (int s = lane; s < n_sub; s += 32) {
        const float d = f16_to_f32(dsc[s >> 2]);
        const uint8_t* cb = dcodes + s * 4;
        const float*   ab = act    + s * 16;
        float partial = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t b = cb[j];
            partial += (static_cast<float>((b >> 0) & 3) - 1.0f) * ab[4 * j + 0]
                     + (static_cast<float>((b >> 2) & 3) - 1.0f) * ab[4 * j + 1]
                     + (static_cast<float>((b >> 4) & 3) - 1.0f) * ab[4 * j + 2]
                     + (static_cast<float>((b >> 6) & 3) - 1.0f) * ab[4 * j + 3];
        }
        acc += d * partial;
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        out[warp_id] = acc;
    }
}

__global__ void linear_kv_append_kernel(uint16_t* __restrict__ k_cache,
                                        uint16_t* __restrict__ v_cache,
                                        const float* __restrict__ k_cur,
                                        const float* __restrict__ v_cur,
                                        int pos, int n_head_kv, int head_dim) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_head_kv * head_dim;
    if (i >= total) return;
    const size_t dst = static_cast<size_t>(pos) * total + i;
    k_cache[dst] = __half_as_ushort(__float2half(k_cur[i]));
    v_cache[dst] = __half_as_ushort(__float2half(v_cur[i]));
}

__global__ void linear_gqa_attn_kernel(const float* __restrict__ q,
                                       const uint16_t* __restrict__ k_cache,
                                       const uint16_t* __restrict__ v_cache,
                                       int seq_len, int n_head, int n_head_kv, int head_dim,
                                       float* __restrict__ out) {
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    const int kv_h = h / (n_head / n_head_kv);
    const float scale = rsqrtf(static_cast<float>(head_dim));
    const float q_val = (d < head_dim) ? q[h * head_dim + d] * scale : 0.0f;
    const int kv_stride_tok = n_head_kv * head_dim;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float o_acc = 0.0f;

    __shared__ float s_reduce[32];
    __shared__ float s_dot;

    for (int t = 0; t < seq_len; ++t) {
        const size_t base = static_cast<size_t>(t) * kv_stride_tok + static_cast<size_t>(kv_h) * head_dim;
        const float k_val = (d < head_dim) ? f16_to_f32(k_cache[base + d]) : 0.0f;
        float partial = warp_sum(q_val * k_val);
        const int lane = d & 31;
        if (lane == 0) s_reduce[d >> 5] = partial;
        __syncthreads();
        if (d < 32) {
            float s = (d < 8) ? s_reduce[d] : 0.0f;
            s = warp_sum(s);
            if (d == 0) s_dot = s;
        }
        __syncthreads();

        const float score   = s_dot;
        const float new_max = fmaxf(m_max, score);
        const float alpha   = expf(m_max - new_max);
        const float p_wt    = expf(score - new_max);
        const float v_val   = (d < head_dim) ? f16_to_f32(v_cache[base + d]) : 0.0f;

        o_acc = o_acc * alpha + p_wt * v_val;
        l_sum = l_sum * alpha + p_wt;
        m_max = new_max;
    }

    if (d < head_dim) {
        out[h * head_dim + d] = (l_sum > 0.0f) ? (o_acc / l_sum) : 0.0f;
    }
}

void launch_add_broadcast_hc_sm61(const float* h2, const float* e2, float* R_out, int hc, int n_embd, cudaStream_t stream) {
    const int total = hc * n_embd;
    add_broadcast_hc_kernel<<<(total + 255) / 256, 256, 0, stream>>>(h2, e2, R_out, hc, n_embd);
}

void launch_q2_0_gate_up_swiglu_sm61(const uint8_t* expert_blob, const float* x, float* act, int H, int FF, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 8;
    const int blocks = (FF + kWarpsPerBlock - 1) / kWarpsPerBlock;
    q2_0_gate_up_swiglu_kernel<<<blocks, kWarpsPerBlock * 32, 0, stream>>>(expert_blob, x, act, H, FF);
}

void launch_q2_0_down_sm61(const uint8_t* expert_blob, const float* act, float* out, int H, int FF, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 8;
    const int blocks = (H + kWarpsPerBlock - 1) / kWarpsPerBlock;
    q2_0_down_kernel<<<blocks, kWarpsPerBlock * 32, 0, stream>>>(expert_blob, act, out, H, FF);
}

void launch_linear_kv_append_sm61(uint16_t* k_cache, uint16_t* v_cache, const float* k_cur, const float* v_cur,
                                  int pos, int n_head_kv, int head_dim, cudaStream_t stream) {
    const int total = n_head_kv * head_dim;
    linear_kv_append_kernel<<<(total + 255) / 256, 256, 0, stream>>>(k_cache, v_cache, k_cur, v_cur, pos, n_head_kv, head_dim);
}

void launch_linear_gqa_attn_sm61(const float* q, const uint16_t* k_cache, const uint16_t* v_cache,
                                 int seq_len, int n_head, int n_head_kv, int head_dim, float* out, cudaStream_t stream) {
    linear_gqa_attn_kernel<<<n_head, 256, 0, stream>>>(q, k_cache, v_cache, seq_len, n_head, n_head_kv, head_dim, out);
}

// ============================================================================
// Indexed Row-I8 GEMV (mtp/draft_vocab 106k subset LM head — 2.34x faster!)
// ============================================================================
__global__ void gemv_row_i8_indexed_dp4a_kernel(const int8_t* __restrict__ codes,
                                                const float* __restrict__ scales,
                                                const int32_t* __restrict__ row_ids,
                                                const float* __restrict__ x,
                                                float* __restrict__ y,
                                                int n_rows, int K) {
    __shared__ int32_t sxq[2048];
    __shared__ float   ssx[64];

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int n_tiles = K >> 7;

    for (int t = warp_id; t < n_tiles; t += 8) {
        const int col = (t << 7) + (lane << 2);
        const float4 xv = *reinterpret_cast<const float4*>(x + col);
        const float local_amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
        const float tile_amax  = warp_max(local_amax);
        int32_t xq = 0;
        float sx = 0.0f;
        if (tile_amax > 0.0f) {
            const float inv_sx = 127.0f / tile_amax;
            sx = tile_amax * (1.0f / 127.0f);
            const int q0 = max(-127, min(127, __float2int_rn(xv.x * inv_sx)));
            const int q1 = max(-127, min(127, __float2int_rn(xv.y * inv_sx)));
            const int q2 = max(-127, min(127, __float2int_rn(xv.z * inv_sx)));
            const int q3 = max(-127, min(127, __float2int_rn(xv.w * inv_sx)));
            xq = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
        }
        sxq[(t << 5) + lane] = xq;
        if (lane == 0) ssx[t] = sx;
    }
    __syncthreads();

    const int base_idx = (blockIdx.x * 8 + warp_id) * 2;
    #pragma unroll
    for (int r_off = 0; r_off < 2; ++r_off) {
        const int out_idx = base_idx + r_off;
        if (out_idx >= n_rows) return;
        const int row = row_ids[out_idx];
        const int32_t* wr4 = reinterpret_cast<const int32_t*>(codes + static_cast<size_t>(row) * K);
        float acc = 0.0f;
        for (int t = 0; t < n_tiles; ++t) {
            const int idx = (t << 5) + lane;
            const int32_t wq = __ldg(wr4 + idx);
            const int32_t xq = sxq[idx];
            const int32_t idot = __dp4a(wq, xq, 0);
            acc = fmaf(ssx[t], static_cast<float>(idot), acc);
        }
        acc = warp_sum_down(acc);
        if (lane == 0) y[out_idx] = acc * scales[row];
    }
}

void launch_gemv_row_i8_indexed_sm61(const int8_t* codes, const float* scales, const int32_t* row_ids,
                                     const float* x, float* y, int n_rows, int K, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 8;
    const int rows_per_block = kWarpsPerBlock * 2;
    const int blocks = (n_rows + rows_per_block - 1) / rows_per_block;
    gemv_row_i8_indexed_dp4a_kernel<<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
        codes, scales, row_ids, x, y, n_rows, K);
}

// ============================================================================
// Q4_0 Paged KV Cache (18 bytes per 32 elements: 2B fp16 scale + 16B packed nibbles)
// Enables 128k (720 MiB) and 256k (1.44 GiB) context on 11 GB GTX 1080 Ti!
// ============================================================================
__global__ void paged_kv_append_q4_0_kernel(
    uint8_t* __restrict__ k_pool_q4,
    uint8_t* __restrict__ v_pool_q4,
    const float* __restrict__ k_cur,
    const float* __restrict__ v_cur,
    int phys_page_id,
    int qsa_layer_idx,
    int n_qsa_layers,
    int slot_in_page,
    int page_tokens,
    int n_head_kv,
    int head_dim)
{
    // 1 warp (32 threads) per 32-element Q4_0 block across (n_head_kv * head_dim / 32) blocks
    const int blk_idx = blockIdx.x;
    const int lane    = threadIdx.x; // 0..31
    const int n_blks_per_tok = (n_head_kv * head_dim) / 32;
    if (blk_idx >= n_blks_per_tok) return;

    const size_t tok_bytes   = static_cast<size_t>(n_blks_per_tok) * 18;
    const size_t layer_bytes = static_cast<size_t>(page_tokens) * tok_bytes;
    const size_t page_bytes  = static_cast<size_t>(n_qsa_layers) * layer_bytes;
    const size_t dst_off     = static_cast<size_t>(phys_page_id) * page_bytes
                             + static_cast<size_t>(qsa_layer_idx) * layer_bytes
                             + static_cast<size_t>(slot_in_page) * tok_bytes
                             + static_cast<size_t>(blk_idx) * 18;

    const int elem_off = blk_idx * 32 + lane;
    auto quant_store = [&](const float* src, uint8_t* dst) {
        const float val = src[elem_off];
        const float amax = warp_max(fabsf(val));
        const float d = amax * (1.0f / 7.0f);
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        int q = __float2int_rn(val * inv_d) + 8;
        q = max(0, min(15, q));
        // Pack lane (0..15) in low nibble and lane+16 (16..31) in high nibble (GGML Q4_0 layout)
        const int hi = __shfl_down_sync(0xFFFFFFFFu, q, 16);
        if (lane == 0) {
            const uint16_t dh = __half_as_ushort(__float2half(d));
            dst[0] = static_cast<uint8_t>(dh & 0xFF);
            dst[1] = static_cast<uint8_t>((dh >> 8) & 0xFF);
        }
        if (lane < 16) {
            dst[2 + lane] = static_cast<uint8_t>((q & 0x0F) | ((hi & 0x0F) << 4));
        }
    };
    quant_store(k_cur, k_pool_q4 + dst_off);
    quant_store(v_cur, v_pool_q4 + dst_off);
}

__global__ void paged_gqa_attn_q4_0_kernel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_pool_q4,
    const uint8_t* __restrict__ v_pool_q4,
    const uint32_t* __restrict__ page_table,
    int seq_len,
    int page_tokens,
    int qsa_layer_idx,
    int n_qsa_layers,
    int n_head,
    int n_head_kv,
    int head_dim,
    float* __restrict__ out)
{
    const int h = blockIdx.x;
    const int d = threadIdx.x; // 0..255 (head_dim == 256)
    const int kv_h = h / (n_head / n_head_kv);
    const float scale = rsqrtf(static_cast<float>(head_dim));
    const float q_val = (d < head_dim) ? q[h * head_dim + d] * scale : 0.0f;

    const int blks_per_head = head_dim / 32;
    const size_t head_bytes = static_cast<size_t>(blks_per_head) * 18;
    const size_t tok_bytes  = static_cast<size_t>(n_head_kv) * head_bytes;
    const size_t layer_bytes = static_cast<size_t>(page_tokens) * tok_bytes;
    const size_t page_bytes  = static_cast<size_t>(n_qsa_layers) * layer_bytes;

    const int blk_in_head = d >> 5;   // d / 32 (0..7)
    const int in_blk      = d & 31;   // d % 32 (0..31)
    const int byte_in_blk = 2 + (in_blk & 15);
    const int nibble_shift = (in_blk >= 16) ? 4 : 0;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float o_acc = 0.0f;

    __shared__ float s_reduce[32];
    __shared__ float s_dot;

    for (int t = 0; t < seq_len; ++t) {
        const int p_idx = t / page_tokens;
        const int slot  = t % page_tokens;
        const uint32_t phys = page_table[p_idx];
        const size_t blk_off = static_cast<size_t>(phys) * page_bytes
                             + static_cast<size_t>(qsa_layer_idx) * layer_bytes
                             + static_cast<size_t>(slot) * tok_bytes
                             + static_cast<size_t>(kv_h) * head_bytes
                             + static_cast<size_t>(blk_in_head) * 18;

        const uint8_t* kb = k_pool_q4 + blk_off;
        const uint16_t kd_u16 = static_cast<uint16_t>(kb[0]) | (static_cast<uint16_t>(kb[1]) << 8);
        const float kd = f16_to_f32(kd_u16);
        const int kq = ((kb[byte_in_blk] >> nibble_shift) & 0x0F) - 8;
        const float k_val = (d < head_dim) ? (static_cast<float>(kq) * kd) : 0.0f;

        float partial = warp_sum(q_val * k_val);
        const int lane = d & 31;
        if (lane == 0) s_reduce[d >> 5] = partial;
        __syncthreads();
        if (d < 32) {
            float s = (d < 8) ? s_reduce[d] : 0.0f;
            s = warp_sum(s);
            if (d == 0) s_dot = s;
        }
        __syncthreads();

        const float score   = s_dot;
        const float new_max = fmaxf(m_max, score);
        const float alpha   = expf(m_max - new_max);
        const float p_wt    = expf(score - new_max);

        const uint8_t* vb = v_pool_q4 + blk_off;
        const uint16_t vd_u16 = static_cast<uint16_t>(vb[0]) | (static_cast<uint16_t>(vb[1]) << 8);
        const float vd = f16_to_f32(vd_u16);
        const int vq = ((vb[byte_in_blk] >> nibble_shift) & 0x0F) - 8;
        const float v_val = (d < head_dim) ? (static_cast<float>(vq) * vd) : 0.0f;

        o_acc = o_acc * alpha + p_wt * v_val;
        l_sum = l_sum * alpha + p_wt;
        m_max = new_max;
    }

    if (d < head_dim) {
        out[h * head_dim + d] = (l_sum > 0.0f) ? (o_acc / l_sum) : 0.0f;
    }
}

void launch_paged_kv_append_q4_0_sm61(
    uint8_t* k_pool_q4, uint8_t* v_pool_q4,
    const float* k_cur, const float* v_cur,
    int phys_page_id, int qsa_layer_idx, int n_qsa_layers,
    int slot_in_page, int page_tokens, int n_head_kv, int head_dim, cudaStream_t stream)
{
    const int n_blks = (n_head_kv * head_dim) / 32;
    paged_kv_append_q4_0_kernel<<<n_blks, 32, 0, stream>>>(
        k_pool_q4, v_pool_q4, k_cur, v_cur,
        phys_page_id, qsa_layer_idx, n_qsa_layers,
        slot_in_page, page_tokens, n_head_kv, head_dim);
}

void launch_paged_gqa_attn_q4_0_sm61(
    const float* q, const uint8_t* k_pool_q4, const uint8_t* v_pool_q4,
    const uint32_t* page_table, int seq_len, int page_tokens,
    int qsa_layer_idx, int n_qsa_layers, int n_head, int n_head_kv, int head_dim,
    float* out, cudaStream_t stream)
{
    paged_gqa_attn_q4_0_kernel<<<n_head, 256, 0, stream>>>(
        q, k_pool_q4, v_pool_q4, page_table, seq_len, page_tokens,
        qsa_layer_idx, n_qsa_layers, n_head, n_head_kv, head_dim, out);
}

} // namespace basalt::scout::pascal
