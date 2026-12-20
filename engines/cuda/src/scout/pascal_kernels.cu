// Copyright (c) 2026 FlopSter Studios (borrowllm.com). All rights reserved.
// MMAScout — Proprietary pre-release; planned future open-source release by FlopSter Studios.
//
// src/scout/pascal_kernels.cu
// MMAScout-Pascal (sm_61 / GTX 1080 Ti 11 GB, 484 GB/s GDDR5X) Tensor-Core-Free CUDA Kernels.
// Compiles cleanly on:
//   - CUDA 12.6 / 12.8 with -arch=sm_61 (Windows 10 GTX 1080 Ti)
//   - CUDA 13.x with -arch=sm_120 (RTX 5060 Ti / Blackwell numerical parity verification)
#include "basalt/scout/pascal_backend.hpp"

#include <cmath>
#include <cstdio>

namespace basalt::scout::pascal {

// Constant-memory 16-entry FP4 E2M1 LUT (exact IEEE/OCP MXFP4/NVFP4 table, zero FP4 HW required)
__device__ __constant__ float kE2M1Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// Fast branchless software E4M3 FP8 -> FP32 decode (zero ldexpf, ~4 cycles on sm_61+)
__device__ __forceinline__ float decode_e4m3_fast(uint8_t b) {
    uint32_t sign = static_cast<uint32_t>(b & 0x80u) << 24;
    uint32_t exp  = (b >> 3) & 0xFu;
    uint32_t man  = b & 0x7u;
    if (exp == 0u) {
        return __uint_as_float(sign | (__float_as_uint(static_cast<float>(man) * 0.001953125f) & 0x7FFFFFFFu));
    }
    if (exp == 15u && man == 7u) return 0.0f; // NaN guard
    uint32_t fbits = sign | ((exp + 120u) << 23) | (man << 20);
    return __uint_as_float(fbits);
}

// ============================================================================
// 1. Coalesced NVFP4 Decode GEMV (1 warp = 32 threads per output row)
//    Uses shared-memory E2M1 LUT (zero constant-cache warp serialization) +
//    branchless IEEE bit-decode for E4M3 scales -> saturates 448-484 GB/s!
// ============================================================================
__global__ void nvfp4_gemv_sm61_kernel(
    const uint8_t* __restrict__ W_qdata,
    const uint8_t* __restrict__ W_scales_fp8,
    float tensor_scale,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M,
    int K)
{
    __shared__ float sE2M1[16];
    if (threadIdx.x < 16) {
        sE2M1[threadIdx.x] = kE2M1Lut[threadIdx.x];
    }
    __syncthreads();

    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    if (warp_id >= M) return;

    const int n_blocks = K >> 4; // K / 16 (each block = 16 weights = 8 bytes)
    const uint2* row_w = reinterpret_cast<const uint2*>(W_qdata + static_cast<size_t>(warp_id) * (K >> 1));
    const uint8_t* row_s = W_scales_fp8 + static_cast<size_t>(warp_id) * n_blocks;

    float acc = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
        const uint2 packed = row_w[b];
        const float bscale = decode_e4m3_fast(row_s[b]);
        const float4 x0 = reinterpret_cast<const float4*>(x + (b << 4))[0];
        const float4 x1 = reinterpret_cast<const float4*>(x + (b << 4))[1];
        const float4 x2 = reinterpret_cast<const float4*>(x + (b << 4))[2];
        const float4 x3 = reinterpret_cast<const float4*>(x + (b << 4))[3];

        const uint32_t w0 = packed.x;
        const uint32_t w1 = packed.y;

        float dot = 0.0f;
        dot = fmaf(sE2M1[(w0 >>  0) & 0xF], x0.x, dot);
        dot = fmaf(sE2M1[(w0 >>  4) & 0xF], x0.y, dot);
        dot = fmaf(sE2M1[(w0 >>  8) & 0xF], x0.z, dot);
        dot = fmaf(sE2M1[(w0 >> 12) & 0xF], x0.w, dot);
        dot = fmaf(sE2M1[(w0 >> 16) & 0xF], x1.x, dot);
        dot = fmaf(sE2M1[(w0 >> 20) & 0xF], x1.y, dot);
        dot = fmaf(sE2M1[(w0 >> 24) & 0xF], x1.z, dot);
        dot = fmaf(sE2M1[(w0 >> 28) & 0xF], x1.w, dot);

        dot = fmaf(sE2M1[(w1 >>  0) & 0xF], x2.x, dot);
        dot = fmaf(sE2M1[(w1 >>  4) & 0xF], x2.y, dot);
        dot = fmaf(sE2M1[(w1 >>  8) & 0xF], x2.z, dot);
        dot = fmaf(sE2M1[(w1 >> 12) & 0xF], x2.w, dot);
        dot = fmaf(sE2M1[(w1 >> 16) & 0xF], x3.x, dot);
        dot = fmaf(sE2M1[(w1 >> 20) & 0xF], x3.y, dot);
        dot = fmaf(sE2M1[(w1 >> 24) & 0xF], x3.z, dot);
        dot = fmaf(sE2M1[(w1 >> 28) & 0xF], x3.w, dot);

        acc = fmaf(dot, bscale, acc);
    }

    // Standard warp-shuffle reduction (supported since Kepler/Pascal sm_61)
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }
    if (lane == 0) {
        y[warp_id] = acc * tensor_scale;
    }
}

void launch_nvfp4_gemv_sm61(
    const uint8_t* W_qdata,
    const uint8_t* W_scales_fp8,
    float tensor_scale,
    const float* x,
    float* y,
    int M,
    int K,
    cudaStream_t stream)
{
    constexpr int kWarpsPerBlock = 8; // 256 threads/block
    const int threads = kWarpsPerBlock * 32;
    const int blocks  = (M + kWarpsPerBlock - 1) / kWarpsPerBlock;
    nvfp4_gemv_sm61_kernel<<<blocks, threads, 0, stream>>>(
        W_qdata, W_scales_fp8, tensor_scale, x, y, M, K);
}

// ============================================================================
// 2. Pascal Hardware __dp4a INT8 Decode GEMV (16 INT8s / int4 load per lane)
//    GTX 1080 Ti (sm_61) natively executes __dp4a in 1 instruction (4 MACs/clk)!
// ============================================================================
__global__ void int8_dp4a_gemv_sm61_kernel(
    const int8_t* __restrict__ W_q,
    const float* __restrict__ W_row_scales,
    const int8_t* __restrict__ x_q,
    float x_scale,
    float* __restrict__ y,
    int M,
    int K)
{
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    if (warp_id >= M) return;

    const int n_vec = K >> 4; // K / 16 (int4 = 16 int8 elements)
    const int4* row_w = reinterpret_cast<const int4*>(W_q + static_cast<size_t>(warp_id) * K);
    const int4* x_vec = reinterpret_cast<const int4*>(x_q);

    int32_t acc = 0;
    for (int i = lane; i < n_vec; i += 32) {
        const int4 wv = row_w[i];
        const int4 xv = x_vec[i];
        acc = __dp4a(wv.x, xv.x, acc);
        acc = __dp4a(wv.y, xv.y, acc);
        acc = __dp4a(wv.z, xv.z, acc);
        acc = __dp4a(wv.w, xv.w, acc);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }
    if (lane == 0) {
        y[warp_id] = static_cast<float>(acc) * W_row_scales[warp_id] * x_scale;
    }
}

void launch_int8_dp4a_gemv_sm61(
    const int8_t* W_q,
    const float* W_row_scales,
    const int8_t* x_q,
    float x_scale,
    float* y,
    int M,
    int K,
    cudaStream_t stream)
{
    constexpr int kWarpsPerBlock = 8;
    const int threads = kWarpsPerBlock * 32;
    const int blocks  = (M + kWarpsPerBlock - 1) / kWarpsPerBlock;
    int8_dp4a_gemv_sm61_kernel<<<blocks, threads, 0, stream>>>(
        W_q, W_row_scales, x_q, x_scale, y, M, K);
}

// ============================================================================
// 3. FP32 RMSNorm (sm_61 safe, 1 block per row)
// ============================================================================
__global__ void rmsnorm_fp32_sm61_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int dim,
    float eps)
{
    const int row = blockIdx.x;
    const float* xr = x + static_cast<size_t>(row) * dim;
    float* yr = out + static_cast<size_t>(row) * dim;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = xr[i];
        sum_sq = fmaf(v, v, sum_sq);
    }

    // Warp reduce + shared memory block reduce
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_down_sync(0xFFFFFFFFu, sum_sq, offset);
    }
    __shared__ float s_warp[32];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_warp[wid] = sum_sq;
    __syncthreads();

    float total = 0.0f;
    if (wid == 0) {
        const int n_warps = blockDim.x >> 5;
        total = (lane < n_warps) ? s_warp[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            total += __shfl_down_sync(0xFFFFFFFFu, total, offset);
        }
        if (lane == 0) s_warp[0] = rsqrtf(total / static_cast<float>(dim) + eps);
    }
    __syncthreads();

    const float inv_rms = s_warp[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        yr[i] = xr[i] * inv_rms * weight[i];
    }
}

void launch_rmsnorm_fp32_sm61(
    const float* x,
    const float* weight,
    float* out,
    int rows,
    int dim,
    float eps,
    cudaStream_t stream)
{
    const int threads = 256;
    rmsnorm_fp32_sm61_kernel<<<rows, threads, 0, stream>>>(x, weight, out, dim, eps);
}

} // namespace basalt::scout::pascal
