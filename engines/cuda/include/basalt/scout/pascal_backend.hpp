// Copyright (c) 2026 FlopSter Studios (borrowllm.com). All rights reserved.
// MMAScout — Proprietary pre-release; planned future open-source release by FlopSter Studios.
//
// include/basalt/scout/pascal_backend.hpp
// Option 1: MMAScout-Pascal (sm_61 / GTX 1080 Ti 11 GB, 484 GB/s GDDR5X, Windows 10) Native Backend.
//
// Design Principles for Pascal (sm_61, CUDA 12.6 / 12.8):
//   - Zero Tensor Cores (no mma.sync / wgmma / tcgen05), Zero TMA (CUtensorMap), Zero bf16 MMA.
//   - Exploits GTX 1080 Ti's two real hardware superpowers:
//       1. 484 GB/s GDDR5X memory bandwidth (higher raw BW than RTX 5060 Ti's 448 GB/s!)
//          via 128-bit coalesced uint4 loads + 16-entry FP32 E2M1 LUT + warp shuffle decode GEMV.
//       2. Native hardware __dp4a (INT8 4-way dot product, introduced on sm_61!) for INT8 KV
//          and Q8_0 / Q8_1 expert projections.
//   - Works identically on sm_61 (CUDA 12.8) AND sm_75..sm_120 (CUDA 12/13) for cross-GPU parity.
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace basalt::scout::pascal {

// NVFP4 (E2M1 packed 2x4-bit per byte + E4M3/FP8 block-16 scale + FP32 tensor scale)
// Decode GEMV: y[M] = W_nvfp4[M, K] * x[K]  (all FP32 accumulation, 0 Tensor Cores, 0 TMA).
// Targets >85% of GTX 1080 Ti's 484 GB/s GDDR5X bandwidth (~410+ GB/s effective).
void launch_nvfp4_gemv_sm61(
    const uint8_t* W_qdata,      // [M, K/2] packed E2M1 nibbles
    const uint8_t* W_scales_fp8, // [M, K/16] E4M3 block scales (decoded via LUT, no FP8 HW needed)
    float tensor_scale,          // scalar global tensor scale
    const float* x,              // [K] FP32 input activation
    float* y,                    // [M] FP32 output activation
    int M,
    int K,
    cudaStream_t stream = nullptr);

// Pascal __dp4a INT8 Decode GEMV: y[M] = (W_int8[M, K] * x_int8[K]) * scale_w[M] * scale_x
// Uses sm_61 hardware __dp4a instruction (4x INT8 MAC per clock per CUDA core).
void launch_int8_dp4a_gemv_sm61(
    const int8_t* W_q,           // [M, K] INT8 quantized weights (K multiple of 16)
    const float* W_row_scales,   // [M] per-row FP32 dequant scales
    const int8_t* x_q,           // [K] INT8 quantized activation
    float x_scale,               // scalar activation scale
    float* y,                    // [M] FP32 output
    int M,
    int K,
    cudaStream_t stream = nullptr);

// FP32 RMSNorm (standard CUDA warp reduction, sm_61 safe, no bf16 hardware required).
void launch_rmsnorm_fp32_sm61(
    const float* x,              // [rows, dim]
    const float* weight,         // [dim]
    float* out,                  // [rows, dim]
    int rows,
    int dim,
    float eps,
    cudaStream_t stream = nullptr);

} // namespace basalt::scout::pascal
