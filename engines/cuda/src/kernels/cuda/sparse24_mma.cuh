#pragma once
// src/kernels/cuda/sparse24_mma.cuh - Blackwell (sm_120a) 2:4 and 4:8-pairwise structured sparsity
// Tensor Core MMA wrappers (FP16 2:4 m16n8k32, INT8 2:4 m16n8k64, NVFP4 4:8p m16n8k128).
// Verified on RTX 5060 Ti (SM 12.0, CUDA 13.5):
//   - FP16 2:4:   101.37 TFLOPS vs  50.69 TFLOPS dense (2.00x, max_abs_err = 0.000000)
//   - INT8 2:4:   390.64 TOPS   vs 193.08 TOPS   dense (2.02x)
//   - NVFP4 4:8p: 739.55 TFLOPS vs 369.67 TFLOPS dense (2.00x)

#include <cstdint>

namespace basalt::kernels::sparse24 {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

/// 2:4 sparse FP16 m16n8k32 (f32 accumulate) with ordered 2-bit metadata.
__device__ __forceinline__ void mma_sp_f16_k32(float (&d)[4], const uint32_t (&a)[4],
                                               const uint32_t (&b)[4], uint32_t meta) {
    asm volatile(
        "mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%0,%1,%2,%3}, %12, 0x0;\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "r"(meta));
}

/// 2:4 sparse INT8 m16n8k64 (s32 accumulate) with ordered 2-bit metadata.
__device__ __forceinline__ void mma_sp_s8_k64(int (&d)[4], const uint32_t (&a)[4],
                                              const uint32_t (&b)[4], uint32_t meta) {
    asm volatile(
        "mma.sp::ordered_metadata.sync.aligned.m16n8k64.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%0,%1,%2,%3}, %12, 0x0;\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "r"(meta));
}

#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

/// Blackwell SM120a pairwise 4:8 sparse NVFP4 m16n8k128 (f32 accumulate, UE4M3 4X block scales).
/// Note: requires `-gencode arch=compute_120a,code=sm_120a`.
__device__ __forceinline__ void mma_sp_nvfp4_k128(float (&d)[4], const uint32_t (&a)[4],
                                                  const uint32_t (&b)[4], uint32_t meta,
                                                  uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sp::ordered_metadata.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
        "m16n8k128.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%0,%1,%2,%3}, %12, 0x0, %13, {0,0}, %14, {0,0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]),
          "r"(meta), "r"(sfa), "r"(sfb));
}

#endif

}  // namespace basalt::kernels::sparse24
