// src/scout/scout_gpu_bench.cu - 3-Tier Async Pipelined RTX 5060 Ti C++/CUDA MoE Scout Lookup Benchmark.
//
// Tier 1: Hot BF16 Experts Resident in VRAM (0 PCIe, 0 NVMe)
// Tier 2: Warm BF16 Experts in CUDA Pinned Host RAM (async overlapped PCIe H2D)
// Tier 3: Cold BF16 Experts on NVMe via Basalt DirectFile (Windows IOCP FILE_FLAG_NO_BUFFERING)
// Compute: RTX 5060 Ti SM120 cuBLAS BF16 Tensor Cores overlapped with Layer L+1 H2D via cudaEvents.
#include "basalt/scout/scout_store.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {

#define CUDA_CHECK(call)                                                                                     \
    do {                                                                                                     \
        cudaError_t _e = (call);                                                                             \
        if (_e != cudaSuccess) {                                                                             \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__);   \
            std::exit(1);                                                                                    \
        }                                                                                                    \
    } while (0)

#define CUBLAS_CHECK(call)                                                                                   \
    do {                                                                                                     \
        cublasStatus_t _s = (call);                                                                          \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                                                   \
            std::fprintf(stderr, "cuBLAS error %d at %s:%d\n", static_cast<int>(_s), __FILE__, __LINE__);    \
            std::exit(1);                                                                                    \
        }                                                                                                    \
    } while (0)

std::vector<int> sample_unique_experts(std::mt19937& rng, int num_experts, int top_k, int batch_tokens) {
    std::vector<double> weights(num_experts);
    for (int e = 0; e < num_experts; ++e) weights[e] = 1.0 / std::pow(e + 1.0, 0.85);
    std::discrete_distribution<int> dist(weights.begin(), weights.end());
    std::vector<uint8_t> seen(num_experts, 0);
    std::vector<int> out;
    out.reserve(num_experts);
    for (int t = 0; t < batch_tokens; ++t) {
        int picked = 0;
        while (picked < top_k) {
            int e = dist(rng);
            if (!seen[e]) {
                seen[e] = 1;
                out.push_back(e);
            }
            ++picked;
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const std::string model_dir = (argc > 1) ? argv[1] : "E:/Models/olmoe-1b-7b-instruct";
    const bool is_qwen4 = (model_dir.find("qwen4") != std::string::npos) || (model_dir.find("Qwen4") != std::string::npos);
    const int num_layers = is_qwen4 ? 40 : 16;
    const int num_experts = is_qwen4 ? 256 : 64;
    const int top_k = 8;
    const int hidden = 2048;
    const int inter = is_qwen4 ? 512 : 1024;
    const int draft_k = is_qwen4 ? 8 : 6;
    const double exact_tok_per_pass = is_qwen4 ? 6.95 : 5.90;
    const int io_workers = 16;

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== Basalt C++/CUDA 3-Tier Async MoE Scout Lookup GPU Benchmark ===\n");
    std::printf("GPU   : %s (SM %d.%d, %.1f GB VRAM)\n",
                prop.name, prop.major, prop.minor, prop.totalGlobalMem / 1e9);
    std::printf("Model : %s (%dL x %dE, top-%d, H=%d, I=%d, measured %.2f tok/pass)\n",
                model_dir.c_str(), num_layers, num_experts, top_k, hidden, inter, exact_tok_per_pass);

    basalt::scout::ScoutExpertStore store;
    std::string err;
    if (!store.open_hf_moe_dir(model_dir, num_layers, num_experts, io_workers, err)) {
        std::fprintf(stderr, "open_hf_moe_dir failed: %s\n", err.c_str());
        return 1;
    }
    std::printf("NVMe  : %d experts = %.1f MB BF16 (%.2f MB/exp), DirectFile unbuffered=%s\n",
                num_layers * num_experts,
                store.total_bf16_expert_bytes() / 1e6,
                store.expert_bytes() / 1e6,
                store.bypasses_cache() ? "YES" : "NO");

    const size_t exp_bytes = store.expert_bytes();
    const size_t max_stage_exps = std::min<size_t>(static_cast<size_t>(num_experts), 128);
    const size_t max_layer_bytes = max_stage_exps * exp_bytes;
    uint8_t* d_stage[2] = {nullptr, nullptr};
    CUDA_CHECK(cudaMalloc(&d_stage[0], max_layer_bytes));
    CUDA_CHECK(cudaMalloc(&d_stage[1], max_layer_bytes));

    const int batch_n = draft_k + 1;
    __nv_bfloat16 *d_x = nullptr, *d_gate = nullptr, *d_up = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(batch_n) * hidden * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_gate, static_cast<size_t>(batch_n) * inter * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_up, static_cast<size_t>(batch_n) * inter * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(batch_n) * hidden * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_x, 0, static_cast<size_t>(batch_n) * hidden * sizeof(__nv_bfloat16)));

    cudaStream_t copy_stream = nullptr, comp_stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&copy_stream));
    CUDA_CHECK(cudaStreamCreate(&comp_stream));
    cudaEvent_t h2d_done[2] = {nullptr, nullptr};
    cudaEvent_t comp_done[2] = {nullptr, nullptr};
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaEventCreateWithFlags(&h2d_done[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&comp_done[i], cudaEventDisableTiming));
    }

    cublasHandle_t cublas = nullptr;
    CUBLAS_CHECK(cublasCreate(&cublas));
    CUBLAS_CHECK(cublasSetStream(cublas, comp_stream));
    CUBLAS_CHECK(cublasSetMathMode(cublas, CUBLAS_DEFAULT_MATH));

    // Pre-generate deterministic active expert schedules (10 passes for rock-solid GPU timing)
    const int num_passes = 10;
    std::mt19937 rng(42);
    std::vector<std::vector<std::vector<int>>> sched(num_passes, std::vector<std::vector<int>>(num_layers));
    for (int p = 0; p < num_passes; ++p)
        for (int l = 0; l < num_layers; ++l)
            sched[p][l] = sample_unique_experts(rng, num_experts, top_k, batch_n);

    // Build 100% pinned RAM store once (12.88 GB) for fast Tier-2 / Tier-1 tests, plus cold NVMe test
    auto run_3tier = [&](const char* label, int vram_k, int ram_total_k) {
        if (!store.build_pinned_ram_cache(ram_total_k, err)) {
            std::fprintf(stderr, "build_pinned_ram_cache(%d) failed: %s\n", ram_total_k, err.c_str());
            std::exit(1);
        }

        // Allocate Tier-1 VRAM Resident Hot Experts [num_layers * vram_k * exp_bytes]
        uint8_t* d_vram_hot = nullptr;
        if (vram_k > 0) {
            size_t vram_bytes = static_cast<size_t>(num_layers) * vram_k * exp_bytes;
            CUDA_CHECK(cudaMalloc(&d_vram_hot, vram_bytes));
            std::vector<int> hot_ids(vram_k);
            for (int i = 0; i < vram_k; ++i) hot_ids[i] = i;
            std::vector<const uint8_t*> ptrs;
            basalt::scout::StoreStats init_stats{};
            for (int l = 0; l < num_layers; ++l) {
                if (!store.fetch_layer_experts(l, hot_ids, ptrs, init_stats, err)) {
                    std::fprintf(stderr, "vram preload failed: %s\n", err.c_str());
                    std::exit(1);
                }
                for (int i = 0; i < vram_k; ++i) {
                    uint8_t* dst = d_vram_hot + (static_cast<size_t>(l) * vram_k + i) * exp_bytes;
                    CUDA_CHECK(cudaMemcpy(dst, ptrs[i], exp_bytes, cudaMemcpyHostToDevice));
                }
            }
        }

        basalt::scout::StoreStats stats{};
        uint64_t vram_hits = 0;
        uint64_t pcie_copies = 0;
        const float alpha = 1.0f, beta = 0.0f;
        const size_t gate_bytes = static_cast<size_t>(inter) * hidden * 2;
        const size_t up_bytes = gate_bytes;

        std::vector<int> miss_ids;
        std::vector<const uint8_t*> miss_ptrs;
        std::vector<const uint8_t*> gpu_exp_ptrs;
        miss_ids.reserve(num_experts);
        gpu_exp_ptrs.reserve(num_experts);

        CUDA_CHECK(cudaDeviceSynchronize());
        auto t_start = std::chrono::steady_clock::now();

        for (int p = 0; p < num_passes; ++p) {
            for (int l = 0; l < num_layers; ++l) {
                const int slot = l & 1;
                const auto& eids = sched[p][l];
                miss_ids.clear();
                gpu_exp_ptrs.clear();

                // Wait for previous compute on this double-buffer slot before overwriting it
                if (l >= 2) CUDA_CHECK(cudaStreamWaitEvent(copy_stream, comp_done[slot], 0));

                uint8_t* dst_stage = d_stage[slot];
                size_t stage_idx = 0;
                for (int e : eids) {
                    if (e < vram_k) {
                        vram_hits++;
                        gpu_exp_ptrs.push_back(d_vram_hot + (static_cast<size_t>(l) * vram_k + e) * exp_bytes);
                    } else {
                        miss_ids.push_back(e);
                        gpu_exp_ptrs.push_back(dst_stage + stage_idx * exp_bytes);
                        stage_idx++;
                    }
                }

                if (!miss_ids.empty()) {
                    if (!store.fetch_layer_experts(l, miss_ids, miss_ptrs, stats, err)) {
                        std::fprintf(stderr, "fetch failed: %s\n", err.c_str());
                        std::exit(1);
                    }
                    for (size_t i = 0; i < miss_ids.size(); ++i) {
                        CUDA_CHECK(cudaMemcpyAsync(dst_stage + i * exp_bytes, miss_ptrs[i], exp_bytes,
                                                   cudaMemcpyHostToDevice, copy_stream));
                        stats.h2d_bytes += exp_bytes;
                        pcie_copies++;
                    }
                }
                CUDA_CHECK(cudaEventRecord(h2d_done[slot], copy_stream));

                // Compute stream waits ONLY for this layer's H2D, while copy_stream immediately begins layer L+1!
                CUDA_CHECK(cudaStreamWaitEvent(comp_stream, h2d_done[slot], 0));
                for (const uint8_t* base : gpu_exp_ptrs) {
                    const __nv_bfloat16* w_gate = reinterpret_cast<const __nv_bfloat16*>(base);
                    const __nv_bfloat16* w_up = reinterpret_cast<const __nv_bfloat16*>(base + gate_bytes);
                    const __nv_bfloat16* w_down = reinterpret_cast<const __nv_bfloat16*>(base + gate_bytes + up_bytes);
                    CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                              inter, batch_n, hidden,
                                              &alpha, w_gate, CUDA_R_16BF, hidden,
                                              d_x, CUDA_R_16BF, hidden,
                                              &beta, d_gate, CUDA_R_16BF, inter,
                                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                    CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                              inter, batch_n, hidden,
                                              &alpha, w_up, CUDA_R_16BF, hidden,
                                              d_x, CUDA_R_16BF, hidden,
                                              &beta, d_up, CUDA_R_16BF, inter,
                                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                    CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                              hidden, batch_n, inter,
                                              &alpha, w_down, CUDA_R_16BF, inter,
                                              d_gate, CUDA_R_16BF, inter,
                                              &beta, d_out, CUDA_R_16BF, hidden,
                                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                }
                CUDA_CHECK(cudaEventRecord(comp_done[slot], comp_stream));
            }
            CUDA_CHECK(cudaStreamSynchronize(comp_stream));
        }

        auto t_end = std::chrono::steady_clock::now();
        double total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        double ms_per_pass = total_ms / num_passes;
        double scout_draft_ms = 2.5;  // VRAM FP4 Scout drafting K=6 tokens on RTX 5060 Ti
        double eff_tok_s = exact_tok_per_pass / ((ms_per_pass + scout_draft_ms) / 1000.0);
        uint64_t total_lookups = vram_hits + pcie_copies;
        double vram_hit_pct = 100.0 * vram_hits / std::max<uint64_t>(1, total_lookups);
        double vram_gb = (static_cast<double>(num_layers) * vram_k * exp_bytes) / 1e9;
        double pcie_gb_s = (stats.h2d_bytes / 1e9) / std::max(1e-6, total_ms / 1000.0);

        std::printf("%-42s | %6.1f ms/pass | %6.1f tok/s | VRAM %4.1f GB (%5.1f%% hit) | H2D %5.1f GB/s\n",
                    label, ms_per_pass, eff_tok_s, vram_gb, vram_hit_pct, pcie_gb_s);

        if (d_vram_hot) CUDA_CHECK(cudaFree(d_vram_hot));
    };

    if (is_qwen4) {
        std::printf("\n%-42s | %-14s | %-11s | %-24s | %-14s\n",
                    "REAL Qwen4-35B-A3B NVMe 3-Tier (K=8)", "Verify Pass", "Exact BF16", "VRAM Hot Tier", "Eff PCIe H2D");
        std::printf("--------------------------------------------------------------------------------------------------------------------\n");
        run_3tier("0% VRAM + 0% RAM (Pure DirectFile NVMe)", 0, 0);
        run_3tier("0% VRAM + 50% Pinned RAM (32 GB) + NVMe", 0, 128);
        run_3tier("12% VRAM (7.5 GB) + 50% RAM + NVMe", 30, 128);
        run_3tier("16% VRAM (10.1 GB) + 50% RAM + NVMe", 40, 128);
    } else {
        std::printf("\n%-42s | %-14s | %-11s | %-24s | %-14s\n",
                    "3-Tier Async Configuration (K=6, 5.90 t/p)", "Verify Pass", "Exact BF16", "VRAM Hot Tier", "Eff PCIe H2D");
        std::printf("--------------------------------------------------------------------------------------------------------------------\n");
        run_3tier("0% VRAM + 100% Pinned RAM (Async Overlap)", 0, 64);
        run_3tier("25% VRAM (3.2 GB) + 75% Pinned RAM", 16, 64);
        run_3tier("50% VRAM (6.4 GB) + 50% Pinned RAM", 32, 64);
        run_3tier("75% VRAM (9.7 GB) + 25% Pinned RAM", 48, 64);
        run_3tier("100% VRAM BF16 (12.9 GB, 0 PCIe, Ceiling)", 64, 64);
    }

    CUBLAS_CHECK(cublasDestroy(cublas));
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaEventDestroy(h2d_done[i]));
        CUDA_CHECK(cudaEventDestroy(comp_done[i]));
    }
    CUDA_CHECK(cudaStreamDestroy(copy_stream));
    CUDA_CHECK(cudaStreamDestroy(comp_stream));
    CUDA_CHECK(cudaFree(d_stage[0]));
    CUDA_CHECK(cudaFree(d_stage[1]));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_gate));
    CUDA_CHECK(cudaFree(d_up));
    CUDA_CHECK(cudaFree(d_out));
    store.close();
    return 0;
}
