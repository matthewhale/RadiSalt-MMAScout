// Copyright (c) 2026 FlopSter Studios (borrowllm.com). All rights reserved.
// MMAScout-Pascal (sm_61 / GTX 1080 Ti) — Qwen4-35B-A3B Native CUDA Kernels Header.
// Zero Tensor Cores, Zero TMA, Zero sm_80+ instructions — 100% sm_61 (CUDA 12.8) native.
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace basalt::scout::pascal {

// Generic quantized GEMV dispatch: y[M] = W[M, K] * x[K]
// Supports GGML types: F32 (0), F16 (1), Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14),
//                      IQ4_XS (23), BF16 (30), NVFP4 (40).
void launch_gemv_sm61(
    uint32_t type_id,
    const void* W,
    const float* x,
    float* y,
    int M,
    int K,
    cudaStream_t stream = nullptr,
    float nvfp4_tensor_scale = 1.0f);

// Per-row INT8 GEMV using native sm_61 __dp4a (used by head_i8 and dense_i8):
//   y[row] = scales[row] * dot_i8_f32(codes[row], x)
void launch_gemv_row_i8_sm61(
    const int8_t* codes,
    const float* scales,
    const float* x,
    float* y,
    int M,
    int K,
    cudaStream_t stream = nullptr);

// Per-row FP8 E4M3FN GEMV (used by hc_fp8):
//   y[row] = bf16_to_f32(scales[row]) * dot_e4m3_f32(codes[row], x)
void launch_gemv_row_fp8_sm61(
    const uint8_t* codes,
    const uint16_t* scales_bf16,
    const float* x,
    float* y,
    int M,
    int K,
    cudaStream_t stream = nullptr);

// Fused NVFP4 Gate + Up + SwiGLU GEMV (caches x in shared memory, 1 launch instead of 3)
void launch_nvfp4_gate_up_swiglu_sm61(
    const uint8_t* W_gate,
    const uint8_t* W_up,
    const float* x,
    float* y_out,
    int M,
    int K,
    float scale_gate,
    float scale_up,
    cudaStream_t stream = nullptr);

// Batched Per-Row INT8 + FP32 Scale GEMM using sm_61 __dp4a: Y[b, M] = W[M, K] * X[b, K]
void launch_gemm_row_i8_batch_sm61(
    const int8_t* codes,
    const float* scales,
    const float* X,
    float* Y,
    int B,
    int M,
    int K,
    cudaStream_t stream = nullptr);

// Batched Per-Row FP8 E4M3FN GEMM: Y[b, M] = W[M, K] * X[b, K]
void launch_gemm_row_fp8_batch_sm61(
    const uint8_t* codes,
    const uint16_t* scales_bf16,
    const float* X,
    float* Y,
    int B,
    int M,
    int K,
    cudaStream_t stream = nullptr);

// Batched NVFP4 Gate+Up+SwiGLU for n_tok tokens sharing one expert (reads W_gate/W_up ONCE per sub-batch)
void launch_nvfp4_gate_up_swiglu_batch_sm61(
    const uint8_t* W_gate,
    const uint8_t* W_up,
    const float* X_packed,
    float* Y_mid,
    int B,
    int M,
    int K,
    float scale_gate,
    float scale_up,
    cudaStream_t stream = nullptr);

// Batched NVFP4 Down projection for n_tok tokens sharing one expert (reads W_down ONCE per sub-batch)
void launch_nvfp4_batch_sm61(
    const uint8_t* W,
    const float* X_packed,
    float* Y_packed,
    int B,
    int M,
    int K,
    float tensor_scale,
    cudaStream_t stream = nullptr);

// Embedding row gather + 4-stream HC broadcast: R[c * n_embd + d] = emb[tok, d]
void launch_embed_broadcast_sm61(
    uint32_t type_id,
    const void* emb_table,
    int token_id,
    float* R_out,
    int n_embd,
    int hc,
    cudaStream_t stream = nullptr);

// Weighted RMSNorm:
//   per_row_gamma = true  -> gamma is [n_rows, n_cols] (used by HC & PLE)
//   per_row_gamma = false -> gamma is [n_cols]         (used by QSA Q/K norm)
void launch_weighted_rmsnorm_sm61(
    const float* input,
    const float* gamma,
    float* output,
    int n_cols,
    int n_rows,
    float eps,
    bool per_row_gamma,
    cudaStream_t stream = nullptr);

// Hyper-Connection (Gated Residual) post-ops
void launch_gr_down_silu_sm61(float* lo, int hc_lr, int hc, cudaStream_t stream = nullptr);
void launch_gr_pre_gated_sm61(const float* xn, float* gate, float* mixed, int n_embd, int hc, cudaStream_t stream = nullptr);
void launch_gr_post_sm61(const float* R, const float* block_out, const float* inject, float* R_out, int n_embd, int hc, cudaStream_t stream = nullptr);

// GDN (Gated Delta Net) linear attention ops
void launch_gdn_conv_silu_sm61(float* history, const float* input, const float* weights, float* silu_out, int channels, cudaStream_t stream = nullptr);
void launch_gdn_l2_norm_sm61(float* data, int n_heads, int head_dim, float eps, cudaStream_t stream = nullptr);
void launch_gdn_beta_gate_sm61(const float* alpha, float* beta, const float* dt_bias, const float* ssm_a, float* gate, int n_v_heads, cudaStream_t stream = nullptr);
void launch_gdn_step_sm61(float* state, const float* q, const float* k, const float* v, const float* gate, const float* beta, float* out, int h_k, int h_v, cudaStream_t stream = nullptr);
void launch_gdn_out_norm_sm61(const float* o, const float* z, const float* gamma, float* y, int n_v_heads, int head_dim, float eps, cudaStream_t stream = nullptr);

// QSA (Full GQA Attention) + Paged KV (backed by SharedKvRadixCache physical pages)
void launch_rope_sm61(float* x, int n_rows, int head_dim, int n_rot, int pos, float freq_base, cudaStream_t stream = nullptr);
void launch_qsa_split_q_sm61(const float* q_full, float* q_out, int n_head, int head_dim, cudaStream_t stream = nullptr);

// Paged KV cache layout (FP16):
//   k_pool / v_pool: [max_pages, n_qsa_layers, page_tokens, n_head_kv, head_dim] (uint16_t IEEE FP16)
void launch_paged_kv_append_sm61(
    uint16_t* k_pool,
    uint16_t* v_pool,
    const float* k_cur,
    const float* v_cur,
    int phys_page_id,
    int qsa_layer_idx,
    int n_qsa_layers,
    int slot_in_page,
    int page_tokens,
    int n_head_kv,
    int head_dim,
    cudaStream_t stream = nullptr);

void launch_paged_gqa_attn_sm61(
    const float* q,              // [n_head, head_dim]
    const uint16_t* k_pool,      // [max_pages, n_qsa_layers, page_tokens, n_head_kv, head_dim]
    const uint16_t* v_pool,
    const uint32_t* page_table,  // [n_pages] device array of physical page IDs
    int seq_len,                 // pos + 1
    int page_tokens,
    int qsa_layer_idx,
    int n_qsa_layers,
    int n_head,
    int n_head_kv,
    int head_dim,
    float* out,                  // [n_head, head_dim]
    cudaStream_t stream = nullptr);

void launch_qsa_gate_apply_sm61(const float* attn, const float* q_full, float* out, int n_head, int head_dim, cudaStream_t stream = nullptr);

// PLE (Per-Layer Embedding) ops at Layer 1
void launch_ple_gate_sm61(const float* norm_key, const float* norm_query, float* gate, int n_embd, int hc, cudaStream_t stream = nullptr);
void launch_ple_broadcast_sm61(const float* value, const float* gate, float* gated, int n_embd, int hc, cudaStream_t stream = nullptr);
void launch_ple_conv_residual_sm61(const float* history, const float* normalized, const uint16_t* conv_w_f16, const float* hidden, const float* gated, float* result, int hc_dim, cudaStream_t stream = nullptr);
void launch_ple_history_advance_sm61(float* history, const float* normalized, int hc_dim, cudaStream_t stream = nullptr);

// MoE ops
void launch_router_topk_sm61(const float* logits, int32_t* ids, float* weights, int n_expert, int top_k, bool norm_topk, cudaStream_t stream = nullptr);
void launch_swiglu_sm61(const float* gate, const float* up, float* out, int n, cudaStream_t stream = nullptr);
void launch_shared_gate_scale_sm61(const float* x, const float* w_gate_inp_f32, float* shared_out, int n_embd, cudaStream_t stream = nullptr);
void launch_moe_combine_sm61(const float* parts, const float* weights, const float* shared, float* out, int n_embd, int top_k, cudaStream_t stream = nullptr);

// Fast GPU Argmax for greedy decoding
void launch_argmax_sm61(const float* logits, int32_t* out_id, int n_vocab, cudaStream_t stream = nullptr);

// Native MTP drafter kernels (Q2_0 planar experts, HC broadcast add, linear FP16 KV cache)
void launch_add_broadcast_hc_sm61(const float* h2, const float* e2, float* R_out, int hc, int n_embd, cudaStream_t stream = nullptr);
void launch_q2_0_gate_up_swiglu_sm61(const uint8_t* expert_blob, const float* x, float* act, int H, int FF, cudaStream_t stream = nullptr);
void launch_q2_0_down_sm61(const uint8_t* expert_blob, const float* act, float* out, int H, int FF, cudaStream_t stream = nullptr);
void launch_linear_kv_append_sm61(uint16_t* k_cache, uint16_t* v_cache, const float* k_cur, const float* v_cur,
                                  int pos, int n_head_kv, int head_dim, cudaStream_t stream = nullptr);
void launch_linear_gqa_attn_sm61(const float* q, const uint16_t* k_cache, const uint16_t* v_cache,
                                 int seq_len, int n_head, int n_head_kv, int head_dim, float* out, cudaStream_t stream = nullptr);

// Indexed row-i8 GEMV (for mtp/draft_vocab 106k subset LM head — 2.34x faster!)
void launch_gemv_row_i8_indexed_sm61(const int8_t* codes, const float* scales, const int32_t* row_ids,
                                     const float* x, float* y, int n_rows, int K, cudaStream_t stream = nullptr);

// Q4_0 Paged KV cache (18 bytes per 32 elements -> 3.55x smaller: 128k = 720 MiB, 256k = 1.44 GiB!)
// Layout: [max_pages, n_qsa_layers, page_tokens, n_head_kv, (head_dim/32) * 18] bytes
void launch_paged_kv_append_q4_0_sm61(
    uint8_t* k_pool_q4,
    uint8_t* v_pool_q4,
    const float* k_cur,
    const float* v_cur,
    int phys_page_id,
    int qsa_layer_idx,
    int n_qsa_layers,
    int slot_in_page,
    int page_tokens,
    int n_head_kv,
    int head_dim,
    cudaStream_t stream = nullptr);

void launch_paged_gqa_attn_q4_0_sm61(
    const float* q,
    const uint8_t* k_pool_q4,
    const uint8_t* v_pool_q4,
    const uint32_t* page_table,
    int seq_len,
    int page_tokens,
    int qsa_layer_idx,
    int n_qsa_layers,
    int n_head,
    int n_head_kv,
    int head_dim,
    float* out,
    cudaStream_t stream = nullptr);

} // namespace basalt::scout::pascal
